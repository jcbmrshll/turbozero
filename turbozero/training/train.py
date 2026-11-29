import inspect
import json
import math
import os
import re
import time
import zipfile
from collections.abc import Callable, Collection, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from functools import partial
from typing import TYPE_CHECKING, Any, Protocol, Self

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax
import zstandard
from seaglass.client import to_number

from turbozero.common import step_with_output
from turbozero.evaluators.evaluator import Evaluator
from turbozero.memory.replay_memory import (
    BaseExperience,
    EpisodeReplayBuffer,
    ReplayBufferState,
    buffer_capacity,
)
from turbozero.memory.transform_utils import DataTransformFn, transform_randomly
from turbozero.networks.nn_utils import apply_nn
from turbozero.pytree_utils import map_where, where_tree
from turbozero.training import selfplay_data
from turbozero.training.endgame_solve import EndgameSolve, PendingSolves, Solved
from turbozero.training.exploration import Exploration
from turbozero.types import (
    EnvInitFn,
    EnvStepFn,
    LossFn,
    StateToNNInputFn,
    StepMetadata,
    TrainState,
)

if TYPE_CHECKING:
    # only a type: the trainer logs to whatever it's given
    from seaglass import Monitor


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class CollectionState:
    """Self-play's state, carried from epoch to epoch.

    Attributes:
        eval_state: the evaluator's states, one per environment
        env_state: the environments' states
        buffer_state: the replay buffer's state
        metadata: the environments' metadata
        episodes: episodes each environment has finished so far (not counting truncated ones)
        moves: moves each environment has played so far
        episode_metrics: sums over the finished episodes of each metric `Trainer`'s
            `episode_metrics_fn` returns (empty without it)
        move_key: rng of the move in progress, its search's and the move's (see
            `Trainer.start_searches`)
        search_cycles: cycles the move's search has run so far (see `Evaluator.search_cycle`)
        pending: each environment's positions waiting for exact solves (see `Trainer`'s
            `endgame_solve`), None without
    """

    eval_state: Any
    env_state: Any
    buffer_state: ReplayBufferState
    metadata: StepMetadata
    episodes: jax.Array
    moves: jax.Array
    episode_metrics: dict[str, jax.Array]
    move_key: jax.Array
    search_cycles: jax.Array
    pending: PendingSolves | None = None


@dataclass(frozen=True)
class CollectionStats:
    """The counters of a collection state that `Trainer.collection_metrics` compares across an
    epoch's self-play: copies, which outlive the state donated to `Trainer.collect_steps`."""

    episodes: jax.Array
    moves: jax.Array
    episode_metrics: dict[str, jax.Array]
    next_idx: jax.Array
    solve_missed: jax.Array | None = None

    @classmethod
    def of(cls, state: CollectionState) -> "CollectionStats":
        return cls(
            episodes=jnp.copy(state.episodes),
            moves=jnp.copy(state.moves),
            next_idx=jnp.copy(state.buffer_state.next_idx),
            episode_metrics={k: jnp.copy(v) for k, v in state.episode_metrics.items()},
            solve_missed=jnp.copy(state.pending.missed)
            if state.pending is not None
            else None,
        )



class Trainer:
    """AlphaZero's training loop: self-play with a weight average of the network, training on
    the replay buffer, and validation of the average.

    Each epoch (see `train_loop`):
    1. the weight average moves toward the network's weights (see `average_epochs`)
    2. self-play plays with the average, storing its positions in the replay buffer
    3. with `endgame_solve`, the last epoch's exact solves are waited for and labelled
    4. self-play's metrics: what the epoch played and what the buffer holds (see
       `collection_metrics`), and with `data_positions`, what its data is like (see
       `data_metrics`)
    5. training: `train_steps_per_epoch` steps on the buffer, and their metrics
    6. with `holdout_envs`, memorization metrics (see `holdout_metrics`)
    7. with `validators`, the average's validation metrics
    8. the average's weights and the whole training state, saved if configured
    """

    def __init__(
        self,
        batch_size: int,
        train_batch_size: int,
        collection_steps_per_epoch: int,
        train_steps_per_epoch: int,
        nn: eqx.Module,
        loss_fn: LossFn,
        optimizer: optax.GradientTransformation,
        evaluator: Evaluator,
        memory_buffer: EpisodeReplayBuffer,
        max_episode_steps: int,
        env_step_fn: EnvStepFn,
        env_init_fn: EnvInitFn,
        state_to_nn_input_fn: StateToNNInputFn,
        nn_state: eqx.nn.State | None = None,
        grad_accum_steps: int = 1,
        average_epochs: float = 1.0,
        average_warmup: float = 10.0,
        average_norm_batches: int = 32,
        holdout_envs: int = 0,
        holdout_positions: int = 0,
        validators: Sequence[Validator] = (),
        validate_every: int = 1,
        exploration: Exploration | None = None,
        endgame_solve: EndgameSolve | None = None,
        episode_metrics_fn: Callable[[jax.Array], dict[str, jax.Array]] | None = None,
        data_transform_fns: Sequence[DataTransformFn] = (),
        data_positions: int = 0,
        data_pairs: int = 512,
        position_groups: Mapping[str, Callable[[BaseExperience], jax.Array]]
        | None = None,
        advance_every: int | None = None,
        moves_at_once: int = 32,
        monitor: "Monitor | None" = None,
        ckpt_dir: str = "/tmp/turbozero_checkpoints",
        save_weights_every: int | None = None,
        save_raw_every: int | None = None,
        save_state_every: int | None = None,
        save_state_at: Collection[int] = (),
        extra_config: dict | None = None,
    ):
        """
        Args:
            batch_size: self-play environments
            train_batch_size: samples per training step
            collection_steps_per_epoch: self-play moves' compute per environment each epoch
                (see `collect_steps`)
            train_steps_per_epoch: training steps each epoch. An epoch whose buffer can't yet
                sample a batch doesn't train
            nn: the network (an equinox module, see turbozero.networks.nn_utils.apply_nn); training
                starts from its parameters
            loss_fn: training's loss (see turbozero.training.loss_fns)
            optimizer: an optax optimizer. Wrapped in `optax.inject_hyperparams`, its
                hyperparameters are recorded with the run, and a run continued, branched or
                forked from a saved state trains with this trainer's, not the state's (see
                `with_hyperparams`): e.g. a branch at a lower learning rate
            evaluator: self-play's search
            memory_buffer: the replay buffer
            max_episode_steps: self-play games still running after this many moves are
                truncated and their positions discarded
            env_step_fn: (env_state, action) -> (new_env_state, metadata)
            env_init_fn: (key) -> (env_state, metadata)
            state_to_nn_input_fn: an environment state as the network takes it
            nn_state: (optional) `nn`'s state for stateful networks (e.g. with BatchNorm), from
                `eqx.nn.make_with_state`
            grad_accum_steps: split each training batch into this many micro-batches and apply
                one update with their gradients' mean: training holds one micro-batch's
                activations at a time. It must divide `train_batch_size`. Micro-batch i takes
                samples i, i + n, i + 2n, ... BatchNorm normalizes each micro-batch with its own
                statistics, and its running statistics take the micro-batches' mean
            average_epochs: horizon, in epochs, of the weight average self-play plays with and
                validation scores (as KataGo plays and rates averaged weights): each epoch it
                moves toward the network's weights by `average_share`. 1 is the network's
                weights. Training itself is unchanged
            average_warmup: the epochs the average takes in for each epoch its horizon grows
                by, from 1 to `average_epochs` (see `average_share`)
            average_norm_batches: for a network with state (e.g. BatchNorm's statistics), the
                average gets its own each epoch, rather than using the network's: from the
                network's initial state, those of this many training micro-batches of the replay
                buffer through the average's weights (see `average_norm_state`). With a
                normalization after every convolution of an Othello ConvNeXt net, its 4-epoch
                average lost 0.3-0.5 engine regret on the network's statistics, and with its
                own its engine value error varied about 8x less from epoch to epoch. 0 for none
            holdout_envs: hold out the games of this many self-play environments (the last
                ones): stored like the others but never trained on, so that each epoch the
                network is scored on `holdout_positions` of their positions and as many of the
                trained-on games' of the same ages (see `holdout_metrics`): memorization of the
                replay buffer. A saved state keeps their positions across a resume, branch or
                fork whose run held out the same environments; any it trained on are dropped
                (see `without_holdout_positions`)
            holdout_positions: with `holdout_envs`, the positions sampled from each side, with
                replacement. A multiple of the micro-batch
            validators: score the average each `validate_every` epochs, logged by the names
                they return
            validate_every: epochs between validations
            exploration: (optional) chooses the move self-play plays from the search's output,
                e.g. sampling from its policy early in the game (see turbozero.training.exploration).
                The search's policy stays the training target
            endgame_solve: (optional) exact endgame labels (see turbozero.training.endgame_solve):
                once a self-play game reaches a position the solver solves, on the host while
                self-play goes on, every position of the game before it gets its solved result
                as the value target. Positions solved in an epoch are labelled after the next
                epoch's self-play
            episode_metrics_fn: (optional) metrics of a finished episode from its final rewards
                (one per player), e.g. `lambda rewards: {"draw": (rewards == 0).all()}`, logged
                each epoch as `episode_<name>`, their mean over the episodes finished. Must be
                compatible with `jax.jit`
            data_transform_fns: (optional) data transforms (e.g. a board's rotations and
                reflections, see `turbozero.memory.replay_memory.DataTransformFn`) besides the
                identity. Training maps each sample through one drawn uniformly at random.
                Together they must be a group, for `buffer_distinct_fraction` to count
                positions up to them
            data_positions: (optional) each epoch, score this many of the positions self-play
                stored, and as many of those with outcomes from its last two epochs, for what
                its data is like (see `data_metrics`). 0 for none
            data_pairs: with `data_positions`, the positions of each group compared pair by
                pair (at most), for how varied they are
            position_groups: (optional) groups of positions `data_metrics` also reports on, by
                name: each maps a stored position (a `BaseExperience` without batch dimensions)
                to whether it's in the group, e.g. a game's phases. Must be compatible with
                `jax.jit`
            advance_every: (optional) self-play plays the moves whose searches are done every
                this many cycles (see `collect_steps`); by default the evaluator's
                `search_cycles`. With searches of varying lengths, a few cycles balance the
                cost of a check against a search waiting for it: about sqrt(2 * mean search
                cycles * cost of a check / cost of a cycle)
            moves_at_once: when self-play plays moves, the evaluator's states (e.g. the search
                trees) of the environments that played move on this many at a time (see
                `turbozero.pytree.map_where`). Doesn't change the results
            monitor: (optional) `seaglass.Monitor` to log metrics to, e.g.
                `turbozero.monitoring.Monitor`; a run is created on the first `train_loop`, and later
                calls (e.g. continuing from `initial_state`) keep logging to it
            ckpt_dir: directory to save to
            save_weights_every: (optional) save the average's weights and network state, all
                a player needs, every this many epochs, to `<ckpt_dir>/avg<horizon>/<epoch>.eqx`
                (see `save_weights`). Kept
            save_raw_every: (optional) save the network's own weights and network state at the
                start of every this many epochs, those the average took in that epoch, to
                `<ckpt_dir>/raw/<epoch>.eqx`: `avg<horizon>/<epoch>.eqx`'s raw counterpart, e.g.
                to measure what the steps' noise costs against it. Kept
            save_state_every: (optional) save the whole training state after every this many
                epochs (see `save_state`), keeping only the newest of these, to `resume` the run
                from. A state takes as much disk as the replay buffer's device memory
            save_state_at: (optional) numbers of epochs done after which to save the whole
                training state too, to branch or fork from. Kept
            extra_config: (optional) extra config to record with the monitor's run
        """
        # environment
        self.env_step_fn = env_step_fn
        self.env_init_fn = env_init_fn
        self.max_episode_steps = max_episode_steps
        self.template_env_state, _ = env_init_fn(jax.random.PRNGKey(0))
        # network and training
        self.state_to_nn_input_fn = state_to_nn_input_fn
        self.nn = nn
        self.nn_static = eqx.filter(nn, eqx.is_inexact_array, inverse=True)
        self.nn_state = nn_state
        self.loss_fn = loss_fn
        self.optimizer = optimizer
        init_opt_state = jax.jit(optimizer.init)(eqx.filter(nn, eqx.is_inexact_array))
        # the injected hyperparameters, which a run from a saved state takes (see
        # `with_fixed_hyperparams`), and the config records
        self.hyperparams = injected_hyperparams(init_opt_state)
        self.train_batch_size = train_batch_size
        self.train_steps_per_epoch = train_steps_per_epoch
        if grad_accum_steps < 1 or train_batch_size % grad_accum_steps:
            raise ValueError(
                f"grad_accum_steps must be positive and divide train_batch_size, "
                f"{train_batch_size}, got {grad_accum_steps}"
            )
        self.grad_accum_steps = grad_accum_steps
        self.micro_batch_size = train_batch_size // grad_accum_steps
        self.transform_fns = data_transform_fns
        if data_positions < 0 or data_pairs < 2:
            raise ValueError(
                f"data_positions can't be negative, nor data_pairs under 2, got "
                f"{data_positions} and {data_pairs}"
            )
        self.data_positions = data_positions
        self.data_pairs = (
            min(data_pairs, data_positions) if data_positions else data_pairs
        )
        self.position_groups = dict(position_groups or {})
        # self-play
        self.batch_size = batch_size
        self.collection_steps_per_epoch = collection_steps_per_epoch
        self.memory_buffer = memory_buffer
        self.evaluator = evaluator
        if advance_every is not None and advance_every < 1:
            raise ValueError(f"advance_every must be positive, got {advance_every}")
        self.advance_every = advance_every
        if moves_at_once < 1:
            raise ValueError(f"moves_at_once must be positive, got {moves_at_once}")
        self.moves_at_once = moves_at_once
        self.exploration = exploration
        self.endgame_solve = endgame_solve
        self.episode_metrics_fn = episode_metrics_fn
        self.count_distinct_observations = jax.jit(
            partial(
                self.memory_buffer.count_distinct_observations,
                transform_fns=tuple(self.transform_fns),
            )
        )
        # weight average
        if average_epochs < 1:
            raise ValueError(f"average_epochs must be at least 1, got {average_epochs}")
        self.average_epochs = float(average_epochs)
        if average_warmup <= 0:
            raise ValueError(f"average_warmup must be positive, got {average_warmup}")
        self.average_warmup = float(average_warmup)
        if average_norm_batches < 0:
            raise ValueError(
                f"average_norm_batches can't be negative, got {average_norm_batches}"
            )
        self.average_norm_batches = average_norm_batches
        # memorization
        if not 0 <= holdout_envs < batch_size:
            raise ValueError(
                f"holdout_envs must hold out fewer than the {batch_size} environments, got "
                f"{holdout_envs}"
            )
        if holdout_envs and (
            holdout_positions <= 0 or holdout_positions % self.micro_batch_size
        ):
            raise ValueError(
                f"holdout_positions ({holdout_positions}) must be a positive multiple of the "
                f"micro-batch ({self.micro_batch_size})"
            )
        self.holdout_envs = holdout_envs
        self.holdout_positions = holdout_positions
        # the environments whose games training samples: all but the held-out ones
        self.trained_envs = jnp.arange(batch_size) < batch_size - holdout_envs
        # validation
        self.validators = tuple(validators)
        if validate_every < 1:
            raise ValueError(f"validate_every must be positive, got {validate_every}")
        self.validate_every = validate_every
        # checkpoints
        self.ckpt_dir = ckpt_dir
        for every in (save_weights_every, save_raw_every, save_state_every):
            if every is not None and every < 1:
                raise ValueError(f"save intervals must be positive, got {every}")
        self.save_weights_every = save_weights_every
        self.save_raw_every = save_raw_every
        self.save_state_every = save_state_every
        self.save_state_at = frozenset(save_state_at)
        os.makedirs(self.weights_dir, exist_ok=True)
        # monitor
        self.monitor = monitor
        self.extra_config = extra_config if extra_config is not None else {}
        # the saved state this run was forked or branched from, recorded in the monitor's
        # config and in states the run saves
        self.parent: dict | None = None

    # self-play

    def move_keys(self, key: jax.Array) -> tuple[jax.Array, jax.Array]:
        """Splits a move's key (see `CollectionState.move_key`) into its search's key and the
        key for choosing and playing the move (and starting a new game after it)."""
        key, evaluate_key = jax.random.split(key)
        return evaluate_key, key

    def start_searches(self, key: jax.Array, state: CollectionState) -> CollectionState:
        """Starts the search for a move, if one starts: if the last one's move was played (or
        none was in progress). `key` becomes the move's key, and the evaluator starts its
        search (see `Evaluator.start_search`). Otherwise, the state is left as it is."""
        starting = state.search_cycles == 0
        move_key = jnp.where(starting, key, state.move_key)
        evaluate_key, _ = self.move_keys(move_key)
        return replace(
            state,
            eval_state=self.evaluator.start_search(
                evaluate_key, state.eval_state, active=starting
            ),
            move_key=move_key,
        )

    def search(self, state: CollectionState, params: Any) -> CollectionState:
        """Runs a cycle of the search for the move in progress (see `Evaluator.search_cycle`).
        A search that is done goes on until its move is played: under vmap, its cycle is
        computed anyway."""
        evaluate_key, _ = self.move_keys(state.move_key)
        eval_state = self.evaluator.search_cycle(
            evaluate_key,
            state.eval_state,
            state.search_cycles,
            state.env_state,
            state.metadata,
            params,
            self.env_step_fn,
        )
        return replace(
            state, eval_state=eval_state, search_cycles=state.search_cycles + 1
        )

    def play_moves(
        self, state: CollectionState, params: Any
    ) -> tuple[CollectionState, tuple[jax.Array, jax.Array, jax.Array]]:
        """Plays the move whose search is done, if it is (see `Evaluator.search_done`), all but
        moving the evaluator's state on (see `collect_steps`): stores its position in the
        replay buffer if the evaluator `trains_on` the search, and starts a new game once one
        ends.

        If the search isn't done, the state is left as it is. Under vmap, where that differs
        across environments, both are computed, but the replay buffer is only written where a
        move is played, rather than selected between whole buffers.

        Returns:
            the updated collection state, its evaluator's states as the search left them; and
            for `Evaluator.next_state`, whether a move was played, the move, and whether the
            episode ended
        """
        evaluator = self.evaluator
        done = evaluator.search_done(state.eval_state, state.search_cycles)
        # the moves whose positions are trained on (see `Evaluator.trains_on`); the others are
        # played, and count towards their game's length and outcome, without being stored
        stored = done & evaluator.trains_on(state.eval_state)
        evaluate_key, key = self.move_keys(state.move_key)
        output = evaluator.search_output(
            evaluate_key,
            state.eval_state,
            state.env_state,
            state.metadata,
            params,
            self.env_step_fn,
        )
        search_value = evaluator.get_value(output.eval_state)
        # exact endgame labels: a game stopping for its solves stops before its move
        solve_move = None
        stopped = jnp.array(False)
        if self.endgame_solve is not None and state.pending is not None:
            solve_move = self.endgame_solve.move(
                jax.random.fold_in(key, 3), state.pending, state.env_state, done, stored
            )
            stopped = solve_move.end
        (
            eval_output,
            new_env_state,
            new_metadata,
            terminated,
            truncated,
            rewards,
            searched_eval_state,
        ) = step_with_output(
            key=key,
            output=output,
            env_state=state.env_state,
            env_state_metadata=state.metadata,
            evaluator=evaluator,
            env_step_fn=self.env_step_fn,
            env_init_fn=self.env_init_fn,
            max_steps=self.max_episode_steps,
            choose_action=self.exploration.choose_action
            if self.exploration is not None
            else None,
            active=done,
            end=stopped,
            step_evaluator=False,
        )
        terminated, truncated = done & terminated, done & truncated

        written = state.buffer_state.next_idx
        buffer_state = self.memory_buffer.add_experience(
            state=state.buffer_state,
            experience=BaseExperience(
                observation_nn=self.state_to_nn_input_fn(state.env_state),
                policy_mask=state.metadata.action_mask,
                policy_weights=eval_output.policy_weights,
                # its game's result replaces it; zeros, not `empty_like`: on GPU that's
                # uninitialized memory, which stays in the entries of games set aside or cut off
                reward=jnp.zeros_like(state.metadata.rewards),
                cur_player_id=state.metadata.cur_player_id,
                search_value=search_value,
            ),
            valid=stored,
        )
        pending = state.pending
        # the games that count as episodes now: with exact endgame labels, a game past its solve
        # point counted when that was labelled
        counted = terminated
        if pending is not None and solve_move is not None:
            assert self.endgame_solve is not None
            counted = terminated & ~pending.past
            # an entry written over is no longer a waiting solve's
            pending = replace(
                pending,
                entry_solve=pending.entry_solve.at[
                    jnp.where(stored, written, buffer_capacity(buffer_state))
                ].set(-1, mode="drop"),
            )
            # a solved position's entries wait in the buffer for its result (before a game that
            # ends with this move assigns its own result to them)
            buffer_state, entries = self.memory_buffer.set_aside(
                buffer_state, solve_move.solve
            )
            buffer_state = where_tree(
                solve_move.drop, self.memory_buffer.truncate(buffer_state), buffer_state
            )
            pending = self.endgame_solve.add(
                pending, state.env_state, entries, solve_move
            )
            pending = self.endgame_solve.next_game(
                pending, terminated | truncated | stopped
            )
        buffer_state = where_tree(
            terminated,
            self.memory_buffer.assign_rewards(buffer_state, rewards),
            buffer_state,
        )
        # discard the episode's positions if it hit the step limit without terminating
        # (`truncated` is never set together with `terminated`)
        buffer_state = where_tree(
            truncated, self.memory_buffer.truncate(buffer_state), buffer_state
        )
        state = replace(
            state,
            # as `search_output` left it, which is as the search did (an evaluator whose
            # `search_output` does the search, see `Evaluator.search_cycle`, is done every
            # cycle)
            eval_state=searched_eval_state,
            env_state=where_tree(done, new_env_state, state.env_state),
            buffer_state=buffer_state,
            metadata=where_tree(done, new_metadata, state.metadata),
            episodes=state.episodes + counted,
            moves=state.moves + done,
            episode_metrics=self.add_episode_metrics(
                state.episode_metrics, rewards, counted
            ),
            search_cycles=jnp.where(done, 0, state.search_cycles),
            pending=pending,
        )
        return state, (done, eval_output.action, terminated | truncated | stopped)

    def search_chunk(
        self,
        keys: jax.Array,
        state: CollectionState,
        started: jax.Array,
        params: Any,
        num: int | jax.Array,
    ) -> tuple[CollectionState, jax.Array]:
        """Runs `num` cycles of search in every environment, without playing any move: they
        only write the trees, in place. Moves start only in the first (after moves are played,
        or at the start of `collect_steps`), so their searches start before it, rather than in
        every cycle. One of `collect_steps`' two parts, with `advance`.

        Args:
            keys: (environments, keys) each environment's keys for the moves it starts, the
                i-th move to start taking the i-th
            state: collection state
            started: (environments,) the moves each environment has started so far
            params: the network's (parameters, network state) to play with
            num: cycles, a constant or traced

        Returns:
            the collection state, and `started` counting the moves started in the first cycle
        """

        def search_env(
            keys: jax.Array, state: CollectionState, started: jax.Array
        ) -> tuple[CollectionState, jax.Array]:
            starting = state.search_cycles == 0
            state = self.start_searches(keys[started], state)
            state = jax.lax.fori_loop(
                0, num, lambda _, s: self.search(s, params), state
            )
            return state, started + starting

        return jax.vmap(search_env)(keys, state, started)

    def advance(self, state: CollectionState, params: Any) -> CollectionState:
        """Plays the moves whose searches are done (`play_moves`, in every environment), then
        moves the evaluator's states on for the moves played, `moves_at_once` at a time. One of
        `collect_steps`' two parts, with `search_chunk`: its cost is a fixed part, and a part
        for each `moves_at_once` moves played."""
        state, (done, action, ended) = jax.vmap(lambda s: self.play_moves(s, params))(
            state
        )
        # everything read from the evaluator's states (to play the moves), then they move on in
        # place: the barrier makes the loop that writes them depend on every read. XLA otherwise
        # copies the arrays read to keep them for reads it doesn't order first (see
        # `Tree.set_child`)
        state, (done, action, ended) = jax.lax.optimization_barrier(
            (state, (done, action, ended))
        )
        # the evaluator's states (e.g. the search trees) move on only where a move was played:
        # under vmap, every one would be read and written
        eval_state = map_where(
            self.evaluator.next_state,
            done,
            state.eval_state,
            action,
            ended,
            size=self.moves_at_once,
        )
        return replace(state, eval_state=eval_state)

    # `self` is static, hashing by identity. `state` is donated: it holds the replay buffer, so
    # self-play updates it in place rather than in a second copy
    @partial(jax.jit, static_argnums=(0, 4), donate_argnames=("state",))
    def collect_steps(
        self,
        key: jax.Array,
        state: CollectionState,
        params: Any,
        num_steps: int,
    ) -> CollectionState:
        """Self-play for the compute of `num_steps` moves in every environment: as many cycles
        as `num_steps` moves' searches take at most (see `Evaluator.search_cycles`).

        Each cycle, every environment runs a cycle of its move's search (`search_chunk`); every
        `advance_every` cycles, those whose search is done play their moves (`advance`, the
        evaluator's states moved on only for the moves played, `moves_at_once` at a time). With
        searches that all take the same cycles, from environments that start together, and the
        default `advance_every`, that's `num_steps` moves in each.

        Args:
            key: rng, one key per environment
            state: collection state, donated: its arrays are deleted, and can't be used after
                the call
            params: the network's (parameters, network state) to play with
            num_steps: number of moves' compute
        """
        evaluator = self.evaluator
        num_cycles = num_steps * evaluator.search_cycles()
        if num_cycles == 0:
            return state
        advance_every = (
            evaluator.search_cycles()
            if self.advance_every is None
            else self.advance_every
        )
        batch = key.shape[0]
        # in each environment, the i-th move to start in this call gets the i-th key
        keys = jax.vmap(lambda k: jax.random.split(k, num_cycles))(key)

        def chunk(
            _: jax.Array, carry: tuple[CollectionState, jax.Array]
        ) -> tuple[CollectionState, jax.Array]:
            state, started = carry
            state, started = self.search_chunk(
                keys, state, started, params, advance_every
            )
            return self.advance(state, params), started

        # every `advance_every` cycles, the moves whose searches are done are played: loops
        # within a loop rather than a lax.cond every cycle, through which XLA would copy the
        # whole state (the trees and the replay buffer)
        state, started = jax.lax.fori_loop(
            0,
            num_cycles // advance_every,
            chunk,
            (state, jnp.zeros(batch, dtype=jnp.int32)),
        )
        if num_cycles % advance_every:
            state, started = self.search_chunk(
                keys, state, started, params, num_cycles % advance_every
            )
        return state

    def collection_metrics(
        self, before: CollectionStats, after: CollectionState
    ) -> dict:
        """What an epoch's self-play played and what the replay buffer holds after it:
        - `moves`, `episodes`: moves played and episodes finished in all environments
        - with `episode_metrics_fn`: `episode_<name>`, each metric's mean over those episodes,
          omitted if none finished
        - `buffer_samples`: positions in the replay buffer training can sample
        - `buffer_distinct_positions`: distinct observations among them, those a data transform
          maps to one another counting as one (e.g. a board and its rotations), and
          `buffer_distinct_fraction`, that as a fraction of `buffer_samples`: to spot self-play
          collapsing into the same few games
        - with `endgame_solve`: `solve_missed`, the solves that found every slot full (the
          training loop adds `solve_summary`'s)

        Args:
            before: the collection state's counters before the epoch's self-play
            after: the collection state after it
        """
        episodes = (after.episodes - before.episodes).sum()
        distinct, total = self.count_distinct_observations(after.buffer_state)
        metrics = {
            "moves": (after.moves - before.moves).sum(),
            "episodes": episodes,
            "buffer_samples": total,
            "buffer_distinct_positions": distinct,
            "buffer_distinct_fraction": distinct / jnp.maximum(total, 1),
        }
        if episodes > 0:
            for name, total_after in after.episode_metrics.items():
                change = (total_after - before.episode_metrics[name]).sum()
                metrics[f"episode_{name}"] = change / episodes
        if after.pending is not None and before.solve_missed is not None:
            metrics["solve_missed"] = (after.pending.missed - before.solve_missed).sum()
        return metrics

    # initial states

    def make_template_experience(self) -> BaseExperience:
        """An experience of the replay buffer's shapes."""
        env_state, metadata = self.env_init_fn(jax.random.PRNGKey(0))
        return BaseExperience(
            observation_nn=self.state_to_nn_input_fn(env_state),
            policy_mask=metadata.action_mask,
            policy_weights=jnp.zeros_like(metadata.action_mask, dtype=jnp.float32),
            reward=jnp.zeros_like(metadata.rewards),
            cur_player_id=metadata.cur_player_id,
            search_value=jnp.zeros((), dtype=jnp.float32),
        )

    def init_eval_state(self) -> Any:
        """The self-play evaluator's states, one per environment."""
        return self.evaluator.init_batched(
            self.batch_size, template_embedding=self.template_env_state
        )

    def init_episode_metrics(self, rewards: jax.Array) -> dict[str, jax.Array]:
        """Zeroed sums of each metric `episode_metrics_fn` returns, one per environment;
        `rewards` is an environment's (one per player), for their shape and dtype."""
        if self.episode_metrics_fn is None:
            return {}
        shapes = jax.eval_shape(self.episode_metrics_fn, rewards)
        return {
            name: jnp.zeros((self.batch_size,), dtype=jnp.float32) for name in shapes
        }

    def add_episode_metrics(
        self, sums: dict[str, jax.Array], rewards: jax.Array, terminated: jax.Array
    ) -> dict[str, jax.Array]:
        """Adds a step's episode metrics to `sums` if its episode terminated (one environment)."""
        if self.episode_metrics_fn is None:
            return sums
        metrics = self.episode_metrics_fn(rewards)
        return {
            name: sums[name]
            + jnp.where(terminated, metrics[name], 0).astype(jnp.float32)
            for name in sums
        }

    def init_collection_state(
        self, key: jax.Array, capacity: int | None = None
    ) -> CollectionState:
        """A new collection state: new games, an empty replay buffer (of `capacity` entries per
        environment, by default `memory_buffer`'s), and nothing waiting for solves."""
        memory_buffer = (
            self.memory_buffer if capacity is None else EpisodeReplayBuffer(capacity)
        )
        buffer_state = memory_buffer.init(
            self.batch_size, self.make_template_experience()
        )
        env_init_key, _ = jax.random.split(key)
        # compiled, so that no two of the state's arrays are one array, as an environment's eager
        # init can return (e.g. its current player, in both the state and the metadata):
        # `collect_steps` can't be donated the same array twice
        env_state, metadata = jax.jit(jax.vmap(self.env_init_fn))(
            jax.random.split(env_init_key, self.batch_size)
        )
        return CollectionState(
            eval_state=self.init_eval_state(),
            env_state=env_state,
            buffer_state=buffer_state,
            metadata=metadata,
            episodes=jnp.zeros((self.batch_size,), dtype=jnp.int32),
            moves=jnp.zeros((self.batch_size,), dtype=jnp.int32),
            episode_metrics=self.init_episode_metrics(metadata.rewards[0]),
            # each environment's first cycle starts a move, and sets its key
            move_key=jnp.zeros_like(jax.random.split(key, self.batch_size)),
            search_cycles=jnp.zeros((self.batch_size,), dtype=jnp.int32),
            pending=self.init_pending(env_state, memory_buffer.capacity),
        )
