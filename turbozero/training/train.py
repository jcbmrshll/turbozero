import inspect
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from functools import partial
from typing import TYPE_CHECKING, Any, Protocol

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax
from seaglass.client import to_number

from turbozero.evaluators.evaluator import Evaluator
from turbozero.evaluators.mcts.mcts import MCTS
from turbozero.memory.replay_memory import (
    BaseExperience,
    EpisodeReplayBuffer,
    ReplayBufferState,
)
from turbozero.memory.transform_utils import DataTransformFn, transform_randomly
from turbozero.pytree_utils import map_where, where_tree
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


class Validator(Protocol):
    """Scores a network's weights on data training never sees (e.g.
    `core.training.validation.ScoredPositionsValidator`): called with (parameters, network
    state), it returns metrics by name. `get_config` describes it for the run's config.

    One with an `every` attribute runs every that many epochs, rather than the `Trainer`'s
    `validate_every` (e.g. a costly one, see `core.training.validation.SearchTargetValidator`)."""

    def __call__(self, params: Any) -> dict[str, jax.Array]: ...

    def get_config(self) -> dict: ...


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class CollectionState:
    """Self-play's state, carried from epoch to epoch. Every field has one entry
    per environment.

    Attributes:
        eval_state: the evaluators' states (e.g. search trees)
        env_state: the environments' states
        buffer_state: the replay buffer's state
        metadata: the environments' metadata
        episodes: episodes finished so far, not counting truncated ones
        moves: moves played so far
        episode_metrics: sums of each metric `Trainer`'s `episode_metrics_fn`
            returns over the finished episodes (empty without it)
        key: rng key
        cycles: cycles the current search has run (see
            `Evaluator.search_cycle`), 0 until the next search starts
    """

    eval_state: Any
    env_state: Any
    buffer_state: ReplayBufferState
    metadata: StepMetadata
    episodes: jax.Array
    moves: jax.Array
    episode_metrics: dict[str, jax.Array]
    key: jax.Array
    cycles: jax.Array


@dataclass(frozen=True)
class CollectionStats:
    """Copies of the counters `Trainer.collection_metrics` compares across an
    epoch's self-play, taken before it: the state itself is donated to
    `Trainer.collect`, which deletes its arrays."""

    episodes: jax.Array
    moves: jax.Array
    episode_metrics: dict[str, jax.Array]

    @classmethod
    def of(cls, state: CollectionState) -> "CollectionStats":
        return cls(
            episodes=jnp.copy(state.episodes),
            moves=jnp.copy(state.moves),
            episode_metrics={k: jnp.copy(v) for k, v in state.episode_metrics.items()},
        )


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class TrainLoopOutput:
    """The training loop's state, as `Trainer.train_loop` returns it and `Trainer.save_state`
    saves it.

    Attributes:
        collection_state: self-play's state, with the replay buffer
        train_state: the network's weights, network state and optimizer state
        average: the network's weight average (see `Trainer`'s `average_epochs`), the weights
            self-play played the last epoch with
        averaged: the epochs in the average
        cur_epoch: epochs done
        key: the loop's rng, for the next epoch: a run continued from this state goes on as if
            it hadn't stopped
    """

    collection_state: CollectionState
    train_state: TrainState
    average: Any
    key: jax.Array
    averaged: int = field(default=0, metadata={"static": True})
    cur_epoch: int = field(default=0, metadata={"static": True})


def _flatten(config: dict, prefix: str = "") -> dict:
    """`config` with its nested dicts' entries in its own, named by their path, e.g. `args.lr`."""
    flat = {}
    for k, v in config.items():
        if isinstance(v, dict) and v:
            flat.update(_flatten(v, f"{prefix}{k}."))
        else:
            flat[f"{prefix}{k}"] = v
    return flat


def _to_config(x: Any) -> Any:
    """Array `x` as a JSON value, its floats the shortest decimals that round-trip at their precision
    (a float32 0.9 is 0.9, not 0.8999999761581421)."""
    x = np.asarray(x)
    if x.dtype.kind != "f":
        return x.tolist()
    shortest = [float(str(v)) for v in x.reshape(-1)]
    return np.array(shortest).reshape(x.shape).tolist()


def _to_host(x: Any) -> np.ndarray:
    """`x` as a numpy array, through a temporary array on the CPU device if there is one: for an
    accelerator's array, `np.asarray` would keep the host copy on it, for as long as it lives."""
    if not isinstance(x, jax.Array):
        return np.asarray(x)
    try:
        cpu = jax.devices("cpu")[0]
    except RuntimeError:
        return np.asarray(x)
    return np.asarray(jax.device_put(x, cpu))


def _to_device(x: Any) -> jax.Array:
    """A new device array holding `x`, sharing memory with nothing else, so that it can be
    donated (see `Trainer.collect_steps`)."""
    return jnp.array(x, copy=True)


def reduce_step_metrics(metrics: dict) -> dict:
    """An epoch's metrics from its training steps' (each array one value per step): their
    means, and what a mean hides, the spikes that come before training blows up:
    - `grad_norm_max`, `grad_norm_median`: the largest and the median of the steps' gradient
      norms, and `grad_norm_spike`, their ratio
    - `loss_spike`: the largest step's loss over the median step's
    - `nonfinite_steps`: how many steps had a loss or gradient norm that wasn't finite"""
    out = {name: jnp.mean(values) for name, values in metrics.items()}
    grad_norm, loss = metrics["grad_norm"], metrics["loss"]
    median = jnp.median(grad_norm)
    out["grad_norm_max"] = jnp.max(grad_norm)
    out["grad_norm_median"] = median
    out["grad_norm_spike"] = jnp.max(grad_norm) / jnp.maximum(median, 1e-12)
    out["loss_spike"] = jnp.max(loss) / jnp.maximum(jnp.median(loss), 1e-12)
    out["nonfinite_steps"] = jnp.sum(
        ~(jnp.isfinite(loss) & jnp.isfinite(grad_norm))
    ).astype(jnp.float32)
    return out


def describe_fn(fn: Callable) -> dict:
    """`fn`'s name and keyword arguments, with their defaults and any `functools.partial` sets.
    Used for logging."""
    keywords = {}
    while isinstance(fn, partial):
        keywords = {**fn.keywords, **keywords}
        fn = fn.func
    try:
        params = inspect.signature(fn).parameters.values()
    except (TypeError, ValueError):
        params = []
    defaults = {
        p.name: p.default for p in params if p.default is not inspect.Parameter.empty
    }
    return {"name": getattr(fn, "__name__", str(fn)), **defaults, **keywords}


class Trainer:
    """Trains a network by AlphaZero's loop: self-play with `evaluator` stores
    the positions it plays in a replay buffer, which training samples.

    Self-play runs `batch_size` environments at once, a search cycle at a time
    (see `collect`), so that environments at different points of their
    searches evaluate the network together.
    """

    def __init__(
        self,
        batch_size: int,
        collection_cycles_per_epoch: int,
        evaluator: Evaluator,
        memory_buffer: EpisodeReplayBuffer,
        max_episode_steps: int,
        env_step_fn: EnvStepFn,
        env_init_fn: EnvInitFn,
        state_to_nn_input_fn: StateToNNInputFn,
        train_batch_size: int,
        train_steps_per_epoch: int,
        nn: eqx.Module,
        loss_fn: LossFn,
        optimizer: optax.GradientTransformation,
        num_sampling_moves: int | None = None,
        random_move_prob: float = 0.0,
        episode_metrics_fn: Callable[[jax.Array], dict[str, jax.Array]] | None = None,
        data_transform_fns: Sequence[DataTransformFn] = (),
        play_every: int | None = None,
        moves_at_once: int = 32,
        nn_state: eqx.nn.State | None = None,
        grad_accum_steps: int = 1,
        validators: Sequence[Validator] = (),
        validate_every: int = 1,
        monitor: "Monitor | None" = None,
        extra_config: dict | None = None,
    ):
        """
        Args:
            batch_size: self-play's environments
            collection_cycles_per_epoch: self-play's compute per environment
                each epoch, in search cycles (see `collect`), e.g. 100 full
                searches are 100 * `evaluator.search_cycles()`. A multiple of
                `play_every`, so that every epoch ends as moves are played
            evaluator: self-play's search
            memory_buffer: the replay buffer
            max_episode_steps: episodes still running after this many steps are
                truncated: their positions are discarded, and they don't count
                as episodes
            env_step_fn: (env_state, action) -> (new_env_state, metadata)
            env_init_fn: key -> (env_state, metadata)
            state_to_nn_input_fn: an environment state as the network's input,
                stored in the replay buffer
            train_batch_size: samples per training step
            train_steps_per_epoch: training steps each epoch. An epoch whose buffer can't yet
                sample a batch doesn't train
            nn: the network (an equinox module, see core.networks.utils.apply_nn); training
                starts from its parameters
            loss_fn: training's loss (see core.training.loss_fns)
            optimizer: an optax optimizer. Wrapped in `optax.inject_hyperparams`, its
                hyperparameters are recorded with the run, and a run continued, branched or
                forked from a saved state trains with this trainer's, not the state's (see
                `with_hyperparams`): e.g. a branch at a lower learning rate
            num_sampling_moves: (optional) play the evaluator's move for the
                first `num_sampling_moves` moves of an episode, then the action
                with the highest policy weight (ties broken at random). With
                MCTS at temperature 1 this is AlphaZero's schedule (30 moves in
                its pseudocode): sample in proportion to visit counts early,
                play the most-visited move after. None (the default) plays the
                evaluator's move throughout
            random_move_prob: the probability of playing a uniformly random
                legal move instead, on every move: epsilon-greedy exploration,
                which AlphaZero doesn't use. It keeps self-play visiting
                positions a sharpened policy never reaches on its own, at the
                cost of value targets that partly reflect the random moves.
                Neither setting changes the policy target, which stays the
                evaluator's `policy_weights`: only the positions self-play
                reaches
            episode_metrics_fn: (optional) metrics of an episode from its final
                rewards (one per player), e.g. `lambda rewards: {"draw":
                (rewards == 0).all()}`, logged each epoch as `episode_<name>`,
                their mean over the episodes that terminated (see
                `collection_metrics`). Must be compatible with `jax.jit`
            data_transform_fns: (optional) data transforms besides the identity
                (see `DataTransformFn`): training maps each sample through one
                drawn uniformly at random. Self-play stores positions as played
            play_every: (optional) self-play plays the moves whose searches are
                done every this many cycles (see `collect`). By default a full
                search's cycles (`Evaluator.search_cycles`), or
                with MCTS's playout cap randomization a fast search's, so that
                fast searches don't wait the full search's length for their
                moves. That has been observed 7-11% faster than every 5 cycles,
                at 64 iterations with fast searches of 16
            moves_at_once: when self-play plays moves, the evaluators' states of
                the environments that played move on this many at a time (see
                `map_where`). It doesn't change the results
            nn_state: (optional) `nn`'s state for stateful networks (e.g. with BatchNorm), from
                `eqx.nn.make_with_state`
            grad_accum_steps: split each training batch into this many micro-batches and apply
                one update with their gradients' mean: training holds one micro-batch's
                activations at a time. It must divide `train_batch_size`. Micro-batch i takes
                samples i, i + n, i + 2n, ... BatchNorm normalizes each micro-batch with its own
                statistics, and its running statistics take the micro-batches' mean
            validators: score the average each `validate_every` epochs, logged by the names
                they return
            validate_every: epochs between validations
            monitor: (optional) `seaglass.Monitor` to log metrics to, e.g.
                `core.monitoring.Monitor`; a run is created on the first `train_loop`, and later
                calls (e.g. continuing from `initial_state`) keep logging to it
            extra_config: (optional) extra config to record with the monitor's run
        """
        self.env_step_fn = env_step_fn
        self.env_init_fn = env_init_fn
        self.max_episode_steps = max_episode_steps
        self.state_to_nn_input_fn = state_to_nn_input_fn
        self.data_transform_fns = data_transform_fns
        self.batch_size = batch_size
        self.memory_buffer = memory_buffer
        self.evaluator = evaluator
        if (
            play_every is None
            and isinstance(evaluator, MCTS)
            and evaluator.pcr_fast_prob
        ):
            play_every = evaluator.pcr_fast_iterations + 1
        elif play_every is None:
            play_every = evaluator.search_cycles()
        assert play_every >= 1
        self.play_every = play_every
        assert collection_cycles_per_epoch >= 0
        assert collection_cycles_per_epoch % play_every == 0
        self.collection_cycles_per_epoch = collection_cycles_per_epoch
        assert moves_at_once >= 1
        self.moves_at_once = moves_at_once
        self.num_sampling_moves = num_sampling_moves
        self.random_move_prob = random_move_prob
        self.episode_metrics_fn = episode_metrics_fn
        # network and training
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
        # validation
        self.validators = tuple(validators)
        if validate_every < 1:
            raise ValueError(f"validate_every must be positive, got {validate_every}")
        self.validate_every = validate_every
        # monitor
        self.monitor = monitor
        self.extra_config = extra_config if extra_config is not None else {}

    def init_train_state(self) -> TrainState:
        """The training state from `nn` and `nn_state`, with a new optimizer state."""
        params = eqx.filter(self.nn, eqx.is_inexact_array)
        return TrainState(
            params=params,
            nn_state=self.nn_state,
            opt_state=self.optimizer.init(params),
            step=jnp.array(0, dtype=jnp.int32),
        )

    def get_config(self) -> dict:
        """The trainer's configuration, recorded with the monitor's run and saved states."""
        return {
            "batch_size": self.batch_size,
            "train_batch_size": self.train_batch_size,
            "collection_steps_per_epoch": self.collection_steps_per_epoch,
            "advance_every": self.advance_every,
            "train_steps_per_epoch": self.train_steps_per_epoch,
            "grad_accum_steps": self.grad_accum_steps,
            "max_episode_steps": self.max_episode_steps,
            "nn": self.nn.__class__.__name__,
            "nn_params": sum(
                x.size
                for x in jax.tree.leaves(eqx.filter(self.nn, eqx.is_inexact_array))
            ),
            "loss_fn": describe_fn(self.loss_fn),
            "optimizer": {k: _to_config(v) for k, v in self.hyperparams.items()}
            or None,
            "data_transforms": len(self.transform_fns),
            "average_epochs": self.average_epochs,
            "average_warmup": self.average_warmup,
            "average_norm_batches": self.average_norm_batches,
            "holdout_envs": self.holdout_envs,
            "holdout_positions": self.holdout_positions,
            "evaluator": self.evaluator.__class__.__name__,
            "evaluator_config": self.evaluator.get_config(),
            "exploration": self.exploration.get_config()
            if self.exploration is not None
            else None,
            "endgame_solve": self.endgame_solve.get_config()
            if self.endgame_solve is not None
            else None,
            "memory_buffer": self.memory_buffer.get_config(),
            "validators": [v.get_config() for v in self.validators],
            "validate_every": self.validate_every,
            "data_positions": self.data_positions,
            "data_pairs": self.data_pairs,
            "position_groups": list(self.position_groups),
        }

    # self-play

    def play_move(
        self, state: CollectionState, params: Any
    ) -> tuple[CollectionState, tuple[jax.Array, jax.Array, jax.Array]]:
        """Plays one environment's move if its search is done (see
        `Evaluator.search_done`): stores the position in the replay buffer if
        the evaluator `trains_on` it, assigns the outcome to the episode's
        positions when it terminates, and starts the next episode when it ends.
        If the search isn't done, the state is left as it is.

        It doesn't move the evaluator's state on: `collect` does that
        for the environments that played, from the returned (played, action,
        ended), and the state returned is as the search left it. Under vmap
        both cases are computed in every environment, but the replay buffer is
        written only where a move is played, rather than selected between
        whole buffers.
        """
        evaluator = self.evaluator
        done = evaluator.search_done(state.eval_state, state.cycles)
        # the others are played, and count towards their episode's length and
        # outcome, without being stored
        stored = done & evaluator.trains_on(state.eval_state)
        key, evaluate_key = jax.random.split(state.key)
        output = evaluator.search_output(
            evaluate_key,
            state.eval_state,
            state.env_state,
            state.metadata,
            params,
            self.env_step_fn,
        )
        search_value = evaluator.get_value(output.eval_state)
        if self.num_sampling_moves is not None or self.random_move_prob > 0:
            choose_key, key = jax.random.split(key)
            greedy_key, random_key, explore_key = jax.random.split(choose_key, 3)
            mask = state.metadata.action_mask
            action = output.action
            if self.num_sampling_moves is not None:
                weights = jnp.where(mask, output.policy_weights, -jnp.inf)
                best = mask & (weights == weights.max())
                greedy = jax.random.choice(
                    greedy_key, mask.shape[-1], p=best / best.sum()
                )
                sampling = state.metadata.step < self.num_sampling_moves
                action = jnp.where(sampling, action, greedy)
            if self.random_move_prob > 0:
                random_action = jax.random.choice(
                    random_key, mask.shape[-1], p=mask / mask.sum()
                )
                explore = jax.random.uniform(explore_key) < self.random_move_prob
                action = jnp.where(explore, random_action, action)
            output = replace(output, action=action)
        new_env_state, new_metadata = self.env_step_fn(state.env_state, output.action)
        terminated = new_metadata.terminated
        # `step` counts the steps taken so far: this is the episode's
        # `max_episode_steps`-th
        truncated = ~terminated & (new_metadata.step >= self.max_episode_steps)
        rewards = new_metadata.rewards
        new_env_state, new_metadata = jax.lax.cond(
            terminated | truncated,
            lambda _: self.env_init_fn(key),
            lambda _: (new_env_state, new_metadata),
            None,
        )
        terminated, truncated = done & terminated, done & truncated

        buffer_state = self.memory_buffer.add_experience(
            state=state.buffer_state,
            experience=BaseExperience(
                observation_nn=self.state_to_nn_input_fn(state.env_state),
                policy_mask=state.metadata.action_mask,
                policy_weights=output.policy_weights,
                # the episode's outcome replaces it; zeros, not `empty_like`: on
                # GPU that's uninitialized memory, which would stay in the
                # entries of truncated episodes
                reward=jnp.zeros_like(state.metadata.rewards),
                cur_player_id=state.metadata.cur_player_id,
                search_value=search_value,
            ),
            valid=stored,
        )
        buffer_state = where_tree(
            terminated,
            self.memory_buffer.assign_rewards(buffer_state, rewards),
            buffer_state,
        )
        # `truncated` is never set together with `terminated`
        buffer_state = where_tree(
            truncated, self.memory_buffer.truncate(buffer_state), buffer_state
        )
        episode_metrics = state.episode_metrics
        if self.episode_metrics_fn is not None:
            metrics = self.episode_metrics_fn(rewards)
            episode_metrics = {
                name: total
                + jnp.where(terminated, metrics[name], 0).astype(jnp.float32)
                for name, total in episode_metrics.items()
            }
        state = replace(
            state,
            # as `search_output` left it, which is as the search did (an
            # evaluator whose `search_output` does the search is done every
            # cycle, see `Evaluator.search_cycle`)
            eval_state=output.eval_state,
            env_state=where_tree(done, new_env_state, state.env_state),
            buffer_state=buffer_state,
            metadata=where_tree(done, new_metadata, state.metadata),
            episodes=state.episodes + terminated,
            moves=state.moves + done,
            episode_metrics=episode_metrics,
            cycles=jnp.where(done, 0, state.cycles),
        )
        return state, (done, output.action, terminated | truncated)

    def search(
        self,
        key: jax.Array,
        state: CollectionState,
        started: jax.Array,
        params: Any,
        num_cycles: int,
    ) -> tuple[CollectionState, jax.Array]:
        """Runs `num_cycles` search cycles in every environment, without
        playing any move, so they only write the evaluators' states, in place.

        An environment whose last move was played starts its next search here,
        before the cycles; `started` (the searches each environment has started
        so far) comes back counting it. Searches start only after moves are
        played, so starting them before the cycles, rather than in each (where
        under vmap it would be computed every cycle), loses nothing.
        """

        def search_env(
            key: jax.Array, state: CollectionState, started: jax.Array
        ) -> tuple[CollectionState, jax.Array]:
            starting = state.cycles == 0
            key = jnp.where(starting, jax.random.fold_in(key, started), state.key)
            evaluate_key = jax.random.split(key)[1]
            eval_state = self.evaluator.start_search(
                evaluate_key, state.eval_state, active=starting
            )
            # a search that is done goes on until its move is played: under
            # vmap, its cycle is computed anyway
            eval_state = jax.lax.fori_loop(
                0,
                num_cycles,
                lambda i, eval_state: self.evaluator.search_cycle(
                    evaluate_key,
                    eval_state,
                    state.cycles + i,
                    state.env_state,
                    state.metadata,
                    params,
                    self.env_step_fn,
                ),
                eval_state,
            )
            state = replace(
                state,
                eval_state=eval_state,
                key=key,
                cycles=state.cycles + num_cycles,
            )
            return state, started + starting

        return jax.vmap(search_env)(key, state, started)

    # `self` is static, hashing by identity. `state` is donated: it holds the
    # replay buffer, so self-play updates it in place rather than in a copy
    @partial(jax.jit, static_argnums=(0, 4), donate_argnames=("state",))
    def collect(
        self,
        key: jax.Array,
        state: CollectionState,
        params: Any,
        num_cycles: int,
    ) -> CollectionState:
        """Runs `num_cycles` cycles of self-play in every environment, a
        multiple of `play_every`, with the network's (parameters, network
        state) `params`. `state` is donated: its arrays are deleted.

        Every environment runs its search a cycle at a time (`search`), and
        every `play_every` cycles those whose searches are done play their
        moves (`play_move`); then the evaluators' states of the environments
        that played move on, `moves_at_once` at a time. With searches that all
        take a full search's cycles (`Evaluator.search_cycles`) and the default
        `play_every`, every environment plays a move per full search's cycles.
        """
        play_every = self.play_every
        assert num_cycles % play_every == 0

        def search_and_play(
            _: jax.Array, carry: tuple[CollectionState, jax.Array]
        ) -> tuple[CollectionState, jax.Array]:
            state, started = carry
            state, started = self.search(key, state, started, params, play_every)
            state, (done, action, ended) = jax.vmap(
                lambda s: self.play_move(s, params)
            )(state)
            # everything read from the evaluators' states (to play the moves),
            # then they move on in place: the barrier makes the loop that
            # writes them depend on every read. XLA otherwise copies the arrays
            # read to keep them for reads it doesn't order first (see
            # `Tree.set_child`)
            state, (done, action, ended) = jax.lax.optimization_barrier(
                (state, (done, action, ended))
            )
            # only where a move was played: under vmap, every state would be
            # read and written
            eval_state = map_where(
                self.evaluator.next_state,
                done,
                state.eval_state,
                action,
                ended,
                size=self.moves_at_once,
            )
            return replace(state, eval_state=eval_state), started

        # loops within a loop rather than a lax.cond every cycle, through which
        # XLA would copy the whole state (the trees and the replay buffer)
        state, _ = jax.lax.fori_loop(
            0,
            num_cycles // play_every,
            search_and_play,
            (state, jnp.zeros(key.shape[0], dtype=jnp.int32)),
        )
        return state

    def collection_metrics(
        self, before: CollectionStats, after: CollectionState
    ) -> dict:
        """Measures an epoch's self-play, from the counters `before` it and the
        state `after` it:
        - `moves`, `episodes`: moves played and episodes finished, in all
          environments
        - `episode_<name>`: with `episode_metrics_fn`, each metric's mean over
          those episodes, left out if none finished
        - `buffer_samples`: positions in the replay buffer training can sample
        """
        episodes = (after.episodes - before.episodes).sum()
        metrics = {
            "moves": (after.moves - before.moves).sum(),
            "episodes": episodes,
            "buffer_samples": self.memory_buffer.sample_mask(after.buffer_state).sum(),
        }
        if episodes > 0:
            for name, total in after.episode_metrics.items():
                change = (total - before.episode_metrics[name]).sum()
                metrics[f"episode_{name}"] = change / episodes
        return metrics

    # training

    def train_step(
        self, ts: TrainState, batch: BaseExperience
    ) -> tuple[TrainState, dict]:
        """One optimizer step on `batch`, in micro-batches of `micro_batch_size` samples (see
        `grad_accum_steps`). Returns the new state, and the loss function's metrics with
        `loss`, `grad_norm`, `weight_norm` and `update_ratio` (see `update_size_metrics`)."""
        nn = eqx.combine(ts.params, self.nn_static)
        grad_fn = eqx.filter_value_and_grad(self.loss_fn, has_aux=True)
        num_micro = jax.tree.leaves(batch)[0].shape[0] // self.micro_batch_size
        if num_micro == 1:
            (loss, (metrics, nn_state)), grads = grad_fn(nn, ts.nn_state, batch)
        else:
            loss, metrics, nn_state, grads = self.accumulate_grads(
                grad_fn, nn, ts.params, ts.nn_state, batch, num_micro
            )
        updates, opt_state = self.optimizer.update(grads, ts.opt_state, ts.params)
        metrics = {
            **metrics,
            **update_size_metrics(ts.params, updates),
            "loss": loss,
            "grad_norm": optax.tree.norm(grads).astype(jnp.float32),
        }
        ts = replace(
            ts,
            params=optax.apply_updates(ts.params, updates),
            nn_state=nn_state,
            opt_state=opt_state,
            step=ts.step + 1,
        )
        return ts, metrics

    def accumulate_grads(
        self,
        grad_fn: Callable,
        nn: eqx.Module,
        params: Any,
        nn_state: eqx.nn.State | None,
        batch: BaseExperience,
        n: int,
    ) -> tuple[jax.Array, dict, eqx.nn.State | None, Any]:
        """The loss and gradients of a batch in `n` micro-batches, one after another in a
        `jax.lax.scan` (see `grad_accum_steps`): their mean loss, mean metrics, mean network
        state (the last of non-float leaves, e.g. step counters) and mean gradients."""
        # micro-batch i is samples i, i + n, i + 2n, ...
        micro_batches = jax.tree.map(
            lambda x: x.reshape(x.shape[0] // n, n, *x.shape[1:]).swapaxes(0, 1),
            batch,
        )

        def micro_step(grads: Any, micro_batch: BaseExperience) -> tuple[Any, tuple]:
            (loss, (metrics, new_state)), micro_grads = grad_fn(
                nn, nn_state, micro_batch
            )
            grads = jax.tree.map(jnp.add, grads, micro_grads)
            return grads, (loss, metrics, new_state)

        grads, (losses, metrics, states) = jax.lax.scan(
            micro_step, jax.tree.map(jnp.zeros_like, params), micro_batches
        )
        nn_state = jax.tree.map(
            lambda x: x.mean(axis=0) if jnp.issubdtype(x.dtype, jnp.inexact) else x[-1],
            states,
        )
        return (
            losses.mean(),
            jax.tree.map(jnp.mean, metrics),
            nn_state,
            jax.tree.map(lambda g: g / n, grads),
        )

    @partial(jax.jit, static_argnums=(0, 4))
    def train_epoch(
        self,
        key: jax.Array,
        buffer_state: ReplayBufferState,
        train_state: TrainState,
        num_steps: int,
    ) -> tuple[TrainState, dict]:
        """`num_steps` training steps in one `jax.lax.scan`, each on a batch sampled without
        replacement from the positions training can sample (see `training_mask`), each sample
        mapped through a random data transform (see `data_transform_fns`). Returns the new
        state and the steps' metrics (see `reduce_step_metrics`)."""
        # the buffer doesn't change while training, so find which entries can be sampled once
        mask = self.training_mask(buffer_state)

        def step(
            carry: tuple[jax.Array, TrainState], _
        ) -> tuple[tuple[jax.Array, TrainState], dict]:
            key, ts = carry
            step_key, transform_key, key = jax.random.split(key, 3)
            indices = jnp.unravel_index(
                self.memory_buffer.sample_indices(
                    step_key, mask, self.train_batch_size
                ),
                mask.shape,
            )
            batch = jax.tree.map(lambda x: x[indices], buffer_state.buffer)
            batch = transform_randomly(transform_key, batch, self.transform_fns)
            ts, metrics = self.train_step(ts, batch)
            return (key, ts), metrics

        (_, train_state), metrics = jax.lax.scan(
            step, (key, train_state), length=num_steps
        )
        return train_state, reduce_step_metrics(metrics)

    def training_mask(self, buffer_state: ReplayBufferState) -> jax.Array:
        """The replay buffer entries training samples: those the buffer can sample (see
        `EpisodeReplayBuffer.sample_mask`), of the environments whose games aren't held out (see
        `holdout_envs`)."""
        return self.memory_buffer.sample_mask(buffer_state) & self.trained_envs[:, None]

    def can_train(self, buffer_state: ReplayBufferState) -> bool:
        """Whether training can sample a batch (see `training_mask`), on the host."""
        return int(self.training_mask(buffer_state).sum()) >= self.train_batch_size

    def resize_replay_buffer(
        self, state: CollectionState, capacity: int
    ) -> CollectionState:
        """A collection state's replay buffer at another capacity, between epochs: each
        environment keeps its newest entries, as many as fit (see
        `EpisodeReplayBuffer.resized`). Games in progress carry on, entries and all, and so do
        games waiting for exact solves. Done on the host: it takes about the host memory of the
        old buffer and the new one."""
        if capacity < 1:
            raise ValueError(f"capacity must be positive, got {capacity}")
        # with exact endgame labels, which waiting game each entry is: + 1, for the places left
        # empty to be none (-1)
        entry_games = (
            [_to_host(state.pending.entry_solve) + 1]
            if state.pending is not None
            else []
        )
        buffer_state, entry_games = EpisodeReplayBuffer(capacity).resized(
            jax.tree.map(_to_host, state.buffer_state), *entry_games
        )
        resized = replace(state, buffer_state=jax.tree.map(_to_device, buffer_state))
        if state.pending is not None:
            resized = replace(
                resized,
                pending=replace(
                    state.pending, entry_solve=_to_device(entry_games[0] - 1)
                ),
            )
        return resized

    # logging

    def log_metrics(self, metrics: dict, epoch: int):
        """Logs metrics to the console and the monitor."""
        metrics_str = {
            k: f"{number:.4f}"
            for k, v in metrics.items()
            if (number := to_number(v)) is not None
        }
        print(f"Epoch {epoch}: {metrics_str}")
        if self.monitor is not None:
            self.monitor.log(epoch, metrics)

    def set_activity(self, text: str | None, echo: bool = False) -> None:
        """Tells the monitor what the training loop is doing now, so the run's page can show
        what a slow step is busy with; with `echo`, prints it too."""
        if echo and text is not None:
            print(text, flush=True)
        if self.monitor is not None:
            self.monitor.activity(text)

    def init_collection_state(self, key: jax.Array) -> CollectionState:
        """Starts every environment's first episode, with an empty replay
        buffer. The first cycle of `collect` starts each environment's
        first search."""
        template_env_state, template = self.env_init_fn(jax.random.PRNGKey(0))
        buffer_state = self.memory_buffer.init(
            self.batch_size,
            BaseExperience(
                observation_nn=self.state_to_nn_input_fn(template_env_state),
                policy_mask=template.action_mask,
                policy_weights=jnp.zeros_like(template.action_mask, dtype=jnp.float32),
                reward=jnp.zeros_like(template.rewards),
                cur_player_id=template.cur_player_id,
                search_value=jnp.zeros((), dtype=jnp.float32),
            ),
        )
        eval_state = self.evaluator.init(template_embedding=template_env_state)
        episode_metrics = {}
        if self.episode_metrics_fn is not None:
            names = jax.eval_shape(self.episode_metrics_fn, template.rewards)
            episode_metrics = {
                name: jnp.zeros((self.batch_size,), dtype=jnp.float32) for name in names
            }
        env_init_key, _ = jax.random.split(key)
        # compiled, so that no two of the state's arrays are one array, as an
        # environment's eager init can return (e.g. its current player, in both
        # the state and the metadata): `collect` can't be donated the same
        # array twice
        env_state, metadata = jax.jit(jax.vmap(self.env_init_fn))(
            jax.random.split(env_init_key, self.batch_size)
        )
        return CollectionState(
            eval_state=jax.tree.map(
                lambda x: jnp.broadcast_to(x, (self.batch_size,) + x.shape), eval_state
            ),
            env_state=env_state,
            buffer_state=buffer_state,
            metadata=metadata,
            episodes=jnp.zeros((self.batch_size,), dtype=jnp.int32),
            moves=jnp.zeros((self.batch_size,), dtype=jnp.int32),
            episode_metrics=episode_metrics,
            key=jnp.zeros_like(jax.random.split(key, self.batch_size)),
            cycles=jnp.zeros((self.batch_size,), dtype=jnp.int32),
        )

    # the loop

    def train_loop(
        self,
        seed: int,
        num_epochs: int,
        initial_state: TrainLoopOutput | None = None,
        fork_from: str | None = None,
        fork_replay_buffer: bool = True,
    ) -> TrainLoopOutput:
        """Runs the training loop until `num_epochs` epochs are done, counting those of a run
        continued from `initial_state`. Each epoch (see `Trainer`):

        1. the weight average moves toward the network's weights, and gets its own network
           state (see `average_norm_state`)
        2. self-play plays with it (see `collect_steps`)
        3. with `endgame_solve`, the solves of the positions waiting at the end of the last
           epoch's self-play, which ran on a host thread meanwhile, are waited for and
           labelled, and this epoch's start. While the buffer can't sample a batch (a new
           run's first epoch, whose games nearly all stopped for solves), those are waited
           for too
        4. self-play's metrics are logged (see `collection_metrics`, `solve_summary`,
           `data_metrics`)
        5. the network trains `train_steps_per_epoch` steps, if the buffer can sample a batch,
           and their metrics are logged
        6. with `holdout_envs`, the average's memorization metrics are logged (see
           `holdout_metrics`)
        7. every `validate_every` epochs (or a validator's own `every`), the average's
           validation metrics are logged
        8. the average's weights are saved (see `save_weights_every`), then the whole state
           (see `save_state_every`, `save_state_at`), and `epoch_seconds`, the epoch's wall
           time, is logged. With `save_raw_every`, the network's own weights are saved as the
           epoch starts

        A network whose optimizer state comes from a saved state trains with this trainer's
        injected hyperparameters (see `with_fixed_hyperparams`).

        Args:
            seed: rng seed of a new run (unused with `initial_state`, whose rng goes on)
            num_epochs: epochs to run to, counting those done before
            initial_state: (optional) a state to continue, from `resume` or `branch`. Its
                collection state is donated to self-play, so it can't be used afterwards
            fork_from: (optional) a saved state, or a directory to take the newest from, to
                fork a new run from (see `fork`). Not with `initial_state`
            fork_replay_buffer: with `fork_from`, start with its replay buffer (default), or an
                empty one

        Returns:
            TrainLoopOutput: the state, to continue the run from
        """
        if initial_state is not None and fork_from is not None:
            raise ValueError("pass initial_state or fork_from, not both")
        key = jax.random.PRNGKey(seed)
        if initial_state is not None:
            state = initial_state
        elif fork_from is not None:
            fork_from = latest_state_path(fork_from)
            self.set_activity(f"loading {fork_from}", echo=True)
            state = self.fork(fork_from, key, fork_replay_buffer)
        else:
            self.parent = None
            init_key, key = jax.random.split(key)
            train_state = self.init_train_state()
            state = TrainLoopOutput(
                collection_state=self.init_collection_state(init_key),
                train_state=train_state,
                average=jax.tree.map(jnp.copy, train_state.params),
                key=key,
            )
        if self.monitor is not None:
            self.monitor.start(
                config={
                    **self.get_config(),
                    "run": {"seed": seed, "num_epochs": num_epochs},
                    **({"parent": self.parent} if self.parent is not None else {}),
                    **self.extra_config,
                },
                # the last epoch
                total=num_epochs - 1,
            )
        try:
            output = self._train_loop(state, num_epochs)
        except BaseException as e:
            if self.monitor is not None:
                self.monitor.finish(
                    "stopped" if isinstance(e, KeyboardInterrupt) else "crashed"
                )
            raise
        if self.monitor is not None:
            self.monitor.finish()
        return output

    def _train_loop(self, state: TrainLoopOutput, num_epochs: int) -> TrainLoopOutput:
        collection_state = state.collection_state
        train_state = self.with_fixed_hyperparams(state.train_state)
        average, averaged = state.average, state.averaged
        key, cur_epoch = state.key, state.cur_epoch
        # exact endgame labels' solver, on a thread of its own, and the solve in progress: of
        # the positions waiting at the end of the last self-play, for after the next
        solver = ThreadPoolExecutor(1) if self.endgame_solve is not None else None
        solving = None
        if solver is not None:
            assert collection_state.pending is not None
            solving = solver.submit(
                self.solve_waiting, jax.tree.map(np.asarray, collection_state.pending)
            )
        try:
            while cur_epoch < num_epochs:
                started = time.perf_counter()
                if (
                    self.save_raw_every is not None
                    and cur_epoch % self.save_raw_every == 0
                ):
                    self.save_weights(
                        (train_state.params, train_state.nn_state),
                        cur_epoch,
                        self.raw_dir,
                    )
                # 1. the weight average, with its own network state
                share = average_share(
                    averaged, self.average_epochs, self.average_warmup
                )
                average = _move_average(average, train_state.params, jnp.float32(share))
                averaged += 1
                average_state = self.average_norm_state(
                    jax.random.fold_in(key, AVERAGE_NORM_SALT),
                    collection_state.buffer_state,
                    average,
                )
                params = (
                    average,
                    train_state.nn_state if average_state is None else average_state,
                )
                # 2. self-play, with the average
                self.set_activity(f"epoch {cur_epoch}: self-play")
                before = CollectionStats.of(collection_state)
                collect_key, key = jax.random.split(key)
                collection_state = self.collect_steps(
                    jax.random.split(collect_key, self.batch_size),
                    collection_state,
                    params,
                    self.collection_steps_per_epoch,
                )
                # 3. the last epoch's exact solves
                solve_metrics: dict[str, jax.Array] = {}
                if solver is not None and solving is not None:
                    self.set_activity(f"epoch {cur_epoch}: waiting for solves")
                    solved = [solving.result()]
                    collection_state = self.label_solved_games(
                        collection_state, solved[0]
                    )
                    assert collection_state.pending is not None
                    solving = solver.submit(
                        self.solve_waiting,
                        jax.tree.map(np.asarray, collection_state.pending),
                    )
                    if not self.can_train(collection_state.buffer_state):
                        self.set_activity(f"epoch {cur_epoch}: solving")
                        solved.append(solving.result())
                        collection_state = self.label_solved_games(
                            collection_state, solved[-1]
                        )
                        assert collection_state.pending is not None
                        solving = solver.submit(
                            self.solve_waiting,
                            jax.tree.map(np.asarray, collection_state.pending),
                        )
                    solve_metrics = solve_summary(solved)
                # 4. self-play's metrics
                data_key, key = jax.random.split(key)
                self.log_metrics(
                    {
                        **self.collection_metrics(before, collection_state),
                        **solve_metrics,
                        **self.data_metrics(
                            data_key, before, collection_state.buffer_state, params
                        ),
                    },
                    cur_epoch,
                )
                # 5. training
                if self.train_steps_per_epoch and self.can_train(
                    collection_state.buffer_state
                ):
                    self.set_activity(f"epoch {cur_epoch}: training")
                    train_key, key = jax.random.split(key)
                    train_state, train_metrics = self.train_epoch(
                        train_key,
                        collection_state.buffer_state,
                        train_state,
                        self.train_steps_per_epoch,
                    )
                    self.log_metrics(train_metrics, cur_epoch)
                elif self.train_steps_per_epoch:
                    print(
                        f"epoch {cur_epoch}: the replay buffer can't sample a batch yet, "
                        "no training",
                        flush=True,
                    )
                # 6. memorization
                if self.holdout_envs:
                    holdout_key, key = jax.random.split(key)
                    holdout = self.holdout_metrics(
                        holdout_key, collection_state.buffer_state, params
                    )
                    if holdout:
                        self.log_metrics(holdout, cur_epoch)
                # 7. validation, of the average
                due = [
                    validator
                    for validator in self.validators
                    if cur_epoch % getattr(validator, "every", self.validate_every) == 0
                ]
                if due:
                    self.set_activity(f"epoch {cur_epoch}: validation")
                    validation = {
                        name: value
                        for validator in due
                        for name, value in validator(params).items()
                    }
                    self.log_metrics(validation, cur_epoch)
                # 8. saves
                if (
                    self.save_weights_every is not None
                    and cur_epoch % self.save_weights_every == 0
                ):
                    self.set_activity(f"epoch {cur_epoch}: saving weights")
                    self.save_weights(params, cur_epoch)
                cur_epoch += 1
                if self.should_save_state(cur_epoch):
                    self.set_activity(
                        f"epoch {cur_epoch - 1}: saving the training state"
                    )
                    self.save_state(
                        TrainLoopOutput(
                            collection_state=collection_state,
                            train_state=train_state,
                            average=average,
                            key=key,
                            averaged=averaged,
                            cur_epoch=cur_epoch,
                        )
                    )
                # the epoch's wall time, self-play, solves, training, probes and saves
                self.log_metrics(
                    {"epoch_seconds": time.perf_counter() - started}, cur_epoch - 1
                )
        finally:
            if solver is not None:
                solver.shutdown(wait=False, cancel_futures=True)
        return TrainLoopOutput(
            collection_state=collection_state,
            train_state=train_state,
            average=average,
            key=key,
            averaged=averaged,
            cur_epoch=cur_epoch,
        )
