import inspect
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from functools import partial
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import optax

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
    StateToNNInputFn,
    StepMetadata,
    TrainState,
)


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


class Trainer:
    """Trains a network by AlphaZero's loop: self-play with `evaluator` stores
    the positions it plays in a replay buffer, which training samples.

    Self-play runs `batch_size` environments at once, a search cycle at a time
    (see `collect`), so that environments at different points of their
    searches evaluate the network together. Each epoch of `train_loop` runs
    self-play, then training, then (every `measure_every` epochs) the example's
    own measurement of the network.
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
        loss_fn: Callable,
        optimizer: optax.GradientTransformation,
        num_sampling_moves: int | None = None,
        random_move_prob: float = 0.0,
        episode_metrics_fn: Callable[[jax.Array], dict[str, jax.Array]] | None = None,
        data_transform_fns: Sequence[DataTransformFn] = (),
        play_every: int | None = None,
        moves_at_once: int = 32,
        nn_state: eqx.nn.State | None = None,
        grad_accum_steps: int = 1,
        measure_fn: Callable[[Any], dict[str, jax.Array]] | None = None,
        measure_every: int = 1,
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
            train_steps_per_epoch: training steps each epoch. An epoch whose
                replay buffer can't yet sample a batch (e.g. the first, if few
                episodes finish in it) doesn't train
            nn: the network, an equinox module (see `apply_nn`); training
                starts from its floating point arrays
            loss_fn: (nn, nn_state, batch) -> (loss, (metrics, nn_state)), e.g.
                `alphazero_loss`; its metrics are logged each epoch, their
                means over the epoch's steps
            optimizer: an optax optimizer of the network's floating point arrays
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
            nn_state: (optional) `nn`'s state for stateful networks (e.g. with
                BatchNorm), from `eqx.nn.make_with_state`
            grad_accum_steps: training splits each batch into this many
                micro-batches, run one after another, and takes one step with
                their gradients' mean, so that it holds one micro-batch's
                activations at a time. Must divide `train_batch_size`.
                Micro-batch i takes samples i, i + n, i + 2n, ... BatchNorm
                normalizes each micro-batch with its own statistics, and its
                running statistics take the micro-batches' mean
            measure_fn: (optional) measures the network, e.g. by its episodes
                against a fixed opponent: called every `measure_every` epochs,
                from the first, with the (parameters, network state) the epoch
                trained, which the next epoch's self-play plays (unchanged if it
                didn't train), it returns metrics by name, which are logged as
                they're named
            measure_every: epochs between measurements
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
        self.nn = nn
        self.nn_static = eqx.filter(nn, eqx.is_inexact_array, inverse=True)
        self.nn_state = nn_state
        self.loss_fn = loss_fn
        self.optimizer = optimizer
        self.train_batch_size = train_batch_size
        self.train_steps_per_epoch = train_steps_per_epoch
        assert grad_accum_steps >= 1 and train_batch_size % grad_accum_steps == 0
        self.grad_accum_steps = grad_accum_steps
        self.measure_fn = measure_fn
        assert measure_every >= 1
        self.measure_every = measure_every

    def get_config(self) -> dict:
        """Describes the trainer's settings, e.g. for a run's records. The loss
        function is described by its name and keyword arguments, with their
        defaults and any a `functools.partial` sets, and the evaluator by its
        own `get_config`."""
        loss_fn, keywords = self.loss_fn, {}
        while isinstance(loss_fn, partial):
            keywords = {**loss_fn.keywords, **keywords}
            loss_fn = loss_fn.func
        defaults = {
            p.name: p.default
            for p in inspect.signature(loss_fn).parameters.values()
            if p.default is not inspect.Parameter.empty
        }
        return {
            "batch_size": self.batch_size,
            "train_batch_size": self.train_batch_size,
            "collection_cycles_per_epoch": self.collection_cycles_per_epoch,
            "play_every": self.play_every,
            "train_steps_per_epoch": self.train_steps_per_epoch,
            "grad_accum_steps": self.grad_accum_steps,
            "max_episode_steps": self.max_episode_steps,
            "nn": self.nn.__class__.__name__,
            "nn_params": sum(
                x.size
                for x in jax.tree.leaves(eqx.filter(self.nn, eqx.is_inexact_array))
            ),
            "loss_fn": {
                "name": getattr(loss_fn, "__name__", str(loss_fn)),
                **defaults,
                **keywords,
            },
            "data_transforms": len(self.data_transform_fns),
            "evaluator": self.evaluator.__class__.__name__,
            "evaluator_config": self.evaluator.get_config(),
            "num_sampling_moves": self.num_sampling_moves,
            "random_move_prob": self.random_move_prob,
            "memory_buffer_capacity": self.memory_buffer.capacity,
            "measure_every": self.measure_every,
        }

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

    def train_step(
        self, ts: TrainState, batch: BaseExperience
    ) -> tuple[TrainState, dict]:
        """Takes one optimizer step on `batch`, with the mean gradients of its
        `grad_accum_steps` micro-batches (see `Trainer`). The metrics are the
        loss function's, with `loss` and `grad_norm`, the gradients' global
        norm before the optimizer."""
        nn = eqx.combine(ts.params, self.nn_static)
        grad_fn = eqx.filter_value_and_grad(self.loss_fn, has_aux=True)
        n = self.grad_accum_steps
        if n == 1:
            (loss, (metrics, nn_state)), grads = grad_fn(nn, ts.nn_state, batch)
        else:
            # micro-batch i is samples i, i + n, i + 2n, ...
            micro_batches = jax.tree.map(
                lambda x: x.reshape(x.shape[0] // n, n, *x.shape[1:]).swapaxes(0, 1),
                batch,
            )

            def micro_step(
                grads: Any, micro_batch: BaseExperience
            ) -> tuple[Any, tuple]:
                (loss, (metrics, new_state)), micro_grads = grad_fn(
                    nn, ts.nn_state, micro_batch
                )
                grads = jax.tree.map(jnp.add, grads, micro_grads)
                return grads, (loss, metrics, new_state)

            grads, (losses, metrics, states) = jax.lax.scan(
                micro_step, jax.tree.map(jnp.zeros_like, ts.params), micro_batches
            )
            loss = losses.mean()
            metrics = jax.tree.map(jnp.mean, metrics)
            # the last of non-float leaves, e.g. step counters
            nn_state = jax.tree.map(
                lambda x: (
                    x.mean(axis=0) if jnp.issubdtype(x.dtype, jnp.inexact) else x[-1]
                ),
                states,
            )
            grads = jax.tree.map(lambda g: g / n, grads)
        updates, opt_state = self.optimizer.update(grads, ts.opt_state, ts.params)
        metrics = {
            **metrics,
            "loss": loss,
            "grad_norm": optax.tree.norm(grads).astype(jnp.float32),
        }
        ts = replace(
            ts,
            params=optax.apply_updates(ts.params, updates),
            nn_state=nn_state,
            opt_state=opt_state,
        )
        return ts, metrics

    @partial(jax.jit, static_argnums=(0, 4))
    def train_epoch(
        self,
        key: jax.Array,
        buffer_state: ReplayBufferState,
        train_state: TrainState,
        num_steps: int,
    ) -> tuple[TrainState, dict]:
        """Runs `num_steps` training steps (`train_step`) in one `jax.lax.scan`,
        each on a batch drawn without replacement from the entries the buffer
        can sample, which must be at least a batch, each sample mapped through a
        random data transform (see `data_transform_fns`).

        The metrics are the steps' means, and what a mean hides, spikes that
        can come before training diverges:
        - `grad_norm_max`, `grad_norm_median`: the largest and the median of
          the steps' gradient norms, and `grad_norm_spike`, their ratio
        - `loss_spike`: the largest step's loss over the median step's
        - `nonfinite_steps`: the steps whose loss or gradient norm wasn't finite
        """
        # the buffer doesn't change while training: its sampleable entries once
        mask = self.memory_buffer.sample_mask(buffer_state)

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
            batch = transform_randomly(transform_key, batch, self.data_transform_fns)
            ts, metrics = self.train_step(ts, batch)
            return (key, ts), metrics

        (_, train_state), metrics = jax.lax.scan(
            step, (key, train_state), length=num_steps
        )
        grad_norm, loss = metrics["grad_norm"], metrics["loss"]
        median = jnp.median(grad_norm)
        return train_state, {
            **{name: jnp.mean(values) for name, values in metrics.items()},
            "grad_norm_max": jnp.max(grad_norm),
            "grad_norm_median": median,
            "grad_norm_spike": jnp.max(grad_norm) / jnp.maximum(median, 1e-12),
            "loss_spike": jnp.max(loss) / jnp.maximum(jnp.median(loss), 1e-12),
            "nonfinite_steps": jnp.sum(
                ~(jnp.isfinite(loss) & jnp.isfinite(grad_norm))
            ).astype(jnp.float32),
        }

    def log_metrics(self, metrics: dict, epoch: int) -> None:
        """Prints an epoch's metrics, scalars, to 4 decimals."""
        metrics_str = {k: f"{float(v):.4f}" for k, v in metrics.items()}
        print(f"Epoch {epoch}: {metrics_str}")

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

    def train_loop(
        self, seed: int, num_epochs: int
    ) -> tuple[CollectionState, TrainState]:
        """Trains `nn` for `num_epochs` epochs from its parameters, with a new
        optimizer state and an empty replay buffer, and returns the last
        collection state (with the replay buffer) and train state. Each epoch:

        1. self-play runs `collection_cycles_per_epoch` cycles (`collect`) with
           the network's weights, and its metrics are logged (see
           `collection_metrics`)
        2. if the buffer can sample a batch, the network trains
           `train_steps_per_epoch` steps (`train_epoch`), and their metrics
           are logged
        3. every `measure_every` epochs, `measure_fn`'s metrics of the weights
           the epoch trained, which the next epoch plays, are logged
        4. `epoch_seconds`, the epoch's wall time, is logged
        """
        init_key, key = jax.random.split(jax.random.PRNGKey(seed))
        collection_state = self.init_collection_state(init_key)
        params = eqx.filter(self.nn, eqx.is_inexact_array)
        train_state = TrainState(
            params=params,
            nn_state=self.nn_state,
            opt_state=self.optimizer.init(params),
        )
        for epoch in range(num_epochs):
            started = time.perf_counter()
            before = CollectionStats.of(collection_state)
            collect_key, key = jax.random.split(key)
            collection_state = self.collect(
                jax.random.split(collect_key, self.batch_size),
                collection_state,
                (train_state.params, train_state.nn_state),
                self.collection_cycles_per_epoch,
            )
            metrics = self.collection_metrics(before, collection_state)
            self.log_metrics(metrics, epoch)
            if metrics["buffer_samples"] >= self.train_batch_size:
                train_key, key = jax.random.split(key)
                train_state, metrics = self.train_epoch(
                    train_key,
                    collection_state.buffer_state,
                    train_state,
                    self.train_steps_per_epoch,
                )
                self.log_metrics(metrics, epoch)
            else:
                print(
                    f"epoch {epoch}: the replay buffer can't sample a batch yet, "
                    "no training",
                    flush=True,
                )
            if self.measure_fn is not None and epoch % self.measure_every == 0:
                params = (train_state.params, train_state.nn_state)
                self.log_metrics(self.measure_fn(params), epoch)
            self.log_metrics({"epoch_seconds": time.perf_counter() - started}, epoch)
        return collection_state, train_state
