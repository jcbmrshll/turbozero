from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from functools import partial
from typing import Any

import jax
import jax.numpy as jnp

from turbozero.evaluators.evaluator import Evaluator
from turbozero.evaluators.mcts.mcts import MCTS
from turbozero.memory.replay_memory import (
    BaseExperience,
    EpisodeReplayBuffer,
    ReplayBufferState,
)
from turbozero.memory.transform_utils import DataTransformFn
from turbozero.pytree_utils import map_where, where_tree
from turbozero.types import (
    EnvInitFn,
    EnvStepFn,
    StateToNNInputFn,
    StepMetadata,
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
    searches evaluate the network together.
    """

    def __init__(
        self,
        batch_size: int,
        evaluator: Evaluator,
        memory_buffer: EpisodeReplayBuffer,
        max_episode_steps: int,
        env_step_fn: EnvStepFn,
        env_init_fn: EnvInitFn,
        state_to_nn_input_fn: StateToNNInputFn,
        collection_steps_per_epoch: int | None = None,
        collection_cycles_per_epoch: int | None = None,
        num_sampling_moves: int | None = None,
        random_move_prob: float = 0.0,
        episode_metrics_fn: Callable[[jax.Array], dict[str, jax.Array]] | None = None,
        data_transform_fns: Sequence[DataTransformFn] = (),
        play_every: int | None = None,
        moves_at_once: int = 32,
    ):
        """
        Args:
            batch_size: self-play's environments
            evaluator: self-play's search
            memory_buffer: the replay buffer
            max_episode_steps: episodes still running after this many steps are
                truncated: their positions are discarded, and they don't count
                as episodes
            env_step_fn: (env_state, action) -> (new_env_state, metadata)
            env_init_fn: key -> (env_state, metadata)
            state_to_nn_input_fn: an environment state as the network's input,
                stored in the replay buffer
            collection_steps_per_epoch: self-play's compute per environment
                each epoch, in moves: as many search cycles as this many moves'
                searches take at most. Give this or `collection_cycles_per_epoch`
            collection_cycles_per_epoch: self-play's compute per environment
                each epoch, in search cycles (see `collect`). A multiple of
                `play_every` keeps every epoch's searches in step: otherwise each
                epoch ends with a shorter chunk of cycles, whose searches the next
                epoch's first play plays late, and with the next epoch's weights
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
        """
        self.env_step_fn = env_step_fn
        self.env_init_fn = env_init_fn
        self.max_episode_steps = max_episode_steps
        self.state_to_nn_input_fn = state_to_nn_input_fn
        self.data_transform_fns = data_transform_fns
        self.batch_size = batch_size
        self.memory_buffer = memory_buffer
        self.evaluator = evaluator
        if (collection_steps_per_epoch is None) == (
            collection_cycles_per_epoch is None
        ):
            raise ValueError(
                "give one of collection_steps_per_epoch and collection_cycles_per_epoch"
            )
        if collection_cycles_per_epoch is None:
            assert collection_steps_per_epoch is not None
            collection_cycles_per_epoch = (
                collection_steps_per_epoch * evaluator.search_cycles()
            )
        if collection_cycles_per_epoch < 0:
            raise ValueError(
                f"self-play's compute can't be negative, got "
                f"{collection_cycles_per_epoch} cycles"
            )
        self.collection_cycles_per_epoch = collection_cycles_per_epoch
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
        assert moves_at_once >= 1
        self.moves_at_once = moves_at_once
        self.num_sampling_moves = num_sampling_moves
        self.random_move_prob = random_move_prob
        self.episode_metrics_fn = episode_metrics_fn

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
        keys: jax.Array,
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
            keys: jax.Array, state: CollectionState, started: jax.Array
        ) -> tuple[CollectionState, jax.Array]:
            starting = state.cycles == 0
            key = jnp.where(starting, keys[started], state.key)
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

        return jax.vmap(search_env)(keys, state, started)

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
        """Runs `num_cycles` cycles of self-play in every environment, with the
        network's (parameters, network state) `params`. `state` is donated:
        its arrays are deleted.

        Every environment runs its search a cycle at a time (`search`), and
        every `play_every` cycles those whose searches are done play their
        moves (`play_move`); then the evaluators' states of the environments
        that played move on, `moves_at_once` at a time. With searches that all
        take a full search's cycles (`Evaluator.search_cycles`) and the default
        `play_every`, every environment plays a move per full search's cycles.
        """
        if num_cycles == 0:
            return state
        play_every = self.play_every
        batch = key.shape[0]
        keys = jax.vmap(lambda k: jax.random.split(k, num_cycles))(key)

        def search_and_play(
            _: jax.Array, carry: tuple[CollectionState, jax.Array]
        ) -> tuple[CollectionState, jax.Array]:
            state, started = carry
            state, started = self.search(keys, state, started, params, play_every)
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
        state, started = jax.lax.fori_loop(
            0,
            num_cycles // play_every,
            search_and_play,
            (state, jnp.zeros(batch, dtype=jnp.int32)),
        )
        if num_cycles % play_every:
            state, started = self.search(
                keys, state, started, params, num_cycles % play_every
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
