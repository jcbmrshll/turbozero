from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from functools import partial
from typing import Any

import jax
import jax.numpy as jnp

from turbozero.evaluators.evaluator import Evaluator
from turbozero.memory.replay_memory import (
    BaseExperience,
    EpisodeReplayBuffer,
    ReplayBufferState,
)
from turbozero.memory.transform_utils import DataTransformFn
from turbozero.pytree_utils import map_where, where_tree
from turbozero.training.exploration import Exploration
from turbozero.types import (
    EnvInitFn,
    EnvStepFn,
    StateToNNInputFn,
    StepMetadata,
)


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


@dataclass(frozen=True)
class CollectionStats:
    """The counters of a collection state that `Trainer.collection_metrics` compares across an
    epoch's self-play: copies, which outlive the state donated to `Trainer.collect_steps`."""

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
    """AlphaZero's training loop: self-play with the network, training on the replay buffer."""

    def __init__(
        self,
        batch_size: int,
        collection_steps_per_epoch: int,
        evaluator: Evaluator,
        memory_buffer: EpisodeReplayBuffer,
        max_episode_steps: int,
        env_step_fn: EnvStepFn,
        env_init_fn: EnvInitFn,
        state_to_nn_input_fn: StateToNNInputFn,
        exploration: Exploration | None = None,
        episode_metrics_fn: Callable[[jax.Array], dict[str, jax.Array]] | None = None,
        data_transform_fns: Sequence[DataTransformFn] = (),
        advance_every: int | None = None,
        moves_at_once: int = 32,
    ):
        """
        Args:
            batch_size: self-play environments
            collection_steps_per_epoch: self-play moves' compute per environment each epoch
                (see `collect_steps`)
            evaluator: self-play's search
            memory_buffer: the replay buffer
            max_episode_steps: self-play games still running after this many moves are
                truncated and their positions discarded
            env_step_fn: (env_state, action) -> (new_env_state, metadata)
            env_init_fn: (key) -> (env_state, metadata)
            state_to_nn_input_fn: an environment state as the network takes it
            exploration: (optional) chooses the move self-play plays from the search's output,
                e.g. sampling from its policy early in the game (see turbozero.training.exploration).
                The search's policy stays the training target
            episode_metrics_fn: (optional) metrics of a finished episode from its final rewards
                (one per player), e.g. `lambda rewards: {"draw": (rewards == 0).all()}`, logged
                each epoch as `episode_<name>`, their mean over the episodes finished. Must be
                compatible with `jax.jit`
            data_transform_fns: (optional) data transforms (e.g. a board's rotations and
                reflections, see `turbozero.memory.replay_memory.DataTransformFn`) besides the
                identity. Training maps each sample through one drawn uniformly at random.
            advance_every: (optional) self-play plays the moves whose searches are done every
                this many cycles (see `collect_steps`); by default the evaluator's
                `search_cycles`. With searches of varying lengths, a few cycles balance the
                cost of a check against a search waiting for it: about sqrt(2 * mean search
                cycles * cost of a check / cost of a cycle)
            moves_at_once: when self-play plays moves, the evaluator's states (e.g. the search
                trees) of the environments that played move on this many at a time (see
                `turbozero.pytree.map_where`). Doesn't change the results
        """
        # environment
        self.env_step_fn = env_step_fn
        self.env_init_fn = env_init_fn
        self.max_episode_steps = max_episode_steps
        self.template_env_state, _ = env_init_fn(jax.random.PRNGKey(0))
        # network and training
        self.state_to_nn_input_fn = state_to_nn_input_fn
        self.transform_fns = data_transform_fns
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
        self.episode_metrics_fn = episode_metrics_fn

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
        if self.exploration is not None:
            choose_key, key = jax.random.split(key)
            output = replace(
                output,
                action=self.exploration.choose_action(
                    choose_key, output, state.metadata
                ),
            )
        new_env_state, new_metadata = self.env_step_fn(state.env_state, output.action)
        terminated = new_metadata.terminated
        # `step` counts the steps taken so far, so this is the episode's `max_steps`-th step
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
                # its game's result replaces it; zeros, not `empty_like`: on GPU that's
                # uninitialized memory, which stays in the entries of games set aside or cut off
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
            eval_state=output.eval_state,
            env_state=where_tree(done, new_env_state, state.env_state),
            buffer_state=buffer_state,
            metadata=where_tree(done, new_metadata, state.metadata),
            episodes=state.episodes + terminated,
            moves=state.moves + done,
            episode_metrics=self.add_episode_metrics(
                state.episode_metrics, rewards, terminated
            ),
            search_cycles=jnp.where(done, 0, state.search_cycles),
        )
        return state, (done, output.action, terminated | truncated)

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

        Args:
            before: the collection state's counters before the epoch's self-play
            after: the collection state after it
        """
        episodes = (after.episodes - before.episodes).sum()
        total = self.memory_buffer.sample_mask(after.buffer_state).sum()
        metrics = {
            "moves": (after.moves - before.moves).sum(),
            "episodes": episodes,
            "buffer_samples": total,
        }
        if episodes > 0:
            for name, total_after in after.episode_metrics.items():
                change = (total_after - before.episode_metrics[name]).sum()
                metrics[f"episode_{name}"] = change / episodes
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
        tree = self.evaluator.init(template_embedding=self.template_env_state)
        return jax.tree.map(
            lambda x: jnp.broadcast_to(x, (self.batch_size,) + x.shape), tree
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

    def init_collection_state(self, key: jax.Array) -> CollectionState:
        """A new collection state: new games and an empty replay buffer."""
        buffer_state = self.memory_buffer.init(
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
        )
