from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace

import jax
import jax.numpy as jnp
import numpy as np
from jax.typing import ArrayLike


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class BaseExperience:
    """Experience data structure. Stores a training sample.

    Attributes:
        reward: reward for each player in the episode this sample belongs to
        policy_weights: policy weights
        policy_mask: mask for policy weights (mask out invalid/illegal actions)
        observation_nn: observation for neural network input
        cur_player_id: current player id
        search_value: the search's value of the position, for the player to move (for a position
            played in self-play, the root value of the search that chose its move)
        score: (optional) each player's final score in the episode (e.g. its disc margin), NaN
            where it isn't known (e.g. a position labelled by a win/draw/loss solve): the
            targets of a score head (see `Trainer`'s `score_targets`). None for a buffer that
            doesn't store them
    """

    reward: jax.Array
    policy_weights: jax.Array
    policy_mask: jax.Array
    observation_nn: jax.Array
    cur_player_id: jax.Array
    search_value: jax.Array
    score: jax.Array | None = None


# a data transform (e.g. one of a board's symmetries): maps an experience, without batch
# dimensions, to another as valid, e.g. the board rotated with its policy target and legal actions
# to match. The value targets (`reward`, `search_value`, `score`) and `cur_player_id` stay as
# they are.
DataTransformFn = Callable[[BaseExperience], BaseExperience]


def transform_randomly(
    key: jax.Array,
    experiences: BaseExperience,
    transform_fns: Sequence[DataTransformFn],
) -> BaseExperience:
    """Maps each of a batch of experiences through a transform drawn uniformly at random, and
    independently for each, from the identity and `transform_fns`.

    Args:
        key: rng
        experiences: experiences, with a leading batch dimension
        transform_fns: the transforms besides the identity (e.g. a board's other symmetries)

    Returns:
        BaseExperience: the transformed experiences
    """
    if not transform_fns:
        return experiences
    branches = [lambda e: e, *transform_fns]
    choice = jax.random.randint(
        key, experiences.reward.shape[:1], 0, len(branches), dtype=jnp.int32
    )
    return jax.vmap(lambda c, e: jax.lax.switch(c, branches, e))(choice, experiences)


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class ReplayBufferState:
    """State of the replay buffer.

    Stores objects stored in the buffer and metadata used to determine where to store
    the next object, as well as which objects are valid to sample from.

    Attributes:
        next_idx: index where the next experience will be stored
        episode_start_idx: index where the current episode started, samples are placed in order
        buffer: buffer of experiences
        populated: mask for populated buffer indices
        has_reward: mask for buffer indices that have been assigned a reward
            - we store samples from in-progress episodes, but don't want to be able to sample them
              until the episode is complete
    """

    next_idx: jax.Array
    episode_start_idx: jax.Array
    buffer: BaseExperience
    populated: jax.Array
    has_reward: jax.Array


def buffer_capacity(state: ReplayBufferState) -> int:
    """The capacity of a replay buffer state: its entries per environment."""
    return state.populated.shape[-1]


class EpisodeReplayBuffer:
    """Replay buffer, stores trajectories from episodes for training.

    Compatible with `jax.jit` and `jax.vmap`.

    `capacity` is that of the states `init` makes. Every other method takes the capacity of the
    state it's given (see `buffer_capacity`), so it works on a state of any capacity, e.g. one
    `resized` to another.

    With a `window`, only each environment's newest `window` entries can be sampled, as if the
    buffer held only that many; the older ones stay stored. So a run can widen its window at
    once, onto entries it already has, rather than waiting for a bigger buffer to fill.
    """

    def __init__(self, capacity: int, window: int | None = None):
        """Initializes an EpisodeReplayBuffer.

        Args:
            capacity: number of experiences to store in the buffer, per environment
            window: (optional) the newest entries per environment that can be sampled, at most
                `capacity`; default all of them
        """
        if window is not None and not 0 < window <= capacity:
            raise ValueError(
                f"a sampling window is 1 to the capacity ({capacity}) entries: {window}"
            )
        self.capacity = capacity
        self.window = window

    def get_config(self):
        """Returns the configuration of the replay buffer. Used for logging."""
        return {
            "capacity": self.capacity,
            **({"window": self.window} if self.window is not None else {}),
        }

    def add_experience(
        self,
        state: ReplayBufferState,
        experience: BaseExperience,
        valid: ArrayLike = True,
    ) -> ReplayBufferState:
        """Adds an experience to the replay buffer.

        Args:
            state: replay buffer state
            experience: experience to add
            valid: (optional) whether to add it: if not, the buffer is left as it is. Cheaper under
                vmap than a lax.cond, which would select between two whole buffers

        Returns:
            ReplayBufferState: updated replay buffer state
        """
        capacity = buffer_capacity(state)
        # an out-of-bounds write is dropped
        index = jnp.where(valid, state.next_idx, capacity)
        return replace(
            state,
            buffer=jax.tree_util.tree_map(
                lambda x, y: x.at[index].set(y, mode="drop"), state.buffer, experience
            ),
            next_idx=jnp.where(valid, (state.next_idx + 1) % capacity, state.next_idx),
            populated=state.populated.at[index].set(True, mode="drop"),
            has_reward=state.has_reward.at[index].set(False, mode="drop"),
        )

    def assign_rewards(
        self,
        state: ReplayBufferState,
        reward: jax.Array,
        score: jax.Array | None = None,
    ) -> ReplayBufferState:
        """Assign rewards to the current episode.

        Args:
            state: replay buffer state
            reward: rewards to assign (for each player)
            score: (optional) the episode's final scores to assign (for each player, see
                `BaseExperience.score`), for a buffer that stores them

        Returns:
            ReplayBufferState: updated replay buffer state
        """
        waiting = ~state.has_reward[..., None]
        buffer = replace(
            state.buffer,
            reward=jnp.where(waiting, reward[None, ...], state.buffer.reward),
        )
        if score is not None:
            assert buffer.score is not None, "the buffer doesn't store scores"
            buffer = replace(
                buffer,
                score=jnp.where(
                    waiting, score.astype(buffer.score.dtype)[None, ...], buffer.score
                ),
            )
        return replace(
            state,
            episode_start_idx=state.next_idx,
            has_reward=jnp.full_like(state.has_reward, True),
            buffer=buffer,
        )

    def truncate(
        self,
        state: ReplayBufferState,
    ) -> ReplayBufferState:
        """Truncates the replay buffer, removing all experiences from the current episode.

        Use this if we want to discard all experiences from the current episode.

        Args:
            state: replay buffer state

        Returns:
            ReplayBufferState: updated replay buffer state
        """
        # un-assigned trajectory indices have populated set to False
        # so their buffer contents will be overwritten (eventually)
        # and cannot be sampled
        # so there's no need to overwrite them with zeros here
        return replace(
            state,
            next_idx=state.episode_start_idx,
            has_reward=jnp.full_like(state.has_reward, True),
            populated=jnp.where(~state.has_reward, False, state.populated),
        )

    def set_aside(
        self, state: ReplayBufferState, valid: ArrayLike = True
    ) -> tuple[ReplayBufferState, jax.Array]:
        """Ends the current episode without a reward, for one to be assigned to its entries later
        (e.g. by an exact solver, see `core.training.endgame_solve`): they stay where they are,
        unpopulated, so that they can't be sampled until the caller populates them along with
        their reward, and the next episode starts after them. Unlike `truncate`'s, they're only
        overwritten once the buffer comes round to them again.

        Args:
            state: replay buffer state
            valid: (optional) whether to: if not, the buffer is left as it is (and no entries are
                returned). Cheaper under vmap than a lax.cond, which would select between two whole
                buffers

        Returns:
            Tuple[ReplayBufferState, jax.Array]: the updated state, and (capacity,) the episode's
                entries
        """
        entries = state.populated & ~state.has_reward & valid
        return (
            replace(
                state,
                episode_start_idx=jnp.where(
                    valid, state.next_idx, state.episode_start_idx
                ),
                has_reward=state.has_reward | valid,
                populated=state.populated & ~entries,
            ),
            entries,
        )

    def resized(
        self, state: ReplayBufferState, *entry_data: np.ndarray
    ) -> tuple[ReplayBufferState, list[np.ndarray]]:
        """Copies a replay buffer state of any capacity, held in numpy arrays (e.g. loaded from a
        file, or copied from the device), into one of this buffer's capacity, on the host.

        Each environment keeps its newest entries, as many as fit, oldest first, so the next
        entry written overwrites the oldest. With more capacity than `state`, the oldest places
        are left empty. An episode in progress carries on: its entries are the newest, so they're
        kept (unless it has more than fit, when it keeps its newest), and its reward is assigned
        to them when it ends, or `truncate` discards them.

        Args:
            state: replay buffer state, with a batch dimension in front of the capacity dimension
            entry_data: (optional) more arrays with an entry per place in the buffer, shaped
                (batch size, capacity, ...), to copy along with it (e.g. which waiting solve
                each entry is)

        Returns:
            Tuple[ReplayBufferState, list[np.ndarray]]: the resized state, and `entry_data`
                resized alike
        """
        next_idx = np.asarray(state.next_idx)
        old_capacity = buffer_capacity(state)
        # place j holds the entry of age capacity - 1 - j, so the next one goes to place 0
        age = self.capacity - 1 - np.arange(self.capacity)
        source = (next_idx[:, None] - 1 - age) % old_capacity
        kept = np.broadcast_to(age < old_capacity, source.shape)

        def copy(x, empty=0):
            x = np.asarray(x)
            index = source.reshape(source.shape + (1,) * (x.ndim - 2))
            mask = kept.reshape(index.shape)
            copied = np.where(mask, np.take_along_axis(x, index, axis=1), empty)
            return copied.astype(x.dtype, copy=False)

        # the episode in progress: the newest entries, those without a reward yet
        in_progress = np.sum(
            np.asarray(state.populated) & ~np.asarray(state.has_reward), axis=1
        )
        resized = replace(
            state,
            next_idx=np.zeros_like(next_idx),
            episode_start_idx=(
                -np.minimum(in_progress, self.capacity) % self.capacity
            ).astype(next_idx.dtype),
            buffer=jax.tree.map(copy, state.buffer),
            populated=copy(state.populated, False),
            has_reward=copy(state.has_reward, True),
        )
        return resized, [copy(x) for x in entry_data]

    def merged(self, state: ReplayBufferState) -> ReplayBufferState:
        """Copies the finished entries of every environment of a replay buffer state, held in
        numpy arrays, into one environment of this buffer's capacity, on the host: e.g. a
        synchronous run's per-environment buffers into a distributed learner's single one.

        Entries go in by age, oldest first, so the next one written overwrites the oldest:
        the k-th newest of every environment before the (k-1)-th newest of any (environments
        that store a position a move are about in step, so that's about the order they were
        played in). With more entries than fit, the newest are kept. Entries of episodes in
        progress, or set aside without a reward (see `set_aside`), are left out.

        Args:
            state: replay buffer state, with a batch dimension in front of the capacity dimension

        Returns:
            ReplayBufferState: one environment's state, batch dimension 1
        """
        finished = np.asarray(state.populated) & np.asarray(state.has_reward)
        old_capacity = finished.shape[1]
        next_idx = np.asarray(state.next_idx)
        # the entry just before `next_idx` is the newest, age 0
        age = (next_idx[:, None] - 1 - np.arange(old_capacity)) % old_capacity
        envs, places = np.nonzero(finished)
        # oldest first, environments in order within an age
        order = np.lexsort((envs, -age[envs, places]))[-self.capacity :]
        envs, places = envs[order], places[order]
        count = len(order)

        def copy(x, empty=0):
            x = np.asarray(x)
            out = np.full((1, self.capacity, *x.shape[2:]), empty, x.dtype)
            out[0, :count] = x[envs, places]
            return out

        next_place = np.full((1,), count % self.capacity, next_idx.dtype)
        return replace(
            state,
            next_idx=next_place,
            episode_start_idx=next_place.copy(),
            buffer=jax.tree.map(copy, state.buffer),
            populated=(np.arange(self.capacity) < count)[None],
            has_reward=np.ones((1, self.capacity), bool),
        )

    def sample_mask(self, state: ReplayBufferState) -> jax.Array:
        """Marks the buffer entries that can be sampled: populated, from a finished episode, and
        with a `window`, among the environment's newest `window` entries (an episode in
        progress counts towards them, as it takes places in a buffer of that capacity).

        Compatible with `jax.jit`. Works with any number of batch dimensions in front of the
        capacity dimension.

        Args:
            state: replay buffer state

        Returns:
            jax.Array: boolean mask, same shape as `state.populated`
        """
        mask = jnp.logical_and(state.populated, state.has_reward)
        if self.window is None:
            return mask
        capacity = buffer_capacity(state)
        # the entry just before `next_idx` is the newest, age 0
        age = (state.next_idx[..., None] - 1 - jnp.arange(capacity)) % capacity
        return mask & (age < self.window)

    def check_can_sample(self, state: ReplayBufferState, sample_size: int = 1) -> None:
        """Checks on the host that an episode has finished, and that there are at least
        `sample_size` entries to sample.

        Not compatible with `jax.jit`: `state` must hold concrete arrays.

        Args:
            state: replay buffer state
            sample_size: entries a sample takes

        Raises:
            ValueError: if no episode has finished yet, or fewer than `sample_size` entries can be
                sampled
        """
        if not self.sample_mask(state).any():
            raise ValueError(
                "Cannot sample from the replay buffer: no episodes have finished yet. "
                "Collect more self-play steps before sampling."
            )
        count = int(self.sample_mask(state).sum())
        if count < sample_size:
            raise ValueError(
                f"Cannot sample {sample_size} entries from the replay buffer: only {count} can be "
                "sampled. Collect more self-play steps before sampling, or sample fewer."
            )

    def sample_indices(
        self, key: jax.Array, mask: jax.Array, sample_size: int, replace: bool = False
    ) -> jax.Array:
        """Samples entries uniformly (by default without replacement) from those marked in `mask`.

        Compatible with `jax.jit`. Without replacement, `mask` must mark at least `sample_size` entries,
        else unmarked ones fill the rest of the sample; use `check_can_sample` to check. With
        replacement, it must mark at least one.

        With replacement, a draw picks the marked entries by their count, in integers: drawn from
        float32 cumulative probabilities, about one in 10,000 draws over 1024 x 2250 entries
        landed on an unmarked one.

        Args:
            key: rng
            mask: mask of entries that can be sampled (see `sample_mask`), any shape
            sample_size: number of entries to sample
            replace: sample with replacement instead (default: False)

        Returns:
            jax.Array: indices into the flattened `mask`, shape (sample_size,)
        """
        mask = mask.reshape(-1)
        if not replace:
            # Gumbel top-k: every marked entry has the same log-probability, unmarked ones -inf
            return jax.random.choice(
                key, mask.size, shape=(sample_size,), replace=False, p=mask / mask.sum()
            )
        # the draw-th marked entry is the first with more than `draw` marked up to it
        marked = jnp.cumsum(mask, dtype=jnp.int32)
        draws = jax.random.randint(key, (sample_size,), 0, marked[-1])
        return jnp.searchsorted(marked, draws, side="right")

    def sample(
        self,
        state: ReplayBufferState,
        key: jax.Array,
        sample_size: int,
    ) -> BaseExperience:
        """Samples experiences from the replay buffer.

        The buffer may have any number of batch dimensions, e.g. (batch_size, capacity, ...);
        samples are drawn across all of them, not per batch.

        Not compatible with `jax.jit`: checks on the host that there are enough entries to sample
        (see `check_can_sample`). Use `sample_mask` and `sample_indices` to sample under `jax.jit`.

        Args:
            state: replay buffer state
            key: rng
            sample_size: size of minibatch to sample

        Returns:
            BaseExperience: minibatch of size (sample_size, ...)

        Raises:
            ValueError: if fewer than `sample_size` entries can be sampled
        """
        self.check_can_sample(state, sample_size)
        mask = self.sample_mask(state)
        indices = jnp.unravel_index(
            self.sample_indices(key, mask, sample_size), mask.shape
        )
        return jax.tree_util.tree_map(lambda x: x[indices], state.buffer)

    def _newest(
        self, state: ReplayBufferState, n: int
    ) -> tuple[BaseExperience, jax.Array]:
        """Each environment's newest `n` entries, newest first, and which of them are populated
        and from a finished episode, shaped like the buffer's with capacity `n`."""
        axis = state.populated.ndim - 1
        places = (state.next_idx[..., None] - 1 - jnp.arange(n)) % buffer_capacity(
            state
        )

        def take(x: jax.Array) -> jax.Array:
            index = places.reshape(places.shape + (1,) * (x.ndim - places.ndim))
            return jnp.take_along_axis(x, index, axis=axis)

        return jax.tree.map(take, state.buffer), take(state.populated) & take(
            state.has_reward
        )

    def count_distinct_observations(
        self,
        state: ReplayBufferState,
        transform_fns: Sequence[DataTransformFn] = (),
        envs: jax.Array | None = None,
    ) -> tuple[jax.Array, jax.Array]:
        """Counts the experiences that can be sampled (of the environments `envs` marks), and how
        many distinct observations they hold.

        A measure of how varied the replay data is. Observations are compared by a 64-bit hash
        of their contents, so collisions are possible but vanishingly rare at buffer sizes.
        With `transform_fns` (e.g. a board's symmetries, which training applies to sampled
        experiences), observations that one maps to another count as one: each is compared by
        the least hash of its images under the identity and the transforms, which must be a
        group (as a board's symmetries are). Works with any number of batch dimensions in front
        of the capacity dimension.

        With a `window` under the state's capacity, only each environment's newest `window`
        entries are hashed and sorted, as only they can be sampled.

        Args:
            state: replay buffer state
            transform_fns: (optional) the transforms besides the identity
            envs: (optional) the environments whose experiences count, shaped like the batch
                dimensions; default all

        Returns:
            Tuple[jax.Array, jax.Array]: (number of distinct observations, number of experiences)
        """
        if self.window is not None and self.window < buffer_capacity(state):
            experiences, valid = self._newest(state, self.window)
        else:
            experiences, valid = state.buffer, self.sample_mask(state)
        if envs is not None:
            valid = valid & envs[..., None]
        valid = valid.reshape(-1)
        experiences = jax.tree.map(
            lambda x: x.reshape(valid.shape[0], *x.shape[state.populated.ndim :]),
            experiences,
        )

        def hashes(obs: jax.Array) -> tuple[jax.Array, jax.Array]:
            obs = obs.reshape(valid.shape[0], -1)
            # compare raw bits: floats as float32, everything else as int32
            if jnp.issubdtype(obs.dtype, jnp.floating):
                bits = jax.lax.bitcast_convert_type(obs.astype(jnp.float32), jnp.uint32)
            else:
                bits = jax.lax.bitcast_convert_type(obs.astype(jnp.int32), jnp.uint32)
            position = jnp.arange(1, bits.shape[1] + 1, dtype=jnp.uint32)

            def hash_rows(seed: int) -> jax.Array:
                # mix each element with a constant for its position (murmur3's finalizer),
                # then sum (mod 2^32), so the hash depends on every element and where it is
                h = bits ^ (position * jnp.uint32(0x9E3779B9) + jnp.uint32(seed))
                h = (h ^ (h >> 16)) * jnp.uint32(0x85EBCA6B)
                h = (h ^ (h >> 13)) * jnp.uint32(0xC2B2AE35)
                return (h ^ (h >> 16)).sum(axis=-1, dtype=jnp.uint32)

            return hash_rows(0x2545F491), hash_rows(0x6C8E9CF5)

        h1, h2 = hashes(experiences.observation_nn)
        for transform_fn in transform_fns:
            t1, t2 = hashes(jax.vmap(transform_fn)(experiences).observation_nn)
            # keep the least (h1, h2) pair
            less = (t1 < h1) | ((t1 == h1) & (t2 < h2))
            h1, h2 = jnp.where(less, t1, h1), jnp.where(less, t2, h2)
        # sort valid experiences first, then by hash, so equal observations end up adjacent
        order = jnp.lexsort((h2, h1, ~valid))
        valid, h1, h2 = valid[order], h1[order], h2[order]
        new = jnp.concatenate(
            [jnp.array([True]), (h1[1:] != h1[:-1]) | (h2[1:] != h2[:-1])]
        )
        return (valid & new).sum(), valid.sum()

    def init(
        self, batch_size: int, template_experience: BaseExperience
    ) -> ReplayBufferState:
        """Initializes the replay buffer state.

        Args:
            batch_size: number of parallel environments
            template_experience: template experience data structure
                - just used to determine the shape of the replay buffer data

        Returns:
            ReplayBufferState: initialized replay buffer state
        """
        return ReplayBufferState(
            next_idx=jnp.zeros((batch_size,), dtype=jnp.int32),
            episode_start_idx=jnp.zeros((batch_size,), dtype=jnp.int32),
            buffer=jax.tree_util.tree_map(
                lambda x: jnp.zeros(
                    (batch_size, self.capacity, *x.shape), dtype=x.dtype
                ),
                template_experience,
            ),
            populated=jnp.full(
                (
                    batch_size,
                    self.capacity,
                ),
                fill_value=False,
                dtype=jnp.bool_,
            ),
            has_reward=jnp.full(
                (
                    batch_size,
                    self.capacity,
                ),
                fill_value=True,
                dtype=jnp.bool_,
            ),
        )
