"""Tests of the Trainer's self-play.

Most tests run self-play a cycle at a time in one environment (see `make_collector`), or call
one Trainer method on small hand-built states. A few compile `collect` on the smallest
configuration that shows what they test: its cycles, the trees it reads and writes, and the
donation of its state."""

import re
from dataclasses import dataclass, replace
from functools import partial
from types import SimpleNamespace

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from conftest import outer_loop_bodies

from turbozero.evaluators.evaluator import EvalOutput, Evaluator
from turbozero.evaluators.leaf_eval import make_nn_leaf_eval_fn
from turbozero.evaluators.mcts.action_selection import PUCTSelector
from turbozero.evaluators.mcts.mcts import MCTS
from turbozero.memory.replay_memory import EpisodeReplayBuffer
from turbozero.training.train import CollectionStats, Trainer

# self-play cycles per epoch: of first-legal play, more than an episode of the test
# environment's 3 moves, so that the first epoch finishes episodes; whole chunks of the
# tests' every 1 to 4 cycles between plays
CYCLES = 12


def fixed_length_input(state):
    """A fixed-length environment's state as a network's input."""
    return jnp.stack([state.step, state.current_player]).astype(jnp.float32)


def collect_cycle(trainer: Trainer, key, state, started, params=None):
    """A self-play cycle in every environment, as `Trainer.collect` runs them with an
    `play_every` of 1, but moving the evaluators' states on under vmap: a search starts
    if the last move was played, runs a cycle, and the move is played if its search is
    done."""
    state, started = trainer.search(key, state, started, params, 1)
    state, (done, action, ended) = jax.vmap(lambda s: trainer.play_move(s, params))(
        state
    )
    eval_state = jax.vmap(trainer.evaluator.next_state)(
        state.eval_state, action, ended, done
    )
    return replace(state, eval_state=eval_state), started


class Collector:
    """`make_collector`'s `collect`, with its `trainer`, and `step`, a jitted cycle of its one
    environment (see `collect_cycle`) with the rng key given."""

    def __init__(self, trainer: Trainer):
        self.trainer = trainer
        self.step = jax.jit(
            lambda key, state: collect_cycle(
                trainer, key, state, jnp.zeros(1, dtype=jnp.int32)
            )[0]
        )

    def __call__(self, num_cycles: int):
        state = self.trainer.init_collection_state(jax.random.PRNGKey(0))
        for i in range(num_cycles):
            state = self.step(jax.random.split(jax.random.PRNGKey(i), 1), state)
        return state


def make_collector(env, evaluator, max_episode_steps, **trainer_kwargs):
    """Self-play in a single environment of `env`, a cycle at a time (see `collect_cycle`):
    `collect(num_cycles)` is the `CollectionState` after `num_cycles` cycles from the initial
    state, and `collect.trainer` the trainer."""
    trainer = Trainer(
        batch_size=1,
        collection_cycles_per_epoch=1,
        evaluator=evaluator,
        memory_buffer=EpisodeReplayBuffer(capacity=16),
        max_episode_steps=max_episode_steps,
        env_step_fn=env.step_fn,
        env_init_fn=env.init_fn,
        state_to_nn_input_fn=fixed_length_input,
        **trainer_kwargs,
    )
    return Collector(trainer)


@pytest.fixture(scope="module")
def env(fixed_length_env):
    """A two-player environment whose games last 3 moves and pay (1, -1), with 2 actions."""
    return fixed_length_env(length=3)


class MLP(eqx.Module):
    """A small network for the leaf evaluation of self-play's search."""

    hidden: eqx.nn.Linear
    policy: eqx.nn.Linear
    value: eqx.nn.Linear

    def __init__(self, in_size: int, num_actions: int, *, key: jax.Array):
        keys = jax.random.split(key, 3)
        self.hidden = eqx.nn.Linear(in_size, 8, key=keys[0])
        self.policy = eqx.nn.Linear(8, num_actions, key=keys[1])
        self.value = eqx.nn.Linear(8, 1, key=keys[2])

    def __call__(self, x: jax.Array) -> tuple[jax.Array, jax.Array]:
        h = jax.nn.relu(self.hidden(x.reshape(-1).astype(jnp.float32)))
        return self.policy(h), jnp.tanh(self.value(h))


def first_legal(eval_state, root_metadata):
    """`eval_state` playing the first legal action, with its one-hot policy."""
    action = jnp.argmax(root_metadata.action_mask)
    return EvalOutput(
        eval_state=eval_state,
        action=action,
        policy_weights=jax.nn.one_hot(action, root_metadata.action_mask.shape[-1]),
    )


class TaggedEvaluator(Evaluator):
    """Plays the first legal move. Its value is `tag`, so the experiences it collects show which
    evaluator collected them."""

    def __init__(self, tag: float):
        super().__init__(discount=-1.0)
        self.tag = tag

    def init(self, template_embedding):
        return jnp.zeros((1,))

    def evaluate(self, key, eval_state, env_state, root_metadata, params, env_step_fn):
        return first_legal(eval_state, root_metadata)

    def get_value(self, state):
        return jnp.array(self.tag, dtype=jnp.float32)


def tiny_mcts(env, num_iterations=2, max_nodes=4, leaf_eval_fn=None, **kwargs):
    """An MCTS evaluator for `env`, with root noise, by default with a uniform policy and a
    value of 0."""

    def uniform(state, params, key):
        return jnp.zeros((env.num_actions,)), jnp.array(0.0)

    return MCTS(
        leaf_eval_fn=leaf_eval_fn if leaf_eval_fn is not None else uniform,
        action_selector=PUCTSelector(),
        branching_factor=env.num_actions,
        max_nodes=max_nodes,
        num_iterations=num_iterations,
        **kwargs,
    )


def make_trainer(env, evaluator=None, **kwargs):
    """A Trainer for `env` that is cheap to compile: by default its self-play plays the first
    legal move (a `TaggedEvaluator`)."""
    kwargs = {
        "batch_size": 2,
        "collection_cycles_per_epoch": CYCLES,
        "memory_buffer": EpisodeReplayBuffer(capacity=8),
        "max_episode_steps": 8,
        "state_to_nn_input_fn": fixed_length_input,
        **kwargs,
    }
    return Trainer(
        evaluator=evaluator if evaluator is not None else TaggedEvaluator(0.0),
        env_step_fn=env.step_fn,
        env_init_fn=env.init_fn,
        **kwargs,
    )


def swap_actions(experience):
    """A data transform for the test environment: its two actions swapped."""
    return replace(
        experience,
        policy_mask=experience.policy_mask[::-1],
        policy_weights=experience.policy_weights[::-1],
    )


def written(buffer_state, num_written, in_progress=0):
    """`buffer_state`, empty, after every environment wrote `num_written` entries, the last
    `in_progress` of them of a game still in progress. The i-th entry an environment wrote has
    search value i + 100 * the environment's index, so that entries can be told apart."""
    batch_size, capacity = buffer_state.populated.shape
    populated = np.zeros((batch_size, capacity), dtype=bool)
    has_reward = np.ones((batch_size, capacity), dtype=bool)
    search_value = np.zeros((batch_size, capacity), dtype=np.float32)
    for i in range(num_written):
        place = i % capacity
        populated[:, place] = True
        has_reward[:, place] = i < num_written - in_progress
        search_value[:, place] = i + 100 * np.arange(batch_size)

    def index(i):
        return jnp.full((batch_size,), i % capacity, dtype=jnp.int32)

    return replace(
        buffer_state,
        next_idx=index(num_written),
        episode_start_idx=index(num_written - in_progress),
        buffer=replace(buffer_state.buffer, search_value=jnp.asarray(search_value)),
        populated=jnp.asarray(populated),
        has_reward=jnp.asarray(has_reward),
    )


@pytest.mark.parametrize(
    "rewards, max_episode_steps, episodes, draws, first_player",
    [
        ((1.0, -1.0), 3, 2, 0.0, 2.0),
        ((0.0, 0.0), 3, 2, 2.0, 0.0),
        # truncated episodes aren't counted
        ((0.0, 0.0), 2, 0, 0.0, 0.0),
    ],
)
def test_self_play_counts_terminated_episodes_and_sums_their_metrics(
    fixed_length_env, rewards, max_episode_steps, episodes, draws, first_player
):
    env = fixed_length_env(length=3, rewards=rewards)
    collect = make_collector(
        env,
        TaggedEvaluator(0.0),
        max_episode_steps,
        episode_metrics_fn=lambda r: {"draw": (r == 0).all(), "first": r[0]},
    )

    state = collect(num_cycles=7)

    assert int(state.episodes[0]) == episodes
    assert float(state.episode_metrics["draw"][0]) == draws
    assert float(state.episode_metrics["first"][0]) == first_player
    # without episode_metrics_fn nothing is tracked
    assert make_collector(env, TaggedEvaluator(0.0), 3)(1).episode_metrics == {}


class CountingEvaluator(Evaluator):
    """Plays the first legal action; its state counts its evaluations this episode, and is its value."""

    def __init__(self):
        super().__init__(discount=-1.0)

    def init(self, template_embedding):
        return jnp.array(0, dtype=jnp.int32)

    def reset(self, state):
        return jnp.zeros_like(state)

    def evaluate(self, key, eval_state, env_state, root_metadata, params, env_step_fn):
        return first_legal(eval_state + 1, root_metadata)

    def get_value(self, state):
        return state.astype(jnp.float32)


def test_self_play_stores_the_searchs_root_value(fixed_length_env):
    env = fixed_length_env(length=3)
    collect = make_collector(env, CountingEvaluator(), 10)

    buffer_state = collect(num_cycles=4).buffer_state

    # the value as the evaluation left it: not after the evaluator stepped, nor after it was reset
    # at the end of the episode
    np.testing.assert_array_equal(
        buffer_state.buffer.search_value[0, :4], [1.0, 2.0, 3.0, 1.0]
    )


def test_self_play_stores_no_uninitialized_rewards(fixed_length_env):
    # games cut off after 2 of their 3 moves: their entries keep the reward they were stored with
    env = fixed_length_env(length=3)
    collect = make_collector(env, TaggedEvaluator(0.0), 2)
    state = collect.trainer.init_collection_state(jax.random.PRNGKey(0))

    # on GPU, `empty` is uninitialized memory; on CPU it's zeros, so only the trace shows it
    jaxpr = jax.make_jaxpr(collect.step)(
        jax.random.split(jax.random.PRNGKey(0), 1), state
    )
    assert not re.search(r"\bempty\[", str(jaxpr))
    # two games, both cut off: nothing to sample, but their entries' rewards stay in the buffer
    buffer_state = collect(num_cycles=4).buffer_state
    assert not buffer_state.populated.any()
    np.testing.assert_array_equal(buffer_state.buffer.reward, 0.0)


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class StepState:
    """`MoveRecorder`'s state: the action it was last stepped with (-1 for none)."""

    last_step: jax.Array


class MoveRecorder(Evaluator):
    """Plays the first legal move, recording the move it is stepped with."""

    def __init__(self):
        super().__init__(discount=-1.0)

    def init(self, template_embedding):
        return StepState(last_step=jnp.array(-1, dtype=jnp.int32))

    def step(self, state, action):
        return StepState(last_step=action.astype(jnp.int32))

    def evaluate(self, key, eval_state, env_state, root_metadata, params, env_step_fn):
        return first_legal(eval_state, root_metadata)

    def get_value(self, state):
        return jnp.array(0.0)


def test_self_play_plays_the_random_move_and_stores_the_evaluators_policy(
    ttt,
):
    collect = Collector(
        Trainer(
            batch_size=1,
            collection_cycles_per_epoch=1,
            evaluator=MoveRecorder(),
            memory_buffer=EpisodeReplayBuffer(capacity=16),
            max_episode_steps=9,
            env_step_fn=ttt.step_fn,
            env_init_fn=lambda key: ttt.init_fn(0),
            state_to_nn_input_fn=lambda state: state.board,
            random_move_prob=1.0,
        )
    )

    state = collect(num_cycles=1)

    # the move played is the random one, not the first legal one the evaluator played
    (played,) = np.flatnonzero(state.env_state.board[0])
    assert played != 0
    # the evaluator follows the move played (e.g. to its subtree), not its own
    assert int(state.eval_state.last_step[0]) == played
    # and the policy stored is the evaluator's
    np.testing.assert_array_equal(
        state.buffer_state.buffer.policy_weights[0, 0], np.eye(9)[0]
    )


def test_self_play_stores_the_evaluators_policy_not_the_move_played(fixed_length_env):
    env = fixed_length_env(length=4, num_actions=3)
    collect = make_collector(
        env,
        TaggedEvaluator(0.0),
        max_episode_steps=4,
        random_move_prob=1.0,
    )

    buffer = collect(num_cycles=4).buffer_state.buffer

    np.testing.assert_array_equal(buffer.policy_weights[0, :4], [[1, 0, 0]] * 4)


class FixedOutput(Evaluator):
    """Plays `action`, with policy weights `weights`, whatever the position."""

    def __init__(self, action, weights):
        super().__init__(discount=-1.0)
        self.action = action
        self.weights = weights

    def init(self, template_embedding):
        return jnp.zeros(())

    def evaluate(self, key, eval_state, env_state, root_metadata, params, env_step_fn):
        return EvalOutput(
            eval_state=eval_state,
            action=jnp.array(self.action),
            policy_weights=jnp.asarray(self.weights, dtype=jnp.float32),
        )

    def get_value(self, state):
        return jnp.array(0.0)


def played(fixed_length_env, action, weights, mask, step=0, num_samples=4000, **kwargs):
    """The moves self-play plays, across `num_samples` rng keys, after an evaluator that
    plays `action` with policy weights `weights`, in a position whose legal actions are
    `mask` after `step` moves."""
    env = fixed_length_env(length=100, num_actions=len(mask), action_mask=mask)
    trainer = make_trainer(
        env, evaluator=FixedOutput(action, weights), batch_size=1, **kwargs
    )
    state = jax.tree.map(
        lambda x: x[0], trainer.init_collection_state(jax.random.PRNGKey(0))
    )
    state = replace(
        state,
        metadata=replace(state.metadata, step=jnp.array(step, dtype=jnp.int32)),
        cycles=jnp.array(1, dtype=jnp.int32),
    )

    def play(key):
        _, (_, action, _) = trainer.play_move(replace(state, key=key), None)
        return action

    keys = jax.random.split(jax.random.PRNGKey(0), num_samples)
    return np.asarray(jax.jit(jax.vmap(play))(keys))


def test_self_play_plays_the_evaluators_move_by_default(fixed_length_env):
    actions = played(fixed_length_env, 2, [0.1, 0.6, 0.3], [1, 1, 1], step=50)

    assert (actions == 2).all()


def test_random_move_prob_one_plays_uniformly_random_legal_moves(fixed_length_env):
    mask = [True, False, True, False, False, True]

    actions = played(
        fixed_length_env, 0, [1.0, 0, 0, 0, 0, 0], mask, random_move_prob=1.0
    )

    counts = np.bincount(actions, minlength=len(mask))
    assert (counts[~np.array(mask)] == 0).all()
    np.testing.assert_allclose(counts[np.array(mask)] / len(actions), 1 / 3, atol=0.03)


def test_random_move_prob_replaces_that_fraction_of_moves(fixed_length_env):
    # 4 legal moves: a random move differs from the evaluator's 3/4 of the time
    actions = played(
        fixed_length_env, 1, [0.0, 1.0, 0.0, 0.0], [1, 1, 1, 1], random_move_prob=0.2
    )

    assert (actions != 1).mean() == pytest.approx(0.2 * 3 / 4, abs=0.03)


@pytest.mark.parametrize("step, expected", [(0, 0), (2, 0), (3, 1), (10, 1)])
def test_num_sampling_moves_plays_the_evaluators_move_then_the_best(
    fixed_length_env, step, expected
):
    # the evaluator sampled move 0, but move 1 has the most weight
    actions = played(
        fixed_length_env,
        0,
        [0.2, 0.5, 0.3],
        [1, 1, 1],
        step=step,
        num_sampling_moves=3,
    )

    assert (actions == expected).all()


def test_greedy_moves_break_ties_at_random_among_legal_moves(fixed_length_env):
    # move 3 has the most weight but is illegal; moves 0 and 2 tie
    actions = played(
        fixed_length_env,
        1,
        [0.4, 0.1, 0.4, 0.9],
        [1, 1, 1, 0],
        step=5,
        num_sampling_moves=0,
    )

    assert set(actions.tolist()) == {0, 2}
    assert (actions == 0).mean() == pytest.approx(0.5, abs=0.05)


def sampleable(buffer_state):
    return np.asarray(buffer_state.populated & buffer_state.has_reward)[0]


def test_self_play_keeps_an_episode_that_terminates_on_its_last_allowed_step(
    fixed_length_env,
):
    env = fixed_length_env(length=4)
    collect = make_collector(env, TaggedEvaluator(0.0), max_episode_steps=4)

    state = collect(num_cycles=4)

    buffer_state = state.buffer_state
    np.testing.assert_array_equal(
        np.flatnonzero(sampleable(buffer_state)), np.arange(4)
    )
    np.testing.assert_array_equal(
        buffer_state.buffer.reward[0, :4], np.tile(env.rewards, (4, 1))
    )
    np.testing.assert_array_equal(
        buffer_state.buffer.cur_player_id[0, :4], [0, 1, 0, 1]
    )
    # it counts, and the next episode is written after it
    np.testing.assert_array_equal(state.episodes, [1])
    np.testing.assert_array_equal(buffer_state.next_idx, [4])
    np.testing.assert_array_equal(buffer_state.episode_start_idx, [4])


@pytest.mark.parametrize("max_episode_steps", [1, 2, 3])
def test_self_play_discards_an_episode_on_its_max_episode_steps_th_step(
    fixed_length_env, max_episode_steps
):
    env = fixed_length_env(length=10)
    collect = make_collector(
        env, TaggedEvaluator(0.0), max_episode_steps=max_episode_steps
    )

    before = collect(num_cycles=max_episode_steps - 1)
    after = collect(num_cycles=max_episode_steps)

    # the episode is still going a step before, and is cut off (not counted) on that step
    assert int(before.metadata.step[0]) == max_episode_steps - 1
    assert int(after.metadata.step[0]) == 0
    np.testing.assert_array_equal(after.episodes, [0])
    np.testing.assert_array_equal(after.moves, [max_episode_steps])
    # its positions are dropped: the next episode overwrites them
    assert not sampleable(after.buffer_state).any()
    np.testing.assert_array_equal(after.buffer_state.next_idx, [0])


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class BudgetState:
    """`BudgetEvaluator`'s state: the cycles its search takes, and how many it has run."""

    budget: jax.Array
    searched: jax.Array


class BudgetEvaluator(Evaluator):
    """Plays the first legal move after a search of as many cycles as its state's budget (at most
    3), each of which only counts itself. Its value is the cycles the search ran, so the experiences
    it collects show how long each move searched."""

    def __init__(self):
        super().__init__(discount=-1.0)

    def init(self, template_embedding):
        return BudgetState(budget=jnp.array(3), searched=jnp.array(0))

    def reset(self, state):
        return replace(state, searched=jnp.zeros_like(state.searched))

    def step(self, state, action):
        return self.reset(state)

    def search_cycles(self):
        return 3

    def search_done(self, state, cycles):
        return cycles >= state.budget

    def search_cycle(
        self, key, state, cycle, env_state, root_metadata, params, env_step_fn
    ):
        return replace(state, searched=state.searched + 1)

    def evaluate(self, key, eval_state, env_state, root_metadata, params, env_step_fn):
        return first_legal(eval_state, root_metadata)

    def get_value(self, state):
        return state.searched.astype(jnp.float32)


def budget_collection(env, budgets, **kwargs):
    """A trainer with a `BudgetEvaluator`, and a collection state whose environments' searches
    take `budgets` cycles."""
    trainer = make_trainer(env, evaluator=BudgetEvaluator(), **kwargs)
    state = trainer.init_collection_state(jax.random.PRNGKey(0))
    eval_state = replace(state.eval_state, budget=jnp.array(budgets))
    return trainer, replace(state, eval_state=eval_state)


@pytest.mark.parametrize(
    "play_every, moves, searches, in_progress",
    [
        # moves after 1 cycle and after 3, as soon as their searches are done
        (1, [6, 2], [[1] * 6, [3] * 2], [0, 0]),
        # by default, every whole search's 3 cycles: in step, the shorter search going on
        (None, [2, 2], [[3] * 2, [3] * 2], [0, 0]),
        # every 2 cycles: a 1-cycle search goes on for a cycle until its move is played, a
        # 3-cycle one for one too, and the second's next search has run 2 cycles when the 6 are up
        (2, [3, 1], [[2] * 3, [4]], [0, 2]),
    ],
)
def test_each_environment_plays_its_move_when_its_search_is_done(
    env, play_every, moves, searches, in_progress
):
    trainer, state = budget_collection(env, [1, 3], play_every=play_every)
    keys = jax.random.split(jax.random.PRNGKey(1), trainer.batch_size)

    # 2 moves of the longest search
    state = trainer.collect(keys, state, None, 6)

    np.testing.assert_array_equal(state.moves, moves)
    np.testing.assert_array_equal(state.cycles, in_progress)
    # a move each 3-move game, and nothing else written
    np.testing.assert_array_equal(state.buffer_state.next_idx, moves)
    np.testing.assert_array_equal(state.episodes, np.array(moves) // 3)
    for i, searched in enumerate(searches):
        np.testing.assert_array_equal(
            state.buffer_state.buffer.search_value[i, : len(searched)], searched
        )


def test_playing_moves_leaves_an_environment_whose_search_is_not_done_as_it_is(env):
    trainer, state = budget_collection(env, [2, 2])
    state = replace(state, cycles=jnp.array([1, 1]))

    def play(s):
        s, (done, action, ended) = trainer.play_move(s, None)
        return replace(
            s,
            eval_state=trainer.evaluator.next_state(
                s.eval_state, action, ended, active=done
            ),
        )

    played = jax.vmap(play)(state)

    jax.tree.map(np.testing.assert_array_equal, played, state)


def test_each_search_starting_in_a_call_folds_in_its_count(env):
    trainer, state = budget_collection(env, [1, 3], play_every=1)
    keys = jax.random.split(jax.random.PRNGKey(1), trainer.batch_size)

    state = trainer.collect(keys, state, None, 6)

    # the first's 6th search took its key with 5 folded in, and the second's 2nd with 1
    np.testing.assert_array_equal(state.key[0], jax.random.fold_in(keys[0], 5))
    np.testing.assert_array_equal(state.key[1], jax.random.fold_in(keys[1], 1))


@pytest.mark.parametrize("cycles", [-3, 4])
def test_epochs_are_whole_chunks_of_cycles_between_plays(env, cycles):
    # 3 cycles between plays: a full search's
    with pytest.raises(AssertionError):
        make_trainer(env, evaluator=tiny_mcts(env), collection_cycles_per_epoch=cycles)


def uneven_search_collection(env, play_every=1, **kwargs):
    """A trainer whose MCTS self-play searches take 2 or 4 cycles (a playout cap), in trees of
    10 nodes, and plays the moves of those done every `play_every` cycles; and its
    collection state of 5 environments."""
    evaluator = tiny_mcts(
        env,
        num_iterations=3,
        max_nodes=10,
        pcr_fast_prob=0.5,
        pcr_fast_iterations=1,
    )
    trainer = make_trainer(
        env, evaluator=evaluator, batch_size=5, play_every=play_every, **kwargs
    )
    return trainer, trainer.init_collection_state(jax.random.PRNGKey(0))


@pytest.mark.parametrize(
    "kwargs, play_every",
    [
        # a full search's cycles: every environment's moves are played in step
        ({}, 4),
        # with a playout cap, a fast search's: fast moves are played as soon as they're done
        ({"pcr_fast_prob": 0.5, "pcr_fast_iterations": 1}, 2),
        ({"pcr_fast_prob": 0.5, "pcr_fast_iterations": 1, "play_every": 3}, 3),
    ],
)
def test_self_play_plays_moves_every_searchs_cycles_by_default(env, kwargs, play_every):
    search = {k: v for k, v in kwargs.items() if k.startswith("pcr")}
    evaluator = tiny_mcts(env, num_iterations=3, **search)
    trainer = make_trainer(
        env, evaluator=evaluator, play_every=kwargs.get("play_every")
    )

    assert trainer.play_every == play_every


@pytest.mark.parametrize("moves_at_once", [1, 2, 5])
def test_self_play_move_on_only_the_trees_of_the_moves_played(env, moves_at_once):
    # `collect` moves the trees on outside the vmap, those of the environments that played
    # `moves_at_once` at a time: as under vmap (see `collect_cycle`)
    trainer, state = uneven_search_collection(env, moves_at_once=moves_at_once)
    keys = jax.random.split(jax.random.PRNGKey(1), 5)

    # `collect` donates the state it's given
    cycles = 3 * trainer.evaluator.search_cycles()
    collected = trainer.collect(keys, jax.tree.map(jnp.copy, state), None, cycles)

    collect = jax.jit(partial(collect_cycle, trainer))
    started = jnp.zeros(5, dtype=jnp.int32)
    for _ in range(cycles):
        state, started = collect(keys, state, started)
    assert 0 < int(collected.moves.sum()) and int(collected.episodes.sum()) > 0
    jax.tree.map(np.testing.assert_array_equal, collected, state)


def test_playing_moves_reads_and_writes_only_the_trees_of_the_moves_played(env):
    # in the loop of search cycles and plays, a pass over every tree (e.g. moving them all on,
    # under vmap) shows as an instruction writing a whole array of the trees' nodes; outside the
    # loops within it (the cycles', and moving on the played trees a few at a time). (Every 2
    # cycles: a loop of 1 cycle would be inlined.)
    trainer, state = uneven_search_collection(env, play_every=2)
    keys = jax.random.split(jax.random.PRNGKey(1), 5)

    hlo = trainer.collect.lower(trainer, keys, state, None, 12).compile().as_text()

    assert hlo is not None
    # the loop of cycles and plays: the outer loop with loops within it
    (body,) = [b for b in outer_loop_bodies(hlo) if " while(" in b]
    # [environments, nodes, ...]: the edge map, priors, embeddings
    whole = re.compile(r"= \w+\[5,10,\S* ([\w-]+)\(")
    writes = [m.group(1) for m in whole.finditer(body)]
    assert writes and set(writes) <= {"get-tuple-element", "tuple", "bitcast"}


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class PlyState:
    """`EveryOtherMove`'s state: the moves played so far in the game."""

    ply: jax.Array


class EveryOtherMove(Evaluator):
    """Plays the first legal move, and trains on every other one (see `Evaluator.trains_on`),
    the game's first, third, ...: as playout cap randomization's fast searches are played
    without being stored. Its value is the game's ply, so the experiences show which moves were
    stored."""

    def __init__(self):
        super().__init__(discount=-1.0)

    def init(self, template_embedding):
        return PlyState(ply=jnp.array(0))

    def reset(self, state):
        return PlyState(ply=jnp.zeros_like(state.ply))

    def step(self, state, action):
        return PlyState(ply=state.ply + 1)

    def trains_on(self, state):
        return state.ply % 2 == 0

    def evaluate(self, key, eval_state, env_state, root_metadata, params, env_step_fn):
        return first_legal(eval_state, root_metadata)

    def get_value(self, state):
        return state.ply.astype(jnp.float32)


def test_self_play_stores_only_the_moves_the_evaluator_trains_on(env):
    # and each once, untransformed: training transforms samples as it draws them
    trainer = make_trainer(
        env, evaluator=EveryOtherMove(), data_transform_fns=[swap_actions]
    )
    state = trainer.init_collection_state(jax.random.PRNGKey(0))
    keys = jax.random.split(jax.random.PRNGKey(1), trainer.batch_size)

    # two whole games of 3 moves, and a move of a third
    state = trainer.collect(keys, state, None, 7)

    np.testing.assert_array_equal(state.moves, [7, 7])
    np.testing.assert_array_equal(state.episodes, [2, 2])
    buffer_state = state.buffer_state
    # each game's first and third moves, then the third game's first, still in progress
    np.testing.assert_array_equal(buffer_state.next_idx, [5, 5])
    np.testing.assert_array_equal(buffer_state.episode_start_idx, [4, 4])
    np.testing.assert_array_equal(
        buffer_state.buffer.search_value[:, :5], [[0, 2, 0, 2, 0]] * 2
    )
    # the finished games' stored moves have their outcomes: (1, -1), whoever moved
    np.testing.assert_array_equal(buffer_state.has_reward[:, :5], [[1, 1, 1, 1, 0]] * 2)
    np.testing.assert_array_equal(
        buffer_state.buffer.reward[:, :4], [[[1, -1]] * 4] * 2
    )
    # the first legal action's target, as played
    np.testing.assert_array_equal(buffer_state.buffer.policy_weights[:, :5, 0], 1.0)


def test_collection_metrics(env):
    trainer = make_trainer(env, episode_metrics_fn=lambda r: {"draw": (r == 0).all()})
    state = trainer.init_collection_state(jax.random.PRNGKey(0))
    before = CollectionStats.of(state)
    # 3 finished entries in each environment, the second's third of a game in progress: 5 samples
    buffer_state = written(state.buffer_state, 3)
    buffer_state = replace(
        buffer_state, has_reward=buffer_state.has_reward.at[1, 2].set(False)
    )
    after = replace(
        state,
        buffer_state=buffer_state,
        episodes=state.episodes + jnp.array([1, 3]),
        moves=state.moves + jnp.array([3, 5]),
        episode_metrics={"draw": jnp.array([1.0, 0.0])},
    )

    metrics = trainer.collection_metrics(before, after)

    assert {k: float(v) for k, v in metrics.items()} == pytest.approx(
        {"moves": 8, "episodes": 4, "episode_draw": 0.25, "buffer_samples": 5}
    )
    # without episodes, no episode means
    no_episodes = replace(after, episodes=state.episodes)
    assert "episode_draw" not in trainer.collection_metrics(before, no_episodes)


@pytest.fixture(scope="module")
def real(env):
    """A Trainer with MCTS self-play on a small network, and the network's parameters."""
    network = MLP(2, env.num_actions, key=jax.random.PRNGKey(0))
    leaf_eval_fn = make_nn_leaf_eval_fn(network, fixed_length_input)
    trainer = make_trainer(
        env,
        evaluator=tiny_mcts(env, num_iterations=2, leaf_eval_fn=leaf_eval_fn),
        memory_buffer=EpisodeReplayBuffer(capacity=37),
    )
    return SimpleNamespace(
        trainer=trainer, params=(eqx.filter(network, eqx.is_inexact_array), None)
    )


def test_self_play_updates_the_collection_state_in_place(real):
    trainer, params = real.trainer, real.params
    state = trainer.init_collection_state(jax.random.PRNGKey(0))
    keys = jax.random.split(jax.random.PRNGKey(1), trainer.batch_size)
    state_bytes = sum(x.nbytes for x in jax.tree.leaves(state))

    for num_cycles in (0, CYCLES):
        analysis = (
            Trainer.collect.lower(trainer, keys, state, params, num_cycles)
            .compile()
            .memory_analysis()
        )
        # every array of the returned state reuses the memory of the given one's
        assert analysis is not None
        assert analysis.alias_size_in_bytes == state_bytes

    stats = CollectionStats.of(state)
    new_state = trainer.collect(keys, state, params, CYCLES)

    assert all(x.is_deleted() for x in jax.tree.leaves(state))
    assert not any(x.is_deleted() for x in jax.tree.leaves(new_state))
    # the copied stats outlive the donated state
    assert not any(x.is_deleted() for x in jax.tree.leaves(vars(stats)))


# training, as on dev@65294ba


class NormMLP(eqx.Module):
    """A small network with BatchNorm, whose statistics are state that training updates."""

    hidden: eqx.nn.Linear
    norm: eqx.nn.BatchNorm
    policy: eqx.nn.Linear
    value: eqx.nn.Linear

    def __init__(self, in_size: int, num_actions: int, *, key: jax.Array):
        keys = jax.random.split(key, 3)
        self.hidden = eqx.nn.Linear(in_size, 8, key=keys[0])
        self.norm = batch_norm(8)
        self.policy = eqx.nn.Linear(8, num_actions, key=keys[1])
        self.value = eqx.nn.Linear(8, 1, key=keys[2])

    def __call__(self, x: jax.Array, state: eqx.nn.State):
        h, state = self.norm(self.hidden(x.reshape(-1).astype(jnp.float32)), state)
        h = jax.nn.relu(h)
        return (self.policy(h), jnp.tanh(self.value(h))), state


def make_trainer(env, ckpt_dir, evaluator=None, network=None, **kwargs):
    """A Trainer for `env` that is cheap to compile: by default its self-play plays the first legal
    move (a `TaggedEvaluator`) and it trains a small MLP. `network` is (network, state)."""
    net, nn_state = (
        network
        if network is not None
        else (MLP(2, env.num_actions, key=jax.random.PRNGKey(0)), None)
    )
    kwargs = {
        "batch_size": 2,
        "train_batch_size": 4,
        "collection_steps_per_epoch": STEPS,
        "train_steps_per_epoch": 1,
        "memory_buffer": EpisodeReplayBuffer(capacity=8),
        "optimizer": optax.adam(1e-3),
        "max_episode_steps": 8,
        **kwargs,
    }
    return Trainer(
        nn=net,
        nn_state=nn_state,
        loss_fn=az_default_loss_fn,
        evaluator=evaluator if evaluator is not None else TaggedEvaluator(0.0),
        env_step_fn=env.step_fn,
        env_init_fn=env.init_fn,
        state_to_nn_input_fn=env.state_to_nn_input,
        ckpt_dir=str(ckpt_dir),
        **kwargs,
    )


def norm_trainer(env, ckpt_dir, **kwargs):
    """A trainer of `NormMLP`, a network with BatchNorm statistics."""
    return make_trainer(
        env,
        ckpt_dir,
        network=eqx.nn.make_with_state(NormMLP)(
            2, env.num_actions, key=jax.random.PRNGKey(0)
        ),
        **kwargs,
    )


def leaves_equal(a, b):
    return all(
        np.array_equal(x, y)
        for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b), strict=True)
    )


def snapshot(tree):
    """A host copy of `tree`'s arrays, which outlives their donation to self-play (and doesn't
    keep them alive: on the CPU, `np.asarray` would be a view of a jax array's memory)."""
    return jax.tree.map(np.array, tree)


class FakeMonitor(Monitor):
    """Records what the training loop tells its monitor, in host arrays. Starting a run names it
    (a new name each time) unless it has one already."""

    names = itertools.count()

    def __init__(self, run_id: str | None = None):  # pylint: disable=super-init-not-called
        self.run_id = run_id
        self.started, self.totals, self.logged = [], [], []
        self.activities, self.finished = [], []

    def start(self, config=None, total=None):
        if self.run_id is None:
            self.run_id = f"run-{next(self.names)}"
        self.started.append(config)
        self.totals.append(total)
        return self

    def log(self, step, data):
        self.logged.append(
            (
                step,
                {
                    k: np.array(v) if isinstance(v, jax.Array) else v
                    for k, v in data.items()
                },
            )
        )

    def activity(self, text):
        self.activities.append(text)

    def finish(self, status="finished"):
        self.finished.append(status)

    def by_epoch(self):
        """Everything logged, merged by epoch."""
        logged = {}
        for epoch, data in self.logged:
            logged.setdefault(epoch, {}).update(data)
        return logged


def logged(monitor, name):
    """The values `name` was logged with, by epoch."""
    return {
        epoch: float(metrics[name])
        for epoch, metrics in monitor.by_epoch().items()
        if name in metrics
    }


class FakeValidator:
    """Records the weights it scores, and scores them `top1` 1."""

    def __init__(self, name="positions", every=None):
        self.name = name
        self.calls = []
        if every is not None:
            self.every = every

    def __call__(self, params):
        self.calls.append(params)
        return {"top1": jnp.array(1.0)}

    def get_config(self):
        return {"name": self.name}


@pytest.fixture
def fake_loop(monkeypatch):
    """`fake_loop(trainer)` replaces `trainer`'s self-play and training with fakes that return at
    once, so its training loop compiles nothing. Self-play counts an episode for every environment
    and the moves it was asked for; training adds 1 to every param, counts a step, and reports a
    loss of 0. By default the buffer can always train (`can_train`); with `can_train=None`, the
    trainer's own check stands.

    Returns the calls, in order, as namespaces: self-play's `kind="collect"`, with `key`, `state`,
    `params` and `num_steps`; training's `kind="train"`, with `key`, `buffer_state`,
    `num_steps`, `train_state`, the train state it got, and `result`, the one it returned.
    """

    def install(trainer, can_train=True):
        calls = []

        def collect_steps(key, state, params, num_steps):
            calls.append(
                SimpleNamespace(
                    kind="collect",
                    key=key,
                    state=state,
                    params=params,
                    num_steps=num_steps,
                )
            )
            return replace(
                state, episodes=state.episodes + 1, moves=state.moves + num_steps
            )

        def train_epoch(key, buffer_state, train_state, num_steps):
            result = replace(
                train_state,
                params=jax.tree.map(lambda x: x + 1, train_state.params),
                step=train_state.step + 1,
            )
            calls.append(
                SimpleNamespace(
                    kind="train",
                    key=key,
                    buffer_state=buffer_state,
                    num_steps=num_steps,
                    train_state=train_state,
                    result=result,
                )
            )
            return result, {"loss": jnp.array(0.0)}

        monkeypatch.setattr(trainer, "collect_steps", collect_steps)
        monkeypatch.setattr(trainer, "train_epoch", train_epoch)
        monkeypatch.setattr(
            trainer,
            "collection_metrics",
            lambda before, after: {
                "fake_episodes": (after.episodes - before.episodes).sum()
            },
        )
        if can_train is not None:
            monkeypatch.setattr(trainer, "can_train", lambda buffer_state: can_train)
        return calls

    return install


def of_kind(calls, kind):
    return [c for c in calls if c.kind == kind]


@pytest.mark.parametrize("grad_accum_steps", [0, 3])
def test_grad_accum_must_divide_the_batch(env, tmp_path, grad_accum_steps):
    with pytest.raises(ValueError, match="must be positive and divide"):
        make_trainer(env, tmp_path, grad_accum_steps=grad_accum_steps)


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"average_epochs": 0.5}, "average_epochs"),
        ({"average_warmup": 0}, "average_warmup"),
        ({"average_norm_batches": -1}, "average_norm_batches"),
        ({"validate_every": 0}, "validate_every"),
        ({"save_weights_every": 0}, "save intervals"),
        ({"save_state_every": 0}, "save intervals"),
        ({"save_raw_every": 0}, "save intervals"),
        ({"advance_every": 0}, "advance_every"),
        ({"moves_at_once": 0}, "moves_at_once"),
        ({"holdout_envs": 2, "holdout_positions": 4}, "holdout_envs"),
        ({"holdout_envs": 1, "holdout_positions": 3}, "holdout_positions"),
        ({"holdout_envs": 1, "holdout_positions": 0}, "holdout_positions"),
    ],
)
def test_bad_settings_are_refused(env, tmp_path, kwargs, match):
    with pytest.raises(ValueError, match=match):
        make_trainer(env, tmp_path, **kwargs)


def test_config_records_the_loss_validators_and_injected_hyperparameters(env, tmp_path):
    config = make_trainer(
        env,
        tmp_path,
        optimizer=optax.inject_hyperparams(optax.adam)(learning_rate=1e-3),
        validators=[FakeValidator()],
        average_epochs=4,
        grad_accum_steps=2,
    ).get_config()

    # float32 values, recorded as the decimals they were given as
    assert config["optimizer"] == {
        "learning_rate": 1e-3,
        "b1": 0.9,
        "b2": 0.999,
        "eps": 1e-8,
        "eps_root": 0.0,
    }
    assert config["loss_fn"] == {"name": "az_default_loss_fn"}
    assert config["validators"] == [{"name": "positions"}]
    assert (config["average_epochs"], config["grad_accum_steps"]) == (4.0, 2)
    assert (config["nn"], config["max_episode_steps"]) == ("MLP", 8)
    # nothing to record of an optimizer whose hyperparameters aren't injected
    assert make_trainer(env, tmp_path).get_config()["optimizer"] is None


# the training loop, with fake self-play and training


def test_each_epoch_averages_plays_trains_validates_and_saves(env, tmp_path, fake_loop):
    monitor = FakeMonitor()
    validator = FakeValidator()
    trainer = make_trainer(
        env,
        tmp_path,
        validators=[validator],
        validate_every=2,
        save_weights_every=2,
        monitor=monitor,
    )
    calls = fake_loop(trainer)

    trainer.train_loop(seed=0, num_epochs=3)

    assert [c.kind for c in calls] == ["collect", "train"] * 3
    assert [c.num_steps for c in calls] == [STEPS, 1] * 3
    assert monitor.activities == [
        "epoch 0: self-play",
        "epoch 0: training",
        "epoch 0: validation",
        "epoch 0: saving weights",
        "epoch 1: self-play",
        "epoch 1: training",
        "epoch 2: self-play",
        "epoch 2: training",
        "epoch 2: validation",
        "epoch 2: saving weights",
    ]
    # validated every other epoch, logged under the average's name
    assert logged(monitor, "top1") == {0: 1.0, 2: 1.0}
    assert len(validator.calls) == 2
    assert checkpoint_epochs(trainer.weights_dir) == [0, 2]
    assert trainer.weights_dir == os.path.join(str(tmp_path), "avg1")
    assert monitor.finished == ["finished"]


@pytest.mark.parametrize(
    "average_epochs, offsets",
    # with a warmup of 1, a 2-epoch average is the mean of the last 2 epochs' weights (training
    # adds 1 an epoch); an average over 1 epoch is the network's weights
    [(2, [0.0, 0.5, 1.25, 2.125]), (1, [0.0, 1.0, 2.0, 3.0])],
)
def test_self_play_and_validation_use_the_average(
    env, tmp_path, fake_loop, average_epochs, offsets
):
    validator = FakeValidator()
    trainer = make_trainer(
        env,
        tmp_path,
        average_epochs=average_epochs,
        average_warmup=1,
        validators=[validator],
    )
    calls = fake_loop(trainer)

    output = trainer.train_loop(seed=0, num_epochs=4)

    initial = trainer.init_train_state().params
    collects = of_kind(calls, "collect")
    assert [offset_from(c.params[0], initial) for c in collects] == pytest.approx(
        offsets
    )
    # each epoch's validation scores the weights its self-play played
    for c, params in zip(collects, validator.calls, strict=True):
        assert params is c.params
    if average_epochs == 1:
        for c, t in zip(collects[1:], of_kind(calls, "train"), strict=False):
            assert leaves_equal(c.params[0], t.result.params)
    # the network's own weights trained on, every epoch
    assert offset_from(output.train_state.params, initial) == pytest.approx(4.0)
    assert offset_from(output.average, initial) == pytest.approx(offsets[-1])
    assert output.averaged == 4


def test_an_epoch_whose_buffer_cant_sample_a_batch_doesnt_train(
    env, tmp_path, fake_loop, capsys
):
    trainer = make_trainer(env, tmp_path)
    calls = fake_loop(trainer, can_train=False)

    output = trainer.train_loop(seed=0, num_epochs=2)

    assert [c.kind for c in calls] == ["collect", "collect"]
    assert leaves_equal(output.train_state, trainer.init_train_state())
    assert "epoch 0: the replay buffer can't sample a batch yet" in (
        capsys.readouterr().out
    )


def test_epoch_seconds_are_logged_each_epoch(env, tmp_path, fake_loop):
    monitor = FakeMonitor()
    trainer = make_trainer(env, tmp_path, monitor=monitor)
    fake_loop(trainer)

    trainer.train_loop(seed=0, num_epochs=2)

    seconds = logged(monitor, "epoch_seconds")
    assert set(seconds) == {0, 1} and all(s > 0 for s in seconds.values())


@pytest.mark.parametrize("num_written, can", [(0, False), (3, False), (4, True)])
def test_training_needs_a_batch_of_finished_entries(env, tmp_path, num_written, can):
    # two environments' entries: a batch of 8 needs 4 each
    trainer = make_trainer(env, tmp_path, train_batch_size=8)
    state = trainer.init_collection_state(jax.random.PRNGKey(0))

    assert trainer.can_train(written(state.buffer_state, num_written)) == can


@pytest.mark.parametrize("transform_fns, swapped", [([], 0.0), ([swap_actions], 0.5)])
def test_training_maps_each_sample_through_a_random_transform(
    env, tmp_path, monkeypatch, transform_fns, swapped
):
    def spying_loss_fn(nn, nn_state, experience):
        loss, (metrics, nn_state) = az_default_loss_fn(nn, nn_state, experience)
        # the samples whose policy target was swapped
        return loss, (
            {**metrics, "swapped": experience.policy_weights[:, 1].mean()},
            nn_state,
        )

    trainer = make_trainer(env, tmp_path, data_transform_fns=transform_fns)
    monkeypatch.setattr(trainer, "loss_fn", spying_loss_fn)
    state = trainer.init_collection_state(jax.random.PRNGKey(0))
    # stored with the first action's policy target
    buffer_state = written(state.buffer_state, 8)
    policy = jnp.zeros_like(buffer_state.buffer.policy_weights).at[..., 0].set(1.0)
    buffer_state = replace(
        buffer_state, buffer=replace(buffer_state.buffer, policy_weights=policy)
    )

    _, metrics = trainer.train_epoch(
        jax.random.PRNGKey(0), buffer_state, trainer.init_train_state(), 50
    )

    # 200 samples, each swapped with probability 1/2 (or never)
    assert float(metrics["swapped"]) == pytest.approx(swapped, abs=0.12)


def random_batch(env, key, size=8):
    """A batch of random experiences of the test environment."""
    keys = jax.random.split(key, 5)
    num_actions = env.num_actions
    # the first action is always legal, and illegal ones have no weight
    mask = jax.random.bernoulli(keys[2], 0.8, (size, num_actions)).at[:, 0].set(True)
    logits = jax.random.normal(keys[1], (size, num_actions))
    return BaseExperience(
        reward=jax.random.uniform(keys[0], (size, 2), minval=-1, maxval=1),
        policy_weights=jax.nn.softmax(jnp.where(mask, logits, -jnp.inf)),
        policy_mask=mask,
        observation_nn=jax.random.normal(keys[3], (size, 2)),
        cur_player_id=jax.random.randint(keys[4], (size,), 0, 2),
        search_value=jnp.zeros(size),
    )


def train_steps_on(trainer, env, count=3):
    """The train state and metrics after a training step on each of `count` random batches,
    from the start."""
    train_step = jax.jit(trainer.train_step)
    ts = trainer.init_train_state()
    metrics = []
    for i in range(count):
        ts, step_metrics = train_step(ts, random_batch(env, jax.random.PRNGKey(i)))
        metrics.append(step_metrics)
    return ts, metrics


def assert_trees_close(a, b, rtol=1e-5, atol=1e-6):
    for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b), strict=True):
        np.testing.assert_allclose(x, y, rtol=rtol, atol=atol)


def test_grad_accum_matches_one_batch_without_batch_norm(env, tmp_path):
    def make(**kwargs):
        return make_trainer(
            env, tmp_path, train_batch_size=8, optimizer=optax.sgd(0.1), **kwargs
        )

    whole, whole_metrics = train_steps_on(make(), env)
    accumulated, accumulated_metrics = train_steps_on(make(grad_accum_steps=2), env)

    assert not leaves_equal(whole.params, make().init_train_state().params)
    assert_trees_close(accumulated, whole)
    for a, w in zip(accumulated_metrics, whole_metrics, strict=True):
        assert (
            set(a)
            == set(w)
            == {
                "loss",
                "policy_loss",
                "value_loss",
                "policy_target_entropy",
                "policy_kl",
                "grad_norm",
                "weight_norm",
                "update_ratio",
            }
        )
        assert_trees_close(a, w)


def test_grad_accum_updates_batch_norm_statistics_once_per_step(env, tmp_path):
    trainer = norm_trainer(env, tmp_path, train_batch_size=8, grad_accum_steps=2)
    ts = trainer.init_train_state()
    batch = random_batch(env, jax.random.PRNGKey(0))

    new_ts, _ = jax.jit(trainer.train_step)(ts, batch)

    # micro-batch i is samples i, i + 2, ..., each from the step's starting statistics
    nn = eqx.combine(ts.params, trainer.nn_static)
    states = [
        apply_nn(nn, ts.nn_state, batch.observation_nn[i::2])[1] for i in range(2)
    ]
    expected = jax.tree.map(
        lambda a, b, old: (a + b) / 2 if jnp.issubdtype(old.dtype, jnp.inexact) else a,
        *states,
        ts.nn_state,
    )
    assert_trees_close(new_ts.nn_state, expected)
    # BatchNorm counts one update
    counters = [
        (x, old)
        for x, old in zip(
            jax.tree.leaves(new_ts.nn_state), jax.tree.leaves(ts.nn_state), strict=True
        )
        if not jnp.issubdtype(x.dtype, jnp.inexact)
    ]
    assert counters and all(np.array_equal(x, old + 1) for x, old in counters)


# the weight average


# a replay buffer capacity no other test's arrays have, so the real trainer's replay buffer is
# the live arrays of its shape
REAL_CAPACITY = 37


class SumValidator:
    """Scores weights by the sum of their first array, so a resumed run's validation can be
    compared exactly."""

    def __call__(self, params):
        return {"engine_top1": jnp.sum(jax.tree.leaves(params)[0])}

    def get_config(self):
        return {"name": "sum"}


@pytest.fixture(scope="module")
def real(env, tmp_path_factory):
    """A Trainer with AlphaZero self-play, a network with BatchNorm, gradient accumulation, a
    data transform, a 2-epoch weight average with its own statistics, a validator, and a (fake)
    monitor. It saves its weights every epoch, and its state after 2 epochs."""
    network = eqx.nn.make_with_state(NormMLP)(
        2, env.num_actions, key=jax.random.PRNGKey(0)
    )
    eval_fn = make_nn_eval_fn(network[0], env.state_to_nn_input)
    return make_trainer(
        env,
        tmp_path_factory.mktemp("real"),
        network=network,
        evaluator=tiny_mcts(env, num_iterations=2, eval_fn=eval_fn),
        monitor=FakeMonitor(),
        memory_buffer=EpisodeReplayBuffer(capacity=REAL_CAPACITY),
        data_transform_fns=[swap_actions],
        grad_accum_steps=2,
        average_epochs=2,
        average_norm_batches=2,
        validators=[SumValidator()],
        save_weights_every=1,
        save_state_at=[2],
    )


@pytest.fixture(scope="module")
def real_run(real):
    """A 4-epoch run of the real trainer: a host copy of its output, what it logged by epoch, its
    weights and saved states, and the path of the state it saved after epoch 2."""
    real.monitor = FakeMonitor()
    output = snapshot(real.train_loop(seed=0, num_epochs=4))
    return SimpleNamespace(
        output=output,
        logged=real.monitor.by_epoch(),
        weights=checkpoint_epochs(real.weights_dir),
        states=state_epochs(real.ckpt_dir),
        path=state_path(real.ckpt_dir, 2),
    )


def test_a_real_run_trains_and_reports_its_metrics(real_run):
    output = real_run.output
    assert output.cur_epoch == 4 and int(output.train_state.step) == 4
    assert output.averaged == 4
    assert all(np.isfinite(x).all() for x in jax.tree.leaves(output.train_state.params))
    for epoch in range(4):
        assert real_run.logged[epoch].keys() == {
            "moves",
            "episodes",
            "buffer_samples",
            "buffer_distinct_positions",
            "buffer_distinct_fraction",
            "loss",
            "policy_loss",
            "policy_target_entropy",
            "policy_kl",
            "value_loss",
            "weight_norm",
            "update_ratio",
            "grad_norm",
            "grad_norm_max",
            "grad_norm_median",
            "grad_norm_spike",
            "loss_spike",
            "nonfinite_steps",
            "engine_top1",
            "epoch_seconds",
        }
    assert real_run.weights == [0, 1, 2, 3] and real_run.states == [2]


def test_runs_describe_every_metric_a_real_run_logs(real_run):
    logged = {name for metrics in real_run.logged.values() for name in metrics}
    undescribed = {
        name
        for name in logged
        if not any(
            fnmatch.fnmatchcase(name, p) and "description" in d
            for p, d in DECLARED.items()
        )
    }
    assert not undescribed


def test_train_loop_keeps_one_copy_of_the_replay_buffer(real, tmp_path, monkeypatch):
    monkeypatch.setattr(real, "ckpt_dir", str(tmp_path))
    shape = (real.batch_size, REAL_CAPACITY)

    def buffer_bytes(arrays):
        return sum(x.nbytes for x in arrays if x.shape[:2] == shape)

    # (bytes in one replay buffer, bytes in all live ones), as each epoch's training starts:
    # after its self-play metrics
    measured = []
    train_epoch = real.train_epoch

    def spy_train_epoch(key, buffer_state, *args, **kwargs):
        gc.collect()
        measured.append(
            (
                buffer_bytes(jax.tree.leaves(buffer_state)),
                buffer_bytes(jax.live_arrays()),
            )
        )
        return train_epoch(key, buffer_state, *args, **kwargs)

    monkeypatch.setattr(real, "train_epoch", spy_train_epoch)

    with warnings.catch_warnings():
        # every donated array is reused
        warnings.filterwarnings("error", message="Some donated buffers were not usable")
        real.train_loop(seed=0, num_epochs=2)

    assert len(measured) == 2
    for one, live in measured:
        assert one > 0
        assert live == one


def test_describe_fn():
    def loss(nn, nn_state, experience, scale=1.0, weight=2.0):
        return az_default_loss_fn(nn, nn_state, experience)

    assert describe_fn(partial(loss, weight=0.5)) == {
        "name": "loss",
        "scale": 1.0,
        "weight": 0.5,
    }
    assert describe_fn(az_default_loss_fn) == {"name": "az_default_loss_fn"}
    assert describe_fn(len) == {"name": "len"}
