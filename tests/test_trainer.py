"""Tests of the Trainer.

Most tests call one Trainer method on small hand-built states, or run the training loop with
self-play and training replaced by fakes that record their calls (see `fake_loop`), so that they
compile nothing. A few compile the real thing on the smallest configuration that shows what they
test: self-play's cycles, and (on one shared trainer, see `real`) a whole run, its exact
resumption, and the donation of the replay buffer."""

import fnmatch
import gc
import itertools
import json
import os
import re
import warnings
import zipfile
from dataclasses import dataclass, replace
from types import SimpleNamespace
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from conftest import collect_cycle
from seaglass import Monitor
from test_mcts import outer_loop_bodies

import turbozero.training.train as train_module
from turbozero.evaluators.alphazero import AlphaZero
from turbozero.evaluators.evaluation_fns import make_nn_eval_fn
from turbozero.evaluators.evaluator import EvalOutput, Evaluator
from turbozero.evaluators.mcts.action_selection import PUCTSelector
from turbozero.evaluators.mcts.mcts import MCTS, PlayoutCap
from turbozero.memory.replay_memory import BaseExperience, EpisodeReplayBuffer
from turbozero.monitoring import DECLARED
from turbozero.networks.azresnet import batch_norm
from turbozero.networks.utils import apply_nn
from turbozero.training.endgame_solve import EndgameSolve, Solved
from turbozero.training.loss_fns import az_default_loss_fn
from turbozero.training.train import (
    CollectionStats,
    SavedState,
    Trainer,
    TrainLoopOutput,
    _move_average,
    average_share,
    checkpoint_epochs,
    checkpoint_path,
    injected_hyperparams,
    read_state_meta,
    state_epochs,
    state_path,
    write_state_arrays,
)

# self-play steps per epoch: more than a game of the test environment's 3 moves, so that the

def collect_cycle(trainer: Trainer, key, state, params=None):
    """A self-play cycle in one environment, as `Trainer.collect_steps` runs them with an
    `advance_every` of 1: the move's search starts if none is in progress, runs a cycle, and
    the move is played if its search is done, the evaluator's state moving on with it."""
    state = trainer.start_searches(key, state)
    state = trainer.search(state, params)
    state, (done, action, ended) = trainer.play_moves(state, params)
    return replace(
        state,
        eval_state=trainer.evaluator.next_state(
            state.eval_state, action, ended, active=done
        ),
    )


class Collector:
    """`make_collector`'s `collect`, with its `trainer`, and `step`, a jitted cycle of its one
    environment (see `collect_cycle`)."""

    def __init__(self, trainer: Trainer):
        self.trainer = trainer
        self.step = jax.jit(jax.vmap(partial(collect_cycle, trainer)))

    def __call__(self, num_steps: int):
        state = self.trainer.init_collection_state(jax.random.PRNGKey(0))
        for i in range(num_steps):
            state = self.step(jax.random.split(jax.random.PRNGKey(i), 1), state)
        return state


@pytest.fixture(scope="session")
def make_collector():
    """Factory for self-play in a single environment, a cycle at a time (see `collect_cycle`).

    `make_collector(env, evaluator, max_episode_steps, ckpt_dir, **trainer_kwargs)` returns
    `collect(num_steps)`: the `CollectionState` after `num_steps` cycles from the initial
    state. `collect.trainer` is the trainer.
    """

    def make(env, evaluator, max_episode_steps, ckpt_dir, **trainer_kwargs):
        nn = eqx.nn.Linear(2, env.num_actions, key=jax.random.PRNGKey(0))
        trainer = Trainer(
            batch_size=1,
            train_batch_size=1,
            collection_steps_per_epoch=1,
            train_steps_per_epoch=1,
            nn=nn,
            loss_fn=az_default_loss_fn,
            optimizer=optax.sgd(1e-3),
            evaluator=evaluator,
            memory_buffer=EpisodeReplayBuffer(capacity=16),
            max_episode_steps=max_episode_steps,
            env_step_fn=env.step_fn,
            env_init_fn=env.init_fn,
            state_to_nn_input_fn=env.state_to_nn_input,
            ckpt_dir=str(ckpt_dir),
            **trainer_kwargs,
        )
        return Collector(trainer)

    return make



STEPS = 4


@pytest.fixture(scope="module")
def env(fixed_length_env):
    """A two-player environment whose games last 3 moves and pay (1, -1), with 2 actions."""
    return fixed_length_env(length=3)


class MLP(eqx.Module):
    """A small network without BatchNorm: its outputs for a batch don't depend on the batch's
    other samples."""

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


class TaggedEvaluator(Evaluator):
    """Plays the first legal move. Its value is `tag`, so the experiences it collects show which
    evaluator collected them."""

    def __init__(self, tag: float):
        super().__init__(discount=-1.0)
        self.tag = tag

    def init(self, *args, **kwargs):
        return jnp.zeros((1,))

    def reset(self, state):
        return state

    def evaluate(self, key, eval_state, env_state, root_metadata, **kwargs):
        action = jnp.argmax(root_metadata.action_mask)
        return EvalOutput(
            eval_state=eval_state,
            action=action,
            policy_weights=jax.nn.one_hot(action, root_metadata.action_mask.shape[-1]),
        )

    def get_value(self, state):
        return jnp.array(self.tag, dtype=jnp.float32)


def tiny_mcts(env, num_iterations=2, max_nodes=4, eval_fn=None, **kwargs):
    """An AlphaZero MCTS evaluator for `env`, by default with a uniform policy and a value of 0."""

    def uniform(state, params, key):  # pylint: disable=unused-argument
        return jnp.zeros((env.num_actions,)), jnp.array(0.0)

    return AlphaZero(MCTS)(
        eval_fn=eval_fn if eval_fn is not None else uniform,
        action_selector=PUCTSelector(),
        branching_factor=env.num_actions,
        max_nodes=max_nodes,
        num_iterations=num_iterations,
        **kwargs,
    )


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


def swap_actions(experience):
    """A data transform for the test environment: its two actions swapped."""
    return replace(
        experience,
        policy_mask=experience.policy_mask[::-1],
        policy_weights=experience.policy_weights[::-1],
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


def trained_state(trainer, steps=2):
    """`trainer`'s initial train state after `steps` optimizer updates (with gradients of ones),
    so that its params and optimizer state are no longer the initial ones."""
    ts = trainer.init_train_state()
    for _ in range(steps):
        grads = jax.tree.map(jnp.ones_like, ts.params)
        updates, opt_state = trainer.optimizer.update(grads, ts.opt_state, ts.params)
        ts = replace(
            ts,
            params=optax.apply_updates(ts.params, updates),
            opt_state=opt_state,
            step=ts.step + 1,
        )
    return ts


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
    fixed_length_env,
    scripted,
    make_collector,
    tmp_path,
    rewards,
    max_episode_steps,
    episodes,
    draws,
    first_player,
):
    env = fixed_length_env(length=3, rewards=rewards)
    collect = make_collector(
        env,
        scripted.first_legal,
        max_episode_steps,
        tmp_path,
        episode_metrics_fn=lambda r: {"draw": (r == 0).all(), "first": r[0]},
    )

    state = collect(num_steps=7)

    assert int(state.episodes[0]) == episodes
    assert float(state.episode_metrics["draw"][0]) == draws
    assert float(state.episode_metrics["first"][0]) == first_player
    # without episode_metrics_fn nothing is tracked
    assert (
        make_collector(env, scripted.first_legal, 3, tmp_path)(1).episode_metrics == {}
    )


class CountingEvaluator(Evaluator):
    """Plays the first legal action; its state counts its evaluations this episode, and is its value."""

    def __init__(self):
        super().__init__(discount=-1.0)

    def init(self, *args, **kwargs):
        return jnp.array(0, dtype=jnp.int32)

    def reset(self, state):
        return jnp.zeros_like(state)

    def evaluate(self, key, eval_state, env_state, root_metadata, **kwargs):
        action = jnp.argmax(root_metadata.action_mask)
        return EvalOutput(
            eval_state=eval_state + 1,
            action=action,
            policy_weights=jax.nn.one_hot(action, root_metadata.action_mask.shape[-1]),
        )

    def get_value(self, state):
        return state.astype(jnp.float32)


def test_self_play_stores_the_searchs_root_value(
    fixed_length_env, make_collector, tmp_path
):
    env = fixed_length_env(length=3)
    collect = make_collector(env, CountingEvaluator(), 10, tmp_path)

    buffer_state = collect(num_steps=4).buffer_state

    # the value as the evaluation left it: not after the evaluator stepped, nor after it was reset
    # at the end of the episode
    np.testing.assert_array_equal(
        buffer_state.buffer.search_value[0, :4], [1.0, 2.0, 3.0, 1.0]
    )


def test_self_play_stores_no_uninitialized_rewards(
    fixed_length_env, scripted, make_collector, tmp_path
):
    # games cut off after 2 of their 3 moves: their entries keep the reward they were stored with
    env = fixed_length_env(length=3)
    collect = make_collector(env, scripted.first_legal, 2, tmp_path)
    state = collect.trainer.init_collection_state(jax.random.PRNGKey(0))

    # on GPU, `empty` is uninitialized memory; on CPU it's zeros, so only the trace shows it
    jaxpr = jax.make_jaxpr(collect.step)(
        jax.random.split(jax.random.PRNGKey(0), 1), state
    )
    assert not re.search(r"\bempty\[", str(jaxpr))
    # two games, both cut off: nothing to sample, but their entries' rewards stay in the buffer
    buffer_state = collect(num_steps=4).buffer_state
    assert not buffer_state.populated.any()
    np.testing.assert_array_equal(buffer_state.buffer.reward, 0.0)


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

    def init(self, *args, **kwargs):
        return BudgetState(budget=jnp.array(3), searched=jnp.array(0))

    def reset(self, state):
        return replace(state, searched=jnp.zeros_like(state.searched))

    def step(self, state, action):
        return self.reset(state)

    def search_cycles(self):
        return 3

    def search_done(self, state, cycles):
        return cycles >= state.budget

    def search_cycle(self, key, state, cycle, *args, **kwargs):
        return replace(state, searched=state.searched + 1)

    def evaluate(self, key, eval_state, env_state, root_metadata, **kwargs):
        action = jnp.argmax(root_metadata.action_mask)
        return EvalOutput(
            eval_state=eval_state,
            action=action,
            policy_weights=jax.nn.one_hot(action, root_metadata.action_mask.shape[-1]),
        )

    def get_value(self, state):
        return state.searched.astype(jnp.float32)


def budget_collection(env, tmp_path, budgets, **kwargs):
    """A trainer with a `BudgetEvaluator`, and a collection state whose environments' searches
    take `budgets` cycles."""
    trainer = make_trainer(env, tmp_path, evaluator=BudgetEvaluator(), **kwargs)
    state = trainer.init_collection_state(jax.random.PRNGKey(0))
    eval_state = replace(state.eval_state, budget=jnp.array(budgets))
    return trainer, replace(state, eval_state=eval_state)


@pytest.mark.parametrize(
    "advance_every, moves, searches, in_progress",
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
    env, tmp_path, advance_every, moves, searches, in_progress
):
    trainer, state = budget_collection(
        env, tmp_path, [1, 3], advance_every=advance_every
    )
    keys = jax.random.split(jax.random.PRNGKey(1), trainer.batch_size)

    # 2 moves of the longest search: 6 cycles
    state = trainer.collect_steps(keys, state, None, 2)

    np.testing.assert_array_equal(state.moves, moves)
    np.testing.assert_array_equal(state.search_cycles, in_progress)
    # a move each 3-move game, and nothing else written
    np.testing.assert_array_equal(state.buffer_state.next_idx, moves)
    np.testing.assert_array_equal(state.episodes, np.array(moves) // 3)
    for i, searched in enumerate(searches):
        np.testing.assert_array_equal(
            state.buffer_state.buffer.search_value[i, : len(searched)], searched
        )


def test_playing_moves_leaves_an_environment_whose_search_is_not_done_as_it_is(
    env, tmp_path
):
    trainer, state = budget_collection(env, tmp_path, [2, 2])
    state = replace(state, search_cycles=jnp.array([1, 1]))

    def advance(s):
        s, (done, action, ended) = trainer.play_moves(s, None)
        return replace(
            s,
            eval_state=trainer.evaluator.next_state(
                s.eval_state, action, ended, active=done
            ),
        )

    advanced = jax.vmap(advance)(state)

    jax.tree.map(np.testing.assert_array_equal, advanced, state)


def test_each_move_starting_in_a_call_takes_the_calls_next_key(env, tmp_path):
    trainer, state = budget_collection(env, tmp_path, [1, 3], advance_every=1)
    keys = jax.random.split(jax.random.PRNGKey(1), trainer.batch_size)

    state = trainer.collect_steps(keys, state, None, 2)

    # of the 6 cycles' keys, the first's 6th move took the 6th, and the second's 2nd the 2nd
    np.testing.assert_array_equal(state.move_key[0], jax.random.split(keys[0], 6)[5])
    np.testing.assert_array_equal(state.move_key[1], jax.random.split(keys[1], 6)[1])


def uneven_search_collection(env, tmp_path, advance_every=1, **kwargs):
    """A trainer whose MCTS self-play searches take 2 or 4 cycles (a playout cap), in trees of
    10 nodes, and plays the moves of those done every `advance_every` cycles; and its
    collection state of 5 environments."""
    evaluator = tiny_mcts(
        env, num_iterations=3, max_nodes=10, playout_cap=PlayoutCap(0.5, 1)
    )
    trainer = make_trainer(
        env,
        tmp_path,
        evaluator=evaluator,
        batch_size=5,
        advance_every=advance_every,
        **kwargs,
    )
    return trainer, trainer.init_collection_state(jax.random.PRNGKey(0))


@pytest.mark.parametrize("moves_at_once", [1, 2, 5])
def test_self_play_moves_on_only_the_trees_of_the_moves_played(
    env, tmp_path, moves_at_once
):
    # `collect_steps` moves the trees on outside the vmap, those of the environments that played
    # `moves_at_once` at a time: as every environment's own cycle does (see `collect_cycle`)
    trainer, state = uneven_search_collection(
        env, tmp_path, moves_at_once=moves_at_once
    )
    keys = jax.random.split(jax.random.PRNGKey(1), 5)

    # `collect_steps` donates the state it's given
    collected = trainer.collect_steps(keys, jax.tree.map(jnp.copy, state), None, 3)

    cycles = 3 * trainer.evaluator.search_cycles()
    move_keys = jax.vmap(lambda k: jax.random.split(k, cycles))(keys)
    collect = jax.jit(jax.vmap(lambda k, s: collect_cycle(trainer, k, s)))
    started = np.zeros(5, dtype=int)
    for _ in range(cycles):
        starting = np.asarray(state.search_cycles == 0)
        state = collect(move_keys[np.arange(5), started], state)
        started += starting
    assert 0 < int(collected.moves.sum()) and int(collected.episodes.sum()) > 0
    jax.tree.map(np.testing.assert_array_equal, collected, state)


def test_playing_moves_reads_and_writes_only_the_trees_of_the_moves_played(
    env, tmp_path
):
    # in the loop of search cycles and plays, a pass over every tree (e.g. moving them all on,
    # under vmap) shows as an instruction writing a whole array of the trees' nodes; outside the
    # loops within it (the cycles', and moving on the played trees a few at a time). (Every 2
    # cycles: a loop of 1 cycle would be inlined.)
    trainer, state = uneven_search_collection(env, tmp_path, advance_every=2)
    keys = jax.random.split(jax.random.PRNGKey(1), 5)

    hlo = trainer.collect_steps.lower(trainer, keys, state, None, 3).compile().as_text()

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

    def init(self, *args, **kwargs):
        return PlyState(ply=jnp.array(0))

    def reset(self, state):
        return PlyState(ply=jnp.zeros_like(state.ply))

    def step(self, state, action):
        return PlyState(ply=state.ply + 1)

    def trains_on(self, state):
        return state.ply % 2 == 0

    def evaluate(self, key, eval_state, env_state, root_metadata, **kwargs):
        action = jnp.argmax(root_metadata.action_mask)
        return EvalOutput(
            eval_state=eval_state,
            action=action,
            policy_weights=jax.nn.one_hot(action, root_metadata.action_mask.shape[-1]),
        )

    def get_value(self, state):
        return state.ply.astype(jnp.float32)


def test_self_play_stores_only_the_moves_the_evaluator_trains_on(env, tmp_path):
    # and each once, untransformed: training transforms samples as it draws them
    trainer = make_trainer(
        env, tmp_path, evaluator=EveryOtherMove(), data_transform_fns=[swap_actions]
    )
    state = trainer.init_collection_state(jax.random.PRNGKey(0))
    keys = jax.random.split(jax.random.PRNGKey(1), trainer.batch_size)

    # two whole games of 3 moves, and a move of a third
    state = trainer.collect_steps(keys, state, None, 7)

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


def test_collection_metrics(env, tmp_path):
    trainer = make_trainer(
        env, tmp_path, episode_metrics_fn=lambda r: {"draw": (r == 0).all()}
    )
    state = trainer.init_collection_state(jax.random.PRNGKey(0))
    before = CollectionStats.of(state)
    # 3 finished entries in each environment, with observations (0, 0), (0, 0) and (1, 0) in the
    # first, and (0, 0) and (2, 0) in the second, whose third is of a game in progress: 5 samples,
    # 3 of them distinct
    buffer_state = written(state.buffer_state, 3)
    observations = jnp.zeros_like(buffer_state.buffer.observation_nn)
    observations = observations.at[0, 2, 0].set(1.0).at[1, 1, 0].set(2.0)
    buffer_state = replace(
        buffer_state,
        buffer=replace(buffer_state.buffer, observation_nn=observations),
        has_reward=buffer_state.has_reward.at[1, 2].set(False),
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
        {
            "moves": 8,
            "episodes": 4,
            "episode_draw": 0.25,
            "buffer_samples": 5,
            "buffer_distinct_positions": 3,
            "buffer_distinct_fraction": 0.6,
        }
    )
    # without episodes, no episode means
    no_episodes = replace(after, episodes=state.episodes)
    assert "episode_draw" not in trainer.collection_metrics(before, no_episodes)


# training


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



def test_self_play_updates_the_collection_state_in_place(real):
    state = real.init_collection_state(jax.random.PRNGKey(0))
    keys = jax.random.split(jax.random.PRNGKey(1), real.batch_size)
    ts = real.init_train_state()
    params = (ts.params, ts.nn_state)
    state_bytes = sum(x.nbytes for x in jax.tree.leaves(state))

    for num_steps in (0, STEPS):
        analysis = (
            Trainer.collect_steps.lower(real, keys, state, params, num_steps)
            .compile()
            .memory_analysis()
        )
        # every array of the returned state reuses the memory of the given one's
        assert analysis is not None
        assert analysis.alias_size_in_bytes == state_bytes

    stats = CollectionStats.of(state)
    new_state = real.collect_steps(keys, state, params, STEPS)

    assert all(x.is_deleted() for x in jax.tree.leaves(state))
    assert not any(x.is_deleted() for x in jax.tree.leaves(new_state))
    # the copied stats outlive the donated state
    assert not any(x.is_deleted() for x in jax.tree.leaves(vars(stats)))

