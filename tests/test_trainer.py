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
from typing import Any, cast

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from conftest import collect_cycle
from seaglass import Monitor
from test_mcts import outer_loop_bodies

import core.training.train as train_module
from core.evaluators.alphazero import AlphaZero
from core.evaluators.evaluation_fns import make_nn_eval_fn
from core.evaluators.evaluator import EvalOutput, Evaluator
from core.evaluators.mcts.action_selection import PUCTSelector
from core.evaluators.mcts.mcts import MCTS, PlayoutCap
from core.memory.replay_memory import BaseExperience, EpisodeReplayBuffer
from core.monitoring import DECLARED, RunDirMonitor
from core.networks.azresnet import (
    PreActConvNeXt,
    batch_norm,
    dead_expand_count,
    norm_maker,
    square_taps,
)
from core.networks.utils import apply_nn, apply_nn_with_outputs
from core.training.endgame_solve import EndgameSolve, Solved
from core.training.loss_fns import az_default_loss_fn
from core.training.train import (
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
# first epoch finishes games to train on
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


def a_saved_run(trainer, **changes):
    """A state of `trainer`'s run after 2 epochs, as `train_loop` would leave it: a replay
    buffer that has wrapped around with a game in progress, the train state after 2 updates, a
    weight average that isn't its weights, with 3 epochs in it, and an rng."""
    state = trainer.init_collection_state(jax.random.PRNGKey(0))
    state = replace(
        state,
        buffer_state=written(state.buffer_state, 11, in_progress=2),
        episodes=jnp.full_like(state.episodes, 3),
        moves=jnp.full_like(state.moves, 11),
    )
    train_state = trained_state(trainer)
    output = TrainLoopOutput(
        collection_state=state,
        train_state=train_state,
        average=jax.tree.map(lambda x: x + 0.5, train_state.params),
        key=jax.random.PRNGKey(5),
        averaged=3,
        cur_epoch=2,
    )
    return replace(output, **changes)


def save_a_state(trainer, **changes):
    """Saves `a_saved_run`. Returns its host copy and its path."""
    output = a_saved_run(trainer, **changes)
    return snapshot(output), trainer.save_state(output)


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
    and a move for each cycle it was asked for; training adds 1 to every param, counts a step,
    and reports a loss of 0. By default the buffer can always train (`can_train`); with `can_train=None`, the
    trainer's own check stands.

    Returns the calls, in order, as namespaces: self-play's `kind="collect"`, with `key`, `state`,
    `params` and `num_cycles`; training's `kind="train"`, with `key`, `buffer_state`,
    `num_steps`, `train_state`, the train state it got, and `result`, the one it returned.
    """

    def install(trainer, can_train=True):
        calls = []

        def collect_cycles(key, state, params, num_cycles):
            calls.append(
                SimpleNamespace(
                    kind="collect",
                    key=key,
                    state=state,
                    params=params,
                    num_cycles=num_cycles,
                )
            )
            return replace(
                state, episodes=state.episodes + 1, moves=state.moves + num_cycles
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

        monkeypatch.setattr(trainer, "collect_cycles", collect_cycles)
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


def offset_from(params, initial):
    """The one amount every weight of `params` is above `initial`'s (as `fake_loop` trains),
    over the 1-dimensional ones: an average rescales the others to its network's norms (see
    `_move_average`)."""
    gaps = np.concatenate(
        [
            (np.asarray(p, np.float64) - np.asarray(q, np.float64)).ravel()
            for p, q in zip(
                jax.tree.leaves(params), jax.tree.leaves(initial), strict=True
            )
            if np.ndim(p) < 2
        ]
    )
    np.testing.assert_allclose(gaps, gaps[0], atol=1e-5)
    return float(gaps[0])


# construction and configuration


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
    assert config["loss_fn"] == {
        "name": "az_default_loss_fn",
        "value_weight": 0.5,
        "score_weight": 0.02,
        "tail_weight": 1.0,
    }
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
    assert [c.num_cycles for c in of_kind(calls, "collect")] == [STEPS] * 3
    assert [c.num_steps for c in of_kind(calls, "train")] == [1] * 3
    assert monitor.activities == [
        "epoch 0/3: self-play",
        "epoch 0/3: training",
        "epoch 0/3: validation",
        "epoch 0/3: saving weights",
        "epoch 1/3: self-play",
        "epoch 1/3: training",
        "epoch 2/3: self-play",
        "epoch 2/3: training",
        "epoch 2/3: validation",
        "epoch 2/3: saving weights",
    ]
    # validated every other epoch, logged under the average's name
    assert logged(monitor, "top1") == {0: 1.0, 2: 1.0}
    assert len(validator.calls) == 2
    assert checkpoint_epochs(trainer.weights_dir) == [0, 2]
    assert trainer.weights_dir == os.path.join(str(tmp_path), "avg1")
    assert monitor.finished == ["finished"]


@pytest.mark.parametrize(
    "average_epochs, offsets",
    # the averages after each epoch's training (which adds 1): with a warmup of 1, a 2-epoch
    # average is the mean of the last 2 epochs' weights; an average over 1 epoch is the
    # network's weights
    [(2, [1.0, 1.5, 2.25, 3.125]), (1, [1.0, 2.0, 3.0, 4.0])],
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
    # each epoch's validation scores the average after its training, the last epoch's too
    assert [offset_from(p[0], initial) for p in validator.calls] == pytest.approx(
        offsets
    )
    # which the next epoch's self-play plays; the first plays the initial weights
    assert [offset_from(c.params[0], initial) for c in collects] == pytest.approx(
        [0.0, *offsets[:-1]]
    )
    for c, params in zip(collects[1:], validator.calls, strict=False):
        assert params is c.params
    # an average over 1 epoch is the weights each epoch trained
    if average_epochs == 1:
        for params, t in zip(validator.calls, of_kind(calls, "train"), strict=True):
            assert leaves_equal(params[0], t.result.params)
    # the network's own weights trained on, every epoch
    assert offset_from(output.train_state.params, initial) == pytest.approx(4.0)
    assert offset_from(output.average, initial) == pytest.approx(offsets[-1])
    assert output.averaged == 4


@pytest.mark.parametrize("why", ["no batch", "no steps"])
def test_an_epoch_that_doesnt_train_leaves_the_average_as_it_is(
    env, tmp_path, fake_loop, capsys, why
):
    validator = FakeValidator()
    trainer = make_trainer(
        env,
        tmp_path,
        validators=[validator],
        train_steps_per_epoch=0 if why == "no steps" else 1,
    )
    calls = fake_loop(trainer, can_train=why == "no steps")

    output = trainer.train_loop(seed=0, num_epochs=2)

    assert [c.kind for c in calls] == ["collect", "collect"]
    assert leaves_equal(output.train_state, trainer.init_train_state())
    # nothing new to take in: the average stays the initial weights, with no epochs in it
    initial = trainer.init_train_state().params
    assert output.averaged == 0 and leaves_equal(output.average, initial)
    assert all(leaves_equal(p[0], initial) for p in validator.calls)
    said = capsys.readouterr().out
    assert ("epoch 0: the replay buffer can't sample a batch yet" in said) == (
        why == "no batch"
    )


def test_train_loop_reports_to_the_monitor(env, tmp_path, fake_loop):
    monitor = FakeMonitor()
    trainer = make_trainer(
        env,
        tmp_path,
        validators=[FakeValidator()],
        monitor=monitor,
        extra_config={"note": "hello"},
    )
    fake_loop(trainer)

    trainer.train_loop(seed=3, num_epochs=2)

    (config,) = monitor.started
    assert config["run"] == {"seed": 3, "num_epochs": 2}
    # it ends at epoch 1
    assert monitor.totals == [1]
    assert config["batch_size"] == 2 and config["note"] == "hello"
    assert "parent" not in config
    for epoch in range(2):
        metrics = monitor.by_epoch()[epoch]
        assert metrics["loss"] == 0 and metrics["top1"] == 1
        assert metrics["fake_episodes"] == 2
    assert monitor.finished == ["finished"]


@pytest.mark.parametrize(
    "error, status",
    [(RuntimeError("boom"), "crashed"), (KeyboardInterrupt(), "stopped")],
)
def test_an_interrupted_train_loop_tells_the_monitor(
    env, tmp_path, fake_loop, monkeypatch, error, status
):
    monitor = FakeMonitor()
    trainer = make_trainer(env, tmp_path, monitor=monitor)
    fake_loop(trainer)

    def interrupt(*args, **kwargs):
        raise error

    monkeypatch.setattr(trainer, "train_epoch", interrupt)

    with pytest.raises(type(error)):
        trainer.train_loop(seed=0, num_epochs=1)

    assert monitor.finished == [status]


def test_a_continued_run_gets_the_keys_it_would_have_without_stopping(
    env, tmp_path, fake_loop
):
    straight = make_trainer(env, tmp_path / "straight", average_epochs=2)
    straight_calls = fake_loop(straight)
    expected = straight.train_loop(seed=0, num_epochs=3)
    stopped = make_trainer(env, tmp_path / "stopped", average_epochs=2)
    calls = fake_loop(stopped)
    first = stopped.train_loop(seed=0, num_epochs=1)
    calls.clear()

    # the seed is the stopped run's rng's, whatever is passed
    output = stopped.train_loop(seed=1, num_epochs=3, initial_state=first)

    # after epoch 0's self-play and training
    assert [c.kind for c in calls] == [c.kind for c in straight_calls[2:]]
    for call, straight_call in zip(calls, straight_calls[2:], strict=True):
        np.testing.assert_array_equal(call.key, straight_call.key)
    assert output.cur_epoch == 3 and output.averaged == expected.averaged == 3
    assert leaves_equal(output.average, expected.average)


def test_states_are_saved_at_and_every(env, tmp_path, fake_loop):
    trainer = make_trainer(env, tmp_path, save_state_at=[3], save_state_every=2)
    fake_loop(trainer)
    assert [e for e in range(1, 9) if trainer.should_save_state(e)] == [2, 3, 4, 6, 8]

    trainer.train_loop(seed=0, num_epochs=6)

    # the newest, and those at save_state_at
    assert state_epochs(str(tmp_path)) == [3, 6]
    meta = read_state_meta(state_path(str(tmp_path), 6))
    assert (meta["epoch"], meta["num_envs"], meta["buffer_capacity"]) == (6, 2, 8)
    assert meta["averaged"] == 6
    assert meta["config"]["batch_size"] == 2 and meta["parent"] is None
    # no weights unless asked for
    assert checkpoint_epochs(trainer.weights_dir) == []


def test_saved_weights_are_the_averages_with_its_own_statistics(
    env, tmp_path, fake_loop, monkeypatch
):
    # its own network state (here a marked one) wherever the average stands in for the
    # network: self-play, validation and its saved weights
    validator = FakeValidator()
    trainer = norm_trainer(
        env,
        tmp_path,
        average_epochs=2,
        validators=[validator],
        save_weights_every=1,
    )
    calls = fake_loop(trainer)

    def marked(key, buffer_state, average):
        return jax.tree.map(
            lambda x: x + 7 if jnp.issubdtype(x.dtype, jnp.inexact) else x,
            trainer.nn_state,
        )

    monkeypatch.setattr(trainer, "average_norm_state", marked)

    output = trainer.train_loop(seed=0, num_epochs=3)

    template = (trainer.init_train_state().params, trainer.nn_state)
    assert checkpoint_epochs(str(tmp_path / "avg2")) == [0, 1, 2]
    collects = of_kind(calls, "collect")
    saved = []
    for epoch in range(3):
        with open(checkpoint_path(str(tmp_path / "avg2"), epoch), "rb") as f:
            saved.append(eqx.tree_deserialise_leaves(f, template))
        # the average its epoch validated, which the next epoch plays
        assert leaves_equal(saved[epoch], validator.calls[epoch])
        if epoch < 2:
            assert validator.calls[epoch] is collects[epoch + 1].params
        assert leaves_equal(saved[epoch][1], marked(None, None, None))
    # the first epoch's is its training's own weights (an average's first share is 1), and
    # the last epoch's the average the run ends with
    assert leaves_equal(saved[0][0], of_kind(calls, "train")[0].result.params)
    assert leaves_equal(saved[-1][0], output.average)


def test_raw_weights_are_saved_as_the_average_takes_them_in(env, tmp_path, fake_loop):
    trainer = make_trainer(env, tmp_path, average_epochs=2, save_raw_every=2)
    calls = fake_loop(trainer)

    trainer.train_loop(seed=0, num_epochs=4)

    # after every 2nd epoch's training, the weights it trained
    assert checkpoint_epochs(trainer.raw_dir) == [0, 2]
    assert trainer.raw_dir == str(tmp_path / "raw")
    template = (trainer.init_train_state().params, trainer.nn_state)
    for epoch in (0, 2):
        with open(checkpoint_path(trainer.raw_dir, epoch), "rb") as f:
            saved = eqx.tree_deserialise_leaves(f, template)
        trained = of_kind(calls, "train")[epoch].result
        assert leaves_equal(saved, (trained.params, trained.nn_state))
    # and no average's weights unless asked for
    assert checkpoint_epochs(trainer.weights_dir) == []


def test_raw_and_average_weights_of_an_epoch_are_counterparts(env, tmp_path, fake_loop):
    trainer = make_trainer(
        env,
        tmp_path,
        average_epochs=2,
        average_warmup=1,
        save_raw_every=1,
        save_weights_every=1,
    )
    fake_loop(trainer)

    trainer.train_loop(seed=0, num_epochs=3)

    template = (trainer.init_train_state().params, trainer.nn_state)
    initial = template[0]

    def offset(directory, epoch):
        with open(checkpoint_path(directory, epoch), "rb") as f:
            return offset_from(eqx.tree_deserialise_leaves(f, template)[0], initial)

    # raw/<epoch> is the weights avg2/<epoch> just took in (halfway, after the first)
    assert [offset(trainer.raw_dir, e) for e in range(3)] == pytest.approx([1, 2, 3])
    assert [offset(trainer.weights_dir, e) for e in range(3)] == pytest.approx(
        [1, 1.5, 2.25]
    )


def test_a_run_dir_monitor_gets_the_runs_files(env, tmp_path, fake_loop):
    run_dir = tmp_path / "run"
    trainer = make_trainer(
        env,
        tmp_path / "ckpt",
        validators=[FakeValidator()],
        extra_config={"note": "hello"},
        monitor=RunDirMonitor(run_dir),
    )
    fake_loop(trainer)

    trainer.train_loop(seed=3, num_epochs=2)

    config = json.loads((run_dir / "config.json").read_text())
    assert config["run"] == {"seed": 3, "num_epochs": 2}
    assert config["batch_size"] == 2 and config["note"] == "hello"
    rows = [
        json.loads(line)
        for line in (run_dir / "metrics.jsonl").read_text().splitlines()
    ]
    # each row has its epoch and when it was written; the loop's jax scalars are plain numbers
    assert all(isinstance(row["time"], float) for row in rows)
    by_step: dict[int, dict] = {}
    for row in rows:
        by_step.setdefault(row.pop("step"), {}).update(row)
    assert set(by_step) == {0, 1}
    for metrics in by_step.values():
        assert metrics["loss"] == 0 and metrics["top1"] == 1
        assert metrics["fake_episodes"] == 2 and metrics["epoch_seconds"] > 0
    assert (run_dir / "status").read_text() == "finished"


def test_epoch_seconds_are_logged_each_epoch(env, tmp_path, fake_loop):
    monitor = FakeMonitor()
    trainer = make_trainer(env, tmp_path, monitor=monitor)
    fake_loop(trainer)

    trainer.train_loop(seed=0, num_epochs=2)

    seconds = logged(monitor, "epoch_seconds")
    assert set(seconds) == {0, 1} and all(s > 0 for s in seconds.values())


def test_resume_loads_the_newest_state_and_drops_the_weights_after_it(env, tmp_path):
    trainer = make_trainer(env, tmp_path, monitor=FakeMonitor(run_id="the-run"))
    trainer.parent = {"path": "elsewhere"}
    for epoch in range(4):
        weights = (trainer.init_train_state().params, trainer.nn_state)
        trainer.save_weights(weights, epoch)
        trainer.save_weights(weights, epoch, trainer.raw_dir)
    saved, _ = save_a_state(trainer)
    # as in a new process
    resumed = make_trainer(env, tmp_path, monitor=FakeMonitor())

    state = resumed.resume()

    # train state, weight average, replay buffer, games, search states, rng
    assert jax.tree.all(jax.tree.map(np.array_equal, snapshot(state), saved))
    # the continued run saves its weights from the state on again
    assert checkpoint_epochs(resumed.weights_dir) == [0, 1]
    assert checkpoint_epochs(resumed.raw_dir) == [0, 1]
    # it goes on logging to the run's monitor run, and records the same parent
    assert resumed.monitor is not None and resumed.monitor.run_id == "the-run"
    assert resumed.parent == {"path": "elsewhere"}


@pytest.mark.parametrize(
    "method, kwargs, match",
    [
        ("resume", {"batch_size": 3}, "saved with 2 self-play environments"),
        # an exact continuation needs search states of the same size
        (
            "resume",
            {"max_nodes": 8},
            "the saved collection state doesn't match this run's",
        ),
        ("resume", {"optimizer": optax.sgd(1e-3)}, "the saved train state doesn't"),
        ("branch", {"batch_size": 3}, "saved with 2 self-play environments"),
        ("fork", {"batch_size": 3}, "saved with 2 self-play environments"),
        ("fork", {"optimizer": optax.sgd(1e-3)}, "the saved train state doesn't"),
    ],
)
def test_saved_states_must_fit_the_trainer(env, tmp_path, method, kwargs, match):
    _, path = save_a_state(
        make_trainer(env, tmp_path / "trunk", evaluator=tiny_mcts(env))
    )
    if "max_nodes" in kwargs:
        kwargs = {"evaluator": tiny_mcts(env, max_nodes=kwargs["max_nodes"])}
    trainer = make_trainer(
        env, tmp_path / "other", **{"evaluator": tiny_mcts(env), **kwargs}
    )

    with pytest.raises(ValueError, match=match):
        if method == "resume":
            trainer.resume(path)
        elif method == "branch":
            trainer.branch(path)
        else:
            trainer.fork(path, jax.random.PRNGKey(0))


def test_a_state_of_another_format_is_refused(env, tmp_path, monkeypatch):
    trainer = make_trainer(env, tmp_path)
    current = train_module.STATE_FORMAT
    monkeypatch.setattr(train_module, "STATE_FORMAT", 2)
    _, path = save_a_state(trainer)
    monkeypatch.setattr(train_module, "STATE_FORMAT", current)

    with pytest.raises(
        ValueError, match="format 2, this version reads formats 3, 4, 5"
    ):
        trainer.resume(path)


def test_a_format_3_state_with_uncompressed_arrays_loads_as_format_4(env, tmp_path):
    trainer = make_trainer(env, tmp_path)
    _, path = save_a_state(trainer)
    with SavedState(path) as state:
        arrays = {name.removesuffix(".npy.zst"): None for name in state.names}
        arrays = {name: state[name] for name in arrays}
    meta = json.loads(str(arrays["meta"]))
    # as format 4 saved it, and as format 3 did: the same arrays, as plain .npy entries
    path4, path3 = str(tmp_path / "state-4.npz"), str(tmp_path / "state-3.npz")
    write_state_arrays(
        path4, {**arrays, "meta": np.array(json.dumps({**meta, "format": 4}))}
    )
    arrays["meta"] = np.array(json.dumps({**meta, "format": 3}))
    with zipfile.ZipFile(path3, "w", allowZip64=True) as f:
        for name, x in arrays.items():
            with f.open(f"{name}.npy", "w", force_zip64=True) as entry:
                np.lib.format.write_array(entry, x, allow_pickle=False)

    format3, format4 = trainer.load_state(path3), trainer.load_state(path4)

    assert format3.averaged == format4.averaged
    for x, y in zip(
        jax.tree.leaves(snapshot(format3)),
        jax.tree.leaves(snapshot(format4)),
        strict=True,
    ):
        np.testing.assert_array_equal(x, y)


@pytest.mark.parametrize("method", ["resume", "branch", "fork"])
def test_a_format_4_states_average_takes_in_its_last_epochs_weights(
    env, tmp_path, monkeypatch, capsys, method
):
    # format 4's loop moved the average as the next epoch started: its states' average lacks
    # the weights their last epoch trained, so loading one moves it as that loop would have,
    # exactly once
    trainer = make_trainer(
        env,
        tmp_path,
        average_epochs=4,
        average_warmup=1,
        long_average_epochs=16,
    )
    with monkeypatch.context() as m:
        m.setattr(train_module, "STATE_FORMAT", 4)
        saved, path = save_a_state(
            trainer,
            long_average=jax.tree.map(
                lambda x: x + 0.25, trained_state(trainer).params
            ),
        )

    loaded = {
        "resume": lambda: trainer.resume(path),
        "branch": lambda: trainer.branch(path),
        "fork": lambda: trainer.fork(path, jax.random.PRNGKey(0)),
    }[method]()

    # 3 epochs in it: shares of 1/4, and of 1/4 for the 16-epoch one too
    params = saved.train_state.params
    assert loaded.averaged == 4
    assert leaves_equal(
        loaded.average, _move_average(saved.average, params, jnp.float32(0.25))
    )
    assert leaves_equal(
        loaded.long_average,
        _move_average(saved.long_average, params, jnp.float32(0.25)),
    )
    assert leaves_equal(loaded.train_state, saved.train_state)
    assert "is a format-4 state" in capsys.readouterr().out
    # saved again, it's a format-5 state, which loads as saved
    trainer.save_state(replace(loaded, cur_epoch=3))
    again = trainer.load_state(state_path(str(tmp_path), 3))
    assert again.averaged == 4 and leaves_equal(again.average, loaded.average)
    assert read_state_meta(state_path(str(tmp_path), 3))["format"] == 5


def test_saved_state_arrays_read_back_as_written(tmp_path):
    arrays = {
        "meta": np.array(json.dumps({"format": 4, "name": "é"})),
        "board": np.arange(-1, 2, dtype=np.int32).repeat(40_000).reshape(30, 4000),
        "mask": np.eye(65, dtype=bool),
        "empty": np.zeros((0, 3), np.float32),
        "key": jax.random.PRNGKey(3),
    }
    path = str(tmp_path / "state-1.npz")
    write_state_arrays(path, arrays)

    with SavedState(path) as saved:
        for name, x in arrays.items():
            got = saved[name]
            assert got.dtype == np.asarray(x).dtype and got.shape == np.shape(x)
            np.testing.assert_array_equal(got, np.asarray(x))


# forks and branches of a saved run


def by_age(buffer_state, *entry_data):
    """Which of a replay buffer's entries can be sampled, and the entries (with `entry_data`'s),
    each environment's newest first."""
    next_idx = np.asarray(buffer_state.next_idx)
    capacity = buffer_state.populated.shape[1]
    index = (next_idx[:, None] - 1 - np.arange(capacity)) % capacity

    def take(x):
        x = np.asarray(x)
        return np.take_along_axis(
            x, index.reshape(index.shape + (1,) * (x.ndim - 2)), 1
        )

    sampleable = take(
        np.asarray(buffer_state.populated) & np.asarray(buffer_state.has_reward)
    )
    return sampleable, jax.tree.map(take, (buffer_state.buffer, *entry_data))


def test_a_fork_starts_from_the_saved_network_average_and_buffer(env, tmp_path):
    saved, path = save_a_state(make_trainer(env, tmp_path / "trunk"))
    fork = make_trainer(env, tmp_path / "fork")
    key = jax.random.PRNGKey(7)

    start = fork.fork(path, key)

    # a new run: epoch 0, with its own rng
    assert start.cur_epoch == 0
    np.testing.assert_array_equal(start.key, key)
    # the saved network and optimizer state, and its average with the epochs in it
    assert leaves_equal(start.train_state, saved.train_state)
    assert leaves_equal(start.average, saved.average) and start.averaged == 3
    # the collection state as saved: its replay buffer with the game in progress, and the games
    # and their search states, so self-play goes on as the saved run's would
    assert not saved.collection_state.buffer_state.has_reward.all()
    assert leaves_equal(start.collection_state, saved.collection_state)


def test_a_fork_keeps_the_games_waiting_for_solves(env, tmp_path):
    # a fork labels the saved run's finished games waiting for their solves, as the saved run
    # would have, rather than leaving their places in the buffer empty
    trunk = solving_trainer(env, tmp_path / "trunk")
    output = a_saved_run(trunk)
    pending = output.collection_state.pending
    assert pending is not None
    pending = replace(
        pending,
        added=jnp.array([2, 1], dtype=jnp.int32),
        entry_solve=pending.entry_solve.at[:, :3].set(0),
    )
    saved = snapshot(pending)
    path = trunk.save_state(
        replace(
            output, collection_state=replace(output.collection_state, pending=pending)
        )
    )

    forked = solving_trainer(env, tmp_path / "fork").fork(path, jax.random.PRNGKey(0))

    assert leaves_equal(forked.collection_state.pending, saved)
    # and so does a resumed run
    resumed = solving_trainer(env, tmp_path / "trunk").load_state(path)
    assert leaves_equal(resumed.collection_state.pending, saved)


@pytest.mark.parametrize("capacity", [4, 16])
def test_a_fork_resizes_the_replay_buffer(env, tmp_path, capacity, capsys):
    saved, path = save_a_state(make_trainer(env, tmp_path / "trunk"))
    fork = make_trainer(
        env, tmp_path / "fork", memory_buffer=EpisodeReplayBuffer(capacity=capacity)
    )

    loaded = fork.fork(path, jax.random.PRNGKey(0)).collection_state

    saved_ok, saved_data = by_age(saved.collection_state.buffer_state)
    ok, data = by_age(loaded.buffer_state)
    kept = min(8, capacity)
    # each environment's newest entries, as many as fit, at the same ages, with the games in
    # progress
    np.testing.assert_array_equal(ok[:, :kept], saved_ok[:, :kept])
    assert not ok[:, kept:].any()
    for x, y in zip(jax.tree.leaves(data), jax.tree.leaves(saved_data), strict=True):
        np.testing.assert_array_equal(
            x[:, :kept][ok[:, :kept]], y[:, :kept][ok[:, :kept]]
        )
    assert f"resized from 8 to {capacity}" in capsys.readouterr().out


def test_a_fork_without_the_replay_buffer(env, tmp_path):
    saved, path = save_a_state(make_trainer(env, tmp_path / "trunk"))
    # the number of environments needn't match without it
    fork = make_trainer(env, tmp_path / "fork", batch_size=3)

    start = fork.fork(path, jax.random.PRNGKey(0), replay_buffer=False)

    assert leaves_equal(start.train_state, saved.train_state)
    assert leaves_equal(start.average, saved.average)
    assert start.collection_state.episodes.shape == (3,)
    assert not np.asarray(start.collection_state.buffer_state.populated).any()


def test_a_fork_records_its_parent(env, tmp_path, fake_loop):
    saved, path = save_a_state(make_trainer(env, tmp_path / "trunk"))
    monitor = FakeMonitor()
    fork = make_trainer(env, tmp_path / "fork", monitor=monitor, save_state_at=[1])
    calls = fake_loop(fork)

    # a directory: its newest state
    fork.train_loop(seed=1, num_epochs=1, fork_from=str(tmp_path / "trunk"))

    parent = {
        "path": os.path.abspath(path),
        "epoch": 2,
        "replay_buffer": True,
        "monitor_run": None,
        "parent": None,
    }
    assert monitor.started[0]["parent"] == parent
    # it trains on the saved replay buffer, with the games that were in progress
    np.testing.assert_array_equal(
        of_kind(calls, "train")[0].buffer_state.populated,
        saved.collection_state.buffer_state.populated,
    )
    # its own saved states record it, for forks of the fork
    meta = read_state_meta(state_path(fork.ckpt_dir, 1))
    assert (meta["parent"], meta["monitor_run"]) == (parent, monitor.run_id)
    # a resumed fork goes on logging to its monitor run, and records the same parent
    resumed = make_trainer(env, tmp_path / "fork", monitor=FakeMonitor())
    fake_loop(resumed)
    resumed.train_loop(seed=1, num_epochs=2, initial_state=resumed.resume())
    assert resumed.monitor is not None and resumed.monitor.run_id == monitor.run_id
    assert resumed.parent == parent


def test_a_branch_with_the_runs_own_settings_carries_on_exactly(
    env, tmp_path, fake_loop
):
    straight = make_trainer(env, tmp_path / "straight", average_epochs=2)
    straight_calls = fake_loop(straight)
    expected = straight.train_loop(seed=0, num_epochs=4)
    trunk = make_trainer(
        env,
        tmp_path / "trunk",
        average_epochs=2,
        save_state_at=[2],
        save_weights_every=1,
    )
    fake_loop(trunk)
    trunk.train_loop(seed=0, num_epochs=2)
    monitor = FakeMonitor()
    branch = make_trainer(
        env,
        tmp_path / "branch",
        average_epochs=2,
        monitor=monitor,
        save_weights_every=1,
    )
    calls = fake_loop(branch)

    # the seed is the run's rng's, whatever is passed
    output = branch.train_loop(
        seed=1, num_epochs=4, initial_state=branch.branch(str(tmp_path / "trunk"))
    )

    # the run goes on as if it hadn't stopped: the same weights, average and keys
    assert leaves_equal(output.train_state, expected.train_state)
    assert leaves_equal(output.average, expected.average)
    assert len(calls) == 4
    for call, straight_call in zip(calls, straight_calls[-4:], strict=True):
        assert call.kind == straight_call.kind
        np.testing.assert_array_equal(call.key, straight_call.key)
    # in its own directory and monitor run, which records where it branched from
    assert checkpoint_epochs(branch.weights_dir) == [2, 3]
    assert checkpoint_epochs(trunk.weights_dir) == [0, 1]
    assert monitor.started[0]["parent"] == {
        "path": os.path.abspath(state_path(str(tmp_path / "trunk"), 2)),
        "epoch": 2,
        "branch": True,
        "monitor_run": None,
        "parent": None,
    }


def saved_mid_move(trainer):
    """Saves a state of `trainer`'s run after 2 epochs, with 6 entries in its replay buffer and
    every environment's move one search cycle in. Returns its path."""
    output = a_saved_run(trainer)
    state = replace(
        output.collection_state,
        buffer_state=written(output.collection_state.buffer_state, 6),
        moves=jnp.full_like(output.collection_state.moves, 6),
        search_cycles=jnp.ones_like(output.collection_state.search_cycles),
    )
    return trainer.save_state(replace(output, collection_state=state))


def capacity(collection_state):
    """The size of a collection state's search trees."""
    return collection_state.eval_state.parents.shape[-1]


@pytest.mark.parametrize("bigger", [False, True])
def test_a_branch_keeps_the_search_states_only_if_they_fit_its_search(
    env, tmp_path, bigger, capsys
):
    small, big = tiny_mcts(env, 2, 4), tiny_mcts(env, 6, 8)
    path = saved_mid_move(make_trainer(env, tmp_path / "trunk", evaluator=small))
    branch = make_trainer(env, tmp_path / "branch", evaluator=big if bigger else small)

    start = branch.branch(path)

    # a bigger search starts new trees, its moves in progress searched again from the start
    assert capacity(start.collection_state) == (8 if bigger else 4)
    np.testing.assert_array_equal(
        start.collection_state.search_cycles, np.full(2, 0 if bigger else 1)
    )
    assert ("new search states" in capsys.readouterr().out) == bigger
    # the rest of the run as it was saved
    assert start.cur_epoch == 2 and start.averaged == 3
    assert int(start.collection_state.moves[0]) == 6
    np.testing.assert_array_equal(
        start.collection_state.buffer_state.populated[:, :6], True
    )
    assert leaves_equal(start.train_state, trained_state(branch))


def pcr_mcts(env, **changes):
    """A `tiny_mcts` with a playout cap, in trees of 10 nodes; `changes` its settings."""
    kwargs = {
        "num_iterations": 3,
        "max_nodes": 10,
        "playout_cap": PlayoutCap(0.5, 1),
        **changes,
    }
    return tiny_mcts(env, **kwargs)


def saved_mid_fast_search(trainer):
    """Saves a state of `trainer`'s run after 2 epochs with every environment's move one
    search cycle in, the first environment's a fast search (see `PlayoutCap`). Returns its
    host copy and its path."""
    output = a_saved_run(trainer)
    state = output.collection_state
    state = replace(
        state,
        search_cycles=jnp.ones_like(state.search_cycles),
        eval_state=replace(state.eval_state, fast=jnp.array([True, False])),
    )
    output = replace(output, collection_state=state)
    return snapshot(output), trainer.save_state(output)


@pytest.mark.parametrize(
    "changes",
    [
        {"playout_cap": None},
        {"playout_cap": PlayoutCap(0.25, 1)},
        {"num_iterations": 5},
        {"dirichlet_epsilon": 0.5},
    ],
)
@pytest.mark.parametrize("start", ["branch", "fork"])
def test_a_search_with_other_settings_starts_new_search_states(
    env, tmp_path, capsys, changes, start
):
    # trees of the same size, so the saved search states' arrays fit: e.g. a branch from
    # searches with a playout cap to full ones, whose saved fast flags would stop it storing
    # the positions of the moves in progress
    _, path = saved_mid_fast_search(
        make_trainer(env, tmp_path / "trunk", evaluator=pcr_mcts(env))
    )
    trainer = make_trainer(env, tmp_path / start, evaluator=pcr_mcts(env, **changes))

    loaded = (
        trainer.branch(path)
        if start == "branch"
        else trainer.fork(path, jax.random.PRNGKey(0))
    )

    state = loaded.collection_state
    assert capacity(state) == 10
    np.testing.assert_array_equal(state.search_cycles, [0, 0])
    assert not np.asarray(state.eval_state.fast).any()
    out = capsys.readouterr().out
    assert ("new search states" if start == "branch" else "searched again") in out
    # the rest of the run as it was saved
    assert int(state.moves[0]) == 11 and int(state.episodes[0]) == 3


@pytest.mark.parametrize("start", ["resume", "branch"])
def test_the_same_search_keeps_its_saved_search_states(env, tmp_path, start, capsys):
    saved, path = saved_mid_fast_search(
        make_trainer(env, tmp_path / "trunk", evaluator=pcr_mcts(env))
    )
    ckpt_dir = tmp_path / ("trunk" if start == "resume" else "branch")
    trainer = make_trainer(env, ckpt_dir, evaluator=pcr_mcts(env))

    loaded = trainer.resume(path) if start == "resume" else trainer.branch(path)

    # every array of it, the fast flags too
    assert leaves_equal(loaded.collection_state, saved.collection_state)
    np.testing.assert_array_equal(loaded.collection_state.eval_state.fast, [1, 0])
    if start == "branch":
        assert "its search's states kept" in capsys.readouterr().out


def test_full_searches_store_every_environments_positions_whatever_their_fast_flags(
    env, tmp_path
):
    # self-play without a playout cap, from search states with fast flags left in them (e.g.
    # loaded from a run with one): every environment's moves are stored
    trainer = make_trainer(
        env, tmp_path, evaluator=pcr_mcts(env, playout_cap=None), batch_size=4
    )
    state = trainer.init_collection_state(jax.random.PRNGKey(0))
    state = replace(
        state,
        eval_state=replace(state.eval_state, fast=jnp.array([True, False, True, True])),
    )
    keys = jax.random.split(jax.random.PRNGKey(1), 4)

    state = trainer.collect_steps(keys, state, None, 2)

    np.testing.assert_array_equal(state.moves, [2] * 4)
    np.testing.assert_array_equal(state.buffer_state.next_idx, [2] * 4)
    assert not np.asarray(state.eval_state.fast).any()


def test_a_branch_takes_its_trainers_buffer_capacity(env, tmp_path, capsys):
    saved, path = save_a_state(make_trainer(env, tmp_path / "trunk"))
    branch = make_trainer(
        env, tmp_path / "branch", memory_buffer=EpisodeReplayBuffer(capacity=4)
    )

    start = branch.branch(path)

    assert start.collection_state.buffer_state.populated.shape == (2, 4)
    assert "resized from 8 to 4" in capsys.readouterr().out
    # the newest entries
    np.testing.assert_array_equal(
        by_age(start.collection_state.buffer_state)[0],
        by_age(saved.collection_state.buffer_state)[0][:, :4],
    )


def sgd_optimizer(learning_rate, weight_decay, momentum):
    return optax.inject_hyperparams(
        train_module.sgdw, static_args=("mask", "decoupled")
    )(
        learning_rate=learning_rate,
        momentum=momentum,
        weight_decay=weight_decay,
        mask=train_module.weight_decay_mask,
    )


@pytest.mark.parametrize("start", ["resume", "branch", "fork"])
def test_a_run_from_a_saved_state_takes_its_own_hyperparameters(
    env, tmp_path, fake_loop, capsys, start
):
    # the saved run's optimizer injects learning rate 0.1, weight decay 0.5 and momentum 0.9,
    # which its optimizer state holds: e.g. a branch at a lower learning rate
    _, path = save_a_state(
        make_trainer(env, tmp_path / "saved", optimizer=sgd_optimizer(0.1, 0.5, 0.9))
    )
    # a resumed run is in the saved run's directory
    ckpt_dir = tmp_path / ("saved" if start == "resume" else "new")
    trainer = make_trainer(env, ckpt_dir, optimizer=sgd_optimizer(0.05, 0.1, 0.5))
    fake_loop(trainer)
    kwargs: dict[str, Any] = {
        "resume": lambda: {"initial_state": trainer.resume(), "num_epochs": 2},
        "branch": lambda: {"initial_state": trainer.branch(path), "num_epochs": 2},
        "fork": lambda: {"fork_from": path, "num_epochs": 0},
    }[start]()

    output = trainer.train_loop(seed=0, **kwargs)

    # the new run's values, not the saved state's, which the next update uses (see
    # `with_hyperparams`), and it says so
    hyperparams = injected_hyperparams(output.train_state.opt_state)
    assert float(hyperparams["learning_rate"]) == pytest.approx(0.05)
    assert float(hyperparams["weight_decay"]) == pytest.approx(0.1)
    assert float(hyperparams["momentum"]) == pytest.approx(0.5)
    assert (
        "learning_rate 0.1 -> 0.05, momentum 0.9 -> 0.5, weight_decay 0.5 -> 0.1"
        in capsys.readouterr().out
    )


class RoledNormMLP(NormMLP):
    """`NormMLP` giving its weights' roles (see `train.weight_roles`): its hidden layer's
    weights normalized, its heads' not."""

    def weight_roles(self):
        roles = jax.tree.map(lambda _: "other", eqx.filter(self, eqx.is_inexact_array))
        return eqx.tree_at(
            lambda n: (n.hidden.weight, n.norm.weight, n.policy.weight, n.value.weight),
            roles,
            ("normalized", "norm_scale", "unnormalized", "unnormalized"),
        )


def adamw(learning_rate, weight_decay):
    return optax.inject_hyperparams(optax.adamw, static_args=("mask",))(
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        mask=train_module.weight_decay_mask,
    )


def adamw_by_role(learning_rate, weight_decay, head_weight_decay, norm_weight_decay):
    return optax.inject_hyperparams(
        train_module.adamw_by_role,
        static_args=("head_weight_decay", "norm_weight_decay"),
    )(
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        head_weight_decay=head_weight_decay,
        norm_weight_decay=norm_weight_decay,
    )


def roled_trainer(env, ckpt_dir, optimizer):
    return make_trainer(
        env,
        ckpt_dir,
        network=eqx.nn.make_with_state(cast(Any, RoledNormMLP))(
            2, env.num_actions, key=jax.random.PRNGKey(0)
        ),
        optimizer=optimizer,
    )


@pytest.mark.parametrize("start", ["branch", "fork"])
def test_a_run_from_an_adamw_state_decays_by_role(env, tmp_path, start):
    # a saved AdamW run (weight decay 0.5, as with one optimizer it was) goes on with weight
    # decay by role: its Adam moments carried on, each role decayed at its new rate
    saved: Any
    saved, path = save_a_state(roled_trainer(env, tmp_path / "saved", adamw(1e-3, 0.5)))
    trainer = roled_trainer(env, tmp_path / "new", adamw_by_role(0.1, 0.05, 0.5, 0.05))

    loaded = (
        trainer.branch(path)
        if start == "branch"
        else trainer.fork(path, jax.random.PRNGKey(1))
    ).train_state
    # as `train_loop` starts it: at this run's hyperparameters
    loaded = trainer.with_fixed_hyperparams(loaded)

    assert leaves_equal(loaded.params, saved.train_state.params)
    hyperparams = injected_hyperparams(loaded.opt_state)
    assert float(hyperparams["learning_rate"]) == pytest.approx(0.1)
    assert float(hyperparams["weight_decay"]) == pytest.approx(0.05)
    adam = cast(Any, loaded.opt_state).inner_state[0]
    saved_adam = saved.train_state.opt_state.inner_state[0]
    assert leaves_equal((adam.mu, adam.nu), (saved_adam.mu, saved_adam.nu))
    # against plain AdamW at the new rates from the same state, each role's step differs by
    # its own decay's difference from weight_decay's
    zeros = jax.tree.map(jnp.zeros_like, loaded.params)
    ours, _ = trainer.optimizer.update(zeros, loaded.opt_state, loaded.params)
    plain_adamw = adamw(0.1, 0.05)
    their_state = jax.tree.unflatten(
        jax.tree.structure(plain_adamw.init(loaded.params)),
        jax.tree.leaves(loaded.opt_state),
    )
    theirs, _ = plain_adamw.update(zeros, their_state, loaded.params)
    rates = {"normalized": 0.05, "unnormalized": 0.5, "norm_scale": 0.05, "other": 0.0}
    plain = {"normalized": 0.05, "unnormalized": 0.05, "norm_scale": 0.0, "other": 0.0}
    for ours_x, theirs_x, w, role in zip(
        jax.tree.leaves(ours),
        jax.tree.leaves(theirs),
        jax.tree.leaves(loaded.params),
        jax.tree.leaves(loaded.params.weight_roles()),
        strict=True,
    ):
        np.testing.assert_allclose(
            ours_x - theirs_x, -0.1 * (rates[role] - plain[role]) * w, atol=1e-7
        )


# resizing the replay buffer


def entries_by_age(buffer_state):
    """A replay buffer's entries, each environment's newest first: whether populated, whether
    with a reward, and the search values."""
    _, (buffer, *data) = by_age(
        buffer_state, buffer_state.populated, buffer_state.has_reward
    )
    return np.stack([np.asarray(buffer.search_value), *map(np.asarray, data)])


@pytest.mark.parametrize("capacity", [4, 16])
def test_resize_keeps_the_newest_entries_and_the_games_in_progress(
    env, tmp_path, capacity
):
    trainer = make_trainer(env, tmp_path)
    # a replay buffer of 8 that has wrapped around, the last 2 entries of a game in progress
    state = a_saved_run(trainer).collection_state
    buffer = trainer.memory_buffer

    resized = trainer.resize_replay_buffer(state, capacity)

    # each environment's newest entries, at the same ages
    assert resized.buffer_state.populated.shape == (2, capacity)
    kept = min(8, capacity)
    old, new = entries_by_age(state.buffer_state), entries_by_age(resized.buffer_state)
    np.testing.assert_array_equal(new[:, :, :kept], old[:, :, :kept])
    assert not new[1][:, kept:].any()
    # the games in progress carry on: when they end, their entries get their rewards...
    ended = jax.vmap(buffer.assign_rewards)(resized.buffer_state, jnp.ones((2, 2)))
    assert int(buffer.sample_mask(ended).sum()) == 2 * kept
    # ... or truncating discards just them
    truncated = jax.vmap(buffer.truncate)(resized.buffer_state)
    assert int(truncated.populated.sum()) == 2 * (kept - 2)
    with pytest.raises(ValueError, match="must be positive"):
        trainer.resize_replay_buffer(resized, 0)


def test_a_resized_state_saves_and_resumes_at_its_capacity(env, tmp_path):
    trainer = make_trainer(env, tmp_path)
    output = a_saved_run(trainer)
    resized = replace(
        output,
        collection_state=trainer.resize_replay_buffer(output.collection_state, 12),
    )
    expected = snapshot(resized)

    path = trainer.save_state(resized)

    assert read_state_meta(path)["buffer_capacity"] == 12
    # as in a new process, configured with the run's first capacity
    state = make_trainer(env, tmp_path).resume(path)
    assert jax.tree.all(jax.tree.map(np.array_equal, snapshot(state), expected))


def test_self_play_and_training_carry_on_in_a_resized_buffer(env, tmp_path):
    # games of 3 moves, a buffer of 8 positions per environment
    trainer = make_trainer(env, tmp_path)
    buffer = trainer.memory_buffer
    state = trainer.init_collection_state(jax.random.PRNGKey(0))
    train_state = trainer.init_train_state()

    def collect(state, num_steps, seed):
        keys = jax.random.split(jax.random.PRNGKey(seed), trainer.batch_size)
        return trainer.collect_steps(keys, state, None, num_steps)

    def sampleable(state):
        return np.asarray(buffer.sample_mask(state.buffer_state)).sum(-1).tolist()

    # 4 moves: a game, and one in progress
    state = collect(state, 4, 1)
    # down to the newest 2: the first game's last move, and the move in progress
    state = trainer.resize_replay_buffer(state, 2)
    assert sampleable(state) == [1, 1]
    # 2 more moves end the second game, which keeps its newest 2 entries
    state = collect(state, 2, 2)
    assert sampleable(state) == [2, 2]
    trainer.train_epoch(jax.random.PRNGKey(3), state.buffer_state, train_state, 1)
    # up to 12: room for 4 more games' moves besides
    state = trainer.resize_replay_buffer(state, 12)
    state = collect(state, 7, 4)
    assert sampleable(state) == [8, 8]
    np.testing.assert_array_equal(state.moves, [13, 13])
    trainer.train_epoch(jax.random.PRNGKey(5), state.buffer_state, train_state, 1)


# self-play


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


def test_each_move_starting_in_a_call_folds_in_its_count(env, tmp_path):
    trainer, state = budget_collection(env, tmp_path, [1, 3], advance_every=1)
    keys = jax.random.split(jax.random.PRNGKey(1), trainer.batch_size)

    state = trainer.collect_steps(keys, state, None, 2)

    # the first's 6th move took its key with 5 folded in, and the second's 2nd with 1
    np.testing.assert_array_equal(state.move_key[0], jax.random.fold_in(keys[0], 5))
    np.testing.assert_array_equal(state.move_key[1], jax.random.fold_in(keys[1], 1))


@pytest.mark.parametrize(
    "epoch_cycles, searched, in_progress",
    [
        # whole chunks: each epoch ends as a move is played, and every search takes its 2 cycles
        (4, [2] * 6, 0),
        # a chunk of 1 to end each epoch: the search it starts goes on into the next epoch's
        # first chunk, 3 cycles, and is played only at its end
        (3, [2, 3, 3, 3], 1),
    ],
)
def test_epochs_of_whole_chunks_keep_searches_in_step(
    env, tmp_path, epoch_cycles, searched, in_progress
):
    # searches of 2 cycles, played every 2 cycles: 12 cycles in epochs of `epoch_cycles`
    trainer, state = budget_collection(env, tmp_path, [2, 2], advance_every=2)

    for epoch in range(12 // epoch_cycles):
        keys = jax.random.split(jax.random.PRNGKey(epoch), trainer.batch_size)
        state = trainer.collect_cycles(keys, state, None, epoch_cycles)
        np.testing.assert_array_equal(state.search_cycles, in_progress)

    np.testing.assert_array_equal(state.moves, len(searched))
    np.testing.assert_array_equal(
        state.buffer_state.buffer.search_value[:, : len(searched)], [searched] * 2
    )


def test_self_plays_compute_is_given_in_moves_or_cycles(env, tmp_path, fake_loop):
    evaluator = tiny_mcts(env, num_iterations=2)
    # moves' compute: as many cycles as their searches take, 3 each
    in_moves = make_trainer(env, tmp_path, evaluator=evaluator)
    assert in_moves.collection_cycles_per_epoch == STEPS * 3
    in_cycles = make_trainer(
        env,
        tmp_path,
        evaluator=evaluator,
        collection_steps_per_epoch=None,
        collection_cycles_per_epoch=7,
    )
    assert in_cycles.get_config()["collection_cycles_per_epoch"] == 7
    calls = fake_loop(in_cycles)

    in_cycles.train_loop(seed=0, num_epochs=2)

    assert [c.num_cycles for c in of_kind(calls, "collect")] == [7, 7]


@pytest.mark.parametrize(
    "compute",
    [
        {"collection_steps_per_epoch": None},
        {"collection_cycles_per_epoch": 12},
        {"collection_steps_per_epoch": None, "collection_cycles_per_epoch": -1},
    ],
)
def test_self_plays_compute_is_given_once(env, tmp_path, compute):
    with pytest.raises(ValueError):
        make_trainer(env, tmp_path, **compute)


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
    collect = jax.jit(jax.vmap(lambda k, s: collect_cycle(trainer, k, s)))
    started = np.zeros(5, dtype=int)
    for _ in range(cycles):
        starting = np.asarray(state.search_cycles == 0)
        state = collect(jax.vmap(jax.random.fold_in)(keys, started), state)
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

    hlo = (
        trainer.collect_cycles.lower(
            trainer, keys, state, None, 3 * trainer.evaluator.search_cycles()
        )
        .compile()
        .as_text()
    )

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


def test_buffer_metrics_count_only_the_positions_training_samples(env, tmp_path):
    trainer = held_out_trainer(env, tmp_path)
    state = trainer.init_collection_state(jax.random.PRNGKey(0))
    # the trained-on environment holds (0, 0), (0, 0) and (1, 0); the held-out one (2, 0) twice
    buffer_state = written(state.buffer_state, 3)
    observations = jnp.zeros_like(buffer_state.buffer.observation_nn)
    observations = observations.at[0, 2, 0].set(1.0).at[1, :, 0].set(2.0)
    after = replace(
        state,
        buffer_state=replace(
            buffer_state,
            buffer=replace(buffer_state.buffer, observation_nn=observations),
        ),
    )

    metrics = trainer.collection_metrics(CollectionStats.of(state), after)

    assert float(metrics["buffer_samples"]) == 3
    assert float(metrics["buffer_distinct_positions"]) == 2
    assert float(metrics["buffer_distinct_fraction"]) == pytest.approx(2 / 3)


# training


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


def test_an_averages_horizon_grows_by_an_epoch_every_warmup_epochs_up_to_its_own():
    # from the newest weights alone: a horizon of 1, 1.5 after 5 epochs, 4 after 30
    assert [average_share(n, 4, 10) for n in (0, 5, 10, 20, 30, 100)] == pytest.approx(
        [1, 1 / 1.5, 1 / 2, 1 / 3, 1 / 4, 1 / 4]
    )
    assert [average_share(n, 1, 10) for n in range(3)] == [1, 1, 1]
    # with a warmup of 1, the mean until its horizon
    assert [average_share(n, 4, 1) for n in range(6)] == pytest.approx(
        [1, 1 / 2, 1 / 3, 1 / 4, 1 / 4, 1 / 4]
    )


def test_an_average_follows_the_weights_direction_at_their_norm():
    # weight decay shrinking the weights: the average's matrices take the weights' norm, in the
    # moving average's direction; vectors (biases, normalization scales) are the plain average
    average = {"w": jnp.array([[3.0, 0.0], [0.0, 4.0]]), "b": jnp.array([2.0, 2.0])}
    params = {"w": jnp.array([[0.0, 1.0], [1.0, 0.0]]), "b": jnp.array([0.0, 4.0])}
    moved = _move_average(average, params, jnp.float32(0.5))

    np.testing.assert_allclose(moved["b"], [1.0, 3.0])
    plain = 0.5 * (average["w"] + params["w"])
    np.testing.assert_allclose(
        moved["w"],
        plain * np.linalg.norm(params["w"]) / np.linalg.norm(plain),
        rtol=1e-6,
    )
    # growing weights (output heads after a drop at a constant-norm weight decay): the average
    # takes their larger norm, not the plain average's smaller one
    grown = {"w": 3 * params["w"], "b": params["b"]}
    moved = _move_average(average, grown, jnp.float32(0.5))
    plain = 0.5 * (average["w"] + grown["w"])
    assert np.linalg.norm(plain) < np.linalg.norm(grown["w"])
    np.testing.assert_allclose(
        np.linalg.norm(moved["w"]), np.linalg.norm(grown["w"]), rtol=1e-6
    )
    np.testing.assert_allclose(
        moved["w"] / np.linalg.norm(moved["w"]),
        plain / np.linalg.norm(plain),
        rtol=1e-6,
    )
    # a share of 1 is exactly the weights
    exact = _move_average(average, params, jnp.float32(1.0))
    assert all(np.array_equal(exact[k], params[k]) for k in params)


def test_an_averages_own_statistics_follow_its_weights(env, tmp_path):
    # through the average's weights: scaling its hidden layer scales the statistics BatchNorm
    # keeps of it, and the average plays the same; with the network's statistics it doesn't
    trainer = norm_trainer(env, tmp_path, average_norm_batches=3)
    state = trainer.init_collection_state(jax.random.PRNGKey(0))
    buffer_state = written(state.buffer_state, 8)
    buffer_state = replace(
        buffer_state,
        buffer=replace(
            buffer_state.buffer,
            observation_nn=jax.random.normal(
                jax.random.PRNGKey(3), buffer_state.buffer.observation_nn.shape
            ),
        ),
    )
    average = trainer.init_train_state().params
    scaled = eqx.tree_at(
        lambda p: (p.hidden.weight, p.hidden.bias),
        average,
        (average.hidden.weight * 3, average.hidden.bias * 3),
    )
    key = jax.random.PRNGKey(1)

    own = trainer.average_norm_state(key, buffer_state, average)
    own_scaled = trainer.average_norm_state(key, buffer_state, scaled)

    assert own is not None and own_scaled is not None
    counter, (mean, var) = jax.tree.leaves(own)[:1], jax.tree.leaves(own)[1:]
    _, (mean3, var3) = jax.tree.leaves(own_scaled)[:1], jax.tree.leaves(own_scaled)[1:]
    # from the network's initial state, one update a batch
    assert int(counter[0]) == 3
    np.testing.assert_allclose(mean3, 3 * mean, rtol=1e-4, atol=1e-6)
    np.testing.assert_allclose(var3, 9 * var, rtol=1e-4, atol=1e-6)
    x = random_batch(env, jax.random.PRNGKey(2)).observation_nn

    def play(params, state):
        nn = eqx.nn.inference_mode(eqx.combine(params, trainer.nn_static))
        return apply_nn(nn, state, x)[0]

    assert_trees_close(
        play(scaled, own_scaled), play(average, own), rtol=1e-3, atol=1e-4
    )
    assert not np.allclose(
        play(scaled, trainer.nn_state)[0], play(average, trainer.nn_state)[0]
    )


def debiased(bn, state):
    """`bn`'s running averages in `state` as inference reads them: the mean and variance."""
    steps = state.get(bn.batch_counter)
    debias = 1 - bn.momentum**steps
    mean, var = state.get(bn.batch_state_index)
    return np.asarray(mean / debias), np.asarray(var / debias)


def test_an_averages_statistics_weigh_every_micro_batch_alike(env, tmp_path):
    # a loss function whose BatchNorm's i-th update is of the i-th of these statistics, whatever
    # the batch: the average's are those of all the micro-batches' samples together, in any
    # order, not a running average's weighted toward the last
    rng = np.random.default_rng(0)
    means = rng.normal(size=(4, 8)).astype(np.float32) * 3
    variances = rng.uniform(0.1, 2.0, size=(4, 8)).astype(np.float32)
    trainer = norm_trainer(env, tmp_path, average_norm_batches=4)
    buffer_state = written(
        trainer.init_collection_state(jax.random.PRNGKey(0)).buffer_state, 2
    )
    params = trainer.init_train_state().params
    bn = eqx.combine(params, trainer.nn_static).norm

    def scripted(order):
        def loss_fn(nn, state, batch):
            counter = state.get(bn.batch_counter)
            i = jnp.asarray(order)[counter]
            mean, var = jnp.asarray(means)[i], jnp.asarray(variances)[i]
            running_mean, running_var = state.get(bn.batch_state_index)
            m = bn.momentum
            state = state.set(bn.batch_counter, counter + 1)
            state = state.set(
                bn.batch_state_index,
                (m * running_mean + (1 - m) * mean, m * running_var + (1 - m) * var),
            )
            return jnp.float32(0), ({}, state)

        return loss_fn

    pooled_mean = means.astype(np.float64).mean(0)
    pooled_var = (variances + np.square(means)).astype(np.float64).mean(0) - np.square(
        pooled_mean
    )
    for order in ([0, 1, 2, 3], [3, 1, 0, 2]):
        trainer = norm_trainer(env, tmp_path, average_norm_batches=4)
        trainer.loss_fn = scripted(order)
        state = trainer.average_norm_state(jax.random.PRNGKey(1), buffer_state, params)
        mean, var = debiased(bn, state)
        np.testing.assert_allclose(mean, pooled_mean, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(var, pooled_var, rtol=1e-5)


@pytest.mark.parametrize("grad_accum_steps", [1, 2])
def test_an_averages_statistics_are_those_of_its_training_batches_samples(
    env, tmp_path, grad_accum_steps
):
    # average_norm_batches training batches, of train_batch_size samples in micro-batches of
    # the size training normalizes: the statistics of all those samples together
    trainer = norm_trainer(
        env,
        tmp_path,
        average_norm_batches=3,
        train_batch_size=8,
        grad_accum_steps=grad_accum_steps,
    )
    buffer_state = written(
        trainer.init_collection_state(jax.random.PRNGKey(0)).buffer_state, 8
    )
    buffer_state = replace(
        buffer_state,
        buffer=replace(
            buffer_state.buffer,
            observation_nn=jax.random.normal(
                jax.random.PRNGKey(3), buffer_state.buffer.observation_nn.shape
            ),
        ),
    )
    params = trainer.init_train_state().params
    seen = []
    loss_fn = trainer.loss_fn

    def recording(nn, state, batch):
        jax.debug.callback(lambda x: seen.append(np.asarray(x)), batch.observation_nn)
        return loss_fn(nn, state, batch)

    trainer.loss_fn = recording

    state = trainer.average_norm_state(jax.random.PRNGKey(1), buffer_state, params)

    assert [len(x) for x in seen] == [8 // grad_accum_steps] * 3 * grad_accum_steps
    nn = eqx.combine(params, trainer.nn_static)
    x = np.concatenate(seen)
    hidden = np.asarray(
        jax.vmap(lambda o: nn.hidden(o.reshape(-1).astype(jnp.float32)))(x), np.float64
    )
    mean, var = debiased(nn.norm, state)
    np.testing.assert_allclose(mean, hidden.mean(0), rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(var, hidden.var(0), rtol=1e-4, atol=1e-6)


def test_an_averages_statistics_come_from_micro_batches_of_enough_positions(
    env, tmp_path
):
    # micro-batches of 4: BatchNorm's batches in training, and sampled without replacement
    trainer = norm_trainer(
        env, tmp_path, average_norm_batches=2, train_batch_size=8, grad_accum_steps=2
    )
    params = trainer.init_train_state().params
    empty = trainer.init_collection_state(jax.random.PRNGKey(0)).buffer_state
    sizes = []
    loss_fn = trainer.loss_fn

    def recording(nn, state, batch):
        sizes.append(batch.reward.shape[0])
        return loss_fn(nn, state, batch)

    trainer.loss_fn = recording
    key = jax.random.PRNGKey(0)

    # 2 positions (one per environment), then 4
    assert trainer.average_norm_state(key, written(empty, 1), params) is None
    assert trainer.average_norm_state(key, written(empty, 2), params) is not None
    assert sizes == [4]
    # none without the option, or for a network without state
    trainer.average_norm_batches = 0
    assert trainer.average_norm_state(key, written(empty, 2), params) is None
    plain = make_trainer(env, tmp_path)
    assert (
        plain.average_norm_state(
            key, written(empty, 2), plain.init_train_state().params
        )
        is None
    )


def test_a_forks_average_gets_its_own_statistics_once_self_play_stores_a_micro_batch(
    env, tmp_path, fake_loop, monkeypatch
):
    # a network that plays its average, forked without the saved replay buffer: it has nothing
    # to estimate its average's statistics on until its first self-play
    trunk = norm_trainer(env, tmp_path / "trunk", average_epochs=2, save_state_at=[2])
    fake_loop(trunk)
    trunk.train_loop(seed=0, num_epochs=2)
    fork = norm_trainer(
        env,
        tmp_path / "fork",
        average_epochs=2,
        average_norm_batches=2,
        train_steps_per_epoch=0,
    )
    calls = fake_loop(fork)
    fake_collect = fork.collect_cycles

    def collect_cycles(key, state, params, num_cycles):
        state = fake_collect(key, state, params, num_cycles)
        return replace(state, buffer_state=written(state.buffer_state, 4))

    monkeypatch.setattr(fork, "collect_cycles", collect_cycles)

    output = fork.train_loop(
        seed=0,
        num_epochs=3,
        fork_from=state_path(str(tmp_path / "trunk"), 2),
        fork_replay_buffer=False,
    )

    network_state = output.train_state.nn_state
    played = [c.params[1] for c in of_kind(calls, "collect")]
    # epoch 0 plays the average with the network's statistics, then with its own
    assert len(played) == 3
    assert leaves_equal(played[0], network_state)
    for state in played[1:]:
        assert not leaves_equal(state, network_state)


# exact endgame labels


def solving_trainer(env, ckpt_dir, **kwargs):
    """A trainer with exact endgame labels: games stop at their 2nd move, and draw."""
    return make_trainer(
        env,
        ckpt_dir,
        endgame_solve=EndgameSolve(
            depth_fn=lambda state: 10 - state.step,
            solve_depth=8,
            solve_fn=lambda positions: {"reward": np.zeros((len(positions.step), 2))},
            slots=2,
            stop_depths=(8, 8),
        ),
        **kwargs,
    )


def assert_solved(solved, expected):
    """The pending games each solve was given were `expected`'s; the last solve, submitted as
    the loop ends, may be cancelled before it starts, its results unused."""
    if len(solved) == len(expected) - 1:
        expected = expected[:-1]
    np.testing.assert_array_equal(solved, expected)


def test_games_waiting_for_solves_are_solved_during_self_play_and_labelled_after(
    env, tmp_path, fake_loop, monkeypatch
):
    monitor = FakeMonitor()
    # a batch of the 2 positions each self-play leaves to train on
    trainer = solving_trainer(env, tmp_path, monitor=monitor, train_batch_size=2)
    calls = fake_loop(trainer, can_train=None)
    fake_collect = trainer.collect_cycles
    solved = []

    def collect_cycles(key, state, params, num_cycles):
        # every call stops a game, and finishes one to train on
        state = fake_collect(key, state, params, num_cycles)
        return replace(
            state,
            pending=replace(state.pending, added=state.pending.added + 1),
            buffer_state=written(state.buffer_state, 1),
        )

    def solve_waiting(pending):
        # on the solver's thread
        solved.append(np.array(pending.added))
        return Solved(
            {"reward": np.ones((2, 2, 2), np.float32)},
            np.array([1, 0], np.int32),
            {"reward": np.ones((1, 2), np.float32)},
            np.array([True]),
        )

    def label_solved(state, results, counts):
        calls.append(SimpleNamespace(kind="label", counts=np.asarray(counts)))
        return state

    monkeypatch.setattr(trainer, "collect_cycles", collect_cycles)
    monkeypatch.setattr(trainer, "solve_waiting", solve_waiting)
    monkeypatch.setattr(trainer, "label_solved", label_solved)

    trainer.train_loop(seed=0, num_epochs=2)

    # those waiting at the start solve through epoch 0's self-play; each epoch's from the end of
    # its self-play, through training, to the end of the next's...
    assert_solved(solved, [[0, 0], [1, 1], [2, 2]])
    # ...and are labelled after it, before training
    assert [c.kind for c in calls] == ["collect", "label", "train"] * 2
    for c in of_kind(calls, "label"):
        np.testing.assert_array_equal(c.counts, [1, 0])
    assert logged(monitor, "solve_positions") == {0: 1.0, 1: 1.0}
    assert logged(monitor, "solve_draw") == {0: 0.0, 1: 0.0}


def labelling_fakes(trainer, monkeypatch, written_by_label, first_written=0):
    """Fakes for `trainer` whose self-play stops a game in every environment (and whose first
    finishes `first_written` positions to train on), whose solves solve every game waiting, and
    whose labels leave `written_by_label` positions to train on. Returns the pending games'
    counts each solve was given."""
    fake_collect = trainer.collect_cycles
    solved = []

    def collect_cycles(key, state, params, num_cycles):
        state = fake_collect(key, state, params, num_cycles)
        buffer_state = state.buffer_state
        if first_written and not np.asarray(buffer_state.populated).any():
            buffer_state = written(buffer_state, first_written)
        return replace(
            state,
            pending=replace(state.pending, added=state.pending.added + 1),
            buffer_state=buffer_state,
        )

    def solve_waiting(pending):
        solved.append(np.array(pending.added))
        counts = np.asarray(pending.added - pending.labelled)
        games = np.zeros((counts.sum(), 2), np.float32)
        return Solved(
            {"reward": np.zeros((2, 2, 2), np.float32)},
            counts,
            {"reward": games},
            np.ones(len(games), bool),
        )

    def label_solved(state, results, counts):
        return replace(
            state,
            pending=replace(state.pending, labelled=state.pending.labelled + counts),
            buffer_state=written(state.buffer_state, written_by_label),
        )

    monkeypatch.setattr(trainer, "collect_cycles", collect_cycles)
    monkeypatch.setattr(trainer, "solve_waiting", solve_waiting)
    monkeypatch.setattr(trainer, "label_solved", label_solved)
    return solved


@pytest.mark.parametrize(
    "train_batch_size, first_written, written_by_label",
    [
        # nothing at all to train on
        (2, 0, 1),
        # a few games that finished before stopping, fewer positions than a batch
        (8, 1, 4),
    ],
)
def test_without_a_batch_to_train_on_the_games_just_stopped_are_solved_at_once(
    env,
    tmp_path,
    fake_loop,
    monkeypatch,
    train_batch_size,
    first_written,
    written_by_label,
):
    monitor = FakeMonitor()
    trainer = solving_trainer(
        env, tmp_path, monitor=monitor, train_batch_size=train_batch_size
    )
    calls = fake_loop(trainer, can_train=None)
    solved = labelling_fakes(trainer, monkeypatch, written_by_label, first_written)

    trainer.train_loop(seed=0, num_epochs=2)

    # epoch 0: none waiting during its self-play, then the games it stopped, at once; epoch 1:
    # none left over, then its own, for epoch 2
    assert_solved(solved, [[0, 0], [1, 1], [1, 1], [2, 2]])
    assert logged(monitor, "solve_positions") == {0: 2.0, 1: 0.0}
    # both epochs train, once the games are labelled
    assert [c.kind for c in calls] == ["collect", "train"] * 2


# memorization


def held_out_trainer(env, tmp_path, **kwargs):
    """A trainer of 2 environments that holds out the second one's games, scoring 2
    micro-batches of 4 positions of each side."""
    return make_trainer(
        env, tmp_path, holdout_envs=1, holdout_positions=8, train_batch_size=4, **kwargs
    )


def buffer_of(trainer, experience, populated, has_reward=None):
    """A replay buffer of 2 environments holding `experience` (one position, without batch
    dimensions) in every place `populated` (2, capacity) marks, written up to place 0 (the newest
    is the last place); finished games unless `has_reward` says otherwise."""
    state = trainer.memory_buffer.init(2, experience)
    capacity = state.populated.shape[1]
    return replace(
        state,
        next_idx=jnp.zeros(2, jnp.int32),
        buffer=jax.tree.map(
            lambda x, b: jnp.broadcast_to(x, b.shape).astype(b.dtype),
            experience,
            state.buffer,
        ),
        populated=jnp.asarray(populated).reshape(2, capacity),
        has_reward=jnp.ones((2, capacity), bool)
        if has_reward is None
        else jnp.asarray(has_reward),
    )


def one_position(env, key=1):
    return jax.tree.map(
        lambda x: x[0], random_batch(env, jax.random.PRNGKey(key), size=1)
    )


def test_training_never_samples_the_held_out_games(env, tmp_path):
    trainer = held_out_trainer(env, tmp_path)
    full = np.ones((2, 8), bool)
    state = buffer_of(trainer, one_position(env), full)

    np.testing.assert_array_equal(
        trainer.training_mask(state), [[True] * 8, [False] * 8]
    )
    # only the held-out environment has finished games: nothing to train on
    unfinished = buffer_of(
        trainer, one_position(env), full, has_reward=[[False] * 8, [True] * 8]
    )
    assert not trainer.can_train(unfinished)


def test_a_saved_state_that_trained_on_the_held_out_games_loses_them(env, tmp_path):
    trainer = held_out_trainer(env, tmp_path)
    unfinished = np.zeros((2, 8), bool)
    unfinished[:, :2] = True
    state = buffer_of(
        trainer, one_position(env), np.ones((2, 8), bool), has_reward=~unfinished
    )

    # saved by a run that held out no environment: it trained on the second's games
    cleared = trainer.without_holdout_positions(state, saved_holdout_envs=0)

    # the trained-on environment keeps everything; the held-out one only its game in progress
    np.testing.assert_array_equal(cleared.populated[0], [True] * 8)
    np.testing.assert_array_equal(cleared.populated[1], [True] * 2 + [False] * 6)
    # saved by a run that held it out too: never trained on, so it all stays
    kept = trainer.without_holdout_positions(state, saved_holdout_envs=1)
    np.testing.assert_array_equal(kept.populated, np.ones((2, 8), bool))


@pytest.mark.parametrize("saved_holdout", [0, 1])
def test_a_branch_keeps_the_held_out_games_only_if_the_saved_run_held_them_out(
    env, tmp_path, saved_holdout
):
    trunk = make_trainer(
        env,
        tmp_path / "trunk",
        holdout_envs=saved_holdout,
        holdout_positions=8 if saved_holdout else 0,
        train_batch_size=4,
    )
    output = a_saved_run(trunk)
    full = replace(
        output.collection_state.buffer_state,
        populated=jnp.ones((2, 8), bool),
        has_reward=jnp.ones((2, 8), bool),
    )
    path = trunk.save_state(
        replace(
            output, collection_state=replace(output.collection_state, buffer_state=full)
        )
    )

    start = held_out_trainer(env, tmp_path / "branch").branch(path)

    # the memorization probe carries on across the branch only if its games were never trained on
    populated = start.collection_state.buffer_state.populated
    np.testing.assert_array_equal(populated[0], [True] * 8)
    np.testing.assert_array_equal(populated[1], [bool(saved_holdout)] * 8)


def test_held_out_positions_are_compared_with_trained_on_ones_of_their_ages(
    env, tmp_path
):
    trainer = held_out_trainer(env, tmp_path)
    new, old = one_position(env, key=1), one_position(env, key=2)
    # the newest place is the last (next_idx 0): the held-out environment has only its 3 newest
    # positions, as after a loop's start; the trained-on one has older positions of another kind
    populated = np.ones((2, 8), bool)
    populated[1, :5] = False
    state = buffer_of(trainer, new, populated)
    is_old = jnp.arange(8) < 5
    state = replace(
        state,
        buffer=jax.tree.map(
            lambda b, o: jnp.where(
                (is_old & jnp.array([True, False])[:, None]).reshape(
                    (2, 8) + (1,) * (b.ndim - 2)
                ),
                o.astype(b.dtype),
                b,
            ),
            state.buffer,
            old,
        ),
    )
    params = eqx.filter(trainer.nn, eqx.is_inexact_array)

    metrics = trainer.holdout_metrics(jax.random.PRNGKey(0), state, (params, None))

    # both sides sample the newest positions only, which are alike: nothing memorized
    for metric in ("policy_kl", "value_loss"):
        assert metrics[f"heldout_{metric}"] == pytest.approx(metrics[f"seen_{metric}"])
    for short in ("policy", "value"):
        assert metrics[f"memorized_{short}"] == pytest.approx(0.0, abs=1e-6)
        # one environment a side: no spread between environments to measure
        assert np.isnan(metrics[f"memorized_{short}_se"])
    assert int(metrics["heldout_stored"]) == 3
    # held-out positions newer than every trained-on one score nothing
    populated = np.zeros((2, 8), bool)
    populated[0, :4] = True
    populated[1, 7] = True
    newer = buffer_of(trainer, new, populated)
    assert trainer.holdout_metrics(jax.random.PRNGKey(0), newer, (params, None)) == {}


def env_buffer(trainer, env, populated, rewards, key=0, alike=False):
    """A replay buffer of `populated.shape[0]` environments holding random positions (see
    `random_batch`) in the places `populated` (environments, capacity) marks, finished games
    written up to place 0 (the newest is the last place). Every position of environment e is
    player 0's to move with value target `rewards[e]`, as if all from one game; with `alike`,
    all of an environment's places hold the same position."""
    num_envs, capacity = populated.shape
    positions = random_batch(
        env, jax.random.PRNGKey(key), size=num_envs if alike else num_envs * capacity
    )
    if alike:
        positions = jax.tree.map(lambda x: jnp.repeat(x, capacity, 0), positions)
    z = jnp.repeat(jnp.asarray(rewards, jnp.float32), capacity)
    positions = replace(
        positions,
        reward=jnp.stack([z, -z], -1),
        cur_player_id=jnp.zeros(num_envs * capacity, jnp.int32),
    )
    state = trainer.memory_buffer.init(num_envs, one_position(env))
    return replace(
        state,
        next_idx=jnp.zeros(num_envs, jnp.int32),
        buffer=jax.tree.map(
            lambda x, b: x.reshape(b.shape).astype(b.dtype), positions, state.buffer
        ),
        populated=jnp.asarray(populated),
        has_reward=jnp.ones((num_envs, capacity), bool),
    )


def position_losses(trainer, state, mask):
    """The policy KL and value loss (N, 2) of each of the N positions `mask` marks, from the
    network's outputs as `az_default_loss_fn` computes them, and their environments (N,)."""
    envs, places = np.nonzero(np.asarray(mask))
    batch = jax.tree.map(lambda x: x[envs, places], state.buffer)
    (logits, value), _ = apply_nn(trainer.nn, None, batch.observation_nn)
    log_policy = jax.nn.log_softmax(
        jnp.where(batch.policy_mask, logits, jnp.finfo(jnp.float32).min)
    )
    t = batch.policy_weights
    kl = jnp.where(t > 0, t * (jnp.log(jnp.where(t > 0, t, 1)) - log_policy), 0).sum(-1)
    z = batch.reward[jnp.arange(len(envs)), batch.cur_player_id]
    value_loss = 0.5 * (value.reshape(-1) - z) ** 2
    return np.stack([kl, value_loss], 1), envs


def env_level_se(values, envs):
    """The standard error of the mean of the environments' mean values, with as many
    positions in each: std(ddof=1) / sqrt(environments)."""
    means = np.stack([values[envs == e].mean(0) for e in np.unique(envs)])
    return means.std(0, ddof=1) / np.sqrt(len(means))


def holdout_masks(trainer, state):
    """The held-out entries and the trained-on ones, all of one age as the held-out ones."""
    stored = np.asarray(trainer.memory_buffer.sample_mask(state))
    trained = np.asarray(trainer.trained_envs)[:, None]
    return stored & ~trained, stored & trained


def test_few_held_out_positions_are_each_scored_once_and_their_errors_are_calibrated(
    env, tmp_path
):
    # 8 of 16 environments held out, each with 2 finished positions, against 64 positions a
    # side: sampling with replacement would score each about 4 times
    trainer = make_trainer(
        env,
        tmp_path,
        batch_size=16,
        holdout_envs=8,
        holdout_positions=64,
        memory_buffer=EpisodeReplayBuffer(capacity=4),
    )
    params = (eqx.filter(trainer.nn, eqx.is_inexact_array), None)
    populated = np.zeros((16, 4), bool)
    populated[:, 2:] = True
    z_scores = []
    for trial in range(200):
        # each environment's positions share their game's outcome: an untrained network's
        # value loss moves with it, environment by environment, the same on both sides
        rewards = jax.random.uniform(
            jax.random.PRNGKey(10_000 + trial), (16,), minval=-1
        )
        state = env_buffer(trainer, env, populated, rewards, key=trial)
        metrics = trainer.holdout_metrics(jax.random.PRNGKey(trial), state, params)
        if trial < 3:
            held, seen = holdout_masks(trainer, state)
            for side, mask in (("heldout", held), ("seen", seen)):
                losses, _ = position_losses(trainer, state, mask)
                np.testing.assert_allclose(
                    [metrics[f"{side}_policy_kl"], metrics[f"{side}_value_loss"]],
                    losses.mean(0),
                    rtol=1e-5,
                    atol=1e-6,
                )
        z_scores.append(
            [
                metrics[f"memorized_{k}"] / metrics[f"memorized_{k}_se"]
                for k in ("policy", "value")
            ]
        )
    z_scores = np.asarray(z_scores)

    # an untrained network memorizes nothing: its z-scores spread about as N(0, 1)'s (a t
    # distribution's, from 8 environments a side)
    np.testing.assert_allclose(np.mean(z_scores**2, 0), 1.0, rtol=0.5)
    assert np.all(np.abs(z_scores.mean(0)) < 0.3)


@pytest.mark.parametrize("positions_per_env", [1, 2, 4])
def test_errors_count_environments_not_positions(env, tmp_path, positions_per_env):
    trainer = make_trainer(
        env,
        tmp_path,
        batch_size=12,
        holdout_envs=6,
        holdout_positions=24,
        memory_buffer=EpisodeReplayBuffer(capacity=4),
    )
    params = (eqx.filter(trainer.nn, eqx.is_inexact_array), None)
    populated = np.zeros((12, 4), bool)
    populated[:, 4 - positions_per_env :] = True
    rewards = jax.random.uniform(jax.random.PRNGKey(1), (12,), minval=-1)
    # every position of an environment is the same, so has the same loss
    state = env_buffer(trainer, env, populated, rewards, alike=True)

    metrics = trainer.holdout_metrics(jax.random.PRNGKey(0), state, params)

    # repeats of a position are no more information: the error is the environments' alone,
    # however many positions each has
    held, seen = holdout_masks(trainer, state)
    expected = np.sqrt(
        sum(
            env_level_se(*position_losses(trainer, state, m)) ** 2 for m in (held, seen)
        )
    )
    for i, short in enumerate(("policy", "value")):
        assert metrics[f"memorized_{short}_se"] == pytest.approx(expected[i], rel=1e-4)
    if positions_per_env > 1:
        # where positions taken as independent would give a smaller one
        naive = np.sqrt(
            sum(
                np.var(losses, 0, ddof=1) / len(losses)
                for losses, _ in (
                    position_losses(trainer, state, m) for m in (held, seen)
                )
            )
        )
        assert np.all(expected > 1.3 * naive)


@pytest.mark.parametrize("holdout_envs", [1, 2, 3])
def test_errors_match_the_environment_level_calculation(env, tmp_path, holdout_envs):
    trainer = make_trainer(
        env,
        tmp_path,
        batch_size=6,
        holdout_envs=holdout_envs,
        holdout_positions=24,
        memory_buffer=EpisodeReplayBuffer(capacity=4),
    )
    params = (eqx.filter(trainer.nn, eqx.is_inexact_array), None)
    populated = np.ones((6, 4), bool)
    rewards = jax.random.uniform(jax.random.PRNGKey(2), (6,), minval=-1)
    state = env_buffer(trainer, env, populated, rewards)

    metrics = trainer.holdout_metrics(jax.random.PRNGKey(0), state, params)

    held, seen = holdout_masks(trainer, state)
    held_losses, held_envs = position_losses(trainer, state, held)
    seen_losses, seen_envs = position_losses(trainer, state, seen)
    for i, (short, metric) in enumerate(
        (("policy", "policy_kl"), ("value", "value_loss"))
    ):
        assert metrics[f"heldout_{metric}"] == pytest.approx(
            held_losses[:, i].mean(), rel=1e-5
        )
        assert metrics[f"seen_{metric}"] == pytest.approx(
            seen_losses[:, i].mean(), rel=1e-5
        )
        if holdout_envs == 1:
            # one held-out environment: its games' outcomes can't be told apart from chance
            assert np.isnan(metrics[f"memorized_{short}_se"])
        else:
            expected = np.hypot(
                env_level_se(held_losses, held_envs)[i],
                env_level_se(seen_losses, seen_envs)[i],
            )
            assert metrics[f"memorized_{short}_se"] == pytest.approx(expected, rel=1e-4)


@pytest.mark.parametrize("capacity", [3, 4])
def test_a_buffer_smaller_than_the_sample_is_scored_whole(env, tmp_path, capacity):
    # 6 environments of 3 or 4 places: 18 entries (not whole micro-batches of 4) or 24, under
    # the 64 positions a side
    trainer = make_trainer(
        env,
        tmp_path,
        batch_size=6,
        holdout_envs=2,
        holdout_positions=64,
        memory_buffer=EpisodeReplayBuffer(capacity=capacity),
    )
    params = (eqx.filter(trainer.nn, eqx.is_inexact_array), None)
    rewards = jax.random.uniform(jax.random.PRNGKey(3), (6,), minval=-1)
    state = env_buffer(trainer, env, np.ones((6, capacity), bool), rewards)

    metrics = trainer.holdout_metrics(jax.random.PRNGKey(0), state, params)

    # every position of each side, once
    held, seen = holdout_masks(trainer, state)
    held_losses, held_envs = position_losses(trainer, state, held)
    seen_losses, seen_envs = position_losses(trainer, state, seen)
    assert int(metrics["heldout_stored"]) == 2 * capacity
    for i, (short, metric) in enumerate(
        (("policy", "policy_kl"), ("value", "value_loss"))
    ):
        assert metrics[f"heldout_{metric}"] == pytest.approx(
            held_losses[:, i].mean(), rel=1e-5
        )
        assert metrics[f"seen_{metric}"] == pytest.approx(
            seen_losses[:, i].mean(), rel=1e-5
        )
        expected = np.hypot(
            env_level_se(held_losses, held_envs)[i],
            env_level_se(seen_losses, seen_envs)[i],
        )
        assert metrics[f"memorized_{short}_se"] == pytest.approx(expected, rel=1e-4)


def test_the_average_is_scored_on_held_out_games(env, tmp_path, monkeypatch):
    monitor = FakeMonitor()
    trainer = held_out_trainer(env, tmp_path, average_epochs=2, monitor=monitor)
    played, scored = [], []
    collect_cycles, holdout_metrics = trainer.collect_cycles, trainer.holdout_metrics

    def recording_collect(key, state, params, num_cycles):
        played.append(jax.tree.map(np.asarray, params))
        return collect_cycles(key, state, params, num_cycles)

    def recording_holdout(key, buffer_state, params):
        scored.append(jax.tree.map(np.asarray, params))
        return holdout_metrics(key, buffer_state, params)

    trained, train_epoch = [], trainer.train_epoch

    def recording_train(*args):
        train_state, metrics = train_epoch(*args)
        trained.append(snapshot(train_state.params))
        return train_state, metrics

    monkeypatch.setattr(trainer, "collect_cycles", recording_collect)
    monkeypatch.setattr(trainer, "holdout_metrics", recording_holdout)
    monkeypatch.setattr(trainer, "train_epoch", recording_train)

    output = trainer.train_loop(seed=0, num_epochs=3)

    # the weights scored are the average after the epoch's training, with its statistics on
    # the buffer it trained on, not the network's: what the next epoch plays
    assert len(scored) == len(played) == 3
    for p, s in zip(played[1:], scored, strict=False):
        jax.tree.map(np.testing.assert_array_equal, p, s)
    jax.tree.map(np.testing.assert_array_equal, scored[-1][0], snapshot(output.average))
    # epoch 0 doesn't train: it scores the initial weights. Epoch 1's first training is the
    # average's first share, all of it
    assert leaves_equal(scored[0][0], trainer.init_train_state().params)
    assert leaves_equal(scored[1][0], trained[0])
    assert not leaves_equal(scored[2][0], scored[1][0])
    for name, short in (("policy_kl", "policy"), ("value_loss", "value")):
        held = logged(monitor, f"heldout_{name}")
        seen = logged(monitor, f"seen_{name}")
        memorized = logged(monitor, f"memorized_{short}")
        assert held and set(held) == set(seen) == set(memorized)
        for epoch in held:
            assert memorized[epoch] == pytest.approx(
                held[epoch] - seen[epoch], abs=1e-6
            )
    # epoch 0's 3 trained-on positions are fewer than a batch: it trains from epoch 1
    assert set(logged(monitor, "loss")) == {1, 2}


# the real thing: one trainer with every piece real, on the smallest configuration, compiled once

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


def test_a_run_resumed_from_its_saved_state_is_bit_identical(
    real, real_run, tmp_path, monkeypatch
):
    monitor = FakeMonitor()
    monkeypatch.setattr(real, "monitor", monitor)
    monkeypatch.setattr(real, "ckpt_dir", str(tmp_path))
    played, collect_cycles = [], real.collect_cycles

    def spy_collect_cycles(key, state, params, num_cycles):
        played.append(snapshot(params))
        return collect_cycles(key, state, params, num_cycles)

    monkeypatch.setattr(real, "collect_cycles", spy_collect_cycles)

    # the seed is the saved run's rng's, whatever is passed
    output = real.train_loop(
        seed=123, num_epochs=4, initial_state=real.resume(real_run.path)
    )

    # its first self-play plays what the run's would have: the average epoch 1 saved, with the
    # statistics it got then
    saved_dir = os.path.join(os.path.dirname(real_run.path), "avg2")
    with open(checkpoint_path(saved_dir, 1), "rb") as f:
        expected = eqx.tree_deserialise_leaves(f, played[0])
    assert leaves_equal(played[0], expected)
    assert not leaves_equal(played[0][1], real.nn_state)
    # train state, weight average, replay buffer, games, search trees, rng
    assert jax.tree.all(jax.tree.map(np.array_equal, snapshot(output), real_run.output))
    logged = monitor.by_epoch()
    assert logged.keys() == {2, 3}
    for epoch in (2, 3):
        assert logged[epoch].keys() == real_run.logged[epoch].keys()
        for name, value in logged[epoch].items():
            if name == "epoch_seconds":
                continue
            np.testing.assert_array_equal(
                value, real_run.logged[epoch][name], err_msg=f"epoch {epoch}: {name}"
            )
    # and the weights it saves
    for epoch in (2, 3):
        with (
            open(checkpoint_path(real.weights_dir, epoch), "rb") as f,
            open(checkpoint_path(saved_dir, epoch), "rb") as g,
        ):
            assert f.read() == g.read()


def held_out_real(env, ckpt_dir, **kwargs):
    """The real trainer's settings, holding out the second environment's games."""
    network = eqx.nn.make_with_state(NormMLP)(
        2, env.num_actions, key=jax.random.PRNGKey(0)
    )
    eval_fn = make_nn_eval_fn(network[0], env.state_to_nn_input)
    return make_trainer(
        env,
        ckpt_dir,
        network=network,
        evaluator=tiny_mcts(env, num_iterations=2, eval_fn=eval_fn),
        memory_buffer=EpisodeReplayBuffer(capacity=REAL_CAPACITY),
        grad_accum_steps=2,
        average_epochs=2,
        average_norm_batches=2,
        holdout_envs=1,
        holdout_positions=4,
        **kwargs,
    )


@pytest.mark.parametrize("how", ["resume", "branch"])
def test_the_memorization_probe_carries_on_across_a_saved_state(env, tmp_path, how):
    straight_monitor, monitor = FakeMonitor(), FakeMonitor()
    held_out_real(env, tmp_path / "straight", monitor=straight_monitor).train_loop(
        seed=0, num_epochs=4
    )
    expected = straight_monitor.by_epoch()
    trunk = held_out_real(env, tmp_path / "trunk", save_state_at=[2])
    trunk.train_loop(seed=0, num_epochs=2)
    path = state_path(str(tmp_path / "trunk"), 2)
    after = held_out_real(
        env, tmp_path / ("trunk" if how == "resume" else "after"), monitor=monitor
    )

    start = after.resume(path) if how == "resume" else after.branch(path)
    after.train_loop(seed=0, num_epochs=4, initial_state=start)

    # the held-out games before the save are still there, so the probe reads as if the run
    # hadn't stopped
    logged = monitor.by_epoch()
    for epoch in (2, 3):
        assert "memorized_value" in expected[epoch]
        for name in ("heldout_stored", "memorized_value", "memorized_policy"):
            np.testing.assert_array_equal(
                logged[epoch][name], expected[epoch][name], err_msg=f"{epoch}: {name}"
            )


def test_self_play_updates_the_collection_state_in_place(real):
    state = real.init_collection_state(jax.random.PRNGKey(0))
    keys = jax.random.split(jax.random.PRNGKey(1), real.batch_size)
    ts = real.init_train_state()
    params = (ts.params, ts.nn_state)
    state_bytes = sum(x.nbytes for x in jax.tree.leaves(state))

    for num_steps in (0, STEPS):
        analysis = (
            Trainer.collect_cycles.lower(
                real, keys, state, params, num_steps * real.evaluator.search_cycles()
            )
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


def test_loaded_states_are_donated_to_self_play(real, real_run, tmp_path, monkeypatch):
    monkeypatch.setattr(real, "ckpt_dir", str(tmp_path))
    monkeypatch.setattr(real, "save_weights", lambda *args, **kwargs: None)
    given = []
    collect_cycles = real.collect_cycles

    def spy_collect_cycles(key, state, *args, **kwargs):
        given.append(state)
        return collect_cycles(key, state, *args, **kwargs)

    monkeypatch.setattr(real, "collect_cycles", spy_collect_cycles)

    with warnings.catch_warnings():
        # every array loaded is new, and reused by self-play in place
        warnings.filterwarnings("error", message="Some donated buffers were not usable")
        resumed = real.resume(real_run.path)
        real.train_loop(seed=0, num_epochs=3, initial_state=resumed)
        first_forked = len(given)
        real.train_loop(seed=0, num_epochs=1, fork_from=real_run.path)

    # the loaded states were donated to the first self-play, and nothing read them after
    assert all(x.is_deleted() for x in jax.tree.leaves(resumed.collection_state))
    assert given[0].buffer_state is resumed.collection_state.buffer_state
    assert all(x.is_deleted() for x in jax.tree.leaves(given[first_forked]))


# self-play data metrics


def data_buffer(trainer, env):
    """A replay buffer of 2 environments of capacity 8, written up to place 0 (the newest place
    is the last), every game finished with player 0 to move and winning. Places 6-7 hold the
    newest positions: uniform targets, search value 0.95; places 4-5 older ones, one-hot
    targets, search value 0; places 0-3 the oldest, one-hot targets, search value -1."""
    state = buffer_of(trainer, one_position(env), np.ones((2, 8), bool))
    place = np.arange(8)
    uniform = np.where((place >= 6)[:, None], 0.5, np.array([1.0, 0.0]))
    search_value = np.select([place >= 6, place >= 4], [0.95, 0.0], -1.0)
    return replace(
        state,
        buffer=replace(
            state.buffer,
            policy_weights=jnp.asarray(
                np.broadcast_to(uniform, (2, 8, 2)), jnp.float32
            ),
            policy_mask=jnp.ones((2, 8, 2), bool),
            search_value=jnp.asarray(
                np.broadcast_to(search_value, (2, 8)), jnp.float32
            ),
            reward=jnp.broadcast_to(jnp.array([1.0, -1.0]), (2, 8, 2)),
            cur_player_id=jnp.zeros((2, 8), jnp.int32),
        ),
    )


def before_writing(state, count):
    """`state`'s `next_idx` as it stood `count` writes before."""
    capacity = state.populated.shape[1]
    return (state.next_idx - count) % capacity


def test_data_metrics_score_the_epochs_positions_and_the_last_two_epochs_outcomes(
    env, tmp_path
):
    trainer = make_trainer(
        env,
        tmp_path,
        data_positions=8,
        data_pairs=4,
        position_groups={"decided": lambda e: jnp.abs(e.search_value) > 0.5},
    )
    state = data_buffer(trainer, env)
    params = (eqx.filter(trainer.nn, eqx.is_inexact_array), None)

    # the epoch wrote 2 positions in each environment
    metrics = trainer.data_metrics(
        jax.random.PRNGKey(0), before_writing(state, 2), state, params
    )

    assert int(metrics["data_stored"]) == 4
    # policy metrics: the 4 newest positions only (the sample of 8 has 4 of padding)
    assert float(metrics["data_target_entropy"]) == pytest.approx(np.log(2), rel=1e-5)
    assert float(metrics["data_decided_share"]) == pytest.approx(1.0)
    # value metrics: places 4-7, the last two epochs', not the oldest (search value -1)
    assert float(metrics["data_label_value_mse"]) == pytest.approx(
        (1 + 0.05**2) / 2, rel=1e-5
    )
    assert float(metrics["data_label_value_mse_decided"]) == pytest.approx(
        0.05**2, rel=1e-4
    )
    assert float(metrics["data_outcome"]) == pytest.approx(1.0)
    # the 4 newest are one position: every pair collides
    assert float(metrics["data_collision"]) == pytest.approx(1.0)
    assert float(metrics["data_pair_distance"]) == pytest.approx(0.0)


def test_data_metrics_are_off_by_default_and_empty_when_nothing_was_stored(
    env, tmp_path
):
    state = data_buffer(make_trainer(env, tmp_path), env)
    params = (eqx.filter(make_trainer(env, tmp_path).nn, eqx.is_inexact_array), None)
    key = jax.random.PRNGKey(0)

    assert (
        make_trainer(env, tmp_path).data_metrics(
            key, before_writing(state, 2), state, params
        )
        == {}
    )
    on = make_trainer(env, tmp_path, data_positions=4, data_pairs=2)
    assert on.data_metrics(key, before_writing(state, 0), state, params) == {}


def test_data_metrics_are_logged_with_the_weights_self_play_played_with(
    env, tmp_path, monkeypatch
):
    monitor = FakeMonitor()
    trainer = make_trainer(
        env, tmp_path, average_epochs=2, data_positions=4, data_pairs=2, monitor=monitor
    )
    played, scored = [], []
    collect_cycles, data_metrics = trainer.collect_cycles, trainer.data_metrics

    def recording_collect(key, state, params, num_cycles):
        played.append(jax.tree.map(np.asarray, params))
        return collect_cycles(key, state, params, num_cycles)

    def recording_data(key, before, buffer_state, params):
        scored.append(jax.tree.map(np.asarray, params))
        return data_metrics(key, before, buffer_state, params)

    monkeypatch.setattr(trainer, "collect_cycles", recording_collect)
    monkeypatch.setattr(trainer, "data_metrics", recording_data)

    trainer.train_loop(seed=0, num_epochs=2)

    assert len(scored) == len(played) == 2
    for p, s in zip(played, scored, strict=True):
        jax.tree.map(np.testing.assert_array_equal, p, s)
    assert set(logged(monitor, "data_target_entropy")) == {0, 1}
    assert set(logged(monitor, "data_stored")) == {0, 1}


def test_a_validator_with_its_own_interval_runs_on_it(env, tmp_path, fake_loop):
    monitor = FakeMonitor()
    every_epoch, every_third = FakeValidator(), FakeValidator("costly", every=3)
    trainer = make_trainer(
        env, tmp_path, validators=[every_epoch, every_third], monitor=monitor
    )
    fake_loop(trainer)

    trainer.train_loop(seed=0, num_epochs=4)

    assert len(every_epoch.calls) == 4
    assert len(every_third.calls) == 2


class ParamSumValidator:
    """Scores a network by the sum of its first parameter leaf (plus a grouped key to verify
    the noise-floor probe logs only ungrouped headline keys)."""

    def __init__(self, name="engine"):
        self.name = name
        self.group_names = ["all", "opening"]
        self.calls = 0

    def __call__(self, params):
        self.calls += 1
        nn_params, _ = params
        val = jnp.sum(jax.tree.leaves(nn_params)[0]).astype(jnp.float32)
        return {
            f"{self.name}_value_mse": val,
            f"{self.name}_value_mse_opening": val * 2.0,
        }

    def get_config(self):
        return {"name": self.name}


def test_average_probe_logs_raw_avg_and_long_avg_gaps(env, tmp_path, fake_loop):
    monitor = FakeMonitor()
    validator = ParamSumValidator("engine")
    trainer = make_trainer(
        env,
        tmp_path,
        average_epochs=4,
        average_warmup=1,
        long_average_epochs=16,
        validators=[validator],
        average_probe_validator=validator,
        average_probe_every=2,
        monitor=monitor,
    )
    calls = fake_loop(trainer)

    trainer.train_loop(seed=0, num_epochs=5)

    # probe runs on epochs 0, 2, 4 (reusing avg validation call rather than re-running it)
    assert set(logged(monitor, "raw_engine_value_mse")) == {0, 2, 4}
    assert set(logged(monitor, "raw_gain_over_avg_value_mse")) == {0, 2, 4}
    # the long average only from epoch 4: the first 4 epochs' shares (1, 1/2, 1/3, 1/4) are
    # the same in both averages, so until then its weights are the average's
    assert set(logged(monitor, "long_avg_engine_value_mse")) == {4}
    assert set(logged(monitor, "long_gain_over_avg_value_mse")) == {4}
    assert set(logged(monitor, "long_average_epochs")) == {4}
    # grouped suffixes are excluded from the probe
    assert logged(monitor, "raw_engine_value_mse_opening") == {}
    # 5 regular avg calls + 3 probe epochs of raw + 1 of long = 9 total
    assert validator.calls == 9

    # raw is the weights the epoch trained, as the averages took them in
    trains = of_kind(calls, "train")
    for epoch in (0, 2, 4):
        assert float(logged(monitor, "raw_engine_value_mse")[epoch]) == pytest.approx(
            float(jnp.sum(jax.tree.leaves(trains[epoch].result.params)[0]))
        )
    # epoch 0's training is the first in the average, share 1: raw == avg
    assert float(logged(monitor, "raw_gain_over_avg_value_mse")[0]) == pytest.approx(
        0.0
    )

    # at epoch 4, fake_loop adds +1 to every param each epoch, so raw > avg > long_avg
    # (and the gains match the logged values' differences, signed so that lower value_mse,
    # the better, is a positive gain)
    avg4 = float(logged(monitor, "engine_value_mse")[4])
    raw4 = float(logged(monitor, "raw_engine_value_mse")[4])
    long4 = float(logged(monitor, "long_avg_engine_value_mse")[4])
    assert float(logged(monitor, "raw_gain_over_avg_value_mse")[4]) == pytest.approx(
        avg4 - raw4, abs=1e-4
    )
    assert float(logged(monitor, "long_gain_over_avg_value_mse")[4]) == pytest.approx(
        avg4 - long4, abs=1e-4
    )
    assert float(logged(monitor, "long_average_epochs")[4]) == pytest.approx(16.0)


def test_average_probe_does_not_alter_training_or_rng(env, tmp_path):
    v1, v2 = ParamSumValidator("engine"), ParamSumValidator("engine")
    base = make_trainer(
        env, tmp_path / "base", average_epochs=4, validators=[v1]
    ).train_loop(seed=3, num_epochs=3)
    probed = make_trainer(
        env,
        tmp_path / "probed",
        average_epochs=4,
        long_average_epochs=16,
        validators=[v2],
        average_probe_validator=v2,
        average_probe_every=1,
    ).train_loop(seed=3, num_epochs=3)

    assert leaves_equal(base.train_state, probed.train_state)
    assert leaves_equal(base.average, probed.average)
    np.testing.assert_array_equal(base.key, probed.key)


def test_long_average_persists_across_resume_and_branches_from_old_states(
    env, tmp_path, fake_loop
):
    # 1. Save with long_average -> resume keeps it exactly
    t1 = make_trainer(
        env,
        tmp_path / "with_long",
        average_epochs=4,
        average_warmup=1,
        long_average_epochs=16,
        save_state_at=[3],
    )
    fake_loop(t1)
    out = t1.train_loop(seed=0, num_epochs=3)
    assert out.long_average is not None

    t1_resumed = make_trainer(
        env,
        tmp_path / "with_long",
        average_epochs=4,
        average_warmup=1,
        long_average_epochs=16,
    )
    loaded = t1_resumed.resume()
    assert loaded.long_average is not None
    assert leaves_equal(loaded.long_average, out.long_average)

    # 2. Branch from a state saved WITHOUT long_average -> initializes it from average
    t_old = make_trainer(
        env, tmp_path / "old_trunk", average_epochs=4, save_state_at=[2]
    )
    fake_loop(t_old)
    old_out = t_old.train_loop(seed=0, num_epochs=2)
    assert old_out.long_average is None

    t_branch = make_trainer(
        env,
        tmp_path / "branch_with_long",
        average_epochs=4,
        long_average_epochs=16,
    )
    branched = t_branch.branch(str(tmp_path / "old_trunk"))
    assert branched.long_average is not None
    assert leaves_equal(branched.long_average, old_out.average)


class OutcomeMLP(eqx.Module):
    """`MLP` with outcome heads (see `AZResnet.__call__`'s `train_outputs`): win/draw/loss
    logits, whose p_win - p_loss is its value, and a score head over `score_bins`."""

    hidden: eqx.nn.Linear
    policy: eqx.nn.Linear
    wdl: eqx.nn.Linear
    score: eqx.nn.Linear
    score_bins: tuple[float, ...] = eqx.field(static=True)

    def __init__(self, in_size: int, num_actions: int, *, key: jax.Array):
        keys = jax.random.split(key, 4)
        self.hidden = eqx.nn.Linear(in_size, 8, key=keys[0])
        self.policy = eqx.nn.Linear(8, num_actions, key=keys[1])
        self.wdl = eqx.nn.Linear(8, 3, key=keys[2])
        self.score = eqx.nn.Linear(8, 3, key=keys[3])
        self.score_bins = (-1.0, 0.0, 1.0)

    def __call__(self, x: jax.Array, train_outputs: bool = False):
        h = jax.nn.relu(self.hidden(x.reshape(-1).astype(jnp.float32)))
        wdl = self.wdl(h)
        p = jax.nn.softmax(wdl)
        value = (p[0] - p[2])[None]
        if not train_outputs:
            return self.policy(h), value
        return self.policy(h), value, {"wdl": wdl, "score": self.score(h)}


def test_the_held_out_games_measure_the_outcome_heads_calibration(env, tmp_path):
    trainer = held_out_trainer(
        env,
        tmp_path,
        network=(OutcomeMLP(2, env.num_actions, key=jax.random.PRNGKey(0)), None),
        score_targets=True,
        score_thresholds=(0.0, 1.0),
    )
    position = replace(
        one_position(env), score=jnp.array([1.0, -1.0]), cur_player_id=jnp.array(0)
    )
    state = buffer_of(trainer, position, np.ones((2, 8), bool))
    params = eqx.filter(trainer.nn, eqx.is_inexact_array)

    metrics = trainer.holdout_metrics(jax.random.PRNGKey(0), state, (params, None))

    # the held-out positions: the one position, its player to move winning by 1
    nn: Any = trainer.nn
    (_, _, outputs), _ = apply_nn_with_outputs(nn, None, position.observation_nn[None])
    p = jax.nn.softmax(outputs["wdl"][0])
    np.testing.assert_allclose(metrics["heldout_wdl_loss"], -jnp.log(p[0]), rtol=1e-5)
    np.testing.assert_allclose(metrics["heldout_wdl_rate_win"], 1.0)
    q = jax.nn.softmax(outputs["score"][0])
    np.testing.assert_allclose(metrics["heldout_score_ge1_bias"], q[2] - 1.0, rtol=1e-5)
    np.testing.assert_allclose(metrics["heldout_score_cdf_positions"], 8)


# dead hidden channels


class ConvNeXtMLP(eqx.Module):
    """A small network of one ConvNeXt block (BatchNorm after expand and project), its input's
    features the channels of a 1x1 board."""

    block: PreActConvNeXt
    policy: eqx.nn.Linear
    value: eqx.nn.Linear

    def __init__(self, in_size: int, num_actions: int, *, key: jax.Array):
        keys = jax.random.split(key, 3)
        self.block = PreActConvNeXt(
            in_size,
            8,
            square_taps(1),
            key=keys[0],
            make_norm=norm_maker(),
            stats=(1.0, 1.0),
            expand_norm=True,
            project_norm=True,
        )
        self.policy = eqx.nn.Linear(in_size, num_actions, key=keys[1])
        self.value = eqx.nn.Linear(in_size, 1, key=keys[2])

    def __call__(self, x: jax.Array, state: eqx.nn.State):
        h = x.reshape(-1, 1, 1).astype(jnp.float32)
        h, state = self.block(h, state, jnp.float32)
        h = h.reshape(-1)
        return (self.policy(h), jnp.tanh(self.value(h))), state


def convnext_trainer(env, ckpt_dir, **kwargs):
    return make_trainer(
        env,
        ckpt_dir,
        network=eqx.nn.make_with_state(ConvNeXtMLP)(
            2, env.num_actions, key=jax.random.PRNGKey(0)
        ),
        **kwargs,
    )


def test_dead_hidden_channels_are_counted_each_epoch_and_revived_every_so_many(
    env, tmp_path, fake_loop
):
    monitor = FakeMonitor()
    trainer = convnext_trainer(env, tmp_path, revive_dead_every=2, monitor=monitor)
    calls = fake_loop(trainer)
    fake_train_epoch = trainer.train_epoch

    def train_and_kill(key, buffer_state, train_state, num_steps):
        # each epoch's training leaves hidden channel 3 dead, and every moment of the
        # optimizer's at 1
        train_state, metrics = fake_train_epoch(
            key, buffer_state, train_state, num_steps
        )
        train_state = replace(
            train_state, opt_state=jax.tree.map(jnp.ones_like, train_state.opt_state)
        )
        block = train_state.params.block
        killed = eqx.tree_at(
            lambda b: (b.expand.weight, b.project.weight),
            block,
            (
                block.expand.weight.at[3].set(0.0),
                block.project.weight.at[:, 3].set(0.0),
            ),
        )
        params = eqx.tree_at(lambda p: p.block, train_state.params, killed)
        return replace(train_state, params=params), metrics

    trainer.train_epoch = train_and_kill  # type: ignore[method-assign]

    trainer.train_loop(seed=0, num_epochs=5)

    assert logged(monitor, "dead_expand_channels") == {e: 1.0 for e in range(5)}
    # not after epoch 0's training
    assert logged(monitor, "revived_expand_channels") == {2: 1.0, 4: 1.0}
    trains = of_kind(calls, "train")
    for epoch in range(1, 5):
        block = trains[epoch].train_state.params.block
        expand_row = np.asarray(block.expand.weight[3])
        project_col = np.asarray(block.project.weight[:, 3])
        if epoch == 3:
            # revived after epoch 2: a fresh row in, nothing out, and its moments from 0
            assert np.abs(expand_row).max() > 0 and not project_col.any()
            mu = optax.tree_utils.tree_get(trains[epoch].train_state.opt_state, "mu")
            assert not np.asarray(mu.block.expand.weight[3]).any()
            assert np.asarray(mu.block.expand.weight[2]).any()
        else:
            assert not expand_row.any() and not project_col.any()


def test_revival_with_nothing_dead_changes_neither_training_nor_rng(env, tmp_path):
    monitor = FakeMonitor()
    base = convnext_trainer(env, tmp_path / "base").train_loop(seed=3, num_epochs=3)
    revived = convnext_trainer(
        env, tmp_path / "revived", revive_dead_every=1, monitor=monitor
    ).train_loop(seed=3, num_epochs=3)

    assert int(dead_expand_count(revived.train_state.params)) == 0
    assert logged(monitor, "revived_expand_channels") == {1: 0.0, 2: 0.0}
    assert leaves_equal(base.train_state, revived.train_state)
    assert leaves_equal(base.average, revived.average)
    np.testing.assert_array_equal(base.key, revived.key)


def test_grad_clip_scales_updates_and_logs_unclipped_norm(env, tmp_path):
    with pytest.raises(ValueError, match="grad_clip must be positive"):
        make_trainer(env, tmp_path / "bad", grad_clip=0.0)

    # Plain SGD with lr=1.0 makes the parameter step equal to the (clipped) gradient.
    unclipped = make_trainer(
        env, tmp_path / "unclipped", optimizer=optax.sgd(1.0), grad_clip=None
    )
    clipped = make_trainer(
        env, tmp_path / "clipped", optimizer=optax.sgd(1.0), grad_clip=1e-3
    )
    ts = unclipped.init_train_state()
    state = unclipped.init_collection_state(jax.random.PRNGKey(0))
    keys = jax.random.split(jax.random.PRNGKey(1), unclipped.batch_size)
    state = unclipped.collect_steps(keys, state, None, 4)
    mask = unclipped.training_mask(state.buffer_state)
    indices = jnp.unravel_index(
        unclipped.memory_buffer.sample_indices(
            jax.random.PRNGKey(2), mask, unclipped.train_batch_size
        ),
        mask.shape,
    )
    batch = jax.tree.map(lambda x: x[indices], state.buffer_state.buffer)

    _, m_u = unclipped.train_step(ts, batch)
    ts_c, m_c = clipped.train_step(ts, batch)

    raw_norm = float(m_u["grad_norm"])
    assert raw_norm > 1e-2
    # Logged grad_norm stays unclipped so telemetry still sees spikes.
    np.testing.assert_allclose(float(m_c["grad_norm"]), raw_norm, rtol=1e-5)
    step_c = jax.tree.map(lambda a, b: a - b, ts.params, ts_c.params)
    step_norm = float(optax.tree.norm(step_c))
    np.testing.assert_allclose(step_norm, 1e-3, rtol=1e-4)
