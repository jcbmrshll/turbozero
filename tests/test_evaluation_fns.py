"""The leaf evaluation functions MCTS calls: a network's policy logits and value for one state."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from core.evaluators.evaluation_fns import (
    make_nn_eval_fn,
    make_nn_eval_fn_no_params_callable,
)
from core.networks.utils import expected_score


class OffsetNet(eqx.Module):
    """A linear policy head, and a value that's its state: a stateful network."""

    linear: eqx.nn.Linear
    offset: eqx.nn.StateIndex

    def __init__(self, key):
        self.linear = eqx.nn.Linear(2, 3, key=key)
        self.offset = eqx.nn.StateIndex(jnp.array(0.0))

    def __call__(self, x, state):
        return (self.linear(x), state.get(self.offset)[None]), state


def test_nn_eval_fn_applies_the_params_and_state_it_is_given():
    net, _ = eqx.nn.make_with_state(OffsetNet)(jax.random.PRNGKey(0))
    other, state = eqx.nn.make_with_state(OffsetNet)(jax.random.PRNGKey(1))
    state = state.set(other.offset, jnp.array(3.0))
    eval_fn = make_nn_eval_fn(net, lambda s: s["obs"])
    x = jnp.array([1.0, -2.0])

    # the params and state of the trained network, not those it was made with
    logits, value = eval_fn(
        {"obs": x},
        (eqx.filter(other, eqx.is_inexact_array), state),
        jax.random.PRNGKey(0),
    )

    # for one state: no batch dimension
    assert logits.shape == (3,) and value.shape == ()
    np.testing.assert_allclose(logits, other.linear(x), rtol=1e-6)
    assert float(value) == 3.0


def test_no_params_eval_fn_calls_the_function_on_a_batch_of_one():
    def nn(x):
        assert x.shape == (1, 2)
        return x * 2, x.sum(axis=-1, keepdims=True)

    logits, value = make_nn_eval_fn_no_params_callable(nn, lambda s: s["obs"])(
        {"obs": jnp.array([1.0, 2.0])}, None, jax.random.PRNGKey(0)
    )

    np.testing.assert_array_equal(logits, [2.0, 4.0])
    assert value.shape == () and float(value) == 3.0


class ScoreNet(eqx.Module):
    """Minimal network with a score head (`score_bins`) and `train_outputs`."""

    score_bins: tuple[float, ...] = eqx.field(static=True)
    score_logits: jax.Array

    def __init__(self, bins=(-4.0, 0.0, 4.0), score_logits=(0.0, 0.0, 2.0)):
        self.score_bins = bins
        self.score_logits = jnp.asarray(score_logits, dtype=jnp.float32)

    def __call__(self, x, state, train_outputs: bool = False):
        policy = jnp.zeros((3,), dtype=jnp.float32)
        value = jnp.array([0.25], dtype=jnp.float32)
        if train_outputs:
            return (policy, value, {"score": self.score_logits}), state
        return (policy, value), state


def test_expected_score_matches_weighted_softmax():
    logits = jnp.array([0.0, 1.0, 3.0], dtype=jnp.float32)
    bins = (-10.0, 0.0, 10.0)
    probs = np.exp(np.asarray(logits)) / np.exp(np.asarray(logits)).sum()
    np.testing.assert_allclose(
        float(expected_score(logits, bins)), float(probs @ np.asarray(bins)), rtol=1e-6
    )


def test_score_eval_fn_returns_expected_score_and_distinct_name():
    net, state = eqx.nn.make_with_state(ScoreNet)(
        bins=(-10.0, 0.0, 10.0), score_logits=(-2.0, 0.0, 3.0)
    )
    value_eval = make_nn_eval_fn(net, lambda s: s["obs"], value="value")
    score_eval = make_nn_eval_fn(net, lambda s: s["obs"], value="score")
    assert value_eval.__name__ != score_eval.__name__

    params = (eqx.filter(net, eqx.is_inexact_array), state)
    logits, margin = score_eval({"obs": jnp.zeros((2,))}, params, jax.random.PRNGKey(0))
    assert logits.shape == (3,) and margin.shape == ()
    np.testing.assert_allclose(
        float(margin),
        float(expected_score(net.score_logits, net.score_bins)),
        rtol=1e-6,
    )


def test_score_eval_fn_requires_score_bins():
    net, _ = eqx.nn.make_with_state(OffsetNet)(jax.random.PRNGKey(0))
    with pytest.raises(ValueError, match="score_bins"):
        make_nn_eval_fn(net, lambda s: s["obs"], value="score")
    with pytest.raises(ValueError, match="value"):
        make_nn_eval_fn(net, lambda s: s["obs"], value="other")  # type: ignore[arg-type]
