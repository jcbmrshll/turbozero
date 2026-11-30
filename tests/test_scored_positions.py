import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scored_positions import (
    METRICS,
    ScoredPositions,
    ScoredPositionsValidator,
)


def softmax(x):
    e = np.exp(np.asarray(x, dtype=np.float64) - np.max(x))
    return e / e.sum()


class Echo(eqx.Module):
    """A fake network whose outputs are in its input: the logits, then the value."""

    scale: jax.Array

    def __init__(self):
        self.scale = jnp.ones(())

    def __call__(self, x, state):
        return (x[:3] * self.scale, x[3] * self.scale), state


class RoundingEcho(eqx.Module):
    """Echo computing in a dtype it holds as a static field, as a network's inference dtype
    is."""

    scale: jax.Array
    dtype: str = eqx.field(static=True)

    def __init__(self, dtype):
        self.scale = jnp.ones(())
        self.dtype = dtype

    def __call__(self, x, state):
        x = (x * self.scale).astype(self.dtype)
        return (x[:3].astype(jnp.float32), x[3].astype(jnp.float32)), state


class StatelessEcho(eqx.Module):
    """Echo without a network state, called as `nn(x)`."""

    scale: jax.Array

    def __init__(self):
        self.scale = jnp.ones(())

    def __call__(self, x):
        return x[:3] * self.scale, x[3] * self.scale


def echo_metrics(logits, value, legal, scores, groups=None, **kwargs):
    """Scores the network outputs `logits` (N, 3) and `value` (N,) with a
    `ScoredPositionsValidator` of `Echo`, returning {metric: array of each
    group's value}, all positions first."""
    observations = np.concatenate(
        [np.asarray(logits, np.float32), np.asarray(value, np.float32)[:, None]], 1
    )
    groups = groups or {}
    positions = ScoredPositions(observations, np.asarray(legal), scores, groups)
    net, state = eqx.nn.make_with_state(Echo)()
    metrics = ScoredPositionsValidator(positions, net, **kwargs)(
        (eqx.filter(net, eqx.is_inexact_array), state)
    )
    return {
        m: np.array(
            [
                float(metrics[f"engine_{m}" + (f"_{g}" if g else "")])
                for g in ["", *groups]
            ]
        )
        for m in METRICS
    }


def test_metrics_measure_the_policy_and_value_against_the_engine():
    legal = np.array([[True, True, False], [True, True, True], [True, True, False]])
    scores = np.array([[5, 1, 0], [-2, -2, -6], [0, -3, 0]], dtype=np.float32)
    # 0: picks the move giving up 4; 1: picks one of two equally best; 2: picks the best
    # (the illegal action's huge logit is ignored)
    logits = np.array([[0, 1, 0], [3, 0, 1], [2, 0, 9]], dtype=np.float32)
    value = np.array([0.5, 0.2, -0.4], dtype=np.float32)

    metrics = echo_metrics(
        logits, value, legal, scores, {"first": np.array([True, False, False])}
    )

    regret = np.array([4.0, 0.0, 0.0])
    exp_regret = np.array(
        [
            softmax([0, 1]) @ [0, 4],
            softmax([3, 0, 1]) @ [0, 0, 4],
            softmax([2, 0]) @ [0, 3],
        ]
    )
    # 0's second move gives up 4 but still wins, and every move of 1 loses as the best does:
    # only 2's second move (a draw to a loss) worsens the outcome
    result_change = np.array([0.0, 0.0, softmax([2, 0])[1]])
    # the engine's predicted outcomes: win, loss, draw
    value_se = np.array([(0.5 - 1) ** 2, (0.2 + 1) ** 2, (-0.4 - 0) ** 2])
    expected = {
        "top1": [2 / 3, 0],
        "regret": [regret.mean(), 4],
        "exp_regret": [exp_regret.mean(), exp_regret[0]],
        "value_mse": [value_se.mean(), value_se[0]],
        # the draw doesn't count: 1 of the 2 decided positions has the right sign
        "value_sign": [0.5, 1],
        "result_change": [result_change.mean(), 0],
    }
    for m in METRICS:
        np.testing.assert_allclose(metrics[m], expected[m], rtol=1e-5, err_msg=m)


def test_result_change_is_measured_under_the_flattened_prior():
    # a win: the second move draws and the third loses, both worsen the outcome
    legal = np.array([[True, True, True]])
    scores = np.array([[3, 0, -1]], dtype=np.float32)

    for temperature in (1.0, 2.0):
        metrics = echo_metrics(
            [[2.0, 0.0, 0.0]], [0.0], legal, scores, prior_temperature=temperature
        )
        np.testing.assert_allclose(
            metrics["result_change"],
            [softmax([2 / temperature, 0, 0])[1:].sum()],
            rtol=1e-5,
        )


def test_an_empty_group_scores_zero():
    metrics = echo_metrics(
        [[1.0, 0.0, 0.0]],
        [0.5],
        [[True, True, True]],
        np.ones((1, 3)),
        {"none": np.array([False])},
    )

    for m in METRICS:
        assert metrics[m][1] == 0


def make_positions(rng, n):
    legal = rng.random((n, 3)) < 0.7
    legal[:, 0] = True
    scores = rng.integers(-10, 10, size=(n, 3)).astype(np.float32)
    outputs = rng.normal(size=(n, 4)).astype(np.float32)
    outputs[:, 3] = np.tanh(outputs[:, 3])
    groups = {"odd": np.arange(n) % 2 == 1}
    return ScoredPositions(outputs, legal, scores, groups)


@pytest.mark.parametrize("batch_size", [2, 4, 7, 16])
def test_batching_doesnt_change_the_metrics(batch_size):
    positions = make_positions(np.random.default_rng(0), 7)
    net, state = eqx.nn.make_with_state(Echo)()
    params = (eqx.filter(net, eqx.is_inexact_array), state)

    def score(batch_size):
        return ScoredPositionsValidator(
            positions, net, batch_size, name="e", prior_temperature=2.0
        )(params)

    metrics, whole = score(batch_size), score(1024)

    assert set(metrics) == {f"e_{m}" for m in METRICS} | {f"e_{m}_odd" for m in METRICS}
    for name, value in whole.items():
        np.testing.assert_allclose(metrics[name], value, rtol=1e-6, err_msg=name)


def test_a_network_without_state_is_scored_as_one_with_state():
    positions = make_positions(np.random.default_rng(3), 5)
    net, state = eqx.nn.make_with_state(Echo)()
    stateless = StatelessEcho()

    with_state = ScoredPositionsValidator(positions, net, batch_size=2)(
        (eqx.filter(net, eqx.is_inexact_array), state)
    )
    without = ScoredPositionsValidator(positions, stateless, batch_size=2)(
        (eqx.filter(stateless, eqx.is_inexact_array), None)
    )

    assert {k: float(v) for k, v in with_state.items()} == {
        k: float(v) for k, v in without.items()
    }


def test_the_validator_measures_the_parameters_it_is_given():
    # the network's structure is fixed at construction, its parameters come with each call
    positions = make_positions(np.random.default_rng(1), 5)
    net, state = eqx.nn.make_with_state(Echo)()
    validator = ScoredPositionsValidator(positions, net)
    params = eqx.filter(net, eqx.is_inexact_array)
    flipped = eqx.tree_at(lambda n: n.scale, params, -jnp.ones(()))

    same, other = validator((params, state)), validator((flipped, state))

    assert (
        set(same) == set(other)
        and same["engine_value_mse"] != other["engine_value_mse"]
    )
    assert validator.get_config()["positions"] == 5
    assert validator.get_config()["groups"] == ["odd"]


def test_the_validator_scores_weights_of_a_copy_computing_in_another_dtype():
    # a run's weights carry its network's bfloat16 setting; the validator's float32 copy
    # scores them in float32
    positions = make_positions(np.random.default_rng(2), 6)
    run_net, state = eqx.nn.make_with_state(RoundingEcho)("bfloat16")
    params = (eqx.filter(run_net, eqx.is_inexact_array), state)
    float32_net, _ = eqx.nn.make_with_state(RoundingEcho)("float32")
    echo, _ = eqx.nn.make_with_state(Echo)()

    in_float32 = ScoredPositionsValidator(positions, float32_net)(params)
    in_bfloat16 = ScoredPositionsValidator(positions, run_net)(params)
    exact = ScoredPositionsValidator(positions, echo)(
        (eqx.filter(echo, eqx.is_inexact_array), state)
    )

    assert in_float32["engine_value_mse"] == exact["engine_value_mse"]
    assert in_bfloat16["engine_value_mse"] != exact["engine_value_mse"]
