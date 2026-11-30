import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scored_positions import (
    KL_FLOOR,
    METRICS,
    ScoredPositions,
    ScoredPositionsValidator,
    SearchTargetValidator,
    cluster_index,
    clustered_means,
    floored_kl,
)

from turbozero.evaluators.evaluator import EvalOutput, Evaluator
from turbozero.types import StepMetadata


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


def test_floored_kl_is_zero_for_equal_distributions_and_finite_off_support():
    mask = jnp.array([[True, True, True]])
    p = jnp.array([[0.2, 0.8, 0.0]])

    assert float(floored_kl(p, p, mask)[0]) == pytest.approx(0, abs=1e-3)
    assert np.isfinite(float(floored_kl(p, jnp.array([[1.0, 0.0, 0.0]]), mask)[0]))


class TableSearch(Evaluator):
    """A fake search: on the position whose state is index i, its target is `targets[i]`, with
    `noise` times a random draw added, and its value `values[i]`."""

    def __init__(self, targets, values, noise=0.0):
        super().__init__(discount=-1.0)
        self.targets = jnp.asarray(targets, jnp.float32)
        self.values = jnp.asarray(values, jnp.float32)
        self.noise = noise

    def init(self, *args, **kwargs):
        return jnp.zeros((), jnp.float32)

    def reset(self, state):
        return state

    def evaluate(self, key, eval_state, env_state, root_metadata, **kwargs):
        target = self.targets[env_state] + self.noise * jax.random.uniform(
            key, self.targets.shape[1:]
        )
        return EvalOutput(
            eval_state=self.values[env_state],
            action=jnp.argmax(target),
            policy_weights=target / target.sum(),
        )

    def get_value(self, state):
        return state


def search_positions(n, clusters=None):
    """`n` positions of 3 legal actions, the first the engine's best (a win by 4), the others
    giving up 2 and 6; observations whose logits are uniform (see `Echo`), every other one in
    the group "odd"."""
    observations = np.zeros((n, 4), np.float32)
    scores = np.tile(np.array([4.0, 2.0, -2.0], np.float32), (n, 1))
    legal = np.ones((n, 3), bool)
    odd = {"odd": np.arange(n) % 2 == 1}
    return ScoredPositions(observations, legal, scores, odd, clusters)


def search_validator(evaluators, n=5, batch_size=2, clusters=None, constants=None):
    positions = search_positions(n, clusters)
    net, state = eqx.nn.make_with_state(Echo)()
    metadata = StepMetadata(
        rewards=jnp.zeros((n, 2)),
        action_mask=jnp.asarray(positions.legal),
        terminated=jnp.zeros(n, bool),
        cur_player_id=jnp.zeros(n, jnp.int32),
        step=jnp.zeros(n, jnp.int32),
    )
    validator = SearchTargetValidator(
        positions,
        jnp.arange(n),
        metadata,
        evaluators,
        env_step_fn=lambda s, a: (s, metadata),
        nn=net,
        every=5,
        batch_size=batch_size,
        constants=constants,
    )
    return validator, (eqx.filter(net, eqx.is_inexact_array), state)


def test_search_targets_are_scored_against_the_engine_and_each_other():
    n = 5
    # the small budget's target is all on the second action, the bigger one's on the best
    small = TableSearch(np.tile([0.0, 1.0, 0.0], (n, 1)), np.full(n, 0.5))
    big = TableSearch(np.tile([1.0, 0.0, 0.0], (n, 1)), np.full(n, 1.0))
    validator, params = search_validator(
        {"x1": small, "x2": big}, n=n, constants={"search_sims": 8}
    )

    metrics = validator(params)

    assert metrics["search_x1_top1"] == pytest.approx(0.0)
    assert metrics["search_x1_regret"] == pytest.approx(2.0)
    assert metrics["search_x2_top1"] == pytest.approx(1.0)
    assert metrics["search_x2_regret"] == pytest.approx(0.0)
    assert metrics["search_x1_value_mse"] == pytest.approx(0.25)
    assert metrics["search_x2_value_mse_odd"] == pytest.approx(0.0)
    # all of the bigger budget's target is on an action the smaller gives only the floor
    assert metrics["search_kl_x2_x1"] == pytest.approx(-np.log(KL_FLOOR / 3), rel=1e-4)
    # a search without noise repeats itself exactly: only the floor's spread costs anything
    assert metrics["search_kl_x1_repeat"] == pytest.approx(
        -np.log(1 - KL_FLOOR + KL_FLOOR / 3), rel=1e-3
    )
    # the prior is uniform
    assert metrics["search_kl_x1_prior"] == pytest.approx(
        -np.log((1 - KL_FLOOR) / 3 + KL_FLOOR / 3), rel=1e-4
    )
    # constants come back as they are
    assert metrics["search_sims"] == 8
    assert validator.every == 5
    assert set(validator.get_config()["evaluators"]) == {"x1", "x2"}


def test_search_validator_searches_with_the_same_keys_every_call():
    n = 5
    noisy = TableSearch(np.ones((n, 3)), np.zeros(n), noise=1.0)
    validator, params = search_validator({"x1": noisy}, n=n)

    first, second = validator(params), validator(params)

    for name in first:
        assert float(first[name]) == pytest.approx(float(second[name]))
    # the repeat search draws other noise
    assert first["search_kl_x1_repeat"] > 0


def clustered_reference(d, clusters):
    """The mean of `d` and its standard error, the positions of a cluster resampled together,
    each negative id alone: sqrt(sum over clusters of (sum of d - mean)^2) / N."""
    clusters = np.where(clusters < 0, clusters.max() + 1 + np.arange(len(d)), clusters)
    _, clusters = np.unique(clusters, return_inverse=True)
    sums = np.bincount(clusters, weights=d - d.mean())
    return d.mean(), np.sqrt((sums**2).sum()) / len(d)


def test_a_subset_keeps_each_positions_groups_and_cluster():
    positions = search_positions(4, clusters=np.array([2, 2, -1, 5]))

    subset = positions.subset(np.array([1, 3]))

    assert subset.groups["odd"].tolist() == [True, True]
    assert subset.clusters is not None and subset.clusters.tolist() == [2, 5]
    assert search_positions(4).subset(np.array([0])).clusters is None


def test_cluster_index_keeps_shared_ids_together_and_unknown_ones_apart():
    ids = np.array([5, 5, -1, 7, -1, 5])
    assert cluster_index(ids, 6).tolist() == [0, 0, 2, 1, 3, 0]
    assert cluster_index(np.array([-1, -1]), 2).tolist() == [0, 1]
    assert cluster_index(None, 3).tolist() == [0, 1, 2]


def test_clustered_means_resample_whole_clusters():
    rng = np.random.default_rng(0)
    n = 40
    values = rng.normal(size=(n, 2))
    # clusters of unequal sizes, some positions alone, one column counting on only some
    ids = rng.integers(-1, 6, size=n)
    weights = np.ones((n, 2))
    weights[:, 1] = rng.random(n) < 0.6
    groups = np.stack([np.ones(n, bool), np.arange(n) % 3 == 0])

    clusters = cluster_index(ids, n)
    means, errors = clustered_means(
        values, weights, groups, clusters, int(clusters.max()) + 1
    )

    for g, group in enumerate(groups):
        for m in range(2):
            keep = group & (weights[:, m] > 0)
            mean, error = clustered_reference(values[keep, m], ids[keep])
            assert means[g, m] == pytest.approx(mean, abs=1e-5)
            assert errors[g, m] == pytest.approx(error, rel=1e-4)
    # positions that move together widen the error past an independent-samples one
    alike = np.repeat(np.arange(4), 10)
    together = np.repeat(rng.normal(size=4), 10)[:, None]
    _, clustered = clustered_means(together, np.ones((n, 1)), groups[:1], alike, 4)
    _, alone = clustered_means(together, np.ones((n, 1)), groups[:1], np.arange(n), n)
    assert clustered[0, 0] == pytest.approx(np.sqrt(10) * alone[0, 0], rel=1e-4)


def test_search_budgets_are_compared_position_by_position_with_clustered_errors():
    n = 7
    # the small budget finds the engine's best on some positions, the big one on all
    small_found = np.array([1, 0, 0, 1, 0, 1, 0], bool)
    small = TableSearch(
        np.where(small_found[:, None], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
        np.linspace(-0.5, 0.9, n),
    )
    big_values = np.linspace(0.2, 1.0, n)
    big = TableSearch(np.tile([1.0, 0.0, 0.0], (n, 1)), big_values)
    # clusters of 2 and 3 positions, two positions alone
    clusters = np.array([3, 3, -1, 8, 8, 8, -1])
    validator, params = search_validator(
        {"x1": small, "x2": big}, n=n, batch_size=2, clusters=clusters
    )

    metrics = validator(params)

    odd = np.arange(n) % 2 == 1
    differences = {
        "top1": 1.0 - small_found,
        "regret": -2.0 * ~small_found,
        "value_mse": (big_values - 1) ** 2 - (np.linspace(-0.5, 0.9, n) - 1) ** 2,
    }
    for metric, d in differences.items():
        for suffix, keep in (("", np.ones(n, bool)), ("_odd", odd)):
            mean, error = clustered_reference(d[keep], clusters[keep])
            name = f"search_x2_minus_x1_{metric}{suffix}"
            assert metrics[name] == pytest.approx(mean, abs=1e-5)
            assert metrics[f"{name}_se"] == pytest.approx(error, rel=1e-4)
    # the KL's per-position values: the floor alone where the budgets agree
    kl = np.where(
        small_found, -np.log(1 - KL_FLOOR + KL_FLOOR / 3), -np.log(KL_FLOOR / 3)
    )
    mean, error = clustered_reference(kl, clusters)
    assert metrics["search_kl_x2_x1"] == pytest.approx(mean, rel=1e-4)
    assert metrics["search_kl_x2_x1_se"] == pytest.approx(error, rel=1e-4)
    # a search without noise repeats itself: every position's KL is the same
    assert metrics["search_kl_x1_repeat_se"] == pytest.approx(0.0, abs=1e-5)
    assert validator.get_config()["clusters"] == 4
