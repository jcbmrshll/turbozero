import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from core.evaluators.evaluator import EvalOutput, Evaluator
from core.training.calibration import score_cdf_calibration, wdl_calibration
from core.training.selfplay_data import KL_FLOOR
from core.training.validation import (
    METRICS,
    ChildPositions,
    ScoredPositions,
    ScoredPositionsValidator,
    SearchTargetValidator,
    TwoPlayerValidator,
    best_action_sums,
    cluster_index,
    clustered_means,
    scored_position_metrics,
)
from core.types import StepMetadata


def softmax(x):
    e = np.exp(np.asarray(x, dtype=np.float64) - np.max(x))
    return e / e.sum()


def test_metrics_measure_the_policy_and_value_against_the_engine():
    legal = np.array([[True, True, False], [True, True, True], [True, True, False]])
    scores = np.array([[5, 1, 0], [-2, -2, -6], [0, -3, 0]], dtype=np.float32)
    # 0: picks the move giving up 4; 1: picks one of two equally best; 2: picks the best
    # (the illegal action's huge logit is ignored)
    logits = np.array([[0, 1, 0], [3, 0, 1], [2, 0, 9]], dtype=np.float32)
    value = np.array([0.5, 0.2, -0.4], dtype=np.float32)
    groups = np.array([[True, True, True], [True, False, False]])

    table = np.asarray(
        scored_position_metrics(
            jnp.asarray(logits), jnp.asarray(value), legal, scores, groups
        )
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
    expected_all = [
        2 / 3,
        regret.mean(),
        exp_regret.mean(),
        value_se.mean(),
        # the draw doesn't count: 1 of the 2 decided positions has the right sign
        0.5,
        result_change.mean(),
    ]
    np.testing.assert_allclose(table[0], expected_all, rtol=1e-5)
    np.testing.assert_allclose(
        table[1], [0, 4, exp_regret[0], value_se[0], 1, 0], rtol=1e-5
    )


def test_result_change_is_measured_under_the_flattened_prior():
    # a win: the second move draws and the third loses, both worsen the outcome
    legal = np.array([[True, True, True]])
    scores = np.array([[3, 0, -1]], dtype=np.float32)
    logits = jnp.asarray([[2.0, 0.0, 0.0]])
    groups = np.array([[True]])
    result_change = METRICS.index("result_change")

    for temperature in (1.0, 2.0):
        table = scored_position_metrics(
            logits, jnp.zeros(1), legal, scores, groups, temperature
        )
        np.testing.assert_allclose(
            table[0, result_change],
            softmax([2 / temperature, 0, 0])[1:].sum(),
            rtol=1e-5,
        )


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


def make_positions(rng, n):
    legal = rng.random((n, 3)) < 0.7
    legal[:, 0] = True
    scores = rng.integers(-10, 10, size=(n, 3)).astype(np.float32)
    outputs = rng.normal(size=(n, 4)).astype(np.float32)
    outputs[:, 3] = np.tanh(outputs[:, 3])
    groups = {"odd": np.arange(n) % 2 == 1}
    return ScoredPositions(outputs, legal, scores, groups)


@pytest.mark.parametrize("batch_size", [2, 4, 16])
def test_the_validator_batches_and_pads_without_changing_the_metrics(batch_size):
    positions = make_positions(np.random.default_rng(0), 7)
    net, state = eqx.nn.make_with_state(Echo)()
    validator = ScoredPositionsValidator(
        positions, net, batch_size=batch_size, name="edax", prior_temperature=2.0
    )
    params = (eqx.filter(net, eqx.is_inexact_array), state)

    metrics = validator(params)

    obs = positions.observations
    groups = np.stack([np.ones(7, bool), positions.groups["odd"]])
    table = np.asarray(
        scored_position_metrics(
            jnp.asarray(obs[:, :3]),
            jnp.asarray(obs[:, 3]),
            positions.legal,
            positions.scores,
            groups,
            2.0,
        )
    )
    assert set(metrics) == {f"edax_{m}" for m in METRICS} | {
        f"edax_{m}_odd" for m in METRICS
    }
    for i, m in enumerate(METRICS):
        np.testing.assert_allclose(metrics[f"edax_{m}"], table[0, i], rtol=1e-5)
        np.testing.assert_allclose(metrics[f"edax_{m}_odd"], table[1, i], rtol=1e-5)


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


MAX_STEPS = 10


@pytest.mark.parametrize(
    "rewards, win_rate, loss_rate",
    [
        # won by whoever moves first: with the agent first in exactly half the games, it wins half
        ((1.0, -1.0), 0.5, 0.5),
        # drawn
        ((0.0, 0.0), 0.0, 0.0),
    ],
)
def test_two_player_validator_reports_win_and_loss_rates(
    fixed_length_env, scripted, rewards, win_rate, loss_rate
):
    env = fixed_length_env(length=3, rewards=rewards)
    validator = TwoPlayerValidator(
        scripted.first_legal,
        scripted.first_legal,
        env.step_fn,
        env.init_fn,
        MAX_STEPS,
        num_episodes=8,
        name="baseline",
    )

    metrics = validator({"w": jnp.ones(3)})

    np.testing.assert_array_equal(metrics["baseline_win_rate"], win_rate)
    np.testing.assert_array_equal(metrics["baseline_loss_rate"], loss_rate)
    np.testing.assert_array_equal(
        metrics["baseline_avg_outcome"], (rewards[0] + rewards[1]) / 2
    )


def test_two_player_validator_plays_the_same_games_every_call(ttt):
    from core.evaluators.random_evaluator import RandomEvaluator

    validator = TwoPlayerValidator(
        RandomEvaluator(),
        RandomEvaluator(),
        ttt.step_fn,
        ttt.init_fn,
        9,
        num_episodes=64,
        name="random",
    )

    first, second = validator(None), validator(None)

    assert {k: float(v) for k, v in first.items()} == {
        k: float(v) for k, v in second.items()
    }


def test_two_player_validator_needs_an_even_number_of_episodes(ttt, scripted):
    with pytest.raises(ValueError, match="even"):
        TwoPlayerValidator(
            scripted.first_legal,
            scripted.first_legal,
            ttt.step_fn,
            ttt.init_fn,
            MAX_STEPS,
            num_episodes=3,
            name="baseline",
        )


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
    # the big budget's gains, positive where it's better: higher top1, lower regret and MSE
    gains = {
        "top1": 1.0 - small_found,
        "regret": 2.0 * ~small_found,
        "value_mse": (np.linspace(-0.5, 0.9, n) - 1) ** 2 - (big_values - 1) ** 2,
    }
    for metric, d in gains.items():
        for suffix, keep in (("", np.ones(n, bool)), ("_odd", odd)):
            mean, error = clustered_reference(d[keep], clusters[keep])
            name = f"search_x2_gain_over_x1_{metric}{suffix}"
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


def test_best_action_sums_split_ties_and_skip_illegal_actions():
    legal = np.array([[1, 1, 0], [1, 1, 1], [0, 1, 1]], bool)
    # the third action scores highest on the first position, but isn't legal there; the
    # second position's first two tie
    scores = np.array([[2.0, 1.0, 9.0], [3.0, 3.0, 0.0], [0.0, -1.0, 4.0]])
    top1 = np.array([1.0, 0.0, 1.0])
    sq_err = np.array([0.5, 2.0, 1.0])
    sums = best_action_sums(legal, scores, top1, sq_err)
    np.testing.assert_allclose(sums["n"], [1.5, 0.5, 1.0])
    np.testing.assert_allclose(sums["top1"], [1.0, 0.0, 1.0])
    np.testing.assert_allclose(sums["sum_se"], [1.5, 1.0, 1.0])
    np.testing.assert_allclose(sums["sum_se2"], [2.25, 2.0, 1.0])


class OutcomeEcho(eqx.Module):
    """`Echo` with outcome heads: its input's next 3 entries are the logits of a win, a draw and
    a loss, and the 3 after those its score head's logits over `score_bins`."""

    scale: jax.Array
    score_bins: tuple[float, ...] = eqx.field(static=True)

    def __init__(self):
        self.scale = jnp.ones(())
        self.score_bins = (-2.0, 0.0, 2.0)

    def __call__(self, x, state, train_outputs=False):
        x = x * self.scale
        logits, value = x[:3], x[3:4]
        if not train_outputs:
            return (logits, value), state
        return (logits, value, {"wdl": x[4:7], "score": x[7:10]}), state


def test_the_validator_calibrates_outcome_heads_on_the_exact_positions():
    rng = np.random.default_rng(3)
    n = 8
    legal = np.ones((n, 3), bool)
    # each position's best action: a win by 2, a draw or a loss by 2
    best = np.array([2, 0, -2, 2, 2, 0, -2, -2], np.float32)
    scores = np.stack([best, best - 2, best - 4], -1)
    observations = rng.normal(size=(n, 10)).astype(np.float32)
    exact = np.array([True] * 6 + [False] * 2)
    groups = {"odd": np.arange(n) % 2 == 1}
    positions = ScoredPositions(observations, legal, scores, groups, exact=exact)
    net, state = eqx.nn.make_with_state(OutcomeEcho)()
    validator = ScoredPositionsValidator(
        positions, net, batch_size=4, score_thresholds=(0.0, 2.0)
    )

    metrics = validator((eqx.filter(net, eqx.is_inexact_array), state))

    on = exact
    want = wdl_calibration(
        jax.nn.softmax(observations[on, 4:7]),
        jnp.asarray(best[on]),
        jnp.ones(int(on.sum())),
    )
    for name, value in want.items():
        np.testing.assert_allclose(metrics[f"engine_exact_{name}"], value, rtol=1e-5)
    odd = exact & groups["odd"]
    want_odd = score_cdf_calibration(
        jnp.asarray(observations[odd, 7:10]),
        (-2.0, 0.0, 2.0),
        jnp.asarray(best[odd]),
        jnp.ones(int(odd.sum())),
        (0.0, 2.0),
    )
    for name, value in want_odd.items():
        np.testing.assert_allclose(
            metrics[f"engine_exact_{name}_odd"], value, rtol=1e-5
        )
    # a group without exact positions has none
    inexact = ScoredPositions(
        observations,
        legal,
        scores,
        {"odd": np.arange(n) % 2 == 1, "late": ~exact},
        exact=exact,
    )
    late = ScoredPositionsValidator(inexact, net)(
        (eqx.filter(net, eqx.is_inexact_array), state)
    )
    assert "engine_exact_wdl_ece_odd" in late
    assert not any(k.startswith("engine_exact") and k.endswith("_late") for k in late)
    # score head also reports margin_value_mse and margin_value_sign across all groups
    probs = jax.nn.softmax(jnp.asarray(observations[:, 7:10]), axis=-1)
    expected_margin = jnp.sum(probs * jnp.array([-2.0, 0.0, 2.0]), axis=-1)
    margin_value = jnp.tanh(expected_margin / 6.5)
    z = jnp.sign(jnp.asarray(best))
    np.testing.assert_allclose(
        metrics["engine_margin_value_mse"],
        jnp.mean((margin_value - z) ** 2),
        rtol=1e-5,
    )
    decided = z != 0
    np.testing.assert_allclose(
        metrics["engine_margin_value_sign"],
        jnp.mean((jnp.sign(expected_margin) == z)[decided]),
        rtol=1e-5,
    )
    odd_mask = groups["odd"]
    np.testing.assert_allclose(
        metrics["engine_margin_value_mse_odd"],
        jnp.mean((margin_value[odd_mask] - z[odd_mask]) ** 2),
        rtol=1e-5,
    )
    # a network without outcome heads has none
    echo, echo_state = eqx.nn.make_with_state(Echo)()
    plain = ScoredPositionsValidator(positions, echo)(
        (eqx.filter(echo, eqx.is_inexact_array), echo_state)
    )
    assert not any("exact" in name for name in plain)
    assert not any("margin_value" in name for name in plain)


def test_the_validator_measures_a_score_heads_expected_margin_on_every_position():
    rng = np.random.default_rng(4)
    n = 6
    legal = np.ones((n, 3), bool)
    best = np.array([2, 0, -2, 2, -2, 0], np.float32)
    scores = np.stack([best, best - 2, best - 4], -1)
    observations = rng.normal(size=(n, 10)).astype(np.float32)
    groups = {"odd": np.arange(n) % 2 == 1}
    # no exact positions: the margin is measured against every position's best all the same
    positions = ScoredPositions(observations, legal, scores, groups)
    net, state = eqx.nn.make_with_state(OutcomeEcho)()

    metrics = ScoredPositionsValidator(positions, net, batch_size=4)(
        (eqx.filter(net, eqx.is_inexact_array), state)
    )

    margin = np.asarray(jax.nn.softmax(observations[:, 7:10])) @ np.array([-2.0, 0, 2])
    error = np.abs(margin - best)
    np.testing.assert_allclose(metrics["engine_margin_mae"], error.mean(), rtol=1e-5)
    np.testing.assert_allclose(
        metrics["engine_margin_mae_odd"], error[groups["odd"]].mean(), rtol=1e-5
    )
    want_r = np.corrcoef(margin, best)[0, 1]
    want_slope = np.cov(margin, best, bias=True)[0, 1] / np.var(best)
    np.testing.assert_allclose(metrics["engine_margin_r"], want_r, rtol=1e-5)
    np.testing.assert_allclose(metrics["engine_margin_slope"], want_slope, rtol=1e-5)
    # a network without a score head has none
    echo, echo_state = eqx.nn.make_with_state(Echo)()
    plain = ScoredPositionsValidator(positions, echo)(
        (eqx.filter(echo, eqx.is_inexact_array), echo_state)
    )
    assert not any("margin" in name for name in plain)


def test_validator_computes_1ply_child_margin_metrics_with_sign_flip():
    # Two parent positions (3 actions each); position 0 has 3 legal actions, position 1 has 2.
    # OutcomeEcho reads observations[:, 7:10] as score logits over bins [-2, 0, 2].
    legal = np.array([[True, True, True], [True, True, False]], bool)
    scores = np.array([[4.0, 0.0, -4.0], [2.0, -2.0, -999.0]], np.float32)
    groups = {"g1": np.array([False, True])}
    root_obs = np.zeros((2, 10), np.float32)
    positions = ScoredPositions(root_obs, legal, scores, groups)

    c_obs = np.zeros((5, 10), np.float32)
    c_obs[0, 7:10] = [
        10.0,
        0.0,
        0.0,
    ]  # child ~ -2 -> with sign=-1 => +2 (best for pos 0)
    c_obs[1, 7:10] = [0.0, 10.0, 0.0]  # child ~  0 -> with sign=-1 =>  0
    c_obs[2, 7:10] = [0.0, 0.0, 10.0]  # child ~ +2 -> with sign=-1 => -2
    # For pos 1, make the worse move (act 1) look better to test regret & pair ordering:
    c_obs[3, 7:10] = [10.0, 0.0, 0.0]  # child ~ -2 -> with sign=+1 => -2
    c_obs[4, 7:10] = [0.0, 0.0, 10.0]  # child ~ +2 -> with sign=+1 => +2
    sign = np.array([-1.0, -1.0, -1.0, 1.0, 1.0], np.float32)
    pos_index = np.array([0, 0, 0, 1, 1], np.int32)
    act_index = np.array([0, 1, 2, 0, 1], np.int32)
    child_pos = ChildPositions(c_obs, pos_index, act_index, sign, legal, scores, groups)

    net, state = eqx.nn.make_with_state(OutcomeEcho)()
    metrics = ScoredPositionsValidator(
        positions, net, batch_size=2, child_positions=child_pos
    )((eqx.filter(net, eqx.is_inexact_array), state))

    np.testing.assert_allclose(metrics["engine_v1_top1"], 0.5, atol=1e-4)
    np.testing.assert_allclose(metrics["engine_v1_regret"], 2.0, atol=1e-4)
    np.testing.assert_allclose(metrics["engine_v1_pair"], 3.0 / 4.0, atol=1e-4)
    np.testing.assert_allclose(
        metrics["engine_v1_dmae"], (4.0 / 3.0 + 4.0) / 2.0, atol=1e-3
    )
    np.testing.assert_allclose(metrics["engine_v1_top1_g1"], 0.0, atol=1e-4)
    np.testing.assert_allclose(metrics["engine_v1_regret_g1"], 4.0, atol=1e-4)
    np.testing.assert_allclose(metrics["engine_v1_pair_g1"], 0.0, atol=1e-4)
    np.testing.assert_allclose(metrics["engine_v1_dmae_g1"], 4.0, atol=1e-3)


def test_validator_computes_signed_margin_bucket_mae_and_top1():
    rng = np.random.default_rng(7)
    n = 6
    legal = np.ones((n, 3), bool)
    best = np.array([-18.0, -10.0, 0.0, 2.0, 12.0, 20.0], np.float32)
    # action 0 is always best; action 1 loses 2 discs; action 2 loses 4 discs
    scores = np.stack([best, best - 2, best - 4], -1)
    observations = rng.normal(size=(n, 10)).astype(np.float32)
    # force deterministic policy top-1: pos 0, 2, 4 pick action 0 (hit); pos 1, 3, 5 pick action 1 (miss)
    observations[:, :3] = np.array(
        [
            [5.0, 0.0, -1.0],
            [0.0, 5.0, -1.0],
            [5.0, 0.0, -1.0],
            [0.0, 5.0, -1.0],
            [5.0, 0.0, -1.0],
            [0.0, 5.0, -1.0],
        ],
        np.float32,
    )
    positions = ScoredPositions(observations, legal, scores, {})
    buckets = {
        "loss": (-64, -3),
        "even": (-2, 2),
        "win": (3, 64),
        "empty": (65, 100),
    }
    net, state = eqx.nn.make_with_state(OutcomeEcho)()
    validator = ScoredPositionsValidator(
        positions, net, batch_size=4, margin_buckets=buckets
    )
    metrics = validator((eqx.filter(net, eqx.is_inexact_array), state))

    assert validator.get_config()["margin_buckets"] == ["loss", "even", "win"]
    assert "engine_bucket_top1_empty" not in metrics
    assert "engine_bucket_mae_empty" not in metrics

    margin = np.asarray(jax.nn.softmax(observations[:, 7:10])) @ np.array([-2.0, 0, 2])
    err = np.abs(margin - best)
    np.testing.assert_allclose(metrics["engine_bucket_top1_loss"], 0.5, atol=1e-5)
    np.testing.assert_allclose(metrics["engine_bucket_top1_even"], 0.5, atol=1e-5)
    np.testing.assert_allclose(metrics["engine_bucket_top1_win"], 0.5, atol=1e-5)
    np.testing.assert_allclose(
        metrics["engine_bucket_mae_loss"], err[0:2].mean(), rtol=1e-5
    )
    np.testing.assert_allclose(
        metrics["engine_bucket_mae_even"], err[2:4].mean(), rtol=1e-5
    )
    np.testing.assert_allclose(
        metrics["engine_bucket_mae_win"], err[4:6].mean(), rtol=1e-5
    )

    # network without score head still logs bucket_top1, omits bucket_mae
    echo, echo_state = eqx.nn.make_with_state(Echo)()
    plain = ScoredPositionsValidator(
        positions, echo, batch_size=4, margin_buckets=buckets
    )((eqx.filter(echo, eqx.is_inexact_array), echo_state))
    assert "engine_bucket_top1_even" in plain
    assert not any("bucket_mae" in k for k in plain)
