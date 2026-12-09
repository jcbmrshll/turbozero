import jax
import jax.numpy as jnp
import numpy as np
import pytest

from core.training.calibration import (
    expected_calibration_error,
    outcome_calibration,
    score_cdf_calibration,
    threshold_name,
    wdl_calibration,
)


def test_a_calibrated_predictor_has_no_calibration_error():
    # in each bin, the event happens as often as predicted
    p = jnp.array([0.25] * 4 + [0.75] * 4)
    outcome = jnp.array([1, 0, 0, 0, 1, 1, 1, 0], jnp.float32)
    np.testing.assert_allclose(
        expected_calibration_error(p, outcome, jnp.ones(8)), 0.0, atol=1e-7
    )


def test_the_calibration_error_weighs_each_bin_by_its_share():
    # 3 positions at 0.9 that all happen (off by 0.1), one at 0.1 that happens (off by 0.9)
    p = jnp.array([0.9, 0.9, 0.9, 0.1, 0.5])
    outcome = jnp.array([1, 1, 1, 1, 0], jnp.float32)
    # the last left out
    weights = jnp.array([1, 1, 1, 1, 0], jnp.float32)
    np.testing.assert_allclose(
        expected_calibration_error(p, outcome, weights),
        (3 * 0.1 + 0.9) / 4,
        rtol=1e-6,
    )


def test_wdl_calibration_reads_each_class_against_the_result():
    probs = jnp.array(
        [[0.7, 0.2, 0.1], [0.1, 0.8, 0.1], [0.2, 0.2, 0.6], [0.5, 0.0, 0.5]]
    )
    result = jnp.array([1.0, 0.0, -1.0, 1.0])
    # the last left out
    out = wdl_calibration(probs, result, jnp.array([1, 1, 1, 0]))

    np.testing.assert_allclose(
        out["wdl_loss"], -np.log([0.7, 0.8, 0.6]).mean(), rtol=1e-6
    )
    np.testing.assert_allclose(out["wdl_rate_win"], 1 / 3)
    np.testing.assert_allclose(out["wdl_mean_draw"], (0.2 + 0.8 + 0.2) / 3, rtol=1e-6)
    p_loss, lost = np.array([0.1, 0.1, 0.6]), np.array([0, 0, 1])
    np.testing.assert_allclose(
        out["wdl_logloss_loss"],
        -(lost * np.log(p_loss) + (1 - lost) * np.log(1 - p_loss)).mean(),
        rtol=1e-6,
    )
    # the win's bins: 0.7 that happened (0.3 off), 0.1 and 0.2 that didn't (0.1, 0.2 off)
    np.testing.assert_allclose(out["wdl_ece_win"], (0.3 + 0.1 + 0.2) / 3, rtol=1e-5)
    np.testing.assert_allclose(
        out["wdl_ece"],
        (out["wdl_ece_win"] + out["wdl_ece_draw"] + out["wdl_ece_loss"]) / 3,
        rtol=1e-6,
    )


def test_threshold_names():
    assert [threshold_name(k) for k in (8, -8, 0, 0.5)] == ["8", "m8", "0", "0.5"]


def test_the_score_cdf_is_the_probability_of_the_bins_at_or_above_each_threshold():
    bins = (-2.0, 0.0, 2.0)
    probs = np.array([[0.2, 0.3, 0.5], [0.6, 0.3, 0.1], [0.1, 0.1, 0.8]])
    logits = jnp.log(jnp.asarray(probs))
    # the third's score unknown
    score = jnp.array([2.0, -2.0, jnp.nan])
    out = score_cdf_calibration(logits, bins, score, jnp.ones(3), (0.0, 2.0))

    np.testing.assert_allclose(out["score_cdf_positions"], 2)
    # P(score >= 0) 0.8 and 0.4; it happened for the first only
    np.testing.assert_allclose(out["score_ge0_bias"], (0.8 - 1 + 0.4) / 2, rtol=1e-5)
    np.testing.assert_allclose(out["score_ge2_bias"], (0.5 - 1 + 0.1) / 2, rtol=1e-5)
    np.testing.assert_allclose(
        out["score_ge2_logloss"], -(np.log(0.5) + np.log(0.9)) / 2, rtol=1e-5
    )
    np.testing.assert_allclose(
        out["score_cdf_ece"], (out["score_ge0_ece"] + out["score_ge2_ece"]) / 2
    )


@pytest.mark.parametrize("heads", [(), ("wdl",), ("score",), ("wdl", "score")])
def test_outcome_calibration_scores_the_heads_a_network_has(heads):
    rng = np.random.default_rng(0)
    outputs = {
        name: jnp.asarray(rng.normal(size=(6, 3 if name == "wdl" else 5)))
        for name in heads
    }
    result = jnp.array([1.0, 0.0, -1.0, 1.0, 1.0, -1.0])
    score = jnp.array([2.0, 0.0, -4.0, 4.0, 2.0, -2.0])
    out = jax.jit(
        lambda o: outcome_calibration(
            o, result, score, jnp.ones(6), (-4.0, -2.0, 0.0, 2.0, 4.0), (0.0, 2.0)
        )
    )(outputs)
    assert ("wdl_ece" in out) == ("wdl" in heads)
    assert ("score_cdf_ece" in out) == ("score" in heads)
    assert all(np.isfinite(v) for v in out.values())
