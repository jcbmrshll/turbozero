"""Tests for examples/othello/s8r14_probe.py."""

import numpy as np
import pytest
from example_modules import load_example

(probe,) = load_example("othello", "s8r14_probe")


def test_eval_bucket():
    assert probe.eval_bucket(0) == "even"
    assert probe.eval_bucket(2.0) == "even"
    assert probe.eval_bucket(4.0) == "moderate"
    assert probe.eval_bucket(8.0) == "moderate"
    assert probe.eval_bucket(10.0) == "lopsided"
    assert probe.eval_bucket(24.0) == "lopsided"


def test_central_box4():
    # Standard 4 center discs are inside c3..f6
    b = probe.Board()
    assert probe.is_in_central_box4(b.discs[0], b.discs[1])
    # Corner a1 (bit 0) is outside
    assert not probe.is_in_central_box4(b.discs[0] | 1, b.discs[1])


def test_canonical_key_invariance():
    b = probe.Board()
    b.play(probe.action("f5"))
    b.play(probe.action("d6"))
    me, opp = b.discs[0], b.discs[1]
    k0 = probe.canonical_key(me, opp)

    # Rotate 90 degrees clockwise: (r, c) -> (c, 7 - r)
    def rot90(bb: int) -> int:
        out = 0
        for i in range(64):
            if bb >> i & 1:
                r, c = i // 8, i % 8
                out |= 1 << (c * 8 + (7 - r))
        return out

    assert probe.canonical_key(rot90(me), rot90(opp)) == k0
    assert probe.canonical_key(rot90(rot90(me)), rot90(rot90(opp))) == k0


def test_post_strat_weights_recover_natural_mean():
    buckets = ["even", "even", "even", "lopsided"]
    mask = np.array([True, True, True, True])
    # Natural distribution is 25% even, 75% lopsided (opposite of sample)
    w = probe.post_strat_weights(buckets, mask, {"even": 0.25, "lopsided": 0.75})
    vals = np.array([1.0, 1.0, 1.0, 5.0])
    weighted_mean = float((w * vals).sum() / w.sum())
    assert weighted_mean == pytest.approx(0.25 * 1.0 + 0.75 * 5.0)


def test_clustered_mean_se_matches_independent_when_distinct():
    vals = np.array([1.0, 2.0, 3.0, 4.0])
    clusters = np.array([0, 1, 2, 3])
    mu, se = probe.clustered_mean_se(vals, clusters)
    assert mu == pytest.approx(2.5)
    # sqrt(sum((x - mu)^2)) / n = sqrt(5) / 4
    assert se == pytest.approx(np.sqrt(5.0) / 4.0)


def test_linear_slope_intercept():
    x = np.array([-10.0, -4.0, 0.0, 4.0, 10.0])
    y = 0.6 * x + 0.5
    slope, intercept = probe.linear_slope_intercept(x, y)
    assert slope == pytest.approx(0.6)
    assert intercept == pytest.approx(0.5)


def test_summarize_fp32_slice_perfect_predictions():
    legal = np.zeros((2, 65), bool)
    legal[0, [0, 1]] = True
    legal[1, [2, 3]] = True
    scores = np.full((2, 65), -999.0)
    scores[0, 0], scores[0, 1] = 10.0, 4.0
    scores[1, 2], scores[1, 3] = -6.0, -12.0
    logits = np.zeros((2, 65))
    logits[0, 0], logits[0, 1] = 20.0, 0.0
    logits[1, 2], logits[1, 3] = 20.0, 0.0
    val = np.array([1.0, -1.0])
    margin = np.array([10.0, -6.0])
    res = probe.summarize_fp32_slice(
        logits, val, margin, legal, scores, np.array([0, 1])
    )
    assert res["top1"] == pytest.approx(1.0)
    assert res["regret"] == pytest.approx(0.0)
    assert res["exp_regret"] == pytest.approx(0.0, abs=1e-6)
    assert res["margin_mae"] == pytest.approx(0.0)
    assert res["margin_slope"] == pytest.approx(1.0)
    assert res["value_mse"] == pytest.approx(0.0)
    assert res["value_sign"] == pytest.approx(1.0)
