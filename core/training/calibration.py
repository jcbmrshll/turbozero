"""Calibration of a network's outcome distributions: how well the probabilities of a win, a draw and
a loss its "wdl" value head gives (see `core.networks.azresnet.AZResnetConfig.value_head`), and
the probabilities of a final score at least k its score head gives (`score_bins`), match how
often those outcomes happen. A search that reads the value alone doesn't need them calibrated;
a solver that asks "is the score at least k?" and orders its work by the answer's odds does.

Every function takes per-position weights, 0 to leave a position out (padding, another group, an
unknown score), and is compatible with `jax.jit`.
"""

from collections.abc import Sequence

import jax
import jax.numpy as jnp
import numpy as np

WDL = ("win", "draw", "loss")
# reliability bins: equal widths of predicted probability, from 0 to 1
BINS = 10


def expected_calibration_error(
    p: jax.Array, outcome: jax.Array, weights: jax.Array, bins: int = BINS
) -> jax.Array:
    """The expected calibration error of probabilities `p` (N,) of an event against whether it
    happened, `outcome` (N,): positions binned by `p` in `bins` equal widths, the weighted mean
    over bins of |mean p - frequency|, each bin weighted by its share of the positions. 0 for a
    calibrated predictor; a constant prediction of the base rate scores 0 too, so read it beside
    the log loss, which also rewards sharpness."""
    index = jnp.clip((p * bins).astype(jnp.int32), 0, bins - 1)
    w = weights.astype(jnp.float32)
    total = jax.ops.segment_sum(w, index, num_segments=bins)
    predicted = jax.ops.segment_sum(w * p, index, num_segments=bins)
    observed = jax.ops.segment_sum(w * outcome, index, num_segments=bins)
    return jnp.abs(predicted - observed).sum() / jnp.maximum(total.sum(), 1e-12)


def binary_log_loss(p: jax.Array, outcome: jax.Array, weights: jax.Array) -> jax.Array:
    """The weighted mean log loss of probabilities `p` (N,) of an event against whether it
    happened, `outcome` (N,), in nats, `p` clipped away from 0 and 1."""
    p = jnp.clip(p, 1e-7, 1 - 1e-7)
    loss = -(outcome * jnp.log(p) + (1 - outcome) * jnp.log1p(-p))
    w = weights.astype(jnp.float32)
    return (w * loss).sum() / jnp.maximum(w.sum(), 1e-12)


def wdl_calibration(
    probs: jax.Array, result: jax.Array, weights: jax.Array
) -> dict[str, jax.Array]:
    """The calibration of win, draw and loss probabilities `probs` (N, 3) against `result` (N,),
    the result for the player to move (above 0 a win, 0 a draw, below 0 a loss):
    - `wdl_loss`: the 3-way cross-entropy
    - `wdl_logloss_<class>`: each class's own log loss, it against the other two
    - `wdl_ece_<class>`: each class's expected calibration error (see
      `expected_calibration_error`), and `wdl_ece` their mean
    - `wdl_mean_<class>`, `wdl_rate_<class>`: each class's mean probability and frequency, whose
      difference is its bias"""
    probs = probs.astype(jnp.float32)
    outcomes = jnp.stack([result > 0, result == 0, result < 0], -1).astype(jnp.float32)
    w = weights.astype(jnp.float32)
    total = jnp.maximum(w.sum(), 1e-12)
    picked = (probs * outcomes).sum(-1)
    out = {
        "wdl_loss": -(w * jnp.log(jnp.clip(picked, 1e-7, 1.0))).sum() / total,
    }
    eces = []
    for i, name in enumerate(WDL):
        p, y = probs[:, i], outcomes[:, i]
        out[f"wdl_logloss_{name}"] = binary_log_loss(p, y, w)
        eces.append(expected_calibration_error(p, y, w))
        out[f"wdl_ece_{name}"] = eces[-1]
        out[f"wdl_mean_{name}"] = (w * p).sum() / total
        out[f"wdl_rate_{name}"] = (w * y).sum() / total
    out["wdl_ece"] = jnp.mean(jnp.stack(eces))
    return out


def threshold_name(k: float) -> str:
    """A score threshold as metric names write it: 8 -> "8", -8 -> "m8", 0.5 -> "0.5"."""
    text = f"{abs(k):g}"
    return f"m{text}" if k < 0 else text


def score_cdf_calibration(
    logits: jax.Array,
    bins: Sequence[float],
    score: jax.Array,
    weights: jax.Array,
    thresholds: Sequence[float],
) -> dict[str, jax.Array]:
    """The calibration of a score head's (see `AZResnetConfig.score_bins`) probabilities of a
    final score of at least k, for each k of `thresholds`, against the final scores `score` (N,)
    (NaN for unknown, left out). From logits (N, bins) over `bins` (increasing):
    - `score_ge<k>_ece`: P(score >= k)'s expected calibration error, and `score_cdf_ece` their
      mean
    - `score_ge<k>_bias`: its mean predicted probability less the frequency
    - `score_ge<k>_logloss`: its log loss
    and `score_cdf_positions`, the positions scored. With k the smallest win (e.g. Othello's
    margin 2) P(score >= k) is the head's own probability of a win; with k 0, of a win or a
    draw."""
    known = ~jnp.isnan(score)
    w = jnp.where(known, weights.astype(jnp.float32), 0.0)
    total = jnp.maximum(w.sum(), 1e-12)
    probs = jax.nn.softmax(logits.astype(jnp.float32), axis=-1)
    values = np.asarray(bins, np.float32)
    out: dict[str, jax.Array] = {"score_cdf_positions": w.sum()}
    eces = []
    for k in thresholds:
        p = probs[:, values >= k].sum(-1)
        y = jnp.where(known, score >= k, False).astype(jnp.float32)
        name = f"score_ge{threshold_name(k)}"
        eces.append(expected_calibration_error(p, y, w))
        out[f"{name}_ece"] = eces[-1]
        out[f"{name}_bias"] = (w * (p - y)).sum() / total
        out[f"{name}_logloss"] = binary_log_loss(p, y, w)
    if eces:
        out["score_cdf_ece"] = jnp.mean(jnp.stack(eces))
    return out


def outcome_calibration(
    outputs: dict[str, jax.Array],
    result: jax.Array,
    score: jax.Array | None,
    weights: jax.Array,
    score_bins: Sequence[float] | None,
    thresholds: Sequence[float],
) -> dict[str, jax.Array]:
    """The calibration metrics of whichever outcome heads a network has, from its training
    outputs (see `AZResnet.__call__`'s `train_outputs`), batched: `wdl_calibration`'s with a
    "wdl" head, against `result`; `score_cdf_calibration`'s with a score head, against `score`
    (left out without scores). Empty for a network with neither."""
    out = {}
    if "wdl" in outputs:
        probs = jax.nn.softmax(outputs["wdl"].astype(jnp.float32), axis=-1)
        out.update(wdl_calibration(probs, result, weights))
    if "score" in outputs and score is not None and score_bins is not None:
        out.update(
            score_cdf_calibration(
                outputs["score"], score_bins, score, weights, thresholds
            )
        )
    return out
