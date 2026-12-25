from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax.typing import ArrayLike

from core.common import two_player_game
from core.evaluators.evaluator import Evaluator
from core.evaluators.mcts.mcts import MARGIN_VALUE_SCALE
from core.networks.utils import apply_nn, apply_nn_with_outputs
from core.training.calibration import outcome_calibration
from core.training.selfplay_data import floored_kl
from core.types import EnvInitFn, EnvStepFn, StepMetadata

# what `scored_position_metrics` reports, for all positions and for each group
METRICS = ("top1", "regret", "exp_regret", "value_mse", "value_sign", "result_change")
# additional per-group value metrics from a score head's expected margin, when present
SCORE_HEAD_METRICS = ("margin_value_mse", "margin_value_sign")
# per-group 1-ply child-value metrics from a score head, when pre-stepped children are given
CHILD_MARGIN_METRICS = ("v1_dmae", "v1_pair", "v1_regret", "v1_top1")
# which way each of them is better: +1 higher, -1 lower. A comparison of two of a metric's
# values is logged as a gain, (a - b) times this, so it's positive where a is better whatever
# the metric
BETTER = {
    "top1": 1,
    "regret": -1,
    "exp_regret": -1,
    "value_mse": -1,
    "value_sign": 1,
    "result_change": -1,
    "margin_value_mse": -1,
    "margin_value_sign": 1,
    "margin_r": 1,
    "v1_dmae": -1,
    "v1_pair": 1,
    "v1_regret": -1,
    "v1_top1": 1,
}
assert set(BETTER) == (
    set(METRICS) | set(SCORE_HEAD_METRICS) | set(CHILD_MARGIN_METRICS) | {"margin_r"}
)


@dataclass(frozen=True)
class ScoredPositions:
    """Fixed positions with a strong engine's score for every legal action, to measure a network
    against (see `ScoredPositionsValidator`).

    Attributes:
        observations: (N, ...) the positions, as the network takes them
        legal: (N, A) bool, which actions are legal
        scores: (N, A) each legal action's score from the engine for the player to move, higher
            better, e.g. the final margin it expects after the action; ignored where illegal
        groups: subsets to report metrics for besides all positions, by name: (N,) bool each
        clusters: (optional) (N,) int, positions too alike to count as independent samples
            (e.g. those of one game) share an id, and a standard error resamples them together
            (see `clustered_means`); a negative id, or None for every position, puts a position
            in a cluster of its own
        exact: (optional) (N,) bool, whether a position's scores are exact (a solve to the
            game's end): its best is then the final score under perfect play, which a
            network's outcome heads are calibrated against (see `ScoredPositionsValidator`)
    """

    observations: np.ndarray
    legal: np.ndarray
    scores: np.ndarray
    groups: dict[str, np.ndarray]
    clusters: np.ndarray | None = None
    exact: np.ndarray | None = None

    def subset(self, keep: np.ndarray) -> "ScoredPositions":
        """The positions `keep` (an index or a bool mask) selects."""
        return ScoredPositions(
            observations=self.observations[keep],
            legal=self.legal[keep],
            scores=self.scores[keep],
            groups={name: group[keep] for name, group in self.groups.items()},
            clusters=None if self.clusters is None else self.clusters[keep],
            exact=None if self.exact is None else self.exact[keep],
        )


@dataclass(frozen=True)
class ChildPositions:
    """Pre-stepped 1-ply legal child positions of a subset of `ScoredPositions`, so
    `ScoredPositionsValidator` can measure how accurately a score head compares sibling moves
    of the same position without stepping the environment every epoch.

    Attributes:
        observations: (M, ...) child observations as the network takes them
        pos_index: (M,) int32, parent index in 0..K-1
        act_index: (M,) int32, action index in 0..A-1
        sign: (M,) float32, +1 if the same player is to move after the action, -1 if the
            mover flipped (maps child margin back to the parent mover's perspective)
        legal: (K, A) bool, legal actions of the K parent positions
        scores: (K, A) float32, engine scores of each legal action of the K parent positions
        groups: subsets to report metrics for besides all K positions, by name: (K,) bool each
    """

    observations: np.ndarray
    pos_index: np.ndarray
    act_index: np.ndarray
    sign: np.ndarray
    legal: np.ndarray
    scores: np.ndarray
    groups: dict[str, np.ndarray]


def cluster_index(clusters: np.ndarray | None, n: int) -> np.ndarray:
    """(n,) int32 each of `n` positions' cluster (see `ScoredPositions.clusters`) as 0..C-1,
    C the number of clusters: positions sharing an id >= 0 together, every other alone."""
    if clusters is None:
        return np.arange(n, dtype=np.int32)
    clusters = np.asarray(clusters)
    known = clusters >= 0
    index = np.empty(n, np.int32)
    _, index[known] = np.unique(clusters[known], return_inverse=True)
    start = index[known].max() + 1 if known.any() else 0
    index[~known] = start + np.arange((~known).sum())
    return index


def clustered_means(
    values: ArrayLike,
    weights: ArrayLike,
    groups: ArrayLike,
    clusters: ArrayLike,
    num_clusters: int,
) -> tuple[jax.Array, jax.Array]:
    """Each group's weighted mean of each column of `values`, and its standard error with the
    positions of a cluster resampled together: sqrt(sum over clusters c of (sum over c's
    positions of w (x - mean))^2) / sum of w. Positions of one cluster that move together widen
    it, which an independent-samples error would miss. With `values` a per-position difference
    (e.g. one search budget's metric minus another's on the same positions), the error of a
    paired comparison; flipping its sign leaves the error as it is.

    Args:
        values: (N, M) per-position values
        weights: (N, M) each value's weight (0 leaves it out)
        groups: (G, N) bool, which positions each group has
        clusters: (N,) int, each position's cluster, 0..num_clusters-1 (see `cluster_index`)
        num_clusters: how many clusters there are

    Returns:
        (means, standard errors), each (G, M); 0 for an empty group
    """
    values = jnp.asarray(values, jnp.float32)
    w = jnp.asarray(groups, jnp.float32)[:, :, None] * jnp.asarray(weights, jnp.float32)
    total = jnp.maximum(w.sum(1), 1e-9)
    means = (w * values).sum(1) / total
    deviations = w * (values - means[:, None])
    sums = jax.ops.segment_sum(
        jnp.moveaxis(deviations, 1, 0), jnp.asarray(clusters), num_clusters
    )
    return means, jnp.sqrt((sums**2).sum(0)) / total


def scored_position_columns(
    logits: ArrayLike,
    value: ArrayLike,
    legal: ArrayLike,
    scores: ArrayLike,
    prior_temperature: float = 1.0,
) -> tuple[jax.Array, jax.Array]:
    """`scored_position_metrics` position by position: (values, weights), each (N, len(METRICS)),
    each metric's value on each position and whether it counts there (`value_sign` counts only
    where the engine doesn't call a draw)."""
    logits, value, legal = jnp.asarray(logits), jnp.asarray(value), jnp.asarray(legal)
    scores = jnp.asarray(scores, dtype=jnp.float32)
    best = jnp.max(jnp.where(legal, scores, -jnp.inf), axis=1)
    # what each action gives up against the best
    loss = jnp.where(legal, best[:, None] - scores, 0.0)
    logits = jnp.where(legal, logits.astype(jnp.float32), -jnp.inf)
    top = jnp.argmax(logits, axis=1)
    regret = jnp.take_along_axis(loss, top[:, None], axis=1)[:, 0]
    exp_regret = jnp.sum(jax.nn.softmax(logits, axis=1) * loss, axis=1)
    z = jnp.sign(best)
    decided = z != 0
    worsens = legal & (jnp.sign(scores) < z[:, None])
    prior = jax.nn.softmax(logits / prior_temperature, axis=1)
    result_change = jnp.sum(jnp.where(worsens, prior, 0.0), axis=1)
    values = jnp.stack(
        [
            (regret == 0).astype(jnp.float32),
            regret,
            exp_regret,
            (value - z) ** 2,
            (jnp.sign(value) == z).astype(jnp.float32),
            result_change,
        ],
        axis=1,
    )
    ones = jnp.ones_like(regret)
    weights = jnp.stack([ones] * 4 + [decided.astype(jnp.float32), ones], axis=1)
    return values, weights


def best_action_sums(
    legal: ArrayLike, scores: ArrayLike, top1: ArrayLike, sq_err: ArrayLike
) -> dict[str, np.ndarray]:
    """Sums over the positions whose best action (the engine's) is each action, of how a
    network did on them: what `core/monitoring/views/best_square.js` shades a board with. A
    position whose best actions tie counts 1/k to each of its k.

    Args:
        legal: (N, A) bool, legal actions
        scores: (N, A) the engine's scores, higher better (ignored where illegal)
        top1: (N,) whether the network's first choice is one of the best (`top1` of
            `scored_position_columns`)
        sq_err: (N,) its value's squared error, (v - z)^2 (`value_mse` there)

    Returns:
        (A,) each, by action: `n` positions, `top1` of them, `sum_se` and `sum_se2`, the sums
        of the squared error and of its square
    """
    legal = np.asarray(legal, bool)
    scores = np.where(legal, np.asarray(scores, np.float64), -np.inf)
    best = scores == scores.max(1, keepdims=True)
    share = best / np.maximum(best.sum(1, keepdims=True), 1)
    sq_err = np.asarray(sq_err, np.float64)
    return {
        "n": share.sum(0),
        "top1": np.asarray(top1, np.float64) @ share,
        "sum_se": sq_err @ share,
        "sum_se2": sq_err**2 @ share,
    }


def scored_position_metrics(
    logits: ArrayLike,
    value: ArrayLike,
    legal: ArrayLike,
    scores: ArrayLike,
    groups: ArrayLike,
    prior_temperature: float = 1.0,
) -> jax.Array:
    """How a network's raw outputs (no search) measure up to an engine's scores of positions'
    actions, for each of several groups of the positions:
    - `top1`: how often its most likely action is one of the engine's best
    - `regret`: how much score its most likely action gives up against the engine's best (mean)
    - `exp_regret`: the same, expected under its policy: smoother, so less noisy
    - `value_mse`: (value - z)^2, z the sign of the engine's best score (its predicted outcome)
    - `value_sign`: how often its value has z's sign, over positions where z isn't 0
    - `result_change`: the probability that its prior picks an action that worsens the outcome
      the engine predicts (an action whose score has a lower sign than the best's: a win to a
      draw or a loss, or a draw to a loss), the prior being softmax(logits / prior_temperature).
      Unlike regret, it doesn't count score given up by actions that keep the outcome, which a
      network trained on outcomes has no reason to avoid

    Args:
        logits: (N, A) policy logits
        value: (N,) values
        legal: (N, A) bool, legal actions
        scores: (N, A) the engine's scores, higher better (ignored where illegal)
        groups: (G, N) bool, which positions each group has
        prior_temperature: the temperature of the prior `result_change` samples from, e.g. the
            one a search flattens the policy with

    Returns:
        jax.Array: (G, len(METRICS)), each group's metrics, in the order of `METRICS`
    """
    values, weights = scored_position_columns(
        logits, value, legal, scores, prior_temperature
    )
    w = jnp.asarray(groups, jnp.float32)[:, :, None] * weights
    return (w * values).sum(1) / jnp.maximum(w.sum(1), 1)


def score_head_value_metrics(
    score_logits: ArrayLike,
    score_bins: Sequence[float],
    best: ArrayLike,
    groups: ArrayLike,
) -> jax.Array:
    """How a score head's expected disc advantage measures up to the engine's predicted outcome
    `z = sign(best)`, for each group of `groups`:
    - `margin_value_mse`: `(tanh(E[margin] / MARGIN_VALUE_SCALE) - z)^2`, using the same
      margin-to-value scale (`MARGIN_VALUE_SCALE = 6.5`) as margin MCTS `get_value`
    - `margin_value_sign`: how often `E[margin]` has `z`'s sign, over positions where `z != 0`

    Returns:
        jax.Array: (G, len(SCORE_HEAD_METRICS)), in the order of `SCORE_HEAD_METRICS`
    """
    probs = jax.nn.softmax(jnp.asarray(score_logits, jnp.float32), axis=-1)
    bins = jnp.asarray(score_bins, jnp.float32)
    expected_margin = jnp.sum(probs * bins, axis=-1)
    margin_value = jnp.tanh(expected_margin / MARGIN_VALUE_SCALE)
    z = jnp.sign(jnp.asarray(best, jnp.float32))
    values = jnp.stack(
        [
            (margin_value - z) ** 2,
            (jnp.sign(expected_margin) == z).astype(jnp.float32),
        ],
        axis=1,
    )
    weights = jnp.stack(
        [jnp.ones_like(z), (z != 0).astype(jnp.float32)],
        axis=1,
    )
    w = jnp.asarray(groups, jnp.float32)[:, :, None] * weights
    return (w * values).sum(1) / jnp.maximum(w.sum(1), 1)


def margin_correlation_and_slope(
    margin: ArrayLike,
    best: ArrayLike,
    groups: ArrayLike,
) -> tuple[jax.Array, jax.Array]:
    """Per-group Pearson correlation `r` and regression slope `cov(margin, best) / var(best)`
    between predicted expected margin and the engine's best score. Catches conservative
    amplitude shrinkage (slope < 1) and cross-position ranking loss (`r` dropping) that raw
    `margin_mae` hides.

    Returns:
        (r, slope), each (G,) float32; 0 where variance is degenerate.
    """
    margin = jnp.asarray(margin, jnp.float32)
    best = jnp.asarray(best, jnp.float32)
    w = jnp.asarray(groups, jnp.float32)
    n = jnp.maximum(w.sum(1), 1.0)
    mean_p = (w * margin[None, :]).sum(1) / n
    mean_t = (w * best[None, :]).sum(1) / n
    dp = (margin[None, :] - mean_p[:, None]) * w
    dt = (best[None, :] - mean_t[:, None]) * w
    cov = (dp * dt).sum(1) / n
    var_p = (dp * dp).sum(1) / n
    var_t = (dt * dt).sum(1) / n
    denom_r = jnp.sqrt(jnp.maximum(var_p * var_t, 1e-12))
    r = jnp.where(var_p * var_t > 1e-12, cov / denom_r, 0.0)
    slope = jnp.where(var_t > 1e-12, cov / jnp.maximum(var_t, 1e-12), 0.0)
    return r, slope


def child_margin_metrics(
    child_margin: ArrayLike,
    pos_index: ArrayLike,
    act_index: ArrayLike,
    legal: ArrayLike,
    scores: ArrayLike,
    groups: ArrayLike,
) -> jax.Array:
    """How accurately a score head compares legal sibling moves of the same position (1-ply
    lookahead, no search), for each group of `groups`:
    - `v1_dmae`: within-position mean-centered child margin delta MAE,
      `mean_a |(pred_a - mean(pred)) - (score_a - mean(score))|` over legal actions `a`.
      Immune to global offset shifts and directly tests off-manifold sibling pricing.
    - `v1_pair`: pairwise concordance over all legal sibling pairs `(j, k)` with
      `score_j > score_k`, fraction where `pred_j > pred_k` (pair-weighted per group).
    - `v1_regret`: score given up against the engine's best by `argmax_a pred_a`.
    - `v1_top1`: how often `argmax_a pred_a` is one of the engine's best moves.

    Returns:
        jax.Array: (G, len(CHILD_MARGIN_METRICS)), in the order of `CHILD_MARGIN_METRICS`.
    """
    legal = jnp.asarray(legal, jnp.bool_)
    scores = jnp.asarray(scores, jnp.float32)
    k, a = legal.shape
    pred = (
        jnp.full((k, a), -jnp.inf, jnp.float32)
        .at[jnp.asarray(pos_index, jnp.int32), jnp.asarray(act_index, jnp.int32)]
        .set(jnp.asarray(child_margin, jnp.float32))
    )
    legal_f = legal.astype(jnp.float32)
    n_legal = jnp.maximum(legal_f.sum(axis=1), 1.0)

    best = jnp.max(jnp.where(legal, scores, -jnp.inf), axis=1)
    loss = jnp.where(legal, best[:, None] - scores, 0.0)
    v1_act = jnp.argmax(jnp.where(legal, pred, -jnp.inf), axis=1)
    v1_regret = jnp.take_along_axis(loss, v1_act[:, None], axis=1)[:, 0]
    v1_top1 = (v1_regret == 0).astype(jnp.float32)

    pred_zero = jnp.where(legal, pred, 0.0)
    true_zero = jnp.where(legal, scores, 0.0)
    pred_mean = pred_zero.sum(axis=1, keepdims=True) / n_legal[:, None]
    true_mean = true_zero.sum(axis=1, keepdims=True) / n_legal[:, None]
    v1_dmae = (
        jnp.where(
            legal, jnp.abs((pred_zero - pred_mean) - (true_zero - true_mean)), 0.0
        ).sum(axis=1)
        / n_legal
    )

    def pair_counts(inputs):
        leg, sc, pr = inputs
        valid = leg[:, None] & leg[None, :]
        gt = valid & (sc[:, None] > sc[None, :])
        ok = gt & (pr[:, None] > pr[None, :])
        return ok.sum().astype(jnp.float32), gt.sum().astype(jnp.float32)

    pair_ok, pair_tot = jax.lax.map(pair_counts, (legal, scores, pred_zero))

    w = jnp.asarray(groups, jnp.float32)
    w_sum = jnp.maximum(w.sum(1), 1.0)
    dmae_g = (w * v1_dmae[None, :]).sum(1) / w_sum
    pair_g = (w * pair_ok[None, :]).sum(1) / jnp.maximum(
        (w * pair_tot[None, :]).sum(1), 1.0
    )
    regret_g = (w * v1_regret[None, :]).sum(1) / w_sum
    top1_g = (w * v1_top1[None, :]).sum(1) / w_sum
    return jnp.stack([dmae_g, pair_g, regret_g, top1_g], axis=1)


class ScoredPositionsValidator:
    """Scores a network against an engine on fixed positions (see `ScoredPositions` and
    `scored_position_metrics`): one forward pass over them, no games, so it's cheap enough to
    run every epoch. A `Trainer` validator: called with the weights, it returns
    `<name>_<metric>` for all positions and `<name>_<metric>_<group>` for each group.

    A network with outcome heads (a "wdl" value head, a score head) is also scored on how well
    calibrated they are on the positions whose scores are exact (see
    `core.training.calibration.outcome_calibration`), against the result and the final score
    of perfect play from each, the best action's score: `<name>_exact_<metric>`, and
    `<name>_exact_<metric>_<group>` for each group with exact positions.

    A network with a score head is also scored on its expected final score, the mean of the
    head's distribution over `score_bins`, against the engine's best action's score, on every
    position: `<name>_margin_mae` (its mean absolute error, in the score's units, e.g. discs),
    and `<name>_margin_mae_<group>` for each group."""

    def __init__(
        self,
        positions: ScoredPositions,
        nn: eqx.Module,
        batch_size: int = 1024,
        name: str = "engine",
        config: dict | None = None,
        prior_temperature: float = 1.0,
        score_thresholds: Sequence[float] = (),
        child_positions: ChildPositions | None = None,
        margin_buckets: Mapping[str, tuple[float, float]] | None = None,
    ):
        """
        Args:
            positions: the positions and the engine's scores
            nn: the network (an equinox module, see core.networks.utils.apply_nn); only its
                structure is used, the weights it's scored with are passed in each call. They
                may come from a copy of it that differs only in static settings, e.g. one
                computing in bfloat16 where `nn` computes in float32: they're put in `nn`'s
                structure, leaf for leaf
            batch_size: positions per forward pass
            name: prefixes the metrics
            config: (optional) recorded with the validator's configuration, e.g. where the
                positions came from
            prior_temperature: the temperature of the prior `result_change` is measured under
                (see `scored_position_metrics`): the one the play search flattens the policy
                with, so that it measures the prior the search starts from
            score_thresholds: the k of a score head's P(score >= k) calibration (see
                `core.training.calibration.score_cdf_calibration`)
        """
        self.name = name
        n = len(positions.legal)
        # padded to whole batches; the padding belongs to no group
        padded = -(-n // batch_size) * batch_size

        def pad(x: np.ndarray) -> jax.Array:
            return jnp.asarray(
                np.concatenate([x, np.repeat(x[:1], padded - n, axis=0)])
            )

        self.observations = pad(positions.observations)
        self.legal = pad(positions.legal)
        self.scores = pad(positions.scores)
        self.group_names = ["all", *positions.groups]
        groups = np.stack([np.ones(n, bool), *positions.groups.values()])
        self.groups = jnp.asarray(
            np.concatenate([groups, np.zeros((len(groups), padded - n), bool)], axis=1)
        )
        self.num_positions = n
        self.batch_size = batch_size
        self.extra_config = config or {}
        exact = np.zeros(n, bool) if positions.exact is None else positions.exact
        # the groups with exact positions to calibrate on; the others report nothing
        calibrated = [
            (g, name)
            for g, name in enumerate(self.group_names)
            if (exact & groups[g]).any()
        ]
        self.exact = jnp.asarray(np.concatenate([exact, np.zeros(padded - n, bool)]))
        # the final score of perfect play from each position: its best action's
        best_raw = np.where(positions.legal, positions.scores, -np.inf).max(-1)
        self.best = jnp.concatenate(
            [jnp.asarray(best_raw, jnp.float32), jnp.zeros(padded - n, jnp.float32)]
        )
        bucket_names: list[str] = []
        bucket_rows: list[np.ndarray] = []
        if margin_buckets:
            for b_name, (lo, hi) in margin_buckets.items():
                mask = (best_raw >= lo) & (best_raw <= hi)
                if mask.any():
                    bucket_names.append(b_name)
                    bucket_rows.append(
                        np.concatenate([mask, np.zeros(padded - n, bool)])
                    )
        self.bucket_names = bucket_names
        self.bucket_masks = jnp.asarray(np.stack(bucket_rows)) if bucket_rows else None
        self.score_thresholds = tuple(score_thresholds)
        score_bins = getattr(nn, "score_bins", None)
        self.has_value_head = getattr(nn, "value_head", None) != "none"
        self.prior_temperature = prior_temperature
        static = eqx.filter(nn, eqx.is_inexact_array, inverse=True)
        structure = jax.tree.structure(eqx.filter(nn, eqx.is_inexact_array))

        @jax.jit
        def evaluate(
            params, observations, legal, scores, groups, exact, best, bucket_masks
        ):
            nn_params, nn_state = params
            nn_params = jax.tree.unflatten(structure, jax.tree.leaves(nn_params))
            net = eqx.nn.inference_mode(eqx.combine(nn_params, static))
            batches = observations.reshape(-1, batch_size, *observations.shape[1:])
            logits, value, outputs = jax.lax.map(
                lambda x: apply_nn_with_outputs(net, nn_state, x)[0], batches
            )
            logits = logits.reshape(-1, logits.shape[-1])
            value = value.reshape(-1)
            outputs = {k: v.reshape(-1, v.shape[-1]) for k, v in outputs.items()}
            calibration = {
                group: outcome_calibration(
                    outputs,
                    best,
                    best,
                    exact & groups[g],
                    score_bins,
                    self.score_thresholds,
                )
                for g, group in calibrated
            }
            margin_table = None
            margin_mae = None
            margin_r = None
            margin_slope = None
            bucket_mae = None
            if "score" in outputs and score_bins is not None:
                margin_table = score_head_value_metrics(
                    outputs["score"], score_bins, best, groups
                )
                probs = jax.nn.softmax(outputs["score"].astype(jnp.float32), axis=-1)
                margin = probs @ jnp.asarray(score_bins, jnp.float32)
                w = groups.astype(jnp.float32)
                abs_err = jnp.abs(margin - best)
                margin_mae = (w * abs_err).sum(1) / jnp.maximum(w.sum(1), 1)
                margin_r, margin_slope = margin_correlation_and_slope(
                    margin, best, groups
                )
                if bucket_masks is not None:
                    bw = bucket_masks.astype(jnp.float32)
                    bucket_mae = (bw * abs_err).sum(1) / jnp.maximum(bw.sum(1), 1)
            values, weights = scored_position_columns(
                logits, value, legal, scores, prior_temperature
            )
            gw = groups.astype(jnp.float32)[:, :, None] * weights
            table = (gw * values).sum(1) / jnp.maximum(gw.sum(1), 1)
            bucket_top1 = None
            if bucket_masks is not None:
                bw = bucket_masks.astype(jnp.float32)
                bucket_top1 = (bw * values[:, 0]).sum(1) / jnp.maximum(bw.sum(1), 1)
            return (
                table,
                margin_table,
                calibration,
                margin_mae,
                margin_r,
                margin_slope,
                bucket_top1,
                bucket_mae,
            )

        self._evaluate = evaluate
        self._evaluate_children = None
        if (
            child_positions is not None
            and score_bins is not None
            and len(child_positions.observations)
        ):
            m = len(child_positions.observations)
            c_padded = -(-m // batch_size) * batch_size
            c_obs = np.concatenate(
                [
                    child_positions.observations,
                    np.repeat(child_positions.observations[:1], c_padded - m, axis=0),
                ]
            )
            self.child_observations = jnp.asarray(c_obs)
            self.child_num = m
            self.child_pos_index = jnp.asarray(child_positions.pos_index, jnp.int32)
            self.child_act_index = jnp.asarray(child_positions.act_index, jnp.int32)
            self.child_sign = jnp.asarray(child_positions.sign, jnp.float32)
            self.child_legal = jnp.asarray(child_positions.legal, jnp.bool_)
            self.child_scores = jnp.asarray(child_positions.scores, jnp.float32)
            k = len(child_positions.legal)
            self.child_group_names = ["all", *child_positions.groups]
            self.child_groups = jnp.asarray(
                np.stack([np.ones(k, bool), *child_positions.groups.values()])
            )

            @jax.jit
            def evaluate_children(
                params,
                c_observations,
                pos_index,
                act_index,
                sign,
                c_legal,
                c_scores,
                c_groups,
            ):
                nn_params, nn_state = params
                nn_params = jax.tree.unflatten(structure, jax.tree.leaves(nn_params))
                net = eqx.nn.inference_mode(eqx.combine(nn_params, static))
                c_batches = c_observations.reshape(
                    -1, batch_size, *c_observations.shape[1:]
                )
                _, _, c_outputs = jax.lax.map(
                    lambda x: apply_nn_with_outputs(net, nn_state, x)[0], c_batches
                )
                sc = c_outputs["score"].reshape(-1, c_outputs["score"].shape[-1])[:m]
                probs = jax.nn.softmax(sc.astype(jnp.float32), axis=-1)
                c_margin = (probs @ jnp.asarray(score_bins, jnp.float32)) * sign
                return child_margin_metrics(
                    c_margin, pos_index, act_index, c_legal, c_scores, c_groups
                )

            self._evaluate_children = evaluate_children

    def get_config(self) -> dict:
        cfg = {
            "name": self.name,
            "positions": self.num_positions,
            "groups": self.group_names[1:],
            "prior_temperature": self.prior_temperature,
            **self.extra_config,
        }
        if self.bucket_names:
            cfg["margin_buckets"] = self.bucket_names
        return cfg

    def __call__(self, params: Any) -> dict[str, jax.Array]:
        """The metrics of the network with `params`, its (parameters, network state)."""
        (
            table,
            margin_table,
            calibration,
            margin_mae,
            margin_r,
            margin_slope,
            bucket_top1,
            bucket_mae,
        ) = self._evaluate(
            params,
            self.observations,
            self.legal,
            self.scores,
            self.groups,
            self.exact,
            self.best,
            self.bucket_masks,
        )
        out = {
            f"{self.name}_{metric}" + ("" if group == "all" else f"_{group}"): table[
                g, m
            ]
            for g, group in enumerate(self.group_names)
            for m, metric in enumerate(METRICS)
            if self.has_value_head or metric not in ("value_mse", "value_sign")
        }
        if bucket_top1 is not None:
            for b, b_name in enumerate(self.bucket_names):
                out[f"{self.name}_bucket_top1_{b_name}"] = bucket_top1[b]
        if bucket_mae is not None:
            for b, b_name in enumerate(self.bucket_names):
                out[f"{self.name}_bucket_mae_{b_name}"] = bucket_mae[b]
        if margin_mae is not None:
            for g, group in enumerate(self.group_names):
                suffix = "" if group == "all" else f"_{group}"
                out[f"{self.name}_margin_mae{suffix}"] = margin_mae[g]
                out[f"{self.name}_margin_r{suffix}"] = margin_r[g]
                out[f"{self.name}_margin_slope{suffix}"] = margin_slope[g]
        if margin_table is not None:
            for g, group in enumerate(self.group_names):
                suffix = "" if group == "all" else f"_{group}"
                for m, metric in enumerate(SCORE_HEAD_METRICS):
                    out[f"{self.name}_{metric}{suffix}"] = margin_table[g, m]
        if self._evaluate_children is not None:
            child_table = self._evaluate_children(
                params,
                self.child_observations,
                self.child_pos_index,
                self.child_act_index,
                self.child_sign,
                self.child_legal,
                self.child_scores,
                self.child_groups,
            )
            for g, group in enumerate(self.child_group_names):
                suffix = "" if group == "all" else f"_{group}"
                for m, metric in enumerate(CHILD_MARGIN_METRICS):
                    out[f"{self.name}_{metric}{suffix}"] = child_table[g, m]
        for group, metrics in calibration.items():
            suffix = "" if group == "all" else f"_{group}"
            out.update(
                {f"{self.name}_exact_{k}{suffix}": v for k, v in metrics.items()}
            )
        return out


class TwoPlayerValidator:
    """Plays `num_episodes` games of `evaluator`, with the weights it's called with, against
    `baseline_evaluator`. A `Trainer` validator: it returns `<name>_avg_outcome` (the mean
    final reward), `<name>_win_rate` and `<name>_loss_rate` (the rest are draws).

    The games' keys are drawn once from `seed`, so every call plays from the same starts with
    the same noise, and calls differ only by the weights. The agent moves first in exactly half
    of the games: with the turn order fixed across each half, each step runs only the
    evaluator whose turn it is."""

    def __init__(
        self,
        evaluator: Evaluator,
        baseline_evaluator: Evaluator,
        env_step_fn: EnvStepFn,
        env_init_fn: EnvInitFn,
        max_steps: int,
        num_episodes: int,
        name: str,
        baseline_params: Any = None,
        seed: int = 0,
    ):
        """
        Args:
            evaluator: the agent's evaluator, e.g. a search with the network's evaluation
            baseline_evaluator: the opponent's
            env_step_fn: (env_state, action) -> (new_env_state, metadata)
            env_init_fn: (key) -> (env_state, metadata), the games' starts
            max_steps: games still running after this many moves are scored as they stand
                (see `core.common.two_player_game`)
            num_episodes: games per call, an even number
            name: prefixes the metrics
            baseline_params: (optional) the opponent's parameters
            seed: draws the games' keys
        """
        if num_episodes % 2:
            raise ValueError(f"num_episodes must be even, got {num_episodes}")
        self.name = name
        self.num_episodes = num_episodes
        self.evaluator = evaluator
        self.baseline_evaluator = baseline_evaluator
        self.seed = seed
        keys = jax.random.split(jax.random.PRNGKey(seed), num_episodes)
        baseline_params = jnp.array([]) if baseline_params is None else baseline_params
        game_fn = partial(
            two_player_game,
            evaluator_1=evaluator,
            evaluator_2=baseline_evaluator,
            params_2=baseline_params,
            env_step_fn=env_step_fn,
            env_init_fn=env_init_fn,
            max_steps=max_steps,
        )
        half = num_episodes // 2

        @jax.jit
        def play(params: Any) -> jax.Array:
            first, _, _ = jax.vmap(
                lambda k: game_fn(k, params_1=params, p1_first=True)
            )(keys[:half])
            second, _, _ = jax.vmap(
                lambda k: game_fn(k, params_1=params, p1_first=False)
            )(keys[half:])
            return jnp.concatenate([first, second])

        self._play = play

    def get_config(self) -> dict:
        return {
            "name": self.name,
            "num_episodes": self.num_episodes,
            "seed": self.seed,
            "evaluator": self.evaluator.__class__.__name__,
            "evaluator_config": self.evaluator.get_config(),
            "baseline_evaluator": self.baseline_evaluator.__class__.__name__,
            "baseline_evaluator_config": self.baseline_evaluator.get_config(),
        }

    def __call__(self, params: Any) -> dict[str, jax.Array]:
        """The games' results with `params`, the agent's (parameters, network state)."""
        results = self._play(params)
        return {
            f"{self.name}_avg_outcome": results[:, 0].mean(),
            f"{self.name}_win_rate": (results[:, 0] > results[:, 1]).mean(),
            f"{self.name}_loss_rate": (results[:, 0] < results[:, 1]).mean(),
        }


class SearchTargetValidator:
    """Scores the policy targets self-play's search makes, at several budgets, against an
    engine on fixed positions (see `ScoredPositions`): the headroom of its labels. Each position
    is searched from a fresh tree by each of `evaluators` (e.g. self-play's search at N and 2N
    simulations, root noise included), and its visit distribution and root value are scored as
    `ScoredPositionsValidator` scores a network's raw outputs (see `scored_position_metrics`).
    Where a bigger budget's targets beat a smaller's, more search would teach more; where the
    network's raw scores have caught up with its own targets', its labels have little left to
    teach at that budget.

    A `Trainer` validator, costly (a search per position and budget, and one more at the first),
    so it runs every `every` epochs. It returns, for each evaluator `<k>`, `<name>_<k>_<metric>`
    for all positions and `<name>_<k>_<metric>_<group>` for each group; for each later
    evaluator, `<name>_<k>_gain_over_<first>_<metric>[_<group>]`, how much better its metric
    is than the first's, paired position by position (its metric minus the first's for a metric
    better higher, the first's minus its for one better lower (see `BETTER`): positive always
    means the bigger budget's targets are better); and, over the same groups, `<name>_kl_<k>_<first>`, the KL
    divergence of each later evaluator's targets from the first's (how much the extra search
    changes them); `<name>_kl_<first>_repeat`, of the first's from a second search of its own
    with other noise (the floor those differences sit on); and `<name>_kl_<first>_prior`, of the
    first's from the network's prior (how far search moves the policy). Each KL spreads 0.1% of
    the second distribution over the legal actions (see
    `core.training.selfplay_data.floored_kl`). Each difference and KL comes with `..._se`, its
    standard error over the positions, clustered by `positions.clusters` (see
    `clustered_means`): how much it would move on another sample of the positions, so a gap
    between budgets can be read against it. With them, `constants` as they are: e.g. the
    budget that evaluators named relative to it stand for.

    The searches' keys are drawn once from `seed`, so calls differ only by the weights."""

    def __init__(
        self,
        positions: ScoredPositions,
        states: Any,
        metadata: StepMetadata,
        evaluators: Mapping[str, Evaluator],
        env_step_fn: EnvStepFn,
        nn: eqx.Module,
        every: int,
        batch_size: int = 1024,
        name: str = "search",
        seed: int = 0,
        config: dict | None = None,
        constants: Mapping[str, float] | None = None,
    ):
        """
        Args:
            positions: the positions, as the network takes them, the engine's scores, and the
                clusters the standard errors resample
            states: the same positions as environment states, with a leading axis
            metadata: their metadata, with a leading axis
            evaluators: the searches, by the names their metrics take, e.g. {"x1": ...,
                "x2": ...}: the first is the one the others are compared with
            env_step_fn: (env_state, action) -> (new_env_state, metadata)
            nn: the network the searches evaluate with (only its structure is used, for the
                prior, as `ScoredPositionsValidator`'s)
            every: epochs between calls (see `core.training.train.Validator`)
            batch_size: positions searched at once
            name: prefixes the metrics
            seed: draws the searches' keys
            config: (optional) recorded with the validator's configuration
            constants: (optional) metrics returned as they are with every call, by full name
        """
        if not evaluators:
            raise ValueError("evaluators can't be empty")
        if every < 1:
            raise ValueError(f"every must be positive, got {every}")
        self.name = name
        self.every = every
        self.seed = seed
        self.batch_size = batch_size
        self.extra_config = config or {}
        self.constants = dict(constants or {})
        self.evaluators = dict(evaluators)
        n = len(positions.legal)
        self.num_positions = n
        padded = -(-n // batch_size) * batch_size

        def pad(x: Any) -> Any:
            x = jnp.asarray(x)
            return jnp.concatenate([x, jnp.repeat(x[:1], padded - n, axis=0)])

        self.observations = pad(positions.observations)
        self.legal = pad(positions.legal)
        self.scores = pad(positions.scores)
        self.states = jax.tree.map(pad, states)
        self.metadata = jax.tree.map(pad, metadata)
        self.group_names = ["all", *positions.groups]
        groups = np.stack([np.ones(n, bool), *positions.groups.values()])
        self.groups = jnp.asarray(
            np.concatenate([groups, np.zeros((len(groups), padded - n), bool)], axis=1)
        )
        clusters = cluster_index(positions.clusters, n)
        self.num_clusters = int(clusters.max()) + 1 if n else 0
        # the padding belongs to no group, so any cluster will do
        self.clusters = jnp.asarray(np.pad(clusters, (0, padded - n)))
        # a key per position for each search, the first evaluator's twice
        searches = [*self.evaluators, f"{next(iter(self.evaluators))}_repeat"]
        self.keys = dict(
            zip(
                searches,
                jax.random.split(jax.random.PRNGKey(seed), (len(searches), padded)),
                strict=True,
            )
        )
        static = eqx.filter(nn, eqx.is_inexact_array, inverse=True)

        @jax.jit
        def prior_logits(params: Any, observations: jax.Array) -> jax.Array:
            nn_params, nn_state = params
            net = eqx.nn.inference_mode(eqx.combine(nn_params, static))
            batches = observations.reshape(-1, batch_size, *observations.shape[1:])
            logits = jax.lax.map(lambda x: apply_nn(net, nn_state, x)[0][0], batches)
            return logits.reshape(-1, logits.shape[-1])

        self._prior_logits = prior_logits

        def make_search(evaluator: Evaluator):
            def one(params: Any, key: jax.Array, state: Any, metadata: StepMetadata):
                tree = evaluator.init(template_embedding=state)
                output = evaluator.evaluate(
                    key=key,
                    eval_state=tree,
                    env_state=state,
                    root_metadata=metadata,
                    params=params,
                    env_step_fn=env_step_fn,
                )
                return output.policy_weights, evaluator.get_value(output.eval_state)

            return jax.jit(jax.vmap(one, in_axes=(None, 0, 0, 0)))

        self._searches = {k: make_search(e) for k, e in self.evaluators.items()}

    def get_config(self) -> dict:
        return {
            "name": self.name,
            "positions": self.num_positions,
            "clusters": self.num_clusters,
            "groups": self.group_names[1:],
            "every": self.every,
            "seed": self.seed,
            "evaluators": {
                k: {"class": e.__class__.__name__, **e.get_config()}
                for k, e in self.evaluators.items()
            },
            **self.extra_config,
        }

    def search(
        self, params: Any, evaluator: str, keys: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        """`evaluator`'s targets (visit distributions) and root values on every position, with
        `keys`, a batch at a time."""
        search = self._searches[evaluator]
        targets, values = [], []
        for i in range(0, len(self.legal), self.batch_size):
            batch = slice(i, i + self.batch_size)
            target, value = search(
                params,
                keys[batch],
                jax.tree.map(lambda x, b=batch: x[b], self.states),
                jax.tree.map(lambda x, b=batch: x[b], self.metadata),
            )
            targets.append(target)
            values.append(value)
        target = jnp.where(self.legal, jnp.concatenate(targets).astype(jnp.float32), 0)
        target = target / jnp.maximum(target.sum(-1, keepdims=True), 1e-9)
        return target, jnp.concatenate(values).astype(jnp.float32)

    def __call__(self, params: Any) -> dict[str, jax.Array]:
        """The searches' metrics with `params`, the network's (parameters, network state)."""
        out = {k: jnp.asarray(v) for k, v in self.constants.items()}
        targets, columns, weights = {}, {}, {}
        for k in self.evaluators:
            target, value = self.search(params, k, self.keys[k])
            targets[k] = target
            # the target as logits: its most visited action is the one played greedily, and
            # its softmax is the target itself
            columns[k], weights[k] = scored_position_columns(
                jnp.log(jnp.maximum(target, 1e-30)), value, self.legal, self.scores
            )
            means, _ = self._clustered(columns[k], weights[k])
            out.update(self._named(f"{self.name}_{k}", means, METRICS))
        first, *later = self.evaluators
        better = jnp.array([BETTER[m] for m in METRICS], jnp.float32)
        for k in later:
            # which metrics count where depends only on the position, so the budgets' weights
            # are the same
            gains = (columns[k] - columns[first]) * better
            means, errors = self._clustered(gains, weights[k])
            prefix = f"{self.name}_{k}_gain_over_{first}"
            out.update(self._named(prefix, means, METRICS))
            out.update(self._named(prefix, errors, METRICS, "_se"))
        repeat, _ = self.search(params, first, self.keys[f"{first}_repeat"])
        prior = jax.nn.softmax(
            jnp.where(
                self.legal,
                self._prior_logits(params, self.observations).astype(jnp.float32),
                -jnp.inf,
            ),
            -1,
        )
        pairs = {
            **{f"kl_{k}_{first}": (targets[k], targets[first]) for k in later},
            f"kl_{first}_repeat": (targets[first], repeat),
            f"kl_{first}_prior": (targets[first], prior),
        }
        kl = jnp.stack([floored_kl(p, q, self.legal) for p, q in pairs.values()], -1)
        means, errors = self._clustered(kl, jnp.ones_like(kl))
        out.update(self._named(self.name, means, list(pairs)))
        out.update(self._named(self.name, errors, list(pairs), "_se"))
        return out

    def _clustered(
        self, values: jax.Array, weights: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        return clustered_means(
            values, weights, self.groups, self.clusters, self.num_clusters
        )

    def _named(
        self, prefix: str, table: jax.Array, metrics: Any, suffix: str = ""
    ) -> dict[str, jax.Array]:
        return {
            f"{prefix}_{metric}"
            + ("" if group == "all" else f"_{group}")
            + suffix: table[g, m]
            for g, group in enumerate(self.group_names)
            for m, metric in enumerate(metrics)
        }
