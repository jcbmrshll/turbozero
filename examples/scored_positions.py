from dataclasses import dataclass
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax.typing import ArrayLike

from turbozero.networks.nn_utils import apply_nn

# what `scored_position_metrics` reports, for all positions and for each group
METRICS = ("top1", "regret", "exp_regret", "value_mse", "value_sign", "result_change")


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
    """

    observations: np.ndarray
    legal: np.ndarray
    scores: np.ndarray
    groups: dict[str, np.ndarray]
    clusters: np.ndarray | None = None

    def subset(self, keep: np.ndarray) -> "ScoredPositions":
        """The positions `keep` (an index or a bool mask) selects."""
        return ScoredPositions(
            observations=self.observations[keep],
            legal=self.legal[keep],
            scores=self.scores[keep],
            groups={name: group[keep] for name, group in self.groups.items()},
            clusters=None if self.clusters is None else self.clusters[keep],
        )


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
    paired comparison.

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


class ScoredPositionsValidator:
    """Scores a network against an engine on fixed positions (see `ScoredPositions` and
    `scored_position_metrics`): one forward pass over them, no games, so it's cheap enough to
    run every epoch. A `Trainer` validator: called with the weights, it returns
    `<name>_<metric>` for all positions and `<name>_<metric>_<group>` for each group."""

    def __init__(
        self,
        positions: ScoredPositions,
        nn: eqx.Module,
        batch_size: int = 1024,
        name: str = "engine",
        config: dict | None = None,
        prior_temperature: float = 1.0,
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
        self.prior_temperature = prior_temperature
        static = eqx.filter(nn, eqx.is_inexact_array, inverse=True)
        structure = jax.tree.structure(eqx.filter(nn, eqx.is_inexact_array))

        @jax.jit
        def evaluate(params, observations, legal, scores, groups):
            nn_params, nn_state = params
            nn_params = jax.tree.unflatten(structure, jax.tree.leaves(nn_params))
            net = eqx.nn.inference_mode(eqx.combine(nn_params, static))
            batches = observations.reshape(-1, batch_size, *observations.shape[1:])
            logits, value = jax.lax.map(
                lambda x: apply_nn(net, nn_state, x)[0], batches
            )
            logits = logits.reshape(-1, logits.shape[-1])
            value = value.reshape(-1)
            return scored_position_metrics(
                logits, value, legal, scores, groups, prior_temperature
            )

        self._evaluate = evaluate

    def get_config(self) -> dict:
        return {
            "name": self.name,
            "positions": self.num_positions,
            "groups": self.group_names[1:],
            "prior_temperature": self.prior_temperature,
            **self.extra_config,
        }

    def __call__(self, params: Any) -> dict[str, jax.Array]:
        """The metrics of the network with `params`, its (parameters, network state)."""
        table = self._evaluate(
            params, self.observations, self.legal, self.scores, self.groups
        )
        return {
            f"{self.name}_{metric}" + ("" if group == "all" else f"_{group}"): table[
                g, m
            ]
            for g, group in enumerate(self.group_names)
            for m, metric in enumerate(METRICS)
        }
