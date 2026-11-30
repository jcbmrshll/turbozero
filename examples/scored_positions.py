from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax.typing import ArrayLike

from turbozero.evaluators.evaluator import Evaluator
from turbozero.networks.nn_utils import apply_nn
from turbozero.types import EnvStepFn, StepMetadata

# what `ScoredPositionsValidator` reports, in this order
METRICS = ("top1", "regret", "exp_regret", "value_mse", "value_sign", "result_change")


# the share of q's probability `floored_kl` spreads over the legal actions
KL_FLOOR = 1e-3


def floored_kl(p: jax.Array, q: jax.Array, mask: jax.Array) -> jax.Array:
    """Computes KL(p || q) of each row, over the actions `mask` marks, after
    spreading `KL_FLOOR` of q's probability evenly over them: a search can visit
    an action its prior all but rules out, which would otherwise cost an
    unbounded amount.
    """
    legal = mask.sum(-1, keepdims=True)
    q = (1 - KL_FLOOR) * q + KL_FLOOR * mask / jnp.maximum(legal, 1)
    terms = p * (jnp.log(jnp.where(p > 0, p, 1)) - jnp.log(jnp.where(mask, q, 1)))
    return jnp.sum(jnp.where(mask & (p > 0), terms, 0), -1)


@dataclass(frozen=True)
class ScoredPositions:
    """Fixed positions with an engine's score for every legal action, to measure
    a network against (see `ScoredPositionsValidator`).

    Attributes:
        observations: (N, ...) the positions, as the network takes them
        legal: (N, A) bool, which actions are legal
        scores: (N, A) each legal action's score from the engine for the player
            to move, higher better, e.g. the final margin it expects after the
            action; ignored where illegal. Its sign is the outcome the engine
            predicts: a win, a draw (0) or a loss
        groups: subsets to report metrics for besides all positions, by name:
            (N,) bool each
        clusters: (N,) int or None: positions too alike to count as independent
            samples (e.g. those of one episode) share an id, and standard errors
            resample them together (see `clustered_means`). A negative id, or
            None for every position, puts a position in a cluster of its own
    """

    observations: np.ndarray
    legal: np.ndarray
    scores: np.ndarray
    groups: dict[str, np.ndarray]
    clusters: np.ndarray | None = None

    def subset(self, keep: np.ndarray) -> "ScoredPositions":
        """Selects the positions `keep` (an index or a bool mask) selects."""
        return ScoredPositions(
            observations=self.observations[keep],
            legal=self.legal[keep],
            scores=self.scores[keep],
            groups={name: group[keep] for name, group in self.groups.items()},
            clusters=None if self.clusters is None else self.clusters[keep],
        )


def cluster_index(clusters: np.ndarray | None, n: int) -> np.ndarray:
    """Numbers the clusters of `n` positions (see `ScoredPositions.clusters`)
    0..C-1: positions sharing an id >= 0 share a number, and every other
    position has one of its own.
    """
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
    """Computes each group's weighted mean of each column of `values` (N, M),
    and its standard error with the positions of a cluster resampled together:
    sqrt(sum over clusters c of (sum over c's positions of w (x - mean))^2) /
    sum of w. Positions of one cluster that move together widen it, which an
    independent-samples error would miss. With `values` a per-position
    difference (e.g. one search budget's metric minus another's on the same
    positions), it's the error of a paired comparison. Returns (means, errors),
    each (G, M), 0 for an empty group.

    Args:
        weights: (N, M) each value's weight (0 leaves it out)
        groups: (G, N) bool, which positions each group has
        clusters: (N,) each position's cluster, 0..num_clusters-1 (see
            `cluster_index`)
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
    """Computes each of `METRICS` (see `ScoredPositionsValidator`) on each
    position, and whether it counts there: `value_sign` counts only where the
    engine predicts no draw. Returns (values, counts), each (N, len(METRICS)).
    """
    legal = jnp.asarray(legal)
    scores = jnp.asarray(scores, dtype=jnp.float32)
    logits = jnp.where(legal, jnp.asarray(logits, jnp.float32), -jnp.inf)
    best = jnp.max(jnp.where(legal, scores, -jnp.inf), axis=1)
    # the score each action gives up against the best
    loss = jnp.where(legal, best[:, None] - scores, 0.0)
    top = jnp.argmax(logits, axis=1)
    regret = jnp.take_along_axis(loss, top[:, None], axis=1)[:, 0]
    z = jnp.sign(best)
    worsens = legal & (jnp.sign(scores) < z[:, None])
    prior = jax.nn.softmax(logits / prior_temperature, axis=1)
    values = jnp.stack(
        [
            (regret == 0).astype(jnp.float32),
            regret,
            jnp.sum(jax.nn.softmax(logits, axis=1) * loss, axis=1),
            (value - z) ** 2,
            (jnp.sign(value) == z).astype(jnp.float32),
            jnp.sum(jnp.where(worsens, prior, 0.0), axis=1),
        ],
        axis=1,
    )
    counts = jnp.ones_like(values)
    return values, counts.at[:, METRICS.index("value_sign")].set(z != 0)


def named(
    prefix: str, table: jax.Array, metrics: Any, group_names: list[str], suffix=""
) -> dict[str, jax.Array]:
    """Names each group's metrics in `table` (G, M) `<prefix>_<metric>`, with
    `_<group>` after it for every group but the first, "all".
    """
    out = {}
    for g, group in enumerate(group_names):
        group_suffix = "" if g == 0 else f"_{group}"
        for m, metric in enumerate(metrics):
            out[f"{prefix}_{metric}{group_suffix}{suffix}"] = table[g, m]
    return out


def batched_outputs(
    nn: eqx.Module, params: Any, observations: jax.Array, batch_size: int
) -> tuple[jax.Array, jax.Array]:
    """Applies the network with `params`, its (parameters, network state), to
    `observations` in inference mode, `batch_size` at a time. Only `nn`'s
    structure is used: the parameters are put in it leaf for leaf, so they may
    come from a copy that differs only in static settings, e.g. one computing
    in bfloat16 where `nn` computes in float32.
    """
    nn_params, nn_state = params
    structure = jax.tree.structure(eqx.filter(nn, eqx.is_inexact_array))
    nn_params = jax.tree.unflatten(structure, jax.tree.leaves(nn_params))
    static = eqx.filter(nn, eqx.is_inexact_array, inverse=True)
    net = eqx.nn.inference_mode(eqx.combine(nn_params, static))
    logits, value = jax.lax.map(
        lambda x: apply_nn(net, nn_state, x[None])[0],
        observations,
        batch_size=batch_size,
    )
    return logits[:, 0], value[:, 0]


class ScoredPositionsValidator:
    """Scores a network's raw outputs (no search) against an engine's scores on
    fixed positions. A forward pass over them and no games, so it's cheap
    enough to run every epoch.

    It returns `<name>_<metric>` for all positions and
    `<name>_<metric>_<group>` for each group, the metrics being (z is the
    sign of the engine's best score, the outcome it predicts):
    - `top1`: how often the network's most likely action is one of the
      engine's best
    - `regret`: the score its most likely action gives up against the best
    - `exp_regret`: the same, expected under its policy: smoother, so less
      noisy
    - `value_mse`: (value - z)^2
    - `value_sign`: how often its value has z's sign, where z isn't 0
    - `result_change`: the probability its prior, softmax(logits /
      `prior_temperature`), picks an action that worsens the outcome (one whose
      score has a lower sign than the best's). Unlike regret, it doesn't count
      score given up by actions that keep the outcome, which a network trained
      on outcomes has no reason to avoid
    """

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
            nn: the network (see `batched_outputs`): only its structure is
                used, each call passes the weights
            batch_size: positions per forward pass
            name: prefixes the metrics
            config: recorded with the validator's configuration, e.g. where the
                positions came from
            prior_temperature: the temperature of the prior `result_change` is
                measured under, e.g. the one the search flattens the policy
                with, to measure the prior the search starts from
        """
        self.name = name
        self.num_positions = len(positions.legal)
        self.group_names = ["all", *positions.groups]
        self.extra_config = config or {}
        self.prior_temperature = prior_temperature
        self.observations = jnp.asarray(positions.observations)
        self.legal = jnp.asarray(positions.legal)
        self.scores = jnp.asarray(positions.scores, jnp.float32)
        self.groups = jnp.asarray(
            np.stack([np.ones(self.num_positions, bool), *positions.groups.values()])
        )

        @jax.jit
        def evaluate(params, observations, legal, scores, groups):
            logits, value = batched_outputs(nn, params, observations, batch_size)
            values, counts = scored_position_columns(
                logits, value, legal, scores, prior_temperature
            )
            w = groups[:, :, None] * counts
            return (w * values).sum(1) / jnp.maximum(w.sum(1), 1)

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
        """Scores the network with `params`, its (parameters, network state)."""
        table = self._evaluate(
            params, self.observations, self.legal, self.scores, self.groups
        )
        return named(self.name, table, METRICS, self.group_names)


class SearchTargetValidator:
    """Scores the policy targets a search makes, at several budgets, against an
    engine's scores on fixed positions: how much its labels have left to teach.
    Each position is searched from a fresh tree by each of `evaluators` (e.g.
    self-play's search at N and 2N iterations, root noise included), and its
    visit distribution and root value are scored as `ScoredPositionsValidator`
    scores a network's outputs. Where a bigger budget's targets beat a
    smaller's, more search would teach more; where the network's own scores
    have caught up with its targets', its labels have little left to teach at
    that budget.

    It's costly (a search per position and budget, and one more at the first),
    so it's meant to run every `every` epochs. It returns, over all positions
    and each group as `ScoredPositionsValidator`'s metrics are:
    - `<name>_<k>_<metric>`, each evaluator `<k>`'s metrics
    - `<name>_<k>_minus_<first>_<metric>`, a later evaluator's metric minus the
      first's, paired position by position
    - `<name>_kl_<k>_<first>`: KL(a later evaluator's targets || the first's),
      how much the extra search changes them
    - `<name>_kl_<first>_repeat`: KL(the first's targets || a second search of
      its own with other randomness), the floor those differences sit on
    - `<name>_kl_<first>_prior`: KL(the first's targets || the network's
      prior), how far search moves the policy

    Each KL is a `floored_kl`. Each difference and KL comes with `..._se`, its
    standard error over the positions, clustered by `positions.clusters` (see
    `clustered_means`), to read a gap between budgets against. The searches'
    keys are drawn once from `seed`, so calls differ only by the weights.
    """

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
    ):
        """
        Args:
            positions: the positions, as the network takes them, with the
                engine's scores and the clusters the standard errors resample
            states: the same positions as environment states, with a leading
                axis
            metadata: their metadata, with a leading axis
            evaluators: the searches, by the names their metrics take, e.g.
                {"x1": ..., "x2": ...}; the first is the one the others are
                compared with
            nn: the network the searches evaluate with, for the prior (see
                `batched_outputs`)
            batch_size: positions searched at once
            name: prefixes the metrics
            seed: draws the searches' keys
            config: recorded with the validator's configuration
        """
        assert evaluators and every >= 1
        self.name = name
        self.every = every
        self.seed = seed
        self.extra_config = config or {}
        self.evaluators = dict(evaluators)
        n = len(positions.legal)
        self.num_positions = n
        self.observations = jnp.asarray(positions.observations)
        self.legal = jnp.asarray(positions.legal)
        self.scores = jnp.asarray(positions.scores, jnp.float32)
        self.states = states
        self.metadata = metadata
        self.group_names = ["all", *positions.groups]
        self.groups = jnp.asarray(
            np.stack([np.ones(n, bool), *positions.groups.values()])
        )
        clusters = cluster_index(positions.clusters, n)
        self.num_clusters = int(clusters.max()) + 1 if n else 0
        self.clusters = jnp.asarray(clusters)
        # a key per position for each search, the first evaluator's twice
        searches = [*self.evaluators, f"{next(iter(self.evaluators))}_repeat"]
        self.keys = dict(
            zip(
                searches,
                jax.random.split(jax.random.PRNGKey(seed), (len(searches), n)),
                strict=True,
            )
        )
        self._prior_logits = jax.jit(
            lambda params, x: batched_outputs(nn, params, x, batch_size)[0]
        )

        def make_search(evaluator: Evaluator):
            def one(params, key, state, metadata):
                output = evaluator.evaluate(
                    key,
                    evaluator.init(template_embedding=state),
                    state,
                    metadata,
                    params,
                    env_step_fn,
                )
                return output.policy_weights, evaluator.get_value(output.eval_state)

            @jax.jit
            def search(params, keys, states, metadata, legal):
                targets, values = jax.lax.map(
                    lambda x: one(params, *x),
                    (keys, states, metadata),
                    batch_size=batch_size,
                )
                targets = jnp.where(legal, targets.astype(jnp.float32), 0)
                targets /= jnp.maximum(targets.sum(-1, keepdims=True), 1e-9)
                return targets, values.astype(jnp.float32)

            return search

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

    def __call__(self, params: Any) -> dict[str, jax.Array]:
        """Runs the searches with `params`, the network's (parameters, network
        state), and scores them.
        """
        first, *later = self.evaluators
        out, targets, columns, counts = {}, {}, {}, {}
        for k in self.evaluators:
            targets[k], value = self._searches[k](
                params, self.keys[k], self.states, self.metadata, self.legal
            )
            # the target as logits: its most visited action is the one played
            # greedily, and its softmax is the target itself
            columns[k], counts[k] = scored_position_columns(
                jnp.log(jnp.maximum(targets[k], 1e-30)), value, self.legal, self.scores
            )
            means, _ = self._clustered(columns[k], counts[k])
            out.update(named(f"{self.name}_{k}", means, METRICS, self.group_names))
        for k in later:
            # which metrics count where depends only on the position, so the
            # budgets' counts are the same
            means, errors = self._clustered(columns[k] - columns[first], counts[k])
            prefix = f"{self.name}_{k}_minus_{first}"
            out.update(named(prefix, means, METRICS, self.group_names))
            out.update(named(prefix, errors, METRICS, self.group_names, "_se"))
        repeat, _ = self._searches[first](
            params, self.keys[f"{first}_repeat"], self.states, self.metadata, self.legal
        )
        logits = self._prior_logits(params, self.observations).astype(jnp.float32)
        prior = jax.nn.softmax(jnp.where(self.legal, logits, -jnp.inf), -1)
        pairs = {
            **{f"kl_{k}_{first}": (targets[k], targets[first]) for k in later},
            f"kl_{first}_repeat": (targets[first], repeat),
            f"kl_{first}_prior": (targets[first], prior),
        }
        kl = jnp.stack([floored_kl(p, q, self.legal) for p, q in pairs.values()], -1)
        means, errors = self._clustered(kl, jnp.ones_like(kl))
        out.update(named(self.name, means, list(pairs), self.group_names))
        out.update(named(self.name, errors, list(pairs), self.group_names, "_se"))
        return out

    def _clustered(
        self, values: jax.Array, counts: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        return clustered_means(
            values, counts, self.groups, self.clusters, self.num_clusters
        )
