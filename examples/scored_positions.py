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


# the share of probability spread over the legal actions before a KL divergence's log, so that an
# action the second distribution gives no weight to costs a finite amount
KL_FLOOR = 1e-3


def floored_kl(p: jax.Array, q: jax.Array, mask: jax.Array) -> jax.Array:
    """(N,) KL(p || q') of each row, over the actions `mask` marks, q' being q with `KL_FLOOR` of
    its probability spread uniformly over them (a search can visit an action its prior all but
    rules out)."""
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
            nn: the network (see `turbozero.networks.nn_utils.apply_nn`). Only
                its structure is used: each call passes the weights. They're put
                in `nn`'s structure leaf for leaf, so they may come from a copy
                that differs only in static settings, e.g. one computing in
                bfloat16 where `nn` computes in float32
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
        static = eqx.filter(nn, eqx.is_inexact_array, inverse=True)
        structure = jax.tree.structure(eqx.filter(nn, eqx.is_inexact_array))

        @jax.jit
        def evaluate(params, observations, legal, scores, groups):
            nn_params, nn_state = params
            nn_params = jax.tree.unflatten(structure, jax.tree.leaves(nn_params))
            net = eqx.nn.inference_mode(eqx.combine(nn_params, static))
            logits, value = jax.lax.map(
                lambda x: apply_nn(net, nn_state, x[None])[0],
                observations,
                batch_size=batch_size,
            )
            logits = jnp.where(legal, logits[:, 0].astype(jnp.float32), -jnp.inf)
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
                    (value[:, 0] - z) ** 2,
                    (jnp.sign(value[:, 0]) == z).astype(jnp.float32),
                    jnp.sum(jnp.where(worsens, prior, 0.0), axis=1),
                ],
                axis=1,
            )
            counts = jnp.ones_like(values)
            counts = counts.at[:, METRICS.index("value_sign")].set(z != 0)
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
        metrics = {}
        for g, group in enumerate(self.group_names):
            suffix = "" if group == "all" else f"_{group}"
            for m, metric in enumerate(METRICS):
                metrics[f"{self.name}_{metric}{suffix}"] = table[g, m]
        return metrics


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
    evaluator, `<name>_<k>_minus_<first>_<metric>[_<group>]`, its metric minus the first's,
    paired position by position; and, over the same groups, `<name>_kl_<k>_<first>`, the KL
    divergence of each later evaluator's targets from the first's (how much the extra search
    changes them); `<name>_kl_<first>_repeat`, of the first's from a second search of its own
    with other noise (the floor those differences sit on); and `<name>_kl_<first>_prior`, of the
    first's from the network's prior (how far search moves the policy). Each KL spreads 0.1% of
    the second distribution over the legal actions (see
    `floored_kl`). Each difference and KL comes with `..._se`, its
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
            every: epochs between calls (see the trainer's validators)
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
        for k in later:
            # which metrics count where depends only on the position, so the budgets' weights
            # are the same
            means, errors = self._clustered(columns[k] - columns[first], weights[k])
            prefix = f"{self.name}_{k}_minus_{first}"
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
