from dataclasses import dataclass
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from turbozero.networks.nn_utils import apply_nn

# what `ScoredPositionsValidator` reports, in this order
METRICS = ("top1", "regret", "exp_regret", "value_mse", "value_sign", "result_change")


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
    """

    observations: np.ndarray
    legal: np.ndarray
    scores: np.ndarray
    groups: dict[str, np.ndarray]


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
