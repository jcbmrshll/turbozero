from collections.abc import Sequence
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax

from core.memory.replay_memory import BaseExperience
from core.networks.utils import apply_nn_with_outputs


def wdl_target(result: jax.Array) -> jax.Array:
    """(..., 3) the one-hot win, draw and loss of `result`s (...), a game's reward for a player:
    a win above 0, a draw at 0, a loss below."""
    return jnp.stack([result > 0, result == 0, result < 0], axis=-1).astype(jnp.float32)


def score_target(bins: Sequence[float], target: jax.Array) -> jax.Array:
    """(..., bins) the distribution over the score head's `bins` (increasing, see
    `core.networks.azresnet.AZResnetConfig.score_bins`) it trains toward for `target` scores
    (...): all on the bin equal to a score, or for one between two bins, shared between them in
    proportion to its nearness to each; all on the nearest end for one beyond them. A NaN score
    (unknown) gets NaNs."""
    values = jnp.asarray(np.asarray(bins, np.float32))
    # each bin's share is its hat function: 1 there, falling to 0 at its neighbours
    shares = jax.vmap(lambda column: jnp.interp(target, values, column), out_axes=-1)(
        jnp.eye(len(values), dtype=jnp.float32)
    )
    return jnp.where(jnp.isnan(target)[..., None], jnp.nan, shares)


def tail_sample_weights(
    margin: jax.Array,
    tail_weight: float,
    lo: float = 10.0,
    hi: float = 20.0,
) -> jax.Array:
    """Per-position sample weights ramping linearly from 1.0 at |margin| <= lo to
    `tail_weight` at |margin| >= hi, normalized to mean 1.0 over the batch. Pass a
    state-only estimate (e.g. `stop_gradient(pred_margin)`) rather than the noisy outcome
    label so weighting does not bias the conditional target distribution p(y|x)."""
    abs_margin = jnp.where(jnp.isnan(margin), 0.0, jnp.abs(margin))
    frac = jnp.clip((abs_margin - lo) / (hi - lo), 0.0, 1.0)
    raw = 1.0 + (tail_weight - 1.0) * frac
    return raw / jnp.maximum(raw.mean(), 1e-8)


def az_default_loss_fn(
    nn: Any,
    nn_state: eqx.nn.State | None,
    experience: BaseExperience,
    *,
    value_weight: float = 0.5,
    score_weight: float = 0.02,
    tail_weight: float = 1.0,
) -> tuple[jax.Array, tuple[dict, eqx.nn.State | None]]:
    """Implements the default AlphaZero loss function.

    = Policy Loss + value_weight * MSE(pred_value, target_value)
    Policy Loss: Cross-entropy loss between predicted policy and target policy
    Value Loss: MSE between predicted value and target value (default `value_weight=0.5`
        matches `optax.l2_loss`, i.e. `0.5 * (v - z)^2`; `value_weight=1.0` matches AlphaZero's
        `1.0 * (v - z)^2`). `aux_metrics["value_loss"]` always logs the unweighted
        `optax.l2_loss` (`0.5 * MSE`) so metrics stay comparable across weights.

    The target value is the episode's outcome for the player to move.

    A network whose value head predicts the result (`AZResnetConfig.value_head="wdl"`) trains
    its logits of a win, a draw and a loss on the outcome's (see `wdl_target`) by cross-entropy
    instead, weighted 2 * value_weight: at an even value it then pulls the value as hard as the
    tanh head's loss does, and unlike the tanh head's its pull doesn't fade as the prediction
    saturates. Logged as `wdl_loss`, unweighted; `value_loss` stays the l2 loss of its value, p_win -
    p_loss, as for the tanh head.

    A network with a score head (`AZResnetConfig.score_bins`) also trains it on the game's final
    score for the player to move (the experience's `score`, see `Trainer`'s `score_targets`):
    `score_weight` times the cross-entropy of its distribution with the score's bins (see
    `score_target`), averaged over the positions whose score is known (not NaN, e.g. a position
    labelled by a win/draw/loss endgame solve). KataGo's score belief's weight is 0.02. Logged as
    `score_loss`, unweighted, `score_error`, its expected score's mean absolute error, and
    `score_known`, the fraction of the batch with a known score.

    Args:
        nn: the neural network (an equinox module, see core.networks.utils.apply_nn), differentiated with respect to its floating point arrays
        nn_state: state of the neural network (e.g. BatchNorm statistics), None for stateless networks
        experience: experience sampled from replay buffer
            - stores the observation, target policy, target value
        value_weight: the value loss's weight (see above)
        score_weight: the score head's loss's weight (see above)

    Returns:
        Tuple[jax.Array, Tuple[dict, Optional[eqx.nn.State]]]: (loss, (aux_metrics, nn_state))
            - loss: total loss
            - aux_metrics: auxiliary metrics (policy_loss, value_loss, and those of the heads above)
            - nn_state: updated state of the neural network
    """

    # get predictions, and the logits training needs besides
    (pred_policy, pred_value, outputs), nn_state = apply_nn_with_outputs(
        nn, nn_state, experience.observation_nn
    )

    # set invalid actions in policy to -inf
    pred_policy = jnp.where(
        experience.policy_mask, pred_policy, jnp.finfo(jnp.float32).min
    )

    # compute policy loss
    per_pos_policy = optax.softmax_cross_entropy(pred_policy, experience.policy_weights)
    policy_loss = per_pos_policy.mean()
    # select appropriate value from experience.reward
    current_player = experience.cur_player_id
    rows = jnp.arange(experience.reward.shape[0])
    target_value = experience.reward[rows, current_player]
    # compute MSE value loss
    # (N,) or (N, 1) values to (N,), a batch of one included
    per_pos_value = optax.l2_loss(pred_value.reshape(target_value.shape), target_value)
    value_loss = per_pos_value.mean()

    score_logits: jax.Array | None = None
    expected_score: jax.Array | None = None
    if "score" in outputs:
        score_logits = outputs["score"].astype(jnp.float32)
        expected_score = jax.nn.softmax(score_logits, axis=-1) @ jnp.asarray(
            nn.score_bins, jnp.float32
        )

    sample_weights: jax.Array | None = None
    if tail_weight != 1.0:
        if expected_score is None:
            raise ValueError(
                "tail_weight != 1.0 requires a network with a score head (score_bins)"
            )
        # weight by stop_gradient(|pred_margin(x)|) rather than |target_score| (y): a
        # state-only weight preserves p(y|x) without biasing predicted margins outward
        sample_weights = tail_sample_weights(
            jax.lax.stop_gradient(expected_score), tail_weight
        )

    # the policy loss is the targets' entropy, which no network can lower, plus the KL divergence
    # from the targets to the network's policy: of the two, only the KL says how well the network
    # fits its targets whatever they are (a search that changes them changes the entropy)
    targets = experience.policy_weights
    target_entropy = (
        -jnp.where(
            targets > 0, targets * jnp.log(jnp.where(targets > 0, targets, 1.0)), 0.0
        )
        .sum(-1)
        .mean()
    )

    aux_metrics = {
        "policy_loss": policy_loss,
        "value_loss": value_loss,
        "policy_target_entropy": target_entropy,
        "policy_kl": policy_loss - target_entropy,
    }
    weighted_policy = (
        policy_loss
        if sample_weights is None
        else (sample_weights * per_pos_policy).mean()
    )
    # total loss (value_loss is 0.5 * MSE, so 2 * value_weight weights MSE by value_weight);
    # value_weight == 0 disables the value/wdl term completely while still logging its metrics
    if "wdl" in outputs:
        per_pos_wdl = optax.softmax_cross_entropy(
            outputs["wdl"].astype(jnp.float32), wdl_target(target_value)
        )
        wdl_loss = per_pos_wdl.mean()
        aux_metrics["wdl_loss"] = wdl_loss
        weighted_wdl = (
            wdl_loss
            if sample_weights is None
            else (sample_weights * per_pos_wdl).mean()
        )
        loss = (
            weighted_policy
            if value_weight == 0
            else weighted_policy + (2.0 * value_weight) * weighted_wdl
        )
    else:
        weighted_value = (
            value_loss
            if sample_weights is None
            else (sample_weights * per_pos_value).mean()
        )
        loss = (
            weighted_policy
            if value_weight == 0
            else weighted_policy + (2.0 * value_weight) * weighted_value
        )

    if "score" in outputs:
        if experience.score is None:
            raise ValueError(
                "a score head trains on the experiences' scores: a replay buffer of "
                "score_targets (see Trainer)"
            )
        assert score_logits is not None and expected_score is not None
        bins = nn.score_bins
        target_score = experience.score[rows, current_player]
        known = ~jnp.isnan(target_score)
        per_position = optax.softmax_cross_entropy(
            score_logits, jnp.nan_to_num(score_target(bins, target_score))
        )
        count = jnp.maximum(known.sum(), 1)
        score_loss = jnp.where(known, per_position, 0.0).sum() / count
        if sample_weights is None:
            weighted_score_loss = score_loss
        else:
            known_w = jnp.where(known, sample_weights, 0.0)
            weighted_score_loss = jnp.where(
                known, sample_weights * per_position, 0.0
            ).sum() / jnp.maximum(known_w.sum(), 1e-8)
        reachable = jnp.clip(target_score, bins[0], bins[-1])
        aux_metrics["score_loss"] = score_loss
        aux_metrics["score_error"] = (
            jnp.where(known, jnp.abs(expected_score - reachable), 0.0).sum() / count
        )
        aux_metrics["score_known"] = known.mean()
        loss = loss + score_weight * weighted_score_loss
    return loss, (aux_metrics, nn_state)
