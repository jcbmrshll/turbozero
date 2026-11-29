from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import optax

from turbozero.memory.replay_memory import BaseExperience
from turbozero.networks.nn_utils import apply_nn


def az_default_loss_fn(
    nn: Any,
    nn_state: eqx.nn.State | None,
    experience: BaseExperience,
    value_weight: float = 0.5,
) -> tuple[jax.Array, tuple[dict, eqx.nn.State | None]]:
    """Computes AlphaZero's loss on a batch: the cross-entropy of the
    network's policy against the search's policy target, plus `value_weight`
    times the mean squared error of its value against the episode's outcome
    for the player to move. The default, 0.5, is the weight turbozero's
    training recipes were tuned with; AlphaZero's paper uses 1.
    The metrics and the network's new state come back as the auxiliary output
    `eqx.filter_value_and_grad(..., has_aux=True)` expects; `value_loss` is
    the weighted term, so the loss is `policy_loss + value_loss`. Bind
    `value_weight` with `functools.partial` to change it.

    Illegal actions are masked out of the policy before its softmax. The
    metrics split the policy loss into the targets' entropy, which no network
    can lower, and `policy_kl`, the KL divergence from the targets to the
    policy: only the KL says how well the network fits targets that change as
    the search does.
    """
    (logits, value), nn_state = apply_nn(nn, nn_state, experience.observation_nn)
    logits = jnp.where(experience.policy_mask, logits, jnp.finfo(jnp.float32).min)
    targets = experience.policy_weights
    policy_loss = optax.softmax_cross_entropy(logits, targets).mean()
    outcome = experience.reward[
        jnp.arange(experience.reward.shape[0]), experience.cur_player_id
    ]
    value_loss = value_weight * optax.squared_error(value.squeeze(), outcome).mean()
    target_entropy = (
        -jnp.where(targets > 0, targets * jnp.log(targets), 0.0).sum(-1).mean()
    )
    metrics = {
        "policy_loss": policy_loss,
        "value_loss": value_loss,
        "policy_target_entropy": target_entropy,
        "policy_kl": policy_loss - target_entropy,
    }
    return policy_loss + value_loss, (metrics, nn_state)
