from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import optax

from core.memory.replay_memory import BaseExperience
from core.networks.utils import apply_nn


def az_default_loss_fn(
    nn: Any,
    nn_state: eqx.nn.State | None,
    experience: BaseExperience,
    *,
    value_weight: float = 0.5,
) -> tuple[jax.Array, tuple[dict, eqx.nn.State | None]]:
    """Implements the default AlphaZero loss function.

    = Policy Loss + value_weight * MSE(pred_value, target_value)
    Policy Loss: Cross-entropy loss between predicted policy and target policy
    Value Loss: MSE between predicted value and target value (default `value_weight=0.5`
        matches `optax.l2_loss`, i.e. `0.5 * (v - z)^2`; `value_weight=1.0` matches AlphaZero's
        `1.0 * (v - z)^2`). `aux_metrics["value_loss"]` always logs the unweighted
        `optax.l2_loss` (`0.5 * MSE`) so metrics stay comparable across weights.

    The target value is the episode's outcome for the player to move.

    Args:
        nn: the neural network (an equinox module, see core.networks.utils.apply_nn), differentiated with respect to its floating point arrays
        nn_state: state of the neural network (e.g. BatchNorm statistics), None for stateless networks
        experience: experience sampled from replay buffer
            - stores the observation, target policy, target value

    Returns:
        Tuple[jax.Array, Tuple[dict, Optional[eqx.nn.State]]]: (loss, (aux_metrics, nn_state))
            - loss: total loss
            - aux_metrics: auxiliary metrics (policy_loss, value_loss)
            - nn_state: updated state of the neural network
    """

    # get predictions
    (pred_policy, pred_value), nn_state = apply_nn(
        nn, nn_state, experience.observation_nn
    )

    # set invalid actions in policy to -inf
    pred_policy = jnp.where(
        experience.policy_mask, pred_policy, jnp.finfo(jnp.float32).min
    )

    # compute policy loss
    policy_loss = optax.softmax_cross_entropy(
        pred_policy, experience.policy_weights
    ).mean()
    # select appropriate value from experience.reward
    current_player = experience.cur_player_id
    target_value = experience.reward[
        jnp.arange(experience.reward.shape[0]), current_player
    ]
    # compute MSE value loss
    # (N,) or (N, 1) values to (N,), a batch of one included
    value_loss = optax.l2_loss(
        pred_value.reshape(target_value.shape), target_value
    ).mean()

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

    # total loss (value_loss is 0.5 * MSE, so 2 * value_weight weights MSE by value_weight)
    loss = policy_loss + (2.0 * value_weight) * value_loss
    aux_metrics = {
        "policy_loss": policy_loss,
        "value_loss": value_loss,
        "policy_target_entropy": target_entropy,
        "policy_kl": policy_loss - target_entropy,
    }
    return loss, (aux_metrics, nn_state)
