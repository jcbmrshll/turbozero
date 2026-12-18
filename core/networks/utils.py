import inspect
from collections.abc import Callable, Sequence
from functools import partial

import equinox as eqx
import jax
import jax.numpy as jnp

# name of the vmapped axis networks are applied over;
# layers that compute statistics across the batch (e.g. eqx.nn.BatchNorm) should use it as their `axis_name`
BATCH_AXIS = "batch"


def apply_nn(
    nn: Callable, nn_state: eqx.nn.State | None, x: jax.Array
) -> tuple[tuple[jax.Array, jax.Array], eqx.nn.State | None]:
    """Applies a neural network to a batch of inputs.

    As is the convention in equinox, networks act on a single (unbatched) input:
    - stateless networks: `nn(x) -> (policy_logits, value)`
    - stateful networks (e.g. with BatchNorm), created with `eqx.nn.make_with_state`:
        `nn(x, nn_state) -> ((policy_logits, value), nn_state)`

    Args:
        nn: the neural network
        nn_state: state of the network, None for stateless networks
        x: batch of inputs

    Returns:
        Tuple[Tuple[jax.Array, jax.Array], Optional[eqx.nn.State]]: ((policy_logits, value), nn_state),
            the batched outputs and the updated network state
    """
    if nn_state is None:
        return jax.vmap(nn)(x), None
    return jax.vmap(nn, axis_name=BATCH_AXIS, in_axes=(0, None), out_axes=(0, None))(
        x, nn_state
    )


def wdl_value(logits: jax.Array, draw_value: float = 0.0) -> jax.Array:
    """The value of (..., 3) logits of a win, a draw and a loss (see
    `core.networks.azresnet.AZResnetConfig.value_head`): p_win - p_loss + draw_value * p_draw,
    in float32."""
    p = jax.nn.softmax(logits.astype(jnp.float32), axis=-1)
    return p[..., 0] - p[..., 2] + draw_value * p[..., 1]


def expected_score(logits: jax.Array, bins: Sequence[float] | jax.Array) -> jax.Array:
    """Expected score of (..., B) score-head logits over `bins` (B,), in float32."""
    p = jax.nn.softmax(logits.astype(jnp.float32), axis=-1)
    return p @ jnp.asarray(bins, dtype=jnp.float32)


def apply_nn_with_outputs(
    nn: Callable, nn_state: eqx.nn.State | None, x: jax.Array
) -> tuple[tuple[jax.Array, jax.Array, dict[str, jax.Array]], eqx.nn.State | None]:
    """`apply_nn` with the outputs training needs besides the policy and value: ((policy_logits,
    value, outputs), nn_state), `outputs` by name, batched (see
    `core.networks.azresnet.AZResnet.__call__`'s `train_outputs`). A network without them (one
    that takes no `train_outputs`) has none."""
    if not _takes_train_outputs(nn):
        (policy, value), nn_state = apply_nn(nn, nn_state, x)
        return (policy, value, {}), nn_state
    return apply_nn(partial(nn, train_outputs=True), nn_state, x)  # type: ignore[return-value]


def _takes_train_outputs(nn: Callable) -> bool:
    """Whether `nn` returns more outputs for training when asked (see `apply_nn_with_outputs`)."""
    try:
        return "train_outputs" in inspect.signature(nn).parameters
    except (TypeError, ValueError):
        return False
