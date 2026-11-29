from collections.abc import Mapping
from typing import Any

import jax
import jax.numpy as jnp
import optax


def _is_injected(x: Any) -> bool:
    """Whether `x` is the state of an `optax.inject_hyperparams` optimizer."""
    return isinstance(
        x, optax.InjectHyperparamsState | optax.InjectStatefulHyperparamsState
    )


def weight_decay_mask(params: Any) -> Any:
    """Which of `params` weight decay applies to: the weight matrices and convolution kernels (arrays
    of 2 or more dimensions), not biases or normalization layers' scales and offsets. For optax's
    `mask` argument, e.g. `optax.adamw(learning_rate, weight_decay=0.5, mask=weight_decay_mask)`,
    and with `optax.inject_hyperparams`, which takes a callable argument for a schedule unless it's
    static: `optax.inject_hyperparams(optax.adamw, static_args=("mask",))`."""
    return jax.tree.map(lambda x: x.ndim >= 2, params)


def sgdw(
    learning_rate: optax.ScalarOrSchedule,
    momentum: float = 0.9,
    weight_decay: float = 0.0,
    decoupled: bool = False,
    mask: Any = None,
) -> optax.GradientTransformation:
    """SGD with (heavy-ball) momentum and weight decay, as AlphaZero and KataGo trained: each step
    the momentum buffer m <- momentum * m + gradient, and the weights w <- w - learning_rate * m.

    The decay adds `weight_decay * w` to what's applied: with `decoupled` False (L2, AlphaZero's
    and KataGo's), to the gradient before momentum, as the gradient of an L2 penalty
    `weight_decay / 2 * |w|^2` in the loss would; with `decoupled`, to the step after momentum
    (w <- w - learning_rate * (m + weight_decay * w)), as AdamW's decay is.

    For `optax.inject_hyperparams`, with `mask` and `decoupled` static, e.g.
    `optax.inject_hyperparams(sgdw, static_args=("mask", "decoupled"))(learning_rate=0.2,
    momentum=0.9, weight_decay=1e-4, mask=weight_decay_mask)`."""
    decay = optax.add_decayed_weights(weight_decay, mask)
    trace = optax.trace(decay=momentum)
    return optax.chain(
        *((trace, decay) if decoupled else (decay, trace)),
        optax.scale_by_learning_rate(learning_rate),
    )


def update_size_metrics(params: Any, updates: Any) -> dict:
    """How big an optimizer step is, relative to the weights it moves: over the weights weight
    decay applies to (see `weight_decay_mask`),
    - `weight_norm`: their norm, ||w||
    - `update_ratio`: the step's norm relative to theirs, ||update|| / ||w||

    Under BatchNorm a convolution's output doesn't depend on its weights' scale, so it's the
    relative step, not the learning rate, that says how fast such a layer moves; with AdamW's
    weight decay it settles at about sqrt(2 * learning rate * weight decay * (1 - b1) / (1 + b1))
    per step. Comparable across learning rates and weight decays.
    """
    mask = weight_decay_mask(params)

    def squared_norm(tree: Any) -> jax.Array:
        leaves = [
            jnp.sum(jnp.square(x.astype(jnp.float32)))
            for x, m in zip(jax.tree.leaves(tree), jax.tree.leaves(mask), strict=True)
            if m
        ]
        return jnp.sum(jnp.stack(leaves)) if leaves else jnp.zeros(())

    weight_norm = jnp.sqrt(squared_norm(params))
    return {
        "weight_norm": weight_norm,
        "update_ratio": jnp.sqrt(squared_norm(updates)) / weight_norm,
    }


def injected_hyperparams(opt_state: Any) -> dict[str, jax.Array]:
    """The hyperparameters of the `optax.inject_hyperparams` optimizers in `opt_state`, by
    name; none if the optimizer doesn't inject any."""
    hyperparams = {}
    for state in jax.tree.leaves(opt_state, is_leaf=_is_injected):
        if _is_injected(state):
            hyperparams.update(state.hyperparams)
    return hyperparams


def with_hyperparams(opt_state: Any, hyperparams: Mapping[str, Any]) -> Any:
    """`opt_state` with its `optax.inject_hyperparams` optimizers' hyperparameters named in
    `hyperparams` set to those values, each in its array's dtype.

    An injected optimizer keeps its hyperparameters in its state: a restored state would go on
    with its saved values (e.g. its learning rate and weight decay), whatever the new run's
    optimizer was built with (see `Trainer`, which sets them to its own)."""

    def set_values(x: Any) -> Any:
        if not _is_injected(x):
            return x
        return x._replace(
            hyperparams={
                name: jnp.asarray(hyperparams[name], dtype=jnp.asarray(value).dtype)
                if name in hyperparams
                else value
                for name, value in x.hyperparams.items()
            }
        )

    return jax.tree.map(set_values, opt_state, is_leaf=_is_injected)
