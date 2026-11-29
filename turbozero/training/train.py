from collections.abc import Mapping
from typing import Any

import jax
import jax.numpy as jnp
import optax


def weight_decay_mask(params: Any) -> Any:
    """Marks the arrays of 2 or more dimensions (weight matrices, convolution
    kernels) for weight decay, leaving out biases and normalization layers'
    scales and offsets. A bias shaped (channels, 1, 1), as equinox's
    convolutions keep theirs, is marked too.

    Pass it as optax's `mask`, e.g. `optax.adamw(learning_rate, weight_decay,
    mask=weight_decay_mask)`. Under `optax.inject_hyperparams`, name `mask` in
    `static_args`, or it's taken for a schedule.
    """
    return jax.tree.map(lambda x: x.ndim >= 2, params)


def sgdw(
    learning_rate: optax.ScalarOrSchedule,
    momentum: float = 0.9,
    weight_decay: float = 0.0,
    decoupled: bool = False,
    mask: Any = None,
) -> optax.GradientTransformation:
    """SGD with heavy-ball momentum and weight decay, as AlphaZero and KataGo
    trained: m <- momentum * m + g, then w <- w - learning_rate * m.

    The decay adds `weight_decay * w` to g before momentum (L2, AlphaZero's and
    KataGo's), or with `decoupled` to m after it, as AdamW does:
    w <- w - learning_rate * (m + weight_decay * w). Under
    `optax.inject_hyperparams`, name `mask` and `decoupled` in `static_args`.
    """
    decay = optax.add_decayed_weights(weight_decay, mask)
    trace = optax.trace(decay=momentum)
    return optax.chain(
        *((trace, decay) if decoupled else (decay, trace)),
        optax.scale_by_learning_rate(learning_rate),
    )


def update_size_metrics(params: Any, updates: Any) -> dict:
    """Measures an optimizer step against the weights it moves, over those
    `weight_decay_mask` selects: `weight_norm` is ||w|| and `update_ratio` is
    ||update|| / ||w||.

    A layer followed by a normalization doesn't depend on its weights' scale,
    so the relative step, not the learning rate, says how fast it moves:
    `update_ratio` is comparable across learning rates and weight decays.
    Under AdamW's decay it has been observed to settle near
    sqrt(2 * learning_rate * weight_decay * (1 - b1) / (1 + b1)).
    """
    mask = jax.tree.leaves(weight_decay_mask(params))

    def squared_norm(tree: Any) -> jax.Array:
        leaves = jax.tree.leaves(tree)
        squares = [
            jnp.sum(jnp.square(x.astype(jnp.float32)))
            for x, m in zip(leaves, mask, strict=True)
            if m
        ]
        return jnp.sum(jnp.stack(squares))

    weight_norm = jnp.sqrt(squared_norm(params))
    return {
        "weight_norm": weight_norm,
        "update_ratio": jnp.sqrt(squared_norm(updates)) / weight_norm,
    }


def is_injected(x: Any) -> bool:
    return isinstance(
        x, optax.InjectHyperparamsState | optax.InjectStatefulHyperparamsState
    )


def injected_hyperparams(opt_state: Any) -> dict[str, jax.Array]:
    """Collects the hyperparameters of every `optax.inject_hyperparams`
    optimizer in `opt_state` by name, e.g. to record them with a run. Empty if
    nothing is injected.
    """
    return {
        name: value
        for state in jax.tree.leaves(opt_state, is_leaf=is_injected)
        if is_injected(state)
        for name, value in state.hyperparams.items()
    }


def with_hyperparams(opt_state: Any, hyperparams: Mapping[str, Any]) -> Any:
    """Sets the `optax.inject_hyperparams` hyperparameters in `opt_state` that
    `hyperparams` names to its values, each cast to the dtype it had. Names
    `opt_state` doesn't have are ignored.

    An injected optimizer keeps its hyperparameters in its state, so a restored
    state goes on with the values it was saved with, whatever the optimizer it's
    restored into was built with: this is how a run branched from a saved state
    takes new ones, e.g. a lower learning rate.
    """

    def set_values(x: Any) -> Any:
        if not is_injected(x):
            return x
        return x._replace(
            hyperparams={
                name: jnp.asarray(hyperparams[name], dtype=value.dtype)
                if name in hyperparams
                else value
                for name, value in x.hyperparams.items()
            }
        )

    return jax.tree.map(set_values, opt_state, is_leaf=is_injected)
