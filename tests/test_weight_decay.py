from typing import cast

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

from turbozero.training.train import sgdw, update_size_metrics, weight_decay_mask


class TinyNet(eqx.Module):
    """A convolution without a bias, a BatchNorm and a linear layer with one."""

    conv: eqx.nn.Conv2d
    norm: eqx.nn.BatchNorm
    linear: eqx.nn.Linear

    def __init__(self, key):
        conv_key, linear_key = jax.random.split(key)
        self.conv = eqx.nn.Conv2d(2, 4, 3, padding=1, use_bias=False, key=conv_key)
        self.norm = eqx.nn.BatchNorm(4, axis_name="batch", mode="batch")
        self.linear = eqx.nn.Linear(4 * 3 * 3, 5, key=linear_key)

    def __call__(self, x, state):
        x, state = self.norm(self.conv(x), state)
        return self.linear(x.ravel()), state


def net_params():
    """The params of a small network, as the trainer optimizes them."""
    net, _ = eqx.nn.make_with_state(TinyNet)(jax.random.PRNGKey(0))
    return eqx.filter(net, eqx.is_inexact_array)


def by_path(tree) -> dict[str, jax.Array]:
    return {
        jax.tree_util.keystr(path): x
        for path, x in jax.tree_util.tree_leaves_with_path(tree)
    }


def test_the_mask_selects_the_convolution_and_linear_weights():
    mask = by_path(weight_decay_mask(net_params()))

    assert {path for path, decayed in mask.items() if decayed} == {
        ".conv.weight",
        ".linear.weight",
    }
    # the rest: the linear layer's bias and the BatchNorm's scale and offset
    assert {path for path, decayed in mask.items() if not decayed} == {
        ".linear.bias",
        ".norm.weight",
        ".norm.bias",
    }


def test_adamw_decays_the_masked_params_only():
    params = net_params()
    # BatchNorm starts with scale 1 and offset 0: make every param nonzero, to see it decay
    params = jax.tree.map(lambda x: x + 0.5, params)
    optimizer = optax.inject_hyperparams(optax.adamw, static_args=("mask",))(
        learning_rate=0.1, weight_decay=0.5, mask=weight_decay_mask
    )

    # with no gradient, Adam moves nothing, and only the weight decay is left
    zeros = jax.tree.map(jnp.zeros_like, params)
    updates, _ = optimizer.update(zeros, optimizer.init(params), params)
    stepped = optax.apply_updates(params, updates)

    mask = by_path(weight_decay_mask(params))
    for path, before in by_path(params).items():
        expected = before * (1 - 0.1 * 0.5) if mask[path] else before
        np.testing.assert_allclose(by_path(stepped)[path], expected, rtol=1e-6)


def test_update_size_is_the_step_relative_to_the_decayed_weights():
    params = {"conv": jnp.full((2, 2), 3.0), "bias": jnp.full((4,), 100.0)}
    updates = {"conv": jnp.full((2, 2), 0.3), "bias": jnp.full((4,), 50.0)}

    metrics = update_size_metrics(params, updates)

    # the bias isn't decayed, so it counts for neither: ||conv|| = 6, ||its update|| = 0.6
    np.testing.assert_allclose(metrics["weight_norm"], 6.0, rtol=1e-6)
    np.testing.assert_allclose(metrics["update_ratio"], 0.1, rtol=1e-6)


def sgd_steps(decoupled, grads, params, steps=2):
    """`params` after `steps` steps of `sgdw` (lr 0.1, momentum 0.5, decay 0.2) on `grads`."""
    optimizer = optax.inject_hyperparams(sgdw, static_args=("mask", "decoupled"))(
        learning_rate=0.1,
        momentum=0.5,
        weight_decay=0.2,
        decoupled=decoupled,
        mask=weight_decay_mask,
    )
    state = optimizer.init(params)
    for _ in range(steps):
        updates, state = optimizer.update(grads, state, params)
        params = optax.apply_updates(params, updates)
    return params


@pytest.mark.parametrize("decoupled", [False, True])
def test_sgd_decays_the_masked_params_with_momentum(decoupled):
    params = {"w": jnp.full((2, 2), 1.0), "b": jnp.full((2,), 1.0)}
    grads = {"w": jnp.full((2, 2), 0.5), "b": jnp.full((2,), 0.5)}

    stepped = cast(dict, sgd_steps(decoupled, grads, params))

    # by hand: m <- 0.5 m + g (+ 0.2 w for L2); w <- w - 0.1 (m (+ 0.2 w decoupled))
    def by_hand(w, decayed):
        m = 0.0
        for _ in range(2):
            if decoupled:
                m = 0.5 * m + 0.5
                w = w - 0.1 * (m + (0.2 * w if decayed else 0.0))
            else:
                m = 0.5 * m + 0.5 + (0.2 * w if decayed else 0.0)
                w = w - 0.1 * m
        return w

    np.testing.assert_allclose(stepped["w"], by_hand(1.0, True), rtol=1e-6)
    # the bias isn't decayed: both kinds just follow the gradient
    np.testing.assert_allclose(stepped["b"], by_hand(1.0, False), rtol=1e-6)
    assert by_hand(1.0, True) != by_hand(1.0, False)
