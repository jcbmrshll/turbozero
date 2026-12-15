from typing import Any, cast

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

from core.networks.azresnet import AZResnet, AZResnetConfig
from core.training.train import (
    adamw_by_role,
    injected_hyperparams,
    sgdw,
    update_size_metrics,
    weight_decay_mask,
    with_hyperparams,
)


def resnet_params():
    """The params of a small AZResnet, as the trainer optimizes them."""
    net, _ = eqx.nn.make_with_state(AZResnet)(
        AZResnetConfig(policy_head_out_size=5, num_blocks=1, num_channels=4),
        (3, 3, 2),
        key=jax.random.PRNGKey(0),
    )
    return eqx.filter(net, eqx.is_inexact_array)


def by_path(tree) -> dict[str, Any]:
    return {
        jax.tree_util.keystr(path): x
        for path, x in jax.tree_util.tree_leaves_with_path(tree)
    }


def test_the_mask_selects_the_convolution_and_linear_weights():
    mask = by_path(weight_decay_mask(resnet_params()))

    assert {path for path, decayed in mask.items() if decayed} == {
        ".stem_conv.weight",
        ".blocks[0].conv1.weight",
        ".blocks[0].conv2.weight",
        ".heads.policy_conv.weight",
        ".heads.policy_linear.weight",
        ".heads.value_conv.weight",
        ".heads.value_hidden.weight",
        ".heads.value_linear.weight",
    }
    # the rest: the linear layers' biases and the BatchNorms' scales and offsets
    assert {path for path, decayed in mask.items() if not decayed} == {
        ".heads.policy_linear.bias",
        ".heads.value_hidden.bias",
        ".heads.value_linear.bias",
    } | {
        f".{bn}.{param}"
        for bn in (
            "stem_norm",
            "blocks[0].norm1",
            "blocks[0].norm2",
            "heads.policy_norm",
            "heads.value_norm",
        )
        for param in ("weight", "bias")
    }


def test_adamw_decays_the_masked_params_only():
    params = resnet_params()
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


def convnext_params() -> Any:
    """The params of a small pooled ConvNeXt AZResnet, every role in it, moved off their
    initial values (zero-started weights, unit scales)."""
    net, _ = eqx.nn.make_with_state(AZResnet)(
        AZResnetConfig(
            policy_head_out_size=10,
            num_blocks=2,
            num_channels=6,
            block="convnext",
            layout="pre",
            expand=2,
            dw_kernel=3,
            pool_every=2,
            pool_channels=2,
            pool_film=True,
            heads="pooled",
            head_channels=3,
            value_pool_norm=True,
            value_head="wdl",
            score_bins=(-1.0, 1.0),
        ),
        (3, 3, 2),
        key=jax.random.PRNGKey(0),
    )
    params = eqx.filter(net, eqx.is_inexact_array)
    rng = np.random.default_rng(0)
    return jax.tree.map(lambda x: x + rng.normal(size=x.shape).astype(x.dtype), params)


def by_role(
    weight_decay=0.5, head_weight_decay=None, norm_weight_decay=0.0, learning_rate=0.1
):
    return optax.inject_hyperparams(
        adamw_by_role, static_args=("head_weight_decay", "norm_weight_decay")
    )(
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        head_weight_decay=head_weight_decay,
        norm_weight_decay=norm_weight_decay,
    )


def plain_adamw(weight_decay=0.5, learning_rate=0.1):
    return optax.inject_hyperparams(optax.adamw, static_args=("mask",))(
        learning_rate=learning_rate, weight_decay=weight_decay, mask=weight_decay_mask
    )


def random_grads(params, seed):
    rng = np.random.default_rng(seed)
    return jax.tree.map(
        lambda x: jnp.asarray(rng.normal(size=x.shape), x.dtype), params
    )


def run_steps(optimizer, params, steps=3, state=None) -> tuple[Any, Any]:
    """`params` and the optimizer's state after `steps` steps on random gradients."""
    state = optimizer.init(params) if state is None else state
    update = jax.jit(optimizer.update)
    for step in range(steps):
        updates, state = update(random_grads(params, step), state, params)
        params = optax.apply_updates(params, updates)
    return params, state


@pytest.mark.parametrize("params", [convnext_params, resnet_params])
def test_by_role_with_the_defaults_is_adamw_to_the_bit(params):
    params = params()
    ours, our_state = run_steps(by_role(), params)
    theirs, their_state = run_steps(plain_adamw(), params)

    assert by_path(ours).keys() == by_path(theirs).keys()
    for path, x in by_path(ours).items():
        np.testing.assert_array_equal(x, by_path(theirs)[path], err_msg=path)
    # the same arrays in the same order: a saved state of one loads into the other
    assert by_path(our_state).keys() == by_path(their_state).keys()
    for a, b in zip(
        jax.tree.leaves(our_state), jax.tree.leaves(their_state), strict=True
    ):
        np.testing.assert_array_equal(a, b)


def test_by_role_decays_each_role_at_its_own_rate():
    params = convnext_params()
    optimizer = by_role(
        weight_decay=0.05,
        head_weight_decay=0.5,
        norm_weight_decay=0.2,
        learning_rate=0.1,
    )

    # with no gradient, Adam moves nothing, and only the weight decay is left
    zeros = jax.tree.map(jnp.zeros_like, params)
    updates, _ = optimizer.update(zeros, optimizer.init(params), params)
    stepped = by_path(optax.apply_updates(params, updates))

    roles = by_path(params.weight_roles())
    rates = {"normalized": 0.05, "unnormalized": 0.5, "norm_scale": 0.2, "other": 0.0}
    assert set(roles.values()) == set(rates)
    for path, before in by_path(params).items():
        np.testing.assert_allclose(
            stepped[path],
            before * (1 - 0.1 * rates[roles[path]]),
            rtol=1e-6,
            err_msg=path,
        )


def test_by_role_on_a_network_without_roles_decays_its_weights_at_weight_decay():
    params = {"w": jnp.full((2, 2), 1.0), "b": jnp.full((2,), 1.0)}
    optimizer = by_role(weight_decay=0.5, head_weight_decay=0.05, norm_weight_decay=0.2)

    zeros = jax.tree.map(jnp.zeros_like, params)
    updates, _ = optimizer.update(zeros, optimizer.init(params), params)
    stepped = cast(dict, optax.apply_updates(params, updates))

    np.testing.assert_allclose(stepped["w"], 1 - 0.1 * 0.5, rtol=1e-6)
    np.testing.assert_allclose(stepped["b"], 1.0)


def test_a_by_role_optimizer_goes_on_from_adamws_state():
    params = convnext_params()
    params, saved = run_steps(plain_adamw(), params)
    optimizer = by_role(weight_decay=0.05, head_weight_decay=0.5)

    # an adamw state, unflattened into this optimizer's, carries its moments on, at this
    # optimizer's hyperparameters (as `Trainer` loads one)
    template = optimizer.init(params)
    state = jax.tree.unflatten(jax.tree.structure(template), jax.tree.leaves(saved))
    state = with_hyperparams(state, injected_hyperparams(template))
    ours, _ = run_steps(optimizer, params, steps=1, state=state)
    # by hand: Adam's step from the saved moments, plus each role's decay
    adam = optax.scale_by_adam()
    adam_state = cast(tuple, saved.inner_state)[0]
    steps, _ = adam.update(random_grads(params, 0), adam_state, params)
    roles = by_path(params.weight_roles())
    rates = {"normalized": 0.05, "unnormalized": 0.5}
    for path, x in by_path(params).items():
        expected = x - 0.1 * (by_path(steps)[path] + rates.get(roles[path], 0.0) * x)
        np.testing.assert_allclose(by_path(ours)[path], expected, rtol=1e-5, atol=1e-6)


def test_update_size_metrics_report_the_heads_norm_and_the_largest_norm_scale():
    params = convnext_params()

    metrics = update_size_metrics(params, params)

    roles = by_path(params.weight_roles())
    leaves = by_path(params)
    heads = [x for p, x in leaves.items() if roles[p] == "unnormalized"]
    scales = [x for p, x in leaves.items() if roles[p] == "norm_scale"]
    np.testing.assert_allclose(
        metrics["head_weight_norm"],
        np.sqrt(sum(np.sum(np.square(x)) for x in heads)),
        rtol=1e-5,
    )
    np.testing.assert_allclose(
        metrics["norm_scale_max"], max(np.max(np.abs(x)) for x in scales), rtol=1e-6
    )
    # without roles, as before
    assert update_size_metrics(
        {"w": jnp.ones((2, 2))}, {"w": jnp.ones((2, 2))}
    ).keys() == {
        "weight_norm",
        "update_ratio",
    }
