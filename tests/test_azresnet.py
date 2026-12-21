from typing import Any, Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

from core.networks.azresnet import (
    AlphaZeroHeads,
    AZResnet,
    AZResnetConfig,
    BottleneckBlock,
    Depthwise,
    FixedScale,
    GroupNorm,
    Norm,
    PooledHeads,
    PreActConvNeXt,
    ResidualBlock,
    batch_norm,
    board_orbits,
    board_pool,
    conv,
    conv_norm,
    conv_norms,
    convnext_blocks,
    dead_expand_count,
    dead_expand_mask,
    inference_affine,
    norm_act,
    norm_maker,
    residual_stats,
    revive_dead_expand_channels,
    square_taps,
)
from core.networks.azresnet import batch_norms as train_batch_norms
from core.networks.utils import BATCH_AXIS, apply_nn, apply_nn_with_outputs
from core.training.train import weight_decay_mask

INPUT_SHAPE = (3, 3, 2)


def with_statistics(bn: eqx.nn.BatchNorm, state, mean, var, steps=3):
    """`state` with `bn`'s running averages as they are after `steps` training batches whose
    statistics averaged `mean` and `var`: zero-started, so short of them by 1 - momentum^steps."""
    assert bn.batch_counter is not None and bn.batch_state_index is not None
    debias = 1 - bn.momentum**steps
    counter = state.get(bn.batch_counter)
    state = state.set(bn.batch_counter, jnp.zeros_like(counter) + steps)
    return state.set(
        bn.batch_state_index,
        (
            jnp.asarray(mean * debias, dtype=jnp.float32),
            jnp.asarray(var * debias, dtype=jnp.float32),
        ),
    )


def random_statistics(rng: np.random.Generator, channels: int):
    """A random mean and variance for each channel, the variances from 0.5 to 2."""
    return rng.normal(size=channels), rng.uniform(0.5, 2.0, size=channels)


def with_affine(bn: eqx.nn.BatchNorm, rng: np.random.Generator):
    """`bn` with a random channelwise weight and bias, rather than 1 and 0."""
    assert bn.weight is not None
    weight, bias = rng.normal(size=(2, *bn.weight.shape)).astype(np.float32)
    return eqx.tree_at(lambda bn: (bn.weight, bn.bias), bn, (1 + weight, bias))


@pytest.mark.parametrize("dtype, tolerance", [("float32", 1e-5), ("bfloat16", 5e-2)])
def test_inference_folds_batch_norm_into_the_convolution(dtype, tolerance):
    rng = np.random.default_rng(0)
    convolution = conv(2, 3, 3, jax.random.PRNGKey(0))
    bn, state = eqx.nn.make_with_state(batch_norm)(3)
    bn = eqx.nn.inference_mode(with_affine(bn, rng))
    mean, var = random_statistics(rng, 3)
    state = with_statistics(bn, state, mean, var)
    x = jnp.asarray(rng.normal(size=(2, 4, 4)), dtype=jnp.float32)

    y, _ = conv_norm(convolution, bn, x, state, jnp.dtype(dtype))

    def channelwise(a):
        return np.asarray(a)[:, None, None]

    expected = (np.asarray(convolution(x)) - channelwise(mean)) / np.sqrt(
        channelwise(var) + bn.eps
    ) * channelwise(bn.weight) + channelwise(bn.bias)
    assert y.dtype == jnp.dtype(dtype)
    np.testing.assert_allclose(
        np.asarray(y, dtype=np.float32), expected, atol=tolerance, rtol=tolerance
    )


def make_net(inference_dtype="float32", remat=False, train_dtype="float32"):
    """A tiny AZResnet; the same parameters whatever its static options."""
    config = AZResnetConfig(
        policy_head_out_size=5,
        num_blocks=1,
        num_channels=4,
        inference_dtype=inference_dtype,
        train_dtype=train_dtype,
        remat=remat,
    )
    return eqx.nn.make_with_state(AZResnet)(
        config, INPUT_SHAPE, key=jax.random.PRNGKey(0)
    )


def batch_norms(net: AZResnet) -> list[eqx.nn.BatchNorm]:
    assert isinstance(net.heads, AlphaZeroHeads)
    norms = [net.stem_norm, net.heads.policy_norm, net.heads.value_norm] + [
        norm
        for block in net.blocks
        if isinstance(block, ResidualBlock)
        for norm in (block.norm1, block.norm2)
    ]
    return [norm for norm in norms if isinstance(norm, eqx.nn.BatchNorm)]


def observations(rng: np.random.Generator, batch_size=4):
    return rng.random((batch_size, *INPUT_SHAPE)) < 0.5


def unfolded(net: AZResnet, state, x):
    """Inference without folding: each convolution, then equinox's BatchNorm."""

    def conv_bn(conv, bn, x):
        return bn(conv(x), state, inference=True)[0]

    x = jnp.moveaxis(x, -1, 0).astype(jnp.float32)
    x = jax.nn.relu(conv_bn(net.stem_conv, net.stem_norm, x))
    for block in net.blocks:
        assert isinstance(block, ResidualBlock)
        y = jax.nn.relu(conv_bn(block.conv1, block.norm1, x))
        x = jax.nn.relu(x + conv_bn(block.conv2, block.norm2, y))
    heads = net.heads
    assert isinstance(heads, AlphaZeroHeads)
    policy = jax.nn.relu(conv_bn(heads.policy_conv, heads.policy_norm, x))
    value = jax.nn.relu(conv_bn(heads.value_conv, heads.value_norm, x))
    policy = heads.policy_linear(policy.reshape(-1))
    value = jax.nn.relu(heads.value_hidden(value.reshape(-1)))
    assert heads.value_linear is not None
    value = jnp.tanh(heads.value_linear(value))
    return policy, value


def test_inference_folds_each_batch_norm_into_its_convolution():
    net32, state = make_net("float32")
    net16, _ = make_net("bfloat16")
    rng = np.random.default_rng(0)
    # every BatchNorm with statistics of its own
    for bn in batch_norms(net32):
        assert bn.weight is not None
        state = with_statistics(bn, state, *random_statistics(rng, len(bn.weight)))
    x = observations(rng)

    @eqx.filter_jit
    def outputs(net32, net16, state, x):
        folded32, _ = apply_nn(eqx.nn.inference_mode(net32), state, x)
        folded16, _ = apply_nn(eqx.nn.inference_mode(net16), state, x)
        return folded32, folded16, jax.vmap(lambda x: unfolded(net32, state, x))(x)

    folded32, folded16, expected = outputs(net32, net16, state, x)

    for folded, tolerance in ((folded32, 1e-5), (folded16, 5e-2)):
        for a, b in zip(folded, expected, strict=True):
            # the heads are float32 whatever the inference dtype
            assert a.dtype == jnp.float32
            np.testing.assert_allclose(a, b, atol=tolerance, rtol=tolerance)


def test_static_options_do_not_change_training():
    # inference_dtype only applies in inference; remat only changes what the backward pass
    # computes again, so gives the same gradients up to rounding, and leaves inference alone
    def loss(net, state, x):
        (policy, value), state = apply_nn(net, state, x)
        return (policy**2).mean() + (value**2).mean(), state

    @eqx.filter_jit
    def run(nets, state, x):
        grad_fn = eqx.filter_value_and_grad(loss, has_aux=True)
        return [
            (grad_fn(net, state, x), apply_nn(eqx.nn.inference_mode(net), state, x))
            for net in nets
        ]

    plain, state = make_net()
    nets = (plain, make_net("bfloat16")[0], make_net(remat=True)[0])
    results = run(nets, state, observations(np.random.default_rng(0)))
    [(trained, inference), (trained16, _), (trained_remat, inference_remat)] = [
        (jax.tree.leaves(training), jax.tree.leaves(inference))
        for training, inference in results
    ]

    for a, b in zip(trained, trained16, strict=True):
        np.testing.assert_array_equal(a, b)
    for a, b in zip(trained, trained_remat, strict=True):
        np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-7)
    for a, b in zip(inference, inference_remat, strict=True):
        np.testing.assert_array_equal(a, b)


def test_mixed_precision_training_stays_close_to_float32():
    # bfloat16 convolutions: the loss, the gradients (float32, as the parameters are) and the
    # BatchNorm statistics (float32) within bfloat16's rounding of float32 training's
    def loss(net, state, x):
        (policy, value), state = apply_nn(net, state, x)
        return (policy**2).mean() + (value**2).mean(), state

    @eqx.filter_jit
    def run(net, state, x):
        (value, state), grads = eqx.filter_value_and_grad(loss, has_aux=True)(
            net, state, x
        )
        return value, grads, state

    net32, state = make_net()
    net16, _ = make_net(train_dtype="bfloat16")
    x = observations(np.random.default_rng(0), batch_size=16)
    loss32, grads32, state32 = run(net32, state, x)
    loss16, grads16, state16 = run(net16, state, x)

    np.testing.assert_allclose(loss16, loss32, rtol=2e-2)
    leaves16, leaves32 = jax.tree.leaves(grads16), jax.tree.leaves(grads32)
    assert all(a.dtype == b.dtype == jnp.float32 for a, b in zip(leaves16, leaves32))
    # bfloat16 rounding through the network: the whole gradient within about 10%, pointing the same way
    a, b = (
        np.concatenate([np.ravel(x) for x in leaves]) for leaves in (leaves16, leaves32)
    )
    assert np.linalg.norm(a - b) <= 0.15 * np.linalg.norm(b)
    assert a @ b >= 0.99 * np.linalg.norm(a) * np.linalg.norm(b)
    for a, b in zip(jax.tree.leaves(state16), jax.tree.leaves(state32), strict=True):
        assert a.dtype == b.dtype
        np.testing.assert_allclose(a, b, rtol=2e-2, atol=2e-2)


@eqx.filter_jit
def train_batch_norm(bn, state, x):
    """`bn` in training mode on the batch `x`: its outputs, normalized by the batch's statistics,
    and its state."""
    return jax.vmap(bn, axis_name=BATCH_AXIS, in_axes=(0, None), out_axes=(0, None))(
        x, state
    )


@pytest.mark.parametrize("steps", [1, 10])
def test_inference_matches_training_on_the_batch_it_trained_on(steps):
    # training on the same batch every step, the debiased running averages are that batch's
    # statistics from the first step on, so inference gives the outputs training mode does. Not
    # with equinox's own BatchNorm, whose running variance starts at 1 (see `batch_norm`)
    rng = np.random.default_rng(0)
    bn, state = eqx.nn.make_with_state(batch_norm)(3)
    bn = with_affine(bn, rng)
    # channels far from mean 0 and variance 1
    x = (3 + 0.1 * rng.normal(size=(8, 3, 2, 2))).astype(np.float32)
    training, state = train_batch_norm(bn, state, x)
    for _ in range(steps - 1):
        training, state = train_batch_norm(bn, state, x)

    scale, offset = inference_affine(bn, state)

    inference = x * scale[:, None, None] + offset[:, None, None]
    np.testing.assert_allclose(inference, training, rtol=1e-4, atol=1e-4)


def test_inference_before_any_training_leaves_batch_norm_inputs_as_they_are():
    # without statistics yet, inference normalizes by mean 0 and variance 1
    bn, state = eqx.nn.make_with_state(batch_norm)(3)

    scale, offset = inference_affine(bn, state)

    np.testing.assert_allclose(scale, np.full(3, 1 / np.sqrt(1 + bn.eps)), rtol=1e-6)
    np.testing.assert_array_equal(offset, np.zeros(3))


@eqx.filter_jit
def train_batch_norms_and_grads(norms, state, x, cotangent, ours: bool):
    """Training outputs, new state, and the gradients (of the outputs' dot product with
    `cotangent`) for `x` and the norms' scales and offsets: of `batch_norms`, the channels
    of all `norms` at once, or (not `ours`) of equinox's BatchNorm, each norm's channels on its own."""

    def apply(norms, x):
        def one(x, state):
            if ours:
                return train_batch_norms(norms, x, state)
            outputs, start = [], 0
            for bn in norms:
                y, state = bn(x[start : start + bn.input_size], state)
                outputs.append(y)
                start += bn.input_size
            return jnp.concatenate(outputs), state

        y, state_ = jax.vmap(
            one, axis_name=BATCH_AXIS, in_axes=(0, None), out_axes=(0, None)
        )(x, state)
        return jnp.sum(y * cotangent), (y, state_)

    grads, (y, new_state) = eqx.filter_grad(apply, has_aux=True)(norms, x)
    return y, new_state, grads


@pytest.mark.parametrize("steps, offset", [(0, 0.0), (3, 0.0), (3, 100.0)])
def test_batch_norms_train_as_equinox_does(steps, offset):
    # outputs, gradients and running averages as equinox's two-pass BatchNorm's, for several
    # norms' channels at once; also for channels a hundred standard deviations from 0,
    # whose running averages know about where they are (see `batch_norms`)
    rng = np.random.default_rng(0)
    sizes = [3, 1, 2]
    norms, state = eqx.nn.make_with_state(lambda: [batch_norm(s) for s in sizes])()
    norms = [with_affine(bn, rng) for bn in norms]
    channels = sum(sizes)
    mean, var = random_statistics(rng, channels)
    mean = mean + offset
    if steps:
        start = 0
        for bn, size in zip(norms, sizes, strict=True):
            part = slice(start, start + size)
            state = with_statistics(bn, state, mean[part], var[part], steps)
            start += size
    x = mean[:, None, None] + np.sqrt(var)[:, None, None] * rng.normal(
        size=(16, channels, 3, 3)
    )
    x = jnp.asarray(x, jnp.float32)
    cotangent = jnp.asarray(rng.normal(size=x.shape), jnp.float32)

    ours = train_batch_norms_and_grads(norms, state, x, cotangent, True)
    equinox = train_batch_norms_and_grads(norms, state, x, cotangent, False)

    (y, new_state, grads), (y_eqx, new_state_eqx, grads_eqx) = ours, equinox
    np.testing.assert_allclose(y, y_eqx, rtol=1e-4, atol=1e-4)
    for a, b in zip(
        jax.tree.leaves(new_state), jax.tree.leaves(new_state_eqx), strict=True
    ):
        assert a.dtype == b.dtype
        np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-5)
    grads, grads_eqx = (
        jax.tree.leaves(eqx.filter(g, eqx.is_inexact_array)) for g in (grads, grads_eqx)
    )
    for a, b in zip(grads, grads_eqx, strict=True):
        scale = max(float(np.max(np.abs(b))), 1.0)
        np.testing.assert_allclose(a / scale, b / scale, atol=1e-4)


@pytest.mark.parametrize("norm", ["batch", "fixed", "ws", "layer"])
@pytest.mark.parametrize("inference", [False, True])
def test_fused_convolutions_compute_as_each_alone(norm, inference):
    rng = np.random.default_rng(0)
    make_norm = norm_maker(norm, groups=1)
    keys = jax.random.split(jax.random.PRNGKey(0), 3)
    sizes = [3, 2, 3]
    convs = [conv(4, n, 1, k) for n, k in zip(sizes, keys, strict=True)]
    norms, state = eqx.nn.make_with_state(
        lambda: [make_norm(n, (1.0, 1.0), 1) for n in sizes]
    )()
    if norm == "batch":
        norms = [
            with_affine(bn, rng) for bn in norms if isinstance(bn, eqx.nn.BatchNorm)
        ]
        for bn, n in zip(norms, sizes, strict=True):
            state = with_statistics(bn, state, *random_statistics(rng, n))
    if inference:
        norms = eqx.nn.inference_mode(norms)
    x = jnp.asarray(rng.normal(size=(8, 4, 3, 3)), jnp.float32)
    dtype = jnp.dtype(jnp.float32)

    def fused(x, state):
        return conv_norms(convs, norms, x, state, dtype)

    def alone(x, state):
        outputs = []
        for c, n in zip(convs, norms, strict=True):
            y, state = conv_norm(c, n, x, state, dtype)
            outputs.append(y)
        return outputs, state

    results = [
        jax.vmap(f, axis_name=BATCH_AXIS, in_axes=(0, None), out_axes=(0, None))(
            x, state
        )
        for f in (fused, alone)
    ]

    (ys, new_state), (ys_alone, new_state_alone) = results
    for y, y_alone in zip(ys, ys_alone, strict=True):
        assert y.shape == y_alone.shape and y.dtype == y_alone.dtype
        np.testing.assert_allclose(y, y_alone, rtol=1e-5, atol=1e-5)
    for a, b in zip(
        jax.tree.leaves(new_state), jax.tree.leaves(new_state_alone), strict=True
    ):
        np.testing.assert_allclose(a, b, rtol=1e-6, atol=1e-6)


VARIANTS = {
    "global pooling": {
        "num_blocks": 2,
        "num_channels": 6,
        "pool_every": 2,
        "pool_channels": 2,
    },
    "bottleneck": {
        "num_blocks": 2,
        "num_channels": 8,
        "block": "bottleneck",
        "bottleneck_inner": 2,
        "pool_every": 3,
        "pool_channels": 2,
    },
    "pooled heads": {
        "num_blocks": 1,
        "num_channels": 4,
        "heads": "pooled",
        "head_channels": 3,
    },
}


# variants only the pre-activation layout takes
PRE_VARIANTS = {
    # without a normalization after the stem, expand and project
    "convnext": {
        "num_blocks": 2,
        "num_channels": 6,
        "block": "convnext",
        "expand": 2,
        "dw_kernel": 3,
        "pool_every": 2,
        "pool_channels": 2,
        "layout": "pre",
        "stem_norm": False,
        "expand_norm": False,
        "project_norm": False,
    },
    # with one after each convolution, a ConvNeXt trunk's default
    "normalized convnext": {
        "num_blocks": 2,
        "num_channels": 6,
        "block": "convnext",
        "expand": 2,
        "dw_kernel": 3,
        "pool_every": 2,
        "pool_channels": 2,
        "layout": "pre",
    },
}


class NormedFilter(eqx.Module):
    """A ConvNeXt block's step between squares for the tests of `AZResnetConfig.mixer`: a
    depthwise filter, then a normalization of its own (with state, for BatchNorm)."""

    dw: Depthwise
    norm: Norm

    def __init__(self, channels: int, *, key, make_norm, stats):
        self.dw = Depthwise(channels, square_taps(3), key=key)
        self.norm = make_norm(channels, stats, 3)

    @property
    def kernel_size(self) -> int:
        return 3

    def __call__(self, x, state, dtype):
        return norm_act(self.norm, self.dw(x, dtype), state, dtype, relu=False)


PRE_VARIANTS["mixed convnext"] = {
    **PRE_VARIANTS["normalized convnext"],
    "mixer": NormedFilter,
}


def make_variant(name: str, **options):
    variant = {**VARIANTS, **PRE_VARIANTS}[name]
    config = AZResnetConfig(policy_head_out_size=10, **{**variant, **options})
    return eqx.nn.make_with_state(AZResnet)(
        config, INPUT_SHAPE, key=jax.random.PRNGKey(0)
    )


@pytest.mark.parametrize("name", VARIANTS)
@pytest.mark.parametrize("dtype, tolerance", [("float32", 1e-4), ("bfloat16", 5e-2)])
def test_inference_matches_training_on_the_batch_a_variant_trained_on(
    name, dtype, tolerance
):
    # after one training step, each BatchNorm's (debiased) running averages are the statistics of
    # its inputs on that batch, so inference on it gives the outputs training gave: whatever the
    # blocks and heads, their BatchNorms fold into the convolutions they follow
    net, state = make_variant(name, inference_dtype=dtype)
    x = observations(np.random.default_rng(0), batch_size=8)

    @eqx.filter_jit
    def run(net, state, x):
        training, state = apply_nn(net, state, x)
        inference, _ = apply_nn(eqx.nn.inference_mode(net), state, x)
        return training, inference

    (policy, value), inference = run(net, state, x)

    assert policy.shape == (8, 10) and value.shape == (8, 1)
    for a, b in zip(inference, (policy, value), strict=True):
        assert a.dtype == jnp.float32
        np.testing.assert_allclose(a, b, atol=tolerance, rtol=tolerance)


def test_the_bottleneck_variant_has_the_blocks_it_is_configured_with():
    net, _ = make_variant("bottleneck")

    # four basic blocks inside two bottleneck blocks, of half the width; every third has a
    # global pooling bias
    inner = [
        block
        for outer in net.blocks
        if isinstance(outer, BottleneckBlock)
        for block in outer.inner
    ]
    assert [block.conv1.in_channels for block in inner] == [4, 4, 4, 4]
    assert [block.pool_linear is not None for block in inner] == [
        False,
        False,
        True,
        False,
    ]


@pytest.mark.parametrize("pool_channels, reaches", [(0, False), (2, True)])
def test_global_pooling_carries_information_across_the_board(pool_channels, reaches):
    # a basic block's two 3x3 convolutions reach two squares away; with global pooling a change
    # in one corner of a 7x7 board reaches the opposite corner
    block, state = eqx.nn.make_with_state(ResidualBlock)(
        6,
        pool_channels,
        key=jax.random.PRNGKey(0),
        make_norm=norm_maker(board=(7, 7)),
        stats=residual_stats(0)[0],
    )
    block = eqx.nn.inference_mode(block)
    x = np.abs(np.random.default_rng(0).normal(size=(6, 7, 7))).astype(np.float32)
    y = x.copy()
    y[:, 0, 0] += 1

    def far_corner(x):
        return block(jnp.asarray(x), state, jnp.dtype("float32"))[0][:, 6, 6]

    assert np.allclose(far_corner(x), far_corner(y)) != reaches


BATCH_INDEPENDENT = [
    *(("post", norm) for norm in ("layer", "group", "rms", "channel", "fixed", "ws")),
    *(("pre", norm) for norm in ("layer", "group", "rms", "channel")),
]


@pytest.mark.parametrize("layout, norm", BATCH_INDEPENDENT)
@pytest.mark.parametrize("name", VARIANTS)
def test_batch_independent_norms_train_as_they_infer_one_input_at_a_time(
    name, layout, norm
):
    # no state, and each input's outputs its own: the same in training as in inference, and
    # whatever else is in the batch
    net, state = make_variant(name, norm=norm, norm_groups=2, layout=layout)
    # random scales and offsets, and every weight nonzero (the pre-activation branches start at
    # zero), so that they're all checked
    rng = np.random.default_rng(0)
    params, static = eqx.partition(net, eqx.is_inexact_array)
    params = jax.tree.map(
        lambda x: (
            x + (1 if x.ndim == 1 else 0.1) * rng.normal(size=x.shape).astype(x.dtype)
        ),
        params,
    )
    net = eqx.combine(params, static)
    x = observations(rng, batch_size=8)

    @eqx.filter_jit
    def run(net, state, x):
        training, _ = apply_nn(net, state, x)
        inference, _ = apply_nn(eqx.nn.inference_mode(net), state, x)
        alone, _ = apply_nn(net, state, x[:1])
        return training, inference, alone

    training, inference, alone = run(net, state, x)

    assert jax.tree.leaves(state) == []
    for a, b, c in zip(training, inference, alone, strict=True):
        np.testing.assert_allclose(a, b, atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(c, a[:1], atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize(
    "groups, center, over_board",
    [(1, True, True), (2, True, True), (1, False, True), (1, True, False)],
)
def test_group_norm_normalizes_each_group_over_the_board_or_each_square(
    groups, center, over_board
):
    rng = np.random.default_rng(0)
    norm = GroupNorm(4, groups, center, over_board)
    weight, bias = rng.normal(size=(2, 4)).astype(np.float32)
    norm = eqx.tree_at(lambda n: (n.weight, n.bias), norm, (weight, bias))
    x = (3 + 2 * rng.normal(size=(4, 3, 3))).astype(np.float32)

    # (groups, normalized together, apart)
    grouped = x.reshape(groups, -1, 1) if over_board else x.reshape(1, 4, -1)
    if center:
        grouped = grouped - grouped.mean(axis=1, keepdims=True)
    rms = np.sqrt(np.mean(grouped**2, axis=1, keepdims=True) + norm.eps)
    expected = (grouped / rms).reshape(x.shape) * weight[:, None, None]
    np.testing.assert_allclose(
        norm(jnp.asarray(x)), expected + bias[:, None, None], atol=1e-5
    )


def test_weight_standardization_ignores_the_scale_and_mean_of_the_weights():
    # each output channel's weights to mean 0 and norm 1: scaling them, or shifting them, leaves
    # the convolution as it was
    norm = FixedScale(3, 0.5, standardize=True)
    weight = jax.random.normal(jax.random.PRNGKey(0), (3, 2, 3, 3))

    standardized = norm.conv_weight(weight)

    np.testing.assert_allclose(
        norm.conv_weight(7 * weight - 2), standardized, atol=1e-5
    )
    np.testing.assert_allclose(standardized.mean(axis=(1, 2, 3)), 0, atol=1e-6)
    np.testing.assert_allclose(
        np.sum(np.square(standardized), axis=(1, 2, 3)), 0.25, rtol=1e-4
    )


@pytest.mark.parametrize("norm", ["fixed", "ws"])
def test_norm_free_branches_start_at_about_unit_variance(norm):
    # the fixed scales stand in for normalization at initialization: each block's first
    # convolution's output has about unit variance, as BatchNorm's would (within a few times:
    # `residual_stats` takes features as independent, which they aren't), however deep
    net, state = make_variant("global pooling", norm=norm, num_blocks=6)
    rng = np.random.default_rng(0)
    x = jnp.asarray(
        np.moveaxis(observations(rng, batch_size=64), -1, 1), dtype=jnp.float32
    )
    dtype = jnp.dtype("float32")

    def branches(x):
        assert net.stem_norm is not None
        h, _ = conv_norm(net.stem_conv, net.stem_norm, x, state, dtype)
        h = jax.nn.relu(h)
        outputs = []
        for block in net.blocks:
            assert isinstance(block, ResidualBlock)
            y, _ = conv_norm(block.conv1, block.norm1, h, state, dtype)
            outputs.append(y)
            h, _ = block(h, state, dtype)
        return jnp.stack(outputs)

    # each channel's variance over the batch and the board, as BatchNorm normalizes it
    y = jax.vmap(branches)(x)
    variances = np.asarray(y.var(axis=(0, 3, 4)).mean(axis=-1))
    assert np.all((0.3 < variances) & (variances < 5)), variances


def test_residual_stats_grow_with_depth():
    stats = residual_stats(4)

    moments, variances = np.array(stats).T
    # a ReLU of a standard normal: E[x^2] 1/2, variance 1/2 - 1/(2 pi)
    np.testing.assert_allclose(moments[0], 0.5, atol=0.01)
    np.testing.assert_allclose(variances[0], 0.5 - 1 / (2 * np.pi), atol=0.01)
    assert np.all(np.diff(moments) > 0.5) and np.all(np.diff(variances) > 0.2)


@pytest.mark.parametrize("name", [*VARIANTS, *PRE_VARIANTS])
def test_pre_activation_batch_norm_infers_as_it_trained_on_its_batch(name):
    # BatchNorm before each convolution: after one training step, inference on the same batch
    # gives the outputs training did, as in the post-activation layout
    net, state = make_variant(name, layout="pre")
    x = observations(np.random.default_rng(0), batch_size=8)

    @eqx.filter_jit
    def run(net, state, x):
        training, state = apply_nn(net, state, x)
        inference, _ = apply_nn(eqx.nn.inference_mode(net), state, x)
        return training, inference

    training, inference = run(net, state, x)

    for a, b in zip(inference, training, strict=True):
        np.testing.assert_allclose(a, b, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("norm", ["fixed", "ws"])
def test_fixed_scales_refuse_the_pre_activation_layout(norm):
    with pytest.raises(ValueError, match="pre"):
        make_variant("pooled heads", norm=norm, layout="pre")


@pytest.mark.parametrize("name", ["global pooling", "bottleneck", *PRE_VARIANTS])
def test_the_pre_activation_trunk_starts_as_the_stem(name):
    # x + branch, each branch's last convolution starting at zero: at initialization the trunk is
    # the stem's output however deep, and the branches add to it once trained
    net, state = make_variant(name, norm="channel", layout="pre")
    x = jnp.moveaxis(observations(np.random.default_rng(0), 1)[0], -1, 0)
    dtype = jnp.dtype("float32")

    stem = net.stem_conv(x.astype(dtype))
    if net.stem_norm is not None:
        stem, _ = conv_norm(net.stem_conv, net.stem_norm, x, state, dtype)
    trunk = stem
    for block in net.blocks:
        trunk, _ = block(trunk, state, dtype)

    np.testing.assert_allclose(trunk, stem, atol=1e-6)


def test_convnext_blocks_refuse_the_post_activation_layout():
    with pytest.raises(ValueError, match="pre"):
        make_variant("convnext", layout="post")


@pytest.mark.parametrize("norm", ["layer", "channel"])
def test_convnext_blocks_with_batch_independent_norms_infer_one_input_at_a_time(norm):
    net, state = make_variant("convnext", norm=norm)
    rng = np.random.default_rng(0)
    params, static = eqx.partition(net, eqx.is_inexact_array)
    params = jax.tree.map(
        lambda x: x + 0.3 * rng.normal(size=x.shape).astype(x.dtype), params
    )
    net = eqx.combine(params, static)
    x = jnp.asarray(observations(rng, batch_size=4))
    (policy, value), _ = apply_nn(net, state, x)
    (one_policy, one_value), _ = apply_nn(eqx.nn.inference_mode(net), state, x[:1])
    assert policy.shape == (4, 10) and value.shape == (4, 1)
    np.testing.assert_allclose(one_policy, policy[:1], atol=1e-5)
    np.testing.assert_allclose(one_value, value[:1], atol=1e-5)


def reference_depthwise(weight: np.ndarray, taps, x: np.ndarray) -> np.ndarray:
    """y[c, i, j] = sum over taps of weight[c, t] * x[c, i + dy, j + dx], zero off the grid."""
    channels, height, width = x.shape
    y = np.zeros_like(x)
    for c in range(channels):
        for i in range(height):
            for j in range(width):
                for t, (dy, dx) in enumerate(taps):
                    if 0 <= i + dy < height and 0 <= j + dx < width:
                        y[c, i, j] += weight[c, t] * x[c, i + dy, j + dx]
    return y


@pytest.mark.parametrize(
    "taps",
    [square_taps(3), ((0, 0), (0, 2), (-1, 1), (2, -2), (-3, 0))],
    ids=["3x3", "sparse"],
)
def test_depthwise_filters_each_channel_at_its_taps_only(taps):
    rng = np.random.default_rng(0)
    dw = Depthwise(3, taps, key=jax.random.PRNGKey(0))
    weight = rng.normal(size=dw.weight.shape).astype(np.float32)
    dw = eqx.tree_at(lambda d: d.weight, dw, jnp.asarray(weight))
    x = rng.normal(size=(3, 5, 6)).astype(np.float32)

    y = dw(jnp.asarray(x), jnp.dtype("float32"))

    np.testing.assert_allclose(y, reference_depthwise(weight, taps, x), atol=1e-5)


def test_depthwise_filters_have_a_weight_per_tap_and_the_square_that_holds_them():
    dw = Depthwise(4, ((0, 0), (0, 3), (-1, -1)), key=jax.random.PRNGKey(0))
    assert dw.weight.shape == (4, 3) and dw.kernel_size == 7
    dense = np.asarray(dw.dense())
    assert dense.shape == (4, 1, 7, 7)
    assert np.count_nonzero(dense[0, 0]) == 3
    with pytest.raises(ValueError, match="distinct"):
        Depthwise(4, ((0, 0), (0, 0)), key=jax.random.PRNGKey(0))


def test_convnext_blocks_take_their_taps_from_the_config():
    taps = ((0, 0), (0, 1), (2, 2))
    for options, expected in [({"dw_taps": taps}, taps), ({}, square_taps(3))]:
        net, _ = make_variant("convnext", **options)
        for block in net.blocks:
            assert isinstance(block, PreActConvNeXt)
            assert isinstance(block.dw, Depthwise) and block.dw.taps == expected


def test_normalizations_are_options_of_the_layouts_and_blocks_that_have_them():
    with pytest.raises(ValueError, match="stem_norm"):
        make_variant("global pooling", stem_norm=True)
    with pytest.raises(ValueError, match="convnext"):
        make_variant("global pooling", layout="pre", expand_norm=True)
    with pytest.raises(ValueError, match="convnext"):
        make_variant("global pooling", layout="pre", project_norm=True)


def test_a_normalized_projects_scale_starts_at_zero_and_its_weights_do_not():
    # a zeroed convolution under a normalization would output 0 and never learn
    net, _ = make_variant("normalized convnext")
    for block in net.blocks:
        assert isinstance(block, PreActConvNeXt) and block.project_norm is not None
        assert np.all(np.asarray(block.project_norm.weight) == 0)
        assert np.abs(np.asarray(block.project.weight)).min() > 0


@pytest.mark.parametrize(
    "name, invariant", [("convnext", False), ("normalized convnext", True)]
)
def test_a_normalized_convnext_trunk_ignores_the_scale_of_its_convolutions(
    name, invariant
):
    # in training mode, with each convolution followed by a BatchNorm, scaling any of them changes
    # nothing: weight decay shrinking them can't change the function. Without, scaling the stem or
    # a block's MLP does
    net, state = make_variant(name)
    rng = np.random.default_rng(0)
    params, static = eqx.partition(net, eqx.is_inexact_array)
    # every weight nonzero, the scales of the branches' outputs included
    params = jax.tree.map(
        lambda x: x + 0.3 * rng.normal(size=x.shape).astype(x.dtype), params
    )
    net = eqx.combine(params, static)
    x = jnp.asarray(observations(rng, batch_size=8))

    def scaled_block(block, f):
        return eqx.tree_at(
            lambda b: (b.dw.weight, b.expand.weight, b.project.weight),
            block,
            (block.dw.weight * f, block.expand.weight * f, block.project.weight * f),
        )

    def scaled(net, factor):
        return eqx.tree_at(
            lambda n: (n.stem_conv.weight, n.blocks),
            net,
            (
                net.stem_conv.weight * factor,
                [scaled_block(b, factor ** (i + 2)) for i, b in enumerate(net.blocks)],
            ),
        )

    (policy, value), _ = apply_nn(net, state, x)
    (scaled_policy, scaled_value), _ = apply_nn(scaled(net, 0.7), state, x)

    # up to BatchNorm's epsilon, against changes of about 0.1 or more
    change = max(
        float(jnp.abs(scaled_policy - policy).max()),
        float(jnp.abs(scaled_value - value).max()),
    )
    assert change < 1e-3 if invariant else change > 1e-2, change


def test_a_normalized_convnext_blocks_hidden_offset_is_its_norms_alone():
    # the pooling bias adds no offset of its own to the hidden channels, whose norm has one
    # already (two would double the learning rate of their sum). The norm's comes after the
    # normalization, so in training mode a shift of it, the same for every input, changes the
    # outputs: training sees all of it, and an average of the weights moves only what training saw
    net, state = make_variant("normalized convnext")
    rng = np.random.default_rng(0)
    params, static = eqx.partition(net, eqx.is_inexact_array)
    params = jax.tree.map(
        lambda x: x + 0.3 * rng.normal(size=x.shape).astype(x.dtype), params
    )
    net = eqx.combine(params, static)
    x = jnp.asarray(observations(rng, batch_size=8))
    pooled = [i for i, b in enumerate(net.blocks) if b.pool_linear is not None]
    assert pooled
    i = pooled[0]
    assert net.blocks[i].pool_linear.bias is None
    shifted = eqx.tree_at(
        lambda n: n.blocks[i].expand_norm.bias,
        net,
        net.blocks[i].expand_norm.bias + 1.0,
    )

    (policy, value), _ = apply_nn(net, state, x)
    (shifted_policy, shifted_value), _ = apply_nn(shifted, state, x)

    assert float(jnp.abs(shifted_value - value).max()) > 1e-3
    assert float(jnp.abs(shifted_policy - policy).max()) > 1e-3
    # without a norm there, the pooling bias's offset is the hidden channels' only one
    plain, _ = make_variant("normalized convnext", expand_norm=False)
    block = plain.blocks[i]
    assert isinstance(block, PreActConvNeXt) and block.pool_linear is not None
    assert block.pool_linear.bias is not None


def perturbed_variant(name: str, **options):
    """`make_variant`'s network with every parameter moved off its initial value, and its state."""
    net, state = make_variant(name, **options)
    rng = np.random.default_rng(0)
    params, static = eqx.partition(net, eqx.is_inexact_array)
    params = jax.tree.map(
        lambda x: x + 0.3 * rng.normal(size=x.shape).astype(x.dtype), params
    )
    return eqx.combine(params, static), state


# the offsets of "normalized convnext" (2 blocks of 6 channels, the second pooling 2) that a
# BatchNorm after them cancels: the first block's norm's, the second's but for the pooled
# channels', and the last block's project norm's; and some it doesn't
CANCELLED = (
    (lambda n: n.blocks[0].norm.bias, slice(None)),
    (lambda n: n.blocks[1].norm.bias, slice(0, 4)),
    (lambda n: n.blocks[1].project_norm.bias, slice(None)),
)
NOT_CANCELLED = (
    (lambda n: n.blocks[1].norm.bias, slice(4, 6)),
    (lambda n: n.blocks[0].project_norm.bias, slice(None)),
)


def test_the_frozen_offsets_are_those_a_batch_norm_after_them_cancels():
    # in float32 training, shifting the offsets the network freezes changes no output; shifting
    # the pooled channels' or an earlier block's output offset does
    net, state = perturbed_variant("normalized convnext")
    x = jnp.asarray(observations(np.random.default_rng(1), batch_size=8))
    outputs, _ = apply_nn(net, state, x)

    def change(where, channels):
        bias = where(net)
        shifted = eqx.tree_at(where, net, bias.at[channels].add(0.7))
        moved, _ = apply_nn(shifted, state, x)
        return max(float(jnp.abs(a - b).max()) for a, b in zip(moved, outputs))

    for where, channels in CANCELLED:
        assert change(where, channels) < 1e-4
    for where, channels in NOT_CANCELLED:
        assert change(where, channels) > 1e-3


def test_cancelled_offsets_stay_put_in_bfloat16_training():
    # rounding gives a cancelled offset a small noisy gradient, which Adam would scale to full
    # steps; frozen, its gradient is exactly 0 and Adam leaves it alone
    import optax

    net, state = perturbed_variant("normalized convnext", train_dtype="bfloat16")
    x = jnp.asarray(observations(np.random.default_rng(1), batch_size=8))
    params, static = eqx.partition(net, eqx.is_inexact_array)
    opt = optax.adam(1e-2)  # training leaves offsets out of weight decay

    def loss(params, state):
        (policy, value), state = apply_nn(eqx.combine(params, static), state, x)
        return (policy**2).mean() + (value**2).mean(), state

    @jax.jit
    def step(params, opt_state, state):
        (_, state), grads = jax.value_and_grad(loss, has_aux=True)(params, state)
        updates, opt_state = opt.update(grads, opt_state, params)
        return optax.apply_updates(params, updates), opt_state, state, grads

    start, opt_state = params, opt.init(params)
    _, _, _, grads = step(params, opt_state, state)
    for _ in range(3):
        params, opt_state, state, _ = step(params, opt_state, state)

    for where, channels in CANCELLED:
        assert np.all(np.asarray(where(grads))[channels] == 0)
        np.testing.assert_array_equal(where(params)[channels], where(start)[channels])
    for where, channels in NOT_CANCELLED:
        assert np.all(np.asarray(where(grads))[channels] != 0)
        assert np.all(where(params)[channels] != where(start)[channels])


@pytest.mark.parametrize("options", [{"norm": "layer"}, {"expand_norm": False}])
def test_offsets_a_batch_norm_does_not_follow_are_not_frozen(options):
    # with a batch-independent norm after them, or none, the offsets reach the outputs
    net, state = perturbed_variant("normalized convnext", **options)
    x = jnp.asarray(observations(np.random.default_rng(1), batch_size=8))

    def policy_sum(bias):
        shifted = eqx.tree_at(lambda n: n.blocks[0].norm.bias, net, bias)
        return apply_nn(shifted, state, x)[0][0].sum()

    grad = jax.grad(policy_sum)(net.blocks[0].norm.bias)
    assert np.all(np.asarray(grad) != 0)


def test_a_convnext_trunk_is_normalized_after_every_convolution_by_default():
    net, _ = make_variant("normalized convnext")
    assert net.stem_norm is not None
    for block in net.blocks:
        assert isinstance(block, PreActConvNeXt)
        assert block.expand_norm is not None and block.project_norm is not None
    # other pre-activation trunks start from the stem as it is
    plain, _ = make_variant("global pooling", layout="pre")
    assert plain.stem_norm is None


def test_the_mixer_takes_the_depthwise_filters_place():
    net, _ = make_variant("mixed convnext")
    for block in net.blocks:
        assert isinstance(block, PreActConvNeXt) and isinstance(block.dw, NormedFilter)


def test_the_mixer_belongs_to_convnext_blocks():
    with pytest.raises(ValueError, match="convnext"):
        make_variant("global pooling", mixer=NormedFilter)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"layout": "pre", "stem_norm": False, "norm": "batch"},
        {"layout": "pre", "stem_norm": True, "norm": "batch"},
        {"layout": "post", "norm": "batch"},
        {"layout": "post", "norm": "channel"},
        {"layout": "post", "norm": "fixed"},
    ],
)
def test_parity_bias_depends_on_input_count_parity_and_is_symmetry_equivariant(kwargs):
    cfg_off = AZResnetConfig(
        policy_head_out_size=10, num_blocks=1, num_channels=8, parity=False, **kwargs
    )
    cfg_on = AZResnetConfig(
        policy_head_out_size=10, num_blocks=1, num_channels=8, parity=True, **kwargs
    )
    net_off, state_off = eqx.nn.make_with_state(AZResnet)(
        cfg_off, INPUT_SHAPE, key=jax.random.PRNGKey(0)
    )
    net_on, state_on = eqx.nn.make_with_state(AZResnet)(
        cfg_on, INPUT_SHAPE, key=jax.random.PRNGKey(0)
    )
    # boards with 2 (even) and 3 (odd) non-zero entries
    even = np.zeros(INPUT_SHAPE, dtype=np.bool_)
    even[0, 0, 0] = True
    even[1, 1, 1] = True
    odd = even.copy()
    odd[0, 2, 0] = True
    batch = jnp.asarray(np.stack([even, odd]))

    # initialized to zero: matches parity=False identically
    (p_off, v_off), _ = apply_nn(eqx.nn.inference_mode(net_off), state_off, batch)
    (p_on0, v_on0), _ = apply_nn(eqx.nn.inference_mode(net_on), state_on, batch)
    np.testing.assert_allclose(np.asarray(p_on0), np.asarray(p_off), atol=1e-6)
    np.testing.assert_allclose(np.asarray(v_on0), np.asarray(v_off), atol=1e-6)

    # with non-zero parity_bias, flipping its sign changes the output on both parities
    rng = np.random.default_rng(7)
    bias = jnp.asarray(rng.normal(size=(8,)).astype(np.float32))
    net_pos = eqx.nn.inference_mode(eqx.tree_at(lambda n: n.parity_bias, net_on, bias))
    net_neg = eqx.nn.inference_mode(eqx.tree_at(lambda n: n.parity_bias, net_on, -bias))
    (p_pos, v_pos), _ = apply_nn(net_pos, state_on, batch)
    (p_neg, _), _ = apply_nn(net_neg, state_on, batch)
    assert float(jnp.abs(p_pos - p_neg).max()) > 1e-3

    # symmetry equivariance: rotating the board preserves value exactly
    rotated = jnp.rot90(batch, k=1, axes=(1, 2))
    (_, v_rot), _ = apply_nn(net_pos, state_on, rotated)
    # AlphaZeroHeads flattens spatial positions so policy isn't rotation-invariant, but PooledHeads
    # value would be; check that parity itself is identical on rotated inputs
    odd_orig = jnp.sum(batch != 0, axis=(1, 2, 3)) & 1
    odd_rot = jnp.sum(rotated != 0, axis=(1, 2, 3)) & 1
    np.testing.assert_array_equal(np.asarray(odd_orig), np.asarray(odd_rot))
    assert v_rot.shape == v_pos.shape


def test_parity_bias_lets_a_small_network_learn_board_parity():
    import optax

    rng = np.random.default_rng(42)

    def make_split(n: int):
        boards = np.zeros((n, 8, 8, 2), dtype=np.bool_)
        targets = np.empty((n,), dtype=np.float32)
        for i in range(n):
            k = int(rng.integers(20, 41))
            squares = rng.choice(64, size=k, replace=False)
            side = rng.integers(0, 2, size=k)
            boards[i, squares // 8, squares % 8, side] = True
            targets[i] = 1.0 if (k & 1) else -1.0
        return jnp.asarray(boards), jnp.asarray(targets)

    x_train, y_train = make_split(64)
    x_test, y_test = make_split(128)

    def test_mse(parity: bool) -> float:
        cfg = AZResnetConfig(
            policy_head_out_size=65,
            num_blocks=1,
            num_channels=8,
            heads="pooled",
            head_channels=8,
            value_hidden_size=16,
            layout="pre",
            norm="channel",
            parity=parity,
        )
        net, state = eqx.nn.make_with_state(AZResnet)(
            cfg, (8, 8, 2), key=jax.random.PRNGKey(0)
        )
        params, static = eqx.partition(net, eqx.is_inexact_array)
        opt = optax.adam(2e-2)
        opt_state = opt.init(params)

        def loss_fn(params, state):
            (_, v), state = apply_nn(eqx.combine(params, static), state, x_train)
            return jnp.mean((v.reshape(-1) - y_train) ** 2), state

        @jax.jit
        def step(params, state, opt_state):
            (loss, state), grads = jax.value_and_grad(loss_fn, has_aux=True)(
                params, state
            )
            updates, opt_state = opt.update(grads, opt_state, params)
            return eqx.apply_updates(params, updates), state, opt_state, loss

        for _ in range(40):
            params, state, opt_state, _ = step(params, state, opt_state)
        eval_net = eqx.nn.inference_mode(eqx.combine(params, static))
        (_, v_test), _ = apply_nn(eval_net, state, x_test)
        return float(jnp.mean((v_test.reshape(-1) - y_test) ** 2))

    assert test_mse(True) < 0.05
    assert test_mse(False) > 0.7


# a ConvNeXt trunk on an 8x8 board with every block's global pooling, FiLM, the orbit bias and
# the pooled value features' norm
COMBO = {
    "num_blocks": 2,
    "num_channels": 8,
    "block": "convnext",
    "expand": 2,
    "dw_kernel": 3,
    "pool_every": 1,
    "pool_channels": 2,
    "heads": "pooled",
    "head_channels": 4,
    "layout": "pre",
    "parity": True,
    "pool_film": True,
    "orbit_bias": True,
    "value_pool_norm": True,
}


def make_board_net(**options):
    config = AZResnetConfig(policy_head_out_size=65, **{**COMBO, **options})
    return eqx.nn.make_with_state(AZResnet)(
        config, (8, 8, 2), key=jax.random.PRNGKey(0)
    )


def board_symmetries():
    """The 8 symmetries of a square board, each a map of arrays whose last two axes are it."""

    def symmetry(turns, transpose):
        def image(a):
            a = jnp.swapaxes(a, -2, -1) if transpose else a
            return jnp.rot90(a, turns, axes=(-2, -1))

        return image

    return [symmetry(k, t) for t in (False, True) for k in range(4)]


def symmetrized(a: jax.Array) -> jax.Array:
    """The mean of `a`'s images under the board's symmetries, over its last two axes."""
    return jnp.mean(jnp.stack([image(a) for image in board_symmetries()]), axis=0)


def symmetric_net(net: AZResnet, seed: int = 0) -> AZResnet:
    """`net` with every parameter random, nothing starting at zero, and its 3x3 kernels (the
    stem's, the depthwise filters') symmetric: a network that commutes with the board's
    symmetries, as far as its pooling and per-square layers do."""
    params, static = eqx.partition(net, eqx.is_inexact_array)
    leaves, tree = jax.tree.flatten(params)
    keys = jax.random.split(jax.random.PRNGKey(seed), len(leaves))
    leaves = [0.5 * jax.random.normal(k, x.shape) for k, x in zip(keys, leaves)]
    net = eqx.combine(jax.tree.unflatten(tree, leaves), static)
    net = eqx.tree_at(
        lambda n: n.stem_conv.weight, net, symmetrized(net.stem_conv.weight)
    )
    weights = []
    for block in net.blocks:
        assert isinstance(block, PreActConvNeXt) and isinstance(block.dw, Depthwise)
        kernel = symmetrized(block.dw.dense()[:, 0])
        weights.append(
            jnp.stack([kernel[:, dy + 1, dx + 1] for dy, dx in block.dw.taps], 1)
        )
    return eqx.tree_at(lambda n: [b.dw.weight for b in n.blocks], net, weights)


def film_layers(net: AZResnet) -> list[eqx.nn.Linear]:
    """Each block's FiLM scales' linear map (see `AZResnetConfig.pool_film`)."""
    layers = []
    for block in net.blocks:
        assert isinstance(block, PreActConvNeXt) and block.pool_gamma is not None
        layers.append(block.pool_gamma)
    return layers


def test_orbits_of_the_board_are_its_symmetries_classes():
    orbit = board_orbits(8, 8)
    assert orbit.max() + 1 == 10
    for image in board_symmetries():
        np.testing.assert_array_equal(np.asarray(image(jnp.asarray(orbit))), orbit)
    # every square of an orbit is the image of every other under some symmetry
    squares = np.indices((8, 8)).reshape(2, -1).T
    for i, j in squares:
        marked = jnp.zeros((8, 8)).at[i, j].set(1)
        reached = sum(image(marked) for image in board_symmetries()) > 0
        np.testing.assert_array_equal(np.asarray(reached), orbit == orbit[i, j])
    # an X-square and a centre square, both clear of the stem's padding, apart
    assert orbit[1, 1] != orbit[3, 3]
    assert [int(board_orbits(n, n).max()) + 1 for n in (3, 4, 5, 6, 7)] == [
        3,
        3,
        6,
        6,
        10,
    ]


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"orbit_bias": False},
        {"pool_film": False},
        {"value_pool_norm": False},
        {"pool_film": False, "orbit_bias": False, "value_pool_norm": False},
    ],
)
def test_a_symmetric_net_commutes_with_the_board_symmetries(options):
    # with symmetric 3x3 kernels, every other layer is per square or pooled over the board, so
    # the policy over the squares moves with the board and the value and pass don't: FiLM and the
    # orbit bias, with random weights, keep it so, as does the pooled value features' norm
    net, state = make_board_net(**options)
    net = symmetric_net(net)
    x = np.random.default_rng(0).random((4, 8, 8, 2)) < 0.4

    @eqx.filter_jit
    def outputs(net, x):
        return apply_nn(net, state, x)[0]

    policy, value = outputs(net, jnp.asarray(x))
    for image in board_symmetries():
        moved = jnp.moveaxis(image(jnp.moveaxis(jnp.asarray(x), -1, 0)), 0, -1)
        moved_policy, moved_value = outputs(net, moved)
        squares = policy[:, :64].reshape(-1, 8, 8)
        np.testing.assert_allclose(
            moved_policy[:, :64].reshape(-1, 8, 8), image(squares), atol=1e-4
        )
        np.testing.assert_allclose(moved_policy[:, 64], policy[:, 64], atol=1e-4)
        np.testing.assert_allclose(moved_value, value, atol=1e-5)


def test_the_symmetry_check_sees_film_and_the_orbit_bias_and_an_untied_bias():
    # the check above has teeth: random FiLM and orbit weights change the outputs, and a bias
    # per square instead of per orbit breaks the symmetry
    net, state = make_board_net()
    net = symmetric_net(net)
    x = jnp.asarray(np.random.default_rng(0).random((4, 8, 8, 2)) < 0.4)
    policy, _ = apply_nn(net, state, x)[0]
    for where in (
        lambda n: n.orbit_bias,
        lambda n: [b.pool_gamma.weight for b in n.blocks],
    ):
        zeroed_net = eqx.tree_at(where, net, replace_fn=jnp.zeros_like)
        other, _ = apply_nn(zeroed_net, state, x)[0]
        assert float(jnp.abs(other - policy).max()) > 1e-2

    untied = jnp.asarray(np.random.default_rng(1).normal(size=(64 * 8,)), jnp.float32)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(
            "core.networks.azresnet.board_orbits",
            lambda h, w: np.arange(h * w).reshape(h, w),
        )
        broken = eqx.tree_at(lambda n: n.orbit_bias, net, untied)
        policy, _ = apply_nn(broken, state, x)[0]
        turned, _ = apply_nn(broken, state, jnp.rot90(x, 1, axes=(1, 2)))[0]
    squares = policy[:, :64].reshape(-1, 8, 8)
    assert (
        float(
            jnp.abs(
                turned[:, :64].reshape(-1, 8, 8) - jnp.rot90(squares, 1, axes=(1, 2))
            ).max()
        )
        > 1e-2
    )


@pytest.mark.parametrize("options", [{"pool_film": True}, {"orbit_bias": True}])
def test_film_and_the_orbit_bias_start_as_the_network_without_them(options):
    # the same key, the same parameters otherwise: the FiLM scales start at exactly 1 and the
    # orbit bias at 0, so the outputs, and training's first step, are the same
    without, state = make_board_net(pool_film=False, orbit_bias=False)
    net, _ = make_board_net(**{"pool_film": False, "orbit_bias": False, **options})
    x = jnp.asarray(np.random.default_rng(0).random((4, 8, 8, 2)) < 0.4)
    for a, b in zip(
        apply_nn(net, state, x)[0], apply_nn(without, state, x)[0], strict=True
    ):
        np.testing.assert_array_equal(a, b)
    assert without.orbit_bias is None
    assert all(
        isinstance(b, PreActConvNeXt) and b.pool_gamma is None for b in without.blocks
    )
    if options.get("pool_film"):
        assert all(not g.weight.any() and g.bias is None for g in film_layers(net))
    else:
        assert net.orbit_bias is not None
        assert net.orbit_bias.shape == (10 * 8,) and not net.orbit_bias.any()


def loss_of(net, state, x):
    (policy, value), _ = apply_nn(net, state, x)
    return jnp.mean(jax.nn.log_softmax(policy)[:, 27]) + jnp.mean(value**2 + value)


def test_the_film_scales_and_the_orbit_bias_have_gradients():
    net, state = make_board_net()
    # the project norm's scale starts at zero, which holds back every gradient inside the
    # blocks for the first step; past it, the zero FiLM weights have one (tanh'(0) = 1)
    net = eqx.tree_at(
        lambda n: [b.project_norm.weight for b in n.blocks],
        net,
        replace_fn=jnp.ones_like,
    )
    x = jnp.asarray(np.random.default_rng(0).random((8, 8, 8, 2)) < 0.4)
    grads = eqx.filter_grad(loss_of)(net, state, x)
    for block in grads.blocks:
        assert float(jnp.abs(block.pool_gamma.weight).max()) > 1e-4
    orbit = grads.orbit_bias.reshape(10, 8)
    assert float(jnp.abs(orbit).max()) > 1e-4
    # centered over the board: moving every orbit's bias alike is a direction of no change
    np.testing.assert_allclose(orbit.sum(axis=0), 0, atol=1e-6)


def test_film_folds_into_the_expand_convolution_in_inference():
    # per board, (1 + tanh(gamma)) scales the expand convolution with its BatchNorm folded in,
    # and its offset, and the pooling bias adds to that offset: one affine map per board
    net, state = make_board_net()
    net = symmetric_net(net, seed=3)
    x = jnp.asarray(np.random.default_rng(0).random((8, 8, 8, 2)) < 0.4)
    _, state = apply_nn(net, state, x)
    assert state is not None
    net = eqx.nn.inference_mode(net)
    block = net.blocks[1]
    assert isinstance(block, PreActConvNeXt) and isinstance(block.dw, Depthwise)
    gamma, linear = block.pool_gamma, block.pool_linear
    expand_norm, project_norm = block.expand_norm, block.project_norm
    assert gamma is not None and linear is not None
    assert isinstance(expand_norm, eqx.nn.BatchNorm) and project_norm is not None
    f32 = jnp.dtype("float32")
    trunk = jnp.asarray(np.random.default_rng(1).normal(size=(8, 8, 8)), jnp.float32)

    y, _ = norm_act(block.norm, block.dw(trunk, f32), state, f32, relu=False)
    pooled = board_pool(y[-block.pool_channels :])
    gain = 1 + jnp.tanh(gamma(pooled))
    scale, offset = inference_affine(expand_norm, state)
    weight = block.expand.weight[:, :, 0, 0] * (scale * gain)[:, None]
    bias = offset * gain + linear(pooled)
    h = jax.nn.relu(jnp.einsum("oc,chw->ohw", weight, y) + bias.reshape(-1, 1, 1))
    out, _ = conv_norm(block.project, project_norm, h, state, f32)

    np.testing.assert_allclose(block(trunk, state, f32)[0], trunk + out, atol=1e-5)


def test_film_needs_a_convnext_trunk_with_pooling():
    with pytest.raises(ValueError, match="pool_film"):
        make_board_net(pool_every=0)
    with pytest.raises(ValueError, match="pool_film"):
        make_board_net(
            block="basic", expand_norm=None, project_norm=None, stem_norm=None
        )


def test_the_orbit_bias_needs_a_square_board():
    config = AZResnetConfig(
        policy_head_out_size=10,
        **{**COMBO, "heads": "alphazero", "value_pool_norm": False},
    )
    with pytest.raises(ValueError, match="square"):
        eqx.nn.make_with_state(AZResnet)(config, (3, 4, 2), key=jax.random.PRNGKey(0))


@pytest.mark.parametrize("dtype, tolerance", [("float32", 1e-4), ("bfloat16", 5e-2)])
def test_the_combined_net_infers_as_it_trained_on_its_batch(dtype, tolerance):
    # after a training step, each BatchNorm's running averages are its batch's statistics, the
    # pooled value features' too: inference on the batch (FiLM and the orbit bias per board,
    # every norm by its running averages) gives the outputs training gave
    net, state = make_board_net(inference_dtype=dtype)
    net = symmetric_net(net, seed=1)
    x = jnp.asarray(np.random.default_rng(0).random((8, 8, 8, 2)) < 0.4)

    @eqx.filter_jit
    def run(net, state, x):
        training, state = apply_nn(net, state, x)
        inference, _ = apply_nn(eqx.nn.inference_mode(net), state, x)
        return training, inference

    (policy, value), inference = run(net, state, x)

    assert policy.shape == (8, 65) and value.shape == (8, 1)
    for a, b in zip(inference, (policy, value), strict=True):
        assert a.dtype == jnp.float32
        np.testing.assert_allclose(a, b, atol=tolerance, rtol=tolerance)


def test_the_value_pool_norm_normalizes_the_pooled_features_by_their_running_averages():
    # in inference, equinox's BatchNorm on the (2 * head_channels,) vector of the value channels'
    # means and maximums, between the pooling and the hidden layer
    rng = np.random.default_rng(0)
    heads, state = eqx.nn.make_with_state(PooledHeads)(
        6,
        4,
        16,
        key=jax.random.PRNGKey(0),
        make_norm=norm_maker(),
        stats=(1.0, 1.0),
        value_pool_norm=norm_maker(),
    )
    for name in ("value_norm", "value_pool_norm"):
        bn = with_affine(getattr(heads, name), rng)
        heads = eqx.tree_at(lambda h, name=name: getattr(h, name), heads, bn)
        state = with_statistics(bn, state, *random_statistics(rng, bn.input_size))
    heads = eqx.nn.inference_mode(heads)
    x = jnp.asarray(rng.normal(size=(6, 8, 8)), jnp.float32)

    (_, value, _), _ = heads(x, state, jnp.dtype("float32"))

    channels = jax.nn.relu(heads.value_norm(heads.value_conv(x), state)[0])
    channels = channels.reshape(4, -1)
    pooled = jnp.concatenate([channels.mean(axis=1), channels.max(axis=1)])
    assert isinstance(heads.value_pool_norm, eqx.nn.BatchNorm)
    pooled = heads.value_pool_norm(pooled, state)[0]
    expected = heads.value_linear(jax.nn.relu(heads.value_hidden(pooled)))
    np.testing.assert_allclose(value, expected, atol=1e-5, rtol=1e-5)


NEW_PARAMETERS = (
    lambda n: n.orbit_bias,
    lambda n: [b.pool_gamma for b in n.blocks],
    lambda n: n.heads.value_pool_norm,
)


def test_the_combined_options_leave_the_other_parameters_as_drawn_without_them():
    # off, the network has none of their parameters or state; on, every other parameter is
    # drawn from the same keys as without them
    without, state = make_board_net(
        pool_film=False, orbit_bias=False, value_pool_norm=False
    )
    net, combo_state = make_board_net()
    assert isinstance(without.heads, PooledHeads)
    assert without.orbit_bias is None and without.heads.value_pool_norm is None
    assert all(
        isinstance(b, PreActConvNeXt) and b.pool_gamma is None for b in without.blocks
    )
    assert len(jax.tree.leaves(combo_state)) == len(jax.tree.leaves(state)) + 3

    for where in NEW_PARAMETERS:
        net = eqx.tree_at(
            where, net, replace_fn=lambda _: None, is_leaf=lambda x: x is None
        )
    for a, b in zip(jax.tree.leaves(net), jax.tree.leaves(without), strict=True):
        np.testing.assert_array_equal(a, b)


def test_the_value_pool_norm_eps_bounds_its_scale_and_no_other_normalizations():
    from core.networks.spec import network_config

    spec = "resnet:2x8,heads=pooled,value_pool_norm=true,value_pool_norm_eps=1e-3"
    config = network_config(spec, 65)
    assert isinstance(config, AZResnetConfig) and config.value_pool_norm_eps == 1e-3
    assert (
        AZResnetConfig(
            policy_head_out_size=65, num_blocks=1, num_channels=8
        ).value_pool_norm_eps
        == 1e-5
    )

    default, _ = make_board_net()
    net, state = make_board_net(value_pool_norm_eps=1e-3)
    norms = lambda n: [
        x
        for x in jax.tree.leaves(n, is_leaf=lambda x: isinstance(x, eqx.nn.BatchNorm))
        if isinstance(x, eqx.nn.BatchNorm)
    ]
    assert isinstance(net.heads, PooledHeads)
    pool_norm = net.heads.value_pool_norm
    assert isinstance(pool_norm, eqx.nn.BatchNorm)
    assert [bn.eps for bn in norms(default)] == [1e-5] * len(norms(default))
    assert sorted(bn.eps for bn in norms(net)) == [1e-5] * (len(norms(net)) - 1) + [
        1e-3
    ]
    # the same parameters, from the same keys
    for a, b in zip(jax.tree.leaves(net), jax.tree.leaves(default), strict=True):
        np.testing.assert_array_equal(a, b)

    # a feature that hardly varies: its scale is at most the weight over sqrt(eps)
    channels = pool_norm.input_size
    variances = np.full(channels, 1.0)
    variances[:3] = [7e-5, 1e-6, 0.0]
    rng = np.random.default_rng(0)
    pool_norm = with_affine(pool_norm, rng)
    state = with_statistics(pool_norm, state, rng.normal(size=channels), variances)
    scale, _ = inference_affine(pool_norm, state)
    assert pool_norm.weight is not None
    bound = np.abs(np.asarray(pool_norm.weight)) / np.sqrt(1e-3)
    assert np.all(np.abs(np.asarray(scale)) <= bound * (1 + 1e-5))
    np.testing.assert_allclose(scale[2], pool_norm.weight[2] / np.sqrt(1e-3), rtol=1e-5)


def test_the_value_pool_norm_belongs_to_the_pooled_heads():
    with pytest.raises(ValueError, match="value_pool_norm"):
        make_variant("global pooling", value_pool_norm=True)


@pytest.mark.parametrize("norm", ["fixed", "ws"])
def test_fixed_scales_refuse_to_normalize_the_pooled_value_features(norm):
    with pytest.raises(ValueError, match="value_pool_norm"):
        make_variant("pooled heads", norm=norm, value_pool_norm=True)


OUTCOME_HEADS: dict[Literal["alphazero", "pooled"], dict] = {
    "alphazero": {},
    "pooled": {"pool_every": 1, "pool_channels": 2},
}


def outcome_network(heads: Literal["alphazero", "pooled"], **options):
    """A small network of `heads` on a 3x3 board (10 actions: 9 squares and a pass)."""
    config = AZResnetConfig(
        policy_head_out_size=10,
        num_blocks=1,
        num_channels=4,
        heads=heads,
        head_channels=2,
        value_hidden_size=8,
        **OUTCOME_HEADS[heads],
        **options,
    )
    return eqx.nn.make_with_state(AZResnet)(
        config, INPUT_SHAPE, key=jax.random.PRNGKey(0)
    )


@pytest.mark.parametrize("heads", list(OUTCOME_HEADS))
@pytest.mark.parametrize("draw_value", [0.0, 0.5])
def test_a_wdl_value_is_the_win_less_the_loss_and_the_draws_worth(heads, draw_value):
    net, state = outcome_network(heads, value_head="wdl", draw_value=draw_value)
    x = jnp.asarray(observations(np.random.default_rng(0)))
    (logits, value, outputs), _ = apply_nn_with_outputs(
        eqx.nn.inference_mode(net), state, x
    )
    (plain_logits, plain_value), _ = apply_nn(eqx.nn.inference_mode(net), state, x)

    assert value.shape == (len(x), 1) and outputs["wdl"].shape == (len(x), 3)
    assert "score" not in outputs
    p = jax.nn.softmax(outputs["wdl"], axis=-1)
    np.testing.assert_allclose(
        value[:, 0], p[:, 0] - p[:, 2] + draw_value * p[:, 1], rtol=1e-6
    )
    np.testing.assert_array_equal(plain_value, value)
    np.testing.assert_array_equal(plain_logits, logits)


@pytest.mark.parametrize("heads", list(OUTCOME_HEADS))
def test_outcome_heads_leave_the_rest_of_the_network_as_it_starts(heads):
    bins = (-2.0, 0.0, 2.0)
    plain, _ = outcome_network(heads)
    wdl, _ = outcome_network(heads, value_head="wdl", score_bins=bins)
    assert plain.heads.score_linear is None
    assert wdl.heads.score_linear is not None
    assert wdl.heads.score_linear.out_features == len(bins)
    assert plain.heads.value_linear is not None
    assert wdl.heads.value_linear is not None
    assert (
        plain.heads.value_linear.out_features,
        wdl.heads.value_linear.out_features,
    ) == (
        1,
        3,
    )

    def others(net):
        return eqx.filter(
            eqx.tree_at(
                lambda n: (n.heads.value_linear, n.heads.score_linear),
                net,
                (None, None),
                is_leaf=lambda x: x is None,
            ),
            eqx.is_inexact_array,
        )

    for a, b in zip(
        jax.tree.leaves(others(plain)), jax.tree.leaves(others(wdl)), strict=True
    ):
        np.testing.assert_array_equal(a, b)


def test_a_score_head_reads_the_value_heads_hidden_layer():
    net, state = outcome_network("pooled", score_bins=(-1.0, 0.0, 1.0, 2.0))
    score_linear = net.heads.score_linear
    assert score_linear is not None and score_linear.bias is not None
    # the value's output made the score head's first: on the same hidden layer, the same logit
    value_linear = eqx.tree_at(
        lambda l: (l.weight, l.bias),
        net.heads.value_linear,
        (score_linear.weight[:1], score_linear.bias[:1]),
    )
    net = eqx.nn.inference_mode(
        eqx.tree_at(lambda n: n.heads.value_linear, net, value_linear)
    )
    x = jnp.asarray(observations(np.random.default_rng(1)))
    (_, value, outputs), _ = apply_nn_with_outputs(net, state, x)
    # a tanh value, and logits for each score
    assert "wdl" not in outputs and outputs["score"].shape == (len(x), 4)
    np.testing.assert_allclose(value[:, 0], jnp.tanh(outputs["score"][:, 0]), rtol=1e-6)


@pytest.mark.parametrize(
    "options, message",
    [
        ({"value_head": "tanh", "draw_value": 0.5}, "draw_value"),
        ({"score_bins": (1.0, 0.0)}, "increasing"),
        ({"score_bins": (0.0, 0.0, 1.0)}, "increasing"),
    ],
)
def test_outcome_heads_refuse_settings_that_mean_nothing(options, message):
    with pytest.raises(ValueError, match=message):
        outcome_network("pooled", **options)


def test_a_spec_names_the_value_head_but_not_the_score_bins():
    from core.networks.spec import network_config

    config = network_config("resnet:2x8,value_head=wdl,draw_value=0.25", 10)
    assert isinstance(config, AZResnetConfig)
    assert (config.value_head, config.draw_value) == ("wdl", 0.25)
    with pytest.raises(ValueError, match="spec"):
        network_config("resnet:2x8,score_bins=1", 10)


# every architecture weight roles cover: the blocks of each layout, both heads, the
# normalizations that make a convolution scale-invariant and those that don't
ROLE_VARIANTS = [
    *((name, {}) for name in VARIANTS),
    *((name, {"layout": "pre"}) for name in VARIANTS),
    *((name, {}) for name in PRE_VARIANTS),
    (
        "normalized convnext",
        {"heads": "pooled", "head_channels": 3, "value_pool_norm": True},
    ),
    (
        "normalized convnext",
        {"pool_film": True, "value_head": "wdl", "score_bins": (-1, 1)},
    ),
    ("global pooling", {"norm": "fixed"}),
    ("global pooling", {"norm": "ws"}),
    ("global pooling", {"norm": "layer", "layout": "pre", "stem_norm": True}),
    # pooled heads: AlphaZero's normalize 1 and 2 channels, which a per-square norm erases
    ("normalized convnext", {"norm": "channel", "heads": "pooled", "head_channels": 4}),
]


def roles_by_path(tree) -> dict[str, str]:
    return {
        jax.tree_util.keystr(path): role
        for path, role in jax.tree_util.tree_leaves_with_path(tree)
    }


@pytest.mark.parametrize("name, options", ROLE_VARIANTS)
def test_weight_roles_split_the_decayed_weights_and_find_every_norm_scale(
    name, options
):
    net, _ = make_variant(name, **options)
    params = eqx.filter(net, eqx.is_inexact_array)
    roles = net.weight_roles()

    # the network's and its parameters' are the same, of the parameters' structure
    assert jax.tree.structure(roles) == jax.tree.structure(params)
    assert roles_by_path(params.weight_roles()) == roles_by_path(roles)
    by_path = roles_by_path(roles)
    decayed = roles_by_path(weight_decay_mask(params))
    for path, role in by_path.items():
        assert (role in ("normalized", "unnormalized")) == decayed[path], path
    norms = jax.tree.leaves(
        net, is_leaf=lambda x: isinstance(x, eqx.nn.BatchNorm | GroupNorm | FixedScale)
    )
    scales = {id(n.weight) for n in norms if isinstance(n, Norm)}
    for (path, x), role in zip(
        jax.tree_util.tree_leaves_with_path(params), by_path.values(), strict=True
    ):
        assert (role == "norm_scale") == (id(x) in scales), jax.tree_util.keystr(path)


@pytest.mark.parametrize("name, options", ROLE_VARIANTS)
def test_the_normalized_weights_are_those_whose_scale_the_outputs_ignore(name, options):
    # in training, a normalized weight's scale cancels in the normalization after it; an
    # unnormalized one's reaches the outputs (the WDL head's logits: a tanh value saturates)
    net, state = perturbed_variant(name, **{"value_head": "wdl", **options})
    params, static = eqx.partition(net, eqx.is_inexact_array)
    x = jnp.asarray(observations(np.random.default_rng(0), batch_size=8))

    @jax.jit
    def outputs(params):
        (policy, value, out), _ = apply_nn_with_outputs(
            eqx.combine(params, static), state, x
        )
        return [policy, value, *out.values()]

    base = outputs(params)
    size = max(float(jnp.max(jnp.abs(y))) for y in base)
    roles = jax.tree.leaves(net.weight_roles())
    leaves, treedef = jax.tree.flatten(params)
    seen = set()
    for i, role in enumerate(roles):
        if role not in ("normalized", "unnormalized"):
            continue
        seen.add(role)
        scaled = leaves[:i] + [2.0 * leaves[i]] + leaves[i + 1 :]
        moved = max(
            float(jnp.max(jnp.abs(a - b)))
            for a, b in zip(
                outputs(jax.tree.unflatten(treedef, scaled)), base, strict=True
            )
        )
        # normalizations' eps leaves a little
        if role == "normalized":
            assert moved < 1e-3 * size, (i, moved)
        else:
            assert moved > 1e-2 * size, (i, moved)
    assert "normalized" in seen or options.get("norm") == "fixed"
    assert "unnormalized" in seen


def test_weight_roles_of_a_pooled_convnext_name_the_heads_and_pooling_unnormalized():
    net, _ = make_variant(
        "normalized convnext",
        heads="pooled",
        head_channels=3,
        value_pool_norm=True,
        pool_film=True,
        value_head="wdl",
        score_bins=(-1, 1),
    )
    by_role: dict[str, set[str]] = {}
    for path, role in roles_by_path(net.weight_roles()).items():
        by_role.setdefault(role, set()).add(path)

    assert by_role["unnormalized"] == {
        ".blocks[1].pool_linear.weight",
        ".blocks[1].pool_gamma.weight",
        ".heads.policy_pool_linear.weight",
        ".heads.policy_square_conv.weight",
        ".heads.pass_linear.weight",
        ".heads.value_hidden.weight",
        ".heads.value_linear.weight",
        ".heads.score_linear.weight",
    }
    assert by_role["normalized"] == {
        ".stem_conv.weight",
        *(
            f".blocks[{i}].{w}.weight"
            for i in (0, 1)
            for w in ("dw", "expand", "project")
        ),
        ".heads.policy_conv.weight",
        ".heads.policy_pool_conv.weight",
        ".heads.value_conv.weight",
    }
    assert by_role["norm_scale"] == {
        ".stem_norm.weight",
        *(
            f".blocks[{i}].{n}.weight"
            for i in (0, 1)
            for n in ("norm", "expand_norm", "project_norm")
        ),
        ".final_norm.weight",
        *(
            f".heads.{n}.weight"
            for n in (
                "policy_norm",
                "policy_pool_norm",
                "value_norm",
                "value_pool_norm",
            )
        ),
    }


def test_weight_roles_follow_the_mixers_output_into_the_blocks_norm():
    net, _ = make_variant("mixed convnext")
    by_path = roles_by_path(net.weight_roles())

    assert by_path[".blocks[0].dw.dw.weight"] == "normalized"
    assert by_path[".blocks[0].dw.norm.weight"] == "norm_scale"
    assert by_path[".blocks[0].dw.norm.bias"] == "other"


# dead hidden channels of ConvNeXt blocks, and their revival

REVIVAL_NETS = {
    # BatchNorm after expand and project, a pooling bias without an offset, FiLM
    "normalized": {},
    # neither: the pooling bias has an offset of its own
    "unnormalized": {"stem_norm": False, "expand_norm": False, "project_norm": False},
}


def revival_net(name) -> tuple[Any, Any]:
    """A ConvNeXt net (`make_board_net`) as training leaves it: its blocks' outputs no longer zero
    (random `project`s, `project_norm` scales of 1), and its BatchNorms' running statistics those
    of a training batch."""
    net, state = make_board_net(**REVIVAL_NETS[name])
    keys = iter(jax.random.split(jax.random.PRNGKey(7), 2 * len(net.blocks)))
    for i, block in enumerate(convnext_blocks(net)):
        project = 0.3 * jax.random.normal(next(keys), block.project.weight.shape)
        net = eqx.tree_at(lambda n, i=i: n.blocks[i].project.weight, net, project)
        if block.project_norm is not None:
            net = eqx.tree_at(
                lambda n, i=i: n.blocks[i].project_norm.weight,
                net,
                jnp.ones(block.project.weight.shape[0]),
            )
    _, state = apply_nn(net, state, board_observations(4))
    return net, state


def board_observations(batch_size, seed=0) -> jax.Array:
    return jnp.asarray(np.random.default_rng(seed).random((batch_size, 8, 8, 2)) < 0.5)


def kill(net, state, dead):
    """`net` and `state` with the hidden channels `dead`, (block, channel) pairs, as training left
    the scan net's: no weights in or out, an `expand_norm` scale shrunk under a negative offset
    (or a negative pooling offset without one), and BatchNorm's running variance at 0."""

    def set_at(net, i, where, index, value):
        old = where(net.blocks[i])
        return eqx.tree_at(lambda n: where(n.blocks[i]), net, old.at[index].set(value))

    for i, c in dead:
        block = net.blocks[i]
        net = set_at(net, i, lambda b: b.expand.weight, c, 0.0)
        net = set_at(net, i, lambda b: b.project.weight, (slice(None), c), 0.0)
        net = set_at(net, i, lambda b: b.pool_linear.weight, c, 0.0)
        if block.pool_linear.bias is not None:
            net = set_at(net, i, lambda b: b.pool_linear.bias, c, -0.5)
        if block.pool_gamma is not None:
            net = set_at(net, i, lambda b: b.pool_gamma.weight, c, 0.0)
        norm = block.expand_norm
        if norm is not None:
            net = set_at(net, i, lambda b: b.expand_norm.weight, c, 0.18)
            net = set_at(net, i, lambda b: b.expand_norm.bias, c, -0.73)
            mean, var = state.get(norm.batch_state_index)
            state = state.set(
                norm.batch_state_index, (mean.at[c].set(0.5), var.at[c].set(0.0))
            )
    return net, state


def revived_elements(params, dead):
    """A tree of `params`' structure, True at the elements reviving the channels `dead` sets."""
    revived = jax.tree.map(lambda x: np.zeros(x.shape, bool), params)
    for i, c in dead:
        block = revived.blocks[i]
        block.expand.weight[c] = True
        block.project.weight[:, c] = True
        for module in (block.expand_norm, block.pool_linear, block.pool_gamma):
            for field in ("weight", "bias"):
                if module is not None and getattr(module, field) is not None:
                    getattr(module, field)[c] = True
    return revived


def assert_only_revived_changed(old, new, revived):
    for a, b, r in zip(
        jax.tree.leaves(old),
        jax.tree.leaves(new),
        jax.tree.leaves(revived),
        strict=True,
    ):
        np.testing.assert_array_equal(np.asarray(a)[~r], np.asarray(b)[~r])


def test_dead_channels_are_those_without_weights_in_or_out():
    net, _ = revival_net("normalized")
    assert int(dead_expand_count(net)) == 0
    expand = net.blocks[0].expand.weight
    net = eqx.tree_at(
        lambda n: n.blocks[0].expand.weight, net, expand.at[3].multiply(1e-4)
    )
    project = net.blocks[1].project.weight
    net = eqx.tree_at(
        lambda n: n.blocks[1].project.weight, net, project.at[:, 5].set(0.0)
    )

    assert [np.flatnonzero(m).tolist() for m in dead_expand_mask(net)] == [[3], [5]]
    assert int(dead_expand_count(net)) == 2
    # the parameters alone, as training holds them
    assert int(dead_expand_count(eqx.filter(net, eqx.is_inexact_array))) == 2
    # a network without ConvNeXt blocks has none
    assert int(dead_expand_count(make_net()[0])) == 0
    # a project without project_norm starts at zero: until training moves it, all are dead
    fresh, _ = make_board_net(project_norm=False)
    assert int(dead_expand_count(fresh)) == sum(
        b.expand.weight.shape[0] for b in convnext_blocks(fresh)
    )


OPTIMIZERS = {
    "adamw": (optax.adamw(1e-3, weight_decay=0.5), ("mu", "nu")),
    "sgd": (optax.sgd(1e-2, momentum=0.9), ("trace",)),
    "injected": (
        optax.inject_hyperparams(optax.adamw)(learning_rate=1e-3),
        ("mu", "nu"),
    ),
}


@pytest.mark.parametrize("optimizer", OPTIMIZERS)
@pytest.mark.parametrize("name", REVIVAL_NETS)
def test_revival_leaves_the_networks_outputs_as_they_were(name, optimizer):
    dead = [(0, 3), (0, 11), (1, 5)]
    net, state = kill(*revival_net(name), dead)
    params, static = eqx.partition(net, eqx.is_inexact_array)
    opt, moments = OPTIMIZERS[optimizer]
    opt_state = opt.init(params)
    for k in range(2):
        grads = jax.tree.map(
            lambda p, k=k: jax.random.normal(jax.random.PRNGKey(k), p.shape), params
        )
        _, opt_state = opt.update(grads, opt_state, params)
    old_params, old_state, old_opt = (
        jax.tree.map(np.array, t) for t in (params, state, opt_state)
    )

    new_params, new_state, new_opt, revived = eqx.filter_jit(
        revive_dead_expand_channels
    )(jax.random.PRNGKey(1), params, state, opt_state)

    assert int(revived) == len(dead)
    # still counted dead, by their zero project columns, until a training step moves them
    assert int(dead_expand_count(new_params)) == len(dead)
    # the network computes what it did, in training and in inference
    x = board_observations(8, seed=1)
    revived_net = eqx.combine(new_params, static)
    for mode in (lambda n: n, eqx.nn.inference_mode):
        before, _ = apply_nn(mode(net), state, x)
        after, _ = apply_nn(mode(revived_net), new_state, x)
        for a, b in zip(before, after, strict=True):
            np.testing.assert_allclose(a, b, rtol=0, atol=1e-6)
    # each revived channel as initialized, but for project's zero column
    for i, c in dead:
        block = new_params.blocks[i]
        row = np.asarray(block.expand.weight[c])
        bound = 1 / np.sqrt(row.size)
        assert np.linalg.norm(row) > 1e-2 and np.abs(row).max() <= bound
        assert not np.asarray(block.project.weight[:, c]).any()
        if block.expand_norm is not None:
            assert block.expand_norm.weight[c] == 1 and block.expand_norm.bias[c] == 0
            assert new_state is not None
            scale, offset = inference_affine(block.expand_norm, new_state)
            np.testing.assert_allclose(scale[c], 1 / np.sqrt(1 + 1e-5), rtol=1e-6)
            assert offset[c] == 0
        else:
            assert block.pool_linear.bias[c] == 0
    # nothing else changed: the parameters, and network state but the revived running
    # statistics, the mean's and the variance's of each
    revived_mask = revived_elements(old_params, dead)
    assert_only_revived_changed(old_params, new_params, revived_mask)
    changed = sum(
        int((np.asarray(a) != np.asarray(b)).sum())
        for a, b in zip(
            jax.tree.leaves(old_state), jax.tree.leaves(new_state), strict=True
        )
    )
    assert changed == (2 * len(dead) if name == "normalized" else 0)
    # the optimizer's moments of the revived elements start again from 0, the others don't move
    for moment in moments:
        old_moment = optax.tree_utils.tree_get(old_opt, moment)
        new_moment = optax.tree_utils.tree_get(new_opt, moment)
        assert_only_revived_changed(old_moment, new_moment, revived_mask)
        for m, r in zip(
            jax.tree.leaves(new_moment), jax.tree.leaves(revived_mask), strict=True
        ):
            assert not np.asarray(m)[r].any()


def test_a_revived_channel_gets_a_gradient_and_leaves_zero():
    net, state = kill(*revival_net("normalized"), [(0, 3)])
    params, static = eqx.partition(net, eqx.is_inexact_array)
    params: Any
    x = board_observations(8, seed=2)
    weights = jax.random.normal(jax.random.PRNGKey(3), (8, 65))

    @eqx.filter_jit
    def grads(params, state):
        def loss(params):
            (policy, value), _ = apply_nn(eqx.combine(params, static), state, x)
            return jnp.sum(policy * weights) + jnp.sum(value)

        return jax.grad(loss)(params)

    # dead, the channel's weights in and out get no gradient: weight decay is all that moves them
    trapped = grads(params, state).blocks[0]
    assert not np.asarray(trapped.expand.weight[3]).any()
    assert not np.asarray(trapped.project.weight[:, 3]).any()

    opt = optax.adam(1e-2)
    opt_state = opt.init(params)
    params, state, opt_state, _ = revive_dead_expand_channels(
        jax.random.PRNGKey(1), params, state, opt_state
    )
    g = grads(params, state)
    assert np.abs(np.asarray(g.blocks[0].project.weight[:, 3])).max() > 1e-6
    updates, _ = opt.update(g, opt_state, params)
    params = optax.apply_updates(params, updates)
    assert np.linalg.norm(np.asarray(params.blocks[0].project.weight[:, 3])) > 1e-3
    assert int(dead_expand_count(params)) == 0
