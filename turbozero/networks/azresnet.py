from dataclasses import dataclass
from typing import Literal

import equinox as eqx
import jax
import jax.numpy as jnp

from turbozero.networks.nn_utils import BATCH_AXIS


@dataclass
class AZResnetConfig:
    """The configuration of an `AZResnet`.

    Attributes:
        policy_head_out_size: the number of actions
        num_blocks: the number of residual blocks
        num_channels: the channels of the stem and every residual block
        pool_every: every `pool_every`-th block has KataGo's global pooling
            bias (see `ResidualBlock`). 0 for none
        pool_channels: the channels each global pooling bias pools
        heads: "alphazero", AlphaZero's heads (see `AlphaZeroHeads`), or
            "pooled", KataGo's (see `PooledHeads`), which need an action per
            location of the input, row by row, and one more
        head_channels: the pooled heads' channels
        value_hidden_size: the width of the value head's hidden layer
            (AlphaZero's: 256)
        inference_dtype: the dtype the network computes in, in inference mode
            (see `eqx.nn.inference_mode`), e.g. "bfloat16" for faster
            self-play
        train_dtype: the dtype the convolutions compute in, in training, e.g.
            "bfloat16" for mixed precision: the parameters, BatchNorm, the
            activations between residual blocks and the heads stay in
            float32, and the gradients reach the float32 parameters. bfloat16
            has float32's exponent range, so the loss needs no scaling
        bn_momentum: how slowly BatchNorm's running averages of the batch
            statistics, which inference uses, follow them: over about
            1 / (1 - momentum) training steps. A long window lags the weights
            while they move fast: 0.9 has been observed to have about a third
            of 0.99's jumps in value error between epochs at a learning rate
            of 1e-3 (one run), and to play level with it
        parity: add a learned bias to each of the stem's channels, before its
            ReLU, times +1 if the input has an odd number of non-zero entries
            and -1 if even. Where values depend on that parity, the network
            gets it directly instead of learning to count across the whole
            input, which convolutions have been observed to learn slowly
    """

    policy_head_out_size: int
    num_blocks: int
    num_channels: int
    pool_every: int = 0
    pool_channels: int = 32
    heads: Literal["alphazero", "pooled"] = "alphazero"
    head_channels: int = 32
    value_hidden_size: int = 256
    inference_dtype: str = "float32"
    train_dtype: str = "float32"
    bn_momentum: float = 0.9
    parity: bool = False


def conv(
    in_channels: int, out_channels: int, kernel_size: int, key: jax.Array
) -> eqx.nn.Conv2d:
    """Makes a convolution without a bias (a BatchNorm follows each), zero-padded
    to keep the input's height and width."""
    return eqx.nn.Conv2d(
        in_channels, out_channels, kernel_size, padding="SAME", use_bias=False, key=key
    )


def batch_norm(channels: int, momentum: float) -> eqx.nn.BatchNorm:
    """Makes a BatchNorm over `BATCH_AXIS` whose running averages of the batch
    statistics both start at 0.

    Equinox (0.13) starts the running variance at 1, but divides both running
    averages by 1 - momentum^steps as if they started at 0 (as Adam debiases
    its moments): inference would divide by a variance too large by
    momentum^steps / (1 - momentum^steps), 99 times after one training step at
    momentum 0.99, a third after 128, and negligibly after about 1000.
    """
    bn = eqx.nn.BatchNorm(
        channels, axis_name=BATCH_AXIS, mode="batch", momentum=momentum
    )
    zeros = jnp.zeros((channels,))
    return eqx.tree_at(
        lambda bn: bn.batch_state_index, bn, eqx.nn.StateIndex((zeros, zeros))
    )


def inference_affine(
    bn: eqx.nn.BatchNorm, state: eqx.nn.State
) -> tuple[jax.Array, jax.Array]:
    """Computes the per-channel `(scale, offset)` of the map x * scale + offset
    that `bn` (see `batch_norm`) applies in inference mode: normalization by the
    debiased running averages of the batch statistics, or, before any training
    step, by mean 0 and variance 1 (where the averages, still 0, would divide by
    the square root of BatchNorm's epsilon)."""
    assert bn.batch_counter is not None and bn.batch_state_index is not None
    steps = state.get(bn.batch_counter)
    running_mean, running_var = state.get(bn.batch_state_index)
    # the running averages start at 0: short by a factor of 1 - momentum^steps
    debias = jnp.where(steps == 0, 1, 1 - bn.momentum**steps)
    mean = running_mean / debias
    var = jnp.where(steps == 0, 1, running_var / debias)
    scale = jax.lax.rsqrt(var + bn.eps)
    assert bn.weight is not None and bn.bias is not None
    return scale * bn.weight, bn.bias - mean * scale * bn.weight


def convolve(conv: eqx.nn.Conv2d, x: jax.Array, dtype: jnp.dtype) -> jax.Array:
    """Applies `conv` to `x`, both cast to `dtype`."""
    cast = eqx.tree_at(lambda c: c.weight, conv, conv.weight.astype(dtype))
    return cast(x.astype(dtype))


def conv_norm(
    conv: eqx.nn.Conv2d,
    norm: eqx.nn.BatchNorm,
    x: jax.Array,
    state: eqx.nn.State,
    dtype: jnp.dtype,
) -> tuple[jax.Array, eqx.nn.State]:
    """Applies `conv`, computing in `dtype`, then its BatchNorm `norm`.

    In training the normalization computes in float32, as batch statistics in
    bfloat16 are too coarse, and so returns float32. In inference mode the
    BatchNorm is a fixed per-channel affine map (see `inference_affine`),
    folded into the convolution's weights and a bias: one pass over the
    activations instead of two, returning `dtype`.
    """
    if not norm.inference:
        return norm(convolve(conv, x, dtype).astype(jnp.float32), state)
    scale, offset = inference_affine(norm, state)
    weight = conv.weight * scale.reshape(-1, 1, 1, 1)
    y = convolve(eqx.tree_at(lambda c: c.weight, conv, weight), x, dtype)
    return y + offset.reshape(-1, 1, 1).astype(dtype), state


def global_pool(x: jax.Array) -> jax.Array:
    """Pools (channels, height, width) features over every location, as
    KataGo's global pooling does: each channel's mean, then each channel's
    maximum, in float32."""
    x = x.astype(jnp.float32)
    return jnp.concatenate([x.mean(axis=(1, 2)), x.max(axis=(1, 2))])


class ResidualBlock(eqx.Module):
    """AlphaZero's residual block, relu(x + norm2(conv2(relu(norm1(conv1(x)))))),
    of 3x3 convolutions.

    With `pool_channels`, KataGo's global pooling bias: the last
    `pool_channels` of norm1's output channels go through a ReLU and
    `global_pool`, and a linear map of the pooled features biases the other
    channels, which alone go on to conv2. Every location then sees features of
    the whole input, however far the convolutions reach.
    """

    conv1: eqx.nn.Conv2d
    norm1: eqx.nn.BatchNorm
    pool_linear: eqx.nn.Linear | None
    conv2: eqx.nn.Conv2d
    norm2: eqx.nn.BatchNorm
    pool_channels: int = eqx.field(static=True)

    def __init__(
        self, channels: int, pool_channels: int, *, key: jax.Array, momentum: float
    ):
        key1, key2, key3 = jax.random.split(key, 3)
        self.conv1 = conv(channels, channels, 3, key1)
        self.norm1 = batch_norm(channels, momentum)
        self.pool_linear = (
            eqx.nn.Linear(2 * pool_channels, channels - pool_channels, key=key3)
            if pool_channels
            else None
        )
        self.conv2 = conv(channels - pool_channels, channels, 3, key2)
        self.norm2 = batch_norm(channels, momentum)
        self.pool_channels = pool_channels

    def __call__(
        self, x: jax.Array, state: eqx.nn.State, dtype: jnp.dtype
    ) -> tuple[jax.Array, eqx.nn.State]:
        y, state = conv_norm(self.conv1, self.norm1, x, state, dtype)
        if self.pool_linear is not None:
            y, pooled = y[: -self.pool_channels], y[-self.pool_channels :]
            bias = self.pool_linear(global_pool(jax.nn.relu(pooled)))
            y = y + bias.reshape(-1, 1, 1).astype(y.dtype)
        y = jax.nn.relu(y)
        y, state = conv_norm(self.conv2, self.norm2, y, state, dtype)
        return jax.nn.relu(x + y), state


class AlphaZeroHeads(eqx.Module):
    """AlphaZero's heads. Policy: a 1x1 convolution to 2 channels, then a linear
    map of them to the logits. Value: a 1x1 convolution to 1 channel, a hidden
    layer, then tanh."""

    policy_conv: eqx.nn.Conv2d
    policy_norm: eqx.nn.BatchNorm
    policy_linear: eqx.nn.Linear
    value_conv: eqx.nn.Conv2d
    value_norm: eqx.nn.BatchNorm
    value_hidden: eqx.nn.Linear
    value_linear: eqx.nn.Linear

    def __init__(
        self,
        channels: int,
        locations: int,
        num_actions: int,
        value_hidden_size: int,
        *,
        key: jax.Array,
        momentum: float,
    ):
        keys = jax.random.split(key, 5)
        self.policy_conv = conv(channels, 2, 1, keys[0])
        self.policy_norm = batch_norm(2, momentum)
        self.policy_linear = eqx.nn.Linear(2 * locations, num_actions, key=keys[1])
        self.value_conv = conv(channels, 1, 1, keys[2])
        self.value_norm = batch_norm(1, momentum)
        self.value_hidden = eqx.nn.Linear(locations, value_hidden_size, key=keys[3])
        self.value_linear = eqx.nn.Linear(value_hidden_size, 1, key=keys[4])

    def __call__(
        self, x: jax.Array, state: eqx.nn.State, dtype: jnp.dtype
    ) -> tuple[tuple[jax.Array, jax.Array], eqx.nn.State]:
        policy, state = conv_norm(self.policy_conv, self.policy_norm, x, state, dtype)
        policy = jax.nn.relu(policy)
        policy = self.policy_linear(policy.reshape(-1).astype(jnp.float32))

        value, state = conv_norm(self.value_conv, self.value_norm, x, state, dtype)
        value = jax.nn.relu(value)
        value = jax.nn.relu(self.value_hidden(value.reshape(-1).astype(jnp.float32)))
        value = jnp.tanh(self.value_linear(value))
        return (policy, value), state


class PooledHeads(eqx.Module):
    """KataGo's heads, on globally pooled features (see `global_pool`), for an
    action per location of the input, row by row, then one more action.

    Policy: `head_channels` features from a 1x1 convolution, biased by a linear
    map of other pooled features, then a 1x1 convolution to a logit per
    location; the last action's logit is a linear map of the pooled features.
    Value: a hidden layer on pooled features, then tanh. Neither head has
    weights per location, so they work for any height and width.
    """

    policy_conv: eqx.nn.Conv2d
    policy_norm: eqx.nn.BatchNorm
    policy_pool_conv: eqx.nn.Conv2d
    policy_pool_norm: eqx.nn.BatchNorm
    policy_pool_linear: eqx.nn.Linear
    policy_logit_conv: eqx.nn.Conv2d
    last_logit_linear: eqx.nn.Linear
    value_conv: eqx.nn.Conv2d
    value_norm: eqx.nn.BatchNorm
    value_hidden: eqx.nn.Linear
    value_linear: eqx.nn.Linear

    def __init__(
        self,
        channels: int,
        head_channels: int,
        value_hidden_size: int,
        *,
        key: jax.Array,
        momentum: float,
    ):
        keys = jax.random.split(key, 8)
        self.policy_conv = conv(channels, head_channels, 1, keys[0])
        self.policy_norm = batch_norm(head_channels, momentum)
        self.policy_pool_conv = conv(channels, head_channels, 1, keys[1])
        self.policy_pool_norm = batch_norm(head_channels, momentum)
        self.policy_pool_linear = eqx.nn.Linear(
            2 * head_channels, head_channels, key=keys[2]
        )
        self.policy_logit_conv = conv(head_channels, 1, 1, keys[3])
        self.last_logit_linear = eqx.nn.Linear(2 * head_channels, 1, key=keys[4])
        self.value_conv = conv(channels, head_channels, 1, keys[5])
        self.value_norm = batch_norm(head_channels, momentum)
        self.value_hidden = eqx.nn.Linear(
            2 * head_channels, value_hidden_size, key=keys[6]
        )
        self.value_linear = eqx.nn.Linear(value_hidden_size, 1, key=keys[7])

    def __call__(
        self, x: jax.Array, state: eqx.nn.State, dtype: jnp.dtype
    ) -> tuple[tuple[jax.Array, jax.Array], eqx.nn.State]:
        policy, state = conv_norm(self.policy_conv, self.policy_norm, x, state, dtype)
        pooled, state = conv_norm(
            self.policy_pool_conv, self.policy_pool_norm, x, state, dtype
        )
        pooled = global_pool(jax.nn.relu(pooled))
        bias = self.policy_pool_linear(pooled)
        policy = jax.nn.relu(policy + bias.reshape(-1, 1, 1).astype(policy.dtype))
        logits = self.policy_logit_conv(policy.astype(jnp.float32)).reshape(-1)
        policy = jnp.concatenate([logits, self.last_logit_linear(pooled)])

        value, state = conv_norm(self.value_conv, self.value_norm, x, state, dtype)
        value = global_pool(jax.nn.relu(value))
        value = jax.nn.relu(self.value_hidden(value))
        value = jnp.tanh(self.value_linear(value))
        return (policy, value), state


class AZResnet(eqx.Module):
    """AlphaZero's residual network, with KataGo's global pooling as options
    (see `AZResnetConfig`): a 3x3 convolution (the stem), residual blocks, then
    the policy and value heads, each convolution followed by a BatchNorm.

    It takes one input, (height, width, channels), channels last and of any
    dtype (e.g. bool), and its state, BatchNorm's; `apply_nn` (see
    `turbozero.networks.nn_utils`) maps it over a batch. Make it with its state:
    `eqx.nn.make_with_state(AZResnet)(config, input_shape, key=key)`.
    """

    stem_conv: eqx.nn.Conv2d
    stem_norm: eqx.nn.BatchNorm
    parity_bias: jax.Array | None
    blocks: list[ResidualBlock]
    heads: AlphaZeroHeads | PooledHeads
    inference: bool
    inference_dtype: str = eqx.field(static=True)
    train_dtype: str = eqx.field(static=True)

    def __init__(
        self,
        config: AZResnetConfig,
        input_shape: tuple[int, int, int],
        *,
        key: jax.Array,
    ):
        height, width, in_channels = input_shape
        stem_key, heads_key, *block_keys = jax.random.split(key, config.num_blocks + 2)
        channels = config.num_channels
        momentum = config.bn_momentum
        self.stem_conv = conv(in_channels, channels, 3, stem_key)
        self.stem_norm = batch_norm(channels, momentum)
        self.parity_bias = jnp.zeros((channels,)) if config.parity else None
        pool_every = config.pool_every
        self.blocks = [
            ResidualBlock(
                channels,
                config.pool_channels if pool_every and (i + 1) % pool_every == 0 else 0,
                key=k,
                momentum=momentum,
            )
            for i, k in enumerate(block_keys)
        ]
        if config.heads == "alphazero":
            self.heads = AlphaZeroHeads(
                channels,
                height * width,
                config.policy_head_out_size,
                config.value_hidden_size,
                key=heads_key,
                momentum=momentum,
            )
        else:
            assert config.policy_head_out_size == height * width + 1
            self.heads = PooledHeads(
                channels,
                config.head_channels,
                config.value_hidden_size,
                key=heads_key,
                momentum=momentum,
            )
        self.inference = False
        self.inference_dtype = config.inference_dtype
        self.train_dtype = config.train_dtype

    def __call__(
        self, x: jax.Array, state: eqx.nn.State
    ) -> tuple[tuple[jax.Array, jax.Array], eqx.nn.State]:
        dtype = jnp.dtype(self.inference_dtype if self.inference else self.train_dtype)
        # equinox's convolutions take channels first
        h = jnp.moveaxis(x, -1, 0).astype(dtype)
        h, state = conv_norm(self.stem_conv, self.stem_norm, h, state, dtype)
        if self.parity_bias is not None:
            odd = (jnp.sum(x != 0, dtype=jnp.int32) & 1).astype(jnp.float32)
            bias = (2.0 * odd - 1.0) * self.parity_bias
            h = h + bias.reshape(-1, 1, 1).astype(h.dtype)
        h = jax.nn.relu(h)
        for block in self.blocks:
            h, state = block(h, state, dtype)
        return self.heads(h, state, dtype)
