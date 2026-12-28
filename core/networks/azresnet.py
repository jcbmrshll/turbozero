import functools
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from core.networks.utils import BATCH_AXIS, wdl_value


@dataclass
class AZResnetConfig:
    """Configuration for AlphaZero ResNet model.

    Attributes:
        policy_head_out_size: output size of the policy head (number of actions)
        num_blocks: number of residual blocks
        num_channels: number of channels in each residual block
        block: "basic", AlphaZero's residual block: two 3x3 convolutions. Or "bottleneck",
            KataGo's nested bottleneck block: a 1x1 convolution down to `bottleneck_channels`,
            `bottleneck_inner` basic blocks at that width, and a 1x1 convolution back up. At half
            the width with one inner block it takes about 5.5 d^2 multiply-adds per square, against
            the basic block's 18 d^2 (d channels). Or "convnext", ConvNeXt's block (see
            `PreActConvNeXt`), in the "pre" layout only: a depthwise filter of each channel on its
            own, the block's only step between squares, a normalization, then a per-square MLP of
            1x1 convolutions through `expand` times the width: 2 * expand * d^2 + taps * d
            multiply-adds per square
        bottleneck_channels: the bottleneck blocks' inner width, by default half of `num_channels`
        bottleneck_inner: basic blocks inside each bottleneck block
        expand: the ConvNeXt blocks' hidden width, in multiples of `num_channels`
        expand_norm: the ConvNeXt blocks also normalize their hidden channels, after the expand
            convolution, before the global pooling bias and the ReLU. By default (None), ConvNeXt
            blocks do. With BatchNorm it folds into
            the expand convolution in inference. The pooling bias comes after it: under the norm,
            whatever part of the bias hardly varies from input to input cost nothing in training,
            and grew to 2-6 standard deviations of the hidden channels in the ray net, which any
            change of its weights (e.g. their average) then moved by many
        project_norm: the ConvNeXt blocks also normalize their output, after the project
            convolution, its learned scale starting at zero (Goyal et al.'s zero gamma) in place
            of a zeroed project convolution. With BatchNorm it folds into the project convolution
            in inference. With `stem_norm` and `expand_norm` as well, every convolution of a
            BatchNorm ConvNeXt trunk is followed by a normalization, and the function the trunk
            computes no longer depends on the scale of any convolution's weights, which weight
            decay shrinks (the pooling biases' linear maps still do). By default (None), ConvNeXt
            blocks do
        dw_kernel: the ConvNeXt blocks' depthwise filters' size: every square within
            `dw_kernel // 2` rows and columns (odd)
        dw_taps: the depthwise filters' taps instead, as (row, column) offsets from the square
            filtered (see `Depthwise`): a sparse filter of long reach, e.g. along chosen lines.
            Not settable in a spec: an application names its own sets and passes them in
        mixer: the ConvNeXt blocks' step between squares instead of a depthwise filter: makes one,
            as mixer(channels, key=, make_norm=, stats=) (see `Mixer`). Not settable in a spec:
            an application passes its own in
        pool_every: every `pool_every`-th basic block (counting those inside bottleneck blocks) has
            KataGo's global pooling bias: `pool_channels` of its first convolution's channels are
            pooled over the board (mean and max), and a linear map of them biases the others, which
            go on to the second convolution. 0 for none
        pool_channels: channels each global pooling bias pools
        pool_film: the ConvNeXt blocks' global pooling also scales their hidden channels, after
            expand_norm, before the ReLU: h * (1 + tanh(gamma)) + bias, gamma a second linear map
            of the pooled features (FiLM). Its weights start at zero, so the network starts as it
            would without it. Per board and channel, so in inference it folds into the expand
            convolution's scale and offset (expand_norm's BatchNorm's, folded in already) once a
            board. block="convnext" with pooling only
        orbit_bias: add a learned bias per channel and orbit of the board's squares under its
            symmetries (rotations and reflections) to the stem's output, alongside `parity`'s:
            on an 8x8 board, 10 orbits (corners, X-squares, C-squares, the centre, ...). It
            tells squares apart that the convolutions see alike away from the edges, without
            breaking the symmetries. Centered over the board, as the stem's own offset is each
            channel's constant. Square boards only
        heads: "alphazero", AlphaZero's heads: a 1x1 convolution to 2 channels and a linear map to
            the policy logits; a 1x1 convolution to 1 channel and a hidden layer to the value. Or
            "pooled", KataGo's: a policy logit per square from 1x1 convolutions, biased by features
            pooled over the board, and the pass logit from those; the value a hidden layer on
            features pooled over the board. Only for games whose actions are the board's squares,
            row by row, then a pass
        head_channels: the pooled heads' channels
        value_pool_norm: the pooled value head normalizes its pooled features (mean and
            maximum) before its hidden layer, each on its own (with BatchNorm, over the batch):
            they come in at very different scales. In inference an affine map, which folds into
            the hidden layer
        value_pool_norm_eps: what `value_pool_norm` adds to each feature's variance before
            dividing by its standard deviation (the other normalizations add 1e-5). A pooled
            feature has one sample a position, not one a square, and the mean of a sparse map
            can vary very little across positions: an Othello 9x64's least-varying pooled
            feature had variance 7e-5, and with 1e-5 an inference scale of 289, which
            multiplied any error in its estimated mean into every position's value. 1e-3 caps
            the scale at about 32 times the learned one
        value_hidden_size: width of the value head's hidden layer (AlphaZero's: 256)
        value_head: what the value head's hidden layer predicts. "tanh", AlphaZero's: the
            value, tanh of one output. Or "wdl": the game's result, a softmax over three outputs,
            the probabilities of a win, a draw and a loss for the player to move (as
            Leela Chess Zero's). The value a search reads is then p_win - p_loss + draw_value *
            p_draw, of the same range and meaning as the tanh head's; training sees the three
            logits too (see `AZResnet.__call__`'s `train_outputs`, and
            core.training.loss_fns.az_default_loss_fn). A certain draw and an even chance of
            either result then differ, as one value can't tell them apart
        draw_value: what a draw is worth to the "wdl" head's value, for the player to move: 0,
            a draw as the tanh head's targets count it, by default
        score_bins: an auxiliary head beside the value: a distribution over the game's final
            score (e.g. Othello's disc margin) for the player to move, as logits for these
            scores, in increasing order (KataGo's score belief). A linear map of the value head's
            hidden layer, trained beside it at a small weight (see
            core.training.loss_fns.az_default_loss_fn's `score_weight`); the value the search
            reads doesn't use it. None for no score head. Not settable in a spec: an application
            names its own scores and passes them in
        inference_dtype: dtype the network computes in, in inference mode (see `eqx.nn.inference_mode`),
            e.g. "bfloat16" for faster self-play
        train_dtype: dtype the convolutions compute in, in training, e.g. "bfloat16" for mixed precision:
            the parameters, BatchNorm, the activations between residual blocks and the heads stay in
            float32, and the gradients reach the float32 parameters. bfloat16 has float32's exponent
            range, so the loss needs no scaling
        norm: what follows each convolution, in place of AlphaZero's BatchNorm:
            - "batch": BatchNorm. In training each channel is normalized by the batch's statistics,
              in inference by their running averages (see `bn_momentum`), folded into the
              convolution
            - "layer": each input normalized on its own, over its channels and the board (LayerNorm)
            - "group": the same over each of `norm_groups` groups of channels (GroupNorm)
            - "rms": as "layer", divided by the root mean square, the mean not subtracted (RMSNorm)
            - "channel": each square's channels normalized on their own (ConvNeXt's LayerNorm)
            - "fixed": no normalization, but a fixed scale that gives the convolution's output
              about unit variance at initialization (KataGo's fixed variance initialization)
            - "ws": no normalization, but the convolution's weights standardized, each output
              channel's to mean 0 and norm 1, and a fixed scale as "fixed"'s (NFNets' scaled weight
              standardization): the output's variance doesn't drift as the weights' scale does
            Each then has a learned scale and offset per channel. All but "batch" treat each input
            on its own: the network has no state, and training and inference compute the same.
            "fixed" and "ws" fold into the convolution as BatchNorm does in inference; "layer",
            "group", "rms" and "channel" cost a pass over the activations
        layout: where the residual blocks normalize. "post", AlphaZero's: each convolution followed
            by its normalization, then a ReLU; a block's output relu(x + branch). Or "pre", the
            pre-activation residual network's (as KataGo's, and pre-norm transformers'): each
            convolution preceded by a normalization and a ReLU, a block's output x + branch, the
            trunk itself never normalized, and a normalization and a ReLU at its end before the
            heads. Every branch then sees normalized input, however the trunk grows with depth.
            Not with "fixed" or "ws", which scale the convolution they follow. BatchNorm in "pre"
            doesn't fold into a convolution in inference
        stem_norm: in the "pre" layout, normalize the stem convolution's output too (no ReLU: the
            trunk starts from it). The "post" layout always does, with a ReLU. By default (None),
            a trunk of ConvNeXt blocks does, and one of other blocks doesn't
        norm_groups: "group"'s groups of channels: of a layer of C channels, gcd(norm_groups, C)
        bn_momentum: how slowly BatchNorm's running averages of the batch statistics, which inference
            uses, follow them: at about 1 / (1 - momentum) training steps. A long window lags the
            weights while they move fast: 0.9 had about a third of 0.99's jumps in value error
            between epochs at a learning rate of 1e-3 (4x64, one run), and played level
        remat: in training, keep only each residual block's input for the backward pass, and compute
            the activations inside the block again from it (gradient checkpointing, see `jax.checkpoint`):
            training takes much less memory, for about one more forward pass of compute. The
            results are the same up to float rounding. Inference is unchanged.
        parity: add a learned per-channel bias scaled by the parity of the number of non-zero input
            entries (+1 if odd, -1 if even) to the stem's output (before any post-activation ReLU).
            Gives games where move or empty-square parity matters (e.g. Othello's last-move parity)
            that global 1-bit feature directly without changing the input planes
    """

    policy_head_out_size: int
    num_blocks: int
    num_channels: int
    block: Literal["basic", "bottleneck", "convnext"] = "basic"
    bottleneck_channels: int | None = None
    bottleneck_inner: int = 1
    expand: int = 4
    mlp: Literal["relu", "relu_glu"] = "relu"
    expand_norm: bool | None = None
    project_norm: bool | None = None
    dw_kernel: int = 7
    dw_taps: tuple[tuple[int, int], ...] | None = None
    mixer: Callable[..., "Mixer"] | Sequence[Callable[..., "Mixer"] | None] | None = (
        None
    )
    stem_extra: Callable[..., "StemExtra"] | None = None
    stem_extra_block: int = 0
    global_branch: Callable[..., "GlobalBranch"] | None = None
    pool_every: int = 0
    pool_channels: int = 32
    pool_film: bool = False
    orbit_bias: bool = False
    heads: Literal["alphazero", "pooled"] = "alphazero"
    head_channels: int = 32
    value_pool_norm: bool = False
    value_pool_norm_eps: float = 1e-5
    value_attn_queries: int = 0
    value_phase: int = 0
    value_hidden_size: int = 256
    value_head: Literal["tanh", "wdl", "none"] = "tanh"
    draw_value: float = 0.0
    score_bins: tuple[float, ...] | None = None
    inference_dtype: str = "float32"
    train_dtype: str = "float32"
    norm: Literal["batch", "layer", "group", "rms", "channel", "fixed", "ws"] = "batch"
    layout: Literal["post", "pre"] = "post"
    stem_norm: bool | None = None
    norm_groups: int = 8
    bn_momentum: float = 0.9
    remat: bool = False
    parity: bool = False


def conv(
    in_channels: int, out_channels: int, kernel_size: int, key: jax.Array
) -> eqx.nn.Conv2d:
    return eqx.nn.Conv2d(
        in_channels, out_channels, kernel_size, padding="SAME", use_bias=False, key=key
    )


def batch_norm(
    channels: int, momentum: float = 0.99, eps: float = 1e-5
) -> eqx.nn.BatchNorm:
    """BatchNorm whose running averages of the batch statistics both start at 0, adding `eps`
    to the variance it divides by.

    Equinox (0.13) starts the running variance at 1, but divides both running averages by
    1 - momentum^steps, as if they started at 0 (the zero-debiasing of Adam's moments): in inference
    the variance was too large by momentum^steps / (1 - momentum^steps), 99 times after one training
    step, a third too large after 128, and only negligibly so after about 1000.
    """
    bn = eqx.nn.BatchNorm(
        channels, axis_name=BATCH_AXIS, mode="batch", momentum=momentum, eps=eps
    )
    zeros = jnp.zeros((channels,))
    return eqx.tree_at(
        lambda bn: bn.batch_state_index, bn, eqx.nn.StateIndex((zeros, zeros))
    )


def inference_affine(
    bn: eqx.nn.BatchNorm, state: eqx.nn.State
) -> tuple[jax.Array, jax.Array]:
    """The per-channel affine map, x * scale + offset, BatchNorm (see `batch_norm`) applies in
    inference mode: normalization by the averages of the batch statistics it has seen in training,
    or before it has seen any, by mean 0 and variance 1 (where its running averages, still 0, would
    divide by the square root of its epsilon).

    Returns:
        tuple[jax.Array, jax.Array]: scale and offset, each (channels,)
    """
    assert bn.batch_counter is not None and bn.batch_state_index is not None
    steps = state.get(bn.batch_counter)
    running_mean, running_var = state.get(bn.batch_state_index)
    # the running averages start at 0, so they fall short by a factor of 1 - momentum^steps
    debias = jnp.where(steps == 0, 1, 1 - bn.momentum**steps)
    mean = running_mean / debias
    var = jnp.where(steps == 0, 1, running_var / debias)
    scale = jax.lax.rsqrt(var + bn.eps)
    if bn.weight is not None and bn.bias is not None:
        return scale * bn.weight, bn.bias - mean * scale * bn.weight
    return scale, -mean * scale


def batch_norms(
    norms: Sequence[eqx.nn.BatchNorm], x: jax.Array, state: eqx.nn.State
) -> tuple[jax.Array, eqx.nn.State]:
    """BatchNorm in training, as `eqx.nn.BatchNorm` computes it, with the same running averages in
    the same state, but faster on the GPU: one pass over `x` for its statistics instead of two,
    each sum over the board and the batch at once rather than one then the other, and fewer
    passes in the backward pass (4x64's training step: 6% faster). `x`, (channels, height,
    width) under a vmap over `BATCH_AXIS`, holds each of `norms`' channels in turn, so that
    several normalizations of one convolution's output share their reductions.

    Each channel's variance is E[(x - c)^2] - E[x - c]^2, the same function as equinox's
    E[(x - E[x])^2], its gradient included, whatever the constant c. With c the running average
    of the mean (as inference would normalize by), nearly the batch's, it rounds as little as the
    two passes do: without it, a mean m of a channel of standard deviation s would cost about
    (m / s)^2 float32 ulps of the variance.
    """
    shifts, weights, biases = [], [], []
    for bn in norms:
        assert bn.batch_counter is not None and bn.batch_state_index is not None
        steps = state.get(bn.batch_counter)
        running_mean, _ = state.get(bn.batch_state_index)
        debias = jnp.where(steps == 0, 1, 1 - bn.momentum**steps)
        shifts.append(running_mean / debias)
        ones, zeros = jnp.ones_like(running_mean), jnp.zeros_like(running_mean)
        weights.append(ones if bn.weight is None else bn.weight)
        biases.append(zeros if bn.bias is None else bn.bias)
    shift = jax.lax.stop_gradient(jnp.concatenate(shifts)).reshape(-1, 1, 1)
    # sums over the board, then over the batch: XLA makes them one reduction
    axis = norms[0].axis_name
    count = math.prod(x.shape[1:]) * jax.lax.psum(1, axis)
    centered = x - shift
    shifted_mean = jax.lax.psum(centered.sum(axis=(1, 2)), axis) / count
    square = jax.lax.psum(jnp.square(centered).sum(axis=(1, 2)), axis) / count
    var = jnp.maximum(square - jnp.square(shifted_mean), 0.0)
    mean = shift.reshape(-1) + shifted_mean

    start = 0
    for bn in norms:
        assert bn.batch_counter is not None and bn.batch_state_index is not None
        part = slice(start, start + bn.input_size)
        start += bn.input_size
        running_mean, running_var = state.get(bn.batch_state_index)
        state = state.set(bn.batch_counter, state.get(bn.batch_counter) + 1)
        state = state.set(
            bn.batch_state_index,
            (
                running_mean * bn.momentum + mean[part] * (1 - bn.momentum),
                running_var * bn.momentum + var[part] * (1 - bn.momentum),
            ),
        )
    assert start == x.shape[0], f"{start} channels normalized of {x.shape[0]}"
    eps = jnp.concatenate([jnp.full((bn.input_size,), bn.eps) for bn in norms])
    scale = jax.lax.rsqrt(var + eps) * jnp.concatenate(weights)
    y = (x - mean.reshape(-1, 1, 1)) * scale.reshape(-1, 1, 1)
    return y + jnp.concatenate(biases).reshape(-1, 1, 1), state


class GroupNorm(eqx.Module):
    """Normalizes each input on its own: each group of its channels, over them and the board, to mean
    0 and variance 1 (GroupNorm; LayerNorm with one group), or without `center` only divided by its
    root mean square (RMSNorm); or, not `over_board`, each square's channels on their own
    (ConvNeXt's LayerNorm). Then a learned scale and offset for each channel. Computes in
    float32."""

    weight: jax.Array
    bias: jax.Array
    inference: bool
    groups: int = eqx.field(static=True)
    center: bool = eqx.field(static=True)
    over_board: bool = eqx.field(static=True)
    eps: float = eqx.field(static=True)

    def __init__(
        self,
        channels: int,
        groups: int = 1,
        center: bool = True,
        over_board: bool = True,
        eps: float = 1e-5,
    ):
        self.weight = jnp.ones((channels,))
        self.bias = jnp.zeros((channels,))
        self.inference = False
        self.groups = groups
        self.center = center
        self.over_board = over_board
        self.eps = eps

    def __call__(self, x: jax.Array) -> jax.Array:
        """(channels, height, width) features, normalized, in float32."""
        x = x.astype(jnp.float32)
        # (groups, values normalized together, squares normalized apart)
        grouped = (
            x.reshape(self.groups, -1, 1)
            if self.over_board
            else x.reshape(1, x.shape[0], -1)
        )
        if self.center:
            grouped = grouped - grouped.mean(axis=1, keepdims=True)
        square = jnp.square(grouped).mean(axis=1, keepdims=True)
        normalized = (grouped * jax.lax.rsqrt(square + self.eps)).reshape(x.shape)
        return normalized * self.weight.reshape(-1, 1, 1) + self.bias.reshape(-1, 1, 1)


class FixedScale(eqx.Module):
    """No normalization, but a fixed scale, `gain`, chosen to give the convolution it follows an
    output of about unit variance at initialization, then a learned scale and offset for each
    channel (KataGo's fixed variance initialization). With `standardize`, the convolution's weights
    are standardized first, each output channel's to mean 0 and norm 1, so that its output's
    variance is its input's however the weights' scale moves (NFNets' scaled weight
    standardization). Both fold into the convolution's weights and a bias."""

    weight: jax.Array
    bias: jax.Array
    inference: bool
    gain: float = eqx.field(static=True)
    standardize: bool = eqx.field(static=True)

    def __init__(self, channels: int, gain: float, standardize: bool = False):
        self.weight = jnp.ones((channels,))
        self.bias = jnp.zeros((channels,))
        self.inference = False
        self.gain = gain
        self.standardize = standardize

    def conv_weight(self, weight: jax.Array) -> jax.Array:
        """The weights, (out, in, height, width), of the convolution with this folded into it, in
        float32: standardized if `standardize`, and scaled. Its bias is `self.bias`."""
        weight = weight.astype(jnp.float32)
        if self.standardize:
            fan_in = math.prod(weight.shape[1:])
            mean = weight.mean(axis=(1, 2, 3), keepdims=True)
            var = weight.var(axis=(1, 2, 3), keepdims=True)
            weight = (weight - mean) * jax.lax.rsqrt(jnp.maximum(var * fan_in, 1e-4))
        return weight * (self.gain * self.weight).reshape(-1, 1, 1, 1)


Norm = eqx.nn.BatchNorm | GroupNorm | FixedScale

# the second moment, E[x^2], and the variance of the features a convolution takes: "fixed" and
# "ws" (see `AZResnetConfig.norm`) scale its output to unit variance at initialization by them
Stats = tuple[float, float]

# a normalization for a layer of so many channels, given the statistics of the input of the
# convolution it follows, and that convolution's kernel size (see `norm_maker`)
NormMaker = Callable[[int, Stats, int], Norm]

# the statistics taken for the network's input: boards of two 0/1 planes, about half full
INPUT_STATS: Stats = (0.25, 0.19)


@functools.cache
def residual_stats(blocks: int) -> tuple[Stats, ...]:
    """The statistics of the features of a stack of residual blocks at initialization, as
    normalization makes them: a ReLU of a unit-variance input with mean 0, then after each block
    relu(x + y), where the block's branch y has unit variance and mean 0. Estimated by sampling.

    Returns:
        tuple[Stats, ...]: the statistics of each block's input, and of the last block's output
    """
    branches = np.random.default_rng(0).standard_normal((blocks + 1, 1 << 16))
    x = np.maximum(branches[0], 0)
    stats = [(float(np.mean(x**2)), float(np.var(x)))]
    for y in branches[1:]:
        x = np.maximum(x + y, 0)
        stats.append((float(np.mean(x**2)), float(np.var(x))))
    return tuple(stats)


def norm_maker(
    norm: str = "batch",
    groups: int = 8,
    bn_momentum: float = 0.9,
    board: tuple[int, int] = (8, 8),
    eps: float = 1e-5,
) -> NormMaker:
    """Makes the normalizations `AZResnetConfig.norm` names, with its `norm_groups` and
    `bn_momentum`, for convolutions over a board of `board` (height, width) squares; those that
    divide by a standard deviation add `eps` to the variance."""

    def make(channels: int, stats: Stats, kernel: int) -> Norm:
        if norm == "batch":
            return batch_norm(channels, bn_momentum, eps)
        if norm == "layer":
            return GroupNorm(channels, eps=eps)
        if norm == "group":
            return GroupNorm(channels, math.gcd(groups, channels), eps=eps)
        if norm == "rms":
            return GroupNorm(channels, center=False, eps=eps)
        if norm == "channel":
            return GroupNorm(channels, over_board=False, eps=eps)
        # zero padding: of a kernel's taps, on average this fraction falls on the board
        coverage = math.prod((n - (kernel - 1) / kernel) / n for n in board)
        moment, variance = (coverage * stat for stat in stats)
        # equinox initializes a convolution's weights uniformly in +-1/sqrt(fan in): its output's
        # variance is a third of its input's second moment
        if norm == "fixed":
            return FixedScale(channels, math.sqrt(3 / moment))
        # standardized weights have mean 0, so they cancel the input's mean: the output's variance
        # is the input's
        if norm == "ws":
            return FixedScale(channels, 1 / math.sqrt(variance), standardize=True)
        raise ValueError(f"no normalization {norm!r}")

    return make


def convolve(conv: eqx.nn.Conv2d, x: jax.Array, dtype: jnp.dtype) -> jax.Array:
    """`conv` of `x`, computing in `dtype`."""
    cast = eqx.tree_at(lambda c: c.weight, conv, conv.weight.astype(dtype))
    return cast(x.astype(dtype))


def conv_norm(
    conv: eqx.nn.Conv2d,
    norm: Norm,
    x: jax.Array,
    state: eqx.nn.State,
    dtype: jnp.dtype,
) -> tuple[jax.Array, eqx.nn.State]:
    """A convolution followed by its normalization (see `AZResnetConfig.norm`). The convolution
    computes in `dtype`; the output is float32 in training, `dtype` in inference mode.

    In training, normalization computes in float32 (BatchNorm's batch statistics are too coarse in
    bfloat16). BatchNorm in inference mode is a fixed per-channel affine map (see
    `inference_affine`), and so are "fixed" and "ws" always: they're folded into the convolution's
    weights and a bias, one pass over the activations instead of two (or more).
    """
    (y,), state = conv_norms([conv], [norm], x, state, dtype)
    return y, state


def conv_norms(
    convs: Sequence[eqx.nn.Conv2d],
    norms: Sequence[Norm],
    x: jax.Array,
    state: eqx.nn.State,
    dtype: jnp.dtype,
) -> tuple[list[jax.Array], eqx.nn.State]:
    """Convolutions of the same `x`, of one kernel size, each followed by its normalization, as
    `conv_norm` computes each, but as one convolution with all their output channels: one launch,
    and one read of `x`, for them all. In training their BatchNorms share their reductions too
    (see `batch_norms`); in inference mode BatchNorm folds into each's weights first, as always."""
    if len({c.weight.shape[1:] for c in convs}) != 1:
        raise ValueError("convolutions fused into one need the same kernel and inputs")
    weights, offsets = [], []
    for c, norm in zip(convs, norms, strict=True):
        if isinstance(norm, eqx.nn.BatchNorm) and norm.inference:
            scale, offset = inference_affine(norm, state)
            weights.append(c.weight * scale.reshape(-1, 1, 1, 1))
            offsets.append(offset)
        elif isinstance(norm, FixedScale):
            weights.append(norm.conv_weight(c.weight))
            offsets.append(norm.bias)
        else:
            weights.append(c.weight)
            offsets.append(None)
    whole = eqx.tree_at(lambda c: c.weight, convs[0], jnp.concatenate(weights))
    y = convolve(whole, x, dtype)

    # BatchNorms in training, all of them, normalize the whole output at once
    trained = [n for n in norms if isinstance(n, eqx.nn.BatchNorm) and not n.inference]
    together = len(trained) == len(norms)
    if together:
        y, state = batch_norms(trained, y.astype(jnp.float32), state)
    bounds = np.cumsum([w.shape[0] for w in weights])[:-1]
    outputs = []
    for part, norm, offset in zip(jnp.split(y, bounds), norms, offsets, strict=True):
        out_dtype = dtype if norm.inference else jnp.dtype(jnp.float32)
        if offset is not None:
            part = part.astype(out_dtype) + offset.reshape(-1, 1, 1).astype(out_dtype)
        elif isinstance(norm, eqx.nn.BatchNorm):
            if not together:
                part, state = batch_norms([norm], part.astype(jnp.float32), state)
        else:
            assert isinstance(norm, GroupNorm)
            part = norm(part).astype(out_dtype)
        outputs.append(part)
    return outputs, state


def norm_act(
    norm: Norm,
    x: jax.Array,
    state: eqx.nn.State,
    dtype: jnp.dtype,
    relu: bool = True,
) -> tuple[jax.Array, eqx.nn.State]:
    """A normalization of `x`, (channels, height, width), then a ReLU (unless not `relu`), as the
    "pre" layout puts before each convolution (see `AZResnetConfig.layout`): in float32 in
    training, `dtype` in inference mode."""
    if isinstance(norm, FixedScale):
        raise TypeError("fixed scales go after a convolution, not before")
    if isinstance(norm, eqx.nn.BatchNorm) and norm.inference:
        scale, offset = inference_affine(norm, state)
        y = x.astype(jnp.float32) * scale.reshape(-1, 1, 1) + offset.reshape(-1, 1, 1)
    elif isinstance(norm, eqx.nn.BatchNorm):
        y, state = batch_norms([norm], x.astype(jnp.float32), state)
    else:
        y = norm(x)
    if relu:
        y = jax.nn.relu(y)
    return (y.astype(dtype) if norm.inference else y), state


def board_pool(x: jax.Array) -> jax.Array:
    """KataGo's global pooling of (channels, height, width) features: each channel's mean and
    maximum over the board, (2 * channels,), in float32."""
    x = x.astype(jnp.float32)
    return jnp.concatenate([x.mean(axis=(1, 2)), x.max(axis=(1, 2))])


class ResidualBlock(eqx.Module):
    """Residual block for AlphaZero ResNet model, optionally with KataGo's global pooling bias (see
    `AZResnetConfig.pool_every`)."""

    conv1: eqx.nn.Conv2d
    norm1: Norm
    pool_linear: eqx.nn.Linear | None
    conv2: eqx.nn.Conv2d
    norm2: Norm
    pool_channels: int = eqx.field(static=True)

    def __init__(
        self,
        channels: int,
        pool_channels: int = 0,
        *,
        key: jax.Array,
        make_norm: NormMaker,
        stats: Stats,
    ):
        """
        Args:
            channels: number of channels
            pool_channels: channels of the first convolution's output pooled over the board to bias
                the others, 0 for no global pooling bias
            key: rng used to initialize parameters
            make_norm: makes the normalizations (see `norm_maker`)
            stats: the statistics of the block's input (see `Stats`)
        """
        key1, key2, key3 = jax.random.split(key, 3)
        self.conv1 = conv(channels, channels, 3, key1)
        self.norm1 = make_norm(channels, stats, 3)
        self.pool_linear = (
            eqx.nn.Linear(2 * pool_channels, channels - pool_channels, key=key3)
            if pool_channels
            else None
        )
        self.conv2 = conv(channels - pool_channels, channels, 3, key2)
        self.norm2 = make_norm(channels, residual_stats(0)[0], 3)
        self.pool_channels = pool_channels

    def __call__(
        self, x: jax.Array, state: eqx.nn.State, dtype: jnp.dtype
    ) -> tuple[jax.Array, eqx.nn.State]:
        y, state = conv_norm(self.conv1, self.norm1, x, state, dtype)
        if self.pool_linear is not None:
            y, pooled = y[: -self.pool_channels], y[-self.pool_channels :]
            bias = self.pool_linear(board_pool(jax.nn.relu(pooled)))
            y = y + bias.reshape(-1, 1, 1).astype(y.dtype)
        y = jax.nn.relu(y)
        y, state = conv_norm(self.conv2, self.norm2, y, state, dtype)
        return jax.nn.relu(x + y), state


class BottleneckBlock(eqx.Module):
    """KataGo's nested bottleneck residual block: a 1x1 convolution down to a narrower width, basic
    residual blocks at that width, and a 1x1 convolution back up."""

    down_conv: eqx.nn.Conv2d
    down_norm: Norm
    inner: list[ResidualBlock]
    up_conv: eqx.nn.Conv2d
    up_norm: Norm

    def __init__(
        self,
        channels: int,
        inner_channels: int,
        inner_pool_channels: list[int],
        *,
        key: jax.Array,
        make_norm: NormMaker,
        stats: Stats,
    ):
        """
        Args:
            channels: number of channels in and out
            inner_channels: number of channels of the inner blocks
            inner_pool_channels: each inner block's global pooling channels (see `ResidualBlock`),
                one per inner block
            key: rng used to initialize parameters
            make_norm: makes the normalizations (see `norm_maker`)
            stats: the statistics of the block's input (see `Stats`)
        """
        keys = jax.random.split(key, len(inner_pool_channels) + 2)
        self.down_conv = conv(channels, inner_channels, 1, keys[0])
        self.down_norm = make_norm(inner_channels, stats, 1)
        inner_stats = residual_stats(len(inner_pool_channels))
        self.inner = [
            ResidualBlock(
                inner_channels, pool, key=k, make_norm=make_norm, stats=block_stats
            )
            for pool, k, block_stats in zip(
                inner_pool_channels, keys[2:], inner_stats[:-1], strict=True
            )
        ]
        self.up_conv = conv(inner_channels, channels, 1, keys[1])
        self.up_norm = make_norm(channels, inner_stats[-1], 1)

    def __call__(
        self, x: jax.Array, state: eqx.nn.State, dtype: jnp.dtype
    ) -> tuple[jax.Array, eqx.nn.State]:
        y, state = conv_norm(self.down_conv, self.down_norm, x, state, dtype)
        y = jax.nn.relu(y)
        for block in self.inner:
            y, state = block(y, state, dtype)
        y, state = conv_norm(self.up_conv, self.up_norm, y, state, dtype)
        return jax.nn.relu(x + y), state


def zeroed(conv: eqx.nn.Conv2d) -> eqx.nn.Conv2d:
    """`conv` with its weights at zero: a residual branch ending in it starts adding nothing, so a
    pre-activation trunk starts as the stem's features (SkipInit, Fixup's zeroed last layer). With
    random branches, 16 of them drowned the stem's features (RMS 7 against 0.24 at 16x64), and the
    network learned 10-15 epochs late."""
    return eqx.tree_at(lambda c: c.weight, conv, jnp.zeros_like(conv.weight))


def frozen_offset(norm: Norm, channels: slice = slice(None)) -> Norm:
    """Returns `norm` with its learned offset's `channels` cut off from the gradient: for
    offsets a BatchNorm downstream cancels. Such an offset's true gradient is 0, but rounding
    (e.g. in bfloat16 training) gives it a small, noisy one, which Adam scales to full steps:
    a random walk that, with biases left out of weight decay, nothing pulls back. Frozen, they
    keep their initial 0."""
    if not isinstance(norm, eqx.nn.BatchNorm | GroupNorm) or norm.bias is None:
        raise TypeError(f"no learned offset to freeze in {norm!r}")
    bias = norm.bias
    frozen = bias.at[channels].set(jax.lax.stop_gradient(bias[channels]))
    return eqx.tree_at(lambda n: n.bias, norm, frozen)


def zero_scale(norm: Norm) -> Norm:
    """`norm` with its learned scale at zero: a residual branch ending in it starts adding nothing,
    as one ending in a `zeroed` convolution does, but the convolution before it starts random (a
    zeroed one under a normalization would never move: its output, and so its gradient, is 0)."""
    if not isinstance(norm, eqx.nn.BatchNorm | GroupNorm) or norm.weight is None:
        raise TypeError(f"no learned scale to zero in {norm!r}")
    return eqx.tree_at(lambda n: n.weight, norm, jnp.zeros_like(norm.weight))


class PreActBlock(eqx.Module):
    """A pre-activation residual block (see `AZResnetConfig.layout`): x + conv2(relu(norm2(conv1(
    relu(norm1(x)))))), optionally with KataGo's global pooling bias, from the last
    `pool_channels` of conv1's normalized output. conv2 starts at zero (see `zeroed`)."""

    norm1: Norm
    conv1: eqx.nn.Conv2d
    norm2: Norm
    pool_linear: eqx.nn.Linear | None
    conv2: eqx.nn.Conv2d
    pool_channels: int = eqx.field(static=True)

    def __init__(
        self,
        channels: int,
        pool_channels: int = 0,
        *,
        key: jax.Array,
        make_norm: NormMaker,
        stats: Stats,
    ):
        """
        Args:
            channels: number of channels
            pool_channels: channels of the first convolution's output pooled over the board to bias
                the others, 0 for no global pooling bias
            key: rng used to initialize parameters
            make_norm: makes the normalizations (see `norm_maker`)
            stats: unused: the normalizations before the convolutions need none
        """
        key1, key2, key3 = jax.random.split(key, 3)
        self.norm1 = make_norm(channels, stats, 3)
        self.conv1 = conv(channels, channels, 3, key1)
        self.norm2 = make_norm(channels, stats, 3)
        self.pool_linear = (
            eqx.nn.Linear(2 * pool_channels, channels - pool_channels, key=key3)
            if pool_channels
            else None
        )
        self.conv2 = zeroed(conv(channels - pool_channels, channels, 3, key2))
        self.pool_channels = pool_channels

    def __call__(
        self, x: jax.Array, state: eqx.nn.State, dtype: jnp.dtype
    ) -> tuple[jax.Array, eqx.nn.State]:
        y, state = norm_act(self.norm1, x, state, dtype)
        y = convolve(self.conv1, y, dtype)
        y, state = norm_act(self.norm2, y, state, dtype)
        if self.pool_linear is not None:
            y, pooled = y[: -self.pool_channels], y[-self.pool_channels :]
            bias = self.pool_linear(board_pool(pooled))
            y = y + bias.reshape(-1, 1, 1).astype(y.dtype)
        y = convolve(self.conv2, y, dtype)
        return x + y.astype(x.dtype), state


class PreActBottleneck(eqx.Module):
    """KataGo's nested bottleneck block in the pre-activation layout: x + up(relu(norm(inner(down(
    relu(norm(x))))))), the inner blocks pre-activation basic blocks. up starts at zero (see
    `zeroed`)."""

    down_norm: Norm
    down_conv: eqx.nn.Conv2d
    inner: list[PreActBlock]
    up_norm: Norm
    up_conv: eqx.nn.Conv2d

    def __init__(
        self,
        channels: int,
        inner_channels: int,
        inner_pool_channels: list[int],
        *,
        key: jax.Array,
        make_norm: NormMaker,
        stats: Stats,
    ):
        keys = jax.random.split(key, len(inner_pool_channels) + 2)
        self.down_norm = make_norm(channels, stats, 1)
        self.down_conv = conv(channels, inner_channels, 1, keys[0])
        self.inner = [
            PreActBlock(inner_channels, pool, key=k, make_norm=make_norm, stats=stats)
            for pool, k in zip(inner_pool_channels, keys[2:], strict=True)
        ]
        self.up_norm = make_norm(inner_channels, stats, 1)
        self.up_conv = zeroed(conv(inner_channels, channels, 1, keys[1]))

    def __call__(
        self, x: jax.Array, state: eqx.nn.State, dtype: jnp.dtype
    ) -> tuple[jax.Array, eqx.nn.State]:
        y, state = norm_act(self.down_norm, x, state, dtype)
        y = convolve(self.down_conv, y, dtype)
        for block in self.inner:
            y, state = block(y, state, dtype)
        y, state = norm_act(self.up_norm, y, state, dtype)
        y = convolve(self.up_conv, y, dtype)
        return x + y.astype(x.dtype), state


def square_taps(kernel: int) -> tuple[tuple[int, int], ...]:
    """Every (row, column) offset of a `kernel` x `kernel` filter (odd) from its centre."""
    if kernel % 2 == 0:
        raise ValueError(f"depthwise filters have an odd size, not {kernel}")
    r = range(-(kernel // 2), kernel // 2 + 1)
    return tuple((dy, dx) for dy in r for dx in r)


class Depthwise(eqx.Module):
    """A depthwise convolution of (channels, height, width) inputs: each channel filtered on its
    own, y[c, i, j] = sum over taps t of weight[c, t] * x[c, i + dy_t, j + dx_t], zero outside,
    by a filter with weights only at its `taps`' (dy, dx) offsets. Every offset of a k x k square
    makes the usual depthwise convolution; a sparse set reaches far for few weights. No bias."""

    weight: jax.Array
    taps: tuple[tuple[int, int], ...] = eqx.field(static=True)

    def __init__(
        self, channels: int, taps: tuple[tuple[int, int], ...], *, key: jax.Array
    ):
        self.taps = tuple((int(dy), int(dx)) for dy, dx in taps)
        if len(set(self.taps)) != len(self.taps) or not self.taps:
            raise ValueError(f"taps are distinct offsets, at least one: {taps}")
        # as equinox initializes a convolution: uniform in +-1/sqrt(fan in), the fan in the taps
        bound = 1 / math.sqrt(len(self.taps))
        self.weight = jax.random.uniform(
            key, (channels, len(self.taps)), minval=-bound, maxval=bound
        )

    @property
    def kernel_size(self) -> int:
        """The side of the smallest square filter, centred, that holds every tap."""
        return 2 * max(max(abs(dy), abs(dx)) for dy, dx in self.taps) + 1

    def dense(self) -> jax.Array:
        """The filters as a grouped convolution's (channels, 1, k, k) kernel, zero off the taps."""
        r = self.kernel_size // 2
        rows, cols = (np.array(a) + r for a in zip(*self.taps, strict=True))
        k = self.kernel_size
        kernel = jnp.zeros((self.weight.shape[0], k, k), self.weight.dtype)
        return kernel.at[:, rows, cols].set(self.weight)[:, None]

    def __call__(self, x: jax.Array, dtype: jnp.dtype) -> jax.Array:
        """The filters applied to `x`, computing in `dtype`: each channel's filter as a matrix from
        the squares to the squares (see `tap_index`), all channels one batched matrix product. A
        grouped convolution with a kernel as large as the grid ran 8x slower on a GPU."""
        channels, height, width = x.shape
        index = tap_index(self.taps, height, width)
        # one more weight, zero, for the pairs of squares no tap joins
        weight = jnp.pad(self.weight, ((0, 0), (0, 1)))[:, index]
        y = jnp.einsum(
            "cpq,cq->cp",
            weight.astype(dtype),
            x.reshape(channels, height * width).astype(dtype),
        )
        return y.reshape(channels, height, width)


@functools.cache
def tap_index(taps: tuple[tuple[int, int], ...], height: int, width: int) -> np.ndarray:
    """(squares, squares), squares = height * width row by row: which of `taps` joins square p to
    square q (q = p + its offset), or len(taps) where none does."""
    index = np.full((height * width, height * width), len(taps))
    rows, cols = np.divmod(np.arange(height * width), width)
    for t, (dy, dx) in enumerate(taps):
        r, c = rows + dy, cols + dx
        inside = (0 <= r) & (r < height) & (0 <= c) & (c < width)
        index[np.flatnonzero(inside), (r * width + c)[inside]] = t
    return index


class Mixer(Protocol):
    """A ConvNeXt block's step between squares in place of its depthwise filter, an equinox module
    an application supplies (see `AZResnetConfig.mixer`). `kernel_size` is the reach its
    normalization's initialization counts as a filter's size (see `norm_maker`)."""

    @property
    def kernel_size(self) -> int: ...

    def __call__(
        self, x: jax.Array, state: eqx.nn.State, dtype: jnp.dtype
    ) -> tuple[jax.Array, eqx.nn.State]: ...


class StemExtra(Protocol):
    """An application-supplied spatial feature module added to the stem's output (see
    `AZResnetConfig.stem_extra`). Takes the raw (height, width, in_channels) board input and
    returns (channels, height, width) features and updated state."""

    def __call__(
        self, x: jax.Array, state: eqx.nn.State, dtype: jnp.dtype
    ) -> tuple[jax.Array, eqx.nn.State]: ...


class GlobalBranch(Protocol):
    """An application-supplied global feature branch running alongside the trunk (see
    `AZResnetConfig.global_branch`). Takes the raw (height, width, in_channels) board input and
    returns a 1D (output_dim,) feature vector and updated state, fed into `PooledHeads`."""

    @property
    def output_dim(self) -> int: ...

    def __call__(
        self, x: jax.Array, state: eqx.nn.State, dtype: jnp.dtype
    ) -> tuple[jax.Array, eqx.nn.State]: ...


def glu_hidden_dim(channels: int, expand: int) -> int:
    """MAC-matched hidden width for a `ReLU-GLU` ConvNeXt MLP (`3 * C * H ~= 2 * C * expand * C`).

    Rounds to a multiple of 16 for widths >= 16 so every SIMD lane width divides both `H` and
    `2 * H` evenly (e.g. `80` at `C=64, expand=2`; `176` at `C=128, expand=2`).
    """
    raw = (2 * expand * channels) // 3
    if channels < 16:
        return max(1, raw)
    return max(16, ((raw + 8) // 16) * 16)


class PreActConvNeXt(eqx.Module):
    """ConvNeXt's block: x + project(relu(expand(norm(depthwise(x))))), a depthwise filter of the
    trunk itself (see `Depthwise`), one normalization, then a per-square MLP of 1x1 convolutions
    through `hidden` channels. With `glu=True`, uses a ReLU-gated linear unit (`relu(u) * v` with
    `expand` producing `2 * hidden` channels and global pooling / FiLM applied to the gate branch
    `u`). With global pooling, the last `pool_channels` of the normalized features, pooled over
    the board, bias the hidden channels. project starts at zero (see `zeroed`). Optionally
    normalized after expand and after project too, `expand_norm` and `project_norm`:
    x + project_norm(project(relu(expand_norm(expand(y)) + pool bias))), project_norm's scale then
    starting at zero instead (see `zero_scale`). An application's own step between squares may
    stand in for the depthwise filter (`mixer`).

    With expand_norm, its offset is the hidden channels' only one: the pooling bias's linear map
    has none of its own, which would only double the learning rate of their sum. With a
    BatchNorm there, which takes out any constant the first norm's offset adds through expand,
    that offset is frozen (see `frozen_offset`) but for the pooled channels'.

    With `film`, the pooled features scale the hidden channels too, before the bias:
    h * (1 + tanh(pool_gamma(pooled))) (see `AZResnetConfig.pool_film`). pool_gamma has no
    bias: a constant scale is the expand convolution's (or expand_norm's)."""

    dw: Depthwise | Mixer
    norm: Norm
    expand: eqx.nn.Conv2d
    expand_norm: Norm | None
    pool_linear: eqx.nn.Linear | None
    pool_gamma: eqx.nn.Linear | None
    project: eqx.nn.Conv2d
    project_norm: Norm | None
    pool_channels: int = eqx.field(static=True)
    glu: bool = eqx.field(static=True)

    def __init__(
        self,
        channels: int,
        hidden: int,
        taps: tuple[tuple[int, int], ...],
        pool_channels: int = 0,
        *,
        key: jax.Array,
        make_norm: NormMaker,
        stats: Stats,
        expand_norm: bool = False,
        project_norm: bool = False,
        mixer: Mixer | None = None,
        film: bool = False,
        glu: bool = False,
    ):
        """
        Args:
            channels: number of channels
            hidden: the MLP's hidden channels (gate/value width each when `glu=True`)
            taps: the depthwise filters' offsets (see `Depthwise`)
            pool_channels: normalized channels pooled over the board to bias the hidden ones, 0
                for no global pooling bias
            key: rng used to initialize parameters
            make_norm: makes the normalizations (see `norm_maker`)
            stats: unused: the normalizations need none
            expand_norm: normalize the hidden channels before their ReLU
            project_norm: normalize the output, its scale starting at zero
            mixer: the step between squares, in place of a depthwise filter of `taps`
            film: the pooled channels scale the hidden ones too (needs `pool_channels`)
            glu: use a ReLU-GLU (`relu(u) * v`) MLP instead of plain ReLU
        """
        if film and not pool_channels:
            raise ValueError(
                "FiLM scales by the global pooling: it needs pool_channels"
            )
        keys = jax.random.split(key, 4)
        self.dw = Depthwise(channels, taps, key=keys[0]) if mixer is None else mixer
        self.norm = make_norm(channels, stats, self.dw.kernel_size)
        expand_out = 2 * hidden if glu else hidden
        self.expand = conv(channels, expand_out, 1, keys[1])
        self.expand_norm = make_norm(expand_out, stats, 1) if expand_norm else None
        self.pool_linear = (
            eqx.nn.Linear(
                2 * pool_channels, hidden, use_bias=not expand_norm, key=keys[2]
            )
            if pool_channels
            else None
        )
        self.pool_gamma = None
        if film:
            # from zero: the scales start at exactly 1, the network as it would be without
            gamma = eqx.nn.Linear(
                2 * pool_channels, hidden, use_bias=False, key=keys[2]
            )
            self.pool_gamma = eqx.tree_at(
                lambda g: g.weight, gamma, jnp.zeros_like(gamma.weight)
            )
        self.project = conv(hidden, channels, 1, keys[3])
        if project_norm:
            self.project_norm = zero_scale(make_norm(channels, stats, 1))
        else:
            self.project, self.project_norm = zeroed(self.project), None
        self.pool_channels = pool_channels
        self.glu = glu

    def __call__(
        self, x: jax.Array, state: eqx.nn.State, dtype: jnp.dtype
    ) -> tuple[jax.Array, eqx.nn.State]:
        if isinstance(self.dw, Depthwise):
            y = self.dw(x, dtype)
        else:
            y, state = self.dw(x, state, dtype)
        norm = self.norm
        if isinstance(self.expand_norm, eqx.nn.BatchNorm):
            kept = y.shape[0] - self.pool_channels
            norm = frozen_offset(norm, slice(0, kept))
        y, state = norm_act(norm, y, state, dtype, relu=False)
        if self.expand_norm is None:
            h = convolve(self.expand, y, dtype)
        else:
            h, state = conv_norm(self.expand, self.expand_norm, y, state, dtype)
        if self.glu:
            hidden = h.shape[0] // 2
            u, v = h[:hidden], h[hidden:]
        else:
            u, v = h, None
        if self.pool_linear is not None:
            pooled = board_pool(y[-self.pool_channels :])
            if self.pool_gamma is not None:
                scale = 1.0 + jnp.tanh(self.pool_gamma(pooled))
                u = u * scale.reshape(-1, 1, 1).astype(u.dtype)
            bias = self.pool_linear(pooled)
            u = u + bias.reshape(-1, 1, 1).astype(u.dtype)
        h = jax.nn.relu(u) if v is None else jax.nn.relu(u) * v
        if self.project_norm is None:
            y = convolve(self.project, h, dtype)
        else:
            y, state = conv_norm(self.project, self.project_norm, h, state, dtype)
        return x + y.astype(x.dtype), state


Block = (
    ResidualBlock | BottleneckBlock | PreActBlock | PreActBottleneck | PreActConvNeXt
)


def checkpointed(
    block: Block, x: jax.Array, state: eqx.nn.State, dtype: jnp.dtype
) -> tuple[jax.Array, eqx.nn.State]:
    """Applies `block` under `jax.checkpoint`: differentiating it saves only its inputs, and computes
    its activations again in the backward pass."""
    params, static = eqx.partition(block, eqx.is_array)

    @jax.checkpoint
    def apply(
        params: Block, x: jax.Array, state: eqx.nn.State
    ) -> tuple[jax.Array, eqx.nn.State]:
        return eqx.combine(params, static)(x, state, dtype)

    return apply(params, x, state)


# the heads' outputs: the policy logits, the value head's outputs (before its tanh or softmax, see
# `AZResnetConfig.value_head`), and the score head's logits, None without one
HeadOutputs = tuple[jax.Array, jax.Array | None, jax.Array | None]


def score_head(hidden: int, bins: int, key: jax.Array) -> eqx.nn.Linear | None:
    """The score head's linear map from the value head's hidden layer (see
    `AZResnetConfig.score_bins`), None for `bins` 0. Its key is folded from the heads' so that
    the other heads' weights start as they would without it."""
    if not bins:
        return None
    return eqx.nn.Linear(hidden, bins, key=jax.random.fold_in(key, 1 << 16))


def value_outputs(
    value_linear: eqx.nn.Linear | None,
    score_linear: eqx.nn.Linear | None,
    policy: jax.Array,
    hidden: jax.Array,
) -> HeadOutputs:
    """The heads' outputs from the policy logits and the value head's hidden layer."""
    return (
        policy,
        None if value_linear is None else value_linear(hidden),
        None if score_linear is None else score_linear(hidden),
    )


class AlphaZeroHeads(eqx.Module):
    """AlphaZero's policy and value heads (see `AZResnetConfig.heads`)."""

    policy_conv: eqx.nn.Conv2d
    policy_norm: Norm
    policy_linear: eqx.nn.Linear
    value_conv: eqx.nn.Conv2d
    value_norm: Norm
    value_hidden: eqx.nn.Linear
    value_linear: eqx.nn.Linear | None
    score_linear: eqx.nn.Linear | None

    def __init__(
        self,
        channels: int,
        squares: int,
        num_actions: int,
        value_hidden_size: int,
        *,
        key: jax.Array,
        make_norm: NormMaker,
        stats: Stats,
        value_outputs: int = 1,
        score_bins: int = 0,
    ):
        """See `AZResnetConfig.heads`; `value_outputs` the value head's outputs (see
        `AZResnetConfig.value_head`), `score_bins` the score head's (0 for none)."""
        keys = jax.random.split(key, 5)
        self.policy_conv = conv(channels, 2, 1, keys[0])
        self.policy_norm = make_norm(2, stats, 1)
        self.policy_linear = eqx.nn.Linear(2 * squares, num_actions, key=keys[1])
        # as AlphaZero's: a 1x1 convolution to one channel, then a hidden layer
        self.value_conv = conv(channels, 1, 1, keys[2])
        self.value_norm = make_norm(1, stats, 1)
        self.value_hidden = eqx.nn.Linear(squares, value_hidden_size, key=keys[3])
        self.value_linear = (
            None
            if not value_outputs
            else eqx.nn.Linear(value_hidden_size, value_outputs, key=keys[4])
        )
        self.score_linear = score_head(value_hidden_size, score_bins, key)

    def __call__(
        self, x: jax.Array, state: eqx.nn.State, dtype: jnp.dtype
    ) -> tuple[HeadOutputs, eqx.nn.State]:
        """The policy logits, the value head's outputs (before its tanh or softmax) and the
        score head's logits (None without one)."""
        (policy, value), state = conv_norms(
            [self.policy_conv, self.value_conv],
            [self.policy_norm, self.value_norm],
            x,
            state,
            dtype,
        )
        policy = jax.nn.relu(policy)
        policy = self.policy_linear(policy.reshape(-1).astype(jnp.float32))

        value = jax.nn.relu(value)
        hidden = jax.nn.relu(self.value_hidden(value.reshape(-1).astype(jnp.float32)))
        return value_outputs(
            self.value_linear, self.score_linear, policy, hidden
        ), state


VALUE_ATTN_MAX_LOG_SCALE = math.log(16.0)


def board_phase_basis(raw_x: jax.Array, num_phases: int) -> jax.Array:
    """Smooth triangular basis weights over board occupancy progress (4..54 occupied squares on an
    8x8 board, clamped at the ends so all knots sit inside the non-solved training range), summing
    to 1.0, shape (num_phases,) float32. Strictly D4-invariant."""
    squares = raw_x.shape[0] * raw_x.shape[1]
    discs = jnp.sum(jnp.any(raw_x != 0, axis=-1), dtype=jnp.int32)
    span = (
        max(1.0, float(squares - 14)) if squares >= 20 else max(1.0, float(squares - 4))
    )
    pos = jnp.clip((discs.astype(jnp.float32) - 4.0) / span, 0.0, 1.0) * (
        num_phases - 1
    )
    centers = jnp.arange(num_phases, dtype=jnp.float32)
    weights = jnp.maximum(0.0, 1.0 - jnp.abs(pos - centers))
    return weights / jnp.maximum(jnp.sum(weights), 1e-6)


class PooledHeads(eqx.Module):
    """KataGo's policy and value heads, on features pooled over the board (see
    `AZResnetConfig.heads`), with optional multi-query attention pooling (`value_attn_queries`)
    and smooth game-phase FiLM/bias conditioning (`value_phase`) on the value/margin hidden layer."""

    policy_conv: eqx.nn.Conv2d
    policy_norm: Norm
    policy_pool_conv: eqx.nn.Conv2d
    policy_pool_norm: Norm
    policy_pool_linear: eqx.nn.Linear
    policy_square_conv: eqx.nn.Conv2d
    pass_linear: eqx.nn.Linear
    value_conv: eqx.nn.Conv2d
    value_norm: Norm
    value_attn_q: jax.Array | None
    value_attn_log_scale: jax.Array | None
    value_pool_norm: Norm | None
    value_hidden: eqx.nn.Linear
    value_phase_gamma: jax.Array | None
    value_phase_bias: jax.Array | None
    value_linear: eqx.nn.Linear | None
    score_linear: eqx.nn.Linear | None
    value_attn_queries: int = eqx.field(static=True)
    value_phase: int = eqx.field(static=True)

    def __init__(
        self,
        channels: int,
        head_channels: int,
        value_hidden_size: int,
        *,
        key: jax.Array,
        make_norm: NormMaker,
        stats: Stats,
        value_pool_norm: NormMaker | None = None,
        value_outputs: int = 1,
        score_bins: int = 0,
        extra_global_dim: int = 0,
        value_attn_queries: int = 0,
        value_phase: int = 0,
    ):
        """See `AZResnetConfig.heads`; `value_pool_norm` makes the normalization of the pooled
        value features (see `AZResnetConfig.value_pool_norm`), None for none; `value_outputs`
        the value head's outputs (see `AZResnetConfig.value_head`), `score_bins` the score
        head's (0 for none); `extra_global_dim` extra global features concatenated beside the
        pooled trunk features; `value_attn_queries` learned queries for D4-invariant attention
        pooling of the value feature map; `value_phase` smooth phase buckets for FiLM/bias
        conditioning on `value_hidden`."""
        if value_attn_queries < 0:
            raise ValueError(
                f"value_attn_queries must be >= 0, not {value_attn_queries}"
            )
        if value_phase < 0:
            raise ValueError(f"value_phase must be >= 0, not {value_phase}")
        keys = jax.random.split(key, 8)
        global_in = 2 * head_channels + extra_global_dim
        value_in = global_in + value_attn_queries * head_channels
        self.policy_conv = conv(channels, head_channels, 1, keys[0])
        self.policy_norm = make_norm(head_channels, stats, 1)
        self.policy_pool_conv = conv(channels, head_channels, 1, keys[1])
        self.policy_pool_norm = make_norm(head_channels, stats, 1)
        # no offset of its own: policy_norm's is the policy channels' (two would only double
        # the learning rate of their sum)
        self.policy_pool_linear = eqx.nn.Linear(
            global_in, head_channels, use_bias=False, key=keys[2]
        )
        self.policy_square_conv = conv(head_channels, 1, 1, keys[3])
        self.pass_linear = eqx.nn.Linear(global_in, 1, key=keys[4])
        self.value_conv = conv(channels, head_channels, 1, keys[5])
        self.value_norm = make_norm(head_channels, stats, 1)
        if value_attn_queries > 0:
            q_key = jax.random.fold_in(key, 2 << 16)
            self.value_attn_q = jax.random.normal(
                q_key, (value_attn_queries, head_channels)
            )
            self.value_attn_log_scale = jnp.full(
                (value_attn_queries,), math.log(4.0), dtype=jnp.float32
            )
        else:
            self.value_attn_q = None
            self.value_attn_log_scale = None
        self.value_pool_norm = (
            None if value_pool_norm is None else value_pool_norm(value_in, stats, 1)
        )
        self.value_hidden = eqx.nn.Linear(value_in, value_hidden_size, key=keys[6])
        if value_phase > 0:
            # Start at exact identity scale (1 + tanh(0) = 1) and zero bias.
            self.value_phase_gamma = jnp.zeros(
                (value_hidden_size, value_phase), dtype=jnp.float32
            )
            self.value_phase_bias = jnp.zeros(
                (value_hidden_size, value_phase), dtype=jnp.float32
            )
        else:
            self.value_phase_gamma = None
            self.value_phase_bias = None
        self.value_linear = (
            None
            if not value_outputs
            else eqx.nn.Linear(value_hidden_size, value_outputs, key=keys[7])
        )
        self.score_linear = score_head(value_hidden_size, score_bins, key)
        self.value_attn_queries = value_attn_queries
        self.value_phase = value_phase

    def no_decay_weights(self) -> list[jax.Array]:
        return [self.value_attn_q] if self.value_attn_q is not None else []

    def __call__(
        self,
        x: jax.Array,
        state: eqx.nn.State,
        dtype: jnp.dtype,
        extra_global: jax.Array | None = None,
        phase: jax.Array | None = None,
    ) -> tuple[HeadOutputs, eqx.nn.State]:
        """As `AlphaZeroHeads.__call__`, optionally concatenating `extra_global` features and
        conditioning the value hidden layer on `phase`."""
        # the three convolutions of the trunk's output as one
        (policy, pooled, value), state = conv_norms(
            [self.policy_conv, self.policy_pool_conv, self.value_conv],
            [self.policy_norm, self.policy_pool_norm, self.value_norm],
            x,
            state,
            dtype,
        )
        pooled = board_pool(jax.nn.relu(pooled))
        if extra_global is not None:
            pooled = jnp.concatenate([pooled, extra_global.astype(jnp.float32)])
        bias = self.policy_pool_linear(pooled)
        policy = jax.nn.relu(policy + bias.reshape(-1, 1, 1).astype(policy.dtype))
        squares = self.policy_square_conv(policy.astype(jnp.float32)).reshape(-1)
        policy = jnp.concatenate([squares, self.pass_linear(pooled)])

        val_act = jax.nn.relu(value)
        v_parts = [board_pool(val_act)]
        if self.value_attn_q is not None and self.value_attn_log_scale is not None:
            h_ch = val_act.shape[0]
            v_flat = val_act.astype(jnp.float32).reshape(h_ch, -1).T  # (S, H)
            k_norm = v_flat * jax.lax.rsqrt(
                jnp.sum(jnp.square(v_flat), axis=-1, keepdims=True) + 1e-6
            )
            q_norm = self.value_attn_q * jax.lax.rsqrt(
                jnp.sum(jnp.square(self.value_attn_q), axis=-1, keepdims=True) + 1e-6
            )
            scale = jnp.exp(
                jnp.minimum(self.value_attn_log_scale, VALUE_ATTN_MAX_LOG_SCALE)
            )
            attn_logits = scale[:, None] * jnp.matmul(q_norm, k_norm.T)  # (Q, S)
            attn_weights = jax.nn.softmax(attn_logits, axis=-1)
            attn_pooled = jnp.matmul(attn_weights, v_flat).reshape(-1)  # (Q * H,)
            v_parts.append(attn_pooled)
        if extra_global is not None:
            v_parts.append(extra_global.astype(jnp.float32))
        value_vec = v_parts[0] if len(v_parts) == 1 else jnp.concatenate(v_parts)
        if self.value_pool_norm is not None:
            # as a (features, 1, 1) map, normalized in float32 whatever the dtype
            value_vec, state = norm_act(
                self.value_pool_norm,
                value_vec.reshape(-1, 1, 1),
                state,
                jnp.dtype(jnp.float32),
                relu=False,
            )
            value_vec = value_vec.reshape(-1)
        h = self.value_hidden(value_vec)
        if self.value_phase_gamma is not None and self.value_phase_bias is not None:
            assert phase is not None
            phi = phase.astype(jnp.float32)
            p_gamma = jnp.matmul(self.value_phase_gamma, phi)
            p_bias = jnp.matmul(self.value_phase_bias, phi)
            h = h * (1.0 + jnp.tanh(p_gamma)) + p_bias
        hidden = jax.nn.relu(h)
        return value_outputs(
            self.value_linear, self.score_linear, policy, hidden
        ), state


@functools.cache
def board_orbits(height: int, width: int) -> np.ndarray:
    """(height, width), each square's orbit under the square board's 8 symmetries (rotations
    and reflections), numbered from 0: squares a symmetry maps onto each other share one. A
    square's orbit is its pair of distances to the nearest edge across rows and across columns,
    unordered: n (n + 1) / 2 orbits for n = ceil(height / 2), 10 on an 8x8 board."""
    if height != width:
        raise ValueError(
            f"orbits under rotations need a square board, not {height}x{width}"
        )
    rows, cols = np.indices((height, width))
    a, b = np.minimum(rows, height - 1 - rows), np.minimum(cols, width - 1 - cols)
    pairs = np.minimum(a, b) * height + np.maximum(a, b)
    _, orbit = np.unique(pairs, return_inverse=True)
    return orbit.reshape(height, width)


class AZResnet(eqx.Module):
    """Implements the AlphaZero ResNet model, and KataGo's variants of it (see `AZResnetConfig`).

    Create it with its state, BatchNorm's (empty with the other normalizations):
    `eqx.nn.make_with_state(AZResnet)(config, input_shape, key=key)`
    """

    stem_conv: eqx.nn.Conv2d
    stem_norm: Norm | None
    stem_extra: StemExtra | None
    stem_extra_block: int = eqx.field(static=True)
    global_branch: GlobalBranch | None
    parity_bias: jax.Array | None
    # (orbits * channels,), orbit by orbit: one dimension, so left out of weight decay as biases are
    orbit_bias: jax.Array | None
    blocks: list[Block]
    final_norm: Norm | None
    heads: AlphaZeroHeads | PooledHeads
    inference: bool
    inference_dtype: str = eqx.field(static=True)
    train_dtype: str = eqx.field(static=True)
    remat: bool = eqx.field(static=True)
    # see `AZResnetConfig`: what the value head predicts, and the score head's scores
    value_head: str = eqx.field(static=True)
    draw_value: float = eqx.field(static=True)
    score_bins: tuple[float, ...] | None = eqx.field(static=True)

    def __init__(
        self,
        config: AZResnetConfig,
        input_shape: tuple[int, int, int],
        *,
        key: jax.Array,
    ):
        """
        Args:
            config: network configuration
            input_shape: shape of a single (unbatched) input, (height, width, channels)
            key: rng used to initialize parameters
        """
        height, width, in_channels = input_shape
        stem_key, heads_key, *block_keys = jax.random.split(key, config.num_blocks + 2)
        channels = config.num_channels
        make_norm = norm_maker(
            config.norm, config.norm_groups, config.bn_momentum, (height, width)
        )
        pre = config.layout == "pre"
        if pre and config.norm in ("fixed", "ws"):
            raise ValueError(
                f'norm={config.norm} scales the convolution it follows: not with layout="pre"'
            )
        # initial conv layer: in the pre-activation layout, the trunk starts from it unnormalized
        # by default, a ConvNeXt trunk is normalized after every convolution
        convnext = config.block == "convnext"
        stem_norm = convnext if config.stem_norm is None else config.stem_norm
        expand_norm = convnext if config.expand_norm is None else config.expand_norm
        project_norm = convnext if config.project_norm is None else config.project_norm
        if config.stem_norm and not pre:
            raise ValueError(
                'stem_norm is the "pre" layout\'s option: "post" always has it'
            )
        if (expand_norm or project_norm) and not convnext:
            raise ValueError(
                'expand_norm and project_norm are block="convnext"\'s options'
            )
        if config.mixer is not None and not convnext:
            raise ValueError('mixer is block="convnext"\'s option')
        if config.pool_film and not (convnext and config.pool_every):
            raise ValueError('pool_film is block="convnext"\'s, with pool_every')
        if config.mlp != "relu" and not convnext:
            raise ValueError('mlp is block="convnext"\'s option')
        self.stem_conv = conv(in_channels, channels, 3, stem_key)
        self.stem_norm = (
            make_norm(channels, INPUT_STATS, 3) if stem_norm or not pre else None
        )
        if config.stem_extra is None and config.stem_extra_block != 0:
            raise ValueError("stem_extra_block requires stem_extra")
        if not (0 <= config.stem_extra_block <= config.num_blocks):
            raise ValueError(
                f"stem_extra_block must be in 0..{config.num_blocks}, "
                f"not {config.stem_extra_block}"
            )
        if config.stem_extra_block > 0 and not pre:
            raise ValueError('stem_extra_block > 0 requires layout="pre"')
        self.stem_extra = (
            None
            if config.stem_extra is None
            else config.stem_extra(
                channels,
                input_shape,
                key=jax.random.fold_in(stem_key, 1),
                make_norm=make_norm,
                stats=INPUT_STATS,
            )
        )
        self.stem_extra_block = config.stem_extra_block
        if config.global_branch is not None and config.heads != "pooled":
            raise ValueError('global_branch requires heads="pooled"')
        self.global_branch = (
            None
            if config.global_branch is None
            else config.global_branch(
                input_shape,
                key=jax.random.fold_in(stem_key, 2),
                make_norm=make_norm,
                stats=INPUT_STATS,
            )
        )
        self.parity_bias = jnp.zeros((channels,)) if config.parity else None
        self.orbit_bias = None
        if config.orbit_bias:
            orbits = int(board_orbits(height, width).max()) + 1
            self.orbit_bias = jnp.zeros((orbits * channels,))

        # residual blocks: the global pooling channels of each basic block, counting those inside
        # bottleneck blocks
        inner = config.bottleneck_inner if config.block == "bottleneck" else 1
        pool_channels = [
            config.pool_channels
            if config.pool_every and (i + 1) % config.pool_every == 0
            else 0
            for i in range(config.num_blocks * inner)
        ]
        stats = residual_stats(config.num_blocks)
        basic, bottleneck = (
            (PreActBlock, PreActBottleneck) if pre else (ResidualBlock, BottleneckBlock)
        )
        if config.block == "convnext":
            if not pre:
                raise ValueError('block="convnext" needs layout="pre"')
            taps = config.dw_taps or square_taps(config.dw_kernel)
            if isinstance(config.mixer, Sequence):
                if len(config.mixer) != config.num_blocks:
                    raise ValueError(
                        f"per-block mixer has {len(config.mixer)} entries, "
                        f"expected {config.num_blocks}"
                    )
                block_mixers = list(config.mixer)
            else:
                block_mixers = [config.mixer] * config.num_blocks
            is_glu = config.mlp == "relu_glu"
            hidden = (
                glu_hidden_dim(channels, config.expand)
                if is_glu
                else config.expand * channels
            )
            self.blocks = [
                PreActConvNeXt(
                    channels,
                    hidden,
                    taps,
                    pool,
                    key=k,
                    make_norm=make_norm,
                    stats=block_stats,
                    expand_norm=expand_norm,
                    project_norm=project_norm,
                    mixer=None
                    if make_mixer is None
                    else make_mixer(
                        channels,
                        key=jax.random.fold_in(k, 2),
                        make_norm=make_norm,
                        stats=block_stats,
                    ),
                    film=config.pool_film and bool(pool),
                    glu=is_glu,
                )
                for pool, k, block_stats, make_mixer in zip(
                    pool_channels, block_keys, stats[:-1], block_mixers, strict=True
                )
            ]
        elif config.block == "basic":
            self.blocks = [
                basic(channels, pool, key=k, make_norm=make_norm, stats=block_stats)
                for pool, k, block_stats in zip(
                    pool_channels, block_keys, stats[:-1], strict=True
                )
            ]
        else:
            self.blocks = [
                bottleneck(
                    channels,
                    config.bottleneck_channels or channels // 2,
                    pool_channels[i * inner : (i + 1) * inner],
                    key=k,
                    make_norm=make_norm,
                    stats=stats[i],
                )
                for i, k in enumerate(block_keys)
            ]

        # the pre-activation trunk's end: normalized, and a ReLU, before the heads
        self.final_norm = make_norm(channels, stats[-1], 1) if pre else None

        if (
            config.value_attn_queries or config.value_phase
        ) and config.heads == "alphazero":
            raise ValueError(
                'value_attn_queries and value_phase are heads="pooled"\'s options'
            )
        if config.value_pool_norm and config.heads == "alphazero":
            raise ValueError('value_pool_norm is heads="pooled"\'s option')
        if config.value_pool_norm and config.norm in ("fixed", "ws"):
            raise ValueError(
                f"norm={config.norm} scales a convolution: value_pool_norm has none to scale"
            )
        if config.value_head not in ("tanh", "wdl", "none"):
            raise ValueError(
                f'value_head is "tanh", "wdl" or "none", not {config.value_head!r}'
            )
        if config.draw_value and config.value_head != "wdl":
            raise ValueError('draw_value is value_head="wdl"\'s option')
        if config.value_head == "none" and not config.score_bins:
            raise ValueError(
                'value_head="none" requires score_bins (e.g. score_head=margin)'
            )
        if config.score_bins is not None and list(config.score_bins) != sorted(
            set(config.score_bins)
        ):
            raise ValueError("score_bins are distinct scores in increasing order")
        value_outputs = (
            3
            if config.value_head == "wdl"
            else (0 if config.value_head == "none" else 1)
        )
        score_bins = len(config.score_bins or ())
        self.value_head = config.value_head
        self.draw_value = float(config.draw_value)
        self.score_bins = (
            None
            if config.score_bins is None
            else tuple(float(b) for b in config.score_bins)
        )
        if config.heads == "alphazero":
            self.heads = AlphaZeroHeads(
                channels,
                height * width,
                config.policy_head_out_size,
                config.value_hidden_size,
                key=heads_key,
                make_norm=make_norm,
                stats=stats[-1],
                value_outputs=value_outputs,
                score_bins=score_bins,
            )
        else:
            if config.policy_head_out_size != height * width + 1:
                raise ValueError(
                    "the pooled heads output a logit per square and one to pass: "
                    f"{height * width + 1} actions, not {config.policy_head_out_size}"
                )
            self.heads = PooledHeads(
                channels,
                config.head_channels,
                config.value_hidden_size,
                key=heads_key,
                make_norm=make_norm,
                stats=stats[-1],
                value_pool_norm=norm_maker(
                    config.norm,
                    config.norm_groups,
                    config.bn_momentum,
                    (height, width),
                    eps=config.value_pool_norm_eps,
                )
                if config.value_pool_norm
                else None,
                value_outputs=value_outputs,
                score_bins=score_bins,
                extra_global_dim=(
                    0 if self.global_branch is None else self.global_branch.output_dim
                ),
                value_attn_queries=config.value_attn_queries,
                value_phase=config.value_phase,
            )
        self.inference = False
        self.inference_dtype = config.inference_dtype
        self.train_dtype = config.train_dtype
        self.remat = config.remat

    def orbit_map(self, height: int, width: int) -> jax.Array:
        """`orbit_bias` over the board, (channels, height, width) in float32: each square its
        orbit's (see `board_orbits`), less each channel's mean over the board. The mean would be
        a constant per channel, the stem's offset's; its gradient through this is 0."""
        assert self.orbit_bias is not None
        orbit = board_orbits(height, width)
        per_orbit = self.orbit_bias.reshape(int(orbit.max()) + 1, -1)
        bias = jnp.moveaxis(per_orbit[orbit], -1, 0).astype(jnp.float32)
        return bias - bias.mean(axis=(1, 2), keepdims=True)

    def __call__(
        self, x: jax.Array, state: eqx.nn.State, train_outputs: bool = False
    ) -> tuple[tuple[Any, ...], eqx.nn.State]:
        """((policy logits, value), state): the value (1,), the one a search reads (see
        `AZResnetConfig.value_head`). With `train_outputs`, ((policy logits, value, outputs),
        state), `outputs` by name what training needs besides: "wdl", the "wdl" value head's
        logits of a win, a draw and a loss; "score", the score head's logits (see
        `AZResnetConfig.score_bins`). Each only with its head."""
        # the convolutions compute in the inference dtype in inference mode (and so do the activations
        # between them), in the train dtype in training
        dtype = jnp.dtype(self.inference_dtype if self.inference else self.train_dtype)
        # parity of the non-zero input count, computed before casting to dtype (-1 even, +1 odd)
        raw_x = x
        parity = (
            2.0 * (jnp.sum(raw_x != 0, dtype=jnp.int32) & 1).astype(jnp.float32) - 1.0
            if self.parity_bias is not None
            else None
        )
        # inputs are channels-last (and may be e.g. boolean), equinox convolutions are channels-first
        x = jnp.moveaxis(raw_x, -1, 0).astype(dtype)
        # initial conv layer
        if self.stem_norm is None:
            # the pre-activation trunk, in float32 in training as the post-activation one is
            x = convolve(self.stem_conv, x, dtype)
            x = x if self.inference else x.astype(jnp.float32)
        else:
            x, state = conv_norm(self.stem_conv, self.stem_norm, x, state, dtype)
        if self.stem_extra is not None and self.stem_extra_block == 0:
            extra, state = self.stem_extra(raw_x, state, dtype)
            x = x + extra.astype(x.dtype)
        if self.parity_bias is not None:
            assert parity is not None
            x = x + (parity * self.parity_bias).reshape(-1, 1, 1).astype(x.dtype)
        if self.orbit_bias is not None:
            x = x + self.orbit_map(x.shape[1], x.shape[2]).astype(x.dtype)
        if self.stem_norm is not None and self.final_norm is None:
            # the pre-activation trunk starts from the normalized stem as it is
            x = jax.nn.relu(x)

        # residual blocks
        blocks = list(self.blocks)
        last = blocks[-1] if blocks else None
        if (
            isinstance(self.final_norm, eqx.nn.BatchNorm)
            and isinstance(last, PreActConvNeXt)
            and last.project_norm is not None
        ):
            # the last block's output offset adds a constant to the trunk that the final
            # BatchNorm takes out
            blocks[-1] = eqx.tree_at(
                lambda b: b.project_norm, last, frozen_offset(last.project_norm)
            )
        for i, block in enumerate(blocks):
            if self.remat and not self.inference:
                x, state = checkpointed(block, x, state, dtype)
            else:
                x, state = block(x, state, dtype)
            if self.stem_extra is not None and self.stem_extra_block == i + 1:
                extra, state = self.stem_extra(raw_x, state, dtype)
                x = x + extra.astype(x.dtype)

        if self.final_norm is not None:
            x, state = norm_act(self.final_norm, x, state, dtype)
        if isinstance(self.heads, PooledHeads):
            extra_global = None
            if self.global_branch is not None:
                extra_global, state = self.global_branch(raw_x, state, dtype)
            phase = (
                board_phase_basis(raw_x, self.heads.value_phase)
                if self.heads.value_phase > 0
                else None
            )
            (policy, value_out, score), state = self.heads(
                x, state, dtype, extra_global=extra_global, phase=phase
            )
        else:
            (policy, value_out, score), state = self.heads(x, state, dtype)
        outputs = {}
        if self.value_head == "wdl":
            assert value_out is not None
            outputs["wdl"] = value_out
            value = wdl_value(value_out, self.draw_value)[None]
        elif self.value_head == "none":
            assert score is not None and self.score_bins is not None
            probs = jax.nn.softmax(score.astype(jnp.float32), axis=-1)
            expected_margin = jnp.sum(
                probs * jnp.asarray(self.score_bins, jnp.float32), axis=-1
            )
            value = jnp.tanh(expected_margin / 6.5)[None]
        else:
            assert value_out is not None
            value = jnp.tanh(value_out)
        if score is not None:
            outputs["score"] = score
        if train_outputs:
            return (policy, value, outputs), state
        return (policy, value), state

    def weight_roles(self) -> Any:
        """Each parameter's role, as weight decay sees it (see `weight_roles`)."""
        return weight_roles(self)


# a parameter's role as weight decay sees it (see `weight_roles`)
NORMALIZED = "normalized"
UNNORMALIZED = "unnormalized"
NORM_SCALE = "norm_scale"
OTHER = "other"


def normalizes(norm: Norm | None) -> bool:
    """Whether `norm` makes the convolution before it scale-invariant, its output the same however
    its weights are scaled: BatchNorm and `GroupNorm`, and `FixedScale` with `standardize`."""
    return isinstance(norm, eqx.nn.BatchNorm | GroupNorm) or (
        isinstance(norm, FixedScale) and norm.standardize
    )


def _normalized_weights(net: AZResnet) -> list[Any]:
    """The leaves of `net`, or of a tree of its structure, at the weights a normalization follows
    directly (see `weight_roles`)."""
    found = []

    def add(weight: Any, norm: Norm | None) -> None:
        if normalizes(norm):
            found.append(weight)

    def basic(block: ResidualBlock | PreActBlock) -> None:
        if isinstance(block, ResidualBlock):
            add(block.conv1.weight, block.norm1)
            add(block.conv2.weight, block.norm2)
        else:
            # conv2's output joins the residual stream unnormalized
            add(block.conv1.weight, block.norm2)

    add(net.stem_conv.weight, net.stem_norm)
    for extra in (net.stem_extra, net.global_branch):
        fn = getattr(extra, "normalized_weights", None)
        if fn is not None:
            found.extend(fn())
    for block in net.blocks:
        if isinstance(block, ResidualBlock | PreActBlock):
            basic(block)
        elif isinstance(block, BottleneckBlock | PreActBottleneck):
            if isinstance(block, BottleneckBlock):
                add(block.down_conv.weight, block.down_norm)
                add(block.up_conv.weight, block.up_norm)
            for inner in block.inner:
                basic(inner)
        else:
            if isinstance(block.dw, Depthwise):
                add(block.dw.weight, block.norm)
            elif normalizes(block.norm):
                # a mixer's weights all count as its output does, normalized by the block's
                # norm: `GatedScan`'s filter, and its gate convolution, whose own normalization
                # the same `make_norm` makes
                found.extend(jax.tree.leaves(block.dw))
            add(block.expand.weight, block.expand_norm)
            add(block.project.weight, block.project_norm)
    heads = net.heads
    add(heads.policy_conv.weight, heads.policy_norm)
    add(heads.value_conv.weight, heads.value_norm)
    if isinstance(heads, PooledHeads):
        add(heads.policy_pool_conv.weight, heads.policy_pool_norm)
    return found


def weight_roles(net: AZResnet) -> Any:
    """Each of `net`'s parameters (its inexact arrays, `eqx.filter(net, eqx.is_inexact_array)`'s
    structure; `net` may be that already) by its role, for weight decay by role (see
    `core.training.train.adamw_by_role`):
    - `NORMALIZED`: weights of 2 or more dimensions a normalization follows directly (see
      `normalizes`), the convolutions before the trunk's and the heads' norms. Their output doesn't
      depend on their scale, so AdamW with decay `wd` holds their norm near sqrt(lr / wd)
    - `UNNORMALIZED`: the other weights of 2 or more dimensions: the heads' linear maps and output
      convolution, the global pooling's maps, and any convolution no normalization follows (a
      "pre" layout's unnormalized stem and residual branches' last convolutions). A gradient
      keeps pushing them outward (e.g. logits growing), so their norm settles near 1 / wd
    - `NORM_SCALE`: the normalizations' learned per-channel scales
    - `OTHER`: biases and offsets, and the remaining one-dimensional arrays"""
    params = eqx.filter(net, eqx.is_inexact_array)
    roles = jax.tree.map(lambda x: UNNORMALIZED if x.ndim >= 2 else OTHER, params)

    def is_norm(x: Any) -> bool:
        return isinstance(x, eqx.nn.BatchNorm | GroupNorm | FixedScale)

    def scales(tree: Any) -> list[Any]:
        norms = jax.tree.leaves(tree, is_leaf=is_norm)
        return [n.weight for n in norms if is_norm(n) and n.weight is not None]

    def relabel(where: Callable[[Any], list[Any]], old: str, new: str) -> None:
        nonlocal roles
        # a mixer's leaves come whole: only those of the role `old` change
        if where(roles):
            roles = eqx.tree_at(
                where, roles, replace_fn=lambda r: new if r == old else r
            )

    def no_decay(tree: Any) -> list[Any]:
        found = []
        for extra in (tree.stem_extra, tree.global_branch):
            fn = getattr(extra, "no_decay_weights", None)
            if fn is not None:
                found.extend(fn())
        for block in tree.blocks:
            if isinstance(block, PreActConvNeXt):
                fn = getattr(block.dw, "no_decay_weights", None)
                if fn is not None:
                    found.extend(fn())
        fn = getattr(tree.heads, "no_decay_weights", None)
        if fn is not None:
            found.extend(fn())
        return found

    relabel(scales, OTHER, NORM_SCALE)
    relabel(no_decay, UNNORMALIZED, OTHER)
    relabel(_normalized_weights, UNNORMALIZED, NORMALIZED)
    return roles


def _is_convnext(x: Any) -> bool:
    return isinstance(x, PreActConvNeXt)


def convnext_blocks(tree: Any) -> list[PreActConvNeXt]:
    """Every `PreActConvNeXt` block in `tree`, a network or its parameters (e.g. its inexact
    arrays, as `eqx.filter` leaves them), in the order of its leaves."""
    return [x for x in jax.tree.leaves(tree, is_leaf=_is_convnext) if _is_convnext(x)]


def dead_hidden_channels(block: PreActConvNeXt, threshold: float = 1e-3) -> jax.Array:
    """Which of `block`'s hidden channels are dead, (hidden,) booleans: its `expand` row's norm or
    its `project` column's under `threshold`.

    A hidden channel dies when its pre-activation stops firing on every square (with expand_norm,
    its scale shrank while its offset stayed negative): its ReLU passes no gradient, and weight
    decay takes both its rows to exactly 0, a fixed point nothing leaves. Note that a `project`
    without `project_norm` starts at zero (see `zeroed`), so before any training every channel
    of such a block counts as dead."""
    expand = block.expand.weight
    expand_rows = expand.reshape(expand.shape[0], -1)
    project_cols = jnp.moveaxis(block.project.weight, 1, 0)
    project_cols = project_cols.reshape(project_cols.shape[0], -1)
    if block.glu:
        hidden = project_cols.shape[0]
        gate_dead = jnp.linalg.norm(expand_rows[:hidden], axis=1) < threshold
        val_dead = jnp.linalg.norm(expand_rows[hidden:], axis=1) < threshold
        return (
            gate_dead | val_dead | (jnp.linalg.norm(project_cols, axis=1) < threshold)
        )
    return (jnp.linalg.norm(expand_rows, axis=1) < threshold) | (
        jnp.linalg.norm(project_cols, axis=1) < threshold
    )


def dead_expand_mask(tree: Any, threshold: float = 1e-3) -> list[jax.Array]:
    """`dead_hidden_channels` of each of `tree`'s `PreActConvNeXt` blocks, in order (see
    `convnext_blocks`)."""
    return [dead_hidden_channels(b, threshold) for b in convnext_blocks(tree)]


def dead_expand_count(tree: Any, threshold: float = 1e-3) -> jax.Array:
    """The dead hidden channels of all of `tree`'s `PreActConvNeXt` blocks (see
    `dead_hidden_channels`), an int32 scalar: 0 for a network without any."""
    total = jnp.zeros((), jnp.int32)
    for dead in dead_expand_mask(tree, threshold):
        total = total + dead.sum(dtype=jnp.int32)
    return total


def _hidden_mask(dead: jax.Array, axis: int, ndim: int) -> jax.Array:
    """`dead`, (hidden,), shaped to broadcast along `axis` of an array of `ndim` dimensions."""
    shape = [1] * ndim
    shape[axis] = dead.shape[0]
    return dead.reshape(shape)


def _revive_block(
    key: jax.Array,
    block: PreActConvNeXt,
    dead: jax.Array,
    nn_state: eqx.nn.State | None,
) -> tuple[PreActConvNeXt, PreActConvNeXt, eqx.nn.State | None]:
    """`block` with its `dead` hidden channels revived (see `revive_dead_expand_channels`), a
    block of booleans shaped as it is, False at each array element revived, and `nn_state` with
    `expand_norm`'s running statistics of those channels reset."""
    expand = block.expand.weight
    # as equinox initializes a convolution: uniform in +-1/sqrt(fan in)
    bound = 1 / math.sqrt(math.prod(expand.shape[1:]))
    fresh = jax.random.uniform(
        key, expand.shape, expand.dtype, minval=-bound, maxval=bound
    )
    # (the array, its hidden channels' axis, what a revived channel's slice becomes, uses double mask for GLU)
    dead_expand = jnp.concatenate([dead, dead]) if block.glu else dead
    slots: list[tuple[Callable[[Any], Any], int, Any, jax.Array]] = [
        (lambda b: b.expand.weight, 0, fresh, dead_expand),
        # contributes exactly 0 at first: the network's outputs don't change
        (lambda b: b.project.weight, 1, 0.0, dead),
    ]
    norm = block.expand_norm
    if norm is not None:
        # the normalization as initialized: the channel fires on about half the squares
        if norm.weight is not None:
            slots.append((lambda b: b.expand_norm.weight, 0, 1.0, dead_expand))
        if norm.bias is not None:
            slots.append((lambda b: b.expand_norm.bias, 0, 0.0, dead_expand))
    if block.pool_linear is not None:
        slots.append((lambda b: b.pool_linear.weight, 0, 0.0, dead))
        if block.pool_linear.bias is not None:
            slots.append((lambda b: b.pool_linear.bias, 0, 0.0, dead))
    if block.pool_gamma is not None:
        slots.append((lambda b: b.pool_gamma.weight, 0, 0.0, dead))

    kept = jax.tree.map(lambda x: jnp.ones(jnp.shape(x), bool), block)
    for get, axis, value, dmask in slots:
        old = get(block)
        mask = _hidden_mask(dmask, axis, old.ndim)
        block = eqx.tree_at(get, block, jnp.where(mask, value, old))
        kept = eqx.tree_at(get, kept, get(kept) & ~mask)

    if isinstance(norm, eqx.nn.BatchNorm) and nn_state is not None:
        assert norm.batch_counter is not None and norm.batch_state_index is not None
        steps = nn_state.get(norm.batch_counter)
        mean, var = nn_state.get(norm.batch_state_index)
        # the running averages are stored scaled by 1 - momentum^steps (see `inference_affine`):
        # these read back as mean 0 and variance 1
        debias = jnp.where(steps == 0, 1, 1 - norm.momentum**steps).astype(var.dtype)
        nn_state = nn_state.set(
            norm.batch_state_index,
            (
                jnp.where(dead_expand, 0, mean),
                jnp.where(dead_expand, debias, var),
            ),
        )
    return block, kept, nn_state


def revive_dead_expand_channels(
    key: jax.Array,
    params: Any,
    nn_state: eqx.nn.State | None,
    opt_state: Any,
    threshold: float = 1e-3,
) -> tuple[Any, eqx.nn.State | None, Any, jax.Array]:
    """Revives the dead hidden channels (see `dead_hidden_channels`) of every `PreActConvNeXt`
    block in `params` without changing what the network computes (Continual Backprop's
    reinitialization of dead units, with the outgoing weights at zero).

    Each dead channel's `expand` row is drawn afresh, as equinox initializes it; its `project`
    column is set to 0, so the channel adds exactly nothing yet, but its activation, no longer 0
    everywhere, gives that column a gradient from the next step. `expand_norm`, if any, is reset
    for it to its initial scale 1 and offset 0, a BatchNorm's running statistics to mean 0 and
    variance 1 (as `inference_affine` reads them back), and the pooling bias's and FiLM scale's
    weights for it to 0. The ReLU stays exact: a native kernel may rely on its zeros. Exactly
    unchanged with a normalization of each hidden channel on its own (BatchNorm, or none); a
    GroupNorm across them (e.g. norm="layer") takes the fresh channel into its statistics.

    In `opt_state`, every subtree shaped as `params` (e.g. Adam's moments, SGD's momentum) has its
    revived elements set to 0, the rest unchanged.

    Pure, and compatible with `jax.jit`.

    Args:
        key: rng for the fresh `expand` rows
        params: the network's parameters, e.g. `eqx.filter(nn, eqx.is_inexact_array)`
        nn_state: the network's state (e.g. BatchNorm's running statistics), or None
        opt_state: the optimizer's state for `params`
        threshold: see `dead_hidden_channels`

    Returns:
        tuple: params, nn_state and opt_state revived, and the number of channels revived (an
        int32 scalar)
    """
    if nn_state is not None:
        # a copy: `State.set` invalidates the state it's called on
        nn_state = jax.tree.map(lambda x: x, nn_state)
    leaves, treedef = jax.tree.flatten(params, is_leaf=_is_convnext)
    new_leaves, kept_leaves = [], []
    revived = jnp.zeros((), jnp.int32)
    index = 0
    for leaf in leaves:
        if _is_convnext(leaf):
            dead = dead_hidden_channels(leaf, threshold)
            leaf, kept, nn_state = _revive_block(
                jax.random.fold_in(key, index), leaf, dead, nn_state
            )
            revived = revived + dead.sum(dtype=jnp.int32)
            index += 1
        else:
            kept = jax.tree.map(lambda x: jnp.ones(jnp.shape(x), bool), leaf)
        new_leaves.append(leaf)
        kept_leaves.append(kept)
    kept_tree = jax.tree.unflatten(treedef, kept_leaves)
    params_def = jax.tree.structure(params)

    def like_params(x: Any) -> bool:
        return jax.tree.structure(x) == params_def

    def reset(x: Any) -> Any:
        if not like_params(x):
            return x
        return jax.tree.map(
            lambda m, k: jnp.where(k, m, jnp.zeros_like(m)), x, kept_tree
        )

    opt_state = jax.tree.map(reset, opt_state, is_leaf=like_params)
    return jax.tree.unflatten(treedef, new_leaves), nn_state, opt_state, revived
