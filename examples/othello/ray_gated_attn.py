"""Othello's ray-gated self-attention: a ConvNeXt block's step between squares that attends from
every square to every other, the attention along the rays blocked by gates as `GatedScan`'s taps
are (see `RayGatedAttention`). It stands in for the blocks' depthwise filter as
`core.networks.azresnet.AZResnetConfig.mixer`, named in a network spec as rgsa_blocks=all or
rgsa_blocks=I (see `game.network_options`)."""

import functools
import math
from typing import NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from gated_scan import DIRECTIONS, GATE_OFFSET, scan_lines

from core.networks.azresnet import (
    Norm,
    NormMaker,
    Stats,
    conv,
    conv_norms,
    convolve,
)

# the cap on a head's logit scale: its cosine similarities times at most this
MAX_LOGIT_SCALE = 100.0


def rgsa_mixer(heads: int = 4, board: tuple[int, int] = (8, 8)) -> functools.partial:
    """Makes the ConvNeXt blocks' `RayGatedAttention`s of `heads` on a `board`, as
    `AZResnetConfig.mixer`."""
    return functools.partial(RayGatedAttention, heads=heads, board=board)


class RayTables(NamedTuple):
    """The square pairs' lookups of a board, (squares, squares) each, as `RayGatedAttention`
    takes them.

    Attributes:
        between: (paths, squares), how many times each path along a ray passes each square
            (`gated_scan.ScanLines.between`, of rays to the board's edge)
        path: each (p, q)'s path along the ray from p to q, or `paths` (a zero's index) where no
            square is between them or they share no ray
        offset: each (p, q)'s relative offset (dy, dx) of q from p, as an index into a
            (2 height - 1, 2 width - 1) table
    """

    between: np.ndarray
    path: np.ndarray
    offset: np.ndarray


@functools.cache
def ray_tables(height: int, width: int) -> RayTables:
    """The `RayTables` of a (height, width) board."""
    lines = scan_lines(DIRECTIONS, max(height, width) - 1, height, width)
    squares = height * width
    paths = lines.between.shape[0]
    path = np.full((squares, squares), paths, np.int32)
    p, q, _, mask = lines.by_path
    for e in range(p.shape[0]):
        for s in np.flatnonzero(mask[e]):
            path[p[e, s], q[e, s]] = e
    rows, cols = np.divmod(np.arange(squares), width)
    dy = rows[None, :] - rows[:, None] + height - 1
    dx = cols[None, :] - cols[:, None] + width - 1
    offset = (dy * (2 * width - 1) + dx).astype(np.int32)
    return RayTables(lines.between, path, offset)


class RayGatedAttention(eqx.Module):
    """Self-attention over the board's squares with QK-norm, its logits biased by the rays' gates
    and by each pair's relative offset: for head h,
    attn[h, p, q] = softmax over q of
        scale[h] cos(Q[h, p], K[h, q]) + sum over the squares s between p and q of log g[h, s]
        + rel[h, q - p],
    out = out_proj(attn V). Along a ray, the sum's exp is the product of the gates between, as
    `GatedScan`'s taps; pairs with no square between, or on no common ray, get no gate term. A
    gate is a sigmoid of a 1x1 convolution of the input, normalized, starting near 1 (its norm's
    offset at `GATE_OFFSET`), one gate channel a head.

    Q, K and V come from one 1x1 convolution, normalized (BatchNorm's offsets act as their
    biases). Q and K are then L2-normalized per head, so their convolution's scale, which weight
    decay shrinks, can't move the logits; each head's logit scale is learned as its log, starting
    at log sqrt(head width) (unit-variance logits at initialization, as plain attention's), capped
    at `MAX_LOGIT_SCALE`. out_proj has no normalization of its own: the block's norm follows it.
    The log-scales and the relative biases are stored flat, 1-D, so weight decay leaves them
    alone (see `core.training.train.weight_decay_mask`); the relative biases start at 0."""

    qkv_conv: eqx.nn.Conv2d
    qkv_norm: Norm
    gate_conv: eqx.nn.Conv2d
    gate_norm: Norm
    log_scale: jax.Array
    rel_bias: jax.Array
    out_proj: eqx.nn.Conv2d
    heads: int = eqx.field(static=True)
    board: tuple[int, int] = eqx.field(static=True)

    def __init__(
        self,
        channels: int,
        heads: int,
        board: tuple[int, int],
        *,
        key: jax.Array,
        make_norm: NormMaker,
        stats: Stats,
    ):
        if channels % heads:
            raise ValueError(f"{heads} heads don't divide {channels} channels")
        keys = jax.random.split(key, 3)
        self.heads = heads
        self.board = (int(board[0]), int(board[1]))
        self.qkv_conv = conv(channels, 3 * channels, 1, keys[0])
        self.qkv_norm = make_norm(3 * channels, stats, 1)
        self.gate_conv = conv(channels, heads, 1, keys[1])
        norm = make_norm(heads, stats, 1)
        self.gate_norm = eqx.tree_at(
            lambda n: n.bias, norm, jnp.full((heads,), GATE_OFFSET)
        )
        self.log_scale = jnp.full((heads,), 0.5 * math.log(channels // heads))
        height, width = self.board
        self.rel_bias = jnp.zeros((heads * (2 * height - 1) * (2 * width - 1),))
        self.out_proj = conv(channels, channels, 1, keys[2])

    @property
    def kernel_size(self) -> int:
        """The whole board's reach."""
        return 2 * max(self.board) - 1

    def projections(
        self, x: jax.Array, state: eqx.nn.State, dtype: jnp.dtype
    ) -> tuple[jax.Array, jax.Array, eqx.nn.State]:
        """Q, K and V, (3, heads, squares, head width), and the gate logits, (heads, squares),
        float32."""
        channels = x.shape[0]
        (qkv, logits), state = conv_norms(
            [self.qkv_conv, self.gate_conv],
            [self.qkv_norm, self.gate_norm],
            x,
            state,
            dtype,
        )
        qkv = qkv.astype(jnp.float32).reshape(3, self.heads, channels // self.heads, -1)
        logits = logits.astype(jnp.float32).reshape(self.heads, -1)
        return jnp.swapaxes(qkv, -1, -2), logits, state

    def logits(self, q: jax.Array, k: jax.Array, gate_logits: jax.Array) -> jax.Array:
        """The attention logits, (heads, squares, squares), float32, of Q and K (heads, squares,
        head width) and the gate logits (heads, squares)."""
        tables = ray_tables(*self.board)
        q = q * jax.lax.rsqrt(jnp.sum(q * q, -1, keepdims=True) + 1e-6)
        k = k * jax.lax.rsqrt(jnp.sum(k * k, -1, keepdims=True) + 1e-6)
        scale = jnp.exp(jnp.minimum(self.log_scale, math.log(MAX_LOGIT_SCALE)))
        content = scale[:, None, None] * jnp.einsum("hpd,hqd->hpq", q, k)
        # the paths' sums of log gates, exactly (the default on a GPU rounds to TF32)
        paths = jnp.einsum(
            "eq,hq->he",
            tables.between,
            jax.nn.log_sigmoid(gate_logits),
            precision="highest",
        )
        paths = jnp.concatenate([paths, jnp.zeros((self.heads, 1))], axis=1)
        rel = self.rel_bias.reshape(self.heads, -1)
        return content + paths[:, tables.path] + rel[:, tables.offset]

    def __call__(
        self, x: jax.Array, state: eqx.nn.State, dtype: jnp.dtype
    ) -> tuple[jax.Array, eqx.nn.State]:
        """Applies the attention to `x` (channels, height, width), returning float32 as
        `GatedScan` does: the block's norm after it computes in float32 anyway."""
        channels, height, width = x.shape
        if (height, width) != self.board:
            raise ValueError(f"made for a {self.board} board, not {(height, width)}")
        (q, k, v), gate_logits, state = self.projections(x, state, dtype)
        attn = jax.nn.softmax(self.logits(q, k, gate_logits), axis=-1)
        out = jnp.einsum("hpq,hqd->hdp", attn, v).reshape(channels, height, width)
        return convolve(self.out_proj, out, dtype).astype(jnp.float32), state
