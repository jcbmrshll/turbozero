"""`GatedScan`'s sum along the lines as GPU kernels (Pallas on Triton), forward and backward.

A GPU thread holds one board's channel and walks the lines of the board itself, everything
unrolled: along each direction, each output square's taps are summed by Horner's scheme from
the far end, s = w[k] x[k] + g[k] s, as the CPU network does (`cpu_net.h`'s `scan_direction`),
so no product of gates is formed and nothing the size of (squares, taps) exists outside the
thread. Each direction reads one gate axis's gates (`Config.axes`), so splitting the gates by
direction costs no arithmetic. The backward pass saves only the inputs and the gate logits; its three cotangents come
from two kernels: the input's is the same scan walking each line the other way, and the gates'
and weights' come from one more walk of the lines. The weights' sum over the batch is done
inside the kernel, a chunk of boards at a time: the kernels take a whole batch (`gated_scan`'s
`scan_p` hands them the network's vmapped batch as one).
"""

import functools
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import triton as plgpu

# the threads a block of the kernels aims for: boards x channels
THREADS = 128
# the most chunks of boards a block of the weights' kernel sums before writing, and the fewest
# blocks it keeps the GPU busy with
CHUNKS = 8
MIN_BLOCKS = 256


class Lines(NamedTuple):
    """A scan's lines: for each step, the runs of squares along it that stay on the board, each
    a tuple of 2 or more flat square indices in the step's order."""

    steps: tuple[tuple[tuple[int, ...], ...], ...]
    squares: int


@functools.cache
def scan_lines(steps: tuple[tuple[int, int], ...], height: int, width: int) -> Lines:
    def inside(row: int, col: int) -> bool:
        return 0 <= row < height and 0 <= col < width

    runs = []
    for dy, dx in steps:
        lines = []
        for row in range(height):
            for col in range(width):
                if inside(row - dy, col - dx):
                    continue  # not where a line starts
                line = []
                r, c = row, col
                while inside(r, c):
                    line.append(r * width + c)
                    r, c = r + dy, c + dx
                if len(line) > 1:
                    lines.append(tuple(line))
        runs.append(tuple(lines))
    return Lines(tuple(runs), height * width)


class Config(NamedTuple):
    """What the kernels are compiled for, beside the arrays' shapes: `axes`, each step's gate
    axis, which of the gates' axes (see `forward`) gates the lines along it."""

    steps: tuple[tuple[int, int], ...]
    axes: tuple[int, ...]
    length: int
    height: int
    width: int
    interpret: bool


def tap(config: Config, direction: int, k: int) -> int:
    """The weight's column of the tap `k` squares out along `direction`."""
    return 1 + direction * config.length + k - 1


def board_block(batch: int, channels: int) -> int:
    """The boards a block of the kernels holds: `THREADS` threads if the batch divides."""
    boards = max(1, THREADS // channels)
    while batch % boards:
        boards //= 2
    return boards


def scan_body(config: Config, reverse: bool, x_ref, g_ref, w_ref, y_ref) -> None:
    """y = the scan of x (forward), or, `reverse`, its transpose: each line walked the other
    way, the same weights."""
    lines = scan_lines(config.steps, config.height, config.width)

    def x_at(s):
        return x_ref[:, s].astype(jnp.float32)

    def g_at(a, s):
        return g_ref[:, s, a][:, :, None]

    def w_at(t):
        return w_ref[t][None]

    acc = [w_at(0) * x_at(s) for s in range(lines.squares)]
    for d, runs in enumerate(lines.steps):
        a = config.axes[d]
        w = [w_at(tap(config, d, k)) for k in range(1, config.length + 1)]
        for line in runs:
            line = line[::-1] if reverse else line
            n = len(line)
            xs = [x_at(s) for s in line]
            gs = [None] + [g_at(a, s) for s in line[1:-1]]
            for i in range(n - 1):
                reach = min(config.length, n - 1 - i)
                h = w[reach - 1] * xs[i + reach]
                for k in range(reach - 1, 0, -1):
                    h = w[k - 1] * xs[i + k] + gs[i + k] * h
                acc[line[i]] = acc[line[i]] + h
    for s in range(lines.squares):
        y_ref[:, s] = acc[s].astype(y_ref.dtype)


def grad_body(config: Config, boards: int, chunks: int, refs) -> None:
    """The gates' cotangents (summed over each gate's channels, each axis's its own) and the
    weights' partial cotangents of the scan, `chunks` chunks of `boards` boards in turn."""
    x_ref, g_ref, w_ref, u_ref, gbar_ref, wbar_ref = refs
    lines = scan_lines(config.steps, config.height, config.width)
    taps = 1 + len(config.steps) * config.length
    axis_count = g_ref.shape[2]

    def chunk(c, wacc):
        rows = pl.ds(c * boards, boards)

        def x_at(s):
            return x_ref[rows, s].astype(jnp.float32)

        def g_at(a, s):
            return g_ref[rows, s, a][:, :, None]

        def u_at(s):
            return u_ref[rows, s]

        wacc = list(wacc)
        for s in range(lines.squares):
            wacc[0] = wacc[0] + u_at(s) * x_at(s)
        # each axis's, each square's
        gacc: list[list[Any]] = [[None] * lines.squares for _ in range(axis_count)]
        for d, runs in enumerate(lines.steps):
            a = config.axes[d]
            w = [w_ref[tap(config, d, k)][None] for k in range(1, config.length + 1)]
            for line in runs:
                n = len(line)
                xs = [x_at(s) for s in line]
                gs = [None] + [g_at(a, s) for s in line[1:-1]]
                us = [u_at(s) for s in line[:-1]]
                for i in range(n - 1):
                    reach = min(config.length, n - 1 - i)
                    # Horner's partial sums from the far end: h[k] = what lies k or more out,
                    # seen from k out
                    h: list[Any] = [None] * (reach + 1)
                    h[reach] = w[reach - 1] * xs[i + reach]
                    for k in range(reach - 1, 1, -1):
                        h[k] = w[k - 1] * xs[i + k] + gs[i + k] * h[k + 1]
                    # e = the output's cotangent times the gates before k
                    e = us[i]
                    for k in range(1, reach + 1):
                        t = tap(config, d, k)
                        wacc[t] = wacc[t] + e * xs[i + k]
                        if k < reach:
                            s = line[i + k]
                            term = e * h[k + 1]
                            old = gacc[a][s]
                            gacc[a][s] = term if old is None else old + term
                            e = e * gs[i + k]
        for a in range(axis_count):
            for s in range(lines.squares):
                if gacc[a][s] is None:
                    gbar_ref[rows, s, a] = jnp.zeros(
                        (boards, gbar_ref.shape[3]), jnp.float32
                    )
                else:
                    gbar_ref[rows, s, a] = jnp.sum(gacc[a][s], axis=2)
        return tuple(wacc)

    zero = jnp.zeros((boards, *w_ref.shape[1:]), jnp.float32)
    wacc = (zero,) * taps
    if chunks == 1:
        wacc = chunk(0, wacc)
    else:
        wacc = jax.lax.fori_loop(0, chunks, chunk, wacc)
    for t in range(taps):
        wbar_ref[0, t] = jnp.sum(wacc[t], axis=0)


def warps(boards: int, channels: int) -> int:
    return max(1, boards * channels // 32)


def scan_call(
    config: Config,
    reverse: bool,
    x: jax.Array,
    gates: jax.Array,
    weight: jax.Array,
    dtype: jnp.dtype,
) -> jax.Array:
    """The scan of x (batch, squares, gates, group) by `gates` (batch, squares, axes, gates)
    and `weight` (taps, gates, group), or its transpose, `dtype`."""
    batch, squares, groups, group = x.shape
    boards = board_block(batch, groups * group)
    return pl.pallas_call(
        functools.partial(scan_body, config, reverse),
        out_shape=jax.ShapeDtypeStruct(x.shape, dtype),
        grid=(batch // boards,),
        in_specs=[
            pl.BlockSpec((boards, squares, groups, group), lambda i: (i, 0, 0, 0)),
            pl.BlockSpec((boards, squares, *gates.shape[2:]), lambda i: (i, 0, 0, 0)),
            pl.BlockSpec(weight.shape, lambda i: (0, 0, 0)),
        ],
        out_specs=pl.BlockSpec(
            (boards, squares, groups, group), lambda i: (i, 0, 0, 0)
        ),
        compiler_params=plgpu.CompilerParams(
            num_warps=warps(boards, groups * group), num_stages=1
        ),
        interpret=config.interpret,
        name="gated_scan_transpose" if reverse else "gated_scan",
    )(x, gates, weight)


def grad_call(
    config: Config,
    x: jax.Array,
    gates: jax.Array,
    weight: jax.Array,
    ybar: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """The gates' cotangents (batch, squares, axes, gates) and the weights' (taps, gates,
    group)."""
    batch, squares, groups, group = x.shape
    taps = weight.shape[0]
    boards = board_block(batch, groups * group)
    chunks = 1
    while (
        chunks < CHUNKS
        and batch % (boards * chunks * 2) == 0
        and batch // (boards * chunks * 2) >= MIN_BLOCKS
    ):
        chunks *= 2
    block = boards * chunks
    blocks = batch // block
    gbar, wbar = pl.pallas_call(
        lambda *refs: grad_body(config, boards, chunks, refs),
        out_shape=(
            jax.ShapeDtypeStruct(gates.shape, jnp.float32),
            jax.ShapeDtypeStruct((blocks, taps, groups, group), jnp.float32),
        ),
        grid=(blocks,),
        in_specs=[
            pl.BlockSpec((block, squares, groups, group), lambda i: (i, 0, 0, 0)),
            pl.BlockSpec((block, squares, *gates.shape[2:]), lambda i: (i, 0, 0, 0)),
            pl.BlockSpec(weight.shape, lambda i: (0, 0, 0)),
            pl.BlockSpec((block, squares, groups, group), lambda i: (i, 0, 0, 0)),
        ],
        out_specs=(
            pl.BlockSpec((block, squares, *gates.shape[2:]), lambda i: (i, 0, 0, 0)),
            pl.BlockSpec((1, taps, groups, group), lambda i: (i, 0, 0, 0)),
        ),
        compiler_params=plgpu.CompilerParams(
            num_warps=warps(boards, groups * group), num_stages=1
        ),
        interpret=config.interpret,
        name="gated_scan_grad",
    )(x, gates, weight, ybar)
    return gbar, jnp.sum(wbar, axis=0)


def split(x: jax.Array, groups: int) -> jax.Array:
    """(batch, squares, channels) as (batch, squares, gates, group)."""
    return x.reshape(*x.shape[:2], groups, -1)


def taps_first(weight: jax.Array, groups: int) -> jax.Array:
    """The (channels, taps) weights as the kernels take them, (taps, gates, group)."""
    return weight.astype(jnp.float32).T.reshape(weight.shape[1], groups, -1)


def forward(
    config: Config, x: jax.Array, logits: jax.Array, weight: jax.Array
) -> jax.Array:
    """The scan of a batch, float32: x (batch, squares, channels), the gates' logits (batch,
    squares, axes, gates), weight (channels, taps): the lines along step d gated by axis
    `config.axes[d]`'s."""
    groups = logits.shape[-1]
    y = scan_call(
        config,
        False,
        split(x, groups),
        jax.nn.sigmoid(logits),
        taps_first(weight, groups),
        jnp.dtype(jnp.float32),
    )
    return y.reshape(x.shape)


def backward(
    config: Config,
    x: jax.Array,
    logits: jax.Array,
    weight: jax.Array,
    ybar: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """`forward`'s cotangents of x, the logits and the weights (summed over the batch), from
    the output's, `ybar`."""
    groups = logits.shape[-1]
    # the gates and their slopes from the logits, not from each other: 1 - g loses g (1 - g)'s
    # digits where the gate is near 1, sigmoid(-z) keeps them
    gates = jax.nn.sigmoid(logits)
    w = taps_first(weight, groups)
    u = split(ybar.astype(jnp.float32), groups)
    xbar = scan_call(config, True, u, gates, w, x.dtype).reshape(x.shape)
    gbar, wbar = grad_call(config, split(x, groups), gates, w, u)
    logits_bar = gbar * gates * jax.nn.sigmoid(-logits)
    wbar = wbar.reshape(weight.shape[1], -1).T.astype(weight.dtype)
    return xbar, logits_bar, wbar


def supported(channels: int, gates: int, axes: int) -> bool:
    """Whether the kernels take this many channels, gates (an axis's) and gate axes: Triton's
    blocks are powers of two."""

    def power_of_two(n: int) -> bool:
        return n > 0 and n & (n - 1) == 0

    return (
        power_of_two(gates) and power_of_two(channels // gates) and power_of_two(axes)
    )
