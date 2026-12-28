"""Othello's gated scan: a ConvNeXt block's step between squares that filters along the rays from
each square, each tap gated by the squares between (see `GatedScan`). It stands in for the blocks'
depthwise filter as `core.networks.azresnet.AZResnetConfig.mixer`, named in a network spec as
scan=rays (see `game.SPEC_OPTIONS`)."""

import functools
import math
from collections.abc import Sequence
from typing import NamedTuple

import equinox as eqx
import gated_scan_kernel
import jax
import jax.numpy as jnp
import numpy as np
from jax import core
from jax.extend.core import Primitive
from jax.interpreters import ad, batching, mlir

from core.networks.azresnet import Norm, NormMaker, Stats, conv, conv_norm

# Othello's 8 directions, the lines along which a move flips discs
DIRECTIONS = tuple((dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx)

# The 4 line axes of Othello's 8 directions: horizontal, vertical, main diagonal, anti-diagonal.
# Used when `axis_gates=4` (or `True`) so each axis gets its own gate maps (4 * gates total).
AXIS_STEPS: tuple[tuple[tuple[int, int], ...], ...] = (
    ((0, -1), (0, 1)),
    ((-1, 0), (1, 0)),
    ((-1, -1), (1, 1)),
    ((-1, 1), (1, -1)),
)

# Axis index (0..3) of each direction in `DIRECTIONS` order
AXIS_OF_DIR: tuple[int, ...] = tuple(
    next(a for a, pair in enumerate(AXIS_STEPS) if d in pair) for d in DIRECTIONS
)

# The 2 D4-invariant line-axis classes of Othello's 8 directions:
# axis 0 = orthogonal (H + V), axis 1 = diagonal (main diag + anti-diag).
# Used when `axis_gates=2` so orthogonal and diagonal rays have separate gates while keeping
# exact D4 equivariance (2 * gates total).
AXIS2_STEPS: tuple[tuple[tuple[int, int], ...], ...] = (
    ((0, -1), (0, 1), (-1, 0), (1, 0)),
    ((-1, -1), (1, 1), (-1, 1), (1, -1)),
)

# 2-axis index (0=ortho, 1=diag) of each direction in `DIRECTIONS` order
AXIS2_OF_DIR: tuple[int, ...] = tuple(
    next(a for a, group in enumerate(AXIS2_STEPS) if d in group) for d in DIRECTIONS
)


def normalize_axis_gates(axis_gates: bool | int) -> int:
    """Coerce `axis_gates` to 1 (shared), 2 (ortho/diag), or 4 (H/V/D1/D2)."""
    if isinstance(axis_gates, bool):
        return 4 if axis_gates else 1
    if axis_gates in (1, 2, 4):
        return int(axis_gates)
    raise ValueError(f"axis_gates must be 1, 2, 4, or bool, not {axis_gates!r}")

# the gate logits' initial offset: gates start at sigmoid(2), about 0.88
GATE_OFFSET = 2.0

# How the scan runs: "kernel", as `gated_scan_kernel`'s kernels where they compile (CUDA GPUs)
# and as XLA's ops (`xla_scan`) elsewhere, the backward pass recomputing the forward's paths;
# "interpret", the kernels everywhere, in Pallas's interpreter (tests on the CPU); "xla", XLA's
# ops everywhere, the forward's paths saved for the backward pass.
KERNEL = "kernel"

FLOAT32 = jnp.dtype(jnp.float32)


def scan_mixer(
    steps: tuple[tuple[int, int], ...],
    length: int = 7,
    gates: int = 8,
    axis_gates: bool | int = 1,
) -> functools.partial:
    """Makes the ConvNeXt blocks' `GatedScan`s of `steps`, `length`, `gates` and `axis_gates`, as
    `AZResnetConfig.mixer`."""
    return functools.partial(
        GatedScan, steps=steps, length=length, gates=gates, axis_gates=axis_gates
    )


class GatedScan(eqx.Module):
    """A depthwise filter along lines that the board can block: from each square, `length` squares
    each way along each of `steps` (dy, dx) directions, as `azresnet.Depthwise`'s taps along them
    would, but each tap's weight multiplied by the gates of the squares between it and the square
    filtered:
    y[c, p] = w[c, 0] x[c, p] + sum over directions d and distances k of
    w[c, d, k] * g[p + d] ... g[p + (k - 1) d] * x[c, p + k d].
    A gate is in (0, 1), a sigmoid of a 1x1 convolution of the input, normalized, so a line can
    stop at a square, e.g. an empty one (a selective scan along lines, as VMamba's along rows and
    columns). `gates` gate channels, each shared by a group of consecutive channels. With
    `axis_gates=True` (for the 8 standard rays), each of the 4 line axes (H, V, main diag,
    anti-diag) gets its own `gates` gate channels (`4 * gates` total) so a square can block one
    axis while passing perpendicular signals. Gates start near 1, the normalization's offset at
    `GATE_OFFSET`: the filter starts close to the plain filter along the lines."""

    weight: jax.Array
    gate_conv: eqx.nn.Conv2d
    gate_norm: Norm
    steps: tuple[tuple[int, int], ...] = eqx.field(static=True)
    length: int = eqx.field(static=True)
    axis_gates: int = eqx.field(static=True)
    gates_per_axis: int = eqx.field(static=True)

    def __init__(
        self,
        channels: int,
        steps: tuple[tuple[int, int], ...],
        length: int,
        gates: int,
        *,
        axis_gates: bool | int = 1,
        key: jax.Array,
        make_norm: NormMaker,
        stats: Stats,
    ):
        if channels % gates:
            raise ValueError(f"{gates} gates don't divide {channels} channels")
        n_axes = normalize_axis_gates(axis_gates)
        norm_steps = tuple((int(dy), int(dx)) for dy, dx in steps)
        if n_axes > 1 and set(norm_steps) != set(DIRECTIONS):
            raise ValueError("axis_gates requires the 8 standard ray directions")
        keys = jax.random.split(key, 2)
        self.steps = norm_steps
        self.length = length
        self.axis_gates = n_axes
        self.gates_per_axis = gates
        taps = 1 + len(steps) * length
        bound = 1 / math.sqrt(taps)
        self.weight = jax.random.uniform(
            keys[0], (channels, taps), minval=-bound, maxval=bound
        )
        total_gates = n_axes * gates
        self.gate_conv = conv(channels, total_gates, 1, keys[1])
        norm = make_norm(total_gates, stats, 1)
        self.gate_norm = eqx.tree_at(
            lambda n: n.bias,
            norm,
            jnp.full((total_gates,), GATE_OFFSET, dtype=jnp.float32),
        )

    @property
    def kernel_size(self) -> int:
        return 2 * self.length + 1

    def gate_logits(
        self, x: jax.Array, state: eqx.nn.State, dtype: jnp.dtype
    ) -> tuple[jax.Array, eqx.nn.State]:
        """Each gate channel's logit at each square, (gates, height, width), float32."""
        g, state = conv_norm(self.gate_conv, self.gate_norm, x, state, dtype)
        return g.astype(jnp.float32), state

    def gates(
        self, x: jax.Array, state: eqx.nn.State, dtype: jnp.dtype
    ) -> tuple[jax.Array, eqx.nn.State]:
        """Each gate channel's gate at each square, (gates, height, width), float32."""
        logits, state = self.gate_logits(x, state, dtype)
        return jax.nn.sigmoid(logits), state

    def __call__(
        self, x: jax.Array, state: eqx.nn.State, dtype: jnp.dtype
    ) -> tuple[jax.Array, eqx.nn.State]:
        """Applies the scan to `x`, returning float32: the normalization after it computes in
        float32 anyway, and rounding in between would only add error, forward and backward. On a
        CUDA GPU it runs as `gated_scan_kernel`'s kernels (see `KERNEL`), which compute in
        float32 and need power-of-two gate channels and channels a gate; otherwise as
        `xla_scan`, at `dtype`'s factors in inference mode at a narrower `dtype`."""
        channels, height, width = x.shape
        logits, state = self.gate_logits(x, state, dtype)
        use_kernel = KERNEL != "xla" and gated_scan_kernel.supported(
            channels, self.gates_per_axis
        )
        narrow = self.gate_norm.inference and jnp.dtype(dtype) != jnp.float32
        factors = jnp.dtype(dtype) if narrow else FLOAT32
        if self.axis_gates == 1:
            if use_kernel:
                config = gated_scan_kernel.Config(
                    self.steps, self.length, height, width, KERNEL == "interpret"
                )
                flat = x.reshape(channels, -1).T[None]
                z = logits.reshape(logits.shape[0], -1).T[None]
                y = scan_p.bind(flat, z, self.weight, config=config)
                return y[0].T.reshape(x.shape), state
            return (
                xla_scan(self.steps, self.length, x, logits, self.weight, factors),
                state,
            )

        # Multi-axis directional gates (2 = ortho/diag, 4 = H/V/D1/D2): one scan_p call per axis.
        axis_groups = AXIS2_STEPS if self.axis_gates == 2 else AXIS_STEPS
        g = self.gates_per_axis
        n = self.length
        flat = x.reshape(channels, -1).T[None] if use_kernel else None
        zeros_center = jnp.zeros((channels, 1), dtype=self.weight.dtype)
        total: jax.Array | None = None
        for axis, a_steps in enumerate(axis_groups):
            center = self.weight[:, :1] if axis == 0 else zeros_center
            parts = [center] + [
                self.weight[:, 1 + self.steps.index(d) * n : 1 + (self.steps.index(d) + 1) * n]
                for d in a_steps
            ]
            w_a = jnp.concatenate(parts, axis=1)
            z_a = logits[axis * g : (axis + 1) * g]
            if use_kernel:
                assert flat is not None
                config = gated_scan_kernel.Config(
                    a_steps, n, height, width, KERNEL == "interpret"
                )
                y_a = scan_p.bind(flat, z_a.reshape(g, -1).T[None], w_a, config=config)[
                    0
                ].T.reshape(x.shape)
            else:
                y_a = xla_scan(a_steps, n, x, z_a, w_a, factors)
            total = y_a if total is None else total + y_a
        assert total is not None
        return total, state


def xla_scan(
    steps: tuple[tuple[int, int], ...],
    length: int,
    x: jax.Array,
    logits: jax.Array,
    weight: jax.Array,
    factors: jnp.dtype = FLOAT32,
) -> jax.Array:
    """`GatedScan`'s sum along the lines as XLA's ops, float32: x (channels, height, width), the
    gates' logits (gates, height, width), weight (channels, taps). Each path's product of gates
    is the exp of its gates' log-sigmoids summed, one matrix product for all paths, which also
    keeps the gradient's digits where gates are near 1 (a sigmoid's, g (1 - g), loses them). The
    sum along the lines is `line_sum`.

    With float32 `factors` (training's) its matrix products ask for full precision: a GPU's
    default for float32 ones (TF32, 10-bit mantissas) was 1e-3 off, in the outputs and the
    gradients. With narrower `factors` (inference at self-play's bfloat16), the log-sigmoids and
    the line sum's factors are rounded to them and summed in float32: on a GPU the paths'
    product then runs on tensor cores and the line sum reads half the bytes, 8-13% off a forward
    pass on an L40S. The outputs stay about as close to float32's as bfloat16's were (a trained
    9x64's mean value error 0.0079 against 0.0075, engine-set metrics within 0.001)."""
    channels, height, width = x.shape
    gates, squares = logits.shape[0], height * width
    shape = (steps, length, height, width)
    between = scan_lines(*shape).between
    log_gates = jax.nn.log_sigmoid(logits.reshape(gates, squares))
    if factors != jnp.float32:
        # the paths' counts of squares are small integers, exact in any float
        paths = jnp.einsum(
            "eq,gq->ge",
            between.astype(factors),
            log_gates.astype(factors),
            preferred_element_type=jnp.float32,
        )
    else:
        paths = jnp.einsum("eq,gq->ge", between, log_gates, precision="highest")
    through = jnp.exp(paths).astype(factors)
    group = channels // gates
    rows = to_rows(shape, weight.astype(factors).reshape(gates, group, -1))
    y = line_sum(shape, rows, through, x.astype(factors).reshape(gates, group, squares))
    return y.reshape(x.shape)


def xla_batched(
    config: gated_scan_kernel.Config,
    x: jax.Array,
    logits: jax.Array,
    weight: jax.Array,
) -> jax.Array:
    """`xla_scan` of a batch laid out as the kernels take it (see `gated_scan_kernel.forward`)."""
    channels = x.shape[-1]
    board = (config.height, config.width)

    def one(x, logits):
        return (
            xla_scan(
                config.steps,
                config.length,
                x.T.reshape(channels, *board),
                logits.T.reshape(-1, *board),
                weight,
            )
            .reshape(channels, -1)
            .T
        )

    return jax.vmap(one)(x, logits)


# The scan of a batch as primitives, (batch, squares, channels) in and out, so that vmap folds
# into the batch (`fold_batch`) before differentiation sees it: vmapping a custom_vjp would vmap
# its backward pass, the weights' cotangent made board by board and summed outside the kernel.
# Each lowers as the kernels on CUDA and as XLA's ops elsewhere. Only the inputs are saved for
# the backward pass.
scan_p = Primitive("gated_scan")
scan_bwd_p = Primitive("gated_scan_bwd")
scan_bwd_p.multiple_results = True


def scan_forward(x, logits, weight, *, config, cuda=False):
    if cuda or config.interpret:
        return gated_scan_kernel.forward(config, x, logits, weight)
    return xla_batched(config, x, logits, weight)


def scan_backward(x, logits, weight, ybar, *, config, cuda=False):
    if cuda or config.interpret:
        return gated_scan_kernel.backward(config, x, logits, weight, ybar)
    _, pull = jax.vjp(functools.partial(xla_batched, config), x, logits, weight)
    return pull(ybar)


@functools.partial(jax.custom_vjp, nondiff_argnums=(0,))
def batched_scan(config, x, logits, weight):
    return scan_p.bind(x, logits, weight, config=config)


def batched_scan_fwd(config, x, logits, weight):
    return batched_scan(config, x, logits, weight), (x, logits, weight)


def batched_scan_bwd(config, saved, ybar):
    return tuple(scan_bwd_p.bind(*saved, ybar, config=config))


batched_scan.defvjp(batched_scan_fwd, batched_scan_bwd)


def fold_batch(args, dims, *, config):
    """scan_p under vmap: the vmapped axis folded into the batch."""
    size = next(a.shape[d] for a, d in zip(args, dims, strict=True) if d is not None)
    x, logits, weight = args
    if dims[2] is not None:  # the weights vary too: one call each
        return jax.lax.map(
            lambda a: scan_p.bind(*a, config=config),
            tuple(
                jnp.broadcast_to(a, (size, *a.shape))
                if d is None
                else jnp.moveaxis(a, d, 0)
                for a, d in zip(args, dims, strict=True)
            ),
        ), 0

    def fold(a, d):
        a = (
            jnp.broadcast_to(a, (size, *a.shape))
            if d is None
            else jnp.moveaxis(a, d, 0)
        )
        return a.reshape(-1, *a.shape[2:])

    y = scan_p.bind(fold(x, dims[0]), fold(logits, dims[1]), weight, config=config)
    return y.reshape(size, -1, *y.shape[1:]), 0


def map_batch(args, dims, *, config):
    """scan_bwd_p under vmap (as vmapping a gradient makes it): one call each."""
    size = next(a.shape[d] for a, d in zip(args, dims, strict=True) if d is not None)
    stacked = tuple(
        jnp.broadcast_to(a, (size, *a.shape)) if d is None else jnp.moveaxis(a, d, 0)
        for a, d in zip(args, dims, strict=True)
    )
    outs = jax.lax.map(lambda a: tuple(scan_bwd_p.bind(*a, config=config)), stacked)
    return outs, (0, 0, 0)


def scan_jvp(primals, tangents, *, config):
    tangents = tuple(ad.instantiate_zeros(t) for t in tangents)
    return jax.jvp(functools.partial(batched_scan, config), primals, tangents)


scan_p.def_abstract_eval(
    lambda x, logits, weight, *, config: core.ShapedArray(x.shape, jnp.float32)
)
scan_bwd_p.def_abstract_eval(
    lambda x, logits, weight, ybar, *, config: [
        core.ShapedArray(a.shape, a.dtype) for a in (x, logits, weight)
    ]
)
for primitive, compute, many in (
    (scan_p, scan_forward, False),
    (scan_bwd_p, scan_backward, True),
):
    primitive.def_impl(
        functools.partial(
            lambda p, *args, config: jax.jit(functools.partial(p.bind, config=config))(
                *args
            ),
            primitive,
        )
    )
    mlir.register_lowering(primitive, mlir.lower_fun(compute, many))
    mlir.register_lowering(
        primitive,
        mlir.lower_fun(functools.partial(compute, cuda=True), many),
        platform="cuda",
    )
batching.primitive_batchers[scan_p] = fold_batch
batching.primitive_batchers[scan_bwd_p] = map_batch
ad.primitive_jvps[scan_p] = scan_jvp


class Slots(NamedTuple):
    """The terms of some sums of products, a row a sum, short rows padded with terms of mask 0:
    each term's three indices. For `slot_sum` they are into the first factor, into the second and
    into the paths' gate products, OPEN for a term with no square between (no gates, so nothing to
    multiply by). `ScanLines.by_path` holds (p, q, tap's row) in the same fields."""

    first: np.ndarray
    second: np.ndarray
    path: np.ndarray
    mask: np.ndarray


# a term's path when no square is between its two: the center tap's and the adjacent squares'
OPEN = -1


class ScanLines(NamedTuple):
    """What `GatedScan` sums, as tables over its (square p, tap t) pairs that stay inside, tap t
    joining p to square q along a path of the squares between them, or none (`OPEN`). The tables
    index the weights by row of `open_taps` then `gated_taps`, a tap's weight at its first row,
    as `line_sum` takes them.

    Attributes:
        between: (paths, squares), how many times each path passes each square; the two ways
            along a line share a path
        forward: a row for each p, its terms weight[t] * x[q]
        backward: a row for each q, its terms weight[t] * ybar[p]: the transpose
        by_path: a row for each path, its terms' (p, q, t's row): the paths' cotangents
        open_taps: rows of up to `TAP_ROW` terms ybar[p] * x[q], each row one open tap's
        gated_taps: as open_taps, of the gated taps
        tap_rows: (rows of open_taps then of gated_taps, taps), 1 where the row is the tap's
        row_taps: (rows of open_taps then of gated_taps,), each row's tap

    forward's and backward's rows hold their open terms first, each in the same few slots, so
    `slot_sum` multiplies none of them by a gate product: about a third of the terms on 8 x 8.
    """

    between: np.ndarray
    forward: Slots
    backward: Slots
    by_path: Slots
    open_taps: Slots
    gated_taps: Slots
    tap_rows: np.ndarray
    row_taps: np.ndarray


# the terms in a row of the weights' cotangent: on a GPU 8 to 32 ran alike, 64 over 3x slower
TAP_ROW = 16


@functools.cache
def scan_lines(
    steps: tuple[tuple[int, int], ...], length: int, height: int, width: int
) -> ScanLines:
    """The tables of a `GatedScan` of `steps` and `length` on (height, width) inputs."""
    squares = height * width
    taps = [((0, 0), 0)] + [(step, k) for step in steps for k in range(1, length + 1)]
    paths: dict[tuple, int] = {}
    between = []
    pairs = []  # (p, q, tap, path)
    for t, ((dy, dx), k) in enumerate(taps):
        for p in range(squares):
            row, col = divmod(p, width)
            if not (0 <= row + k * dy < height and 0 <= col + k * dx < width):
                continue
            q = p + k * (dy * width + dx)
            passed = tuple(sorted(p + j * (dy * width + dx) for j in range(1, k)))
            if not passed:
                pairs.append((p, q, t, OPEN))
                continue
            line = (min(p, q), max(p, q), passed)
            if line not in paths:
                paths[line] = len(between)
                counts = np.bincount(np.array(passed), minlength=squares)
                between.append(counts.astype(np.float32))
            pairs.append((p, q, t, paths[line]))

    by_t = [[] for _ in taps]
    for p, q, t, path in pairs:
        by_t[t].append((p, q, path))
    rows = {False: [], True: []}  # open taps' rows, gated taps'
    owners = {False: [], True: []}
    for t, terms in enumerate(by_t):
        gated = any(path != OPEN for _, _, path in terms)
        for i in range(0, len(terms), TAP_ROW):
            rows[gated].append(terms[i : i + TAP_ROW])
            owners[gated].append(t)
    row_taps = owners[False] + owners[True]
    first_row = {}
    for r, t in enumerate(row_taps):
        first_row.setdefault(t, r)
    by_p = [([], []) for _ in range(squares)]  # (open terms, gated terms)
    by_q = [([], []) for _ in range(squares)]
    by_path = [[] for _ in between]
    for p, q, t, path in pairs:
        r, gated = first_row[t], path != OPEN
        by_p[p][gated].append((r, q, path))
        by_q[q][gated].append((r, p, path))
        if gated:
            by_path[path].append((p, q, r))
    return ScanLines(
        between=np.stack(between) if between else np.zeros((0, squares), np.float32),
        forward=slots(open_first(by_p)),
        backward=slots(open_first(by_q)),
        by_path=slots(by_path),
        open_taps=slots(rows[False]),
        gated_taps=slots(rows[True]),
        tap_rows=np.eye(len(taps), dtype=np.float32)[row_taps],
        row_taps=np.array(row_taps, np.int32),
    )


Term = tuple[int, int, int]


def open_first(rows: list[tuple[list[Term], list[Term]]]) -> list[list[Term | None]]:
    """Rows of (open terms, gated terms) as rows of terms, each row's open ones padded (None) to
    the most any row has, so that each slot is open in every row or in none."""
    width = max(len(opened) for opened, _ in rows)
    return [opened + [None] * (width - len(opened)) + gated for opened, gated in rows]


def slots(rows: Sequence[Sequence[Term | None]]) -> Slots:
    """`rows` of (first, second, third index) terms as `Slots`, a None term padding as the slots
    after a short row's terms are."""
    table = np.zeros((3, len(rows), max([1, *map(len, rows)])), np.int32)
    mask = np.zeros(table.shape[1:], np.float32)
    for r, row in enumerate(rows):
        for s, term in enumerate(row):
            if term is not None:
                table[:, r, s] = term
                mask[r, s] = 1
    return Slots(table[0], table[1], table[2], mask)


def slot_sum(
    table: Slots, first: jax.Array, second: jax.Array, through: jax.Array
) -> jax.Array:
    """For each row of `table`, the sum over its terms of first * second * through at the term's
    indices, (gates, group, rows), `first` and `second` (gates, group, ...) and `through`
    (gates, paths); an `OPEN` term's through is 1. A slot (the terms at one place in each row)
    must be open in all its rows or in none, but padding (mask 0) may be either. It computes in
    float32 whatever the factors' dtype.

    It is written for how XLA compiles it on a GPU, into one kernel: the terms added one by one
    (a reduce over them ran 5x slower, its loads one after another), and `through` broadcast to
    the channels before it is indexed (indexed first, each term's is an array of its own)."""
    f32 = jnp.float32
    through = jnp.broadcast_to(through[:, None], (*first.shape[:2], through.shape[-1]))
    total = None
    for s in range(table.mask.shape[1]):
        live, opened = table.mask[:, s] > 0, table.path[:, s] == OPEN
        if not live.any():
            continue
        left = first[:, :, table.first[:, s]].astype(f32)
        if not live.all():
            left = left * table.mask[:, s]
        if not (live & opened).any():
            left = left * through[:, :, table.path[:, s]].astype(f32)
        elif (live & ~opened).any():
            raise ValueError(f"slot {s} has open and gated terms")
        term = left * second[:, :, table.second[:, s]].astype(f32)
        total = term if total is None else total + term
    if total is None:  # no terms at all
        return jnp.zeros((*first.shape[:2], table.mask.shape[0]), f32)
    return total


def line_sum_primal(
    shape: tuple, rows: jax.Array, through: jax.Array, x: jax.Array
) -> jax.Array:
    """`GatedScan`'s sum along the lines, y[g, m, p] = sum over the taps t from square p that
    stay inside, to square q by path e, of weight[g, m, t] * through[g, e] * x[g, m, q] (no
    through[g, e] if no square is between), for gate g and its group's channel m. `shape` is
    `scan_lines`' arguments, and `rows` the weights repeated to the rows of its `open_taps` then
    `gated_taps`, (gates, group, rows): tap t's weight at each of t's.

    Its transpose is written out (so it has no forward-mode derivative): autodiff's has a
    scatter for each lookup, and a training step took 18x as long with it. It returns each
    row's sum as the cotangent of `rows`, and `to_rows`' transpose adds them up into taps.
    Under `jax.vmap`, as in training, that comes after the sum over the batch, so the matrix
    product is of one example's size, not the batch's: summing the rows into taps here had cost
    a product the batch's size and a transpose of the rows before it. The optimization barriers
    keep each kernel on its own: without them XLA fuses them into the normalization's reduces
    and the block's sum, where they ran 2 to 4 times slower."""
    return slot_sum(scan_lines(*shape).forward, rows, x, through)


line_sum = jax.custom_vjp(line_sum_primal, nondiff_argnums=(0,))


def line_sum_fwd(shape: tuple, rows: jax.Array, through: jax.Array, x: jax.Array):
    # x behind a barrier as y is, so that both sums and the transpose read it from memory:
    # without, XLA fused x's computation (the first blocks' sums and normalizations) into
    # their kernels, once per term, and they ran up to 3.5 times slower (scan 9x128)
    x = jax.lax.optimization_barrier(x)
    y = jax.lax.optimization_barrier(line_sum(shape, rows, through, x))
    return y, (rows, through, x)


def line_sum_bwd(shape: tuple, saved: tuple, ybar: jax.Array):
    rows, through, x = saved
    lines = scan_lines(*shape)
    xbar = slot_sum(lines.backward, rows, ybar, through)
    # channels last before the lookups, so that each path's terms read whole rows of channels
    # and one reduce sums them: as a reduce over the channels and terms both, XLA wrote out
    # the batch's terms (2 GiB a block at 16 channels a gate) and took 13 ms a block to
    p, q, r, mask = lines.by_path
    ybar_t, x_t, rows_t = (jnp.swapaxes(a, 1, 2) for a in (ybar, x, rows))
    terms = None
    for s in range(mask.shape[1]):
        term = rows_t[:, r[:, s]] * ybar_t[:, p[:, s]] * x_t[:, q[:, s]]
        if not mask[:, s].all():
            term = term * mask[:, s, None]
        terms = term if terms is None else terms + term
    assert terms is not None
    through_bar = jnp.sum(terms, axis=2)
    # rows first, flattened under a barrier: a kernel that writes them so needs no transpose
    # (with rows last it was the step's slowest), and without the barrier XLA merges it with
    # the batch's sum and writes gigabytes of intermediates
    rows_bar = jnp.concatenate(
        [
            slot_sum(lines.open_taps, ybar, x, through),
            slot_sum(lines.gated_taps, ybar, x, through),
        ],
        axis=-1,
    )
    rows_bar = jnp.moveaxis(rows_bar, -1, 0)
    rows_bar = jax.lax.optimization_barrier(rows_bar.reshape(-1)).reshape(
        rows_bar.shape
    )
    rows_bar = jnp.moveaxis(rows_bar, 0, -1)
    xbar, through_bar = jax.lax.optimization_barrier((xbar, through_bar))
    return rows_bar, through_bar, xbar


line_sum.defvjp(line_sum_fwd, line_sum_bwd)


@functools.partial(jax.custom_vjp, nondiff_argnums=(0,))
def to_rows(shape: tuple, weight: jax.Array) -> jax.Array:
    """`weight`, (gates, group, taps), repeated to the rows of `scan_lines(*shape)`'s
    `open_taps` then `gated_taps`, each tap's at each of its rows, as `line_sum` takes it.

    Its transpose adds each tap's rows up, one matrix product (at full precision, as
    `GatedScan`'s), and the repeat is a lookup: written as the product's transpose instead, XLA
    merged the blocks' into one product and the line sums that read it ran twice as slow."""
    return weight[:, :, scan_lines(*shape).row_taps]


def to_rows_fwd(shape: tuple, weight: jax.Array):
    return to_rows(shape, weight), None


def to_rows_bwd(shape: tuple, _, rows_bar: jax.Array):
    tap_rows = scan_lines(*shape).tap_rows
    return (jnp.matmul(rows_bar, tap_rows, precision="highest"),)


to_rows.defvjp(to_rows_fwd, to_rows_bwd)
