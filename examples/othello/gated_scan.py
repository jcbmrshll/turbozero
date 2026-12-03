"""Othello's gated scan: a ConvNeXt block's step between squares that filters along the rays from
each square, each tap gated by the squares between (see `GatedScan`). It stands in for the blocks'
depthwise filter as `core.networks.azresnet.AZResnetConfig.mixer`, named in a network spec as
scan=rays (see `game.SPEC_OPTIONS`)."""

import functools
import math
from typing import NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from core.networks.azresnet import Norm, NormMaker, Stats, conv, conv_norm

# Othello's 8 directions, the lines along which a move flips discs
DIRECTIONS = tuple((dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx)

# the gate logits' initial offset: gates start at sigmoid(2), about 0.88
GATE_OFFSET = 2.0


def scan_mixer(
    steps: tuple[tuple[int, int], ...], length: int = 7, gates: int = 8
) -> functools.partial:
    """Makes the ConvNeXt blocks' `GatedScan`s of `steps`, `length` and `gates`, as
    `AZResnetConfig.mixer`."""
    return functools.partial(GatedScan, steps=steps, length=length, gates=gates)


class GatedScan(eqx.Module):
    """A depthwise filter along lines that the board can block: from each square, `length` squares
    each way along each of `steps` (dy, dx) directions, as `azresnet.Depthwise`'s taps along them
    would, but each tap's weight multiplied by the gates of the squares between it and the square
    filtered:
    y[c, p] = w[c, 0] x[c, p] + sum over directions d and distances k of
    w[c, d, k] * g[p + d] ... g[p + (k - 1) d] * x[c, p + k d].
    A gate is in (0, 1), a sigmoid of a 1x1 convolution of the input, normalized, so a line can
    stop at a square, e.g. an empty one (a selective scan along lines, as VMamba's along rows and
    columns). `gates` gate channels, each shared by a group of consecutive channels. Gates start
    near 1, the normalization's offset at `GATE_OFFSET`: the filter starts close to the plain
    filter along the lines."""

    weight: jax.Array
    gate_conv: eqx.nn.Conv2d
    gate_norm: Norm
    steps: tuple[tuple[int, int], ...] = eqx.field(static=True)
    length: int = eqx.field(static=True)

    def __init__(
        self,
        channels: int,
        steps: tuple[tuple[int, int], ...],
        length: int,
        gates: int,
        *,
        key: jax.Array,
        make_norm: NormMaker,
        stats: Stats,
    ):
        if channels % gates:
            raise ValueError(f"{gates} gates don't divide {channels} channels")
        keys = jax.random.split(key, 2)
        self.steps = tuple((int(dy), int(dx)) for dy, dx in steps)
        self.length = length
        taps = 1 + len(steps) * length
        bound = 1 / math.sqrt(taps)
        self.weight = jax.random.uniform(
            keys[0], (channels, taps), minval=-bound, maxval=bound
        )
        self.gate_conv = conv(channels, gates, 1, keys[1])
        norm = make_norm(gates, stats, 1)
        self.gate_norm = eqx.tree_at(
            lambda n: n.bias, norm, jnp.full((gates,), GATE_OFFSET)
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
        float32 anyway, and rounding in between would only add error, forward and backward. Each
        path's product of gates is the exp of its gates' log-sigmoids summed, one matrix product
        for all paths, which also keeps the gradient's digits where gates are near 1 (a
        sigmoid's, g (1 - g), loses them). The sum along the lines is `line_sum`.

        In training its factors are float32 and its matrix products ask for full precision: a
        GPU's default for float32 ones (TF32, 10-bit mantissas) was 1e-3 off, in the outputs and
        the gradients. In inference mode at a narrower `dtype` (self-play's bfloat16), the
        log-sigmoids and the line sum's factors are rounded to `dtype` and summed in float32: on
        a GPU the paths' product then runs on tensor cores and the line sum reads half the bytes,
        8-13% off a forward pass on an L40S. The outputs stay about as close to float32's as
        bfloat16's were (a trained 9x64's mean value error 0.0079 against 0.0075, engine-set
        metrics within 0.001)."""
        channels, height, width = x.shape
        logits, state = self.gate_logits(x, state, dtype)
        gates, squares = logits.shape[0], height * width
        shape = (self.steps, self.length, height, width)
        between = scan_lines(*shape).between
        log_gates = jax.nn.log_sigmoid(logits.reshape(gates, squares))
        if self.gate_norm.inference and jnp.dtype(dtype) != jnp.float32:
            factors = jnp.dtype(dtype)
            # the paths' counts of squares are small integers, exact in any float
            paths = jnp.einsum(
                "eq,gq->ge",
                between.astype(factors),
                log_gates.astype(factors),
                preferred_element_type=jnp.float32,
            )
        else:
            factors = jnp.dtype(jnp.float32)
            paths = jnp.einsum("eq,gq->ge", between, log_gates, precision="highest")
        through = jnp.exp(paths).astype(factors)
        group = channels // gates
        rows = to_rows(shape, self.weight.astype(factors).reshape(gates, group, -1))
        y = line_sum(
            shape, rows, through, x.astype(factors).reshape(gates, group, squares)
        )
        return y.reshape(x.shape), state


class Slots(NamedTuple):
    """The terms of some sums of products, a row a sum, short rows padded with terms of mask 0:
    each term's three indices. For `slot_sum` they are into the first factor, into the second and
    into the paths' gate products. `ScanLines.by_path` holds (p, q, tap's row) in the same
    fields."""

    first: np.ndarray
    second: np.ndarray
    path: np.ndarray
    mask: np.ndarray


class ScanLines(NamedTuple):
    """What `GatedScan` sums, as tables over its (square p, tap t) pairs that stay inside, tap t
    joining p to square q along a path of the squares between them. The tables index the
    weights by row of `by_tap`, a tap's weight at its first row, as `line_sum` takes them.

    Attributes:
        between: (paths, squares), how many times each path passes each square. Path 0 passes
            none (it is always open), and the two ways along a line share a path.
        forward: a row for each p, its terms weight[t] * x[q]
        backward: a row for each q, its terms weight[t] * ybar[p]: the transpose
        by_path: a row for each path but 0's (empty), its terms' (p, q, t's row): the paths'
            cotangents
        by_tap: rows of up to `TAP_ROW` terms ybar[p] * x[q], each row one tap's
        tap_rows: (rows of by_tap, taps), 1 where the row is the tap's
        row_taps: (rows of by_tap,), each row's tap
    """

    between: np.ndarray
    forward: Slots
    backward: Slots
    by_path: Slots
    by_tap: Slots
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
    paths: dict[tuple, int] = {(): 0}
    between = [np.zeros(squares, np.float32)]
    pairs = []  # (p, q, tap, path)
    for t, ((dy, dx), k) in enumerate(taps):
        for p in range(squares):
            row, col = divmod(p, width)
            if not (0 <= row + k * dy < height and 0 <= col + k * dx < width):
                continue
            q = p + k * (dy * width + dx)
            passed = tuple(sorted(p + j * (dy * width + dx) for j in range(1, k)))
            line = (min(p, q), max(p, q), passed) if passed else ()
            if line not in paths:
                paths[line] = len(between)
                counts = np.bincount(np.array(passed), minlength=squares)
                between.append(counts.astype(np.float32))
            pairs.append((p, q, t, paths[line]))

    by_t = [[] for _ in taps]
    for p, q, t, path in pairs:
        by_t[t].append((p, q, path))
    tap_rows, owners, first_row = [], [], {}
    for t, terms in enumerate(by_t):
        for i in range(0, len(terms), TAP_ROW):
            first_row.setdefault(t, len(tap_rows))
            tap_rows.append(terms[i : i + TAP_ROW])
            owners.append(t)
    by_p = [[] for _ in range(squares)]
    by_q = [[] for _ in range(squares)]
    by_path = [[] for _ in between]
    for p, q, t, path in pairs:
        r = first_row[t]
        by_p[p].append((r, q, path))
        by_q[q].append((r, p, path))
        if path:
            by_path[path].append((p, q, r))
    return ScanLines(
        between=np.stack(between),
        forward=slots(by_p),
        backward=slots(by_q),
        by_path=slots(by_path),
        by_tap=slots(tap_rows),
        tap_rows=np.eye(len(taps), dtype=np.float32)[owners],
        row_taps=np.array(owners, np.int32),
    )


def slots(rows: list[list[tuple[int, int, int]]]) -> Slots:
    """`rows` of (first, second, third index) terms as `Slots`."""
    table = np.zeros((3, len(rows), max(1, *map(len, rows))), np.int32)
    mask = np.zeros(table.shape[1:], np.float32)
    for r, row in enumerate(rows):
        for s, term in enumerate(row):
            table[:, r, s] = term
            mask[r, s] = 1
    return Slots(table[0], table[1], table[2], mask)


def slot_sum(
    table: Slots, first: jax.Array, second: jax.Array, through: jax.Array
) -> jax.Array:
    """For each row of `table`, the sum over its terms of first * second * through at the term's
    indices, (gates, group, rows), `first` and `second` (gates, group, ...) and `through`
    (gates, paths). It computes in float32 whatever the factors' dtype.

    It is written for how XLA compiles it on a GPU, into one kernel: the terms added one by one
    (a reduce over them ran 5x slower, its loads one after another), and `through` broadcast to
    the channels before it is indexed (indexed first, each term's is an array of its own)."""
    f32 = jnp.float32
    through = jnp.broadcast_to(through[:, None], (*first.shape[:2], through.shape[-1]))
    total = None
    for s in range(table.mask.shape[1]):
        left = first[:, :, table.first[:, s]].astype(f32)
        if not table.mask[:, s].all():
            left = left * table.mask[:, s]
        term = (
            left
            * through[:, :, table.path[:, s]].astype(f32)
            * second[:, :, table.second[:, s]].astype(f32)
        )
        total = term if total is None else total + term
    assert total is not None
    return total


def line_sum_primal(
    shape: tuple, rows: jax.Array, through: jax.Array, x: jax.Array
) -> jax.Array:
    """`GatedScan`'s sum along the lines, y[g, m, p] = sum over the taps t from square p that
    stay inside, to square q by path e, of weight[g, m, t] * through[g, e] * x[g, m, q], for
    gate g and its group's channel m. `shape` is `scan_lines`' arguments, and `rows` the weights
    repeated to the rows of its `by_tap`, (gates, group, rows): tap t's weight at each of t's.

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
    rows_bar = jnp.moveaxis(slot_sum(lines.by_tap, ybar, x, through), -1, 0)
    rows_bar = jax.lax.optimization_barrier(rows_bar.reshape(-1)).reshape(
        rows_bar.shape
    )
    rows_bar = jnp.moveaxis(rows_bar, 0, -1)
    xbar, through_bar = jax.lax.optimization_barrier((xbar, through_bar))
    return rows_bar, through_bar, xbar


line_sum.defvjp(line_sum_fwd, line_sum_bwd)


@functools.partial(jax.custom_vjp, nondiff_argnums=(0,))
def to_rows(shape: tuple, weight: jax.Array) -> jax.Array:
    """`weight`, (gates, group, taps), repeated to the rows of `scan_lines(*shape).by_tap`,
    each tap's at each of its rows, as `line_sum` takes it.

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
