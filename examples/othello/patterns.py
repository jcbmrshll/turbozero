"""Explicit Othello board patterns for neural networks: an 8-family pattern set
(corners, edges, diagonals, inner blocks; 32 unoriented / 60 oriented instances, up to 9 squares)
and four D4-symmetric ways to use them in `AZResnet`:

1. `PatternStemMLP` (`pat_stem=p32_mlp`): tiny per-family MLPs on the raw board planes,
   scattered D4-equivariantly into the stem alongside the 3x3 convolution.
2. `PatternStemLUT` (`pat_stem=p32_lut`): base-3 discrete lookup tables per family,
   projected and scattered D4-equivariantly into the stem.
3. `PatternBranch` (`pat_branch=p32_nnue` or `p32_mlp`): parallel D4-invariant global branch
   with pairwise-gated CReLU, second-order factorization-machine interactions, and 6-bucket
   phase conditioning, concatenated into `PooledHeads`.
4. `PatternMixer` (`pat_mixer=p32` or `p32_gated`): plugs into `AZResnetConfig.mixer` to
   replace `GatedScan` inside `PreActConvNeXt` blocks with learned per-family spatial mixing.

All four share weights across every oriented D4 symmetry of each pattern family, guaranteeing
exact D4 equivariance for spatial features/policy and exact D4 invariance for global/value
features.
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass
from typing import Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from core.networks.azresnet import (
    GroupNorm,
    Norm,
    NormMaker,
    Stats,
    conv,
    conv_norm,
    frozen_offset,
    norm_act,
    zero_scale,
)

# Gate logit bias at initialization (matches GatedScan: sigmoid(2) ~= 0.88).
GATE_OFFSET = 2.0


def _sq(name: str) -> int:
    """Square name ('A1'..'H8') to row-major 0..63 index (matches `game.action`)."""
    col = "abcdefgh".index(name[0].lower())
    row = int(name[1]) - 1
    return row * 8 + col


def _sqs(*names: str) -> tuple[int, ...]:
    return tuple(_sq(n) for n in names)


# 8 canonical board pattern families (32 unoriented instances, up to 9 squares each).
# Each family is given by one canonical instance; its deduplicated D4 orbit generates every
# symmetry-equivalent orientation.
PAT32_FAMILIES: tuple[tuple[str, tuple[int, ...]], ...] = (
    ("inner_2x4", _sqs("C2", "D2", "E2", "F2", "C3", "D3", "E3", "F3")),
    ("diag8", _sqs("A1", "B2", "C3", "D4", "E5", "F6", "G7", "H8")),
    ("center_2x4", _sqs("C4", "D4", "E4", "F4", "C5", "D5", "E5", "F5")),
    ("edge8", _sqs("A1", "B1", "C1", "D1", "E1", "F1", "G1", "H1")),
    ("edge_2x4", _sqs("B1", "C1", "D1", "E1", "B2", "C2", "D2", "E2")),
    ("corner_3x3", _sqs("A1", "B1", "C1", "A2", "B2", "C2", "A3", "B3", "C3")),
    ("inner_3x3", _sqs("B2", "C2", "D2", "B3", "C3", "D3", "B4", "C4", "D4")),
    ("diag7", _sqs("B1", "C2", "D3", "E4", "F5", "G6", "H7")),
)


def _d4_square_maps() -> list[np.ndarray]:
    """The 8 symmetries of an 8x8 board as square-index maps: image[p] = orig[m[p]]."""
    base = np.arange(64).reshape(8, 8)
    maps = []
    for transpose in (False, True):
        grid = base.T if transpose else base
        for k in range(4):
            maps.append(np.rot90(grid, k).reshape(-1))
    return maps


def d4_orbit(canonical: tuple[int, ...]) -> tuple[tuple[tuple[int, ...], ...], int]:
    """Deduplicated oriented D4 orbit of a pattern tuple, plus its multiplicity (8 // len).

    Applying any board symmetry g in D4 simply permutes the returned tuples without changing
    their internal slot order.
    """
    seen: dict[tuple[int, ...], int] = {}
    for sq_map in _d4_square_maps():
        # sq_map[new] = old; we want the image of each old square under the same symmetry
        inv = np.empty(64, dtype=np.int32)
        inv[sq_map] = np.arange(64, dtype=np.int32)
        oriented = tuple(int(inv[s]) for s in canonical)
        seen[oriented] = seen.get(oriented, 0) + 1
    instances = tuple(seen.keys())
    mults = set(seen.values())
    assert len(mults) == 1
    return instances, next(iter(mults))


@dataclass(frozen=True)
class LengthGroup:
    """All oriented pattern instances of one square count `length`, batched together."""

    length: int
    family_names: tuple[str, ...]
    num_families: int
    # (num_instances, length) int32 board square indices in 0..63
    squares: np.ndarray
    # (num_instances,) int32 family index in 0..num_families-1
    family_ids: np.ndarray
    # (num_instances,) float32 D4 weight (multiplicity / 8) so each family has equal D4 weight
    instance_weights: np.ndarray
    # (length,) int32 powers of 3: [1, 3, 9, ..., 3^(length-1)]
    pow3: np.ndarray

    @property
    def num_instances(self) -> int:
        return int(self.squares.shape[0])

    @property
    def states_per_family(self) -> int:
        return 3**self.length


@dataclass(frozen=True)
class PatternLayout:
    """Precomputed static geometry for a pattern set, grouped by length for fast XLA ops."""

    name: str
    groups: tuple[LengthGroup, ...]
    # (total_slots, 64) float32: scatter-average from concatenated group slots to 64 squares
    scatter_t: np.ndarray
    # (64,) float32: weighted coverage count per square (D4-symmetric)
    square_coverage: np.ndarray
    total_instances: int
    total_slots: int
    total_unique_states: int


@functools.cache
def pattern_layout(name: str = "p32") -> PatternLayout:
    """Builds and caches the `PatternLayout` for a named pattern set."""
    if name != "p32":
        raise ValueError(f"pattern set is 'p32', not {name!r}")
    by_len: dict[int, list[tuple[str, tuple[tuple[int, ...], ...], int]]] = {}
    for fname, canonical in PAT32_FAMILIES:
        instances, mult = d4_orbit(canonical)
        by_len.setdefault(len(canonical), []).append((fname, instances, mult))

    groups: list[LengthGroup] = []
    slot_squares: list[int] = []
    slot_weights: list[float] = []
    for length in sorted(by_len):
        entries = by_len[length]
        fnames = tuple(e[0] for e in entries)
        sq_rows = []
        fids = []
        iweights = []
        for fid, (_, instances, mult) in enumerate(entries):
            w = mult / 8.0
            for inst in instances:
                sq_rows.append(inst)
                fids.append(fid)
                iweights.append(w)
                for s in inst:
                    slot_squares.append(s)
                    slot_weights.append(w)
        groups.append(
            LengthGroup(
                length=length,
                family_names=fnames,
                num_families=len(entries),
                squares=np.asarray(sq_rows, dtype=np.int32),
                family_ids=np.asarray(fids, dtype=np.int32),
                instance_weights=np.asarray(iweights, dtype=np.float32),
                pow3=np.asarray([3**j for j in range(length)], dtype=np.int32),
            )
        )

    total_slots = len(slot_squares)
    scatter = np.zeros((total_slots, 64), dtype=np.float32)
    coverage = np.zeros((64,), dtype=np.float32)
    for slot_i, (sq, w) in enumerate(zip(slot_squares, slot_weights, strict=True)):
        scatter[slot_i, sq] = w
        coverage[sq] += w
    if not np.all(coverage > 0):
        raise ValueError(f"pattern set {name!r} leaves squares uncovered")
    scatter /= coverage[None, :]

    return PatternLayout(
        name=name,
        groups=tuple(groups),
        scatter_t=scatter,
        square_coverage=coverage,
        total_instances=sum(g.num_instances for g in groups),
        total_slots=total_slots,
        total_unique_states=sum(g.num_families * g.states_per_family for g in groups),
    )


def _ternary_cells(raw_x: jax.Array) -> jax.Array:
    """Raw (8, 8, 2) board input (my discs, opp discs) -> (64,) int32 ternary encoding:
    0 = player disc, 1 = opponent disc, 2 = empty."""
    flat = raw_x.reshape(64, 2)
    my = flat[:, 0] != 0
    opp = flat[:, 1] != 0
    return jnp.where(my, 0, jnp.where(opp, 1, 2)).astype(jnp.int32)


def _group_lut_indices(cells: jax.Array, group: LengthGroup) -> jax.Array:
    """(num_instances,) int32 flat indices into a combined (num_families * 3^k, ...) table."""
    gathered = cells[group.squares]  # (N, k)
    local = jnp.sum(gathered * group.pow3[None, :], axis=-1)
    return jnp.asarray(group.family_ids) * group.states_per_family + local


def _phase_basis(raw_x: jax.Array, num_phases: int = 6) -> jax.Array:
    """Smooth triangular basis weights over game progress (discs played in 0..60),
    summing to 1.0, shape (num_phases,) float32. Strictly D4-invariant."""
    discs = jnp.sum((raw_x[..., 0] != 0) | (raw_x[..., 1] != 0), dtype=jnp.int32)
    # 4 initial discs -> ply 0; 64 discs -> ply 60
    pos = jnp.clip((discs.astype(jnp.float32) - 4.0) / 60.0, 0.0, 1.0) * (
        num_phases - 1
    )
    centers = jnp.arange(num_phases, dtype=jnp.float32)
    weights = jnp.maximum(0.0, 1.0 - jnp.abs(pos - centers))
    return weights / jnp.maximum(jnp.sum(weights), 1e-6)


class PatternStemMLP(eqx.Module):
    """D4-equivariant spatial stem augmentation using tiny per-family 2-layer MLPs.

    For each board pattern family, maps the 2*k raw disc indicators of every oriented
    instance through a small shared MLP to k per-slot vectors of width `slot_dim`, scatter-averages
    them onto the 8x8 board, projects to `channels` via a 1x1 conv, and normalizes with a
    zero-initialized scale so training starts identically to the baseline.
    """

    w1: tuple[jax.Array, ...]
    b1: tuple[jax.Array, ...]
    w2: tuple[jax.Array, ...]
    b2: tuple[jax.Array, ...]
    out_conv: eqx.nn.Conv2d
    out_norm: Norm
    pattern_set: str = eqx.field(static=True)
    hidden_dim: int = eqx.field(static=True)
    slot_dim: int = eqx.field(static=True)

    def __init__(
        self,
        channels: int,
        input_shape: tuple[int, int, int],
        *,
        pattern_set: str = "p32",
        hidden_dim: int = 32,
        slot_dim: int = 16,
        key: jax.Array,
        make_norm: NormMaker,
        stats: Stats,
    ):
        height, width, in_channels = input_shape
        if (height, width) != (8, 8) or in_channels != 2:
            raise ValueError(
                f"Othello patterns require (8, 8, 2) inputs, not {input_shape}"
            )
        layout = pattern_layout(pattern_set)
        keys = jax.random.split(key, 2 * len(layout.groups) + 1)
        w1s, b1s, w2s, b2s = [], [], [], []
        for gi, g in enumerate(layout.groups):
            in_dim = 2 * g.length
            b_in = 1.0 / math.sqrt(in_dim)
            w1s.append(
                jax.random.uniform(
                    keys[2 * gi],
                    (g.num_families, in_dim, hidden_dim),
                    minval=-b_in,
                    maxval=b_in,
                )
            )
            b1s.append(jnp.zeros((g.num_families, hidden_dim)))
            b_hid = 1.0 / math.sqrt(hidden_dim)
            w2s.append(
                jax.random.uniform(
                    keys[2 * gi + 1],
                    (g.num_families, hidden_dim, g.length * slot_dim),
                    minval=-b_hid,
                    maxval=b_hid,
                )
            )
            b2s.append(jnp.zeros((g.num_families, g.length * slot_dim)))
        self.w1 = tuple(w1s)
        self.b1 = tuple(b1s)
        self.w2 = tuple(w2s)
        self.b2 = tuple(b2s)
        self.out_conv = conv(slot_dim, channels, 1, keys[-1])
        self.out_norm = zero_scale(make_norm(channels, stats, 1))
        self.pattern_set = pattern_set
        self.hidden_dim = hidden_dim
        self.slot_dim = slot_dim

    def normalized_weights(self) -> list[jax.Array]:
        return [self.out_conv.weight]

    def __call__(
        self, x: jax.Array, state: eqx.nn.State, dtype: jnp.dtype
    ) -> tuple[jax.Array, eqx.nn.State]:
        layout = pattern_layout(self.pattern_set)
        flat = x.reshape(64, 2).astype(dtype)
        slot_chunks = []
        for g, w1, b1, w2, b2 in zip(
            layout.groups, self.w1, self.b1, self.w2, self.b2, strict=True
        ):
            p_in = flat[g.squares].reshape(g.num_instances, 2 * g.length)
            h = jnp.einsum("ni,nid->nd", p_in, w1[g.family_ids].astype(dtype)) + b1[
                g.family_ids
            ].astype(dtype)
            h = jax.nn.relu(h)
            out = jnp.einsum("nd,ndo->no", h, w2[g.family_ids].astype(dtype)) + b2[
                g.family_ids
            ].astype(dtype)
            slot_chunks.append(out.reshape(g.num_instances * g.length, self.slot_dim))
        all_slots = jnp.concatenate(slot_chunks, axis=0)  # (total_slots, slot_dim)
        # (64, slot_dim) -> (slot_dim, 8, 8)
        grid = jnp.einsum(
            "sr,sp->rp",
            all_slots.astype(jnp.float32),
            layout.scatter_t,
        ).reshape(self.slot_dim, 8, 8)
        return conv_norm(self.out_conv, self.out_norm, grid, state, dtype)


# Fixed pre-normalization gain on PatternStemLUT's scatter-averaged 8x8 grid so
# `grid_norm`'s input variance stays ~1e-2 (1,000x above BatchNorm's eps=1e-5) across
# long runs and LR drops. Folds into `pat.out.w` at native export with zero overhead.
LUT_GRID_GAIN = 16.0


class PatternStemLUT(eqx.Module):
    """D4-equivariant spatial stem augmentation using base-3 discrete lookup tables.

    Each pattern family has a `(3^k, embed_dim)` lookup table indexed by its base-3 board
    configuration, projected per family to `k * slot_dim` per-slot features, scatter-averaged
    onto the 8x8 grid, normalized via `grid_norm`, and projected to `channels` with a
    zero-initialized BatchNorm scale.
    """

    tables: tuple[jax.Array, ...]
    proj: tuple[jax.Array, ...]
    grid_norm: Norm
    out_conv: eqx.nn.Conv2d
    out_norm: Norm
    pattern_set: str = eqx.field(static=True)
    embed_dim: int = eqx.field(static=True)
    slot_dim: int = eqx.field(static=True)

    def __init__(
        self,
        channels: int,
        input_shape: tuple[int, int, int],
        *,
        pattern_set: str = "p32",
        embed_dim: int = 16,
        slot_dim: int = 16,
        key: jax.Array,
        make_norm: NormMaker,
        stats: Stats,
    ):
        height, width, in_channels = input_shape
        if (height, width) != (8, 8) or in_channels != 2:
            raise ValueError(
                f"Othello patterns require (8, 8, 2) inputs, not {input_shape}"
            )
        layout = pattern_layout(pattern_set)
        keys = jax.random.split(key, 2 * len(layout.groups) + 1)
        tables, projs = [], []
        for gi, g in enumerate(layout.groups):
            tables.append(
                0.05
                * jax.random.normal(
                    keys[2 * gi],
                    (g.num_families * g.states_per_family, embed_dim),
                )
            )
            bound = 1.0 / math.sqrt(embed_dim)
            projs.append(
                jax.random.uniform(
                    keys[2 * gi + 1],
                    (g.num_families, embed_dim, g.length * slot_dim),
                    minval=-bound,
                    maxval=bound,
                )
            )
        self.tables = tuple(tables)
        self.proj = tuple(projs)
        self.grid_norm = make_norm(slot_dim, stats, 1)
        self.out_conv = conv(slot_dim, channels, 1, keys[-1])
        self.out_norm = zero_scale(make_norm(channels, stats, 1))
        self.pattern_set = pattern_set
        self.embed_dim = embed_dim
        self.slot_dim = slot_dim

    def normalized_weights(self) -> list[jax.Array]:
        return [*self.proj, self.out_conv.weight]

    # Note: self.tables (2D) intentionally stay UNNORMALIZED (head_weight_decay) rather
    # than OTHER (wd=0): a 12x128 ablation showed +0.57 pp GGS Top-1 over wd=0 and keeps
    # table norms bounded over long runs.

    def __call__(
        self, x: jax.Array, state: eqx.nn.State, dtype: jnp.dtype
    ) -> tuple[jax.Array, eqx.nn.State]:
        layout = pattern_layout(self.pattern_set)
        cells = _ternary_cells(x)
        slot_chunks = []
        for g, table, proj in zip(layout.groups, self.tables, self.proj, strict=True):
            idx = _group_lut_indices(cells, g)
            emb = table[idx].astype(dtype)  # (N, embed_dim)
            out = jnp.einsum("nd,ndo->no", emb, proj[g.family_ids].astype(dtype))
            slot_chunks.append(out.reshape(g.num_instances * g.length, self.slot_dim))
        all_slots = jnp.concatenate(slot_chunks, axis=0)
        grid = jnp.einsum(
            "sr,sp->rp",
            all_slots.astype(jnp.float32),
            layout.scatter_t,
        ).reshape(self.slot_dim, 8, 8)
        gnorm = self.grid_norm
        if isinstance(self.out_norm, eqx.nn.BatchNorm) and isinstance(
            gnorm, eqx.nn.BatchNorm | GroupNorm
        ):
            gnorm = frozen_offset(gnorm)
        grid, state = norm_act(gnorm, grid * LUT_GRID_GAIN, state, dtype, relu=False)
        return conv_norm(self.out_conv, self.out_norm, grid, state, dtype)


class PatternBranch(eqx.Module):
    """Parallel D4-invariant global pattern branch.

    Computes per-instance embeddings over all board patterns (via either base-3 lookup tables
    for `mode="nnue"` or tiny per-family MLPs for `mode="mlp"`), aggregates them with:
      1. Pairwise-gated CReLU on the summed accumulator,
      2. Second-order factorization-machine interaction 0.5 * ((sum v)^2 - sum v^2), capturing
         pairwise cross-pattern interactions across the board,
      3. Smooth 6-bucket phase-adaptive linear projection conditioned on empty square count.
    Outputs a 1D D4-invariant vector concatenated into `PooledHeads`.
    """

    tables: tuple[jax.Array, ...] | None
    mlp_w1: tuple[jax.Array, ...] | None
    mlp_b1: tuple[jax.Array, ...] | None
    mlp_w2: tuple[jax.Array, ...] | None
    mlp_b2: tuple[jax.Array, ...] | None
    acc_bias: jax.Array
    phase_w: jax.Array
    phase_b: jax.Array
    out_norm: Norm
    mode: Literal["nnue", "mlp"] = eqx.field(static=True)
    pattern_set: str = eqx.field(static=True)
    acc_dim: int = eqx.field(static=True)
    fm_rank: int = eqx.field(static=True)
    num_phases: int = eqx.field(static=True)
    out_dim: int = eqx.field(static=True)

    def __init__(
        self,
        input_shape: tuple[int, int, int],
        *,
        mode: Literal["nnue", "mlp"] = "nnue",
        pattern_set: str = "p32",
        out_dim: int = 64,
        acc_dim: int = 32,
        fm_rank: int = 16,
        mlp_hidden: int = 32,
        num_phases: int = 6,
        key: jax.Array,
        make_norm: NormMaker,
        stats: Stats,
    ):
        height, width, in_channels = input_shape
        if (height, width) != (8, 8) or in_channels != 2:
            raise ValueError(
                f"Othello patterns require (8, 8, 2) inputs, not {input_shape}"
            )
        layout = pattern_layout(pattern_set)
        emb_dim = 2 * acc_dim + fm_rank
        keys = jax.random.split(key, 2 * len(layout.groups) + 2)
        if mode == "nnue":
            self.tables = tuple(
                0.05
                * jax.random.normal(
                    keys[gi], (g.num_families * g.states_per_family, emb_dim)
                )
                for gi, g in enumerate(layout.groups)
            )
            self.mlp_w1 = self.mlp_b1 = self.mlp_w2 = self.mlp_b2 = None
        elif mode == "mlp":
            self.tables = None
            w1s, b1s, w2s, b2s = [], [], [], []
            for gi, g in enumerate(layout.groups):
                in_dim = 2 * g.length
                b_in = 1.0 / math.sqrt(in_dim)
                w1s.append(
                    jax.random.uniform(
                        keys[2 * gi],
                        (g.num_families, in_dim, mlp_hidden),
                        minval=-b_in,
                        maxval=b_in,
                    )
                )
                b1s.append(jnp.zeros((g.num_families, mlp_hidden)))
                b_hid = 1.0 / math.sqrt(mlp_hidden)
                w2s.append(
                    jax.random.uniform(
                        keys[2 * gi + 1],
                        (g.num_families, mlp_hidden, emb_dim),
                        minval=-b_hid,
                        maxval=b_hid,
                    )
                )
                b2s.append(jnp.zeros((g.num_families, emb_dim)))
            self.mlp_w1 = tuple(w1s)
            self.mlp_b1 = tuple(b1s)
            self.mlp_w2 = tuple(w2s)
            self.mlp_b2 = tuple(b2s)
        else:
            raise ValueError(f"PatternBranch mode is 'nnue' or 'mlp', not {mode!r}")

        # Start accumulator slightly positive so pairwise CReLU has active gradient at step 0.
        self.acc_bias = jnp.full((2 * acc_dim,), 0.5, dtype=jnp.float32)
        feat_dim = acc_dim + fm_rank
        bound = 1.0 / math.sqrt(feat_dim)
        self.phase_w = jax.random.uniform(
            keys[-2], (num_phases, out_dim, feat_dim), minval=-bound, maxval=bound
        )
        self.phase_b = jnp.zeros((num_phases, out_dim))
        self.out_norm = make_norm(out_dim, stats, 1)
        self.mode = mode
        self.pattern_set = pattern_set
        self.acc_dim = acc_dim
        self.fm_rank = fm_rank
        self.num_phases = num_phases
        self.out_dim = out_dim

    @property
    def output_dim(self) -> int:
        return self.out_dim

    def normalized_weights(self) -> list[jax.Array]:
        return [self.phase_w]

    def no_decay_weights(self) -> list[jax.Array]:
        return list(self.tables) if self.tables is not None else []

    def __call__(
        self, x: jax.Array, state: eqx.nn.State, dtype: jnp.dtype
    ) -> tuple[jax.Array, eqx.nn.State]:
        layout = pattern_layout(self.pattern_set)
        total_w = float(sum(g.instance_weights.sum() for g in layout.groups))
        acc = self.acc_bias
        fm_sum = jnp.zeros((self.fm_rank,), dtype=jnp.float32)
        fm_sq_sum = jnp.zeros((self.fm_rank,), dtype=jnp.float32)

        if self.mode == "nnue":
            assert self.tables is not None
            cells = _ternary_cells(x)
            for g, table in zip(layout.groups, self.tables, strict=True):
                idx = _group_lut_indices(cells, g)
                emb = table[idx].astype(jnp.float32)  # (N, 2*acc_dim + fm_rank)
                w = g.instance_weights[:, None] / total_w
                acc = acc + jnp.sum(emb[:, : 2 * self.acc_dim] * w, axis=0)
                v = emb[:, 2 * self.acc_dim :]
                fm_sum = fm_sum + jnp.sum(v * w, axis=0)
                fm_sq_sum = fm_sq_sum + jnp.sum(jnp.square(v) * w, axis=0)
        else:
            assert (
                self.mlp_w1 is not None
                and self.mlp_b1 is not None
                and self.mlp_w2 is not None
                and self.mlp_b2 is not None
            )
            flat = x.reshape(64, 2).astype(dtype)
            for g, w1, b1, w2, b2 in zip(
                layout.groups,
                self.mlp_w1,
                self.mlp_b1,
                self.mlp_w2,
                self.mlp_b2,
                strict=True,
            ):
                p_in = flat[g.squares].reshape(g.num_instances, 2 * g.length)
                h = jax.nn.relu(
                    jnp.einsum("ni,nid->nd", p_in, w1[g.family_ids].astype(dtype))
                    + b1[g.family_ids].astype(dtype)
                )
                emb = (
                    jnp.einsum("nd,ndo->no", h, w2[g.family_ids].astype(dtype))
                    + b2[g.family_ids].astype(dtype)
                ).astype(jnp.float32)
                w = g.instance_weights[:, None] / total_w
                acc = acc + jnp.sum(emb[:, : 2 * self.acc_dim] * w, axis=0)
                v = emb[:, 2 * self.acc_dim :]
                fm_sum = fm_sum + jnp.sum(v * w, axis=0)
                fm_sq_sum = fm_sq_sum + jnp.sum(jnp.square(v) * w, axis=0)

        # Pairwise-gated CReLU on the summed accumulator
        lo = jnp.clip(acc[: self.acc_dim], 0.0, 1.0)
        hi = jnp.clip(acc[self.acc_dim :], 0.0, 1.0)
        base = lo * hi
        # Second-order FM interaction: 0.5 * ((E[v])^2 - E[v^2])
        fm = 0.5 * (jnp.square(fm_sum) - fm_sq_sum)
        feat = jnp.concatenate([base, fm])  # (acc_dim + fm_rank,)

        # Smooth phase-adaptive linear projection
        phi = _phase_basis(x, self.num_phases)
        w_eff = jnp.einsum("p,pof->of", phi, self.phase_w)
        b_eff = jnp.einsum("p,po->o", phi, self.phase_b)
        out = jnp.matmul(w_eff, feat) + b_eff
        # Normalize (out_dim, 1, 1) and apply ReLU
        out, state = norm_act(
            self.out_norm,
            out.reshape(-1, 1, 1),
            state,
            jnp.dtype(jnp.float32),
            relu=True,
        )
        return out.reshape(-1), state


class PatternMixer(eqx.Module):
    """D4-equivariant spatial pattern mixer for `PreActConvNeXt` blocks (`AZResnetConfig.mixer`).

    Replaces `GatedScan`: gathers intermediate `(C, 8, 8)` trunk activations along every oriented
    instance of the board patterns, applies a learned depthwise `k x k` mixing matrix per
    channel and pattern family, and scatter-averages back onto the board (plus a center self-tap).
    With `gates > 0`, a per-square sigmoid gate (as in `GatedScan`) modulates incoming features
    before mixing so blocked/empty squares can suppress messages along patterns.
    """

    self_weight: jax.Array
    mix_weights: tuple[jax.Array, ...]
    gate_conv: eqx.nn.Conv2d | None
    gate_norm: Norm | None
    pattern_set: str = eqx.field(static=True)

    def __init__(
        self,
        channels: int,
        *,
        pattern_set: str = "p32",
        gates: int = 0,
        key: jax.Array,
        make_norm: NormMaker,
        stats: Stats,
    ):
        if gates and channels % gates:
            raise ValueError(f"{gates} gates don't divide {channels} channels")
        layout = pattern_layout(pattern_set)
        keys = jax.random.split(key, len(layout.groups) + 2)
        self.self_weight = jax.random.uniform(
            keys[0], (channels,), minval=-0.2, maxval=0.2
        )
        weights = []
        for gi, g in enumerate(layout.groups):
            bound = 1.0 / math.sqrt(g.length + 1)
            weights.append(
                jax.random.uniform(
                    keys[gi + 1],
                    (channels, g.num_families, g.length, g.length),
                    minval=-bound,
                    maxval=bound,
                )
            )
        self.mix_weights = tuple(weights)
        if gates > 0:
            self.gate_conv = conv(channels, gates, 1, keys[-1])
            norm = make_norm(gates, stats, 1)
            self.gate_norm = eqx.tree_at(
                lambda n: n.bias,
                norm,
                jnp.full((gates,), GATE_OFFSET, dtype=jnp.float32),
            )
        else:
            self.gate_conv = None
            self.gate_norm = None
        self.pattern_set = pattern_set

    @property
    def kernel_size(self) -> int:
        # Comparable reach to GatedScan (full-board patterns)
        return 15

    def __call__(
        self, x: jax.Array, state: eqx.nn.State, dtype: jnp.dtype
    ) -> tuple[jax.Array, eqx.nn.State]:
        channels, height, width = x.shape
        if (height, width) != (8, 8):
            raise ValueError(f"PatternMixer expects an 8x8 board, not {height}x{width}")
        layout = pattern_layout(self.pattern_set)
        x_flat = x.reshape(channels, 64)
        if self.gate_conv is not None and self.gate_norm is not None:
            logits, state = conv_norm(self.gate_conv, self.gate_norm, x, state, dtype)
            g = jax.nn.sigmoid(logits.astype(jnp.float32)).reshape(-1, 64)
            g = jnp.repeat(g, channels // g.shape[0], axis=0)
            x_msg = (x_flat.astype(jnp.float32) * g).astype(dtype)
        else:
            x_msg = x_flat.astype(dtype)

        slot_chunks = []
        for grp, w in zip(layout.groups, self.mix_weights, strict=True):
            # x_pat: (C, N, k), w_inst: (C, N, k_out, k_in)
            x_pat = x_msg[:, grp.squares]
            w_inst = w[:, grp.family_ids].astype(dtype)
            y_pat = jnp.einsum("cnj,cnij->cni", x_pat, w_inst)
            slot_chunks.append(y_pat.reshape(channels, grp.num_instances * grp.length))
        all_slots = jnp.concatenate(slot_chunks, axis=1)  # (C, total_slots)
        mixed = jnp.einsum(
            "cs,sp->cp",
            all_slots.astype(jnp.float32),
            layout.scatter_t,
        )
        y = self.self_weight[:, None] * x_flat.astype(jnp.float32) + mixed
        return y.reshape(channels, 8, 8), state


def pattern_stem(
    kind: str, *, hidden_dim: int = 32, slot_dim: int = 16, embed_dim: int = 16
) -> functools.partial:
    """Factory for `AZResnetConfig.stem_extra`."""
    if kind == "p32_mlp":
        return functools.partial(
            PatternStemMLP,
            pattern_set="p32",
            hidden_dim=hidden_dim,
            slot_dim=slot_dim,
        )
    if kind == "p32_lut":
        return functools.partial(
            PatternStemLUT,
            pattern_set="p32",
            embed_dim=embed_dim,
            slot_dim=slot_dim,
        )
    raise ValueError(f"pat_stem is 'p32_mlp' or 'p32_lut', not {kind!r}")


def pattern_branch(kind: str, *, out_dim: int = 64) -> functools.partial:
    """Factory for `AZResnetConfig.global_branch`."""
    if kind == "p32_nnue":
        return functools.partial(
            PatternBranch, mode="nnue", pattern_set="p32", out_dim=out_dim
        )
    if kind == "p32_mlp":
        return functools.partial(
            PatternBranch, mode="mlp", pattern_set="p32", out_dim=out_dim
        )
    raise ValueError(f"pat_branch is 'p32_nnue' or 'p32_mlp', not {kind!r}")


def pattern_mixer(kind: str, *, gates: int = 8) -> functools.partial:
    """Factory for `AZResnetConfig.mixer`."""
    if kind == "p32":
        return functools.partial(PatternMixer, pattern_set="p32", gates=0)
    if kind == "p32_gated":
        return functools.partial(PatternMixer, pattern_set="p32", gates=gates)
    raise ValueError(f"pat_mixer is 'p32' or 'p32_gated', not {kind!r}")
