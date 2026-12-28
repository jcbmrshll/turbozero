"""A donnager network's -native.npz (`donnager/src/weights.h` reads it), quantized in JAX on the
device that trains it, as one compiled function, so a distributed learner can push weights every
few minutes (a NumPy export of a 9x64 took 78 s, and its calibration 119 s more).

    uv run examples/othello/export_native.py --checkpoint RUN/avg4/210.eqx --spec SPEC \
        --positions LEAVES.npy --out net-native.npz

Only donnager's architecture: pre-activation ConvNeXt blocks of gated scans along the rays (see
`gated_scan.GatedScan`), each with global pooling and FiLM, BatchNorm throughout, the stem's
parity and orbit biases, optionally a board-pattern stem (`patterns.PatternStemMLP` or
`PatternStemLUT`, exported in float: donnager quantizes it as it loads it), and pooled heads with the pooled value features' norm, a tanh or
win/draw/loss value and optionally a margin head. Any depth, and any width of a multiple of 16
(weights.h itself takes 64).

The quantization: 16-bit stem weights; 8-bit inputs and weights elsewhere, each input channel
scaled by SmoothQuant's alpha, the ConvNeXt 1x1s searching their alpha and clip on calibration
squares; biases corrected through the network in order; the trunk's and scans' calibrated ranges
(`x_absmax`, `scan_absmax`); and each block's hidden channels sorted by how often they're
positive. `NativeExporter` keeps each layer's alpha and clip between exports and searches them
again only every `search_every` exports: the rest cost a forward pass or two. `native_outputs`
computes a file's network as weights.h does, its gated scans in float.
"""

import argparse
import io
import itertools
import os
from collections.abc import Mapping
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from cheap_attn import MAX_LOG_SCALE, MicroSlotAttention, ParallelMixer, _l2_norm
from gated_scan import AXIS2_OF_DIR, AXIS_OF_DIR, GatedScan
from patterns import (
    PAT32_FAMILIES,
    PATTERN_SETS,
    PatternStemLUT,
    PatternStemMLP,
    _phase_basis,
    _ternary_cells,
    pattern_layout,
)

from core.networks.azresnet import (
    VALUE_ATTN_MAX_LOG_SCALE,
    AZResnet,
    PooledHeads,
    PreActConvNeXt,
    board_phase_basis,
    inference_affine,
)
from core.networks.utils import wdl_value

HIGHEST = jax.lax.Precision.HIGHEST

# the gated scan's directions in the C++'s order (`SCAN_DY`, `SCAN_DX` in donnager's `cpu_net.h`),
# SmoothQuant's alpha of the head, the stem's weights' steps a side (up to 18 weights a sum in
# int16), and the alphas and clips the ConvNeXt 1x1s search
SCAN_DIRECTIONS = tuple((dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx)
ALPHA = 0.75
STEM_LEVELS = 32767 // 18
ALPHAS = (0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0)
CLIPS = (1.0, 0.9, 0.8, 0.7, 0.6, 0.5)
# the search's grid, alpha by alpha then clip by clip (ties go to the earlier); 1 - alpha from
# float64
GRID_ALPHA = np.repeat(np.array(ALPHAS, np.float32), len(CLIPS))
GRID_REST = np.repeat((1 - np.array(ALPHAS)).astype(np.float32), len(CLIPS))
GRID_CLIP = np.tile(np.array(CLIPS, np.float32), len(ALPHAS))
# the squares of the calibration's first positions the search runs on
SEARCH_POSITIONS = 256
NORM_NONE, NORM_AFFINE = 0, 1
NORM_EPS = 1e-5


def board_orbits() -> np.ndarray:
    """(64), each square's orbit under the board's 8 symmetries: 0 to 9, by its distances from
    the nearest edges, the smaller then the larger (`ORBIT` in donnager's `cpu_net.h`)."""
    rows, cols = np.indices((8, 8))
    a, b = np.minimum(rows, 7 - rows), np.minimum(cols, 7 - cols)
    _, orbit = np.unique(np.minimum(a, b) * 8 + np.maximum(a, b), return_inverse=True)
    return orbit.reshape(-1)


BOARD_ORBITS = board_orbits()
# each orbit's first square
ORBIT_SQUARES = np.array(
    [np.argmax(BOARD_ORBITS == o) for o in range(BOARD_ORBITS.max() + 1)]
)


class Shape(eqx.Module):
    """What of a network's architecture the export depends on, checked to be donnager's."""

    channels: int
    head_channels: int
    blocks: int
    hidden: int
    pool_channels: int
    film: bool
    scan_length: int
    gates: int
    scan_order: tuple[int, ...]
    parity: bool
    orbit: bool
    value_outputs: int
    score: bool
    draw_value: float
    score_bins: tuple[float, ...] | None
    micro_slot_blocks: tuple[bool, ...] = ()
    axis_gates: int = 1
    glu: bool = False
    value_attn_queries: int = 0
    value_phase: int = 0
    rich_pattern_set: str | None = None
    rich_pattern_phases: int = 0


def architecture(network: AZResnet) -> Shape:
    """`network`'s `Shape`; raises TypeError for any network not of donnager's architecture."""

    def need(ok: bool, what: str) -> None:
        if not ok:
            raise TypeError(f"no native export of this network: {what}")

    def batch_norm(norm) -> bool:
        return isinstance(norm, eqx.nn.BatchNorm)

    need(network.final_norm is not None, "the pre-activation layout")
    need(batch_norm(network.final_norm), "BatchNorm")
    need(batch_norm(network.stem_norm), "a normalized stem")
    extra = network.stem_extra
    need(
        extra is None
        or (isinstance(extra, PatternStemMLP) and extra.hidden_dim == 32)
        or (isinstance(extra, PatternStemLUT) and extra.embed_dim == 16),
        "no stem_extra module but a pattern stem of 32 hidden units or 16 embedding values",
    )
    if extra is not None:
        assert isinstance(extra, PatternStemMLP | PatternStemLUT)
        if isinstance(extra, PatternStemMLP):
            need(
                extra.pattern_set == "p32" and extra.slot_dim == 16,
                "p32 patterns of 16",
            )
        else:
            need(
                extra.pattern_set in ("p32", "p56") and extra.slot_dim == 16,
                "p32 or p56 LUT patterns of 16",
            )
            need(extra.num_phases >= 0, "non-negative pattern phases")
        need(batch_norm(extra.out_norm), "BatchNorm")
    rich_pattern_set: str | None = None
    rich_pattern_phases = 0
    if isinstance(extra, PatternStemLUT) and (
        extra.pattern_set != "p32" or extra.num_phases > 0
    ):
        rich_pattern_set = extra.pattern_set
        rich_pattern_phases = extra.num_phases
    need(network.global_branch is None, "no global_branch module")
    need(len(network.blocks) >= 1, "a block at least")
    channels = network.stem_conv.out_channels
    need(channels % 16 == 0, "channels in multiples of 16")
    first = network.blocks[0]
    first_dw = (
        first.dw.primary
        if isinstance(first, PreActConvNeXt) and isinstance(first.dw, ParallelMixer)
        else (first.dw if isinstance(first, PreActConvNeXt) else None)
    )
    micro_slot_blocks: list[bool] = []
    for block in network.blocks:
        need(isinstance(block, PreActConvNeXt), "ConvNeXt blocks")
        assert isinstance(block, PreActConvNeXt)
        has_ms = isinstance(block.dw, ParallelMixer)
        dw = block.dw.primary if isinstance(block.dw, ParallelMixer) else block.dw
        need(isinstance(dw, GatedScan), "gated scans")
        assert isinstance(dw, GatedScan)
        if has_ms:
            assert isinstance(block.dw, ParallelMixer)
            side = block.dw.side
            need(isinstance(side, MicroSlotAttention), "MicroSlotAttention side-branch")
            need(
                side.slice_dim == 16
                and side.num_slots == 8
                and side.num_heads == 2
                and side.qk_dim == 8
                and side.v_dim == 8,
                "micro_slot of 16 slice, 8 slots, 2 heads, dim 8",
            )
            need(
                batch_norm(side.qk_norm)
                and batch_norm(side.v_norm)
                and batch_norm(side.out_norm),
                "BatchNorm",
            )
        micro_slot_blocks.append(has_ms)
        need(sorted(dw.steps) == sorted(SCAN_DIRECTIONS), "scans along the rays")
        need(batch_norm(block.norm), "BatchNorm")
        need(batch_norm(dw.gate_norm), "BatchNorm")
        for norm in (block.expand_norm, block.project_norm):
            need(norm is None or batch_norm(norm), "BatchNorm")
        need(block.pool_channels > 0, "pooling in every block (pool_every=1)")
        assert isinstance(first, PreActConvNeXt) and isinstance(first_dw, GatedScan)
        need(
            block.pool_channels == first.pool_channels
            and (block.pool_gamma is None) == (first.pool_gamma is None)
            and block.glu == first.glu
            and dw.steps == first_dw.steps
            and dw.length == first_dw.length
            and dw.axis_gates == first_dw.axis_gates
            and dw.weight.shape == first_dw.weight.shape
            and dw.gate_conv.out_channels == first_dw.gate_conv.out_channels
            and block.expand.out_channels == first.expand.out_channels
            and block.project.in_channels == first.project.in_channels,
            "blocks alike",
        )
    heads = network.heads
    need(isinstance(heads, PooledHeads), "pooled heads")
    assert isinstance(heads, PooledHeads)
    for norm in (heads.policy_norm, heads.policy_pool_norm, heads.value_norm):
        need(batch_norm(norm), "BatchNorm")
    need(
        heads.value_pool_norm is None or batch_norm(heads.value_pool_norm), "BatchNorm"
    )
    assert isinstance(first, PreActConvNeXt) and isinstance(first_dw, GatedScan)
    hidden = first.project.in_channels
    if first.glu:
        need(hidden % 16 == 0, "GLU hidden width in multiples of 16")
    # the 1x1s' integer sums exact in float32
    need(
        255 * 127 * max(channels, first.expand.out_channels) < 2**24,
        "1x1s of at most 517 inputs",
    )
    return Shape(
        channels=channels,
        head_channels=heads.policy_conv.out_channels,
        blocks=len(network.blocks),
        hidden=hidden,
        pool_channels=first.pool_channels,
        film=first.pool_gamma is not None,
        scan_length=first_dw.length,
        gates=first_dw.gates_per_axis,
        scan_order=tuple(first_dw.steps.index(d) for d in SCAN_DIRECTIONS),
        parity=network.parity_bias is not None,
        orbit=network.orbit_bias is not None,
        value_outputs=(
            3 if heads.value_linear is None else int(heads.value_linear.weight.shape[0])
        ),
        score=heads.score_linear is not None,
        draw_value=float(network.draw_value),
        score_bins=network.score_bins,
        micro_slot_blocks=tuple(micro_slot_blocks),
        axis_gates=first_dw.axis_gates,
        glu=first.glu,
        value_attn_queries=heads.value_attn_queries,
        value_phase=heads.value_phase,
        rich_pattern_set=rich_pattern_set,
        rich_pattern_phases=rich_pattern_phases,
    )


# the program: the network's layers as arrays, its normalizations folded in, by the names the
# .npz gives them; its quantized convolutions are "q.{name}.{field}"
Arrays = dict[str, jax.Array]


def extract(network: AZResnet, state: eqx.nn.State, shape: Shape) -> Arrays:
    """A donnager network's layers as arrays on its device, its normalizations folded into the
    convolutions and linears they follow."""
    p: Arrays = {}

    def zeros(n: int) -> jax.Array:
        return jnp.zeros((n,), jnp.float32)

    def folded(conv, norm) -> tuple[jax.Array, jax.Array]:
        w = conv.weight.astype(jnp.float32)
        if norm is None:
            return w, zeros(w.shape[0])
        scale, offset = inference_affine(norm, state)
        return w * scale[:, None, None, None], offset

    def linear(name: str, layer) -> None:
        p[f"{name}.w"] = layer.weight.astype(jnp.float32)
        p[f"{name}.b"] = zeros(layer.out_features) if layer.bias is None else layer.bias

    p["stem.w"], p["stem.b"] = folded(network.stem_conv, network.stem_norm)
    if shape.parity:
        assert network.parity_bias is not None
        p["parity_bias"] = network.parity_bias
    if shape.orbit:
        board = network.orbit_map(8, 8).reshape(shape.channels, 64).T
        p["orbit_bias"] = board[ORBIT_SQUARES]
    if network.stem_extra is not None:
        assert isinstance(network.stem_extra, PatternStemMLP | PatternStemLUT)
        p |= pattern_arrays(network.stem_extra, state)
    n = shape.scan_length
    taps = [0] + [1 + d * n + k for d in shape.scan_order for k in range(n)]
    for i, block in enumerate(network.blocks):
        assert isinstance(block, PreActConvNeXt)
        has_ms = isinstance(block.dw, ParallelMixer)
        dw = block.dw.primary if isinstance(block.dw, ParallelMixer) else block.dw
        assert isinstance(dw, GatedScan)
        b = f"b{i}"
        scale, offset = inference_affine(block.norm, state)  # type: ignore[arg-type]
        p[f"{b}.dw_bias"] = offset
        p[f"{b}.scan_w"] = dw.weight[:, np.array(taps)] * scale[:, None]
        gate_w, p[f"{b}.scan_gate_b"] = folded(dw.gate_conv, dw.gate_norm)
        p[f"{b}.scan_gate_w"] = gate_w[:, :, 0, 0]
        if has_ms:
            assert isinstance(block.dw, ParallelMixer)
            side = block.dw.side
            qk_w, qk_b = folded(side.qk_conv, side.qk_norm)
            p[f"{b}.ms.qk.w"], p[f"{b}.ms.qk.b"] = qk_w[:, :, 0, 0], qk_b
            v_w, v_b = folded(side.v_conv, side.v_norm)
            p[f"{b}.ms.v.w"], p[f"{b}.ms.v.b"] = v_w[:, :, 0, 0], v_b
            scale_r = jnp.exp(jnp.minimum(side.log_scale_read, MAX_LOG_SCALE))
            p[f"{b}.ms.slot_q"] = _l2_norm(side.slot_q) * scale_r[:, None, None]
            p[f"{b}.ms.mix_qkv.w"] = side.slot_mix_qkv.weight.astype(jnp.float32)
            p[f"{b}.ms.write_kv.w"] = side.slot_write_kv.weight.astype(jnp.float32)
            p[f"{b}.ms.scale_m"] = jnp.exp(
                jnp.minimum(side.log_scale_mix, MAX_LOG_SCALE)
            )
            p[f"{b}.ms.scale_w"] = jnp.exp(
                jnp.minimum(side.log_scale_write, MAX_LOG_SCALE)
            )
            out_w, out_b = folded(side.out_proj, side.out_norm)
            bn_s = scale[-side.slice_dim :]
            p[f"{b}.ms.out.w"] = out_w[:, :, 0, 0] * bn_s[:, None]
            p[f"{b}.ms.out.b"] = out_b * bn_s
        p[f"{b}.expand.w"], p[f"{b}.expand.b"] = folded(block.expand, block.expand_norm)
        p[f"{b}.project.w"], p[f"{b}.project.b"] = folded(
            block.project, block.project_norm
        )
        assert block.pool_linear is not None
        linear(f"{b}.pool", block.pool_linear)
        if block.pool_gamma is not None:
            linear(f"{b}.pool_gamma", block.pool_gamma)
    p["final_norm.a"], p["final_norm.c"] = inference_affine(network.final_norm, state)  # type: ignore[arg-type]
    heads = network.heads
    assert isinstance(heads, PooledHeads)
    parts = [
        folded(heads.policy_conv, heads.policy_norm),
        folded(heads.policy_pool_conv, heads.policy_pool_norm),
        folded(heads.value_conv, heads.value_norm),
    ]
    p["head.w"] = jnp.concatenate([w for w, _ in parts])
    p["head.b"] = jnp.concatenate([b for _, b in parts])
    linear("pool_linear", heads.policy_pool_linear)
    linear("pass_linear", heads.pass_linear)
    if heads.value_attn_q is not None and heads.value_attn_log_scale is not None:
        q = heads.value_attn_q.astype(jnp.float32)
        q_norm = q * jax.lax.rsqrt(
            jnp.sum(jnp.square(q), axis=-1, keepdims=True) + 1e-6
        )
        scale = jnp.exp(
            jnp.minimum(
                heads.value_attn_log_scale.astype(jnp.float32), VALUE_ATTN_MAX_LOG_SCALE
            )
        )
        p["value_attn.q"] = q_norm * scale[:, None]
    if heads.value_phase_gamma is not None and heads.value_phase_bias is not None:
        p["value_phase.gamma"] = heads.value_phase_gamma.astype(jnp.float32)
        p["value_phase.bias"] = heads.value_phase_bias.astype(jnp.float32)
    linear("value_hidden", heads.value_hidden)
    if heads.value_pool_norm is not None:
        # an affine map of the pooled features, folded into the hidden layer after it
        scale, offset = inference_affine(heads.value_pool_norm, state)  # type: ignore[arg-type]
        w = p["value_hidden.w"]
        p["value_hidden.w"] = w * scale[None, :]
        p["value_hidden.b"] = p["value_hidden.b"] + jnp.dot(
            w, offset, precision=HIGHEST
        )
    if heads.value_linear is None:
        # value_head=none: emit zero WDL head weights for native format compatibility
        # (unused when self-play runs with --search-value margin)
        p["value_out.w"] = jnp.zeros(
            (shape.value_outputs, heads.value_hidden.out_features), jnp.float32
        )
        p["value_out.b"] = zeros(shape.value_outputs)
    else:
        linear("value_out", heads.value_linear)
    if heads.score_linear is not None:
        linear("score_out", heads.score_linear)
    p["square_w"] = heads.policy_square_conv.weight.reshape(-1)
    return {k: v.astype(jnp.float32) for k, v in p.items()}


# the lookup tables' rows a family, one family after another in `PAT32_FAMILIES`' order
FAMILY_NAMES = tuple(name for name, _ in PAT32_FAMILIES)
TABLE_ROWS = tuple(3 ** len(squares) for _, squares in PAT32_FAMILIES)
TABLE_STARTS = tuple(int(n) for n in np.cumsum((0, *TABLE_ROWS)))

RICH_SET_IDS = {"p32": 0, "p56": 1}
RICH_SET_BY_ID = {0: "p32", 1: "p56"}
RICH_MAX_LEN = 10


def _set_table_meta(
    pattern_set: str,
) -> tuple[tuple[str, ...], tuple[int, ...], tuple[int, ...]]:
    fams = PATTERN_SETS[pattern_set]
    names = tuple(name for name, _ in fams)
    rows = tuple(3 ** len(squares) for _, squares in fams)
    starts = tuple(int(n) for n in np.cumsum((0, *rows)))
    return names, rows, starts


def pattern_arrays(
    stem: PatternStemMLP | PatternStemLUT, state: eqx.nn.State
) -> Arrays:
    """A pattern stem's arrays, families in `PAT32_FAMILIES`' (or `PAT56_FAMILIES`') order.

    For classic `p32_mlp` / unphased `p32_lut`, emits the legacy `pat.*` layout.
    For `p56_lut` or phase-conditioned LUT stems (`num_phases > 0`), emits `pat.rich.*`.
    """
    p: Arrays = {}
    layout = pattern_layout(stem.pattern_set)
    if isinstance(stem, PatternStemMLP):
        layers = zip(layout.groups, stem.w1, stem.b1, stem.w2, stem.b2, strict=True)
        for g, *arrays in layers:
            for i, name in enumerate(g.family_names):
                f = FAMILY_NAMES.index(name)
                for part, a in zip(("w1", "b1", "w2", "b2"), arrays, strict=True):
                    p[f"pat.mlp.{f}.{part}"] = a[i]
        scale, offset = inference_affine(stem.out_norm, state)  # type: ignore[arg-type]
        p["pat.out.w"] = stem.out_conv.weight[:, :, 0, 0] * scale[:, None]
        p["pat.out.b"] = offset
        return p

    if stem.pattern_set == "p32" and stem.num_phases == 0:
        assert stem.out_conv is not None
        tables, projs = {}, {}
        for g, table, proj in zip(layout.groups, stem.tables, stem.proj, strict=True):
            rows = table.reshape(g.num_families, g.states_per_family, -1)
            pad = ((0, 0), (0, 144 - proj.shape[-1]))
            for i, name in enumerate(g.family_names):
                tables[name], projs[name] = rows[i], jnp.pad(proj[i], pad)
        p["pat.lut.table"] = jnp.concatenate([tables[n] for n in FAMILY_NAMES])
        p["pat.lut.proj"] = jnp.stack([projs[n] for n in FAMILY_NAMES])
        scale, offset = inference_affine(stem.out_norm, state)  # type: ignore[arg-type]
        p["pat.out.w"] = stem.out_conv.weight[:, :, 0, 0] * scale[:, None]
        p["pat.out.b"] = offset
        return p

    # Rich or phase-conditioned LUT stem (`pat.rich.*`)
    fam_names, _, _ = _set_table_meta(stem.pattern_set)
    tables, projs = {}, {}
    pad_to = RICH_MAX_LEN * stem.slot_dim  # 160
    for g, table, proj in zip(layout.groups, stem.tables, stem.proj, strict=True):
        rows = table.reshape(g.num_families, g.states_per_family, -1)
        if stem.num_phases > 0:
            # proj: (P, F, E, k*S) -> per family (P, E, pad_to)
            pad = ((0, 0), (0, 0), (0, pad_to - proj.shape[-1]))
            for i, name in enumerate(g.family_names):
                tables[name] = rows[i]
                projs[name] = jnp.pad(proj[:, i], pad)
        else:
            # proj: (F, E, k*S) -> per family (1, E, pad_to)
            pad = ((0, 0), (0, 0), (0, pad_to - proj.shape[-1]))
            for i, name in enumerate(g.family_names):
                tables[name] = rows[i]
                projs[name] = jnp.pad(proj[i][None], pad)
    p["pat.rich.table"] = jnp.concatenate([tables[n] for n in fam_names])
    # (P_eff, F, E, 160)
    p["pat.rich.proj"] = jnp.stack([projs[n] for n in fam_names], axis=1)
    scale, offset = inference_affine(stem.out_norm, state)  # type: ignore[arg-type]
    if stem.num_phases > 0:
        assert stem.phase_out_w is not None
        p["pat.rich.out.w"] = stem.phase_out_w * scale[None, :, None]
    else:
        assert stem.out_conv is not None
        p["pat.rich.out.w"] = (stem.out_conv.weight[:, :, 0, 0] * scale[:, None])[None]
    p["pat.rich.out.b"] = offset
    return p


def pattern_features(
    p: Arrays, observations: jax.Array, shape: Shape | None = None
) -> jax.Array:
    """What the pattern stem of program `p` adds to the stem's output, in float."""
    n = len(observations)
    cells = jax.vmap(_ternary_cells)(observations)
    if "pat.rich.out.w" in p:
        assert shape is not None and shape.rich_pattern_set is not None
        pset = shape.rich_pattern_set
        num_phases = shape.rich_pattern_phases
        fam_names, _, starts = _set_table_meta(pset)
        layout = pattern_layout(pset)
        if num_phases > 0:
            phi = jax.vmap(lambda obs: _phase_basis(obs, num_phases))(
                observations
            )  # (n, P)
        else:
            phi = jnp.ones((n, 1), jnp.float32)
        slots = []
        for g in layout.groups:
            for i, name in enumerate(g.family_names):
                f = fam_names.index(name)
                squares = g.squares[g.family_ids == i]
                st = jnp.sum(cells[:, squares] * g.pow3, -1)  # (n, m)
                rows = p["pat.rich.table"][starts[f] + st]  # (n, m, E)
                # proj_f: (P_eff, E, k*16) -> per-board (n, E, k*16)
                proj_f = p["pat.rich.proj"][:, f, :, : g.length * 16]
                proj_n = jnp.einsum("np,peo->neo", phi, proj_f, precision=HIGHEST)
                out = jnp.einsum("nme,neo->nmo", rows, proj_n, precision=HIGHEST)
                slots.append(out.reshape(n, -1, 16))
        grid = jnp.einsum(
            "nsd,sp->npd",
            jnp.concatenate(slots, 1),
            layout.scatter_t,
            precision=HIGHEST,
        )
        out_w = jnp.einsum("np,pcs->ncs", phi, p["pat.rich.out.w"], precision=HIGHEST)
        y = (
            jnp.einsum("nps,ncs->npc", grid, out_w, precision=HIGHEST)
            + p["pat.rich.out.b"]
        )
        return y.reshape(n, 8, 8, -1)

    planes = observations.reshape(n, 64, 2).astype(jnp.float32)
    layout = pattern_layout()
    slots = []
    for g in layout.groups:
        for i, name in enumerate(g.family_names):
            f = FAMILY_NAMES.index(name)
            squares = g.squares[g.family_ids == i]
            if "pat.lut.table" in p:
                state = jnp.sum(cells[:, squares] * g.pow3, -1)
                rows = p["pat.lut.table"][TABLE_STARTS[f] + state]
                out = jnp.dot(
                    rows,
                    p["pat.lut.proj"][f, :, : g.length * 16],
                    precision=HIGHEST,
                )
            else:
                x = planes[:, squares].reshape(n, len(squares), -1)
                h = (
                    jnp.dot(x, p[f"pat.mlp.{f}.w1"], precision=HIGHEST)
                    + p[f"pat.mlp.{f}.b1"]
                )
                out = (
                    jnp.dot(jnp.maximum(h, 0), p[f"pat.mlp.{f}.w2"], precision=HIGHEST)
                    + p[f"pat.mlp.{f}.b2"]
                )
            slots.append(out.reshape(n, -1, 16))
    grid = jnp.einsum(
        "nsd,sp->npd", jnp.concatenate(slots, 1), layout.scatter_t, precision=HIGHEST
    )
    return (
        jnp.dot(grid, p["pat.out.w"].T, precision=HIGHEST) + p["pat.out.b"]
    ).reshape(n, 8, 8, -1)


# features are (n, 8, 8, channels)
# a quantized convolution's arrays, "q.{name}.{field}" in the program
FIELDS = ("q", "scale", "bias", "inverse", "zero_point")


def float_conv(w: jax.Array, b: jax.Array, x: jax.Array) -> jax.Array:
    """A 'same' convolution of (n, 8, 8, in) features by (out, in, k, k) weights, in float32."""
    if w.shape[-1] == 1:
        return jnp.einsum("nyxi,oi->nyxo", x, w[:, :, 0, 0], precision=HIGHEST) + b
    return (
        jax.lax.conv_general_dilated(
            x,
            w,
            (1, 1),
            "SAME",
            dimension_numbers=("NHWC", "OIHW", "NHWC"),
            precision=HIGHEST,
        )
        + b
    )


def int8_conv(q: Arrays, x: jax.Array) -> jax.Array:
    """A quantized convolution of q's "q", "scale", "bias", "inverse" and "zero_point", as the
    C++ computes it: inputs scaled by "inverse" to uint8 about "zero_point", int8 weights (the
    stem's int16), its integer sums exact in float32."""
    weights = q["q"].astype(jnp.float32)
    pad = weights.shape[1] - x.shape[-1]
    if pad:
        x = jnp.pad(x, ((0, 0), (0, 0), (0, 0), (0, pad)))
    zero = q["zero_point"].astype(jnp.float32)
    u = jnp.clip(jnp.round(x * q["inverse"]) + zero, 0, 255)
    k = weights.shape[-1]
    if k == 1:
        acc = jnp.einsum("nyxi,oi->nyxo", u, weights[:, :, 0, 0], precision=HIGHEST)
    else:
        edge = k // 2
        u = jnp.pad(
            u, ((0, 0), (edge, edge), (edge, edge), (0, 0)), constant_values=zero
        )
        acc = jax.lax.conv_general_dilated(
            u,
            weights,
            (1, 1),
            "VALID",
            dimension_numbers=("NHWC", "OIHW", "NHWC"),
            precision=HIGHEST,
        )
    return acc * q["scale"] + q["bias"]


def pointwise(q: Arrays, x: jax.Array) -> jax.Array:
    """`int8_conv` of a 1x1 on (rows, cin) inputs."""
    u = jnp.clip(
        jnp.round(x * q["inverse"]) + q["zero_point"].astype(jnp.float32), 0, 255
    )
    acc = jnp.dot(u, q["q"][:, :, 0, 0].astype(jnp.float32).T, precision=HIGHEST)
    return acc * q["scale"] + q["bias"]


def weights_int(w: jax.Array, levels: int) -> tuple[jax.Array, jax.Array]:
    """(out, ...) weights as integers from -levels to levels (in float32), and each output
    channel's scale."""
    flat = jnp.abs(w.reshape(len(w), -1)).max(1)
    scale = jnp.where(flat > 0, flat / levels, 1).astype(jnp.float32)
    q = jnp.clip(
        jnp.round(w / scale.reshape(-1, *([1] * (w.ndim - 1)))), -levels, levels
    )
    return q, scale


def quantize_conv(
    w: jax.Array,
    b: jax.Array,
    low: jax.Array,
    high: jax.Array,
    alpha: jax.Array,
    rest: jax.Array,
) -> Arrays:
    """A convolution quantized for inputs from `low` to `high`, channel by channel: each input
    channel scaled by SmoothQuant's reach**alpha / weights**rest (`rest` 1 - `alpha`), one uint8
    range for the scaled inputs, and int8 weights scaled by output channel."""
    reach = jnp.maximum(jnp.maximum(-low, high), 1e-3)
    weights = jnp.maximum(jnp.abs(w).max((0, 2, 3)), 1e-6)
    channel = reach**alpha / weights**rest
    channel = channel / channel.max()
    w = w * channel[None, :, None, None]
    low_all = jnp.minimum((low / channel).min(), 0.0)
    high_all = jnp.maximum((high / channel).max(), 0.0)
    in_scale = jnp.maximum(high_all - low_all, 1e-6) / 255
    zero_point = jnp.clip(jnp.round(-low_all / in_scale), 0, 255)
    q, w_scale = weights_int(w, 127)
    scale = in_scale * w_scale
    # the zero point's share of each sum, taken back out
    sums = q.reshape(len(q), -1).sum(1)
    bias = b - scale * zero_point * sums
    return {
        "q": q,
        "scale": scale,
        "bias": bias,
        "inverse": 1 / (channel * in_scale),
        "zero_point": zero_point,
    }


def quantize_stem(w: jax.Array, b: jax.Array) -> Arrays:
    """The stem quantized: inputs 0 or 1, taken as they are, padded to 4; 16-bit weights."""
    pad = -w.shape[1] % 4
    w = jnp.pad(w, ((0, 0), (0, pad), (0, 0), (0, 0)))
    q, scale = weights_int(w, STEM_LEVELS)
    return {
        "q": q,
        "scale": scale,
        "bias": b,
        "inverse": jnp.ones(w.shape[1], jnp.float32),
        "zero_point": jnp.zeros((), jnp.float32),
    }


def sigmoid(x: jax.Array) -> jax.Array:
    return 1 / (1 + jnp.exp(-x))


def scan_inputs(p: Arrays, i: int, x: jax.Array, shape: Shape):
    """Block i's gated scan's weights, and its padded features and gates with a shift of them."""
    n = shape.scan_length
    gates = sigmoid(
        jnp.einsum("nyxc,gc->nyxg", x, p[f"b{i}.scan_gate_w"], precision=HIGHEST)
        + p[f"b{i}.scan_gate_b"]
    )
    pad = ((0, 0), (n, n), (n, n), (0, 0))
    xp = jnp.pad(x, pad)
    if shape.axis_gates > 1:
        # (n, 8, 8, A, gates) -> repeat to (n, 8, 8, A, channels)
        gates_a = gates.reshape(*gates.shape[:3], shape.axis_gates, shape.gates)
        gates_a = jnp.repeat(gates_a, shape.channels // shape.gates, axis=-1)
        gp = jnp.pad(gates_a, ((0, 0), (n, n), (n, n), (0, 0), (0, 0)))
    else:
        gates = jnp.repeat(gates, shape.channels // shape.gates, axis=-1)
        gp = jnp.pad(gates, pad)

    def shifted(a, dy, dx):
        return a[:, n + dy : n + dy + 8, n + dx : n + dx + 8]

    return p[f"b{i}.scan_w"], xp, gp, shifted


def micro_slot_features(p: Arrays, i: int, x: jax.Array) -> jax.Array:
    """Block i's MicroSlotAttention side-branch delta, (n, 8, 8, 16), in float32."""
    b = f"b{i}.ms"
    n = x.shape[0]
    x_s = x[..., -16:].reshape(n, 64, 16)
    qk = jnp.dot(x_s, p[f"{b}.qk.w"].T, precision=HIGHEST) + p[f"{b}.qk.b"]
    qk = _l2_norm(qk.reshape(n, 64, 2, 8).transpose(0, 2, 1, 3))  # (n, 2, 64, 8)
    v = jnp.dot(x_s, p[f"{b}.v.w"].T, precision=HIGHEST) + p[f"{b}.v.b"]
    v = v.reshape(n, 64, 2, 8).transpose(0, 2, 1, 3)  # (n, 2, 64, 8)

    logits_r = jnp.einsum("hmd,nhqd->nhmq", p[f"{b}.slot_q"], qk, precision=HIGHEST)
    slots = jnp.einsum(
        "nhmq,nhqv->nhmv", jax.nn.softmax(logits_r, axis=-1), v, precision=HIGHEST
    )
    slots_flat = slots.transpose(0, 2, 1, 3).reshape(n, 8, 16)

    mix = jnp.dot(slots_flat, p[f"{b}.mix_qkv.w"].T, precision=HIGHEST)
    sq = _l2_norm(mix[..., :16].reshape(n, 8, 2, 8).transpose(0, 2, 1, 3))
    sk = _l2_norm(mix[..., 16:32].reshape(n, 8, 2, 8).transpose(0, 2, 1, 3))
    sv = mix[..., 32:].reshape(n, 8, 2, 8).transpose(0, 2, 1, 3)
    logits_m = p[f"{b}.scale_m"][None, :, None, None] * jnp.einsum(
        "bhmd,bhnd->bhmn", sq, sk, precision=HIGHEST
    )
    delta = (
        jnp.einsum(
            "bhmn,bhnv->bhmv", jax.nn.softmax(logits_m, axis=-1), sv, precision=HIGHEST
        )
        .transpose(0, 2, 1, 3)
        .reshape(n, 8, 16)
    )
    slots_flat = slots_flat + delta

    wr = jnp.dot(slots_flat, p[f"{b}.write_kv.w"].T, precision=HIGHEST)
    kw = _l2_norm(wr[..., :16].reshape(n, 8, 2, 8).transpose(0, 2, 1, 3))
    vw = wr[..., 16:].reshape(n, 8, 2, 8).transpose(0, 2, 1, 3)
    logits_w = p[f"{b}.scale_w"][None, :, None, None] * jnp.einsum(
        "nhpd,nhmd->nhpm", qk, kw, precision=HIGHEST
    )
    y = (
        jnp.einsum(
            "nhpm,nhmv->nhpv", jax.nn.softmax(logits_w, axis=-1), vw, precision=HIGHEST
        )
        .transpose(0, 2, 1, 3)
        .reshape(n, 64, 16)
    )
    out = jnp.dot(y, p[f"{b}.out.w"].T, precision=HIGHEST) + p[f"{b}.out.b"]
    return out.reshape(n, 8, 8, 16)


def gated_scan(p: Arrays, i: int, x: jax.Array, shape: Shape) -> jax.Array:
    """Block i's gated scan, its bias added: each direction's taps along the ray, each gated by
    the product of the gates of the squares it passes."""
    w, xp, gp, shifted = scan_inputs(p, i, x, shape)
    n = shape.scan_length
    axis_of_dir = AXIS2_OF_DIR if shape.axis_gates == 2 else AXIS_OF_DIR
    out = p[f"b{i}.dw_bias"] + w[:, 0] * x
    for d, (dy, dx) in enumerate(SCAN_DIRECTIONS):
        gp_d = gp[:, :, :, axis_of_dir[d], :] if shape.axis_gates > 1 else gp
        through = None
        for k in range(1, n + 1):
            tap = w[:, 1 + d * n + k - 1]
            if through is not None:
                tap = tap * through
            out = out + tap * shifted(xp, k * dy, k * dx)
            gate = shifted(gp_d, k * dy, k * dx)
            through = gate if through is None else through * gate
    if shape.micro_slot_blocks and shape.micro_slot_blocks[i]:
        out = out.at[..., -16:].add(micro_slot_features(p, i, x))
    return out


def scan_partials(
    p: Arrays, i: int, x: jax.Array, shape: Shape
) -> tuple[jax.Array, jax.Array]:
    """Block i's gated scan summed as the fast path's int16 scan sums it, each direction from its
    far end inward (`scan_dir_i16`'s order), its bias added; and (channels) the largest magnitude
    of any of those partial sums, the bias left out (`scan_absmax`). The sums are `gated_scan`'s
    in another order, computed once for both: a 9x64's export on 4000 positions took 0.36 s on
    an RTX 5080 scanning again, 0.13 s so."""
    w, xp, gp, shifted = scan_inputs(p, i, x, shape)
    n = shape.scan_length

    def most(a):
        return jnp.abs(a).max(axis=(0, 1, 2))

    axis_of_dir = AXIS2_OF_DIR if shape.axis_gates == 2 else AXIS_OF_DIR
    total = w[:, 0] * x
    largest = most(total)
    for d, (dy, dx) in enumerate(SCAN_DIRECTIONS):
        gp_d = gp[:, :, :, axis_of_dir[d], :] if shape.axis_gates > 1 else gp
        s = jnp.zeros_like(x)
        for k in range(n, 0, -1):
            s = shifted(gp_d, k * dy, k * dx) * s + w[:, 1 + d * n + k - 1] * shifted(
                xp, k * dy, k * dx
            )
            largest = jnp.maximum(largest, most(s))
        total = total + s
        largest = jnp.maximum(largest, most(total))
    if shape.micro_slot_blocks and shape.micro_slot_blocks[i]:
        total = total.at[..., -16:].add(micro_slot_features(p, i, x))
        largest = jnp.maximum(largest, most(total))
    return p[f"b{i}.dw_bias"] + total, largest


def board_pool(x: jax.Array) -> jax.Array:
    return jnp.concatenate([x.mean((1, 2)), x.max((1, 2))], -1)


def dense(p: Arrays, name: str, x: jax.Array) -> jax.Array:
    return jnp.dot(x, p[f"{name}.w"].T, precision=HIGHEST) + p[f"{name}.b"]


def forward(
    p: Arrays, observations: jax.Array, shape: Shape, conv, record, scan=None
) -> None:
    """The network of program `p` on (n, 8, 8, 2) observations: `conv(name, x)` computes each
    convolution, stem, "{i}.expand", "{i}.project" and head, of its input, and `scan(i, x)` block
    i's gated scan (by default `gated_scan`); `record(name, x)` sees the trunk before each block
    ("trunk.{i}") and before the final norm ("trunk.final"), the (n, 65) policy logits
    ("logits"), the value head's outputs ("value", before tanh or win/draw/loss's softmax) and
    the score head's ("score")."""
    x = conv("stem", observations.astype(jnp.float32))
    if shape.parity:
        odd = (jnp.count_nonzero(observations, axis=(1, 2, 3)) & 1).astype(jnp.float32)
        x = x + (2.0 * odd - 1.0)[:, None, None, None] * p["parity_bias"]
    if shape.orbit:
        x = x + p["orbit_bias"][BOARD_ORBITS].reshape(8, 8, -1)
    if "pat.out.w" in p or "pat.rich.out.w" in p:
        x = x + pattern_features(p, observations, shape)
    for i in range(shape.blocks):
        record(f"trunk.{i}", x)
        y = gated_scan(p, i, x, shape) if scan is None else scan(i, x)
        h = conv(f"{i}.expand", y)
        pooled = board_pool(y[..., -shape.pool_channels :])
        if shape.glu:
            mid = shape.hidden
            u, v = h[..., :mid], h[..., mid:]
            if shape.film:
                film = 1 + jnp.tanh(dense(p, f"b{i}.pool_gamma", pooled))
                u = u * film[:, None, None, :]
            u = u + dense(p, f"b{i}.pool", pooled)[:, None, None, :]
            act = jnp.maximum(u, 0) * v
        else:
            if shape.film:
                film = 1 + jnp.tanh(dense(p, f"b{i}.pool_gamma", pooled))
                h = h * film[:, None, None, :]
            h = h + dense(p, f"b{i}.pool", pooled)[:, None, None, :]
            act = jnp.maximum(h, 0)
        x = x + conv(f"{i}.project", act)
    record("trunk.final", x)
    x = jnp.maximum(x * p["final_norm.a"] + p["final_norm.c"], 0)
    h = shape.head_channels
    heads = conv("head", x)
    pooled = board_pool(jnp.maximum(heads[..., h : 2 * h], 0))
    policy = heads[..., :h] + dense(p, "pool_linear", pooled)[:, None, None, :]
    squares = jnp.einsum(
        "nyxc,c->nyx", jnp.maximum(policy, 0), p["square_w"], precision=HIGHEST
    )
    record(
        "logits",
        jnp.concatenate(
            [squares.reshape(len(x), 64), dense(p, "pass_linear", pooled)], -1
        ),
    )
    val_act = jnp.maximum(heads[..., 2 * h :], 0)
    value = board_pool(val_act)
    if shape.value_attn_queries > 0:
        v_flat = val_act.reshape(len(x), 64, h)
        k_norm = v_flat * jax.lax.rsqrt(
            jnp.sum(jnp.square(v_flat), axis=-1, keepdims=True) + 1e-6
        )
        attn_logits = jnp.einsum(
            "qd,nsd->nqs", p["value_attn.q"], k_norm, precision=HIGHEST
        )
        attn_w = jax.nn.softmax(attn_logits, axis=-1)
        attn_out = jnp.einsum("nqs,nsd->nqd", attn_w, v_flat, precision=HIGHEST)
        value = jnp.concatenate([value, attn_out.reshape(len(x), -1)], -1)
    hidden_pre = dense(p, "value_hidden", value)
    if shape.value_phase > 0:
        phi = jax.vmap(lambda obs: board_phase_basis(obs, shape.value_phase))(
            observations
        )
        p_gamma = jnp.einsum(
            "hp,np->nh", p["value_phase.gamma"], phi, precision=HIGHEST
        )
        p_bias = jnp.einsum("hp,np->nh", p["value_phase.bias"], phi, precision=HIGHEST)
        hidden_pre = hidden_pre * (1.0 + jnp.tanh(p_gamma)) + p_bias
    hidden = jnp.maximum(hidden_pre, 0)
    record("value", dense(p, "value_out", hidden))
    if shape.score:
        record("score", dense(p, "score_out", hidden))


def float_weights(name: str) -> str:
    """A convolution's float weights' prefix in the program: stem, b{i}.expand, ..., head."""
    return name if name in ("stem", "head") else f"b{name}"


def searched_names(shape: Shape) -> list[str]:
    return [
        f"{i}.{part}" for i in range(shape.blocks) for part in ("expand", "project")
    ]


def export_arrays(
    network: AZResnet,
    state: eqx.nn.State,
    observations: jax.Array,
    choices: jax.Array,
    search: jax.Array,
    shape: Shape,
) -> tuple[Arrays, jax.Array]:
    """`network` quantized and its biases corrected on (n, 8, 8, 2) observations, the program's
    arrays as the .npz holds them (in float32, the integers too) but for those of its architecture
    alone, and each ConvNeXt 1x1's alpha and clip, (layers,) indices into the search's grid:
    searched with `search`, else `choices`."""
    p = extract(network, state, shape)
    names = searched_names(shape)

    # the float network: each convolution's input's range, its output's mean, and the search's
    # samples; the value's and score's means
    ranges: dict[str, tuple[jax.Array, jax.Array]] = {}
    means: dict[str, jax.Array] = {}
    samples: dict[str, jax.Array] = {}

    def calibrate(name, x):
        ranges[name] = (x.min((0, 1, 2)), x.max((0, 1, 2)))
        if name in names:
            samples[name] = x[:SEARCH_POSITIONS].reshape(-1, x.shape[-1])
        prefix = float_weights(name)
        out = float_conv(p[f"{prefix}.w"], p[f"{prefix}.b"], x)
        means[name] = out.mean((0, 1, 2))
        return out

    def record_float(name, x):
        if name in ("value", "score"):
            means[name] = x.mean(0)

    forward(p, observations, shape, calibrate, record_float)

    def layer(name: str):
        prefix = float_weights(name)
        return p[f"{prefix}.w"], p[f"{prefix}.b"], *ranges[name]

    alphas, rests, clips = (jnp.asarray(g) for g in (GRID_ALPHA, GRID_REST, GRID_CLIP))

    def searched() -> jax.Array:
        best = []
        for name in names:
            w, b, low, high = layer(name)
            x = samples[name]
            want = jnp.dot(x, w[:, :, 0, 0].T, precision=HIGHEST) + b

            def error(setting, w=w, b=b, low=low, high=high, x=x, want=want):
                alpha, rest, clip = setting
                q = quantize_conv(w, b, low * clip, high * clip, alpha, rest)
                return jnp.square(pointwise(q, x) - want).mean()

            errors = jax.lax.map(error, (alphas, rests, clips), batch_size=len(CLIPS))
            best.append(jnp.argmin(errors))
        return jnp.stack(best).astype(jnp.int32)

    chosen = jax.lax.cond(search, searched, lambda: choices)
    quantized: dict[str, Arrays] = {"stem": quantize_stem(p["stem.w"], p["stem.b"])}
    for j, name in enumerate(names):
        w, b, low, high = layer(name)
        clip = clips[chosen[j]]
        quantized[name] = quantize_conv(
            w, b, low * clip, high * clip, alphas[chosen[j]], rests[chosen[j]]
        )
    w, b, low, high = layer("head")
    quantized["head"] = quantize_conv(
        w, b, low, high, jnp.float32(ALPHA), jnp.float32(1 - ALPHA)
    )

    # the quantized network, each convolution's bias corrected in turn by its outputs' mean shift
    corrected: dict[str, Arrays] = {}
    shifts: dict[str, jax.Array] = {}
    x_absmax = [jnp.zeros(shape.channels)] * (shape.blocks + 1)
    scan_absmax = [jnp.zeros(shape.channels)] * shape.blocks
    positive: list[jax.Array] = [jnp.zeros(shape.hidden)] * shape.blocks

    def conv(name, x):
        q = quantized[name]
        if name.endswith(".project"):
            positive[int(name.split(".")[0])] = (x != 0).sum((0, 1, 2))
        out = int8_conv(q, x)
        delta = out.mean((0, 1, 2)) - means[name]
        corrected[name] = {**q, "bias": q["bias"] - delta}
        return out - delta

    def record(name, x):
        if name in ("value", "score"):
            shifts[name] = x.mean(0) - means[name]
        elif name == "trunk.final":
            x_absmax[-1] = jnp.abs(x).max((0, 1, 2))
        elif name.startswith("trunk."):
            i = int(name.split(".")[1])
            x_absmax[i] = jnp.abs(x).max((0, 1, 2))

    def scan(i, x):
        y, scan_absmax[i] = scan_partials(p, i, x, shape)
        return y

    forward(p, observations, shape, conv, record, scan)
    p["value_out.b"] = p["value_out.b"] - shifts["value"]
    if shape.score:
        p["score_out.b"] = p["score_out.b"] - shifts["score"]
    p["x_absmax"] = jnp.stack(x_absmax)
    p["scan_absmax"] = jnp.stack(scan_absmax)

    # each block's hidden channels by how often they're non-zero, least first (a lossless
    # permutation, for the sparse project kernel's groups of 4)
    for i in range(shape.blocks):
        order = jnp.argsort(positive[i], stable=True)
        exp_order = (
            jnp.concatenate([order, order + shape.hidden]) if shape.glu else order
        )
        b = f"b{i}"
        p[f"{b}.expand.w"] = p[f"{b}.expand.w"][exp_order]
        p[f"{b}.expand.b"] = p[f"{b}.expand.b"][exp_order]
        for part in ["pool"] + (["pool_gamma"] if shape.film else []):
            p[f"{b}.{part}.w"] = p[f"{b}.{part}.w"][order]
            p[f"{b}.{part}.b"] = p[f"{b}.{part}.b"][order]
        p[f"{b}.project.w"] = p[f"{b}.project.w"][:, order]
        expand, project = corrected[f"{i}.expand"], corrected[f"{i}.project"]
        for field in ("q", "scale", "bias"):
            expand[field] = expand[field][exp_order]
        project["q"] = project["q"][:, order]
        project["inverse"] = project["inverse"][order]
    for name, q in corrected.items():
        for field, value in q.items():
            p[f"q.{name}.{field}"] = value
    return p, chosen


def to_npz(p: dict[str, np.ndarray], shape: Shape) -> dict[str, np.ndarray]:
    """The program's arrays from the device, `export_arrays`', as the .npz holds them, in its
    order and the dtypes weights.h reads."""
    f32 = lambda name: np.asarray(p[name], np.float32)
    norm = lambda kind: np.array([kind, NORM_EPS], np.float64)
    out: dict[str, np.ndarray] = {
        "meta": np.array([shape.channels, 1, shape.head_channels, shape.blocks]),
        "square_w": f32("square_w"),
    }
    for name in ("parity_bias", "orbit_bias"):
        if name in p:
            out[name] = f32(name)
    for name in p:
        if name.startswith("pat."):
            out[name] = f32(name)
    if "pat.lut.table" in out:
        # in 16 bits, a step for each family's each value
        table = out["pat.lut.table"]
        families = [table[a:b] for a, b in itertools.pairwise(TABLE_STARTS)]
        largest = np.stack([np.abs(t).max(0) for t in families])
        steps = np.where(largest > 0, largest / 32767, 1).astype(np.float32)
        steps_of_rows = np.repeat(steps, TABLE_ROWS, axis=0)
        out["pat.lut.table"] = np.rint(table / steps_of_rows).astype(np.int16)
        out["pat.lut.scale"] = steps
    if "pat.rich.table" in out:
        assert shape.rich_pattern_set is not None
        _, rows, starts = _set_table_meta(shape.rich_pattern_set)
        table = out["pat.rich.table"]
        families = [table[a:b] for a, b in itertools.pairwise(starts)]
        largest = np.stack([np.abs(t).max(0) for t in families])
        steps = np.where(largest > 0, largest / 32767, 1).astype(np.float32)
        steps_of_rows = np.repeat(steps, rows, axis=0)
        out["pat.rich.table"] = np.rint(table / steps_of_rows).astype(np.int16)
        out["pat.rich.scale"] = steps
        out["pat.rich.set_id"] = np.array(RICH_SET_IDS[shape.rich_pattern_set])
        out["pat.rich.num_phases"] = np.array(shape.rich_pattern_phases)
    if shape.value_attn_queries > 0:
        out["value_attn.q"] = f32("value_attn.q")
    if shape.value_phase > 0:
        out["value_phase.gamma"] = f32("value_phase.gamma")
        out["value_phase.bias"] = f32("value_phase.bias")
    out["x_absmax"], out["scan_absmax"] = f32("x_absmax"), f32("scan_absmax")
    if shape.value_outputs == 3:
        out["draw_value"] = np.array(shape.draw_value, np.float32)
    if shape.score:
        assert shape.score_bins is not None
        out["score_bins"] = np.array(shape.score_bins, np.float32)
    out["stem.w"], out["stem.b"] = f32("stem.w"), f32("stem.b")
    out["stem_norm.norm"] = norm(NORM_NONE)
    out["final_norm.norm"] = norm(NORM_AFFINE)
    out["final_norm.a"], out["final_norm.c"] = f32("final_norm.a"), f32("final_norm.c")
    out["head.w"], out["head.b"] = f32("head.w"), f32("head.b")
    for name in ("policy_norm", "pool_norm", "value_norm"):
        out[f"{name}.norm"] = norm(NORM_NONE)
    linears = ["pool_linear", "pass_linear", "value_hidden", "value_out"]
    for name in linears + (["score_out"] if shape.score else []):
        out[f"{name}.w"], out[f"{name}.b"] = f32(f"{name}.w"), f32(f"{name}.b")
    for i in range(shape.blocks):
        b = f"b{i}"
        out[f"{b}.pool_channels"] = np.array(shape.pool_channels)
        out[f"{b}.taps"] = np.zeros((0, 2), np.int32)
        out[f"{b}.dw"] = np.zeros((shape.channels, 0), np.float32)
        out[f"{b}.dw_bias"] = f32(f"{b}.dw_bias")
        out[f"{b}.scan_length"] = np.array(shape.scan_length)
        if shape.axis_gates > 1:
            out[f"{b}.scan_axis_gates"] = np.array(shape.axis_gates)
        if shape.glu:
            out[f"{b}.mlp_glu"] = np.array(1)
        for name in ("scan_w", "scan_gate_w", "scan_gate_b"):
            out[f"{b}.{name}"] = f32(f"{b}.{name}")
        if shape.micro_slot_blocks and shape.micro_slot_blocks[i]:
            for ms_name in (
                "qk.w",
                "qk.b",
                "v.w",
                "v.b",
                "slot_q",
                "mix_qkv.w",
                "write_kv.w",
                "scale_m",
                "scale_w",
                "out.w",
                "out.b",
            ):
                out[f"{b}.ms.{ms_name}"] = f32(f"{b}.ms.{ms_name}")
        parts = ["expand", "project", "pool"] + (["pool_gamma"] if shape.film else [])
        for part in parts:
            out[f"{b}.{part}.w"], out[f"{b}.{part}.b"] = (
                f32(f"{b}.{part}.w"),
                f32(f"{b}.{part}.b"),
            )
    names = ["stem"] + searched_names(shape) + ["head"]
    for name in names:
        q = f"q.{name}"
        out[f"{q}.q"] = np.asarray(p[f"{q}.q"]).astype(
            np.int16 if name == "stem" else np.int8
        )
        for field in ("scale", "bias", "inverse"):
            out[f"{q}.{field}"] = f32(f"{q}.{field}")
        out[f"{q}.zero_point"] = np.array(int(p[f"{q}.zero_point"]))
    return out


def npz_bytes(arrays: dict[str, np.ndarray]) -> bytes:
    """`arrays` as an uncompressed .npz, as `weights.h`'s `read_npz` reads (`np.savez`'s)."""
    buffer = io.BytesIO()
    np.savez(buffer, allow_pickle=False, **arrays)
    return buffer.getvalue()


class NativeExporter:
    """Exports a donnager network's -native.npz from its parameters, again and again as training
    updates them, compiled once for its architecture and calibration size.

    Each ConvNeXt 1x1's alpha and clip (those of the least squared error on the calibration's
    squares) are searched on the first export and every `search_every`th after, and the others
    reuse the last search's (1 searches every time). The search is a branch of the one compiled
    function, so it costs no compilation either way.
    """

    def __init__(self, network: AZResnet, search_every: int = 10):
        """`network`: any network of the architecture, its weights unused (e.g. the trainer's,
        or `game.make_network(spec)[0]`)."""
        self.shape = architecture(network)
        self.static = eqx.filter(network, eqx.is_inexact_array, inverse=True)
        self.search_every = search_every
        self.exports = 0
        self.traces = 0
        # the last search's alpha and clip of each ConvNeXt 1x1, indices into the grid
        self.choices: np.ndarray | None = None
        self._export = jax.jit(self._arrays)

    def _arrays(self, params, state, observations, choices, search):
        self.traces += 1  # at trace time only
        network = eqx.combine(params, self.static)
        return export_arrays(network, state, observations, choices, search, self.shape)

    def arrays(
        self, params, nn_state, observations, search: bool | None = None
    ) -> dict[str, np.ndarray]:
        """The .npz's arrays (see `export_bytes`)."""
        if search is None:
            search = self.choices is None or self.exports % self.search_every == 0
        if not search and self.choices is None:
            raise ValueError("no search to reuse: the first export searches")
        layers = 2 * self.shape.blocks
        choices = np.zeros(layers, np.int32) if self.choices is None else self.choices
        p, chosen = self._export(
            params,
            nn_state,
            jnp.asarray(observations, jnp.bool_),
            choices,
            np.bool_(search),
        )
        p, chosen = jax.device_get((p, chosen))
        self.choices = np.asarray(chosen, np.int32)
        self.exports += 1
        return to_npz(p, self.shape)

    def export_bytes(
        self, params, nn_state, observations, search: bool | None = None
    ) -> bytes:
        """The -native.npz of the network of `params` (its inexact arrays, the trainer's) and
        `nn_state` (BatchNorm's), as uncompressed .npz bytes, calibrated on `observations`,
        (n, 8, 8, 2) boards as the network takes them (e.g. bool, from the replay buffer), best
        positions the network's own searches see. `search` forces the alpha and clip search on
        or off (off needs one before)."""
        return npz_bytes(self.arrays(params, nn_state, observations, search))

    def save_native(self, path: Path, params, nn_state, observations, **kwargs) -> None:
        """`export_bytes` to `path`, atomically."""
        write_atomic(
            Path(path), self.export_bytes(params, nn_state, observations, **kwargs)
        )

    def choice_values(self) -> list[tuple[float, float]]:
        """The last search's (alpha, clip) of each ConvNeXt 1x1, in order (expand, project of
        block 0, ...)."""
        assert self.choices is not None
        return [(float(GRID_ALPHA[c]), float(GRID_CLIP[c])) for c in self.choices]


def write_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f"{path.name}.{os.getpid()}.partial")
    partial.write_bytes(data)
    partial.replace(path)


def save_native(
    path: Path, network: AZResnet, state: eqx.nn.State, observations
) -> None:
    """`network`'s -native.npz at `path`, calibrated on (n, 8, 8, 2) `observations`."""
    exporter = NativeExporter(network)
    params = eqx.filter(network, eqx.is_inexact_array)
    exporter.save_native(path, params, state, observations)


def file_shape(arrays: Mapping[str, np.ndarray]) -> Shape:
    """The `Shape` of a -native.npz's network (its scans' taps already in `SCAN_DIRECTIONS`'
    order)."""
    channels, _, head_channels, blocks = (int(m) for m in arrays["meta"])
    raw_axis_flag = int(arrays["b0.scan_axis_gates"]) if "b0.scan_axis_gates" in arrays else 0
    if raw_axis_flag == 0:
        axis_gates = 1
    elif raw_axis_flag in (1, 4):
        axis_gates = 4
    elif raw_axis_flag == 2:
        axis_gates = 2
    else:
        raise ValueError(f"unsupported b0.scan_axis_gates={raw_axis_flag}")
    glu = "b0.mlp_glu" in arrays and int(arrays["b0.mlp_glu"]) != 0
    raw_gates = arrays["b0.scan_gate_w"].shape[0]
    rich_set = (
        RICH_SET_BY_ID[int(arrays["pat.rich.set_id"])]
        if "pat.rich.set_id" in arrays
        else None
    )
    rich_phases = (
        int(arrays["pat.rich.num_phases"]) if "pat.rich.num_phases" in arrays else 0
    )
    return Shape(
        channels=channels,
        head_channels=head_channels,
        blocks=blocks,
        hidden=arrays["b0.project.w"].shape[1],
        pool_channels=int(arrays["b0.pool_channels"]),
        film="b0.pool_gamma.w" in arrays,
        scan_length=int(arrays["b0.scan_length"]),
        gates=raw_gates // axis_gates,
        scan_order=tuple(range(len(SCAN_DIRECTIONS))),
        parity="parity_bias" in arrays,
        orbit="orbit_bias" in arrays,
        value_outputs=arrays["value_out.w"].shape[0],
        score="score_out.w" in arrays,
        draw_value=float(arrays["draw_value"]) if "draw_value" in arrays else 0.0,
        score_bins=tuple(arrays["score_bins"]) if "score_bins" in arrays else None,
        micro_slot_blocks=tuple(f"b{i}.ms.out.w" in arrays for i in range(blocks)),
        axis_gates=axis_gates,
        glu=glu,
        value_attn_queries=(
            arrays["value_attn.q"].shape[0] if "value_attn.q" in arrays else 0
        ),
        value_phase=(
            arrays["value_phase.gamma"].shape[1] if "value_phase.gamma" in arrays else 0
        ),
        rich_pattern_set=rich_set,
        rich_pattern_phases=rich_phases,
    )


def native_outputs(
    arrays: Mapping[str, np.ndarray], observations, quantized: bool = True
) -> dict[str, jax.Array]:
    """The network of a -native.npz's arrays (e.g. `np.load`'s) on (n, 8, 8, 2) observations, as
    weights.h computes it, its gated scans in float; or with `quantized` False, the float network
    its float arrays hold (its value's and score's last biases as corrected). By name: "logits",
    (n, 65) the policy's; "value", (n, outputs) the value head's outputs (see `forward`), and
    "values", (n) what a search reads of them (tanh, or p_win - p_loss + draw_value * p_draw);
    and "score", the score head's, with one."""
    shape = file_shape(arrays)
    p = {name: jnp.asarray(a, jnp.float32) for name, a in arrays.items()}
    if "pat.lut.scale" in p:
        steps = jnp.repeat(p["pat.lut.scale"], np.array(TABLE_ROWS), axis=0)
        p["pat.lut.table"] = p["pat.lut.table"] * steps
    if "pat.rich.scale" in p:
        assert shape.rich_pattern_set is not None
        _, rows, _ = _set_table_meta(shape.rich_pattern_set)
        steps = jnp.repeat(p["pat.rich.scale"], np.array(rows), axis=0)
        p["pat.rich.table"] = p["pat.rich.table"] * steps

    def conv(name, x):
        if quantized:
            return int8_conv({f: p[f"q.{name}.{f}"] for f in FIELDS}, x)
        prefix = float_weights(name)
        return float_conv(p[f"{prefix}.w"], p[f"{prefix}.b"], x)

    out: dict[str, jax.Array] = {}

    def record(name, x):
        if name in ("logits", "value", "score"):
            out[name] = x

    forward(p, jnp.asarray(observations, jnp.float32), shape, conv, record)
    value = out["value"]
    out["values"] = (
        jnp.tanh(value[:, 0])
        if shape.value_outputs == 1
        else wdl_value(value, shape.draw_value)
    )
    return out


def observations_from(positions: np.ndarray) -> np.ndarray:
    """(n, 8, 8, 2) bool boards from calibration positions, those or (n, 2, 8, 8) (fidelity.py's
    leaves)."""
    if positions.shape[1:] == (2, 8, 8):
        positions = np.moveaxis(positions, 1, -1)
    if positions.shape[1:] != (8, 8, 2):
        raise ValueError(
            f"positions are (n, 8, 8, 2) or (n, 2, 8, 8), not {positions.shape}"
        )
    return positions > 0.5


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--spec", required=True, help="the checkpoint's network spec")
    parser.add_argument(
        "--positions", type=Path, required=True, help="calibration .npy"
    )
    parser.add_argument("--calibration", type=int, default=4000)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    from game import load_checkpoint

    network, (params, state) = load_checkpoint(
        str(args.checkpoint.expanduser()), args.spec
    )
    assert isinstance(network, AZResnet)
    observations = observations_from(np.load(args.positions)[: args.calibration])
    exporter = NativeExporter(network)
    exporter.save_native(args.out, params, state, observations)
    print(args.out, flush=True)


if __name__ == "__main__":
    main()
