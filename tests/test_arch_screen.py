"""Tests for the shipped pre-12x128 architecture upgrades:
1. ReLU-GLU ConvNeXt MLP (`mlp=relu_glu`)
2. Strictly D4-equivariant 2-axis GatedScan (`scan_axis_gates=2`)
3. Attention-pooled + phase-conditioned Value/Margin Head (`value_attn_queries=4,value_phase=6`)
"""

import io
import sys
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from core.memory.replay_memory import BaseExperience
from core.networks.azresnet import (
    OTHER,
    AZResnet,
    PooledHeads,
    PreActConvNeXt,
    board_phase_basis,
    dead_expand_count,
    glu_hidden_dim,
    norm_maker,
    revive_dead_expand_channels,
    weight_roles,
)
from core.networks.utils import BATCH_AXIS, apply_nn, apply_nn_with_outputs
from core.training.loss_fns import az_default_loss_fn

sys.path.insert(0, str(Path(__file__).parent.parent / "examples" / "othello"))

from export_native import NativeExporter, native_outputs
from game import env, make_network, make_optimizer
from gated_scan import AXIS2_OF_DIR, DIRECTIONS, GatedScan
from patterns import PatternStemLUT

COMMON_OPTS = (
    "pool_every=1,heads=pooled,pool_channels=16,layout=pre,"
    "block=convnext,expand=2,scan=rays,parity=true,pool_film=true,orbit_bias=true,"
    "value_pool_norm=true,value_pool_norm_eps=1e-3,value_head=wdl,score_head=margin,"
    "pat_stem=p32_lut"
)
BASE_3X64 = f"resnet:3x64,{COMMON_OPTS}"
BASE_2X128 = f"resnet:2x128,{COMMON_OPTS}"

SHIPPED_SPECS = [
    ("glu_3x64", f"{BASE_3X64},mlp=relu_glu"),
    ("axis2_3x64", f"{BASE_3X64},scan_axis_gates=2"),
    ("val_attn_phase_3x64", f"{BASE_3X64},value_attn_queries=4,value_phase=6"),
    (
        "stack_3x64",
        f"{BASE_3X64},mlp=relu_glu,scan_axis_gates=2,value_attn_queries=4,value_phase=6",
    ),
    (
        "speed_matched_3x64",
        (
            f"{BASE_3X64},mlp=relu_glu,mlp_hidden=64,scan_gates=4,scan_axis_gates=2,"
            "value_attn_queries=4,value_phase=6"
        ),
    ),
    (
        "stack_2x128",
        f"{BASE_2X128},mlp=relu_glu,scan_axis_gates=2,value_attn_queries=4,value_phase=6",
    ),
    (
        "speed_matched_2x128",
        (
            f"{BASE_2X128},mlp=relu_glu,mlp_hidden=128,scan_gates=4,scan_axis_gates=2,"
            "value_attn_queries=4,value_phase=6"
        ),
    ),
]


def random_boards(seed: int = 0, batch: int = 16) -> jax.Array:
    rng = np.random.default_rng(seed)
    boards = np.zeros((batch, 8, 8, 2), dtype=bool)
    for i in range(batch):
        fill = rng.uniform(0.1, 0.9)
        mask = rng.random((8, 8)) < fill
        who = rng.random((8, 8)) < 0.5
        boards[i, :, :, 0] = mask & who
        boards[i, :, :, 1] = mask & ~who
    return jnp.asarray(boards, dtype=bool)


def apply_symmetry(boards: jax.Array, quarter_turns: int, transpose: bool) -> jax.Array:
    x = jnp.swapaxes(boards, -3, -2) if transpose else boards
    return jnp.rot90(x, quarter_turns, axes=(-3, -2))


def _unrolled_axis2_scan(scan: GatedScan, x, state, dtype):
    channels, height, width = x.shape
    g_all, state = scan.gates(x, state, dtype)  # (2 * g, H, W)
    g_per = scan.gates_per_axis
    n = scan.length
    pad = ((0, 0), (n, n), (n, n))
    xf = x.astype(jnp.float32)
    xp = jnp.pad(xf, pad)

    def shifted(a, dy, dx):
        return a[:, n + dy : n + dy + height, n + dx : n + dx + width]

    y = scan.weight[:, 0, None, None] * xf
    for d, (dy, dx) in enumerate(scan.steps):
        axis = AXIS2_OF_DIR[d]
        g_axis = jnp.repeat(
            g_all[axis * g_per : (axis + 1) * g_per], channels // g_per, axis=0
        )
        gp = jnp.pad(g_axis, pad)
        through = jnp.ones_like(xf)
        for k in range(1, n + 1):
            tap = scan.weight[:, 1 + d * n + k - 1, None, None]
            y = y + tap * through * shifted(xp, k * dy, k * dx)
            if k < n:
                through = through * shifted(gp, k * dy, k * dx)
    return y, state


@pytest.mark.parametrize("kernel_mode", ["xla", "interpret"])
def test_axis2_gated_scan_matches_unrolled_and_grads(monkeypatch, kernel_mode):
    import gated_scan as gs_mod

    monkeypatch.setattr(gs_mod, "KERNEL", kernel_mode)
    rng = np.random.default_rng(3)
    scan, state = eqx.nn.make_with_state(GatedScan)(
        8,
        DIRECTIONS,
        4,
        2,
        axis_gates=2,
        key=jax.random.PRNGKey(0),
        make_norm=norm_maker(),
        stats=(1.0, 1.0),
    )
    assert scan.gate_conv.out_channels == 4  # 2 axes * 2 gates
    params, static = eqx.partition(scan, eqx.is_inexact_array)
    x = jnp.asarray(rng.normal(size=(3, 8, 8, 8)), jnp.float32)
    cotangent = jnp.asarray(rng.normal(size=x.shape), jnp.float32)

    def run_fn(call):
        def batched(p, x_in):
            m = eqx.combine(p, static)
            fresh = jax.tree.map(lambda a: a, state)
            return jax.vmap(
                lambda xi: call(m, xi, fresh, jnp.dtype(jnp.float32))[0],
                axis_name=BATCH_AXIS,
            )(x_in)

        y, pull = jax.vjp(batched, params, x)
        return y, pull(cotangent)

    actual_y, actual_g = run_fn(GatedScan.__call__)
    expected_y, expected_g = run_fn(_unrolled_axis2_scan)
    np.testing.assert_allclose(actual_y, expected_y, rtol=1e-4, atol=1e-4)
    for a, b in zip(
        jax.tree.leaves(actual_g), jax.tree.leaves(expected_g), strict=True
    ):
        np.testing.assert_allclose(a, b, rtol=1e-4, atol=1e-4)


def test_axis2_scan_strict_d4_equivariance() -> None:
    """2-axis (ortho/diag) GatedScan is strictly D4-equivariant when radial weights are symmetric."""
    scan, state = eqx.nn.make_with_state(GatedScan)(
        16,
        DIRECTIONS,
        7,
        4,
        axis_gates=2,
        key=jax.random.PRNGKey(42),
        make_norm=norm_maker("batch", 8, 0.9),
        stats=(0.0, 1.0),
    )
    w = np.asarray(scan.weight, dtype=np.float32).copy()
    ortho_w = w[:, 1 + 1 * 7 : 1 + 2 * 7].copy()
    diag_w = w[:, 1 + 0 * 7 : 1 + 1 * 7].copy()
    for d, (dy, dx) in enumerate(DIRECTIONS):
        w[:, 1 + d * 7 : 1 + (d + 1) * 7] = ortho_w if (dy == 0 or dx == 0) else diag_w
    scan = eqx.tree_at(lambda m: m.weight, scan, jnp.asarray(w))
    scan_inf = eqx.nn.inference_mode(scan)

    x = jax.random.normal(jax.random.PRNGKey(43), (16, 8, 8))
    y_ref, _ = scan_inf(x, state, jnp.float32)
    for k in range(4):
        for flip in (False, True):
            xt = jnp.flip(x, axis=2) if flip else x
            xt = jnp.rot90(xt, k=k, axes=(1, 2))
            yt, _ = scan_inf(xt, state, jnp.float32)
            expected = jnp.flip(y_ref, axis=2) if flip else y_ref
            expected = jnp.rot90(expected, k=k, axes=(1, 2))
            np.testing.assert_allclose(np.asarray(yt), np.asarray(expected), atol=1e-5)


def test_relu_glu_dims_and_exact_dead_channel_revival():
    assert glu_hidden_dim(64, 2) == 80
    assert glu_hidden_dim(128, 2) == 176
    spec = f"{BASE_3X64},mlp=relu_glu"
    net, state = make_network(spec, seed=0)
    assert isinstance(net, AZResnet)
    for blk in net.blocks:
        assert isinstance(blk, PreActConvNeXt)
        assert blk.glu is True
        assert blk.expand.out_channels == 160
        assert blk.project.in_channels == 80
        assert blk.pool_linear is not None and blk.pool_linear.out_features == 80
        assert blk.pool_gamma is not None and blk.pool_gamma.out_features == 80

    boards = random_boards(seed=5, batch=8)
    _, state = apply_nn_with_outputs(net, state, boards)
    params, static = eqx.partition(net, eqx.is_inexact_array)
    b0 = params.blocks[0]
    assert isinstance(b0, PreActConvNeXt)
    new_exp = b0.expand.weight.at[2].set(0.0).at[80 + 5].set(0.0)
    new_proj = b0.project.weight.at[:, 9].set(0.0)
    new_b0 = eqx.tree_at(
        lambda b: (b.expand.weight, b.project.weight), b0, (new_exp, new_proj)
    )
    params = eqx.tree_at(lambda p: p.blocks[0], params, new_b0)
    assert int(dead_expand_count(params)) == 3

    opt = make_optimizer(lr=1e-3, weight_decay=0.5, head_weight_decay=0.15)
    opt_state = opt.init(params)
    before, _ = apply_nn(
        eqx.nn.inference_mode(eqx.combine(params, static)), state, boards
    )
    rev_params, rev_state, _, revived = revive_dead_expand_channels(
        jax.random.PRNGKey(99), params, state, opt_state
    )
    assert int(revived) == 3
    after, _ = apply_nn(
        eqx.nn.inference_mode(eqx.combine(rev_params, static)), rev_state, boards
    )
    for a, b in zip(before, after, strict=True):
        np.testing.assert_allclose(a, b, atol=1e-5, rtol=1e-5)


def test_value_attn_and_phase_d4_invariance_roles_and_knots():
    spec = f"{BASE_3X64},value_attn_queries=4,value_phase=6"
    net, state = make_network(spec, seed=0)
    assert isinstance(net, AZResnet)
    assert isinstance(net.heads, PooledHeads)
    assert net.heads.value_attn_queries == 4
    assert net.heads.value_phase == 6
    assert net.heads.value_hidden.in_features == 64 + 4 * 32
    roles = weight_roles(net)
    assert roles.heads.value_attn_q == OTHER

    # Phase knots cover the non-solved 4..54 disc range cleanly
    b4 = np.zeros((8, 8, 2), dtype=bool)
    b4.reshape(-1, 2)[:4, 0] = True
    b54 = np.zeros((8, 8, 2), dtype=bool)
    b54.reshape(-1, 2)[:54, 0] = True
    np.testing.assert_allclose(
        np.asarray(board_phase_basis(jnp.asarray(b4), 6)), [1, 0, 0, 0, 0, 0], atol=1e-6
    )
    np.testing.assert_allclose(
        np.asarray(board_phase_basis(jnp.asarray(b54), 6)),
        [0, 0, 0, 0, 0, 1],
        atol=1e-6,
    )

    # Strict D4 invariance of PooledHeads value & score outputs with non-zero phase weights
    boards = random_boards(seed=17, batch=4)
    _, state = apply_nn_with_outputs(net, state, boards)
    rng = np.random.default_rng(19)
    heads = eqx.nn.inference_mode(net.heads)
    heads = eqx.tree_at(
        lambda h: (h.value_phase_gamma, h.value_phase_bias),
        heads,
        (
            jnp.asarray(rng.normal(scale=0.3, size=(256, 6)), jnp.float32),
            jnp.asarray(rng.normal(scale=0.3, size=(256, 6)), jnp.float32),
        ),
    )
    trunk = jnp.asarray(rng.normal(size=(4, 64, 8, 8)), jnp.float32)
    phases = jax.vmap(lambda b: board_phase_basis(b, 6))(boards)
    (_, val_ref, score_ref), _ = jax.vmap(
        lambda x, phi: heads(x, state, jnp.dtype(jnp.float32), phase=phi),
        axis_name=BATCH_AXIS,
    )(trunk, phases)
    for transpose in (False, True):
        for k in range(4):
            sym_trunk = jnp.swapaxes(trunk, -2, -1) if transpose else trunk
            sym_trunk = jnp.rot90(sym_trunk, k, axes=(-2, -1))
            sym_boards = apply_symmetry(boards, k, transpose)
            sym_phases = jax.vmap(lambda b: board_phase_basis(b, 6))(sym_boards)
            (_, val_sym, score_sym), _ = jax.vmap(
                lambda x, phi: heads(x, state, jnp.dtype(jnp.float32), phase=phi),
                axis_name=BATCH_AXIS,
            )(sym_trunk, sym_phases)
            np.testing.assert_allclose(val_sym, val_ref, atol=1e-4, rtol=1e-4)
            np.testing.assert_allclose(score_sym, score_ref, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("name,spec", SHIPPED_SPECS)
def test_shipped_specs_bf16_train_and_native_export_roundtrip(name: str, spec: str):
    net, state = make_network(
        spec, seed=1, train_dtype="bfloat16", inference_dtype="bfloat16"
    )
    params, static = eqx.partition(net, eqx.is_inexact_array)
    optimizer = make_optimizer(lr=1e-3, weight_decay=0.5, head_weight_decay=0.15)
    opt_state = optimizer.init(params)

    batch_size = 8
    boards = random_boards(seed=23, batch=batch_size)
    rng = np.random.default_rng(29)
    pi = rng.dirichlet(np.ones(env.num_actions), size=batch_size).astype(np.float32)
    batch = BaseExperience(
        observation_nn=boards,
        policy_mask=jnp.ones((batch_size, env.num_actions), dtype=bool),
        policy_weights=jnp.asarray(pi),
        reward=jnp.asarray(
            rng.choice([-1.0, 0.0, 1.0], size=(batch_size, 2)), jnp.float32
        ),
        cur_player_id=jnp.asarray(rng.integers(0, 2, size=batch_size), jnp.int32),
        search_value=jnp.zeros(batch_size, jnp.float32),
        score=jnp.asarray(
            rng.choice(np.arange(-64, 65, 2), size=(batch_size, 2)), jnp.float32
        ),
    )

    def loss_fn(p, s):
        return az_default_loss_fn(eqx.combine(p, static), s, batch)

    (loss, (_, state)), grads = eqx.filter_value_and_grad(loss_fn, has_aux=True)(
        params, state
    )
    assert np.isfinite(float(loss)), f"{name}: non-finite loss {loss}"
    for leaf in jax.tree.leaves(grads):
        assert np.all(np.isfinite(np.asarray(leaf))), f"{name}: non-finite grad"
    updates, opt_state = optimizer.update(grads, opt_state, params)
    params = eqx.apply_updates(params, updates)

    net_f32, state_f32 = make_network(spec, seed=3)
    assert isinstance(net_f32, AZResnet)
    assert isinstance(net_f32.stem_extra, PatternStemLUT)
    assert net_f32.stem_extra.out_norm.weight is not None
    net_f32 = eqx.tree_at(
        lambda m: m.stem_extra.out_norm.weight,
        net_f32,
        jnp.full_like(net_f32.stem_extra.out_norm.weight, 0.4),
    )
    for bi in range(len(net_f32.blocks)):
        blk = net_f32.blocks[bi]
        assert isinstance(blk, PreActConvNeXt)
        assert blk.project_norm is not None and blk.project_norm.weight is not None
        net_f32 = eqx.tree_at(
            lambda m, i=bi: m.blocks[i].project_norm.weight,
            net_f32,
            jnp.full_like(blk.project_norm.weight, 0.3),
        )
    if isinstance(net_f32.heads, PooledHeads) and net_f32.heads.value_phase > 0:
        net_f32 = eqx.tree_at(
            lambda m: (m.heads.value_phase_gamma, m.heads.value_phase_bias),
            net_f32,
            (
                jnp.asarray(
                    rng.normal(scale=0.25, size=(256, net_f32.heads.value_phase)),
                    jnp.float32,
                ),
                jnp.asarray(
                    rng.normal(scale=0.25, size=(256, net_f32.heads.value_phase)),
                    jnp.float32,
                ),
            ),
        )
    cal_boards = random_boards(seed=31, batch=64)
    _, state_f32 = apply_nn_with_outputs(net_f32, state_f32, cal_boards)
    net_inf = eqx.nn.inference_mode(net_f32)

    exporter = NativeExporter(net_inf)
    exp_params = eqx.filter(net_inf, eqx.is_inexact_array)
    raw = exporter.export_bytes(exp_params, state_f32, np.asarray(cal_boards))
    with np.load(io.BytesIO(raw)) as zf:
        arrays = {k: zf[k] for k in zf.files}

    (ref_pol, ref_val, ref_out), _ = apply_nn_with_outputs(
        net_inf, state_f32, cal_boards
    )
    nat_f = native_outputs(arrays, np.asarray(cal_boards), quantized=False)
    np.testing.assert_allclose(nat_f["logits"], np.asarray(ref_pol), atol=5e-3)
    np.testing.assert_allclose(
        nat_f["values"], np.asarray(ref_val).reshape(-1), atol=1e-2
    )
    np.testing.assert_allclose(nat_f["score"], np.asarray(ref_out["score"]), atol=5e-2)

    nat_q = native_outputs(arrays, np.asarray(cal_boards), quantized=True)
    assert np.all(np.isfinite(nat_q["logits"]))
    assert np.all(np.isfinite(nat_q["values"]))
    logit_rms = float(
        np.sqrt(np.mean((np.asarray(nat_q["logits"]) - np.asarray(ref_pol)) ** 2))
    )
    val_rms = float(
        np.sqrt(
            np.mean(
                (np.asarray(nat_q["values"]) - np.asarray(ref_val).reshape(-1)) ** 2
            )
        )
    )
    assert logit_rms < 0.05, f"{name}: quantized logit_rms={logit_rms}"
    assert val_rms < 0.02, f"{name}: quantized val_rms={val_rms}"
