"""Tests for cheap bottleneck attention (`examples/othello/cheap_attn.py`) and per-block
mixer / parallel stem placement (`pat_stem_after=1`, `attn=slot`, `attn_blocks=...`)."""

import sys
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from core.memory.replay_memory import BaseExperience
from core.networks.azresnet import (
    NORM_SCALE,
    NORMALIZED,
    OTHER,
    AZResnet,
    PreActConvNeXt,
    dead_expand_count,
    revive_dead_expand_channels,
    weight_roles,
)
from core.networks.utils import apply_nn, apply_nn_with_outputs
from core.training.loss_fns import az_default_loss_fn

sys.path.insert(0, str(Path(__file__).parent.parent / "examples" / "othello"))

from cheap_attn import MicroSlotAttention, ParallelMixer, SlotAttention
from export_native import NativeExporter, native_outputs
from export_native import architecture as native_architecture
from game import env, make_network, make_optimizer
from gated_scan import GatedScan
from patterns import PatternStemLUT

PICO_3X64_BASE = (
    "resnet:3x64,pool_every=1,heads=pooled,pool_channels=16,layout=pre,"
    "block=convnext,expand=2,parity=true,pool_film=true,orbit_bias=true,"
    "value_pool_norm=true,value_pool_norm_eps=1e-3,value_head=wdl,score_head=margin"
)

ARM_0_SCAN = (
    f"{PICO_3X64_BASE},pat_stem=p32_lut,attn=slot,"
    "attn_slots=16,attn_heads=4,attn_qk_dim=8,attn_v_dim=8"
)

ARM_PARALLEL = (
    f"{PICO_3X64_BASE},pat_stem=p32_lut,pat_stem_after=1,scan=rays,attn=slot,"
    "attn_blocks=1:,attn_slots=16,attn_heads=4,attn_qk_dim=8,attn_v_dim=8"
)

ARM_MICRO_SLOT = (
    f"{PICO_3X64_BASE},pat_stem=p32_lut,scan=rays,attn=micro_slot,"
    "attn_slice=16,attn_slots=8,attn_heads=2,attn_qk_dim=8,attn_v_dim=8"
)


def random_boards(seed: int = 0, batch: int = 8) -> jax.Array:
    rng = np.random.default_rng(seed)
    cells = rng.integers(0, 3, size=(batch, 8, 8))
    return jnp.asarray(np.stack([cells == 1, cells == 2], axis=-1), dtype=bool)


def test_experiment_arm_topologies():
    net0, _ = make_network(ARM_0_SCAN, seed=0)
    assert isinstance(net0, AZResnet)
    assert net0.stem_extra_block == 0
    assert all(
        isinstance(b, PreActConvNeXt) and isinstance(b.dw, SlotAttention)
        for b in net0.blocks
    )

    net1, _ = make_network(ARM_PARALLEL, seed=0)
    assert isinstance(net1, AZResnet)
    assert net1.stem_extra_block == 1
    assert isinstance(net1.blocks[0], PreActConvNeXt) and isinstance(
        net1.blocks[0].dw, GatedScan
    )
    assert isinstance(net1.blocks[1], PreActConvNeXt) and isinstance(
        net1.blocks[1].dw, SlotAttention
    )
    assert isinstance(net1.blocks[2], PreActConvNeXt) and isinstance(
        net1.blocks[2].dw, SlotAttention
    )

    net2, _ = make_network(ARM_MICRO_SLOT, seed=0)
    assert isinstance(net2, AZResnet)
    assert net2.stem_extra_block == 0
    for b in net2.blocks:
        assert isinstance(b, PreActConvNeXt) and isinstance(b.dw, ParallelMixer)
        assert isinstance(b.dw.primary, GatedScan)
        assert isinstance(b.dw.side, MicroSlotAttention)


def test_slot_attention_branch_is_d4_equivariant():
    """With the asymmetric 3x3 local_dw zeroed, the SlotAttention gather-mix-broadcast path
    is strictly D4-equivariant under all 8 board symmetries."""
    net, state = make_network(ARM_0_SCAN, seed=0)
    assert isinstance(net, AZResnet)
    boards = random_boards(seed=11, batch=4)
    _, state = apply_nn_with_outputs(net, state, boards)
    net = eqx.nn.inference_mode(net)

    mixer = net.blocks[0].dw
    assert isinstance(mixer, SlotAttention)
    mixer = eqx.tree_at(
        lambda m: m.local_dw.weight, mixer, jnp.zeros_like(mixer.local_dw.weight)
    )
    rng = np.random.default_rng(19)
    feat = jnp.asarray(rng.normal(size=(4, 64, 8, 8)), dtype=jnp.float32)
    base, _ = jax.vmap(
        lambda f: mixer(f, state, jnp.dtype(jnp.float32)), axis_name="batch"
    )(feat)
    assert float(jnp.abs(base).max()) > 1e-3

    for transpose in (False, True):
        for k in range(4):
            sym_f = jnp.swapaxes(feat, -2, -1) if transpose else feat
            sym_f = jnp.rot90(sym_f, k, axes=(-2, -1))
            sym_out, _ = jax.vmap(
                lambda f: mixer(f, state, jnp.dtype(jnp.float32)), axis_name="batch"
            )(sym_f)
            expected = jnp.swapaxes(base, -2, -1) if transpose else base
            expected = jnp.rot90(expected, k, axes=(-2, -1))
            np.testing.assert_allclose(sym_out, expected, atol=1e-4, rtol=1e-4)


def test_parallel_stem_after_block0_runs_independently_of_block0():
    """With pat_stem_after=1, modifying stem_extra's scale leaves Block 0's output untouched
    while changing Block 1's input (and therefore the final output)."""
    net, state = make_network(ARM_PARALLEL, seed=0)
    assert isinstance(net, AZResnet)
    boards = random_boards(seed=5, batch=4)
    _, state = apply_nn_with_outputs(net, state, boards)
    net = eqx.nn.inference_mode(net)
    assert net.stem_extra is not None

    # Turn on stem_extra (initialized at zero_scale) and give Block 0 a non-zero residual
    net_a = eqx.tree_at(
        lambda m: m.blocks[0].project_norm.weight,
        net,
        jnp.ones_like(net.blocks[0].project_norm.weight),
    )
    net_b = eqx.tree_at(
        lambda m: m.stem_extra.out_norm.weight,
        net_a,
        jnp.ones_like(net_a.stem_extra.out_norm.weight),
    )

    # Confirm stem_extra output changes the full network output
    (pol_a, _), _ = apply_nn(net_a, state, boards)
    (pol_b, _), _ = apply_nn(net_b, state, boards)
    assert float(jnp.abs(pol_a - pol_b).max()) > 1e-3

    # Confirm the gradient of Block 0's output w.r.t. stem_extra.tables is identically zero
    def block0_out(stem_tables):
        m = eqx.tree_at(lambda n: n.stem_extra.tables, net_b, stem_tables)
        dtype = jnp.dtype(jnp.float32)
        x = jnp.moveaxis(boards[0], -1, 0).astype(dtype)
        x, s = eqx.filter_jit(lambda a, st: (a, st))(x, state)
        # Re-run exact pre-Block-0 path: stem_extra_block==1 must skip stem_extra before Block 0
        from core.networks.azresnet import conv_norm

        x, s = conv_norm(m.stem_conv, m.stem_norm, x, s, dtype)
        x, _ = m.blocks[0](x, s, dtype)
        return jnp.sum(x)

    grads = jax.grad(block0_out)(net_b.stem_extra.tables)
    for g in grads:
        assert float(jnp.abs(g).max()) == 0.0


def test_micro_slot_zero_init_and_d4_equivariance():
    """MicroSlotAttention starts at exact 0 (zero_scale) and is strictly D4-equivariant
    once its scale is non-zero."""
    net, state = make_network(ARM_MICRO_SLOT, seed=0)
    assert isinstance(net, AZResnet)
    boards = random_boards(seed=13, batch=4)
    _, state = apply_nn_with_outputs(net, state, boards)
    assert state is not None
    net = eqx.nn.inference_mode(net)

    block = net.blocks[0]
    assert isinstance(block, PreActConvNeXt) and isinstance(block.dw, ParallelMixer)
    side = block.dw.side
    assert side.out_norm.weight is not None
    rng = np.random.default_rng(23)
    feat = jnp.asarray(rng.normal(size=(4, 64, 8, 8)), dtype=jnp.float32)

    # Zero-initialized output norm scale produces exact zeros at init
    zero_out, _ = jax.vmap(
        lambda f: side(f, state, jnp.dtype(jnp.float32)), axis_name="batch"
    )(feat)
    np.testing.assert_allclose(zero_out, 0.0, atol=1e-6)

    # With unit scale, MicroSlotAttention is strictly D4-equivariant
    side_on = eqx.tree_at(
        lambda s: s.out_norm.weight, side, jnp.ones_like(side.out_norm.weight)
    )
    base, _ = jax.vmap(
        lambda f: side_on(f, state, jnp.dtype(jnp.float32)), axis_name="batch"
    )(feat)
    assert float(jnp.abs(base).max()) > 1e-3
    for transpose in (False, True):
        for k in range(4):
            sym_f = jnp.swapaxes(feat, -2, -1) if transpose else feat
            sym_f = jnp.rot90(sym_f, k, axes=(-2, -1))
            sym_out, _ = jax.vmap(
                lambda f: side_on(f, state, jnp.dtype(jnp.float32)), axis_name="batch"
            )(sym_f)
            expected = jnp.swapaxes(base, -2, -1) if transpose else base
            expected = jnp.rot90(expected, k, axes=(-2, -1))
            np.testing.assert_allclose(sym_out, expected, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("spec", [ARM_0_SCAN, ARM_PARALLEL, ARM_MICRO_SLOT])
def test_cheap_attn_bfloat16_train_step_and_weight_roles(spec):
    net, state = make_network(
        spec, seed=2, inference_dtype="bfloat16", train_dtype="bfloat16"
    )
    assert isinstance(net, AZResnet)
    params = eqx.filter(net, eqx.is_inexact_array)
    static = eqx.filter(net, eqx.is_inexact_array, inverse=True)
    roles = weight_roles(net)
    assert jax.tree.structure(roles) == jax.tree.structure(params)

    for role in roles.stem_extra.tables:
        assert role == OTHER
    for block, rblock in zip(net.blocks, roles.blocks, strict=True):
        if isinstance(block, PreActConvNeXt) and isinstance(block.dw, SlotAttention):
            assert rblock.dw.slot_q == OTHER
            assert rblock.dw.log_scale_read == OTHER
            assert rblock.dw.q_norm.weight == NORM_SCALE
            assert rblock.dw.q_conv.weight == NORMALIZED
            assert rblock.dw.out_proj.weight == NORMALIZED
        elif isinstance(block, PreActConvNeXt) and isinstance(block.dw, ParallelMixer):
            assert rblock.dw.side.slot_q == OTHER
            assert rblock.dw.side.log_scale_read == OTHER
            assert rblock.dw.side.qk_norm.weight == NORM_SCALE
            assert rblock.dw.side.out_norm.weight == NORM_SCALE
            assert rblock.dw.side.qk_conv.weight == NORMALIZED
            assert rblock.dw.side.out_proj.weight == NORMALIZED

    rng = np.random.default_rng(0)
    batch_size = 8
    policy = rng.random((batch_size, env.num_actions)).astype(np.float32)
    batch = BaseExperience(
        reward=jnp.asarray(
            rng.choice([-1.0, 0.0, 1.0], size=(batch_size, 2)), jnp.float32
        ),
        policy_weights=jnp.asarray(policy / policy.sum(axis=1, keepdims=True)),
        policy_mask=jnp.ones((batch_size, env.num_actions), dtype=bool),
        observation_nn=random_boards(seed=3, batch=batch_size),
        cur_player_id=jnp.asarray(rng.integers(0, 2, size=batch_size), jnp.int32),
        search_value=jnp.zeros(batch_size, jnp.float32),
        score=jnp.asarray(
            rng.choice(np.arange(-64, 65, 2), size=(batch_size, 2)), jnp.float32
        ),
    )
    optimizer = make_optimizer(lr=1e-3, weight_decay=0.5, head_weight_decay=0.15)
    opt_state = optimizer.init(params)

    def loss_fn(p, s):
        return az_default_loss_fn(eqx.combine(p, static), s, batch)

    (loss, (_, new_state)), grads = eqx.filter_value_and_grad(loss_fn, has_aux=True)(
        params, state
    )
    assert np.isfinite(float(loss))
    for leaf in jax.tree.leaves(grads):
        assert np.all(np.isfinite(np.asarray(leaf)))
    updates, new_opt_state = optimizer.update(grads, opt_state, params)
    new_params = eqx.apply_updates(params, updates)

    _ = int(dead_expand_count(new_params))
    revived_params, _, _, _ = revive_dead_expand_channels(
        jax.random.PRNGKey(0), new_params, new_state, new_opt_state
    )
    inf_net = eqx.nn.inference_mode(eqx.combine(revived_params, static))
    (pol, val), _ = apply_nn(inf_net, new_state, batch.observation_nn)
    assert pol.shape == (batch_size, env.num_actions)
    assert val.shape == (batch_size, 1)
    assert np.all(np.isfinite(np.asarray(pol)))
    assert np.all(np.isfinite(np.asarray(val)))

    # Native donnager export accepts ParallelMixer(GatedScan, MicroSlotAttention), rejects SlotAttention
    if spec == ARM_MICRO_SLOT:
        _ = native_architecture(inf_net)
    else:
        with pytest.raises(TypeError, match="gated scans"):
            native_architecture(inf_net)


def test_export_native_micro_slot_round_trip():
    """Exporting a GatedScan || MicroSlotAttention network matches JAX float & quantized outputs."""
    import io

    net, state = make_network(ARM_MICRO_SLOT, seed=0)
    assert isinstance(net, AZResnet)
    boards = random_boards(seed=29, batch=32)
    # Turn on non-zero scales BEFORE populating BatchNorm stats so running variances match
    assert isinstance(net.stem_extra, PatternStemLUT)
    assert net.stem_extra.out_norm.weight is not None
    net = eqx.tree_at(
        lambda m: m.stem_extra.out_norm.weight,
        net,
        jnp.full_like(net.stem_extra.out_norm.weight, 0.5),
    )
    for idx in range(len(net.blocks)):
        b = net.blocks[idx]
        assert isinstance(b, PreActConvNeXt) and isinstance(b.dw, ParallelMixer)
        assert b.dw.side.out_norm.weight is not None
        net = eqx.tree_at(
            lambda m, i=idx: m.blocks[i].dw.side.out_norm.weight,
            net,
            jnp.full_like(b.dw.side.out_norm.weight, 0.5),
        )
        assert b.project_norm is not None and b.project_norm.weight is not None
        net = eqx.tree_at(
            lambda m, i=idx: m.blocks[i].project_norm.weight,
            net,
            jnp.full_like(b.project_norm.weight, 0.3),
        )
    _, state = apply_nn_with_outputs(net, state, boards)
    assert state is not None
    net = eqx.nn.inference_mode(net)

    exporter = NativeExporter(net)
    params = eqx.filter(net, eqx.is_inexact_array)
    raw = exporter.export_bytes(params, state, np.asarray(boards))
    with np.load(io.BytesIO(raw)) as zf:
        arrays = {k: zf[k] for k in zf.files}
    for i in range(3):
        assert arrays[f"b{i}.ms.qk.w"].shape == (16, 16)
        assert arrays[f"b{i}.ms.slot_q"].shape == (2, 8, 8)
        assert arrays[f"b{i}.ms.out.w"].shape == (16, 16)

    (ref_pol, ref_val, _), _ = apply_nn_with_outputs(net, state, boards)
    nat = native_outputs(arrays, np.asarray(boards), quantized=False)
    np.testing.assert_allclose(nat["logits"], np.asarray(ref_pol), atol=5e-3, rtol=5e-3)
    np.testing.assert_allclose(
        nat["values"], np.asarray(ref_val).reshape(-1), atol=5e-3
    )

    q_nat = native_outputs(arrays, np.asarray(boards), quantized=True)
    assert np.all(np.isfinite(q_nat["logits"]))
    assert np.all(np.isfinite(q_nat["values"]))
    np.testing.assert_allclose(q_nat["logits"], np.asarray(ref_pol), atol=0.15)
    np.testing.assert_allclose(
        q_nat["values"], np.asarray(ref_val).reshape(-1), atol=0.05
    )


def test_invalid_attn_and_parallel_stem_specs():
    with pytest.raises(ValueError, match="requires attn_blocks"):
        make_network(f"{PICO_3X64_BASE},scan=rays,attn=slot")
    with pytest.raises(ValueError, match="attn and pat_mixer"):
        make_network(f"{PICO_3X64_BASE},pat_mixer=p32,attn=slot")
    with pytest.raises(ValueError, match="pat_stem_after"):
        make_network(f"{PICO_3X64_BASE},scan=rays,pat_stem_after=1")
    with pytest.raises(ValueError, match="out of range"):
        make_network(f"{PICO_3X64_BASE},scan=rays,attn=slot,attn_blocks=5")
    with pytest.raises(ValueError, match="stem_extra_block"):
        make_network(f"{PICO_3X64_BASE},scan=rays,pat_stem=p32_lut,pat_stem_after=4")
    with pytest.raises(ValueError, match="requires scan=rays"):
        make_network(f"{PICO_3X64_BASE},pat_stem=p32_lut,attn=micro_slot")
    with pytest.raises(ValueError, match="attn_slice"):
        make_network(f"{PICO_3X64_BASE},pat_stem=p32_lut,attn=slot,attn_slice=16")
