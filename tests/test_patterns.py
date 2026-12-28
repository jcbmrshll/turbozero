"""Tests for explicit Othello board pattern modules (`examples/othello/patterns.py`)."""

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
    NORMALIZED,
    OTHER,
    AZResnet,
    dead_expand_count,
    revive_dead_expand_channels,
    weight_roles,
)
from core.networks.utils import apply_nn, apply_nn_with_outputs
from core.training.loss_fns import az_default_loss_fn

sys.path.insert(0, str(Path(__file__).parent.parent / "examples" / "othello"))

from export_native import (
    NativeExporter,
    native_outputs,
)
from export_native import architecture as native_architecture
from game import env, make_network, make_optimizer
from patterns import PAT32_FAMILIES, PatternBranch, PatternStemLUT, pattern_layout

PICO_BASE = (
    "resnet:2x32,pool_every=1,heads=pooled,pool_channels=8,layout=pre,"
    "block=convnext,expand=2,parity=true,pool_film=true,orbit_bias=true,"
    "value_pool_norm=true,value_pool_norm_eps=1e-3,value_head=wdl,score_head=margin"
)

PATTERN_SPECS = [
    f"{PICO_BASE},scan=rays,pat_stem=p32_mlp",
    f"{PICO_BASE},scan=rays,pat_stem=p32_lut",
    f"{PICO_BASE},scan=rays,pat_branch=p32_nnue",
    f"{PICO_BASE},scan=rays,pat_branch=p32_mlp",
    f"{PICO_BASE},pat_mixer=p32",
    f"{PICO_BASE},pat_mixer=p32_gated,pat_gates=8",
    f"{PICO_BASE},pat_stem=p32_mlp,pat_mixer=p32",
]


def random_boards(seed: int = 0, batch: int = 8) -> jax.Array:
    rng = np.random.default_rng(seed)
    cells = rng.integers(0, 3, size=(batch, 8, 8))
    return jnp.asarray(np.stack([cells == 1, cells == 2], axis=-1), dtype=bool)


def apply_symmetry(boards: jax.Array, quarter_turns: int, transpose: bool) -> jax.Array:
    x = jnp.swapaxes(boards, -3, -2) if transpose else boards
    return jnp.rot90(x, quarter_turns, axes=(-3, -2))


def test_p32_layout_covers_board_symmetrically():
    layout = pattern_layout("p32")
    assert len(PAT32_FAMILIES) == 8
    assert layout.total_instances == 60
    assert layout.total_slots == 8 * 7 + 36 * 8 + 16 * 9
    # 5 * 3^8 + 2 * 3^9 + 3^7 = 74,358 unique shared states across the 8 families
    assert layout.total_unique_states == 5 * 3**8 + 2 * 3**9 + 3**7
    assert np.all(layout.square_coverage > 0)
    # Scatter matrix columns sum to 1 (exact weighted average per square)
    np.testing.assert_allclose(layout.scatter_t.sum(axis=0), np.ones(64), atol=1e-6)
    # Coverage is strictly D4-symmetric
    cov = layout.square_coverage.reshape(8, 8)
    for transpose in (False, True):
        grid = cov.T if transpose else cov
        for k in range(4):
            np.testing.assert_allclose(np.rot90(grid, k), cov, atol=1e-6)


@pytest.mark.parametrize("spec", PATTERN_SPECS)
def test_pattern_architectures_preserve_d4_symmetry(spec):
    """Under every rotation/reflection g in D4, the pattern-only components (with non-zero
    weights and BatchNorm stats) keep policy equivariant and value/WDL/margin invariant.

    Note: `AZResnet`'s standard 3x3 conv and `GatedScan` aren't themselves D4-equivariant at
    random init, so we test D4 equivariance/invariance directly on each pattern module in
    isolation AND verify full-network forward/backward stability below.
    """
    net, state = make_network(spec, seed=0)
    assert isinstance(net, AZResnet)
    boards = random_boards(seed=42, batch=4)
    # Run one training batch so BatchNorm running stats are non-trivial, then switch to inference
    _, state = apply_nn_with_outputs(net, state, boards)
    net = eqx.nn.inference_mode(net)

    # Set non-zero norm scale on stem_extra (which starts at zero_scale) so equivariance is non-trivial
    if net.stem_extra is not None:
        stem = eqx.tree_at(
            lambda s: s.out_norm.weight,
            net.stem_extra,
            jnp.ones_like(net.stem_extra.out_norm.weight),
        )
        base_out, _ = jax.vmap(
            lambda b: stem(b, state, jnp.dtype(jnp.float32)),
            axis_name="batch",
        )(boards)
        assert float(jnp.abs(base_out).max()) > 1e-3
        for transpose in (False, True):
            for k in range(4):
                sym_in = apply_symmetry(boards, k, transpose)
                sym_out, _ = jax.vmap(
                    lambda b: stem(b, state, jnp.dtype(jnp.float32)),
                    axis_name="batch",
                )(sym_in)
                # Expected: transform spatial axes (-2, -1) of (B, C, 8, 8)
                expected = jnp.swapaxes(base_out, -2, -1) if transpose else base_out
                expected = jnp.rot90(expected, k, axes=(-2, -1))
                np.testing.assert_allclose(sym_out, expected, atol=1e-4, rtol=1e-4)

    if net.global_branch is not None:
        branch = net.global_branch
        base_g, _ = jax.vmap(
            lambda b: branch(b, state, jnp.dtype(jnp.float32)),
            axis_name="batch",
        )(boards)
        assert float(jnp.abs(base_g).max()) > 1e-3
        for transpose in (False, True):
            for k in range(4):
                sym_in = apply_symmetry(boards, k, transpose)
                sym_g, _ = jax.vmap(
                    lambda b: branch(b, state, jnp.dtype(jnp.float32)),
                    axis_name="batch",
                )(sym_in)
                np.testing.assert_allclose(sym_g, base_g, atol=1e-4, rtol=1e-4)

    if "pat_mixer=" in spec:
        mixer = net.blocks[0].dw
        rng = np.random.default_rng(7)
        feat = jnp.asarray(rng.normal(size=(4, 32, 8, 8)), dtype=jnp.float32)
        base_m, _ = jax.vmap(
            lambda f: mixer(f, state, jnp.dtype(jnp.float32)),
            axis_name="batch",
        )(feat)
        assert float(jnp.abs(base_m).max()) > 1e-3
        for transpose in (False, True):
            for k in range(4):
                sym_f = jnp.swapaxes(feat, -2, -1) if transpose else feat
                sym_f = jnp.rot90(sym_f, k, axes=(-2, -1))
                sym_m, _ = jax.vmap(
                    lambda f: mixer(f, state, jnp.dtype(jnp.float32)),
                    axis_name="batch",
                )(sym_f)
                expected = jnp.swapaxes(base_m, -2, -1) if transpose else base_m
                expected = jnp.rot90(expected, k, axes=(-2, -1))
                np.testing.assert_allclose(sym_m, expected, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("spec", PATTERN_SPECS)
def test_pattern_networks_train_step_bfloat16_and_weight_roles(spec):
    net, state = make_network(
        spec, seed=1, inference_dtype="bfloat16", train_dtype="bfloat16"
    )
    assert isinstance(net, AZResnet)
    params = eqx.filter(net, eqx.is_inexact_array)
    static = eqx.filter(net, eqx.is_inexact_array, inverse=True)
    roles = weight_roles(net)
    assert jax.tree.structure(roles) == jax.tree.structure(params)

    # Sparse LUT tables must be classified as OTHER (no decoupled AdamW decay)
    if isinstance(net.stem_extra, PatternStemLUT):
        for role in roles.stem_extra.tables:
            assert role == OTHER
        assert roles.stem_extra.out_conv.weight == NORMALIZED
    if isinstance(net.global_branch, PatternBranch):
        assert roles.global_branch.phase_w == NORMALIZED
        if net.global_branch.tables is not None:
            for role in roles.global_branch.tables:
                assert role == OTHER

    # One full training step with margin + WDL loss and AdamW by role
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

    # Dead-channel detection & revival remain compatible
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


def test_invalid_pattern_spec_combinations_rejected():
    with pytest.raises(ValueError, match="scan and pat_mixer"):
        make_network(f"{PICO_BASE},scan=rays,pat_mixer=p32")
    with pytest.raises(ValueError, match="pat_stem"):
        make_network(f"{PICO_BASE},scan=rays,pat_stem=unknown")
    with pytest.raises(ValueError, match="pat_branch"):
        make_network(f"{PICO_BASE},scan=rays,pat_branch=unknown")
    with pytest.raises(ValueError, match="pat_mixer"):
        make_network(f"{PICO_BASE},pat_mixer=unknown")
    with pytest.raises(ValueError, match="global_branch requires"):
        make_network("resnet:2x16,heads=alphazero,pat_branch=p32_mlp")


@pytest.mark.parametrize(
    "stem_kind",
    [
        "p32_mlp",
        "p32_mlp,pat_dim=16,pat_slot_dim=8",
        "p32_mlp,pat_dim=8,pat_slot_dim=16",
        "p32_lut",
    ],
)
def test_export_native_pattern_stems_round_trip(stem_kind):
    spec = f"{PICO_BASE},scan=rays,pat_stem={stem_kind}"
    net, state = make_network(spec, seed=0)
    assert isinstance(net, AZResnet)
    boards = random_boards(seed=7, batch=32)
    # Populate non-trivial BatchNorm running stats, then switch to inference with non-zero stem scale
    _, state = apply_nn_with_outputs(net, state, boards)
    net = eqx.nn.inference_mode(net)
    assert net.stem_extra is not None
    net = eqx.tree_at(
        lambda m: m.stem_extra.out_norm.weight,
        net,
        jnp.ones_like(net.stem_extra.out_norm.weight),
    )

    exporter = NativeExporter(net)
    params = eqx.filter(net, eqx.is_inexact_array)
    raw = exporter.export_bytes(params, state, np.asarray(boards))
    with np.load(io.BytesIO(raw)) as zf:
        arrays = {k: zf[k] for k in zf.files}

    assert arrays["pat.out.w"].shape == (32, 16)
    assert arrays["pat.out.w"].dtype == np.float32
    assert arrays["pat.out.b"].shape == (32,)
    assert arrays["pat.out.b"].dtype == np.float32
    if stem_kind != "p32_lut":
        # smaller stems too: they're padded to the one size donnager reads
        for f, (_, sqs) in enumerate(PAT32_FAMILIES):
            k = len(sqs)
            assert arrays[f"pat.mlp.{f}.w1"].shape == (2 * k, 32)
            assert arrays[f"pat.mlp.{f}.b1"].shape == (32,)
            assert arrays[f"pat.mlp.{f}.w2"].shape == (32, 16 * k)
            assert arrays[f"pat.mlp.{f}.b2"].shape == (16 * k,)
    else:
        assert arrays["pat.lut.table"].shape == (74358, 16)
        assert arrays["pat.lut.table"].dtype == np.int16
        assert arrays["pat.lut.scale"].shape == (8, 16)
        assert arrays["pat.lut.scale"].dtype == np.float32
        assert arrays["pat.lut.proj"].shape == (8, 16, 144)
        assert arrays["pat.lut.proj"].dtype == np.float32

    (ref_pol, ref_val, _), _ = apply_nn_with_outputs(net, state, boards)
    nat = native_outputs(arrays, np.asarray(boards), quantized=False)
    # `logits` matches the float network directly (up to int16 table rounding for p32_lut);
    # `values` and `score` carry the exporter's small last-layer quantization bias correction.
    logit_tol = 5e-3 if stem_kind == "p32_lut" else 1e-5
    np.testing.assert_allclose(
        nat["logits"], np.asarray(ref_pol), atol=logit_tol, rtol=logit_tol
    )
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


def test_export_native_rejects_unsupported_pattern_modules():
    net_branch, _ = make_network(f"{PICO_BASE},scan=rays,pat_branch=p32_mlp")
    assert isinstance(net_branch, AZResnet)
    with pytest.raises(TypeError, match="global_branch"):
        native_architecture(net_branch)
    net_bad_dim, _ = make_network(f"{PICO_BASE},scan=rays,pat_stem=p32_lut,pat_dim=8")
    assert isinstance(net_bad_dim, AZResnet)
    with pytest.raises(TypeError, match="stem_extra"):
        native_architecture(net_bad_dim)
    net_big, _ = make_network(f"{PICO_BASE},scan=rays,pat_stem=p32_mlp,pat_dim=64")
    assert isinstance(net_big, AZResnet)
    with pytest.raises(TypeError, match="stem_extra"):
        native_architecture(net_big)
