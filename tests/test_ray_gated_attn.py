"""Othello's ray-gated self-attention (examples/othello/ray_gated_attn.py): its logits against
their definition, the rays' gates blocking it, and in a network."""

import sys
from pathlib import Path
from typing import cast

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from core.networks.azresnet import AZResnet, Depthwise, PreActConvNeXt, norm_maker
from core.networks.utils import BATCH_AXIS, apply_nn
from core.training.train import weight_decay_mask

sys.path.insert(0, str(Path(__file__).parent.parent / "examples" / "othello"))

from game import make_network
from gated_scan import GATE_OFFSET, GatedScan
from ray_gated_attn import MAX_LOGIT_SCALE, RayGatedAttention, ray_tables

F32 = jnp.dtype(jnp.float32)


def attention(channels=8, heads=2, board=(8, 8), seed=0):
    """A `RayGatedAttention` and its state, its relative biases random (they start at 0)."""
    attn, state = eqx.nn.make_with_state(RayGatedAttention)(
        channels,
        heads,
        board,
        key=jax.random.PRNGKey(seed),
        make_norm=norm_maker(),
        stats=(1.0, 1.0),
    )
    rel = np.random.default_rng(seed).normal(size=attn.rel_bias.shape)
    attn = eqx.tree_at(lambda a: a.rel_bias, attn, jnp.asarray(rel, jnp.float32))
    return attn, state


def between(p, q, width):
    """The squares strictly between p and q along their common ray, or None if they share none."""
    (py, px), (qy, qx) = divmod(p, width), divmod(q, width)
    dy, dx = qy - py, qx - px
    if not (dy == 0 or dx == 0 or abs(dy) == abs(dx)):
        return None
    k = max(abs(dy), abs(dx))
    if k == 0:
        return []
    sy, sx = dy // k, dx // k
    return [(py + j * sy) * width + px + j * sx for j in range(1, k)]


@pytest.mark.parametrize("board", [(8, 8), (3, 5)])
def test_the_logits_are_their_definition(board):
    attn, _ = attention(board=board)
    height, width = board
    squares, heads, d = height * width, 2, 4
    rng = np.random.default_rng(1)
    q, k = (rng.normal(size=(heads, squares, d)).astype(np.float32) for _ in "qk")
    gates = rng.normal(size=(heads, squares)).astype(np.float32) * 3

    actual = np.asarray(attn.logits(jnp.asarray(q), jnp.asarray(k), jnp.asarray(gates)))

    log_g = np.asarray(jax.nn.log_sigmoid(jnp.asarray(gates)))
    rel = np.asarray(attn.rel_bias).reshape(heads, 2 * height - 1, 2 * width - 1)
    scale = np.exp(np.asarray(attn.log_scale))
    qn = q / np.linalg.norm(q, axis=-1, keepdims=True)
    kn = k / np.linalg.norm(k, axis=-1, keepdims=True)
    expected = np.zeros((heads, squares, squares), np.float32)
    for h in range(heads):
        for p in range(squares):
            for r in range(squares):
                passed = between(p, r, width) or []
                (py, px), (ry, rx) = divmod(p, width), divmod(r, width)
                expected[h, p, r] = (
                    scale[h] * qn[h, p] @ kn[h, r]
                    + sum(log_g[h, s] for s in passed)
                    + rel[h, ry - py + height - 1, rx - px + width - 1]
                )
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)


def test_every_pair_on_a_ray_with_squares_between_has_a_path():
    tables = ray_tables(8, 8)
    paths = tables.between.shape[0]
    for p in range(64):
        for q in range(64):
            passed = between(p, q, 8)
            if passed:
                counts = np.bincount(passed, minlength=64)
                np.testing.assert_array_equal(tables.between[tables.path[p, q]], counts)
            else:
                assert tables.path[p, q] == paths


def closed_gate_attention(closed: int | None):
    """The attention weights (heads, squares, squares) of a `RayGatedAttention` in inference mode
    (its norms the identity), its gate logits GATE_OFFSET at every square but `closed`, -20 there,
    on random input: the gate convolution reads only channel 0, zero but at `closed`."""
    attn, state = attention()
    attn = eqx.nn.inference_mode(attn)
    weight = np.zeros(attn.gate_conv.weight.shape, np.float32)
    weight[:, 0] = 1
    attn = eqx.tree_at(lambda a: a.gate_conv.weight, attn, jnp.asarray(weight))
    x = np.random.default_rng(2).normal(size=(8, 8, 8)).astype(np.float32)
    x[0] = 0
    if closed is not None:
        x[0].reshape(-1)[closed] = -20 - GATE_OFFSET
    (q, k, _), gate_logits, _ = attn.projections(jnp.asarray(x), state, F32)
    if closed is not None:
        np.testing.assert_allclose(gate_logits[:, closed], -20, atol=1e-3)
    return np.asarray(jax.nn.softmax(attn.logits(q, k, gate_logits), axis=-1))


def test_a_closed_gate_blocks_attention_across_it_along_its_ray():
    # d4 closed: from a4, along the row, the squares past d4 drop to about 0; those before it,
    # and everything off the row, keep their weights up to the softmax's normalization
    d4, a4 = 3 * 8 + 3, 3 * 8 + 0
    opened, closed = closed_gate_attention(None), closed_gate_attention(d4)
    past = [3 * 8 + c for c in range(4, 8)]
    assert opened[:, a4, past].min() > 1e-3
    assert closed[:, a4, past].max() < 1e-9
    # (d4's own key changes with the input that closes it)
    others = [s for s in range(64) if s not in past and s != d4]
    ratio = closed[:, a4, others] / opened[:, a4, others]
    np.testing.assert_allclose(
        ratio, np.broadcast_to(ratio[:, :1], ratio.shape), rtol=1e-4
    )
    # d4 itself, the square the gate is on, isn't between: no gate term (its key moved, not by e^-20)
    assert closed[:, a4, d4].min() > 1e-5
    # and the other way along the row, from h4 back past d4
    h4 = 3 * 8 + 7
    assert closed[:, h4, [3 * 8 + c for c in range(3)]].max() < 1e-9


def test_the_relative_biases_and_log_scales_escape_weight_decay():
    attn, _ = attention()
    mask = weight_decay_mask(eqx.filter(attn, eqx.is_inexact_array))
    assert not mask.rel_bias and not mask.log_scale
    assert mask.qkv_conv.weight and mask.gate_conv.weight and mask.out_proj.weight


def test_the_logit_scale_is_capped():
    attn, _ = attention()
    attn = eqx.tree_at(lambda a: a.log_scale, attn, jnp.full((2,), 10.0))
    q = jnp.ones((2, 64, 4))
    logits = attn.logits(q, q, jnp.full((2, 64), 50.0))  # gates ~1: no gate term
    rel = attn.rel_bias.reshape(2, -1)[:, ray_tables(8, 8).offset]
    np.testing.assert_allclose(logits - rel, MAX_LOGIT_SCALE, rtol=1e-5)


def test_the_relative_biases_start_at_zero_and_the_scale_at_unit_variance():
    attn = RayGatedAttention(
        32,
        4,
        (8, 8),
        key=jax.random.PRNGKey(0),
        make_norm=norm_maker(),
        stats=(1.0, 1.0),
    )
    assert not np.asarray(attn.rel_bias).any()
    np.testing.assert_allclose(np.exp(attn.log_scale), np.sqrt(8), rtol=1e-6)
    np.testing.assert_allclose(np.asarray(attn.gate_norm.bias), GATE_OFFSET)


@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_it_maps_a_board_to_a_float32_board(dtype):
    attn, state = attention()
    x = jnp.asarray(np.random.default_rng(0).normal(size=(3, 8, 8, 8)), dtype)
    y, _ = jax.vmap(lambda x: attn(x, state, jnp.dtype(dtype)), axis_name=BATCH_AXIS)(x)
    assert y.shape == (3, 8, 8, 8) and y.dtype == jnp.float32
    assert np.isfinite(np.asarray(y)).all()
    with pytest.raises(ValueError, match="board"):
        attn(jnp.zeros((8, 7, 7)), state, F32)


@pytest.mark.parametrize("transpose", [False, True])
@pytest.mark.parametrize("quarter_turns", [1, 2])
def test_with_no_relative_biases_it_commutes_with_the_boards_symmetries(
    quarter_turns, transpose
):
    # the rays' gates and the content term are the same under the board's symmetries; only the
    # relative biases, untied, aren't
    attn, state = attention()
    attn = eqx.nn.inference_mode(
        eqx.tree_at(lambda a: a.rel_bias, attn, jnp.zeros_like(attn.rel_bias))
    )

    def image(a):
        a = np.swapaxes(a, -2, -1) if transpose else a
        return np.rot90(a, quarter_turns, axes=(-2, -1)).copy()

    x = np.random.default_rng(0).normal(size=(8, 8, 8)).astype(np.float32)
    y = np.asarray(attn(jnp.asarray(x), state, F32)[0])
    moved = np.asarray(attn(jnp.asarray(image(x)), state, F32)[0])
    np.testing.assert_allclose(moved, image(y), atol=1e-5)


RGSA_NET = (
    "resnet:2x8,heads=pooled,layout=pre,block=convnext,expand=2,"
    "pool_every=2,pool_channels=4,scan=rays,scan_gates=2"
)


@pytest.mark.parametrize(
    "blocks, kinds",
    [
        ("1", [GatedScan, RayGatedAttention]),
        ("0", [RayGatedAttention, GatedScan]),
        ("all", [RayGatedAttention, RayGatedAttention]),
    ],
)
def test_a_spec_places_the_attention_in_its_blocks(blocks, kinds):
    network, state = make_network(RGSA_NET + f",rgsa_blocks={blocks},rgsa_heads=2")
    assert isinstance(network, AZResnet)
    for block, kind in zip(network.blocks, kinds, strict=True):
        assert isinstance(block, PreActConvNeXt) and isinstance(block.dw, kind)
        if isinstance(block.dw, RayGatedAttention):
            assert block.dw.heads == 2
    obs = jnp.zeros((3, 8, 8, 2), bool)
    (policy, value), _ = jax.vmap(lambda o: network(o, state), axis_name="batch")(obs)
    assert policy.shape == (3, 65) and value.shape == (3, 1)
    with pytest.raises(ValueError, match="rgsa_blocks"):
        make_network(RGSA_NET + ",rgsa_heads=2")


def test_without_a_scan_the_other_blocks_keep_their_filters():
    net = RGSA_NET.replace("scan=rays,scan_gates=2", "dw_taps=rays") + ",rgsa_blocks=0"
    network, _ = make_network(net)
    assert isinstance(network, AZResnet)
    kinds = [type(cast(PreActConvNeXt, b).dw) for b in network.blocks]
    assert kinds == [RayGatedAttention, Depthwise]


def test_a_network_infers_as_it_trained_on_its_batch():
    # every BatchNorm, the attention's projections' and gates' too: after one training step,
    # inference on the same batch gives the outputs training did
    network, state = make_network(RGSA_NET + ",rgsa_blocks=all,rgsa_heads=2")
    obs = jnp.asarray(np.random.default_rng(0).random((8, 8, 8, 2)) < 0.4)

    @eqx.filter_jit
    def run(net, state, x):
        training, state = apply_nn(net, state, x)
        inference, _ = apply_nn(eqx.nn.inference_mode(net), state, x)
        return training, inference

    training, inference = run(network, state, obs)
    for a, b in zip(inference, training, strict=True):
        np.testing.assert_allclose(a, b, atol=1e-4, rtol=1e-4)


def test_a_2x32_trains_with_finite_gradients_on_every_attention_parameter():
    net = (
        "resnet:2x32,pool_every=2,heads=pooled,pool_channels=8,layout=pre,block=convnext,"
        "expand=2,scan=rays,parity=true,rgsa_blocks=all,rgsa_heads=4"
    )
    network, state = make_network(net, train_dtype="bfloat16")
    # the blocks' output norms' scales start at 0 (zero gamma): nothing before them has a
    # gradient until they move
    network = eqx.tree_at(
        lambda n: [b.project_norm.weight for b in n.blocks],  # pyright: ignore
        network,
        [jnp.ones((32,))] * 2,
    )
    params, static = eqx.partition(network, eqx.is_inexact_array)
    obs = jnp.asarray(np.random.default_rng(0).random((16, 8, 8, 2)) < 0.4)
    target = jnp.asarray(np.random.default_rng(1).normal(size=(16, 65)), jnp.float32)

    @jax.jit
    def grads(params):
        def loss(params):
            (policy, value), _ = apply_nn(eqx.combine(params, static), state, obs)
            return jnp.mean((policy - target) ** 2) + jnp.mean(value**2)

        return jax.grad(loss)(params)

    g = grads(params)
    for block in g.blocks:
        attn = cast(RayGatedAttention, cast(PreActConvNeXt, block).dw)
        for leaf in (
            attn.qkv_conv.weight,
            attn.gate_conv.weight,
            attn.log_scale,
            attn.rel_bias,
            attn.out_proj.weight,
            attn.qkv_norm.weight,
            attn.gate_norm.bias,
        ):
            assert np.isfinite(np.asarray(leaf)).all()
            assert np.abs(np.asarray(leaf)).max() > 0
