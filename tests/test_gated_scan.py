"""Othello's gated scan (examples/othello/gated_scan.py): its fast form against its definition,
and in a network."""

import functools
import sys
from pathlib import Path
from typing import cast

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.core import ShapedArray
from test_azresnet import make_variant, observations

from core.networks.azresnet import (
    AZResnet,
    Depthwise,
    PreActConvNeXt,
    conv_norm,
    norm_maker,
)
from core.networks.utils import BATCH_AXIS, apply_nn

sys.path.insert(0, str(Path(__file__).parent.parent / "examples" / "othello"))

from gated_scan import OPEN, GatedScan, scan_lines, scan_mixer, step_axes


def gated_scan(gate: float, channels: int = 2, length: int = 3):
    """A scan along rows and columns whose gates are all `gate` (a constant gate logit), with
    random weights, and its state."""
    scan, state = eqx.nn.make_with_state(GatedScan)(
        channels,
        ((0, 1), (1, 0), (0, -1), (-1, 0)),
        length,
        1,
        key=jax.random.PRNGKey(0),
        make_norm=norm_maker(),
        stats=(1.0, 1.0),
    )
    weight = np.random.default_rng(1).uniform(0.5, 1.5, scan.weight.shape)
    logit = float(np.log(gate / (1 - gate)))
    zero = jnp.zeros_like(scan.gate_conv.weight)
    scan = eqx.tree_at(
        lambda s: (s.weight, s.gate_conv.weight, s.gate_norm.bias),
        scan,
        (
            jnp.asarray(weight, jnp.float32),
            zero,
            jnp.full((1,), logit),  # one gate channel
        ),
    )
    return eqx.nn.inference_mode(scan), state


def line_filter(scan: GatedScan, gate: float) -> Depthwise:
    """The depthwise filter a scan whose gates are all `gate` computes: the tap at distance k
    along a line weighs gate^(k - 1)."""
    taps, weights = [(0, 0)], [scan.weight[:, 0]]
    for d, (dy, dx) in enumerate(scan.steps):
        for k in range(1, scan.length + 1):
            taps.append((k * dy, k * dx))
            weights.append(
                scan.weight[:, 1 + d * scan.length + k - 1] * gate ** (k - 1)
            )
    dw = Depthwise(scan.weight.shape[0], tuple(taps), key=jax.random.PRNGKey(0))
    return eqx.tree_at(lambda d: d.weight, dw, jnp.stack(weights, axis=1))


@pytest.mark.parametrize("gate", [0.999999, 0.5, 1e-6])
def test_gated_lines_with_equal_gates_are_a_line_filter_fading_by_the_gate(gate):
    # open gates: the plain filter along the lines; closed ones: only the nearest square each way
    scan, state = gated_scan(gate)
    x = jnp.asarray(np.random.default_rng(0).normal(size=(2, 5, 5)), jnp.float32)

    y, _ = scan(x, state, jnp.dtype(jnp.float32))

    expected = line_filter(scan, gate)(x, jnp.dtype(jnp.float32))
    np.testing.assert_allclose(y, expected, rtol=1e-4, atol=1e-4)


def test_a_gated_line_stops_at_a_closed_square():
    # one square's gate closed (its own input decides it): what lies beyond it along a line
    # no longer reaches the square filtered
    scan, state = gated_scan(0.999999, channels=1, length=4)
    gate_conv = eqx.tree_at(
        lambda c: c.weight, scan.gate_conv, jnp.full_like(scan.gate_conv.weight, -100.0)
    )
    scan = eqx.tree_at(lambda s: s.gate_conv, scan, gate_conv)
    x = jnp.zeros((1, 1, 5)).at[0, 0, 2].set(1.0)  # the blocking square, at column 2
    far = x.at[0, 0, 4].set(1.0)  # and something beyond it

    near, _ = scan(x, state, jnp.dtype(jnp.float32))
    both, _ = scan(far, state, jnp.dtype(jnp.float32))

    # column 0 sees column 2 (one square between, open) but not column 4 (behind column 2)
    np.testing.assert_allclose(both[0, 0, 0], near[0, 0, 0], atol=1e-6)
    # column 3 sees column 4 directly
    assert abs(float(both[0, 0, 3] - near[0, 0, 3])) > 0.1


def unrolled_scan(scan: GatedScan, x, state, dtype):
    """GatedScan's definition computed step by step, the reference for its fast form: along
    each direction, shift and multiply by each square passed."""
    channels, height, width = x.shape
    g, state = scan.gates(x, state, dtype)
    g = g.reshape(scan.axis_gates, -1, height, width)  # each axis's gates
    g = jnp.repeat(g, channels // g.shape[1], axis=1)
    n = scan.length * max(abs(s) for step in scan.steps for s in step)
    pad = ((0, 0), (n, n), (n, n))
    xf = x.astype(jnp.float32)
    xp, gp = jnp.pad(xf, pad), jnp.pad(g, ((0, 0), *pad))

    def shifted(a, dy, dx):
        return a[:, n + dy : n + dy + height, n + dx : n + dx + width]

    y = scan.weight[:, 0, None, None] * xf
    for d, (dy, dx) in enumerate(scan.steps):
        through = jnp.ones_like(xf)
        for k in range(1, scan.length + 1):
            tap = scan.weight[:, 1 + d * scan.length + k - 1, None, None]
            y = y + tap * through * shifted(xp, k * dy, k * dx)
            if k < scan.length:
                through = through * shifted(gp[scan.axes[d]], k * dy, k * dx)
    return y, state


EIGHT_WAYS = tuple((a, b) for a in (-1, 0, 1) for b in (-1, 0, 1) if a or b)


@pytest.mark.parametrize(
    "steps, length, board, offset, axis_gates",
    [
        (EIGHT_WAYS, 7, (8, 8), 2.0, 1),
        # nearly closed gates, and so closed that their products underflow
        (EIGHT_WAYS, 7, (8, 8), -4.0, 1),
        (EIGHT_WAYS, 7, (8, 8), -60.0, 1),
        # a grid that isn't square, lines longer than it, one way only
        (((0, 1), (1, 1)), 6, (3, 5), 0.0, 1),
        # steps that skip squares, and two that reach one square by different paths
        (((1, 2), (0, 1), (0, 2)), 4, (6, 7), 1.0, 1),
        # no square between any two: nothing is gated
        (((0, 1), (-1, 0)), 1, (4, 4), 2.0, 1),
        # gates split by direction: orthogonal and diagonal, and rows, columns, diagonals
        # and antidiagonals; 2 with steps that skip squares, which count as diagonal
        (EIGHT_WAYS, 7, (8, 8), 2.0, 2),
        (EIGHT_WAYS, 7, (8, 8), -4.0, 2),
        (EIGHT_WAYS, 7, (8, 8), 1.0, 4),
        (((1, 2), (0, 1), (0, 2)), 4, (6, 7), 1.0, 2),
    ],
)
def test_a_gated_scan_is_its_unrolled_definition_with_its_gradients(
    steps, length, board, offset, axis_gates
):
    rng = np.random.default_rng(0)
    scan, state = eqx.nn.make_with_state(GatedScan)(
        6,
        steps,
        length,
        3,
        axis_gates,
        key=jax.random.PRNGKey(0),
        make_norm=norm_maker(),
        stats=(1.0, 1.0),
    )
    # the axes' offsets apart, so that each axis's gates differ
    offsets = offset + jnp.repeat(jnp.arange(axis_gates, dtype=jnp.float32), 3)
    scan = eqx.tree_at(lambda s: s.gate_norm.bias, scan, offsets)
    params, static = eqx.partition(scan, eqx.is_inexact_array)
    x = jnp.asarray(rng.normal(size=(3, 6, *board)), jnp.float32)
    cotangent = jnp.asarray(rng.normal(size=x.shape), jnp.float32)

    def outputs_and_gradients(call):
        # batched and training, as the trainer runs it
        def batched(params, x):
            scan = eqx.combine(params, static)
            fresh = jax.tree.map(lambda a: a, state)  # a state is used once
            return jax.vmap(
                lambda x: call(scan, x, fresh, jnp.dtype(jnp.float32))[0],
                axis_name=BATCH_AXIS,
            )(x)

        @jax.jit
        def run(params, x):
            y, pull = jax.vjp(batched, params, x)
            return y, pull(cotangent), batched(params, x)  # also undifferentiated

        return jax.tree.leaves(run(params, x))

    actual = outputs_and_gradients(GatedScan.__call__)
    expected = outputs_and_gradients(unrolled_scan)
    for a, b in zip(actual, expected, strict=True):
        np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-5)


def test_a_gated_scan_multiplies_no_open_term_by_gates():
    # the terms with no square between (the center tap and the adjacent squares) have slots of
    # their own, which slot_sum doesn't multiply by a gate product, and no path of their own
    lines = scan_lines(EIGHT_WAYS, (0,) * 8, 7, 8, 8)
    for table in (lines.forward, lines.backward):
        live = table.mask > 0
        opened, gated = live & (table.path == OPEN), live & (table.path != OPEN)
        assert (
            opened.sum() == 64 + 4 * 8 * 7 + 4 * 7 * 7
        )  # center, orthogonal, diagonal
        assert not (opened.any(axis=0) & gated.any(axis=0)).any()
        assert opened.any(axis=0).sum() == 9
    assert (lines.open_taps.path == OPEN)[lines.open_taps.mask > 0].all()
    assert (lines.gated_taps.path != OPEN)[lines.gated_taps.mask > 0].all()
    assert (lines.between.sum(axis=1) > 0).all()


def operand_dtypes(eqn) -> set:
    """The dtypes of a jaxpr equation's operands."""
    return {cast(ShapedArray, v.aval).dtype for v in eqn.invars}


@pytest.mark.parametrize(
    "inference, dtype", [(True, "float32"), (False, "float32"), (False, "bfloat16")]
)
def test_a_gated_scans_matrix_products_ask_for_full_float32(
    monkeypatch, inference, dtype
):
    # a GPU computes float32 matrix products with 10-bit mantissas unless asked not to, which
    # tests on the CPU can't see: the scan was 1e-3 off there. Training at bfloat16 too. XLA's
    # ops, as on a GPU the kernels don't take (the kernels have no matrix products)
    import gated_scan as scan_module

    monkeypatch.setattr(scan_module, "KERNEL", "xla")
    scan, state = gated_scan(0.5)
    scan = eqx.nn.inference_mode(scan, inference)
    params, static = eqx.partition(scan, eqx.is_inexact_array)
    x = jnp.ones((3, 2, 5, 5))

    def forward_and_backward(params, x):
        def apply(params, x):
            fresh = jax.tree.map(lambda a: a, state)
            scan = eqx.combine(params, static)
            # a batch, for training's BatchNorm
            return jax.vmap(
                lambda x: scan(x, fresh, jnp.dtype(dtype))[0], axis_name=BATCH_AXIS
            )(x)

        y, pull = jax.vjp(apply, params, x)
        return pull(y)

    products = [
        eqn
        for eqn in jax.make_jaxpr(forward_and_backward)(params, x).eqns
        if eqn.primitive.name == "dot_general"
    ]

    assert (
        len(products) >= 3
    )  # the paths' gates, their transpose, and the taps' weights
    highest = jax.lax.Precision.HIGHEST
    for eqn in products:
        precision = eqn.params["precision"]
        assert precision is not None and set(precision) == {highest}
        assert operand_dtypes(eqn) == {jnp.dtype(jnp.float32)}


def test_a_gated_scan_infers_at_bfloat16_from_bfloat16_factors_summed_in_float32(
    monkeypatch,
):
    # self-play's inference as XLA's ops: the paths' product and the line sum take bfloat16
    # factors (on a GPU, tensor cores and half the bytes), their sums float32, close to
    # float32's outputs
    import gated_scan as scan_module

    monkeypatch.setattr(scan_module, "KERNEL", "xla")
    scan, state = gated_scan(0.5)
    x = jnp.asarray(np.random.default_rng(0).normal(size=(2, 5, 5)), jnp.float32)
    bf16 = jnp.dtype(jnp.bfloat16)

    products = [
        eqn
        for eqn in jax.make_jaxpr(lambda x: scan(x, state, bf16)[0])(x).eqns
        if eqn.primitive.name == "dot_general"
    ]
    (paths,) = products
    assert operand_dtypes(paths) == {bf16}
    assert paths.params["preferred_element_type"] == jnp.float32

    y, _ = scan(x, state, bf16)
    expected, _ = scan(x, state, jnp.dtype(jnp.float32))
    assert y.dtype == jnp.float32
    np.testing.assert_allclose(y, expected, rtol=0.02, atol=0.02)


# a scan along rows and columns of a test network's 3 x 3 inputs, 2 gate channels of its 6
SCANNED = {"mixer": scan_mixer(((0, 1), (1, 0), (0, -1), (-1, 0)), length=2, gates=2)}


def test_a_scanned_network_infers_as_it_trained_on_its_batch():
    # the gates' BatchNorm too: after one training step, inference on the same batch gives the
    # outputs training did
    net, state = make_variant("normalized convnext", **SCANNED)
    assert all(
        isinstance(b, PreActConvNeXt) and isinstance(b.dw, GatedScan)
        for b in net.blocks
    )
    x = observations(np.random.default_rng(0), batch_size=8)

    @eqx.filter_jit
    def run(net, state, x):
        training, state = apply_nn(net, state, x)
        inference, _ = apply_nn(eqx.nn.inference_mode(net), state, x)
        return training, inference

    training, inference = run(net, state, x)

    for a, b in zip(inference, training, strict=True):
        np.testing.assert_allclose(a, b, atol=1e-4, rtol=1e-4)


def test_a_scanned_trunk_starts_as_the_stem():
    net, state = make_variant("normalized convnext", norm="channel", **SCANNED)
    x = jnp.moveaxis(observations(np.random.default_rng(0), 1)[0], -1, 0)
    dtype = jnp.dtype("float32")
    assert net.stem_norm is not None  # a ConvNeXt trunk's default

    trunk = stem = conv_norm(net.stem_conv, net.stem_norm, x, state, dtype)[0]
    for block in net.blocks:
        trunk, _ = block(trunk, state, dtype)

    np.testing.assert_allclose(trunk, stem, atol=1e-6)


def test_a_gated_scan_returns_float32_whatever_its_dtype():
    # the normalization after it computes in float32: rounding to bfloat16 between would only add
    # error, to the outputs and to the gradients coming back
    scan, state = gated_scan(0.5)
    x = jnp.asarray(np.random.default_rng(0).normal(size=(2, 5, 5)), jnp.bfloat16)
    y, _ = scan(x, state, jnp.dtype(jnp.bfloat16))
    assert y.dtype == jnp.float32


def test_gates_start_open_by_their_norms_offset_alone():
    # one learned offset to the gate logits, the norm's, starting at GATE_OFFSET
    from gated_scan import GATE_OFFSET

    scan, state = eqx.nn.make_with_state(GatedScan)(
        4,
        EIGHT_WAYS,
        3,
        2,
        key=jax.random.PRNGKey(0),
        make_norm=norm_maker(),
        stats=(1.0, 1.0),
    )
    params = jax.tree.leaves(eqx.filter(scan, eqx.is_inexact_array))
    assert sum(p.size for p in params) == scan.weight.size + 4 * 2 + 2 + 2
    gates, _ = eqx.nn.inference_mode(scan).gates(
        jnp.zeros((4, 3, 3)), state, jnp.float32
    )
    np.testing.assert_allclose(gates, jax.nn.sigmoid(GATE_OFFSET), rtol=1e-4)


def test_a_converted_checkpoint_computes_as_the_old_layout_did(tmp_path):
    # the old layout: the pooling biases' maps had offsets of their own, the gates an offset
    # beside their norm's, and the offsets now frozen had drifted. Converted, the network computes
    # the same, in training and in inference, with the frozen offsets zeroed
    from convert_bias_layout import convert_checkpoint, frozen_offsets
    from game import load_checkpoint, make_network

    spec = (
        "resnet:2x16,pool_every=1,heads=pooled,pool_channels=4,head_channels=8,layout=pre,"
        "block=convnext,expand=2,scan=rays,scan_gates=2,scan_length=2"
    )
    network, state = make_network(spec)
    rng = np.random.default_rng(0)
    params, static = eqx.partition(network, eqx.is_inexact_array)
    params = jax.tree.map(
        lambda x: x + 0.3 * rng.normal(size=x.shape).astype(x.dtype), params
    )
    network = eqx.combine(params, static)
    x = jnp.asarray(rng.random((16, 8, 8, 2)) < 0.4)
    for _ in range(3):  # BatchNorm statistics
        _, state = apply_nn(network, state, x)

    def with_offset(linear: eqx.nn.Linear) -> eqx.nn.Linear:
        out = linear.out_features
        assert isinstance(out, int)
        biased = eqx.nn.Linear(linear.in_features, out, key=jax.random.PRNGKey(1))
        bias = rng.normal(size=out).astype(np.float32)
        return eqx.tree_at(
            lambda m: (m.weight, m.bias), biased, (linear.weight, jnp.asarray(bias))
        )

    old = eqx.tree_at(
        lambda n: [b.pool_linear for b in n.blocks] + [n.heads.policy_pool_linear],
        network,
        [with_offset(b.pool_linear) for b in network.blocks]
        + [with_offset(network.heads.policy_pool_linear)],
    )
    gate_offsets = [rng.normal(size=2).astype(np.float32) for _ in network.blocks]
    reference = eqx.tree_at(
        lambda n: [b.dw.gate_norm.bias for b in n.blocks],
        old,
        [b.dw.gate_norm.bias + o for b, o in zip(old.blocks, gate_offsets)],
    )
    # the old file: the gate offsets followed their norms
    path = tmp_path / "old.eqx"
    tree = (eqx.filter(old, eqx.is_inexact_array), state)
    with open(path, "wb") as f:
        for leaf_path, leaf in jax.tree_util.tree_flatten_with_path(tree)[0]:
            np.save(f, np.asarray(leaf))
            name = jax.tree_util.keystr(leaf_path)
            if name.endswith(".dw.gate_norm.bias"):
                np.save(f, gate_offsets[int(name.split("blocks[")[1].split("]")[0])])

    convert_checkpoint(str(path), str(tmp_path / "new.eqx"), spec)
    converted, (new_params, new_state) = load_checkpoint(
        str(tmp_path / "new.eqx"), spec
    )
    converted = eqx.combine(new_params, converted)
    assert isinstance(converted, AZResnet)

    leaves = {
        jax.tree_util.keystr(p): leaf
        for p, leaf in jax.tree_util.tree_flatten_with_path(new_params)[0]
    }
    frozen = frozen_offsets(converted)
    assert len(frozen) == 3  # each block's norm's, and the last block's project norm's
    for suffix, channels in frozen:
        assert np.all(np.asarray(leaves[suffix])[:channels] == 0)
    for inference in (False, True):
        mode = eqx.nn.inference_mode if inference else lambda n: n
        expected, _ = apply_nn(mode(reference), state, x)
        actual, _ = apply_nn(mode(converted), new_state, x)
        for a, b in zip(actual, expected, strict=True):
            np.testing.assert_allclose(a, b, atol=2e-5)


def definition64(steps, axes, length, board, x, logits, weight):
    """The scan of a batch laid out as the kernels take it, (batch, squares, channels), the
    logits (batch, squares, axes, gates), by its definition, in float64: each tap's weight
    times the gates between, of its step's axis."""
    height, width = board
    group = x.shape[-1] // logits.shape[-1]
    y = weight[:, 0] * x
    for d, (dy, dx) in enumerate(steps):
        gates = jax.nn.sigmoid(logits[:, :, axes[d]])
        for p in range(height * width):
            row, col = divmod(p, width)
            through = jnp.ones_like(gates[:, p])
            for k in range(1, length + 1):
                r, c = row + k * dy, col + k * dx
                if not (0 <= r < height and 0 <= c < width):
                    break
                q = r * width + c
                tap = weight[:, 1 + d * length + k - 1] * x[:, q]
                y = y.at[:, p].add(jnp.repeat(through, group, axis=-1) * tap)
                through = through * gates[:, q]
    return y


KERNEL_CASES = [
    (EIGHT_WAYS, 7, (8, 8), 1),
    # boards and step counts that aren't powers of two, lines longer than the board
    (((0, 1), (1, 1)), 6, (3, 5), 1),
    # steps that skip squares
    (((1, 2), (0, 1), (0, 2)), 4, (6, 7), 1),
    # gates split by direction
    (EIGHT_WAYS, 7, (8, 8), 2),
    (EIGHT_WAYS, 7, (8, 8), 4),
    (((0, 1), (1, 1)), 6, (3, 5), 2),
]


@pytest.mark.parametrize("steps, length, board, axis_gates", KERNEL_CASES)
def test_the_kernels_are_the_scans_definition_with_its_gradients(
    steps, length, board, axis_gates
):
    # in Pallas's interpreter, against the definition in float64, gate logits from -12 to 12:
    # where a gate is near 1 its logit's gradient keeps its digits
    from gated_scan_kernel import Config, backward, forward

    rng = np.random.default_rng(0)
    batch, channels, gates = 3, 8, 2
    squares, taps = board[0] * board[1], 1 + len(steps) * length
    x = rng.normal(size=(batch, squares, channels))
    logits = rng.uniform(-12, 12, size=(batch, squares, axis_gates, gates))
    weight = rng.normal(size=(channels, taps))
    ybar = rng.normal(size=x.shape)
    axes = step_axes(steps, axis_gates)
    config = Config(steps, axes, length, *board, interpret=True)

    def f32(a):
        return jnp.asarray(a, jnp.float32)

    y = forward(config, f32(x), f32(logits), f32(weight))
    grads = backward(config, f32(x), f32(logits), f32(weight), f32(ybar))
    with jax.enable_x64(True):
        args = [jnp.asarray(a, jnp.float64) for a in (x, logits, weight)]
        expected, pull = jax.vjp(
            lambda x, z, w: definition64(steps, axes, length, board, x, z, w), *args
        )
        expected_grads = pull(jnp.asarray(ybar, jnp.float64))
        expected = np.asarray(expected)
        expected_grads = [np.asarray(g) for g in expected_grads]

    np.testing.assert_allclose(y, expected, rtol=1e-5, atol=1e-5)
    # relative to each element, down to a floor: float32 sums that cancel to near 0 are about
    # 1e-7 of the largest off (x's, the weights'). The logits' floor is lower, 1e-9 of the
    # largest: where a gate is near 1 its slope must keep its digits (g (1 - g) would be 1e-2
    # off at logit 12), but a cancelling sum along one axis's lines is still 1e-9 off
    floors = (1e-2, 1e-5, 1e-2)
    for floor, actual, wanted in zip(floors, grads, expected_grads, strict=True):
        assert actual.dtype == jnp.float32
        scale = np.abs(wanted) + floor * np.abs(wanted).max()
        assert np.max(np.abs(np.asarray(actual) - wanted) / scale) < 1e-4


SMALL_SCAN = (
    "resnet:2x16,pool_every=1,heads=pooled,pool_channels=4,head_channels=8,layout=pre,"
    "block=convnext,expand=2,scan=rays,scan_gates=2,scan_length=2"
)


def network_gradients(remat: bool, micro_batches: int, spec: str = SMALL_SCAN):
    """A small scanned network's loss gradients and outputs, its batch in `micro_batches`
    summed in a scan as train.py's --grad-accum does, its blocks rematerialized as --remat."""
    from game import make_network

    from core.training.loss_fns import az_default_loss_fn

    sys.path.insert(0, str(Path(__file__).parent.parent / "examples" / "othello"))
    from bench_nets import random_batch

    network, state = make_network(spec, remat=remat)
    batch = random_batch(np.random.default_rng(0), 8)
    params, static = eqx.partition(network, eqx.is_inexact_array)

    def loss(params, micro):
        value, _ = az_default_loss_fn(eqx.combine(params, static), state, micro)
        return value

    micro = jax.tree.map(lambda a: a.reshape(micro_batches, -1, *a.shape[1:]), batch)

    @jax.jit
    def run(params, micro):
        def step(total, m):
            return jax.tree.map(jnp.add, total, jax.grad(loss)(params, m)), None

        zero = jax.tree.map(jnp.zeros_like, params)
        grads, _ = jax.lax.scan(step, zero, micro)
        inference, _ = apply_nn(
            eqx.nn.inference_mode(network), state, batch.observation_nn
        )
        return grads, inference

    return jax.tree.leaves(run(params, micro))


@pytest.mark.parametrize(
    "remat, micro_batches, spec",
    [
        (False, 1, SMALL_SCAN),
        (True, 2, SMALL_SCAN),
        (False, 1, SMALL_SCAN + ",scan_axis_gates=2"),
        (True, 2, SMALL_SCAN + ",scan_axis_gates=4"),
    ],
)
def test_a_network_trains_on_the_kernels_as_on_xlas_ops(
    monkeypatch, remat, micro_batches, spec
):
    import gated_scan as scan_module

    monkeypatch.setattr(scan_module, "KERNEL", "xla")
    expected = network_gradients(remat, micro_batches, spec)
    monkeypatch.setattr(scan_module, "KERNEL", "interpret")
    actual = network_gradients(remat, micro_batches, spec)

    for a, b in zip(actual, expected, strict=True):
        np.testing.assert_allclose(a, b, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("axis_gates", [1, 2])
def test_the_kernels_under_any_vmap_are_the_scan(monkeypatch, axis_gates):
    # vmapped twice, with weights vmapped too, and gradients vmapped (each board's own)
    import gated_scan as scan_module

    rng = np.random.default_rng(0)
    scan, state = eqx.nn.make_with_state(GatedScan)(
        4,
        EIGHT_WAYS,
        2,
        2,
        axis_gates,
        key=jax.random.PRNGKey(0),
        make_norm=norm_maker(),
        stats=(1.0, 1.0),
    )
    scan = eqx.nn.inference_mode(scan)
    x = jnp.asarray(rng.normal(size=(2, 3, 4, 4, 4)), jnp.float32)
    weights = jnp.asarray(rng.normal(size=(2, *scan.weight.shape)), jnp.float32)

    def apply(weight, x):
        s = eqx.tree_at(lambda s: s.weight, scan, weight)
        return s(x, state, jnp.dtype(jnp.float32))[0]

    def run():
        twice = jax.vmap(jax.vmap(apply, (None, 0)), (None, 0))(scan.weight, x)
        weighted = jax.vmap(jax.vmap(apply, (None, 0)))(weights, x)
        per_board = jax.vmap(jax.grad(lambda w, x: apply(w, x).sum()), (None, 0))(
            scan.weight, x[0]
        )
        return twice, weighted, per_board

    monkeypatch.setattr(scan_module, "KERNEL", "xla")
    expected = run()
    monkeypatch.setattr(scan_module, "KERNEL", "interpret")
    actual = run()
    for a, b in zip(actual, expected, strict=True):
        np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-5)


def test_the_gate_axes_split_orthogonal_from_diagonal_steps():
    assert step_axes(EIGHT_WAYS, 1) == (0,) * 8
    # (-1, -1) (-1, 0) (-1, 1) (0, -1) (0, 1) (1, -1) (1, 0) (1, 1)
    assert step_axes(EIGHT_WAYS, 2) == (1, 0, 1, 0, 0, 1, 0, 1)
    assert step_axes(EIGHT_WAYS, 4) == (2, 1, 3, 0, 0, 3, 1, 2)
    with pytest.raises(ValueError):
        step_axes(((1, 2),), 4)
    with pytest.raises(ValueError):
        step_axes(EIGHT_WAYS, 3)


def test_split_gates_double_the_gate_convolution_alone():
    # 2x32's 8 gate channels as 8 orthogonal and 8 diagonal ones: the gate convolution and its
    # norm twice as wide, all starting at GATE_OFFSET, nothing else changed
    from gated_scan import GATE_OFFSET

    def scan(axis_gates):
        return eqx.nn.make_with_state(GatedScan)(
            32,
            EIGHT_WAYS,
            7,
            8,
            axis_gates,
            key=jax.random.PRNGKey(0),
            make_norm=norm_maker(),
            stats=(1.0, 1.0),
        )[0]

    one, two = scan(1), scan(2)
    assert one.gate_conv.weight.shape == (8, 32, 1, 1)
    assert two.gate_conv.weight.shape == (16, 32, 1, 1)
    assert two.weight.shape == one.weight.shape == (32, 57)
    np.testing.assert_array_equal(two.gate_norm.bias, np.full(16, GATE_OFFSET))


def test_the_kernels_gradients_are_float64_finite_differences():
    # each of x's, the logits' and the weights' gradients along random directions, against
    # central differences of the definition in float64, at gates split 2 ways
    from gated_scan_kernel import Config, backward

    steps, length, board, axis_gates = EIGHT_WAYS, 7, (8, 8), 2
    rng = np.random.default_rng(1)
    batch, channels, gates = 2, 8, 2
    x = rng.normal(size=(batch, 64, channels))
    logits = rng.uniform(-4, 4, size=(batch, 64, axis_gates, gates))
    weight = rng.normal(size=(channels, 57))
    ybar = rng.normal(size=x.shape)
    axes = step_axes(steps, axis_gates)
    config = Config(steps, axes, length, *board, interpret=True)
    grads = backward(
        config, *(jnp.asarray(a, jnp.float32) for a in (x, logits, weight, ybar))
    )

    with jax.enable_x64(True):

        def loss(*args):
            args = [jnp.asarray(a, jnp.float64) for a in args]
            y = definition64(steps, axes, length, board, *args)
            return float(jnp.sum(y * ybar))

        eps = 1e-5
        for i, grad in enumerate(grads):
            for _ in range(3):
                args = [x, logits, weight]
                v = rng.normal(size=args[i].shape)
                up, down = list(args), list(args)
                up[i], down[i] = args[i] + eps * v, args[i] - eps * v
                numeric = (loss(*up) - loss(*down)) / (2 * eps)
                analytic = float(np.sum(np.asarray(grad, np.float64) * v))
                assert abs(analytic - numeric) < 1e-5 * (1 + abs(numeric))


def symmetry(m: np.ndarray, side: int):
    """A board symmetry, (row, col) about the center by the 2 x 2 matrix `m`: the flat index
    each square maps from, for arrays (..., side * side)."""
    center = (side - 1) / 2
    source = np.zeros(side * side, np.int64)
    inverse = np.round(np.linalg.inv(m)).astype(int)
    for p in range(side * side):
        r, c = divmod(p, side)
        sr, sc = inverse @ np.array([r - center, c - center]) + center
        source[p] = round(sr) * side + round(sc)
    return source


D4 = [
    np.array(m)
    for m in (
        [[1, 0], [0, 1]],
        [[0, -1], [1, 0]],
        [[-1, 0], [0, -1]],
        [[0, 1], [-1, 0]],
        [[1, 0], [0, -1]],
        [[-1, 0], [0, 1]],
        [[0, 1], [1, 0]],
        [[0, -1], [-1, 0]],
    )
]


@pytest.mark.parametrize("axis_gates", [1, 2, 4])
@pytest.mark.parametrize("kernel", [False, True])
def test_split_gates_are_equivariant_under_the_boards_symmetries(axis_gates, kernel):
    # for each of the 8 symmetries: the scan of the turned board, with the weights' directions
    # turned and each axis's gates moved to the axis its steps turn to, is the scan turned.
    # Each symmetry must map a gate axis's steps onto one axis's: orthogonal to orthogonal and
    # diagonal to diagonal (and, at 4, rows and columns to rows or columns)
    from gated_scan import xla_batched
    from gated_scan_kernel import Config, forward

    rng = np.random.default_rng(0)
    steps, length, side, channels, gates = EIGHT_WAYS, 7, 8, 8, 2
    axes = step_axes(steps, axis_gates)
    config = Config(steps, axes, length, side, side, interpret=True)
    scan = functools.partial(forward if kernel else xla_batched, config)
    x = jnp.asarray(rng.normal(size=(1, 64, channels)), jnp.float32)
    logits = jnp.asarray(rng.normal(size=(1, 64, axis_gates, gates)), jnp.float32)
    weight = jnp.asarray(rng.normal(size=(channels, 1 + 8 * length)), jnp.float32)
    y = scan(x, logits, weight)

    for m in D4:
        source = symmetry(m, side)
        turned = [steps.index(tuple(int(v) for v in m @ np.array(s))) for s in steps]
        axis_to = {}
        for d, t in enumerate(turned):
            assert axis_to.setdefault(axes[d], axes[t]) == axes[t]
        assert sorted(axis_to.values()) == list(range(axis_gates))
        w = np.asarray(weight).copy()
        for d, t in enumerate(turned):
            w[:, 1 + t * length : 1 + (t + 1) * length] = weight[
                :, 1 + d * length : 1 + (d + 1) * length
            ]
        z = np.zeros_like(np.asarray(logits))
        for a, b in axis_to.items():
            z[:, :, b] = np.asarray(logits)[:, source, a]
        y_turned = scan(x[:, source], jnp.asarray(z), jnp.asarray(w))
        np.testing.assert_allclose(y_turned, y[:, source], rtol=1e-5, atol=1e-5)


TWO_BY_32 = (
    "resnet:2x32,pool_every=2,heads=pooled,pool_channels=8,layout=pre,block=convnext,"
    "expand=2,scan=rays,parity=true"
)


def test_a_2x32_with_split_gates_trains_on_the_kernels_as_on_xlas_ops(monkeypatch):
    # the rapid bench's net at scan_axis_gates=2: 16 gate channels a block, and a training
    # step's gradients through the kernels as through XLA's ops, both axes' gates learning
    import gated_scan as scan_module
    from game import make_network

    network, _ = make_network(TWO_BY_32 + ",scan_axis_gates=2")
    assert isinstance(network, AZResnet)
    for block in network.blocks:
        assert isinstance(block, PreActConvNeXt) and isinstance(block.dw, GatedScan)
        assert block.dw.gate_conv.out_channels == 16 and block.dw.axis_gates == 2

    monkeypatch.setattr(scan_module, "KERNEL", "xla")
    expected = network_gradients(False, 1, TWO_BY_32 + ",scan_axis_gates=2")
    monkeypatch.setattr(scan_module, "KERNEL", "interpret")
    actual = network_gradients(False, 1, TWO_BY_32 + ",scan_axis_gates=2")
    for a, b in zip(actual, expected, strict=True):
        assert np.isfinite(a).all()
        np.testing.assert_allclose(a, b, rtol=1e-4, atol=1e-5)
