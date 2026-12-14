"""export_native.py's JAX export of donnager's -native.npz: the file weights.h reads, its float
arrays the network's, its quantized network close to the network, and as donnager computes it."""

import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "examples" / "othello"))

# donnager's architecture at 2x64, with a tanh value, and with win/draw/loss and margin heads
DONNAGER_SPEC = (
    "resnet:2x64,pool_every=1,heads=pooled,pool_channels=16,layout=pre,block=convnext,expand=2,"
    "scan=rays,parity=true,pool_film=true,orbit_bias=true,value_pool_norm=true"
)
OUTCOME_SPEC = DONNAGER_SPEC + ",value_head=wdl,score_head=margin"
SPECS = pytest.mark.parametrize(
    "spec", [DONNAGER_SPEC, OUTCOME_SPEC], ids=["tanh", "wdl-margin"]
)


def random_network(spec: str, seed: int = 1):
    """A network of `spec`, every weight nonzero and its normalizations not the identity, its
    value's last layer scaled down off tanh's saturation; with its state."""
    from game import make_network

    network, state = make_network(spec)
    rng = np.random.default_rng(seed)
    params, static = eqx.partition(network, eqx.is_inexact_array)
    params = jax.tree.map(
        lambda x: (
            x
            + (0.3 if x.ndim == 1 else 0.05) * rng.normal(size=x.shape).astype(x.dtype)
        ),
        params,
    )
    network = eqx.combine(params, static)
    weight = network.heads.value_linear.weight
    network = eqx.tree_at(lambda m: m.heads.value_linear.weight, network, 0.02 * weight)
    return eqx.nn.inference_mode(network), state


def positions(n: int, seed: int = 0) -> np.ndarray:
    """(n, 8, 8, 2) bool boards, discs of the two sides on distinct squares, odd and even
    counts."""
    rng = np.random.default_rng(seed)
    who = rng.choice(3, size=(n, 8, 8), p=[0.4, 0.3, 0.3])
    return np.stack([who == 1, who == 2], axis=-1)


def params_of(network):
    return eqx.filter(network, eqx.is_inexact_array)


def exported(exporter, network, state, x, path: Path, **kwargs) -> Path:
    path.write_bytes(exporter.export_bytes(params_of(network), state, x, **kwargs))
    return path


def network_outputs(network, state, x: np.ndarray) -> dict[str, np.ndarray]:
    """The JAX network's outputs on (n, 8, 8, 2) observations, by `native_outputs`' names."""

    def one(observation):
        (logits, value, outputs), _ = network(observation, state, train_outputs=True)
        return logits, value[0], outputs

    logits, values, outputs = jax.vmap(one)(jnp.asarray(x))
    out = {"logits": logits, "values": values}
    out["value"] = outputs["wdl"] if "wdl" in outputs else jnp.arctanh(values)[:, None]
    if "score" in outputs:
        out["score"] = outputs["score"]
    return {name: np.asarray(a) for name, a in out.items()}


def native(path: Path, x: np.ndarray, quantized: bool = True) -> dict[str, np.ndarray]:
    from export_native import native_outputs

    out = native_outputs(np.load(path), x, quantized)
    return {name: np.asarray(a) for name, a in out.items()}


def errors(path: Path, network, state, x: np.ndarray) -> tuple[float, float]:
    """The mean absolute errors of the logits and values of `path`'s quantized network to
    `network`'s."""
    got, want = native(path, x), network_outputs(network, state, x)
    return (
        float(np.abs(got["logits"] - want["logits"]).mean()),
        float(np.abs(got["values"] - want["values"]).mean()),
    )


@SPECS
def test_the_quantized_network_is_close_to_the_network(spec, tmp_path):
    from export_native import NativeExporter

    network, state = random_network(spec)
    x = positions(64)
    path = exported(NativeExporter(network), network, state, x, tmp_path / "net.npz")
    # about 7e-4 and 1e-5 (the logits about 0.06 in size, the values 0.15), on the calibration
    # and on positions it wasn't calibrated on
    for seed in (0, 1):
        logit_error, value_error = errors(path, network, state, positions(64, seed))
        assert logit_error < 2e-3, logit_error
        assert value_error < 5e-5, value_error


@SPECS
def test_the_float_arrays_are_the_network_permuted_and_bias_corrected(spec, tmp_path):
    from export_native import FIELDS, NativeExporter, file_shape, forward, int8_conv

    network, state = random_network(spec)
    x = positions(64)
    path = exported(NativeExporter(network), network, state, x, tmp_path / "net.npz")
    a = np.load(path)
    float_network, want = (
        native(path, x, quantized=False),
        network_outputs(network, state, x),
    )
    # each block's hidden channels permuted alike in expand, its pooling and project: the
    # policy as the network's
    np.testing.assert_allclose(float_network["logits"], want["logits"], atol=1e-6)
    # and the value's and score's last biases, only, moved by the correction
    heads = network.heads
    for name, linear in [("value", heads.value_linear), ("score", heads.score_linear)]:
        if linear is None:
            assert name not in float_network
            continue
        np.testing.assert_allclose(a[f"{name}_out.w"], linear.weight, rtol=1e-6)
        shift = a[f"{name}_out.b"] - np.asarray(linear.bias)
        np.testing.assert_allclose(
            float_network[name] - shift, want[name], atol=1e-5, err_msg=name
        )

    # corrected, the quantized network's value and score average the network's on the
    # calibration
    quantized = native(path, x)
    for name in ("value", "score"):
        if name in want:
            np.testing.assert_allclose(
                quantized[name].mean(0), want[name].mean(0), atol=1e-5, err_msg=name
            )

    # each block's hidden channels by how often they're positive in the quantized network, least
    # first
    p = {name: jnp.asarray(v, jnp.float32) for name, v in a.items()}
    positive = []

    def conv(name, h):
        if name.endswith(".project"):
            positive.append(np.asarray((h > 0).sum((0, 1, 2))))
        return int8_conv({f: p[f"q.{name}.{f}"] for f in FIELDS}, h)

    forward(p, jnp.asarray(x, jnp.float32), file_shape(a), conv, lambda *_: None)
    assert len(positive) == 2
    for counts in positive:
        assert (np.diff(counts) >= 0).all(), counts


def test_the_value_pool_norms_own_eps_folds_into_the_value_hidden_layer(tmp_path):
    from export_native import NativeExporter

    from core.networks.azresnet import inference_affine

    network, state = random_network(DONNAGER_SPEC + ",value_pool_norm_eps=1e-3")
    bn = network.heads.value_pool_norm
    assert isinstance(bn, eqx.nn.BatchNorm) and bn.eps == 1e-3
    assert bn.batch_counter is not None and bn.batch_state_index is not None
    # pooled features of variances about eps and below, where it bounds their scales
    rng = np.random.default_rng(0)
    var = (10 ** rng.uniform(-5, -2, size=bn.input_size)).astype(np.float32)
    mean = (0.1 * rng.normal(size=bn.input_size)).astype(np.float32)
    steps = 3
    debias = np.float32(1 - bn.momentum**steps)
    state = state.set(
        bn.batch_counter, jnp.zeros_like(state.get(bn.batch_counter)) + steps
    )
    state = state.set(
        bn.batch_state_index, (jnp.asarray(debias * mean), jnp.asarray(debias * var))
    )
    scale, offset = inference_affine(bn, state)
    assert bn.weight is not None
    assert np.all(np.abs(scale) <= np.abs(bn.weight) / np.sqrt(1e-3) * (1 + 1e-5))

    x = positions(64)
    path = exported(NativeExporter(network), network, state, x, tmp_path / "net.npz")
    a = np.load(path)
    hidden = network.heads.value_hidden
    np.testing.assert_allclose(
        a["value_hidden.w"], hidden.weight * scale[None, :], rtol=1e-5
    )
    np.testing.assert_allclose(
        a["value_hidden.b"], hidden.bias + hidden.weight @ offset, rtol=1e-4, atol=1e-5
    )
    # the float network's value is the network's, but for the export's bias correction
    got, want = native(path, x, quantized=False), network_outputs(network, state, x)
    shift = a["value_out.b"] - np.asarray(network.heads.value_linear.bias)
    np.testing.assert_allclose(got["value"] - shift, want["value"], atol=1e-5)
    # whose scales the default eps would have made up to 10 times larger
    default = np.asarray(bn.weight) / np.sqrt(var + 1e-5)
    assert np.abs(default).max() > 5 * np.abs(scale).max()


def test_later_exports_reuse_the_search_without_compiling_again(tmp_path):
    from export_native import NativeExporter

    network, state = random_network(DONNAGER_SPEC)
    x = positions(64)
    exporter = NativeExporter(network, search_every=3)
    first = exporter.export_bytes(params_of(network), state, x)
    assert exporter.choices is not None
    choices = exporter.choices.copy()
    # with the search's own settings, the same file
    assert exporter.export_bytes(params_of(network), state, x, search=False) == first
    # the weights trained on: still no compilation, and as close to the float network as a search
    trained, _ = random_network(DONNAGER_SPEC, seed=2)
    warm = exported(exporter, trained, state, x, tmp_path / "warm.npz")
    assert exporter.exports == 3
    assert np.array_equal(exporter.choices, choices)
    searched = exported(exporter, trained, state, x, tmp_path / "searched.npz")
    assert exporter.traces == 1
    for w, s in zip(
        errors(warm, trained, state, x),
        errors(searched, trained, state, x),
        strict=True,
    ):
        assert w < 1.5 * s + 1e-4


# what weights.h asserts of a donnager network of `blocks` blocks, by name: its shape (and the
# dtypes it reads)
def weights_h_shapes(blocks: int, outs: int, score: bool) -> dict[str, tuple[int, ...]]:
    shapes = {
        "meta": (4,),
        "stem_norm.norm": (2,),
        "q.stem.q": (64, 4, 3, 3),
        "parity_bias": (64,),
        "orbit_bias": (10, 64),
        "final_norm.norm": (2,),
        "final_norm.a": (64,),
        "final_norm.c": (64,),
        "policy_norm.norm": (2,),
        "pool_norm.norm": (2,),
        "value_norm.norm": (2,),
        "q.head.q": (96, 64, 1, 1),
        "pool_linear.w": (32, 64),
        "pass_linear.w": (1, 64),
        "value_hidden.w": (256, 64),
        "value_out.w": (outs, 256),
        "square_w": (32,),
        "x_absmax": (blocks + 1, 64),
        "scan_absmax": (blocks, 64),
    }
    for name in ("stem", "head"):
        shapes |= {
            f"q.{name}.scale": (shapes[f"q.{name}.q"][0],),
            f"q.{name}.zero_point": (),
        }
    if outs == 3:
        shapes["draw_value"] = ()
    if score:
        shapes |= {"score_bins": (65,), "score_out.w": (65, 256), "score_out.b": (65,)}
    for i in range(blocks):
        b, q = f"b{i}", f"q.{i}"
        shapes |= {
            f"{b}.scan_length": (),
            f"{b}.scan_w": (64, 57),
            f"{b}.scan_gate_w": (8, 64),
            f"{b}.scan_gate_b": (8,),
            f"{b}.dw_bias": (64,),
            f"{q}.expand.q": (128, 64, 1, 1),
            f"{q}.expand.inverse": (64,),
            f"{q}.project.q": (64, 128, 1, 1),
            f"{q}.project.zero_point": (),
            f"{b}.pool_channels": (),
            f"{b}.pool.w": (128, 32),
            f"{b}.pool_gamma.w": (128, 32),
        }
    return shapes


READ_DTYPES = {"<f4", "<f8", "<i8", "<u8", "<i4", "<i2", "|i1"}


@pytest.mark.parametrize(
    "spec", [DONNAGER_SPEC, OUTCOME_SPEC], ids=["tanh", "wdl-margin"]
)
def test_the_file_is_what_weights_h_reads(spec, tmp_path):
    from export_native import NativeExporter

    network, state = random_network(spec)
    x = positions(64)
    path = exported(NativeExporter(network), network, state, x, tmp_path / "net.npz")
    with zipfile.ZipFile(path) as z:
        assert all(i.compress_type == zipfile.ZIP_STORED for i in z.infolist())
    # the end of the central directory is the file's last 22 bytes, no comment
    assert path.read_bytes()[-22:-18] == b"PK\x05\x06"
    a = np.load(path)
    outs = 3 if "wdl" in spec else 1
    for name, shape in weights_h_shapes(2, outs, "score_head" in spec).items():
        assert a[name].shape == shape, name
    assert all(a[name].dtype.str in READ_DTYPES for name in a.files)
    assert a["q.stem.q"].dtype == np.int16 and a["q.0.expand.q"].dtype == np.int8
    assert list(a["meta"]) == [64, 1, 32, 2]
    assert int(a["b0.scan_length"]) == 7 and int(a["b0.pool_channels"]) == 16
    assert int(a["q.0.project.zero_point"]) == 0
    assert a["stem_norm.norm"][0] == 0 and a["final_norm.norm"][0] == 1
    if "score_head" in spec:
        assert list(a["score_bins"]) == [2 * k - 64 for k in range(65)]


# donnager's sources (src/, with core/weights.h), for loading the file as the engine does
DONNAGER_SRC = os.environ.get("DONNAGER_SRC")

LOAD_CHECK = r"""
#include <cstdio>
#include "board.h"
#include "weights.h"
using namespace donnager::net;
// loads argv[1], then for each line "me opp" of stdin prints the value and the 65 logits
int main(int argc, char** argv) {
    static Net n;
    load(n, argv[1]);
    static Scratch s;
    unsigned long long me, opp;
    while (std::scanf("%llu %llu", &me, &opp) == 2) {
        float logits[65], value;
        forward_bits(n, s, me, opp, logits, &value);
        std::printf("%.7g", value);
        for (float l : logits) std::printf(" %.7g", l);
        std::printf("\n");
    }
}
"""


@pytest.mark.skipif(
    not DONNAGER_SRC or shutil.which("g++") is None,
    reason="needs DONNAGER_SRC (donnager's src/) and g++",
)
@SPECS
def test_donnager_loads_the_file_and_computes_its_network(spec, tmp_path):
    from export_native import NativeExporter

    assert DONNAGER_SRC is not None
    network, state = random_network(spec)
    x = positions(64)
    path = exported(NativeExporter(network), network, state, x, tmp_path / "net.npz")
    source, binary = tmp_path / "load.cpp", tmp_path / "load"
    source.write_text(LOAD_CHECK)
    subprocess.run(
        [
            "g++",
            "-std=c++20",
            "-O1",
            "-march=native",
            "-fopenmp-simd",
            f"-I{DONNAGER_SRC}",
            f"-I{DONNAGER_SRC}/core",
        ]
        + [str(source), "-o", str(binary)],
        check=True,
    )
    bits = 1 << np.arange(64, dtype=np.uint64)
    flat = x.reshape(len(x), 64, 2)
    lines = "".join(
        f"{bits[me].sum()} {bits[opp].sum()}\n"
        for me, opp in zip(flat[..., 0], flat[..., 1])
    )
    result = subprocess.run(
        [str(binary), str(path)],
        input=lines,
        capture_output=True,
        text=True,
        check=True,
    )
    out = np.array([line.split() for line in result.stdout.splitlines()], np.float32)
    values, logits = out[:, 0], out[:, 1:]
    # as export_native computes the file's quantized network, but for the C++'s int16 scans
    # (logits about 3e-4 apart, at most 2e-3)
    want = native(path, x)
    np.testing.assert_allclose(values, want["values"], atol=1e-4)
    np.testing.assert_allclose(logits, want["logits"], atol=1e-2)
    assert np.abs(logits - want["logits"]).mean() < 1e-3
    # and close to the JAX network (about 7e-4 and 1e-5)
    want = network_outputs(network, state, x)
    assert np.abs(logits - want["logits"]).mean() < 2e-3
    assert np.abs(values - want["values"]).mean() < 5e-5
