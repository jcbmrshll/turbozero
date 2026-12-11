"""export_native.py's JAX export of donnager's -native.npz, against cpu_net.py's NumPy one, and as
donnager's `weights.h` reads it."""

import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import equinox as eqx
import jax
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "examples" / "othello"))

# donnager's architecture at 2x64, with a tanh value, and with win/draw/loss and margin heads
DONNAGER_SPEC = (
    "resnet:2x64,pool_every=1,heads=pooled,pool_channels=16,layout=pre,block=convnext,expand=2,"
    "scan=rays,parity=true,pool_film=true,orbit_bias=true,value_pool_norm=true"
)
OUTCOME_SPEC = DONNAGER_SPEC + ",value_head=wdl,score_head=margin"


def random_network(spec: str, seed: int = 1):
    """A network of `spec`, every weight nonzero and its normalizations not the identity
    (`test_cpu_search.random_network`), its value's last layer scaled down off tanh's
    saturation; with its state."""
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
    """(n, 2, 8, 8) float boards, discs of the two sides on distinct squares, odd and even
    counts."""
    rng = np.random.default_rng(seed)
    who = rng.choice(3, size=(n, 8, 8), p=[0.4, 0.3, 0.3])
    return np.stack([who == 1, who == 2], axis=1).astype(np.float32)


def bools(x: np.ndarray) -> np.ndarray:
    return np.moveaxis(x, 1, -1) > 0.5


def params_of(network):
    return eqx.filter(network, eqx.is_inexact_array)


def exported(exporter, network, state, x, path: Path, **kwargs) -> Path:
    path.write_bytes(
        exporter.export_bytes(params_of(network), state, bools(x), **kwargs)
    )
    return path


def errors(path: Path, x: np.ndarray) -> tuple[float, float]:
    """The mean absolute errors of the logits and values of `path`'s quantized network, as the
    C++ computes it (`cpu_net.int8_forward`), to its float network."""
    import cpu_net

    program, quantized = cpu_net.load(path)
    logits, values = cpu_net.int8_forward(program, quantized, x)
    float_logits, float_values = cpu_net.float_forward(program, x)
    return float(np.abs(logits - float_logits).mean()), float(
        np.abs(values - float_values).mean()
    )


# the hidden channels' arrays of block i that the export sorts, and the axis it sorts
SORTED = {
    "expand.w": 0,
    "expand.b": 0,
    "project.w": 1,
    "pool.w": 0,
    "pool.b": 0,
    "pool_gamma.w": 0,
    "pool_gamma.b": 0,
}
SORTED_Q = {
    "expand.q": 0,
    "expand.scale": 0,
    "expand.bias": 0,
    "project.q": 1,
    "project.inverse": 0,
}


@pytest.mark.parametrize(
    "spec", [DONNAGER_SPEC, OUTCOME_SPEC], ids=["tanh", "wdl-margin"]
)
def test_the_export_is_cpu_nets(spec, tmp_path):
    import cpu_net
    from export_native import NativeExporter

    network, state = random_network(spec)
    x = positions(64)
    cpu_net.save(
        tmp_path / "want.npz", *cpu_net.quantize(cpu_net.extract(network, state), x)
    )
    exporter = NativeExporter(network)
    got_path = exported(exporter, network, state, x, tmp_path / "got.npz")
    want, got = np.load(tmp_path / "want.npz"), np.load(got_path)
    assert list(got.files) == list(want.files)
    for name in want.files:
        assert got[name].shape == want[name].shape, name
        assert got[name].dtype == want[name].dtype, name

    # each block's hidden channels in the same order but where their counts of positive inputs to
    # project tie differently: matched by their float expand weights
    orders = {}
    for i in range(2):
        w_got, w_want = (
            got[f"b{i}.expand.w"][:, :, 0, 0],
            want[f"b{i}.expand.w"][:, :, 0, 0],
        )
        distance = np.abs(w_want[:, None] - w_got[None]).sum(-1)
        order = distance.argmin(1)
        assert sorted(order) == list(range(len(order)))
        orders[i] = order
        assert (order == np.arange(len(order))).mean() > 0.8

    def aligned(name: str) -> np.ndarray:
        block, _, rest = name.partition(".")
        if block.startswith("b") and rest in SORTED:
            return np.take(got[name], orders[int(block[1:])], axis=SORTED[rest])
        if block == "q":
            index, _, field = rest.partition(".")
            if field in SORTED_Q:
                return np.take(got[name], orders[int(index)], axis=SORTED_Q[field])
        return got[name]

    for name in want.files:
        if name.startswith("q."):
            continue
        # the float network's arrays, as extracted (its last value bias as corrected)
        np.testing.assert_allclose(
            aligned(name), want[name], rtol=1e-4, atol=1e-5, err_msg=name
        )
    for name in want.files:
        if not name.startswith("q."):
            continue
        a, b = aligned(name), want[name]
        if name.endswith(".q"):
            # a rare input range a rounding apart can move a step
            assert (a == b).mean() > 0.99, name
            assert np.abs(a.astype(np.int32) - b).max() <= 1, name
        else:
            np.testing.assert_allclose(a, b, rtol=1e-3, atol=1e-3, err_msg=name)

    # and as the C++ computes it, as close to the float network as cpu_net's, and to cpu_net's
    got_errors, want_errors = errors(got_path, x), errors(tmp_path / "want.npz", x)
    for g, w in zip(got_errors, want_errors, strict=True):
        assert g < 1.05 * w + 1e-4
    program, quantized = cpu_net.load(got_path)
    want_program, want_quantized = cpu_net.load(tmp_path / "want.npz")
    logits, values = cpu_net.int8_forward(program, quantized, x)
    want_logits, want_values = cpu_net.int8_forward(want_program, want_quantized, x)
    assert np.abs(logits - want_logits).mean() < 0.1 * want_errors[0]
    assert np.abs(values - want_values).mean() < 0.1 * want_errors[1] + 1e-5


def test_later_exports_reuse_the_search_without_compiling_again(tmp_path):
    from export_native import NativeExporter

    network, state = random_network(DONNAGER_SPEC)
    x = positions(64)
    exporter = NativeExporter(network, search_every=3)
    first = exporter.export_bytes(params_of(network), state, bools(x))
    assert exporter.choices is not None
    choices = exporter.choices.copy()
    # with the search's own settings, the same file
    assert (
        exporter.export_bytes(params_of(network), state, bools(x), search=False)
        == first
    )
    # the weights trained on: still no compilation, and as close to the float network as a search
    trained, _ = random_network(DONNAGER_SPEC, seed=2)
    warm = exported(exporter, trained, state, x, tmp_path / "warm.npz")
    assert exporter.exports == 3
    assert np.array_equal(exporter.choices, choices)
    searched = exported(exporter, trained, state, x, tmp_path / "searched.npz")
    assert exporter.traces == 1
    for w, s in zip(errors(warm, x), errors(searched, x), strict=True):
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


# donnager's sources (src/, with weights.h), for loading the file as the engine does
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
@pytest.mark.parametrize(
    "spec", [DONNAGER_SPEC, OUTCOME_SPEC], ids=["tanh", "wdl-margin"]
)
def test_donnager_loads_the_file_and_computes_its_network(spec, tmp_path):
    import cpu_net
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
        ]
        + [str(source), "-o", str(binary)],
        check=True,
    )
    bits = 1 << np.arange(64, dtype=np.uint64)
    flat = x.reshape(len(x), 2, 64) > 0.5
    lines = "".join(f"{bits[me].sum()} {bits[opp].sum()}\n" for me, opp in flat)
    result = subprocess.run(
        [str(binary), str(path)],
        input=lines,
        capture_output=True,
        text=True,
        check=True,
    )
    out = np.array([line.split() for line in result.stdout.splitlines()], np.float32)
    want_logits, want_values = cpu_net.int8_forward(*cpu_net.load(path), x)
    np.testing.assert_allclose(out[:, 0], want_values, atol=2e-2)
    np.testing.assert_allclose(out[:, 1:], want_logits, atol=5e-2)
    assert np.abs(out[:, 1:] - want_logits).mean() < 5e-3
