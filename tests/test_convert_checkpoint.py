"""games/othello/convert_checkpoint.py, on made-up checkpoints. The names and shapes expected here are
those of the networks' layout.h, which `--from` checks a file against."""

import io
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

SCRIPT = Path(__file__).parent.parent / "games" / "othello" / "convert_checkpoint.py"
sys.path.insert(0, str(SCRIPT.parent))

from convert_checkpoint import MOMENTUM, convert, network_arrays, read_arrays

BATCHES = 7
SMALL = {"rays": False, "patterned": False, "attentive": False}
PLAIN = SMALL | {"rays": True}
ALL = dict.fromkeys(SMALL, True)


def checkpoint(blocks: int, c: int, parts: dict[str, bool]) -> dict[str, np.ndarray]:
    """Random arrays by JAX's names, a normalization's statistics after all the weights."""
    rng = np.random.default_rng(0)
    arrays: dict[str, np.ndarray] = {
        name: rng.standard_normal(shape, np.float32)
        for name, shape, _ in network_arrays(blocks, c, **parts)
    }
    for name in [n for n in arrays if "norm.weight" in n]:
        norm = name.removesuffix(".weight")
        arrays[f"{norm} batches"] = np.array(BATCHES, np.int32)
        for what in ("mean", "var"):
            arrays[f"{norm} {what}"] = rng.random(arrays[name].shape, np.float32)
    return arrays


def shapes(tensors: dict[str, np.ndarray]) -> dict[str, tuple[int, ...]]:
    return {name: values.shape for name, values in tensors.items()}


def test_small_network():
    arrays = checkpoint(4, 64, SMALL)
    what, tensors = convert(list(arrays.values()))
    assert what.startswith("4x64 of games/othello\n")
    sizes = shapes(tensors)
    assert len(sizes) == 58 + 2 * 17
    assert sizes["b3.dw.w"] == (64, 57) and sizes["b3.dw.b"] == (64,)
    assert sizes["b0.expand.w"] == (128, 64) and sizes["b0.project.w"] == (64, 128)
    assert sizes["value_out.w"] == (1, 256) and sizes["value_out.b"] == (1,)
    assert sizes["b0.expand.mean"] == (128,) and sizes["value.var"] == (32,)
    assert np.array_equal(tensors["b2.dw.w"], arrays["blocks[2].dw.weight"])


def test_large_network_with_all_parts():
    arrays = checkpoint(2, 32, ALL)
    what, tensors = convert(list(arrays.values()))
    assert "pattern" in what and "attention" in what
    sizes = shapes(tensors)
    assert sizes["b1.gates.w"] == (8, 32) and sizes["b1.project.w"] == (32, 64)
    assert sizes["b1.rays.b"] == (16,) and sizes["b1.rays.pooled.b"] == (16,)
    assert sizes["orbits"] == (10, 32) and sizes["hidden.w"] == (256, 192)
    assert sizes["patterns.corner3x3.table"] == (3**9, 16)
    assert sizes["patterns.diagonal7.w"] == (7 * 16, 16)
    a, t = arrays, tensors
    assert np.array_equal(t["patterns.edge8.w"], a["stem_extra.proj[1]"][3].T)
    second = a["stem_extra.tables[1]"][3**8 : 2 * 3**8]
    assert np.array_equal(t["patterns.diagonal8.table"], second)
    assert np.array_equal(t["b1.rays.pooled.a"], a["blocks[1].norm.weight"][16:])
    assert np.array_equal(t["phase_add.w"], a["heads.value_phase_bias"])
    assert np.array_equal(t["pool_linear.w"], a["heads.policy_pool_linear.weight"])

    scales = {n.removesuffix(".a"): s for n, s in sizes.items() if n.endswith(".a")}
    share = 1 - MOMENTUM**BATCHES
    for what in ("mean", "var"):
        named = {n: s for n, s in sizes.items() if n.endswith(f".{what}")}
        assert named == {f"{n}.{what}": shape for n, shape in scales.items()}
        rays = a[f"blocks[1].norm {what}"] / share
        for ours, values in {
            "stem": a[f"stem_norm {what}"] / share,
            "b0.gates": a[f"blocks[0].dw.gate_norm {what}"] / share,
            "b1.rays": rays[:16],
            "b1.rays.pooled": rays[16:],
            "patterns": a[f"stem_extra.out_norm {what}"] / share,
            "patterns.grid": a[f"stem_extra.grid_norm {what}"] / share,
        }.items():
            np.testing.assert_allclose(t[f"{ours}.{what}"], values)


def test_refuses_what_the_networks_cant_hold():
    def refusal(change, parts=PLAIN) -> str:
        rows = list(checkpoint(2, 32, parts).items())
        convert([values for _, values in rows])
        change(rows)
        with pytest.raises(ValueError) as error:
            convert([values for _, values in rows])
        return str(error.value)

    def at(rows, name: str) -> int:
        return [n for n, _ in rows].index(name)

    def before_december(rows):
        i = at(rows, "heads.policy_pool_linear.weight")
        rows.insert(i + 1, ("bias", np.zeros(32, np.float32)))

    def win_draw_loss(rows):
        i = at(rows, "heads.score_linear.weight")
        rows[i:i] = [("w", np.zeros((3, 256), np.float32)), ("b", np.zeros(3))]

    def gated_layers(rows):
        for part in ("pool_linear", "pool_gamma"):
            i = at(rows, f"blocks[1].{part}.weight")
            rows[i] = (part, rows[i][1][:32])
        i = at(rows, "blocks[1].project.weight")
        rows[i] = ("project", rows[i][1][:, :32])

    def without_scales(rows):
        del rows[at(rows, "blocks[1].pool_gamma.weight")]

    def one_pattern_norm(rows):
        rows[:] = [(n, values) for n, values in rows if "grid_norm" not in n]

    def cut_short(rows):
        del rows[-1]

    def not_finite(rows):
        rows[at(rows, "parity_bias")][1][3] = np.nan

    assert "before December 2026" in refusal(before_december)
    assert "value_head=wdl" in refusal(win_draw_loss)
    assert "gated layers" in refusal(gated_layers)
    assert "blocks[1].pool_gamma.weight, (64, 32)" in refusal(without_scales)
    assert "grid_norm" in refusal(one_pattern_norm, PLAIN | {"patterned": True})
    assert "normalizations have 3 each" in refusal(cut_short)
    assert "parity" in refusal(not_finite)


def test_refuses_another_kind_of_file(tmp_path: Path):
    np.savez(tmp_path / "state-3.npz", key=np.zeros(2))
    with pytest.raises(ValueError, match="isn't a checkpoint"):
        read_arrays(str(tmp_path / "state-3.npz"))


def test_file(tmp_path: Path):
    file = io.BytesIO()
    arrays = checkpoint(1, 32, PLAIN)
    for values in arrays.values():
        np.save(file, values)
    (tmp_path / "3.eqx").write_bytes(file.getvalue())
    out = tmp_path / "3.weights"
    subprocess.run([sys.executable, SCRIPT, tmp_path / "3.eqx", out], check=True)

    # as core/files.h says to read it
    head, data = out.read_bytes().split(b"\n\n", 1)
    lines = [line.split() for line in head.decode().split("\n")]
    sizes = [int(np.prod([int(d) for d in shape])) for _, *shape in lines]
    assert len(data) == 4 * sum(sizes)
    parts = np.split(np.frombuffer(data, "<f4"), np.cumsum(sizes)[:-1])
    read = dict(zip((name for name, *_ in lines), parts))
    assert np.array_equal(read["stem.w"], arrays["stem_conv.weight"].ravel())
    assert np.array_equal(read["margin.b"], arrays["heads.score_linear.bias"])
