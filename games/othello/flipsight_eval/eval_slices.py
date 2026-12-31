"""Unified FlipSight slice evaluator for MCTS visits curves and static networks.

Evaluates one or more models across all canonical FlipSight slices:
- FlipSight ALL
- In-Dist (All / Starts 52e / Games 21-51e)
- OOD (All / Soft-OOD / Hard-OOD / OOD Starts 52e / OOD Games 21-51e)
- Closeness: Close (|m|<=8), Mid (9-16), Lopsided (>=17)
- Empties: 52e, 44-51e, 36-43e, 28-35e, 21-27e
- Divergence (if present in .meta.npz)

Examples:
    # Compare two visits_curve .moves files on FlipSight slices
    uv run games/othello/flipsight_eval/eval_slices.py \\
        --bin fs_val.bin --meta fs_val.meta.npz \\
        --moves baseline=base.moves,cand=cand.moves

    # Evaluate per-position static predictions (.npz or .json)
    uv run games/othello/flipsight_eval/eval_slices.py \\
        --bin fs_val.bin --meta fs_val.meta.npz \\
        --scores baseline=base_static.npz,cand=cand_static.npz

    # Evaluate via a compiled C++ scorer binary (e.g. score_12x128)
    uv run games/othello/flipsight_eval/eval_slices.py \\
        --bin fs_val.bin --meta fs_val.meta.npz \\
        --scorer-bin ./score_12x128 --weights base=base.weights,cand=cand.weights
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

_THIS_DIR = Path(__file__).resolve().parent
_OTHELLO_DIR = _THIS_DIR.parent
if str(_OTHELLO_DIR) not in sys.path:
    sys.path.insert(0, str(_OTHELLO_DIR))

from flipsight_eval.build_val_set import (
    EMPTY_BANDS,
    ILLEGAL,
    POSITION_DTYPE,
    closeness_buckets,
)

BLUNDER_DISCS = 4.0


def load_dataset(
    bin_path: Path, meta_path: Path | None = None
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Load an 80-byte ``EngineScore`` ``.bin`` file and its ``.meta.npz`` sidecar."""
    entries = np.fromfile(bin_path, dtype=POSITION_DTYPE)
    if len(entries) == 0:
        raise ValueError(f"{bin_path} is empty")
    if meta_path is None:
        meta_path = Path(f"{bin_path.with_suffix('')}.meta.npz")
    if not meta_path.exists():
        raise FileNotFoundError(f"metadata file not found: {meta_path}")
    with np.load(meta_path, allow_pickle=False) as data:
        meta = {k: data[k] for k in data.files}

    n = len(entries)
    for key in ("is_start", "is_in_dist", "is_hard_ood", "empties", "closeness"):
        if key not in meta:
            raise ValueError(f"{meta_path} missing required array {key!r}")
        if len(meta[key]) != n:
            raise ValueError(
                f"{meta_path} array {key!r} has length {len(meta[key])}, expected {n}"
            )
    if "best_margin" not in meta:
        meta["best_margin"] = entries["scores"].max(axis=1).astype(np.int8)
    if "is_divergence" not in meta:
        meta["is_divergence"] = np.zeros(n, dtype=bool)
    if "opening_mapped" not in meta:
        meta["opening_mapped"] = np.ones(n, dtype=bool)
    if "closeness" not in meta:
        meta["closeness"] = closeness_buckets(meta["best_margin"])
    return entries, meta


def build_slices(meta: Mapping[str, np.ndarray]) -> list[tuple[str, np.ndarray]]:
    """Build ordered ``(slice_name, bool_mask)`` definitions covering all FlipSight slices."""
    is_start = meta["is_start"].astype(bool)
    is_in_dist = meta["is_in_dist"].astype(bool)
    is_hard_ood = meta["is_hard_ood"].astype(bool)
    empties = meta["empties"].astype(np.int32)
    closeness = meta["closeness"].astype(np.int32)
    is_div = meta["is_divergence"].astype(bool)
    mapped = meta["opening_mapped"].astype(bool)
    n = len(is_start)

    slices: list[tuple[str, np.ndarray]] = [
        ("FlipSight ALL", np.ones(n, dtype=bool)),
        ("In-Dist (all)", mapped & is_in_dist),
        ("In-Dist Starts (52e)", mapped & is_in_dist & is_start),
        ("In-Dist Games (21-51e)", mapped & is_in_dist & ~is_start),
        ("OOD (all)", mapped & ~is_in_dist),
        ("Soft-OOD (all)", mapped & ~is_in_dist & ~is_hard_ood),
        ("Hard-OOD (all)", mapped & is_hard_ood),
        ("OOD Starts (52e)", mapped & ~is_in_dist & is_start),
        ("OOD Games (21-51e)", mapped & ~is_in_dist & ~is_start),
        ("Close (|m|<=8)", closeness == 0),
        ("Mid (9-16)", closeness == 1),
        ("Lopsided (>=17)", closeness == 2),
        ("Empties 52e", empties == 52),
    ]
    for lo, hi in EMPTY_BANDS:
        slices.append((f"Empties {lo}-{hi}e", (empties >= lo) & (empties <= hi)))
    if bool(is_div.any()):
        slices.append(("Divergence", is_div))
    return slices


def parse_named_specs(specs: Sequence[str]) -> list[tuple[str, list[Path]]]:
    """Parse ``name=path`` specs supporting comma-separated entries and multi-seed paths.

    Accepts:
    - ``["baseline=a.moves,cand=b.moves"]`` -> ``[("baseline", [a]), ("cand", [b])]``
    - ``["baseline=a1.moves+a2.moves,cand=b.moves"]`` -> multi-seed via ``+``
    - ``["baseline=a1.moves,a2.moves", "cand=b.moves"]`` -> trailing path without ``=``
      attaches to the previous model name.
    """
    out: list[tuple[str, list[Path]]] = []
    for raw in specs:
        for token in raw.split(","):
            tok = token.strip()
            if not tok:
                continue
            if "=" in tok:
                name, _, rest = tok.partition("=")
                name = name.strip()
                paths = [
                    Path(p.strip()).expanduser() for p in rest.split("+") if p.strip()
                ]
                if not name or not paths:
                    raise ValueError(f"invalid spec {tok!r}; expected name=path")
                out.append((name, paths))
            else:
                if not out:
                    raise ValueError(f"spec {tok!r} missing 'name=' prefix")
                out[-1][1].append(Path(tok).expanduser())
    return out


def paired_ci95(diff: np.ndarray) -> tuple[float, float]:
    """Return ``(mean, half_width_95)`` for paired per-position differences."""
    n = len(diff)
    if n == 0:
        return float("nan"), float("nan")
    mean = float(diff.mean())
    if n < 2:
        return mean, 0.0
    half = float(1.96 * diff.std(ddof=1) / math.sqrt(n))
    return mean, half


def load_moves_discs_lost(entries: np.ndarray, moves_path: Path) -> np.ndarray:
    """Read a ``visits_curve`` ``.moves`` file and return ``(N, marks)`` discs-lost array."""
    n = len(entries)
    raw = np.fromfile(moves_path, dtype=np.uint8)
    if raw.size == 0 or raw.size % n != 0:
        raise ValueError(
            f"{moves_path} has {raw.size} bytes, which is not a positive multiple of {n}"
        )
    marks = raw.size // n
    moves = raw.reshape(n, marks)
    scores = entries["scores"].astype(np.float64)
    chosen = np.take_along_axis(scores, moves.astype(np.intp), axis=1)
    if (chosen == ILLEGAL).any():
        raise ValueError(f"{moves_path} contains an illegal move")
    return scores.max(axis=1, keepdims=True) - chosen


def evaluate_moves_slices(
    entries: np.ndarray,
    slices: Sequence[tuple[str, np.ndarray]],
    model_runs: Mapping[str, Sequence[np.ndarray]],
) -> dict[str, Any]:
    """Compute per-slice MCTS curve metrics, paired 95% CIs vs baseline, and >=4d blunders."""
    if not model_runs:
        raise ValueError("model_runs cannot be empty")
    names = list(model_runs.keys())
    baseline = names[0]

    # Verify consistent shape across all runs
    n = len(entries)
    first_shape = model_runs[baseline][0].shape
    if first_shape[0] != n:
        raise ValueError(f"moves rows {first_shape[0]} != dataset size {n}")
    marks = first_shape[1]
    for name, runs in model_runs.items():
        if not runs:
            raise ValueError(f"model {name!r} has no .moves arrays")
        for r in runs:
            if r.shape != (n, marks):
                raise ValueError(
                    f"model {name!r} shape {r.shape} does not match {(n, marks)}"
                )

    visits = [1 << k for k in range(marks)]
    idx_128_8k = [k for k, v in enumerate(visits) if 128 <= v <= 8192] or list(
        range(marks)
    )
    idx_1k_8k = [k for k, v in enumerate(visits) if 1024 <= v <= 8192] or [marks - 1]
    idx_8k = visits.index(8192) if 8192 in visits else marks - 1
    ref_visits = visits[idx_8k]

    # Per-position averages across seeds for paired comparisons
    mean_by_model = {
        name: np.mean(np.stack(runs, axis=0), axis=0)
        for name, runs in model_runs.items()
    }
    pos_128 = {
        name: arr[:, idx_128_8k].mean(axis=1) for name, arr in mean_by_model.items()
    }
    pos_1k = {
        name: arr[:, idx_1k_8k].mean(axis=1) for name, arr in mean_by_model.items()
    }
    pos_8k = {name: arr[:, idx_8k] for name, arr in mean_by_model.items()}

    slice_results: list[dict[str, Any]] = []
    for sname, mask in slices:
        count = int(mask.sum())
        row: dict[str, Any] = {"slice": sname, "n": count, "models": {}}
        if count == 0:
            slice_results.append(row)
            continue

        for name in names:
            m128 = float(pos_128[name][mask].mean())
            m1k = float(pos_1k[name][mask].mean())
            m8k = float(pos_8k[name][mask].mean())
            blunder_counts = [
                int((run[mask, idx_8k] >= BLUNDER_DISCS).sum())
                for run in model_runs[name]
            ]
            blunders: int | float = (
                blunder_counts[0]
                if len(blunder_counts) == 1
                else round(float(np.mean(blunder_counts)), 2)
            )
            entry: dict[str, Any] = {
                "mean_128_8k": round(m128, 4),
                "mean_1k_8k": round(m1k, 4),
                "mean_8k": round(m8k, 4),
                "blunders_4d": blunders,
                "blunder_rate_4d": round(float(blunders) / count, 4),
            }
            if name != baseline:
                d128, c128 = paired_ci95(pos_128[name][mask] - pos_128[baseline][mask])
                d1k, c1k = paired_ci95(pos_1k[name][mask] - pos_1k[baseline][mask])
                d8k, c8k = paired_ci95(pos_8k[name][mask] - pos_8k[baseline][mask])
                entry["diff_128_8k"] = {"mean": round(d128, 4), "ci95": round(c128, 4)}
                entry["diff_1k_8k"] = {"mean": round(d1k, 4), "ci95": round(c1k, 4)}
                entry["diff_8k"] = {"mean": round(d8k, 4), "ci95": round(c8k, 4)}
            row["models"][name] = entry
        slice_results.append(row)

    return {
        "names": names,
        "baseline": baseline,
        "visits": visits,
        "windows": {
            "128_8k": [visits[k] for k in idx_128_8k],
            "1k_8k": [visits[k] for k in idx_1k_8k],
            "ref_8k": ref_visits,
        },
        "slices": slice_results,
    }


def _compute_static_per_position(
    entries: np.ndarray, pred: Mapping[str, np.ndarray]
) -> dict[str, np.ndarray]:
    """Compute per-position static metrics matching ``games/othello/engine_score.cuh``."""
    scores = entries["scores"].astype(np.float64)
    legal = scores != ILLEGAL
    best = np.where(legal, scores, -np.inf).max(axis=1)
    n = len(entries)

    out: dict[str, np.ndarray] = {"best": best}

    if "value" in pred:
        val = np.asarray(pred["value"], dtype=np.float64).reshape(-1)
        if len(val) != n:
            raise ValueError(f"value length {len(val)} != {n}")
        out["value"] = val
        out["mae"] = np.abs(val - best)

    if "logits" in pred:
        logits = np.asarray(pred["logits"], dtype=np.float64)
        if logits.shape != (n, 64):
            raise ValueError(f"logits shape {logits.shape} != ({n}, 64)")
        masked_logits = np.where(legal, logits, -np.inf)
        top_sq = masked_logits.argmax(axis=1)
        top_score = scores[np.arange(n), top_sq]
        regret = best - top_score
        out["top1"] = (regret == 0.0).astype(np.float64)
        out["regret"] = regret

        shifted = masked_logits - masked_logits.max(axis=1, keepdims=True)
        probs = np.where(legal, np.exp(shifted), 0.0)
        probs /= probs.sum(axis=1, keepdims=True)
        regret_all = np.where(legal, best[:, None] - scores, 0.0)
        out["exp_regret"] = (probs * regret_all).sum(axis=1)

    if "after_values" in pred:
        after_v = np.asarray(pred["after_values"], dtype=np.float64)
        if after_v.shape != (n, 64):
            raise ValueError(f"after_values shape {after_v.shape} != ({n}, 64)")
        # Mover's expected margin after move a is minus opponent's value
        expects = -after_v
        v1_right = np.zeros(n, dtype=np.float64)
        v1_pairs = np.zeros(n, dtype=np.float64)
        v1_top1 = np.full(n, np.nan, dtype=np.float64)
        v1_regret = np.full(n, np.nan, dtype=np.float64)
        v1_dmae = np.full(n, np.nan, dtype=np.float64)
        for i in range(n):
            l_idx = np.flatnonzero(legal[i] & np.isfinite(expects[i]))
            if len(l_idx) < 2:
                continue
            sc = scores[i, l_idx]
            ex = expects[i, l_idx]
            most = int(np.argmax(ex))
            given = float(best[i] - sc[most])
            v1_top1[i] = 1.0 if given == 0.0 else 0.0
            v1_regret[i] = given
            over = float(np.mean(ex - sc))
            v1_dmae[i] = float(np.mean(np.abs(ex - sc - over)))
            diff_sc = sc[:, None] > sc[None, :]
            v1_pairs[i] = float(diff_sc.sum())
            v1_right[i] = float((diff_sc & (ex[:, None] > ex[None, :])).sum())
        out["v1_right"] = v1_right
        out["v1_pairs"] = v1_pairs
        out["v1_top1"] = v1_top1
        out["v1_regret"] = v1_regret
        out["v1_dmae"] = v1_dmae

    return out


def _ols_slope(x: np.ndarray, y: np.ndarray) -> float | None:
    if len(x) < 2:
        return None
    xm = x - x.mean()
    denom = float(np.dot(xm, xm))
    if denom <= 0.0:
        return None
    return float(np.dot(xm, y - y.mean()) / denom)


def evaluate_static_slices(
    entries: np.ndarray,
    slices: Sequence[tuple[str, np.ndarray]],
    model_preds: Mapping[str, Mapping[str, np.ndarray]],
) -> dict[str, Any]:
    """Compute per-slice static metrics (MAE, Top-1, regret, even_2, v1_pair, slope)."""
    if not model_preds:
        raise ValueError("model_preds cannot be empty")
    names = list(model_preds.keys())
    baseline = names[0]
    per_pos = {
        name: _compute_static_per_position(entries, pred)
        for name, pred in model_preds.items()
    }

    slice_results: list[dict[str, Any]] = []
    for sname, mask in slices:
        count = int(mask.sum())
        row: dict[str, Any] = {"slice": sname, "n": count, "models": {}}
        if count == 0:
            slice_results.append(row)
            continue

        for name in names:
            pp = per_pos[name]
            metrics: dict[str, Any] = {}
            if "mae" in pp:
                metrics["mae"] = round(float(pp["mae"][mask].mean()), 4)
                slope = _ols_slope(pp["best"][mask], pp["value"][mask])
                metrics["slope"] = round(slope, 4) if slope is not None else None
                even_mask = mask & (np.abs(pp["best"]) <= 2.0)
                metrics["even_2"] = (
                    round(float(pp["mae"][even_mask].mean()), 4)
                    if even_mask.any()
                    else None
                )
                if name != baseline and "mae" in per_pos[baseline]:
                    dm, cm = paired_ci95(
                        pp["mae"][mask] - per_pos[baseline]["mae"][mask]
                    )
                    metrics["diff_mae"] = {"mean": round(dm, 4), "ci95": round(cm, 4)}
            if "top1" in pp:
                metrics["top1"] = round(float(pp["top1"][mask].mean()), 4)
                metrics["regret"] = round(float(pp["regret"][mask].mean()), 4)
                metrics["exp_regret"] = round(float(pp["exp_regret"][mask].mean()), 4)
                if name != baseline and "regret" in per_pos[baseline]:
                    dr, cr = paired_ci95(
                        pp["regret"][mask] - per_pos[baseline]["regret"][mask]
                    )
                    metrics["diff_regret"] = {
                        "mean": round(dr, 4),
                        "ci95": round(cr, 4),
                    }
            if "v1_pairs" in pp:
                pairs = float(pp["v1_pairs"][mask].sum())
                metrics["v1_pair"] = (
                    round(float(pp["v1_right"][mask].sum()) / pairs, 5)
                    if pairs > 0
                    else None
                )
                valid_v1 = mask & np.isfinite(pp["v1_top1"])
                if valid_v1.any():
                    metrics["v1_top1"] = round(float(pp["v1_top1"][valid_v1].mean()), 4)
                    metrics["v1_regret"] = round(
                        float(pp["v1_regret"][valid_v1].mean()), 4
                    )
                    metrics["v1_dmae"] = round(float(pp["v1_dmae"][valid_v1].mean()), 4)
            row["models"][name] = metrics
        slice_results.append(row)

    return {"names": names, "baseline": baseline, "slices": slice_results}


def load_static_predictions(path: Path) -> dict[str, Any]:
    """Load per-position predictions (``.npz`` or ``.json``) or pre-sliced JSON."""
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as data:
            return {"kind": "per_position", "data": {k: data[k] for k in data.files}}
    raw = json.loads(path.read_text())
    if isinstance(raw, dict) and any(
        k in raw for k in ("value", "logits", "after_values")
    ):
        return {
            "kind": "per_position",
            "data": {
                k: np.asarray(raw[k], dtype=np.float64)
                for k in ("value", "logits", "after_values")
                if k in raw
            },
        }
    if isinstance(raw, dict) and "slices" in raw and isinstance(raw["slices"], dict):
        return {"kind": "precomputed", "data": raw["slices"]}
    if isinstance(raw, dict):
        return {"kind": "precomputed", "data": raw}
    raise ValueError(f"unsupported static file format: {path}")


def _parse_scorer_table(
    stdout: str, weight_names: Sequence[str]
) -> dict[str, dict[str, float | None]]:
    """Parse stdout from a compiled scorer binary (JSON or ``score_12x128`` table)."""
    text = stdout.strip()
    if text.startswith("{"):
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed

    # Parse tabular output like score_12x128.cu:
    # checkpoint  mae  top1  regret  exp_reg  slope  sl_ev  v1_pair  v1_dmae  ev2_mae  l17p
    col_map = {
        "mae": "mae",
        "top1": "top1",
        "regret": "regret",
        "exp_reg": "exp_regret",
        "exp_regret": "exp_regret",
        "slope": "slope",
        "v1_pair": "v1_pair",
        "v1_dmae": "v1_dmae",
        "ev2_mae": "even_2",
        "even_2": "even_2",
    }
    headers: list[str] | None = None
    rows: list[list[str]] = []
    for line in text.splitlines():
        parts = line.split()
        if not parts:
            continue
        if parts[0] == "checkpoint":
            headers = parts[1:]
        elif headers is not None and len(parts) == len(headers) + 1:
            rows.append(parts)

    if headers is None or len(rows) != len(weight_names):
        raise ValueError(f"could not parse scorer output:\n{stdout[:500]}")

    out: dict[str, dict[str, float | None]] = {}
    for name, parts in zip(weight_names, rows):
        metrics: dict[str, float | None] = {}
        for h, val_str in zip(headers, parts[1:]):
            key = col_map.get(h)
            if key is None:
                continue
            val = float(val_str)
            metrics[key] = None if math.isnan(val) else val
        out[name] = metrics
    return out


def run_scorer_binary(
    scorer_bin: Path,
    entries: np.ndarray,
    slices: Sequence[tuple[str, np.ndarray]],
    weights: Sequence[tuple[str, Path]],
) -> dict[str, Any]:
    """Run an external compiled scorer binary on each non-empty slice."""
    names = [n for n, _ in weights]
    weight_paths = [str(p) for _, p in weights]
    tmp_base = os.environ.get("TMPDIR")
    slice_results: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="flipsight_score_", dir=tmp_base) as td:
        tdir = Path(td)
        for idx, (sname, mask) in enumerate(slices):
            count = int(mask.sum())
            row: dict[str, Any] = {"slice": sname, "n": count, "models": {}}
            if count == 0:
                slice_results.append(row)
                continue
            slice_bin = tdir / f"slice_{idx}.bin"
            entries[mask].tofile(slice_bin)
            proc = subprocess.run(
                [str(scorer_bin), str(slice_bin), *weight_paths],
                check=True,
                capture_output=True,
                text=True,
            )
            row["models"] = _parse_scorer_table(proc.stdout, names)
            slice_results.append(row)
    return {"names": names, "baseline": names[0], "slices": slice_results}


def format_moves_markdown(result: Mapping[str, Any]) -> str:
    """Render a crisp Markdown table for MCTS moves-curve slice evaluation."""
    names: list[str] = result["names"]
    baseline: str = result["baseline"]
    others = [n for n in names if n != baseline]
    ref_v = result["windows"]["ref_8k"]
    ref_label = "8kv" if ref_v == 8192 else f"{ref_v}v"

    header = [
        "Slice",
        "n",
        f"{baseline} 128..8k",
        f"{baseline} 1k..8k",
        f"{baseline} {ref_label}",
    ]
    for name in others:
        header.extend(
            [
                f"{name} 128..8k (Δ ±95%)",
                f"{name} 1k..8k (Δ ±95%)",
                f"{name} {ref_label} (Δ ±95%)",
            ]
        )
    header.append(f">=4d@{ref_label} ({'/'.join(names)})")

    align = ["---", "---:"] + ["---:"] * (len(header) - 2)
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(align) + " |",
    ]
    for row in result["slices"]:
        n = row["n"]
        if n == 0:
            continue
        models = row["models"]
        b = models[baseline]
        cells = [
            row["slice"],
            str(n),
            f"{b['mean_128_8k']:.3f}",
            f"{b['mean_1k_8k']:.3f}",
            f"{b['mean_8k']:.3f}",
        ]
        for name in others:
            m = models[name]
            d128, d1k, d8k = m["diff_128_8k"], m["diff_1k_8k"], m["diff_8k"]
            cells.extend(
                [
                    f"{m['mean_128_8k']:.3f} ({d128['mean']:+.3f} ±{d128['ci95']:.3f})",
                    f"{m['mean_1k_8k']:.3f} ({d1k['mean']:+.3f} ±{d1k['ci95']:.3f})",
                    f"{m['mean_8k']:.3f} ({d8k['mean']:+.3f} ±{d8k['ci95']:.3f})",
                ]
            )
        blunders = "/".join(str(models[name]["blunders_4d"]) for name in names)
        cells.append(blunders)
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _fmt_opt(val: float | None, fmt: str = ".4f") -> str:
    return "-" if val is None else format(val, fmt)


def format_static_markdown(result: Mapping[str, Any]) -> str:
    """Render a crisp Markdown table for static per-slice metrics."""
    names: list[str] = result["names"]
    header = [
        "Slice",
        "n",
        "Model",
        "MAE",
        "Top-1",
        "Regret",
        "Even2 MAE",
        "v1_pair",
        "Slope",
    ]
    align = ["---", "---:", "---", "---:", "---:", "---:", "---:", "---:", "---:"]
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(align) + " |",
    ]
    for row in result["slices"]:
        n = row["n"]
        if n == 0:
            continue
        models = row["models"]
        for idx, name in enumerate(names):
            m = models.get(name, {})
            mae_str = _fmt_opt(m.get("mae"), ".4f")
            if "diff_mae" in m:
                dm = m["diff_mae"]
                mae_str += f" ({dm['mean']:+.4f} ±{dm['ci95']:.4f})"
            reg_str = _fmt_opt(m.get("regret"), ".4f")
            if "diff_regret" in m:
                dr = m["diff_regret"]
                reg_str += f" ({dr['mean']:+.4f} ±{dr['ci95']:.4f})"
            cells = [
                row["slice"] if idx == 0 else "",
                str(n) if idx == 0 else "",
                name,
                mae_str,
                _fmt_opt(m.get("top1"), ".4f"),
                reg_str,
                _fmt_opt(m.get("even_2"), ".4f"),
                _fmt_opt(m.get("v1_pair"), ".5f"),
                _fmt_opt(m.get("slope"), ".4f"),
            ]
            lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--bin", dest="bin_path", type=Path, required=True, help="80-byte .bin file"
    )
    parser.add_argument(
        "--meta",
        type=Path,
        default=None,
        help="Sidecar .meta.npz (default: <bin_stem>.meta.npz)",
    )
    parser.add_argument(
        "--moves",
        action="append",
        default=[],
        help="MCTS moves specs: name=a.moves,cand=b.moves (repeatable; multi-seed via '+')",
    )
    parser.add_argument(
        "--scores",
        action="append",
        default=[],
        help="Per-position static predictions (.npz/.json): name=a.npz,cand=b.npz",
    )
    parser.add_argument(
        "--static-json",
        action="append",
        default=[],
        help="Static metrics or per-position predictions JSON: name=a.json,cand=b.json",
    )
    parser.add_argument(
        "--scorer-bin",
        type=Path,
        default=None,
        help="Compiled scorer binary accepting `<slice.bin> <weights...>`",
    )
    parser.add_argument(
        "--weights",
        action="append",
        default=[],
        help="Model weights for --scorer-bin: name=a.weights,cand=b.weights",
    )
    parser.add_argument("--out-json", type=Path, default=None, help="Write JSON report")
    parser.add_argument(
        "--out-md", type=Path, default=None, help="Write Markdown report"
    )
    parser.add_argument(
        "--json",
        dest="print_json",
        action="store_true",
        help="Print JSON instead of Markdown to stdout",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    if not (args.moves or args.scores or args.static_json or args.scorer_bin):
        raise SystemExit(
            "Provide at least one of --moves, --scores, --static-json, or --scorer-bin"
        )

    entries, meta = load_dataset(args.bin_path, args.meta)
    slices = build_slices(meta)

    report: dict[str, Any] = {
        "bin": str(args.bin_path),
        "positions": len(entries),
        "slice_counts": {name: int(mask.sum()) for name, mask in slices},
    }
    md_sections: list[str] = []

    if args.moves:
        move_specs = parse_named_specs(args.moves)
        model_runs = {
            name: [load_moves_discs_lost(entries, p) for p in paths]
            for name, paths in move_specs
        }
        moves_res = evaluate_moves_slices(entries, slices, model_runs)
        report["moves"] = moves_res
        md_sections.append(
            "### FlipSight MCTS Slices\n\n" + format_moves_markdown(moves_res)
        )

    static_specs = parse_named_specs([*args.scores, *args.static_json])
    if static_specs:
        loaded = [
            (name, load_static_predictions(paths[0])) for name, paths in static_specs
        ]
        kinds = {item["kind"] for _, item in loaded}
        if kinds == {"per_position"}:
            preds = {name: item["data"] for name, item in loaded}
            static_res = evaluate_static_slices(entries, slices, preds)
        elif kinds == {"precomputed"}:
            names = [name for name, _ in loaded]
            slice_rows: list[dict[str, Any]] = []
            for sname, mask in slices:
                row_models = {
                    name: item["data"].get(sname, {}) for name, item in loaded
                }
                slice_rows.append(
                    {"slice": sname, "n": int(mask.sum()), "models": row_models}
                )
            static_res = {"names": names, "baseline": names[0], "slices": slice_rows}
        else:
            raise SystemExit(
                "Cannot mix per-position prediction files and pre-computed slice JSONs"
            )
        report["static"] = static_res
        md_sections.append(
            "### FlipSight Static Slices\n\n" + format_static_markdown(static_res)
        )

    if args.scorer_bin is not None:
        if not args.weights:
            raise SystemExit("--scorer-bin requires --weights name=path.weights")
        weight_specs = parse_named_specs(args.weights)
        weights = [(name, paths[0]) for name, paths in weight_specs]
        scorer_res = run_scorer_binary(args.scorer_bin, entries, slices, weights)
        report["static_scorer"] = scorer_res
        md_sections.append(
            "### FlipSight Static Slices (Scorer Binary)\n\n"
            + format_static_markdown(scorer_res)
        )

    md_text = "\n\n".join(md_sections)
    json_text = json.dumps(report, indent=2)

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json_text + "\n")
    if args.out_md is not None:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(md_text + "\n")

    print(json_text if args.print_json else md_text)


if __name__ == "__main__":
    main()
