"""Sequential local-GPU sweep launcher for Othello offline distillation (`build/distill`).

Examples:
    ./build.sh othello/distill
    uv run games/othello/distill/sweep.py --preset dedup \\
        --data ~/.cache/turbozero/othello/datasets/r1792-flipsight-1024v \\
        --out runs/sweep-dedup --epochs 20 --dry-run

    uv run games/othello/distill/sweep.py --out runs/sweep-optim \\
        --data ~/.cache/turbozero/othello/datasets/r1792-flipsight-1024v \\
        --grid lr=3e-4,5e-4,1e-3 --grid policy-weight-decay=0.15,0.5 \\
        --visits-curve-top 2 --curve-visits 8192
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
VISITS_CURVE_SCRIPT = REPO_ROOT / "games/othello/visits_curve.py"
FLIPSIGHT_EVAL_SCRIPT = REPO_ROOT / "games/othello/flipsight_eval/eval_slices.py"

DEFAULT_FLIPSIGHT = "~/.cache/turbozero/othello/datasets/r1792-flipsight-1024v"
DEFAULT_GGS = "~/.cache/turbozero/othello/datasets/r1780-1024v"

_MIX_PRESET: list[tuple[str, dict[str, str]]] = [
    ("flipsight_100", {"data": DEFAULT_FLIPSIGHT}),
    ("ggs_100", {"data": DEFAULT_GGS}),
    ("mix_50_50", {"data": f"{DEFAULT_FLIPSIGHT}:0.5,{DEFAULT_GGS}:0.5"}),
    ("mix_75_25", {"data": f"{DEFAULT_FLIPSIGHT}:0.75,{DEFAULT_GGS}:0.25"}),
]

PRESETS: dict[str, list[tuple[str, dict[str, str]]]] = {
    "mix": _MIX_PRESET,
    "data-mix": _MIX_PRESET,
    "dedup": [
        ("dedup_0", {"dedup-cap": "0"}),
        ("dedup_1", {"dedup-cap": "1"}),
        ("dedup_2", {"dedup-cap": "2"}),
        ("dedup_4", {"dedup-cap": "4"}),
    ],
    "aux": [
        ("baseline_no_aux", {}),
        ("aux_soft", {"aux-soft-weight": "0.5", "aux-soft-temp": "4.0"}),
        ("aux_reply", {"aux-reply-weight": "0.25"}),
        (
            "aux_optimistic",
            {"aux-optimistic-weight": "0.25", "aux-optimistic-scale": "8.0"},
        ),
        ("aux_ownership", {"aux-ownership-weight": "0.5"}),
        ("aux_short_value", {"aux-short-value-weight": "0.5"}),
        ("aux_wdl", {"aux-wdl-weight": "0.5"}),
        (
            "aux_teacher_kl",
            {
                "aux-teacher-policy-weight": "0.5",
                "aux-teacher-policy-temp": "2.0",
                "aux-teacher-margin-weight": "0.5",
                "aux-teacher-margin-temp": "2.0",
            },
        ),
        (
            "aux_combo",
            {
                "aux-soft-weight": "0.5",
                "aux-soft-temp": "4.0",
                "aux-reply-weight": "0.25",
                "aux-ownership-weight": "0.5",
                "aux-short-value-weight": "0.5",
                "aux-wdl-weight": "0.25",
            },
        ),
    ],
    "targets": [
        (
            "baseline_visits_outcome",
            {
                "policy-target": "visits",
                "value-target": "outcome",
                "margin-loss": "two_hot_ce",
            },
        ),
        (
            "katago_pruned",
            {
                "policy-target": "katago_pruned",
                "value-target": "outcome",
                "margin-loss": "two_hot_ce",
            },
        ),
        (
            "completed_q",
            {
                "policy-target": "completed_q",
                "value-target": "outcome",
                "margin-loss": "two_hot_ce",
            },
        ),
        (
            "early_256v_visits",
            {
                "policy-target": "visits",
                "use-early-visits": "1",
                "value-target": "outcome",
                "margin-loss": "two_hot_ce",
            },
        ),
        (
            "value_phase_decay",
            {
                "policy-target": "visits",
                "value-target": "phase_decay",
                "q-mix-alpha": "0.5",
                "q-mix-decay": "linear",
                "q-mix-horizon": "30",
            },
        ),
        (
            "margin_hl_gauss",
            {
                "policy-target": "visits",
                "value-target": "outcome",
                "margin-loss": "hl_gauss",
                "hl-sigma": "2.0",
            },
        ),
        (
            "margin_hybrid_huber",
            {
                "policy-target": "visits",
                "value-target": "outcome",
                "margin-loss": "hybrid_ce_huber",
                "huber-delta": "4.0",
                "huber-weight": "0.1",
            },
        ),
        (
            "close_gaussian",
            {
                "policy-target": "visits",
                "value-target": "outcome",
                "close-loss-mode": "gaussian",
                "close-loss-sigma": "10.0",
                "close-loss-min-weight": "0.25",
            },
        ),
        (
            "targets_combo",
            {
                "policy-target": "katago_pruned",
                "value-target": "phase_decay",
                "q-mix-alpha": "0.5",
                "margin-loss": "hl_gauss",
                "hl-sigma": "2.0",
                "close-loss-mode": "gaussian",
                "close-loss-sigma": "10.0",
                "close-loss-min-weight": "0.25",
            },
        ),
    ],
    "arch": [
        ("arch_12x128", {"arch": "12x128"}),
        ("arch_16x128", {"arch": "16x128"}),
        ("arch_12x128_exp15", {"arch": "12x128_exp15"}),
        ("arch_12x128_gated15", {"arch": "12x128_gated15"}),
        ("arch_12x128_rich_head", {"arch": "12x128_rich_head"}),
        ("arch_12x128_phase4", {"arch": "12x128_phase4"}),
        ("arch_12x128_ext_pat", {"arch": "12x128_ext_pat"}),
        ("arch_12x128_extra_planes", {"arch": "12x128_extra_planes"}),
        ("arch_12x128_full_stem", {"arch": "12x128_full_stem"}),
    ],
    "arch-widths": [
        ("arch_12x128", {"arch": "12x128"}),
        ("arch_16x96", {"arch": "16x96"}),
        ("arch_8x160", {"arch": "8x160"}),
        ("arch_12x192", {"arch": "12x192"}),
        ("arch_12x128_gated20", {"arch": "12x128_gated20"}),
        ("arch_12x128_phase2", {"arch": "12x128_phase2"}),
    ],
    "positions": [
        ("deep_only", {"all-positions": "0", "include-solve-lines": "0"}),
        ("all_positions", {"all-positions": "1", "include-solve-lines": "0"}),
        ("deep_plus_solve", {"all-positions": "0", "include-solve-lines": "1"}),
        ("all_plus_solve", {"all-positions": "1", "include-solve-lines": "1"}),
    ],
    "sampling": [
        ("uniform", {"sample-mode": "uniform"}),
        (
            "disagree_loss",
            {
                "sample-mode": "disagreement",
                "weight-metric": "search_loss",
                "weight-scale": "1.0",
            },
        ),
        (
            "disagree_shift",
            {
                "sample-mode": "disagreement",
                "weight-metric": "search_shift",
                "weight-scale": "1.0",
            },
        ),
        (
            "disagree_kl",
            {
                "sample-mode": "disagreement",
                "weight-metric": "policy_kl",
                "weight-scale": "1.0",
            },
        ),
        (
            "close_2x",
            {"sample-mode": "close", "close-weight": "2.0", "close-margin": "8"},
        ),
        (
            "close_3x",
            {"sample-mode": "close", "close-weight": "3.0", "close-margin": "8"},
        ),
    ],
    "optim": [
        (
            "cos_wd025_pwd015",
            {
                "lr-schedule": "cosine",
                "weight-decay": "0.25",
                "policy-weight-decay": "0.15",
            },
        ),
        (
            "cos_wd025_pwd050",
            {
                "lr-schedule": "cosine",
                "weight-decay": "0.25",
                "policy-weight-decay": "0.5",
            },
        ),
        (
            "cos_wd050_pwd050",
            {
                "lr-schedule": "cosine",
                "weight-decay": "0.5",
                "policy-weight-decay": "0.5",
            },
        ),
        (
            "const_wd025",
            {
                "lr-schedule": "constant",
                "weight-decay": "0.25",
                "policy-weight-decay": "0.15",
            },
        ),
        (
            "step_wd025",
            {
                "lr-schedule": "step",
                "weight-decay": "0.25",
                "policy-weight-decay": "0.15",
            },
        ),
    ],
}

SUMMARY_COLUMNS: tuple[tuple[str, str], ...] = (
    ("step", "ep"),
    ("engine_margin_mae", "e_mae"),
    ("engine_top1", "e_top1"),
    ("engine_v1_pair", "v1_pair"),
    ("holdout_margin_mae", "h_mae"),
    ("holdout_policy_kl", "h_kl"),
    ("policy_loss", "ploss"),
    ("margin_loss", "mloss"),
    ("square_w_max_abs", "sq_max"),
)


@dataclass(frozen=True)
class RunSpec:
    name: str
    params: dict[str, str]
    out_dir: Path


def sanitize_name(text: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9._-]+", "_", text).strip("_")
    return cleaned or "run"


def parse_kv_list(items: list[str]) -> dict[str, str]:
    parsed: dict[str, str] = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"expected key=value, got {item!r}")
        key, value = item.split("=", 1)
        key = key.lstrip("-").strip()
        if not key:
            raise ValueError(f"empty key in {item!r}")
        parsed[key] = value
    return parsed


def parse_grid_specs(items: list[str]) -> list[tuple[str, list[str]]]:
    axes: list[tuple[str, list[str]]] = []
    for item in items:
        if "=" not in item:
            raise ValueError(f"expected key=v1,v2,... in --grid, got {item!r}")
        key, raw_vals = item.split("=", 1)
        key = key.lstrip("-").strip()
        vals = [v.strip() for v in raw_vals.split(",") if v.strip()]
        if not key or not vals:
            raise ValueError(f"invalid --grid entry {item!r}")
        axes.append((key, vals))
    return axes


def expand_runs(
    out_root: Path,
    base_params: dict[str, str],
    preset: str | None = None,
    grid_axes: list[tuple[str, list[str]]] | None = None,
    grid_json: Path | None = None,
) -> list[RunSpec]:
    """Expand preset / --grid / --grid-json into concrete RunSpecs."""
    variants: list[tuple[str, dict[str, str]]] = []

    if grid_json is not None:
        raw: Any = json.loads(grid_json.read_text())
        if isinstance(raw, list):
            for idx, entry in enumerate(raw):
                if not isinstance(entry, dict):
                    raise TypeError(f"grid json item {idx} must be an object")
                copy = {str(k).lstrip("-"): str(v) for k, v in entry.items()}
                name = copy.pop("name", f"run_{idx:02d}")
                variants.append((sanitize_name(name), copy))
        elif isinstance(raw, dict):
            json_axes = [
                (str(k).lstrip("-"), [str(x) for x in v])
                for k, v in raw.items()
                if isinstance(v, list)
            ]
            grid_axes = list(grid_axes or []) + json_axes
        else:
            raise TypeError(
                "grid json must be a list of run dicts or a dict of axis lists"
            )

    if preset is not None:
        if preset not in PRESETS:
            raise ValueError(
                f"unknown preset {preset!r}; choose from {', '.join(sorted(PRESETS))}"
            )
        variants.extend((name, dict(overrides)) for name, overrides in PRESETS[preset])

    if grid_axes:
        base_variants = variants if variants else [("", {})]
        expanded: list[tuple[str, dict[str, str]]] = []
        keys = [k for k, _ in grid_axes]
        val_lists = [vs for _, vs in grid_axes]
        for base_name, base_ov in base_variants:
            for combo in itertools.product(*val_lists):
                ov = dict(base_ov)
                parts = [base_name] if base_name else []
                for k, v in zip(keys, combo, strict=True):
                    ov[k] = v
                    parts.append(f"{k}_{v}")
                expanded.append((sanitize_name("__".join(parts)), ov))
        variants = expanded

    if not variants:
        variants = [("baseline", {})]

    runs: list[RunSpec] = []
    seen_names: set[str] = set()
    for name, overrides in variants:
        final_name = name
        suffix = 2
        while final_name in seen_names:
            final_name = f"{name}_{suffix}"
            suffix += 1
        seen_names.add(final_name)
        merged = dict(base_params)
        merged.update(overrides)
        runs.append(
            RunSpec(name=final_name, params=merged, out_dir=out_root / final_name)
        )
    return runs


def build_command(program: str, spec: RunSpec) -> list[str]:
    cmd = [program, "--dir", str(spec.out_dir)]
    for key in sorted(spec.params):
        cmd.extend([f"--{key}", spec.params[key]])
    return cmd


def load_run_metrics(run_dir: Path) -> dict[str, float] | None:
    """Read the last row of `<run_dir>/metrics.jsonl`, returning float metrics or None."""
    metrics_path = run_dir / "metrics.jsonl"
    if not metrics_path.is_file():
        return None
    last_line = ""
    for line in metrics_path.read_text().splitlines():
        if line.strip():
            last_line = line
    if not last_line:
        return None
    raw: dict[str, Any] = json.loads(last_line)
    out: dict[str, float] = {}
    for k, v in raw.items():
        if isinstance(v, (int, float)) and math.isfinite(float(v)):
            out[k] = float(v)
    return out


def pick_sort_metric(
    rows: list[tuple[RunSpec, dict[str, float] | None]], requested: str | None
) -> str:
    if requested:
        return requested
    for candidate in (
        "engine_margin_mae",
        "holdout_margin_mae",
        "margin_loss",
        "policy_loss",
    ):
        if any(m is not None and candidate in m for _, m in rows):
            return candidate
    return "engine_margin_mae"


def rank_runs(
    rows: list[tuple[RunSpec, dict[str, float] | None]],
    sort_by: str,
    higher_is_better: bool = False,
) -> list[tuple[RunSpec, dict[str, float] | None]]:
    def key_fn(item: tuple[RunSpec, dict[str, float] | None]) -> tuple[int, float, str]:
        spec, metrics = item
        if metrics is None or sort_by not in metrics:
            return (1, 0.0, spec.name)
        val = metrics[sort_by]
        return (0, -val if higher_is_better else val, spec.name)

    return sorted(rows, key=key_fn)


def format_summary_table(
    rows: list[tuple[RunSpec, dict[str, float] | None]],
    sort_by: str | None = None,
    higher_is_better: bool = False,
) -> str:
    metric_key = pick_sort_metric(rows, sort_by)
    ranked = rank_runs(rows, metric_key, higher_is_better=higher_is_better)

    active_cols: list[tuple[str, str]] = []
    for key, label in SUMMARY_COLUMNS:
        if any(m is not None and key in m for _, m in ranked):
            active_cols.append((key, label))
    if not any(k == metric_key for k, _ in active_cols) and any(
        m is not None and metric_key in m for _, m in ranked
    ):
        active_cols.insert(0, (metric_key, metric_key[:10]))

    name_w = max([len("run")] + [len(spec.name) for spec, _ in ranked])
    header_cells = [f"{'run':<{name_w}}"] + [f"{label:>9}" for _, label in active_cols]
    lines = ["  ".join(header_cells), "-" * len("  ".join(header_cells))]
    for spec, metrics in ranked:
        cells = [f"{spec.name:<{name_w}}"]
        for key, _ in active_cols:
            if metrics is None or key not in metrics:
                cells.append(f"{'-':>9}")
            elif key == "step":
                cells.append(f"{int(metrics[key]):9d}")
            else:
                cells.append(f"{metrics[key]:9.4f}")
        lines.append("  ".join(cells))
    return "\n".join(lines)


def build_visits_curve_command(
    top_runs: list[RunSpec],
    out_dir: Path,
    curve_program: str,
    visits: int,
    prior_temperature: float,
    engine_set: str | None = None,
    checkpoint: str = "best.weights",
) -> list[str]:
    cmd = [sys.executable, str(VISITS_CURVE_SCRIPT)]
    for spec in top_runs:
        ckpt = spec.out_dir / "weights" / checkpoint
        if not ckpt.is_file():
            ckpt = spec.out_dir / "weights" / "final.weights"
        cmd.append(f"{spec.name}={ckpt}")
    cmd.extend(
        [
            "--program",
            curve_program,
            "--out",
            str(out_dir),
            "--visits",
            str(visits),
            "--prior-temperature",
            str(prior_temperature),
        ]
    )
    if engine_set:
        cmd.extend(["--engine-set", engine_set])
    return cmd


def resolve_flipsight_bin_path(
    meta_path: Path,
    explicit_bin: Path | None = None,
    curve_engine_set: str | None = None,
) -> Path:
    if explicit_bin is not None:
        return explicit_bin.expanduser()
    expanded_meta = meta_path.expanduser()
    if expanded_meta.name.endswith(".meta.npz"):
        return expanded_meta.with_name(
            expanded_meta.name.removesuffix(".meta.npz") + ".bin"
        )
    if curve_engine_set:
        return Path(curve_engine_set).expanduser()
    return expanded_meta.with_suffix(".bin")


def build_flipsight_curve_commands(
    top_runs: list[RunSpec],
    bin_path: Path,
    out_dir: Path,
    curve_program: str,
    visits: int,
    prior_temperature: float,
    checkpoint: str = "best.weights",
) -> list[tuple[RunSpec, Path, list[str]]]:
    planned: list[tuple[RunSpec, Path, list[str]]] = []
    for spec in top_runs:
        ckpt = spec.out_dir / "weights" / checkpoint
        if not ckpt.is_file():
            ckpt = spec.out_dir / "weights" / "final.weights"
        moves_path = out_dir / f"{spec.name}.moves"
        cmd = [curve_program, "curve"]
        if "arch" in spec.params:
            cmd.extend(["--arch", spec.params["arch"]])
        cmd.extend(
            [
                str(bin_path),
                str(moves_path),
                str(ckpt),
                str(visits),
                str(prior_temperature),
            ]
        )
        planned.append((spec, moves_path, cmd))
    return planned


def build_flipsight_eval_command(
    moves_by_run: list[tuple[RunSpec, Path]],
    bin_path: Path,
    meta_path: Path,
    out_dir: Path,
) -> list[str]:
    moves_arg = ",".join(
        f"{spec.name}={moves_path}" for spec, moves_path in moves_by_run
    )
    return [
        sys.executable,
        str(FLIPSIGHT_EVAL_SCRIPT),
        "--bin",
        str(bin_path),
        "--meta",
        str(meta_path),
        "--moves",
        moves_arg,
        "--out-json",
        str(out_dir / "slices.json"),
        "--out-md",
        str(out_dir / "slices.md"),
    ]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--program", default="build/distill", help="distill binary path"
    )
    parser.add_argument(
        "--out", type=Path, required=True, help="sweep output root directory"
    )
    parser.add_argument(
        "--preset",
        choices=sorted(PRESETS),
        default=None,
        help="named sweep preset (Tracks 1-4: arch, aux, targets, mix/data-mix, dedup, positions, sampling, optim)",
    )
    parser.add_argument(
        "--grid",
        action="append",
        default=[],
        metavar="KEY=V1,V2,...",
        help="grid axis (repeatable; cartesian product)",
    )
    parser.add_argument("--grid-json", type=Path, default=None, help="JSON grid file")
    parser.add_argument(
        "--base-arg",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="shared distill flag (repeatable)",
    )
    # Convenience shared flags (forwarded directly to build/distill)
    parser.add_argument("--arch", default=None)
    parser.add_argument("--data", default=None)
    parser.add_argument("--from", dest="from_weights", default=None)
    parser.add_argument("--eval-bins", default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--steps-per-epoch", type=int, default=None)
    parser.add_argument("--batch", type=int, default=None)
    parser.add_argument("--holdout-games", type=int, default=None)
    parser.add_argument("--holdout-shards", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)

    parser.add_argument(
        "--dry-run", action="store_true", help="print planned commands and exit"
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="skip runs with existing weights/final.weights and metrics.jsonl",
    )
    parser.add_argument(
        "--sort-by", default=None, help="metric name for ranking summary table"
    )
    parser.add_argument(
        "--higher-is-better",
        action="store_true",
        help="rank --sort-by descending (e.g. engine_top1 or engine_v1_pair)",
    )
    parser.add_argument(
        "--visits-curve-top",
        type=int,
        default=0,
        help="run visits_curve.py on top K checkpoints (0 = disabled)",
    )
    parser.add_argument("--curve-visits", type=int, default=8192)
    parser.add_argument("--curve-temp", type=float, default=1.5)
    parser.add_argument("--curve-program", default=None, help="defaults to --program")
    parser.add_argument("--curve-engine-set", default=None)
    parser.add_argument(
        "--flipsight-eval-meta",
        type=Path,
        default=None,
        help="FlipSight .meta.npz path; invokes flipsight_eval/eval_slices.py on top checkpoints after visits_curve",
    )
    parser.add_argument(
        "--flipsight-eval-bin",
        type=Path,
        default=None,
        help="optional FlipSight .bin path (defaults to <meta_stem>.bin)",
    )
    return parser.parse_args(argv)


def collect_base_params(args: argparse.Namespace) -> dict[str, str]:
    base = parse_kv_list(args.base_arg)
    convenience: dict[str, Any] = {
        "arch": args.arch,
        "data": args.data,
        "from": args.from_weights,
        "eval-bins": args.eval_bins,
        "epochs": args.epochs,
        "steps-per-epoch": args.steps_per_epoch,
        "batch": args.batch,
        "holdout-games": args.holdout_games,
        "holdout-shards": args.holdout_shards,
        "seed": args.seed,
    }
    for k, v in convenience.items():
        if v is not None:
            base[k] = str(v)
    return base


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    base_params = collect_base_params(args)
    grid_axes = parse_grid_specs(args.grid)
    runs = expand_runs(
        out_root=args.out,
        base_params=base_params,
        preset=args.preset,
        grid_axes=grid_axes,
        grid_json=args.grid_json,
    )

    if args.dry_run:
        print(f"Dry run: {len(runs)} run(s) under {args.out}")
        for idx, spec in enumerate(runs, 1):
            print(
                f"[{idx}/{len(runs)}] {spec.name}: {' '.join(build_command(args.program, spec))}"
            )
        if args.visits_curve_top > 0 and args.flipsight_eval_meta is not None:
            fs_meta = args.flipsight_eval_meta.expanduser()
            fs_bin = resolve_flipsight_bin_path(
                fs_meta, args.flipsight_eval_bin, args.curve_engine_set
            )
            fs_dir = args.out / "flipsight_eval"
            preview = runs[: args.visits_curve_top]
            fs_curves = build_flipsight_curve_commands(
                top_runs=preview,
                bin_path=fs_bin,
                out_dir=fs_dir,
                curve_program=args.curve_program or args.program,
                visits=args.curve_visits,
                prior_temperature=args.curve_temp,
            )
            fs_eval_cmd = build_flipsight_eval_command(
                [(spec, moves_path) for spec, moves_path, _ in fs_curves],
                bin_path=fs_bin,
                meta_path=fs_meta,
                out_dir=fs_dir,
            )
            print("FlipSight eval (post-curve):", " ".join(fs_eval_cmd))
        return 0

    args.out.mkdir(parents=True, exist_ok=True)
    total = len(runs)
    print(f"0/{total}", flush=True)
    for idx, spec in enumerate(runs, 1):
        done_marker = spec.out_dir / "weights" / "final.weights"
        if (
            args.skip_existing
            and done_marker.is_file()
            and (spec.out_dir / "metrics.jsonl").is_file()
        ):
            print(f"skipping existing {spec.name}", flush=True)
            print(f"{idx}/{total}", flush=True)
            continue
        cmd = build_command(args.program, spec)
        print(f"=== [{idx}/{total}] {spec.name} ===", flush=True)
        print(" ".join(cmd), flush=True)
        subprocess.run(cmd, check=True)
        print(f"{idx}/{total}", flush=True)

    rows = [(spec, load_run_metrics(spec.out_dir)) for spec in runs]
    sort_metric = pick_sort_metric(rows, args.sort_by)
    table = format_summary_table(
        rows, sort_by=sort_metric, higher_is_better=args.higher_is_better
    )
    print()
    print(table)

    summary_payload = {
        "sort_by": sort_metric,
        "higher_is_better": args.higher_is_better,
        "runs": [
            {
                "name": spec.name,
                "dir": str(spec.out_dir),
                "params": spec.params,
                "metrics": metrics,
            }
            for spec, metrics in rank_runs(
                rows, sort_metric, higher_is_better=args.higher_is_better
            )
        ],
    }
    (args.out / "sweep_summary.json").write_text(
        json.dumps(summary_payload, indent=2) + "\n"
    )

    if args.visits_curve_top > 0:
        ranked = [
            spec
            for spec, metrics in rank_runs(
                rows, sort_metric, higher_is_better=args.higher_is_better
            )
            if metrics is not None
        ]
        top_runs = ranked[: args.visits_curve_top]
        if top_runs:
            curve_cmd = build_visits_curve_command(
                top_runs=top_runs,
                out_dir=args.out / "visits_curve",
                curve_program=args.curve_program or args.program,
                visits=args.curve_visits,
                prior_temperature=args.curve_temp,
                engine_set=args.curve_engine_set,
            )
            print("\nRunning visits_curve:", " ".join(curve_cmd), flush=True)
            subprocess.run(curve_cmd, check=True)

            if args.flipsight_eval_meta is not None:
                fs_meta = args.flipsight_eval_meta.expanduser()
                fs_bin = resolve_flipsight_bin_path(
                    fs_meta, args.flipsight_eval_bin, args.curve_engine_set
                )
                fs_dir = args.out / "flipsight_eval"
                fs_dir.mkdir(parents=True, exist_ok=True)
                fs_curves = build_flipsight_curve_commands(
                    top_runs=top_runs,
                    bin_path=fs_bin,
                    out_dir=fs_dir,
                    curve_program=args.curve_program or args.program,
                    visits=args.curve_visits,
                    prior_temperature=args.curve_temp,
                )
                for spec, _, c_cmd in fs_curves:
                    print(
                        f"\nRunning FlipSight curve for {spec.name}:",
                        " ".join(c_cmd),
                        flush=True,
                    )
                    subprocess.run(c_cmd, check=True)
                fs_eval_cmd = build_flipsight_eval_command(
                    [(spec, moves_path) for spec, moves_path, _ in fs_curves],
                    bin_path=fs_bin,
                    meta_path=fs_meta,
                    out_dir=fs_dir,
                )
                print(
                    "\nRunning FlipSight eval_slices:",
                    " ".join(fs_eval_cmd),
                    flush=True,
                )
                subprocess.run(fs_eval_cmd, check=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
