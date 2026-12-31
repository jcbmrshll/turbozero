"""Unit tests for games/othello/distill/sweep.py."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from distill import sweep


def test_parse_args_and_preset_expansion(tmp_path: Path) -> None:
    args = sweep.parse_args(
        [
            "--out",
            str(tmp_path / "sw"),
            "--preset",
            "dedup",
            "--data",
            "tests/data/000000.games",
            "--epochs",
            "10",
            "--batch",
            "256",
            "--base-arg",
            "lr=3e-4",
            "--dry-run",
        ]
    )
    base = sweep.collect_base_params(args)
    assert base["data"] == "tests/data/000000.games"
    assert base["epochs"] == "10"
    assert base["batch"] == "256"
    assert base["lr"] == "3e-4"

    runs = sweep.expand_runs(
        out_root=args.out, base_params=base, preset=args.preset, grid_axes=[]
    )
    assert [r.name for r in runs] == ["dedup_0", "dedup_1", "dedup_2", "dedup_4"]
    assert [r.params["dedup-cap"] for r in runs] == ["0", "1", "2", "4"]
    cmd = sweep.build_command("build/distill", runs[1])
    assert cmd[:3] == ["build/distill", "--dir", str(args.out / "dedup_1")]
    assert "--dedup-cap" in cmd
    assert cmd[cmd.index("--dedup-cap") + 1] == "1"


def test_cartesian_grid_and_grid_json(tmp_path: Path) -> None:
    axes = sweep.parse_grid_specs(["lr=3e-4,5e-4", "policy-weight-decay=0.15,0.5"])
    runs = sweep.expand_runs(
        out_root=tmp_path,
        base_params={"data": "tests/data/000000.games"},
        grid_axes=axes,
    )
    assert len(runs) == 4
    combos = {(r.params["lr"], r.params["policy-weight-decay"]) for r in runs}
    assert combos == {
        ("3e-4", "0.15"),
        ("3e-4", "0.5"),
        ("5e-4", "0.15"),
        ("5e-4", "0.5"),
    }

    grid_file = tmp_path / "grid.json"
    grid_file.write_text(
        json.dumps(
            [
                {"name": "a_run", "lr": "1e-4", "dedup-cap": 1},
                {"name": "b_run", "lr": "5e-4", "dedup-cap": 2},
            ]
        )
    )
    json_runs = sweep.expand_runs(
        out_root=tmp_path, base_params={"data": "d"}, grid_json=grid_file
    )
    assert [r.name for r in json_runs] == ["a_run", "b_run"]
    assert json_runs[0].params["dedup-cap"] == "1"
    assert json_runs[1].params["lr"] == "5e-4"


def test_dry_run_cli_prints_commands_and_creates_nothing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out_dir = tmp_path / "dry_out"
    rc = sweep.main(
        [
            "--program",
            "build/distill",
            "--out",
            str(out_dir),
            "--preset",
            "positions",
            "--data",
            "tests/data/000000.games",
            "--dry-run",
        ]
    )
    assert rc == 0
    assert not out_dir.exists()
    captured = capsys.readouterr().out
    assert "Dry run: 4 run(s)" in captured
    assert "deep_only" in captured
    assert "all_plus_solve" in captured
    assert "--include-solve-lines 1" in captured


def test_summary_table_ranking_and_visits_curve_command(tmp_path: Path) -> None:
    specs = [
        sweep.RunSpec("run_slow", {}, tmp_path / "run_slow"),
        sweep.RunSpec("run_best", {}, tmp_path / "run_best"),
        sweep.RunSpec("run_missing", {}, tmp_path / "run_missing"),
    ]
    for spec in specs[:2]:
        (spec.out_dir / "weights").mkdir(parents=True)
    (specs[0].out_dir / "metrics.jsonl").write_text(
        json.dumps(
            {
                "step": 10,
                "engine_margin_mae": 2.35,
                "engine_top1": 0.62,
                "holdout_margin_mae": 2.50,
                "policy_loss": 1.10,
            }
        )
        + "\n"
    )
    (specs[1].out_dir / "metrics.jsonl").write_text(
        json.dumps(
            {
                "step": 10,
                "engine_margin_mae": 2.12,
                "engine_top1": 0.66,
                "holdout_margin_mae": 2.20,
                "policy_loss": 1.02,
            }
        )
        + "\n"
    )
    (specs[1].out_dir / "weights" / "best.weights").write_bytes(b"")
    (specs[0].out_dir / "weights" / "final.weights").write_bytes(b"")

    rows = [(s, sweep.load_run_metrics(s.out_dir)) for s in specs]
    table = sweep.format_summary_table(rows)
    lines = table.splitlines()
    assert "e_mae" in lines[0]
    assert "e_top1" in lines[0]
    # Ranked ascending by engine_margin_mae: run_best first, run_slow second, run_missing last
    assert lines[2].startswith("run_best")
    assert lines[3].startswith("run_slow")
    assert lines[4].startswith("run_missing")
    assert "-" in lines[4]

    # Higher-is-better ranking on engine_top1
    ranked_top1 = sweep.rank_runs(rows, "engine_top1", higher_is_better=True)
    assert [s.name for s, _ in ranked_top1] == ["run_best", "run_slow", "run_missing"]

    # Visits curve command picks best.weights when present, falls back to final.weights
    curve_cmd = sweep.build_visits_curve_command(
        top_runs=[specs[1], specs[0]],
        out_dir=tmp_path / "curve",
        curve_program="build/distill",
        visits=4096,
        prior_temperature=1.75,
    )
    assert f"run_best={specs[1].out_dir / 'weights' / 'best.weights'}" in curve_cmd
    assert f"run_slow={specs[0].out_dir / 'weights' / 'final.weights'}" in curve_cmd
    assert "--visits" in curve_cmd and "4096" in curve_cmd
    assert "--prior-temperature" in curve_cmd and "1.75" in curve_cmd


@pytest.mark.parametrize(
    ("preset", "expected_flag", "min_runs"),
    [
        ("mix", "--data", 4),
        ("dedup", "--dedup-cap", 4),
        ("aux", "--aux-ownership-weight", 8),
        ("targets", "--policy-target", 8),
        ("arch", "--arch", 9),
        ("arch-widths", "--arch", 6),
    ],
)
def test_track_presets_dry_run(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    preset: str,
    expected_flag: str,
    min_runs: int,
) -> None:
    out_dir = tmp_path / f"dry_{preset}"
    rc = sweep.main(
        [
            "--program",
            "build/distill",
            "--out",
            str(out_dir),
            "--preset",
            preset,
            "--data",
            "tests/data/000000.games",
            "--dry-run",
        ]
    )
    assert rc == 0
    assert not out_dir.exists()
    out = capsys.readouterr().out
    assert "Dry run:" in out
    assert expected_flag in out
    runs = sweep.expand_runs(
        out_root=out_dir,
        base_params={"data": "tests/data/000000.games"},
        preset=preset,
    )
    assert len(runs) >= min_runs


def test_flipsight_eval_meta_integration(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fs_meta = tmp_path / "fs_val.meta.npz"
    resolved_bin = sweep.resolve_flipsight_bin_path(fs_meta)
    assert resolved_bin == tmp_path / "fs_val.bin"

    specs = [
        sweep.RunSpec("arch_12x128", {"arch": "12x128"}, tmp_path / "arch_12x128"),
        sweep.RunSpec("arch_16x96", {"arch": "16x96"}, tmp_path / "arch_16x96"),
    ]
    for s in specs:
        (s.out_dir / "weights").mkdir(parents=True)
        (s.out_dir / "weights" / "best.weights").write_bytes(b"")

    fs_dir = tmp_path / "flipsight_eval"
    curves = sweep.build_flipsight_curve_commands(
        top_runs=specs,
        bin_path=resolved_bin,
        out_dir=fs_dir,
        curve_program="build/distill",
        visits=4096,
        prior_temperature=1.5,
    )
    assert len(curves) == 2
    assert curves[1][2][:4] == ["build/distill", "curve", "--arch", "16x96"]

    eval_cmd = sweep.build_flipsight_eval_command(
        [(s, m) for s, m, _ in curves],
        bin_path=resolved_bin,
        meta_path=fs_meta,
        out_dir=fs_dir,
    )
    assert str(sweep.FLIPSIGHT_EVAL_SCRIPT) in eval_cmd
    assert "--meta" in eval_cmd and str(fs_meta) in eval_cmd
    assert "--bin" in eval_cmd and str(resolved_bin) in eval_cmd
    moves_arg = eval_cmd[eval_cmd.index("--moves") + 1]
    assert "arch_12x128=" in moves_arg and "arch_16x96=" in moves_arg

    # Dry-run CLI prints FlipSight eval plan when --flipsight-eval-meta and --visits-curve-top are given.
    rc = sweep.main(
        [
            "--program",
            "build/distill",
            "--out",
            str(tmp_path / "dry_fs"),
            "--preset",
            "targets",
            "--data",
            "tests/data/000000.games",
            "--visits-curve-top",
            "2",
            "--flipsight-eval-meta",
            str(fs_meta),
            "--dry-run",
        ]
    )
    assert rc == 0
    captured = capsys.readouterr().out
    assert "FlipSight eval (post-curve):" in captured
    assert "eval_slices.py" in captured
