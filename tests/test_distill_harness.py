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
