"""A run logged as plain files in a directory (`core.monitoring.RunDirMonitor`)."""

import json
import os

import jax.numpy as jnp
import numpy as np
import pytest

from core.monitoring import RunDirMonitor


def rows(run_dir):
    return [
        json.loads(line)
        for line in (run_dir / "metrics.jsonl").read_text().splitlines()
    ]


def test_each_log_appends_a_row_of_its_scalars(monkeypatch, tmp_path):
    run_dir = tmp_path / "run"
    monitor = RunDirMonitor(run_dir)
    monkeypatch.setattr("core.monitoring.run_dir.time.time", lambda: 1234.5)

    monitor.log(0, {"loss": 1.5, "loss/value": 0.25})
    monitor.log(
        1,
        {
            "loss": jnp.float32(0.5),
            "games": np.int64(3),
            "solved": True,
            "top1": float("nan"),
            "grad": float("inf"),
            # not scalars: left out
            "histogram": np.zeros(3),
            "name": "x",
        },
    )
    # nothing to keep, no row
    monitor.log(2, {"histogram": np.zeros(3)})

    assert rows(run_dir) == [
        {"step": 0, "time": 1234.5, "loss": 1.5, "loss/value": 0.25},
        {
            "step": 1,
            "time": 1234.5,
            "loss": 0.5,
            "games": 3,
            "solved": 1,
            "top1": None,
            "grad": None,
        },
    ]
    # a monitor on the same directory carries on after the rows already there
    RunDirMonitor(run_dir).log(3, {"loss": 0.25})
    assert [row["step"] for row in rows(run_dir)] == [0, 1, 3]


def test_start_writes_the_config(tmp_path):
    monitor = RunDirMonitor(tmp_path)

    assert (
        monitor.start({"seed": 3, "fn": np.mean, "nested": {"lr": 1e-3}}, total=9)
        is monitor
    )

    config = json.loads((tmp_path / "config.json").read_text())
    assert config["seed"] == 3 and config["nested"] == {"lr": 1e-3}
    # what JSON can't hold is written as text
    assert isinstance(config["fn"], str)
    assert monitor.run_id is None


def test_the_status_is_the_latest_activity(tmp_path):
    monitor = RunDirMonitor(tmp_path)

    monitor.activity("epoch 0/2: self-play")
    monitor.activity("epoch 1/2: training\nand more")
    assert (tmp_path / "status").read_text() == "epoch 1/2: training"
    monitor.activity(None)
    assert (tmp_path / "status").read_text() == ""
    # written aside and renamed: no temporary file is left
    assert os.listdir(tmp_path) == ["status"]


@pytest.mark.parametrize(
    "ended, status",
    [
        ("finished", "finished"),
        ("crashed", "crashed (in epoch 1/2: training)"),
        ("stopped", "stopped (in epoch 1/2: training)"),
    ],
)
def test_finish_says_how_the_run_ended_and_where(tmp_path, ended, status):
    monitor = RunDirMonitor(tmp_path)
    monitor.activity("epoch 1/2: training")

    monitor.finish(ended)

    assert (tmp_path / "status").read_text() == status


def test_a_run_that_ends_before_any_activity_says_only_how(tmp_path):
    monitor = RunDirMonitor(tmp_path)

    monitor.finish("crashed")

    assert (tmp_path / "status").read_text() == "crashed"
