"""A run's files for armada (`core.monitoring.armlog`): written into $ARM_RUN_DIR, and nothing
at all without it."""

import json
import os

import numpy as np

from core.monitoring import armlog


def test_rows_append_with_their_step_and_time(monkeypatch, tmp_path):
    monkeypatch.setenv("ARM_RUN_DIR", str(tmp_path))
    monkeypatch.setattr(armlog.time, "time", lambda: 1234.5)

    armlog.log(0, loss=1.5, **{"loss/value": 0.25})
    armlog.log(1, loss=np.float32(0.5), top1=float("nan"), grad=float("inf"))

    lines = (tmp_path / "metrics.jsonl").read_text().splitlines()
    assert [json.loads(line) for line in lines] == [
        {"step": 0, "time": 1234.5, "loss": 1.5, "loss/value": 0.25},
        # numpy scalars as numbers, NaN and inf as null
        {"step": 1, "time": 1234.5, "loss": 0.5, "top1": None, "grad": None},
    ]


def test_status_is_the_last_line_set(monkeypatch, tmp_path):
    monkeypatch.setenv("ARM_RUN_DIR", str(tmp_path))

    armlog.status("epoch 0/2: self-play")
    armlog.status("epoch 1/2: training\nand more")

    assert (tmp_path / "status").read_text() == "epoch 1/2: training"
    armlog.status(None)
    assert (tmp_path / "status").read_text() == ""
    assert os.listdir(tmp_path) == ["status"]


def test_config_and_media(monkeypatch, tmp_path):
    monkeypatch.setenv("ARM_RUN_DIR", str(tmp_path))

    armlog.config({"seed": 3, "fn": np.mean, "nested": {"lr": 1e-3}})
    armlog.media("board-12.svg", "<svg/>")
    armlog.media("../outside-12.npy", b"\x00\x01")

    config = json.loads((tmp_path / "config.json").read_text())
    assert config["seed"] == 3 and config["nested"] == {"lr": 1e-3}
    # what JSON can't hold is recorded as text
    assert isinstance(config["fn"], str)
    assert (tmp_path / "media" / "board-12.svg").read_text() == "<svg/>"
    # a name is only ever a file under media/
    assert (tmp_path / "media" / "outside-12.npy").read_bytes() == b"\x00\x01"


def test_without_a_run_dir_nothing_is_written(monkeypatch, tmp_path):
    monkeypatch.delenv("ARM_RUN_DIR", raising=False)
    monkeypatch.chdir(tmp_path)

    armlog.log(0, loss=1.0)
    armlog.status("epoch 0/1: self-play")
    armlog.config({"seed": 0})
    armlog.media("board-0.svg", "<svg/>")

    assert os.listdir(tmp_path) == []


def test_scalar_takes_python_numpy_and_jax_scalars_only():
    import jax.numpy as jnp

    assert armlog.scalar(2) == 2.0 and armlog.scalar(True) == 1.0
    assert armlog.scalar(np.float32(0.5)) == 0.5
    assert armlog.scalar(jnp.array(3, dtype=jnp.int32)) == 3.0
    assert armlog.scalar(np.zeros(2)) is None
    assert armlog.scalar("text") is None and armlog.scalar(None) is None
