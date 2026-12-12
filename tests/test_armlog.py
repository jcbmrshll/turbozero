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


class _Remote:
    """A remote run directory: `read(name, start)` as a bucket or volume answers it."""

    def __init__(self):
        self.files: dict[str, bytes] = {}

    def read(self, name: str, start: int) -> bytes | None:
        data = self.files.get(name)
        return None if data is None else data[start:]


def test_copy_remote_appends_whole_lines_and_resumes(monkeypatch, tmp_path):
    monkeypatch.setenv("ARM_RUN_DIR", str(tmp_path))
    remote = _Remote()

    # nothing there yet
    assert armlog.copy_remote(remote.read) is None
    assert not (tmp_path / "config.json").exists()

    remote.files["metrics.jsonl"] = b'{"step": 0, "loss": 1}\n{"step": 1, "lo'
    remote.files["status"] = b"epoch 1/3: training\n"
    remote.files["config.json"] = b'{"lr": 0.001}'
    assert armlog.copy_remote(remote.read) == "epoch 1/3: training"
    # the half-written line waits
    assert (tmp_path / "metrics.jsonl").read_bytes() == b'{"step": 0, "loss": 1}\n'
    assert (tmp_path / "config.json").read_bytes() == b'{"lr": 0.001}'

    remote.files["metrics.jsonl"] += b'ss": 0.5}\n{"step": 2, "loss": 0.25}\n'
    remote.files["config.json"] = b'{"lr": 0.0005}'
    armlog.copy_remote(remote.read)
    # a pass with nothing new adds nothing
    armlog.copy_remote(remote.read)
    rows = [
        json.loads(x) for x in (tmp_path / "metrics.jsonl").read_text().splitlines()
    ]
    assert [row["step"] for row in rows] == [0, 1, 2]
    assert (tmp_path / "config.json").read_bytes() == b'{"lr": 0.0005}'
    assert sorted(os.listdir(tmp_path)) == ["config.json", "metrics.jsonl"]


def test_copy_remote_status_is_one_line(monkeypatch, tmp_path):
    monkeypatch.setenv("ARM_RUN_DIR", str(tmp_path))
    remote = _Remote()
    remote.files["status"] = b""
    assert armlog.copy_remote(remote.read) == ""
    remote.files["status"] = b"saving\nthe state"
    assert armlog.copy_remote(remote.read) == "saving"


def test_copy_remote_without_a_run_dir_reads_nothing(monkeypatch, tmp_path):
    monkeypatch.delenv("ARM_RUN_DIR", raising=False)
    monkeypatch.chdir(tmp_path)
    reads = []
    assert armlog.copy_remote(lambda name, start: reads.append(name)) is None
    assert reads == [] and os.listdir(tmp_path) == []


def test_copy_remote_takes_nothing_zero_filled(monkeypatch, tmp_path):
    """A store that knows a file's size before its bytes reads NULs there for a while."""
    monkeypatch.setenv("ARM_RUN_DIR", str(tmp_path))
    remote = _Remote()
    remote.files["metrics.jsonl"] = b'{"step": 0}\n' + b"\0" * 12 + b'{"step": 2}\n'
    remote.files["config.json"] = b"\0" * 8
    remote.files["status"] = b"\0" * 20
    assert armlog.copy_remote(remote.read) is None
    assert (tmp_path / "metrics.jsonl").read_bytes() == b'{"step": 0}\n'
    assert not (tmp_path / "config.json").exists()
    # once the bytes are there, the copy carries on from where it stopped
    remote.files["metrics.jsonl"] = b'{"step": 0}\n{"step": 1}\n{"step": 2}\n'
    remote.files["status"] = b"epoch 3/4: training"
    assert armlog.copy_remote(remote.read) == "epoch 3/4: training"
    rows = [
        json.loads(x) for x in (tmp_path / "metrics.jsonl").read_text().splitlines()
    ]
    assert [row["step"] for row in rows] == [0, 1, 2]
