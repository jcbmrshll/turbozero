"""A run's files for armada, in $ARM_RUN_DIR: metrics.jsonl, status, media/ and config.json
(armada's run format, internal/runs/README.md), or copied there from a run that writes them
elsewhere (`copy_remote`). Outside armada, with no $ARM_RUN_DIR, every call does nothing.

armada copies the files while the run runs, takes whole lines of metrics.jsonl only and never
stamps rows, so each row carries its own time; a run only ever appends to it.
"""

import json
import math
import os
import time
from collections.abc import Callable
from typing import Any


def _path(*name: str) -> str | None:
    d = os.environ.get("ARM_RUN_DIR")
    return os.path.join(d, *name) if d else None


def log(step: int, **metrics: Any) -> None:
    """One metrics.jsonl row: step, time (epoch seconds) and the values; NaN and inf become
    null."""
    if p := _path("metrics.jsonl"):
        row = {"step": step, "time": time.time(), **metrics}
        row = {
            k: None if isinstance(v, float) and not math.isfinite(v) else v
            for k, v in row.items()
        }
        with open(p, "a") as f:
            f.write(json.dumps(row, default=float) + "\n")


def status(text: str | None) -> None:
    """The one line saying what the run is doing now, replaced whole."""
    if p := _path("status"):
        with open(p + ".tmp", "w") as f:
            f.write(str(text).splitlines()[0] if text else "")
        os.replace(p + ".tmp", p)


def media(name: str, data: bytes | str) -> None:
    """A file under media/ (bytes or text), named by step by convention: 'board-1200.svg'."""
    if p := _path("media", os.path.basename(name)):
        os.makedirs(os.path.dirname(p), exist_ok=True)
        if isinstance(data, bytes):
            with open(p, "wb") as f:
                f.write(data)
        else:
            with open(p, "w") as f:
                f.write(data)


def config(params: dict) -> None:
    """config.json: the params as the program saw them; what JSON can't hold, as text."""
    if p := _path("config.json"):
        with open(p, "w") as f:
            json.dump(params, f, default=str, indent=1)


def _read_bytes(path: str) -> bytes | None:
    try:
        with open(path, "rb") as f:
            return f.read()
    except FileNotFoundError:
        return None


def copy_remote(read: Callable[[str, int], bytes | None]) -> str | None:
    """One pass of following a run that writes these files somewhere else (a Modal volume, a
    bucket): appends the remote metrics.jsonl's new whole lines to the local one, replaces
    config.json when it has changed, and returns the remote status line (None if it has none)
    for the caller to write, perhaps with its own words added, with `status`.

    `read(name, start)` is the remote file `name` from byte `start` on: b"" at or past its end,
    None if it doesn't exist. The local metrics.jsonl only ever holds copied lines, so its size
    is how far the copy has got, and a follower started again carries on where it stopped. A
    half-written last line waits for the next pass. A read may come back zero-filled where the
    remote store has a file's size but not yet its bytes (Modal's volumes do, briefly): the copy
    stops at the first NUL, which no JSON line or status holds, and takes the rest next pass.
    Without $ARM_RUN_DIR, does nothing."""
    metrics = _path("metrics.jsonl")
    if metrics is None:
        return None
    done = os.path.getsize(metrics) if os.path.exists(metrics) else 0
    new = (read("metrics.jsonl", done) or b"").split(b"\0", 1)[0]
    whole = new[: new.rfind(b"\n") + 1]
    if whole:
        with open(metrics, "ab") as f:
            f.write(whole)
    remote_config = read("config.json", 0)
    p = os.path.join(os.path.dirname(metrics), "config.json")
    if remote_config and b"\0" not in remote_config and remote_config != _read_bytes(p):
        with open(p + ".tmp", "wb") as f:
            f.write(remote_config)
        os.replace(p + ".tmp", p)
    text = read("status", 0)
    if text is None or b"\0" in text:
        return None
    lines = text.decode(errors="replace").splitlines()
    return lines[0] if lines else ""
