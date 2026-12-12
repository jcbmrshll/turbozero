"""A run's files for armada, in $ARM_RUN_DIR: metrics.jsonl, status, media/ and config.json
(armada's run format, internal/runs/README.md). Outside armada, with no $ARM_RUN_DIR, every
call does nothing.

armada copies the files while the run runs, takes whole lines of metrics.jsonl only and never
stamps rows, so each row carries its own time; a run only ever appends to it.
"""

import json
import math
import os
import time
from numbers import Real
from typing import Any


def _path(*name: str) -> str | None:
    d = os.environ.get("ARM_RUN_DIR")
    return os.path.join(d, *name) if d else None


def scalar(value: Any) -> float | None:
    """A plain float for a scalar (python, numpy or jax), None for anything else."""
    if isinstance(value, Real):
        return float(value)
    if getattr(value, "shape", None) == () and hasattr(value, "item"):
        item = value.item()
        return float(item) if isinstance(item, Real) else None
    return None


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
