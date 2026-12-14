"""A run's log as plain files in a directory (`RunDirMonitor`), for whatever reads files to show
it: a dashboard, a notebook, a script that compares runs.

    metrics.jsonl   one JSON object per `log`: {"step": 3, "time": 1765700000.2, "loss": 2.64}
    status          one line: what the run is doing now ("epoch 3/200: training"), and at the
                    end how it ended ("finished", "crashed (in epoch 3/200: training)")
    config.json     the run's configuration, as `start` was given it

metrics.jsonl is only appended to, a whole line at a time, so a reader can follow it as it grows
and take only complete lines. Each row carries its own `time`, in seconds since the epoch.
`status` and `config.json` are replaced whole (written aside, then renamed), so a reader never
sees half of one.
"""

import json
import math
import os
import time
from numbers import Integral, Real
from pathlib import Path
from typing import Any


def scalar(value: Any) -> int | float | None:
    """`value` as a plain int or float if it is a scalar (python, numpy or jax), else None."""
    if getattr(value, "shape", None) == () and hasattr(value, "item"):
        value = value.item()
    if isinstance(value, Integral):
        return int(value)
    if isinstance(value, Real):
        return float(value)
    return None


class RunDirMonitor:
    """A `RunMonitor` that writes the run's files (see the module's docstring) into `path`,
    made if missing. Of each `log`, only the scalars are kept, NaN and inf as null. A run that
    is killed outright, without the chance to `finish`, keeps its last activity as its
    status."""

    def __init__(self, path: str | os.PathLike):
        self.path = Path(path)
        self.path.mkdir(parents=True, exist_ok=True)
        # a directory is the run, so it has no id of its own
        self.run_id: str | None = None
        self.last_activity: str | None = None

    def start(
        self, config: dict[str, Any] | None = None, total: int | None = None
    ) -> "RunDirMonitor":
        """Writes config.json; values JSON can't hold are written as text."""
        if config is not None:
            self._replace("config.json", json.dumps(config, default=str, indent=1))
        return self

    def log(self, step: int, data: dict[str, Any]) -> None:
        """Appends a row of `data`'s scalars at `step`, if it has any."""
        values = {k: x for k, v in data.items() if (x := scalar(v)) is not None}
        if not values:
            return
        row = {
            "step": int(step),
            "time": time.time(),
            **{
                k: None if isinstance(x, float) and not math.isfinite(x) else x
                for k, x in values.items()
            },
        }
        with open(self.path / "metrics.jsonl", "a") as f:
            f.write(json.dumps(row) + "\n")

    def activity(self, text: str | None) -> None:
        """Replaces the status with `text`'s first line (empty for None)."""
        self.last_activity = text
        self._replace("status", text.splitlines()[0] if text else "")

    def finish(self, status: str = "finished") -> None:
        """Ends the status with `status`, and unless the run finished, what it was doing:
        "crashed (in epoch 3/200: training)"."""
        if status != "finished" and self.last_activity:
            status = f"{status} (in {self.last_activity.splitlines()[0]})"
        self._replace("status", status)

    def _replace(self, name: str, text: str) -> None:
        tmp = self.path / f".{name}.tmp"
        tmp.write_text(text)
        os.replace(tmp, self.path / name)
