"""Logging training runs. A `Trainer` logs to any `RunMonitor`: `RunDirMonitor` writes plain
files into a directory (`core.monitoring.run_dir`), and `Monitor` logs to a seaglass server
(https://github.com/jcbmrshll/seaglass), drawn with turbozero's views.

    # the server is $SEAGLASS_URL, else slick's (SLICK_URL); tags add $SEAGLASS_TAGS; notes are
    # what the run is testing and why (else $SEAGLASS_NOTES)
    monitor = Monitor(project="othello", notes="does a deeper search help?")
    Trainer(..., monitor=monitor)

`Monitor` is seaglass's, with turbozero's bundle (`VIEWS`), which the server keeps with each
run: its page plays the games logged to the run (see `episodes.pgx_two_player_episode`) and
explores the searches behind their moves. Each run declares what the metrics and media keys turbozero
logs are (`DECLARED`, from declared.json: a new metric needs a description there), and which
are its headline numbers. Inside a slick task, $SEAGLASS_URL and $SEAGLASS_TAGS are set, so a
run logs to slick and lists under the task that started it.
"""

import json
import os
from pathlib import Path
from typing import Any

import seaglass

from core.monitoring.run_dir import RunDirMonitor
from core.monitoring.run_monitor import RunMonitor

# the bundle runs are drawn with: layout.json and the modules it names
VIEWS = Path(__file__).with_name("views")
# what the metrics and media keys turbozero logs are, pattern -> `seaglass.Monitor.describe`'s
# arguments: a name takes each field from the first pattern that matches it and has the field
DECLARED: dict[str, dict[str, Any]] = json.loads(
    Path(__file__).with_name("declared.json").read_text()
)
# slick's seaglass server, on the tailnet
SLICK_URL = "http://slick/seaglass"
# the server runs log to when given none
DEFAULT_URL = os.environ.get("SEAGLASS_URL") or SLICK_URL


class Monitor(seaglass.Monitor):
    """A `seaglass.Monitor` whose runs are drawn with turbozero's views (`VIEWS`) and declare
    the metrics turbozero logs (`DECLARED`)."""

    def __init__(
        self,
        url: str | None = None,
        project: str = "default",
        name: str | None = None,
        **kwargs: Any,
    ):
        url = url or os.environ.get("SEAGLASS_URL") or SLICK_URL
        super().__init__(url, project=project, name=name, views=VIEWS, **kwargs)
        for pattern, declaration in DECLARED.items():
            self.describe(pattern, **declaration)


__all__ = [
    "DECLARED",
    "DEFAULT_URL",
    "SLICK_URL",
    "VIEWS",
    "Monitor",
    "RunDirMonitor",
    "RunMonitor",
]
