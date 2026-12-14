"""What a training loop tells a monitor about its run (`RunMonitor`), so the trainer works with
any of them: `core.monitoring.Monitor` (a seaglass server), `RunDirMonitor` (plain files in a
directory), or one of your own."""

from typing import Any, Protocol


class RunMonitor(Protocol):
    """Hears about one run as it goes: `start` once with its configuration, then `log` and
    `activity` as it works, and `finish` with how it ended."""

    # the run's id where the monitor keeps it, if it has one; saved with the training state, so
    # a run continued from it can log to the same run (None: a new one)
    run_id: str | None

    def start(
        self, config: dict[str, Any] | None = None, total: int | None = None
    ) -> Any:
        """The run begins (or continues): its configuration, and `total`, the last step it
        will log."""
        ...

    def log(self, step: int, data: dict[str, Any]) -> None:
        """Values at `step` (scalars: python, numpy or jax); a monitor may drop values of kinds
        it doesn't keep."""
        ...

    def activity(self, text: str | None) -> None:
        """What the run is doing now, e.g. "epoch 3/200: training" (None: nothing to say)."""
        ...

    def finish(self, status: str = "finished") -> None:
        """The run ended: "finished", or e.g. "crashed" or "stopped"."""
        ...
