"""Holds an actor-learner run at a set number of passes per position, and gates actors on the
backlog.

Passes per position (training samples per new self-play position) move playing strength a lot,
and in an asynchronous run nothing holds them still: they'd float with how many actors are alive
and how fast each one is. So the learner takes a training step only when the positions it has
taken into its replay buffer pay for it, and takes positions into the buffer only as the steps
need them. Positions that arrive faster wait in the backlog (shards read but not yet spliced);
past `max_backlog_positions` actors are told to pause, and resume once it falls under half of
that. The backlog is taken oldest first, so every epoch of it makes the buffer's data about an
epoch staler: keep the limit near an epoch's positions.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

# float slack when comparing step budgets: 7.2 passes x positions isn't exact in binary
_EPS = 1e-9


@dataclass
class RatioController:
    """Counts positions taken and samples trained, and decides steps and pauses from them.

    Attributes:
        passes_per_position: training samples per position taken, e.g. 8.0
        train_batch: samples per training step
        max_backlog_positions: positions waiting outside the buffer before actors pause
        positions_ingested: positions taken into the replay buffer so far in the run
        train_steps: training steps taken so far in the run
        paused: whether actors are told to pause
    """

    passes_per_position: float
    train_batch: int
    max_backlog_positions: int
    positions_ingested: int = 0
    train_steps: int = 0
    paused: bool = False

    def __post_init__(self) -> None:
        if self.passes_per_position <= 0 or self.train_batch < 1:
            raise ValueError(
                f"passes per position and the batch must be positive, got "
                f"{self.passes_per_position} and {self.train_batch}"
            )
        if self.max_backlog_positions < 0:
            raise ValueError(
                f"max_backlog_positions can't be negative, got {self.max_backlog_positions}"
            )

    @property
    def samples_trained(self) -> int:
        return self.train_steps * self.train_batch

    @property
    def passes_per_position_run(self) -> float:
        """Samples trained per position taken over the run so far (0 before any)."""
        return self.samples_trained / max(self.positions_ingested, 1)

    def allowed_steps(self) -> int:
        """Training steps the positions taken so far pay for and that haven't been taken: 0
        means the learner waits for actors."""
        budget = (
            self.positions_ingested * self.passes_per_position - self.samples_trained
        )
        return max(0, math.floor(budget / self.train_batch + _EPS))

    def positions_needed(self, steps: int) -> int:
        """Positions still to take before `steps` more steps are allowed (0 if they are)."""
        target = (
            self.samples_trained + steps * self.train_batch
        ) / self.passes_per_position
        return max(0, math.ceil(target - self.positions_ingested - _EPS))

    def ingested(self, positions: int) -> None:
        self.positions_ingested += positions

    def trained(self, steps: int) -> None:
        self.train_steps += steps

    def update_pause(self, backlog_positions: int) -> bool:
        """Whether actors should pause, given the positions waiting outside the buffer: on above
        `max_backlog_positions`, off again below half of it, as it was in between."""
        if backlog_positions > self.max_backlog_positions:
            self.paused = True
        elif backlog_positions < 0.5 * self.max_backlog_positions:
            self.paused = False
        return self.paused

    def counters(self) -> dict[str, int]:
        """What a saved state keeps, for `restore`: the run's counts, not its settings."""
        return {
            "positions_ingested": self.positions_ingested,
            "train_steps": self.train_steps,
        }

    def restore(self, counters: dict[str, int]) -> None:
        self.positions_ingested = int(counters["positions_ingested"])
        self.train_steps = int(counters["train_steps"])

    def get_config(self) -> dict:
        config = asdict(self)
        for k in ("positions_ingested", "train_steps", "paused"):
            config.pop(k)
        return config
