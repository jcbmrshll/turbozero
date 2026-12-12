"""Holds an actor-learner run at or below a maximum number of passes per position.

Passes per position (training samples per new self-play position) move playing strength a lot,
and in an asynchronous run nothing holds them still: they'd float with how many actors are alive
and how fast each one is. The learner always ingests all newly arrived shards into the replay
buffer (so actors never pause and the buffer holds the freshest data), while waiting before
training if actors fall behind so passes per position never exceeds the target.

Optionally, `max_backlog_positions` can still be set to pause actors if desired (off by default).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

# float slack when comparing step budgets: 7.2 passes x positions isn't exact in binary
_EPS = 1e-9


@dataclass
class RatioController:
    """Counts positions taken and samples trained, and gates learner steps from them.

    Attributes:
        passes_per_position: target maximum training samples per position taken, e.g. 8.0
        train_batch: samples per training step
        max_backlog_positions: optional backlog cap to pause actors (None disables pausing)
        max_credit_positions: optional cap on banked surplus positions after each epoch so a
            long stretch of fast actors cannot build unbounded credit if actors later slow down
        positions_ingested: positions taken into the replay buffer so far in the run
        train_steps: training steps taken so far in the run
        credit_positions: unspent position credit towards future training steps
        paused: whether actors are told to pause
    """

    passes_per_position: float
    train_batch: int
    max_backlog_positions: int | None = None
    max_credit_positions: float | None = None
    positions_ingested: int = 0
    train_steps: int = 0
    credit_positions: float = 0.0
    paused: bool = False

    def __post_init__(self) -> None:
        if self.passes_per_position <= 0 or self.train_batch < 1:
            raise ValueError(
                f"passes per position and the batch must be positive, got "
                f"{self.passes_per_position} and {self.train_batch}"
            )
        if self.max_backlog_positions is not None and self.max_backlog_positions < 0:
            raise ValueError(
                f"max_backlog_positions can't be negative, got {self.max_backlog_positions}"
            )
        if self.max_credit_positions is not None and self.max_credit_positions < 0:
            raise ValueError(
                f"max_credit_positions can't be negative, got {self.max_credit_positions}"
            )

    @property
    def samples_trained(self) -> int:
        return self.train_steps * self.train_batch

    @property
    def passes_per_position_run(self) -> float:
        """Samples trained per position taken over the run so far (0 before any)."""
        return self.samples_trained / max(self.positions_ingested, 1)

    def allowed_steps(self) -> int:
        """Training steps the banked positions pay for: 0 means the learner waits for actors."""
        budget = self.credit_positions * self.passes_per_position
        return max(0, math.floor(budget / self.train_batch + _EPS))

    def positions_needed(self, steps: int) -> int:
        """Positions still to take before `steps` more steps are allowed (0 if they are)."""
        need = (steps * self.train_batch) / self.passes_per_position
        return max(0, math.ceil(need - self.credit_positions - _EPS))

    def ingested(self, positions: int) -> None:
        self.positions_ingested += positions
        self.credit_positions += positions

    def trained(self, steps: int) -> None:
        self.train_steps += steps
        self.credit_positions -= (steps * self.train_batch) / self.passes_per_position
        if self.max_credit_positions is not None:
            self.credit_positions = min(
                self.credit_positions, self.max_credit_positions
            )

    def update_pause(self, backlog_positions: int) -> bool:
        """Whether actors should pause, given the positions waiting outside the buffer: always
        False when `max_backlog_positions` is None; otherwise on above it and off below half."""
        if self.max_backlog_positions is None:
            self.paused = False
            return False
        if backlog_positions > self.max_backlog_positions:
            self.paused = True
        elif backlog_positions < 0.5 * self.max_backlog_positions:
            self.paused = False
        return self.paused

    def counters(self) -> dict[str, int | float]:
        """What a saved state keeps, for `restore`: the run's counts, not its settings."""
        return {
            "positions_ingested": self.positions_ingested,
            "train_steps": self.train_steps,
            "credit_positions": self.credit_positions,
        }

    def restore(self, counters: dict[str, int | float]) -> None:
        self.positions_ingested = int(counters["positions_ingested"])
        self.train_steps = int(counters["train_steps"])
        if "credit_positions" in counters:
            self.credit_positions = float(counters["credit_positions"])
        else:
            self.credit_positions = (
                self.positions_ingested
                - self.samples_trained / self.passes_per_position
            )
            if self.max_credit_positions is not None:
                self.credit_positions = min(
                    self.credit_positions, self.max_credit_positions
                )

    def get_config(self) -> dict:
        config = asdict(self)
        for k in ("positions_ingested", "train_steps", "credit_positions", "paused"):
            config.pop(k)
        return config
