"""Makes solved.txt, the positions the training program scores the network on, each with every move scored
by Pascal Pons's solver (https://github.com/PascalPons/connect4):

    games/connect_four/setup_solver.sh       # once
    uv run games/connect_four/solved.py

The positions come from games the solver plays with some of its moves at random: --per-source of them from
games with 10% random moves, the sort a strong player meets, as many from games with 30%, and as many from
wholly random ones, the sort a young network plays. Each has a choice of move, and mirror images and other
orders of the same moves count once. The same --seed gives the same file. It takes under a minute.

A position is the moves so far, a string of columns counted from 1. A move's score is for the player making
it: 0 for a draw, positive for a win, the sooner the higher, negative for a loss, the sooner the lower.
"""

import argparse
import os
import subprocess
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Protocol

import numpy as np

CACHE = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
SOLVER_DIR = Path(os.environ.get("SOLVER_DIR", CACHE / "turbozero/connect_four/solver"))
COLUMNS, SQUARES = 7, 42
FULL = -1000  # the solver's score of a move in a full column
GAMES = 256  # played at once
NOISES = (0.1, 0.3, 1.0)
HEAD = """\
# Connect Four positions with every move scored exactly by Pascal Pons's solver
# (https://github.com/PascalPons/connect4): the moves so far, columns from 1 (- for none), then each
# column's score for the player to move. A win is positive, the sooner the higher, a loss negative, a draw
# 0, and a full column x. A third each from games with 10%, 30% and 100% of moves at random.
"""


class Scores(Protocol):
    def analyse(self, positions: Sequence[str]) -> np.ndarray:
        """(positions, 7): each move's score. No game may have ended."""
        ...


class Solver:
    """Processes that share the positions, and remember every answer."""

    def __init__(self, directory: Path = SOLVER_DIR, workers: int = 8):
        program, book = directory / "c4solver", directory / "7x6.book"
        if not (program.exists() and book.exists()):
            raise FileNotFoundError(f"no solver in {directory}: run setup_solver.sh")
        self.processes = [
            subprocess.Popen(
                [str(program), "-a", "-b", str(book)],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
            )
            for _ in range(workers)
        ]
        self.known: dict[str, np.ndarray] = {}

    def analyse(self, positions: Sequence[str]) -> np.ndarray:
        todo = iter([p for p in dict.fromkeys(positions) if p not in self.known])

        def drain(process: subprocess.Popen[str]) -> None:
            assert process.stdin is not None and process.stdout is not None
            for (
                position
            ) in todo:  # a list's iterator hands each out once, to any thread
                process.stdin.write(position + "\n")
                process.stdin.flush()
                reply = process.stdout.readline().split()
                if not reply:
                    raise RuntimeError(f"the solver stopped on position {position!r}")
                self.known[position] = np.array(reply[-COLUMNS:], np.int16)

        with ThreadPoolExecutor(len(self.processes)) as pool:
            list(pool.map(drain, self.processes))
        return np.stack([self.known[position] for position in positions])

    def close(self) -> None:
        for process in self.processes:
            process.communicate()


def wins_now(score: int, ply: int) -> bool:
    """Whether a move with this score, `ply` moves into a game, wins at once: no later win scores as
    much."""
    return score == (SQUARES + 1 - ply) // 2


def canonical(position: str) -> tuple:
    """What a position shares with its mirror image and with every other order of its moves: the squares
    of each side's discs."""
    heights = [0] * COLUMNS
    discs: tuple[list, list] = ([], [])
    for ply, column in enumerate(int(c) - 1 for c in position):
        discs[ply % 2].append((column, heights[column]))
        heights[column] += 1
    mirrored = [[(COLUMNS - 1 - c, r) for c, r in side] for side in discs]
    return min(tuple(tuple(sorted(s)) for s in both) for both in (discs, mirrored))


def play_games(
    solver: Scores, noise: float, rng: np.random.Generator
) -> dict[str, np.ndarray]:
    """The positions of `GAMES` games and their scores. The solver's best move is played each turn, or with
    probability `noise` any legal one."""
    seen = {}
    live = [""] * GAMES
    while live:
        scores = solver.analyse(live)
        seen.update(zip(live, scores))
        after = []
        for position, row in zip(live, scores):
            legal = np.flatnonzero(row != FULL)
            best = np.flatnonzero(row == row[legal].max())
            column = rng.choice(legal if rng.random() < noise else best)
            ended = wins_now(int(row[column]), len(position))
            if not ended and len(position) + 1 < SQUARES:
                after.append(position + str(column + 1))
        live = after
    return seen


def sample(
    solver: Scores, noises: Sequence[float], per_source: int, seed: int
) -> list[tuple[str, np.ndarray]]:
    """Positions with their scores, `per_source` for each of `noises`."""
    rng = np.random.default_rng(seed)
    taken: dict[tuple, tuple[str, np.ndarray]] = {}
    for noise in noises:
        found: dict[tuple, tuple[str, np.ndarray]] = {}
        while len(found) < per_source:
            before = len(found)
            for position, row in play_games(solver, noise, rng).items():
                if (row != FULL).sum() >= 2:
                    key = canonical(position)
                    if key not in taken:
                        found.setdefault(key, (position, row))
            if len(found) == before:
                raise ValueError(
                    f"{noise:.0%} random moves: only {before} positions to be found"
                )
        keys = sorted(found)
        for i in sorted(rng.choice(len(keys), per_source, replace=False)):
            taken[keys[i]] = found[keys[i]]
    return list(taken.values())


def text(positions: list[tuple[str, np.ndarray]]) -> str:
    lines = [
        " ".join([position or "-", *("x" if s == FULL else str(s) for s in row)])
        for position, row in positions
    ]
    return HEAD + "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Makes solved.txt.")
    parser.add_argument("--per-source", type=int, default=1667)
    parser.add_argument("--workers", type=int, default=8, help="solver processes")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=Path(__file__).with_suffix(".txt"))
    args = parser.parse_args()
    solver = Solver(workers=args.workers)
    positions = sample(solver, NOISES, args.per_source, args.seed)
    solver.close()
    args.out.write_text(text(positions))
    print(f"{args.out}: {len(positions)} positions")


if __name__ == "__main__":
    main()
