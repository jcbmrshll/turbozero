"""Exact endgame labels for Othello self-play (train.py's --solve-empties, on at 20 by default;
see core/training/endgame_solve.py): a game's solve point is its first position with `empties`
or fewer empty squares (or the next, --solve-balance-parity), and an exact solver's result for
it becomes the value target of every position before it; the game plays on to its stop depth
(--solve-stop-empties, by default drawn from 7 to 12 empties), each position stored from `empties`
on getting the game's result at its stop (--solve-past-labels outcome, the default) or its own
(exact).

A score head's targets (train.py's score_head=margin) are the exact final margins: an exact
solve's, which --solve-exact asks the native solver for (a win/draw/loss solve gives only the
result, and leaves a solved position's margin unknown).

Solvers:
- `native`: endgame.py's C++ solver, a win/draw/loss solve (only the result's sign is needed), or
  with --solve-exact an exact one (several times slower at 20 empties), compiled on first use
  with g++ (Modal's training image too).
- `edax`: Edax's -solve on a batch file, one process per batch of positions (setup_edax.sh
  builds it; Modal's training image doesn't), exact. For prototyping.
"""

import os
import re
import subprocess
import tempfile
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from engines import Edax

SOLVERS = ("native", "edax")
# positions an Edax process solves at a time
EDAX_BATCH = 32
# a solve's Edax hash table: 2^20 entries, about 32 MB a process
EDAX_HASH_BITS = 20


def empty_squares(state: Any) -> jax.Array:
    """A position's empty squares: its depth (see `EndgameSolve.depth_fn`)."""
    return 64 - jnp.sum(state.observation, dtype=jnp.int32)


def bitboards(observation: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Bitboards of the player to move's discs and the opponent's, from (n, 8, 8, 2) observations:
    bit i is square i, a1 = 0 to h8 = 63, row by row (as actions number them)."""
    discs = np.asarray(observation, dtype=bool).reshape(len(observation), 64, 2)
    bits = np.uint64(1) << np.arange(64, dtype=np.uint64)
    return (
        (discs[..., 0] * bits).sum(-1, dtype=np.uint64),
        (discs[..., 1] * bits).sum(-1, dtype=np.uint64),
    )


def results(margins: np.ndarray, current_player: np.ndarray) -> np.ndarray:
    """(n, 2) each player's result, as the environment's rewards at a game's end: 1 for a win, -1
    for a loss, 0 for a draw, from the exact final margins of the players to move."""
    return per_player(np.sign(np.asarray(margins)), current_player)


def per_player(mover: np.ndarray, current_player: np.ndarray) -> np.ndarray:
    """(n, 2) float32 each player's side of the zero-sum `mover` (n,), the player to move's: the
    player to move's as it is, the other's negated (e.g. the final scores of `game.scores`, from
    exact margins)."""
    mover = np.asarray(mover, np.float32)
    out = np.empty((len(mover), 2), np.float32)
    rows = np.arange(len(mover))
    player = np.asarray(current_player)
    out[rows, player] = mover
    out[rows, 1 - player] = -mover
    return out


def obf(me: int, opp: int) -> str:
    """A position in Edax's obf format, the player to move as X."""
    return (
        "".join("X" if me >> i & 1 else "O" if opp >> i & 1 else "-" for i in range(64))
        + " X;"
    )


def edax_margins(
    me: np.ndarray, opp: np.ndarray, threads: int, edax_dir: Path | None = None
) -> np.ndarray:
    """Exact final margins for the players to move, from Edax's -solve: `threads` processes at a
    time, each solving a batch of positions."""
    edax_dir = edax_dir or Edax.default_dir()
    if not Edax.installed(edax_dir):
        raise FileNotFoundError(
            f"no Edax in {edax_dir}: run examples/othello/setup_edax.sh"
        )
    boards = [obf(int(m), int(o)) for m, o in zip(me, opp, strict=True)]

    def solve(batch: list[str]) -> list[int]:
        with tempfile.NamedTemporaryFile("w", suffix=".obf") as f:
            f.write("\n".join(batch) + "\n")
            f.flush()
            out = subprocess.run(
                [str(edax_dir / "bin" / "edax"), "-solve", f.name, "-n", "1",
                 "-h", str(EDAX_HASH_BITS), "-book-usage", "off", "-l", "60"],
                cwd=edax_dir, capture_output=True, text=True, check=True,
            ).stdout  # fmt: skip
        rows = re.findall(r"^\s*(\d+)\|\s*(\d+)(@\d+%)?\s+([+-]\d+)", out, re.MULTILINE)
        if [int(r[0]) for r in rows] != list(range(1, len(batch) + 1)) or any(
            r[2] for r in rows
        ):
            raise RuntimeError(f"Edax didn't solve its batch exactly:\n{out[-1000:]}")
        return [int(r[3]) for r in rows]

    batches = [boards[i : i + EDAX_BATCH] for i in range(0, len(boards), EDAX_BATCH)]
    with ThreadPoolExecutor(threads) as pool:
        return np.array([m for b in pool.map(solve, batches) for m in b], np.int32)


def make_solve_fn(
    solver: str, threads: int, exact: bool = False
) -> Callable[[Any], dict[str, np.ndarray]]:
    """The solve function (see `EndgameSolve.solve_fn`) of `solver`, on `threads` cores: the
    players' results, and with an exact solve (`exact`, or Edax's) their final margins as the
    scores (see `game.scores`)."""
    if solver not in SOLVERS:
        raise ValueError(f"solver must be one of {SOLVERS}, got {solver!r}")

    if solver == "native":
        import endgame

        def margins(me: np.ndarray, opp: np.ndarray) -> np.ndarray:
            return endgame.solve_batch(me, opp, threads=threads, exact=exact)[0]
    else:
        exact = True

        def margins(me: np.ndarray, opp: np.ndarray) -> np.ndarray:
            return edax_margins(me, opp, threads)

    def solve(positions: Any) -> dict[str, np.ndarray]:
        me, opp = bitboards(positions.observation)
        solved = margins(me, opp)
        player = positions.current_player
        if not exact:
            return {"reward": results(solved, player)}
        return {"reward": results(solved, player), "score": per_player(solved, player)}

    return solve


def solve_slots(
    cycles: int,
    advance_every: int,
    cheapest_move: int,
    stored_move: int,
    empties: int,
    start_empties: int,
    stop_empties: tuple[int, int] = (0, 0),
    past_labels: str = "exact",
) -> int:
    """`EndgameSolve.slots` for self-play of `cycles` search cycles an epoch, playing the moves
    whose searches are done every `advance_every` cycles: the most solves an environment can add
    in two epochs, so that none finds every slot full. A move's search takes at least
    `cheapest_move` cycles, and a stored position's at least `stored_move` (with a playout cap, a
    fast search's and a full one's); games start with at most `start_empties` empty squares,
    reach their solve points at `empties`, and stop at `stop_empties` (`EndgameSolve`'s
    `stop_depths`), their positions from `empties` on labelled as `past_labels` says.

    A move is played at the first advance after its search is done, so an epoch's moves are at
    least ceil(cycles / advance_every) of its advances apart, but for its first, which can come
    at its first advance, searched in the epoch before. A game reaches `empties` in its
    (start_empties - empties + 1)-th move at the earliest (a move fills a square or passes), all
    played after the last game's, and its solve point's solve is then. With exact labels, a
    stored position from there to its stop has a solve too (the one reaching `empties` as well
    as the solve point's, if that is the position after it); with outcome labels, the game's
    stop has one (the solve point's, if it stops there)."""
    advances = cycles // advance_every

    def most(apart: int) -> int:
        """The most moves an epoch's advances can play at least `apart` advances apart."""
        return 0 if advances == 0 else 1 + (advances - 1) // apart

    to_solve = max(start_empties - empties, 0) + 1
    game = to_solve * -(-cheapest_move // advance_every)
    stored = -(-stored_move // advance_every)
    games = most(game)
    high, low = stop_empties
    # the deepest a game stops at, 0 at its end
    deepest = min(low + 1 if high > low else high, empties)
    if past_labels == "exact":
        # from `empties` to its stop a game plays at most a move on each empty square and a pass
        # before each; the game in progress as the epoch starts may be past its solve point
        most_past = 2 * (empties - deepest + 1)
        solves = games + min(most(stored), (games + 1) * most_past)
    elif high > 0:
        # the game in progress as the epoch starts may be past its solve point
        solves = 2 * games + 1
    else:
        solves = games
    return max(2 * solves, 1)


def default_threads() -> int:
    """The cores this process may run on."""
    return len(os.sched_getaffinity(0))
