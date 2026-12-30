"""Makes a set of engine-labelled positions: each legal move of each position scored by Neural Reversi.

    games/othello/setup_neural_reversi.sh       # once
    uv run games/othello/ggs_set.py --db ggs.sqlite --out positions.npz
    uv run games/othello/label_positions.py label positions.npz --end-depth 24 --workers 8 --out labels/0.npz
    uv run games/othello/label_positions.py assemble positions.npz labels/*.npz --end-depth 24 --out new.npz
    uv run games/othello/engine_set.py new.npz      # new.bin, as the training program reads it

`label` takes a range of the positions, --first to --last, so that the work can be done in parts: a part
is written when it ends. With --end-depth 24 a position takes 1 to 15 s of a core of a Ryzen 9900X3D.
Without, level 26 solves up to 30 empty squares exactly, and a position with 27 to 30 takes from 20 s to
minutes.

A set is an .npz with a row for each position:
- obs, mask: as ggs_set.py's file of positions has them, and game and source too
- scores: (65,) int16, the final disc margin the engine expects after each move, for the player making it.
  ILLEGAL where the move isn't legal
- depth: how many moves ahead it searched, and exact: whether that was to the end of the game, unpruned
- labeller: which of labeller_names scored it
- empties: empty squares
and source_names and source_descriptions, which say where the positions are from.
"""

import argparse
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Protocol

import numpy as np
from neural_reversi import ENGINE_DIR, MoveScores, NeuralReversi

ILLEGAL = -999
LEVEL = 26


class Engine(Protocol):
    def analyse(self, me: int, opp: int) -> MoveScores: ...

    def close(self) -> None: ...


def label(
    obs: np.ndarray, workers: int, engine: Callable[[], Engine]
) -> dict[str, np.ndarray]:
    """The scores, depth and exact of positions, given by their packed discs. Each of `workers` engines
    takes the next position when it has done one."""
    planes = np.unpackbits(obs, axis=1).reshape(-1, 64, 2).transpose(2, 0, 1)
    me, opp = np.packbits(planes, axis=2, bitorder="little").view("<u8")[:, :, 0]
    n = len(obs)
    scores = np.full((n, 65), ILLEGAL, np.int16)
    depth, exact = np.zeros(n, np.int8), np.zeros(n, bool)
    positions, lock = iter(range(n)), threading.Lock()
    start = time.monotonic()

    def work() -> None:
        scorer = engine()
        try:
            while True:
                with lock:
                    i = next(positions, None)
                if i is None:
                    return
                found = scorer.analyse(int(me[i]), int(opp[i]))
                for move, score in found.scores.items():
                    scores[i, move] = score
                depth[i], exact[i] = found.depth, found.exact
                if i % 25 == 0:
                    seconds = time.monotonic() - start
                    print(f"{i}/{n} positions, {seconds:.0f} s", flush=True)
        finally:
            scorer.close()

    with ThreadPoolExecutor(workers) as pool:
        for future in [pool.submit(work) for _ in range(workers)]:
            future.result()
    return {"scores": scores, "depth": depth, "exact": exact}


def assemble(
    positions: dict[str, np.ndarray], parts: list[Path], labeller: str
) -> dict[str, np.ndarray]:
    """The set, from the positions and the files of labels, which cover each position once."""
    n = len(positions["game"])
    times = np.zeros(n, int)
    labels = {
        "scores": np.full((n, 65), ILLEGAL, np.int16),
        "depth": np.zeros(n, np.int8),
        "exact": np.zeros(n, bool),
    }
    for path in parts:
        with np.load(path) as part:
            times[part["index"]] += 1
            for name, values in labels.items():
                values[part["index"]] = part[name]
    if (times != 1).any():
        raise ValueError(
            f"{(times == 0).sum()} positions have no labels, and {(times > 1).sum()} have several"
        )
    discs = np.unpackbits(positions["obs"], axis=1).sum(1)
    return {
        **positions,
        **labels,
        "labeller": np.zeros(n, np.int8),
        "labeller_names": np.array([labeller]),
        "empties": (64 - discs).astype(np.int8),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Labels positions by an engine.")
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("label", help="score a range of the positions")
    one.add_argument("positions", type=Path)
    one.add_argument("--first", type=int, default=0)
    one.add_argument("--last", type=int, help="the one after the last; default: all")
    one.add_argument("--workers", type=int, default=1, help="engines, a core each")
    one.add_argument("--engine-dir", type=Path, default=ENGINE_DIR)
    two = commands.add_parser("assemble", help="the set, from positions and labels")
    two.add_argument("positions", type=Path)
    two.add_argument("labels", type=Path, nargs="+", help="files that `label` wrote")
    for command in (one, two):
        command.add_argument("--level", type=int, default=LEVEL)
        command.add_argument(
            "--end-depth", type=int, help="solve exactly from this many empty squares"
        )
        command.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    with np.load(args.positions) as file:
        positions = dict(file)
    if args.command == "label":
        index = np.arange(len(positions["game"]))[args.first : args.last]
        found = label(
            positions["obs"][index],
            args.workers,
            lambda: NeuralReversi(args.level, args.engine_dir, args.end_depth),
        )
        legal = np.unpackbits(positions["mask"][index], axis=1)[:, :65].astype(bool)
        if ((found["scores"] != ILLEGAL) != legal).any():
            raise SystemExit("the moves the engine scored aren't the legal ones")
        out = {"index": index, **found}
    else:
        labeller = f"neural-reversi level {args.level}"
        if args.end_depth is not None:
            labeller += f" end-depth {args.end_depth}"
        out = assemble(positions, args.labels, labeller)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, allow_pickle=False, **out)
    print(
        f"{args.out}: {len(out['scores'])} positions, {out['exact'].sum()} of them exact"
    )


if __name__ == "__main__":
    main()
