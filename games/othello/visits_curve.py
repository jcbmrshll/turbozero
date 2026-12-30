"""How many discs a move loses after 1, 2, 4 ... visits of a network's search, for several networks at once:

    ./build.sh othello/rays4x64
    uv run games/othello/visits_curve.py plain=runs/a,runs/b new=runs/c --program build/rays4x64 --out curve

writes curve/curve.html, a plot with a table, and curve/curve.json. A network is a run's directory, for its newest
weights, or a .weights file. Runs with a comma between them are averaged, position by position, and the first
name is what the others are compared with. A network of another size needs its own program: new=runs/c@build/12x128.

A move loses the engine's best score less its own. The positions are the 1,000 of visits_curve_positions.txt, each
from a different game, with 30 to 52 squares empty: 895 from strong programs' games on GGS and 105 from near random
12-disc starts. Their scores are in the set that engine_set.py writes, from searches 26 moves deep, none to the end of
the game. So some of what is left at many visits is where the engine and the network disagree, not a mistake.

131,072 visits take a 4x64 about 5 minutes on an RTX 5080 with 24 cores, and 12 GB of memory; 8,192 take 20 seconds.
Networks measured before into the same --out aren't measured again, so one can be added later.
"""

import argparse
import json
import subprocess
import sys
import zlib
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
ENGINE_SET = Path.home() / ".cache/turbozero/othello/engine-sets/nr26-ggs-25k.bin"
POSITION = np.dtype([("me", "<u8"), ("opp", "<u8"), ("scores", "i1", 64)])
ILLEGAL = -128


def positions(engine_set: Path, boards: Path) -> np.ndarray:
    """The set's entries for a file of boards, one a line: the discs of who moves and the other's, in hex."""
    all_of_them = np.fromfile(engine_set, POSITION)
    where = {(int(p["me"]), int(p["opp"])): i for i, p in enumerate(all_of_them)}
    lines = (line.split() for line in boards.read_text().splitlines())
    wanted = [(int(me, 16), int(opp, 16)) for me, opp in lines]
    missing = sum(board not in where for board in wanted)
    if missing:
        sys.exit(f"{missing} of the {len(wanted)} positions aren't in {engine_set}")
    return all_of_them[[where[board] for board in wanted]]


def newest_weights(network: str) -> Path:
    path = Path(network).expanduser()
    if path.is_dir():
        path = max((path / "weights").glob("*.weights"), default=path / "weights")
    if not path.is_file():
        sys.exit(f"no weights in {network}")
    return path.resolve()


def measure(
    program: str, weights: Path, chosen: Path, visits: int, temperature: float
) -> np.ndarray:
    """The square played, by position and by 1, 2, 4 ... visits."""
    asked = {
        "weights": str(weights),
        "written": weights.stat().st_mtime,
        "visits": visits,
        "prior_temperature": temperature,
        "positions": zlib.crc32(chosen.read_bytes()),
    }
    name = f"{weights.parent.parent.name}-{weights.stem}"
    said, moves = (
        chosen.parent / f"{name}{end}" for end in (".measured.json", ".moves")
    )
    if not (said.exists() and json.loads(said.read_text()) == asked):
        said.unlink(missing_ok=True)
        print(weights, flush=True)
        command = [program, "curve", chosen, moves, weights, visits, temperature]
        subprocess.run([str(x) for x in command], check=True)
        said.write_text(json.dumps(asked))
    return np.fromfile(moves, "u1").reshape(-1, visits.bit_length())


def discs_lost(entries: np.ndarray, moves: np.ndarray) -> np.ndarray:
    scores = entries["scores"].astype(float)
    of_moves = np.take_along_axis(scores, moves.astype(int), 1)
    if (of_moves == ILLEGAL).any():
        raise ValueError("an illegal move")
    return scores.max(1, keepdims=True) - of_moves


def summary(lost: dict[str, list[np.ndarray]]) -> dict:
    """Of each name's runs, by position and visits: the means, and the differences from the first name with half of
    their 95% range, over positions."""
    means = {name: np.mean(runs, 0) for name, runs in lost.items()}
    first, *others = means
    count, marks = means[first].shape

    def difference(name: str) -> dict:
        less = means[name] - means[first]
        half = 1.96 * less.std(0, ddof=1) / count**0.5
        return {
            "mean": less.mean(0).round(4).tolist(),
            "range": half.round(4).tolist(),
        }

    return {
        "positions": count,
        "visits": [2**k for k in range(marks)],
        "names": list(means),
        "lost": {name: x.mean(0).round(4).tolist() for name, x in means.items()},
        "runs": {
            name: [x.mean(0).round(4).tolist() for x in runs]
            for name, runs in lost.items()
        },
        "difference": {name: difference(name) for name in others},
    }


def table(found: dict) -> str:
    first, *others = found["names"]
    lines = [
        "  ".join([f"{'visits':>7}", f"{first:>8}", *(f"{n:>24}" for n in others)])
    ]
    for k, visits in enumerate(found["visits"]):
        cells = [f"{visits:7}", f"{found['lost'][first][k]:8.3f}"]
        for name in others:
            less = found["difference"][name]
            cells.append(
                f"{found['lost'][name][k]:.3f} ({less['mean'][k]:+.3f} ±{less['range'][k]:.3f})".rjust(
                    24
                )
            )
        lines.append("  ".join(cells))
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("networks", nargs="+", metavar="name=run[,run...][@program]")
    parser.add_argument("--program", default="build/12x128")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--visits", type=int, default=131072, help="a power of 2")
    parser.add_argument("--prior-temperature", type=float, default=1.5)
    parser.add_argument("--title", default="Discs lost per move by search visits")
    parser.add_argument("--engine-set", type=Path, default=ENGINE_SET)
    parser.add_argument(
        "--positions", type=Path, default=HERE / "visits_curve_positions.txt"
    )
    args = parser.parse_args()

    entries = positions(args.engine_set, args.positions)
    args.out.mkdir(parents=True, exist_ok=True)
    chosen = args.out / "positions.bin"
    entries.tofile(chosen)
    lost = {}
    for network in args.networks:
        name, _, runs = network.partition("=")
        runs, _, program = runs.partition("@")
        lost[name] = [
            discs_lost(
                entries,
                measure(
                    program or args.program,
                    newest_weights(run),
                    chosen,
                    args.visits,
                    args.prior_temperature,
                ),
            )
            for run in runs.split(",")
        ]
    found = summary(lost) | {"title": args.title}
    (args.out / "curve.json").write_text(json.dumps(found))
    page = (HERE / "visits_curve.html").read_text()
    (args.out / "curve.html").write_text(
        page.replace("null /*DATA*/", json.dumps(found))
    )
    print(table(found))
    print(args.out / "curve.html")


if __name__ == "__main__":
    main()
