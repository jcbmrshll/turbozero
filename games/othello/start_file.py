"""Writes positions for self-play's games to begin at, as --start-file reads them (game.h), beside the .npz:

    uv run games/othello/start_file.py starts.npz        # writes starts.bin

The .npz has `me` and `opp`, a uint64 for each position: the discs of the player to move and the other's,
square a1 in the lowest bit, then along the row. Anything else in it, such as `ply`, is left out: here a
game's first move is number 0 wherever it begins.
"""

import sys
from pathlib import Path

import numpy as np


def main() -> None:
    path = Path(sys.argv[1])
    with np.load(path) as file:
        me, opp = file["me"], file["opp"]
    if me.dtype != np.uint64 or opp.dtype != np.uint64 or me.ndim != 1:
        sys.exit("me and opp aren't lists of uint64")
    out = path.with_suffix(".bin")
    np.stack([me, opp], axis=1).astype("<u8").tofile(out)
    print(f"{len(me)} positions in {out}")


if __name__ == "__main__":
    main()
