"""Writes a set of engine-labelled positions as engine_score.cuh reads it, beside the .npz:

    .venv/bin/python games/othello/engine_set.py ~/.cache/turbozero/othello/engine-sets/nr26-ggs-25k.npz

The .npz has each position's planes (obs, bits), legal moves (mask, bits) and moves' scores. In the
sets, games start in one orientation, so each position is turned by one of the board's 8 symmetries,
which a hash of its discs picks: the same one as in the runs before, so that scores compare. For the
same reason the positions whose moves engine_score.cuh plays, the first LOOKED_AHEAD with a choice of
them, are those that the runs before drew.
"""

import sys
from hashlib import blake2b
from pathlib import Path

import numpy as np

ILLEGAL = -128
LOOKED_AHEAD = 4096


def main() -> None:
    path = Path(sys.argv[1])
    with np.load(path) as file:
        obs, scores = file["obs"], file["scores"]
        legal = np.unpackbits(file["mask"], axis=1)[:, :65].astype(bool)
    if legal[:, 64].any() or not legal.any(1).all() or np.abs(scores[legal]).max() > 64:
        sys.exit("a position without a move, or a score that isn't a margin")
    discs = np.unpackbits(obs, axis=1).reshape(-1, 64, 2)
    scores = np.where(legal, scores, ILLEGAL)[:, :64].astype(np.int8)

    squares = np.arange(64).reshape(8, 8)
    turns = [np.rot90(b, k).ravel() for b in (squares, squares.T) for k in range(4)]
    turn = np.array(turns)[
        [blake2b(x.tobytes(), digest_size=1).digest()[0] % 8 for x in obs]
    ]
    discs = np.take_along_axis(discs, turn[:, :, None], axis=1)

    out = np.empty(len(obs), [("me", "<u8"), ("opp", "<u8"), ("scores", "i1", 64)])
    for i, player in enumerate(("me", "opp")):
        out[player] = np.packbits(discs[:, :, i], axis=1, bitorder="little").view(
            "<u8"
        )[:, 0]
    out["scores"] = np.take_along_axis(scores, turn, axis=1)

    ahead = np.flatnonzero(legal.sum(1) > 1)
    if len(ahead) > LOOKED_AHEAD:
        ahead = np.random.default_rng(42).choice(ahead, LOOKED_AHEAD, replace=False)
    rest = np.setdiff1d(np.arange(len(out)), ahead)
    out = out[np.concatenate([ahead, rest])]
    out.tofile(path.with_suffix(".bin"))
    print(f"{len(out)} positions in {path.with_suffix('.bin')}")


if __name__ == "__main__":
    main()
