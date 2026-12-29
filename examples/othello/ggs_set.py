"""Samples the positions of an engine-labelled set (see engine_set.py) from GGS's random starts,
to measure networks where GGS plays rather than on XOT openings:
- 21 to 50 empty squares: positions of GGS's own `s8r14` games (14 random discs; the archive
  ggs.py's `extract` reads, as obench keeps it in ~/.cache/obench/ggs-archive.sqlite), from 2025
  on, both players rated 2600 or more, none lost on time, one game a start (a synchro match
  plays each start twice). `s8r14-rs1` where every disc of the start is in the central 4x4
  box, which `ggs.random_setup` keeps them to, `s8r14-rs2` otherwise (`ggs.random_setup_2`)
- 52 and 51: new `s8r12` starts (12 random discs; the archive has a few hundred `s8r12` games,
  none since 2014), half `random_setup(12)` (`s8r12-rs1`), half `random_setup_2(12)`
  (`s8r12-rs2`): half of them as they are, and half after one move of Neural Reversi at level 16

    uv run examples/othello/ggs_set.py --out ~/.cache/turbozero/othello/ggs-set/positions.npz
    # then label and assemble with label_positions.py (cloud, assemble), at --end-depth 24

Every position has two legal moves or more and is the only one of its kind up to the board's
symmetries; a game gives at most one a band of `BANDS` and 4 in all, each band drawing first from
the games that have given fewest. A position's `game` is its GGS game's id, or for an `s8r12`
start `S8R12_GAMES` plus its index.
"""

import argparse
import json
import sqlite3
import sys
import zlib
from pathlib import Path

import numpy as np
from engine_set import SYMMETRY_ACTIONS
from engines import CACHE_DIR, Board, NeuralReversi
from game import PASS, action
from ggs import Start, random_setup, random_setup_2
from label_positions import save_positions

GGS_ARCHIVE = Path.home() / ".cache" / "obench" / "ggs-archive.sqlite"
SOURCES = ("s8r14-rs1", "s8r14-rs2", "s8r12-rs1", "s8r12-rs2")
DESCRIPTIONS = (
    "GGS s8r14 games (2025 on, both rated 2600+), starts with every disc in the central 4x4",
    "GGS s8r14 games (2025 on, both rated 2600+), starts with discs outside the central 4x4",
    "s8r12 random_setup(12) starts, as they are or after one Neural Reversi L16 move",
    "s8r12 random_setup_2(12) starts, as they are or after one Neural Reversi L16 move",
)
# the archive's bands: (fewest empty squares, most, positions of a set of 25,000)
BANDS = ((21, 24, 5000), (25, 31, 5000), (32, 39, 6250), (40, 47, 5000), (48, 50, 2250))
# the s8r12 positions of a set of 25,000 at 52 empty squares and at 51
S8R12 = (750, 750)
SINCE = 1735689600  # 2025-01-01 UTC
MIN_RATING = 2600
S8R12_GAMES = 10**9
NR_LEVEL = 16
# the 16 squares of the central 4x4 box, c3 to f6
CENTRAL_BOX4 = sum(1 << (r * 8 + c) for r in range(2, 6) for c in range(2, 6))


def canonical_key(me: int, opp: int) -> bytes:
    """What a position (the mover's discs, the opponent's) shares with its images under the
    board's symmetries, and with no other."""
    bits = np.array([[me >> i & 1, opp >> i & 1] for i in range(64)], dtype=np.uint8)
    return min(np.packbits(bits[s[:64]]).tobytes() for s in SYMMETRY_ACTIONS)


def archive_games(db: Path) -> list[tuple[int, int, list[tuple[int, int, int]]]]:
    """The archive's s8r14 games this set takes positions from, one a start: (game id, source,
    each position it reaches as (mover's discs, opponent's, legal moves))."""
    connection = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    rows = connection.execute(
        "SELECT id, start, moves FROM games WHERE type = 's8r14' AND at >= ? "
        "AND black_rating >= ? AND white_rating >= ? AND ending = '' ORDER BY id",
        (SINCE, MIN_RATING, MIN_RATING),
    ).fetchall()
    connection.close()
    seen: set[str] = set()
    games = []
    for gid, text, blob in rows:
        if text in seen:
            continue
        seen.add(text)
        start = Start.parse(text).playable()
        if start.discs != 14:
            continue
        board = start.board()
        positions = []
        for move in json.loads(zlib.decompress(blob)):
            if move[0].lower() in ("pa", "ps", "pass"):
                continue
            legal = board.legal()
            if not legal:
                break
            mover = 0 if board.black_to_move else 1
            positions.append((board.discs[mover], board.discs[1 - mover], len(legal)))
            m = action(move[0])
            if m not in legal:
                break
            board.play(m)
        source = 0 if (start.black | start.white) & ~CENTRAL_BOX4 == 0 else 1
        games.append((int(gid), source, positions))
    return games


def sample_archive(
    games: list[tuple[int, int, list[tuple[int, int, int]]]],
    bands: list[tuple[int, int, int]],
    rng: np.random.Generator,
    taken: set[bytes],
    per_game: int = 4,
) -> list[tuple[int, int, int, int]]:
    """Each band's count of positions from `games` (see the module's docstring): (me, opp,
    game id, source) each; `taken` holds the positions' symmetry keys, and gets these'."""
    used = np.zeros(len(games), np.int64)
    out = []
    for lo, hi, count in bands:
        order = rng.permutation(len(games))
        # fewest positions given first, at random among equals
        order = order[np.argsort(used[order], kind="stable")]
        got = 0
        for g in order:
            if got == count:
                break
            if used[g] >= per_game:
                continue
            gid, source, positions = games[g]
            fits = [
                (me, opp)
                for me, opp, moves in positions
                if moves >= 2 and lo <= 64 - (me | opp).bit_count() <= hi
            ]
            for i in rng.permutation(len(fits)):
                me, opp = fits[i]
                key = canonical_key(me, opp)
                if key in taken:
                    continue
                taken.add(key)
                out.append((me, opp, gid, source))
                used[g] += 1
                got += 1
                break
        if got < count:
            raise ValueError(f"{lo}-{hi} empty squares: {got} positions, not {count}")
    return out


def s8r12_positions(
    at52: int,
    at51: int,
    rng: np.random.Generator,
    taken: set[bytes],
    engine: NeuralReversi,
) -> list[tuple[int, int, int, int]]:
    """`at52` new s8r12 starts and `at51` positions a Neural Reversi move after others, each
    with two legal moves or more and alternately of s8r12-rs1 and -rs2: (me, opp, game, source),
    `game` S8R12_GAMES plus the start's index. `taken` as `sample_archive`'s."""
    out: list[tuple[int, int, int, int]] = []
    index = 0
    while len(out) < at52 + at51:
        rs = len(out) % 2
        start = (random_setup if rs == 0 else random_setup_2)(12, rng).playable()
        index += 1
        board = start.board()
        if start.discs != 12 or len(board.legal()) < 2:
            continue
        mover = 0 if board.black_to_move else 1
        start_key = canonical_key(board.discs[mover], board.discs[1 - mover])
        if start_key in taken:
            continue
        if len(out) >= at52:
            engine.set_position(start.black, start.white, start.color)
            board.play(engine.genmove(board.color))
            mover = 0 if board.black_to_move else 1
            if len(board.legal()) < 2:
                continue
        me, opp = board.discs[mover], board.discs[1 - mover]
        key = canonical_key(me, opp)
        if key in taken:
            continue
        taken |= {start_key, key}
        out.append((me, opp, S8R12_GAMES + index, 2 + rs))
    return out


def observations(me: np.ndarray, opp: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(N, 8, 8, 2) bool observations and (N, 65) bool legal moves of positions given as
    bitboards, the mover's discs first."""
    obs = np.zeros((len(me), 8, 8, 2), bool)
    legal = np.zeros((len(me), 65), bool)
    for i, (m, o) in enumerate(zip(me, opp, strict=True)):
        board = Board.at(int(m), int(o), "b")
        obs[i, ..., 0] = np.array([m >> s & 1 for s in range(64)], bool).reshape(8, 8)
        obs[i, ..., 1] = np.array([o >> s & 1 for s in range(64)], bool).reshape(8, 8)
        legal[i, board.legal()] = True
    assert legal[:, :PASS].sum(axis=1).min() >= 2
    return obs, legal


def main() -> None:
    parser = argparse.ArgumentParser(description="Positions from GGS random starts.")
    parser.add_argument("--db", default=str(GGS_ARCHIVE))
    parser.add_argument("--count", type=int, default=25000)
    parser.add_argument("--per-game", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default=str(CACHE_DIR / "ggs-set" / "positions.npz"))
    args = parser.parse_args()

    scale = args.count / 25000
    bands = [(lo, hi, round(n * scale)) for lo, hi, n in BANDS]
    at52, at51 = (round(n * scale) for n in S8R12)
    bands[-1] = (
        *bands[-1][:2],
        args.count - at52 - at51 - sum(n for *_, n in bands[:-1]),
    )
    rng = np.random.default_rng(args.seed)
    taken: set[bytes] = set()
    games = archive_games(Path(args.db))
    print(f"{len(games)} archive games", flush=True)
    picked = sample_archive(games, bands, rng, taken, args.per_game)
    engine = NeuralReversi(NeuralReversi.default_dir(), NR_LEVEL)
    try:
        picked += s8r12_positions(at52, at51, rng, taken, engine)
    finally:
        engine.close()
    # shuffled, so that any range of them is a fair share of the labelling
    picked = [picked[i] for i in rng.permutation(len(picked))]
    me, opp, game, source = (np.array(x, dtype) for x, dtype in zip(
        zip(*picked, strict=True), (np.uint64, np.uint64, np.int64, np.int8), strict=True
    ))  # fmt: skip
    obs, legal = observations(me, opp)
    out = Path(args.out).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    save_positions(out, obs, legal, game, source, list(SOURCES), list(DESCRIPTIONS))
    empties = 64 - obs.sum(axis=(1, 2, 3))
    print(json.dumps({
        "out": str(out), "positions": len(game), "games": len(set(game.tolist())),
        "empties": {int(e): int((empties == e).sum()) for e in np.unique(empties)},
        "sources": {s: int((source == i).sum()) for i, s in enumerate(SOURCES)},
    }), flush=True)  # fmt: skip


if __name__ == "__main__":
    sys.exit(main())
