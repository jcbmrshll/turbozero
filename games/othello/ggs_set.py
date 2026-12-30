"""Samples the positions of an engine-labelled set from the random starts of GGS, the server where
Othello programs play each other (https://skatgame.net/mburo/ggs/):
- 21 to 50 empty squares: from games of its type s8r14, which start with 14 random discs. From 2025 on,
  both players rated 2600 or more, none resigned or lost on time, one game a start (a match plays each
  twice). They are s8r14-rs1 if the start's discs are all in the central 4x4, and s8r14-rs2 otherwise
- 52 and 51: from new starts of 12 random discs, half by `random_setup` (s8r12-rs1) and half by
  `random_setup_2` (s8r12-rs2). Half of each are as they are, and half after Neural Reversi's best move
  at level 16

    uv run games/othello/ggs_set.py --db ggs.sqlite --out positions.npz

ggs.sqlite has GGS's archive in a table `games`: id, at (Unix seconds), type, start (64 squares from a1 on,
"*" black, "O" white, "-" empty, then who is to move), moves (zlib's JSON, a list for each move that begins
with its square or "pass"), black_rating, white_rating and ending ("" for a game played to its end).

Every position has two legal moves or more, and is the only one of its kind up to the board's symmetries.
A game gives at most one to each of `BANDS`, and 4 in all.

The .npz has, for each position, obs (its 64 squares' bits, the mover's disc and the opponent's, packed),
mask (its 65 legal moves, packed), game (the archive's id, or S8R12_GAMES and more) and source (which of
source_names, described in source_descriptions).
"""

import argparse
import json
import sqlite3
import zlib
from collections.abc import Callable
from pathlib import Path

import numpy as np
from board import SYMMETRIES, legal_moves, play, square
from neural_reversi import ENGINE_DIR, NeuralReversi

SOURCES = {
    "s8r14-rs1": "GGS s8r14 games (2025 on, both rated 2600+), starts with every disc in the central 4x4",
    "s8r14-rs2": "GGS s8r14 games (2025 on, both rated 2600+), starts with discs outside the central 4x4",
    "s8r12-rs1": "s8r12 random_setup(12) starts, as they are or after one Neural Reversi L16 move",
    "s8r12-rs2": "s8r12 random_setup_2(12) starts, as they are or after one Neural Reversi L16 move",
}
# the archive's: (fewest empty squares, most, positions of a set of 25,000)
BANDS = ((21, 24, 5000), (25, 31, 5000), (32, 39, 6250), (40, 47, 5000), (48, 50, 2250))
# the new starts' at 52 empty squares, and at 51
S8R12 = (750, 750)
SINCE = 1735689600  # 2025-01-01 UTC
MIN_RATING = 2600
PER_GAME = 4
S8R12_GAMES = 10**9
ENGINE_LEVEL = 16
CENTRAL_BOX = sum(1 << (r * 8 + c) for r in range(2, 6) for c in range(2, 6))
# squares the random setups leave empty: the corners and their neighbours
AVOID = frozenset(
    s for s in range(64) if all(min(x, 7 - x) <= 1 for x in (s % 8, s // 8))
)

Position = tuple[int, int]  # the discs of the player to move, and the opponent's
Picked = tuple[int, int, int, int]  # a position, its game and its source


def with_a_move(me: int, opp: int) -> Position:
    """The same board with the other player to move, if the one to move has to pass."""
    return (opp, me) if not legal_moves(me, opp) and legal_moves(opp, me) else (me, opp)


def after(me: int, opp: int, move: int) -> Position:
    me, opp = play(me, opp, move)
    return with_a_move(opp, me)


def bits(me: int, opp: int) -> np.ndarray:
    return np.array([[me >> i & 1, opp >> i & 1] for i in range(64)], np.uint8)


def canonical_key(me: int, opp: int) -> bytes:
    """What a position shares with its images under the board's symmetries, and with no other."""
    squares = bits(me, opp)
    return min(np.packbits(squares[s]).tobytes() for s in SYMMETRIES)


def shuffle(items: list, rng: np.random.Generator, end: int | None = None) -> None:
    """Shuffles `items[:end]`, as the server does."""
    for i in range(1, len(items) if end is None else end):
        j = int(rng.integers(i + 1))
        items[i], items[j] = items[j], items[i]


def random_setup(n: int, rng: np.random.Generator) -> Position:
    """The server's random_setup(n): `n` discs on squares drawn ring by ring from the center out, none
    in `AVOID`. Half are white (one more half the time with `n` odd), give or take a third. Black is to
    move with `n` even."""
    rings: list[list[int]] = [[] for _ in range(4)]
    for s in range(64):
        if s not in AVOID:
            x, y = s % 8, s // 8
            rings[(max(abs(2 * x - 7), abs(2 * y - 7)) - 1) // 2].append(s)
    order: list[int] = []
    for ring in rings:
        shuffle(ring, rng)
        order += ring
    shuffle(order, rng, n)
    whites = n // 2
    if n % 2 and rng.integers(2):
        whites += 1
    imbalance = whites // 3
    whites += int(rng.integers(2 * imbalance + 1)) - imbalance
    colors = [1] * whites + [0] * (n - whites)
    shuffle(colors, rng)
    black = sum(1 << s for s, c in zip(order[:n], colors) if c == 0)
    white = sum(1 << s for s, c in zip(order[:n], colors) if c == 1)
    return (white, black) if n % 2 else (black, white)


def random_setup_2(n: int, rng: np.random.Generator, tries: int = 5) -> Position:
    """The server's random_setup_2(n), Stéphane Nicolet's: 5 discs by `random_setup`, then `n - 5`
    random legal moves to squares not in `AVOID`. It starts again if a player has no such move, or if
    either ends with no more than `max(n // 4, 3)` discs. After `tries` failures it's `random_setup`."""
    for _ in range(tries):
        me, opp = random_setup(5, rng)
        for _ in range(n - 5):
            moves = [m for m in legal_moves(me, opp) if m not in AVOID]
            if not moves:
                break
            opp, me = play(me, opp, moves[int(rng.integers(len(moves)))])
        else:
            if min(me.bit_count(), opp.bit_count()) > max(n // 4, 3):
                return me, opp
    return random_setup(n, rng)


def archive_games(db: Path) -> list[tuple[int, int, list[tuple[int, int, int]]]]:
    """The archive's games to take positions from: (id, source, each position it reaches with its number
    of legal moves)."""
    connection = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    rows = connection.execute(
        "SELECT id, start, moves FROM games WHERE type = 's8r14' AND at >= ? "
        "AND black_rating >= ? AND white_rating >= ? AND ending = '' ORDER BY id",
        (SINCE, MIN_RATING, MIN_RATING),
    ).fetchall()
    connection.close()
    seen: set[str] = set()
    games = []
    for game, start, moves in rows:
        if start in seen:
            continue
        seen.add(start)
        black, white = (
            sum(1 << i for i, c in enumerate(start[:64]) if c == color)
            for color in "*O"
        )
        if (black | white).bit_count() != 14:
            continue
        me, opp = with_a_move(*((black, white) if start[64] == "*" else (white, black)))
        positions = []
        for name, *_ in json.loads(zlib.decompress(moves)):
            if name.lower() in ("pa", "ps", "pass"):
                continue
            legal, move = legal_moves(me, opp), square(name)
            positions.append((me, opp, len(legal)))
            if move not in legal:
                break
            me, opp = after(me, opp, move)
        source = 1 if (black | white) & ~CENTRAL_BOX else 0
        games.append((game, source, positions))
    return games


def sample_archive(
    games: list[tuple[int, int, list[tuple[int, int, int]]]],
    bands: list[tuple[int, int, int]],
    rng: np.random.Generator,
    taken: set[bytes],
) -> list[Picked]:
    """Each band's count of positions from `games`. `taken` has the keys of positions that are in the set
    already, and gets these'."""
    used = np.zeros(len(games), np.int64)
    out = []
    for low, high, count in bands:
        order = rng.permutation(len(games))
        # those that have given the fewest first, at random among equals
        order = order[np.argsort(used[order], kind="stable")]
        got = 0
        for g in order:
            if got == count:
                break
            if used[g] >= PER_GAME:
                continue
            game, source, positions = games[g]
            fits = [
                (me, opp)
                for me, opp, moves in positions
                if moves >= 2 and low <= 64 - (me | opp).bit_count() <= high
            ]
            for i in rng.permutation(len(fits)):
                key = canonical_key(*fits[i])
                if key not in taken:
                    taken.add(key)
                    out.append((*fits[i], game, source))
                    used[g] += 1
                    got += 1
                    break
        if got < count:
            raise ValueError(
                f"{low}-{high} empty squares: {got} positions, not {count}"
            )
    return out


def sample_starts(
    at52: int,
    at51: int,
    rng: np.random.Generator,
    taken: set[bytes],
    best_move: Callable[[int, int], int],
) -> list[Picked]:
    """`at52` new starts of 12 discs and `at51` positions a move after others, by the two setups in turn."""
    out: list[Picked] = []
    index = 0
    while len(out) < at52 + at51:
        source = len(out) % 2
        setup = random_setup if source == 0 else random_setup_2
        me, opp = with_a_move(*setup(12, rng))
        index += 1
        if len(legal_moves(me, opp)) < 2:
            continue
        keys = {canonical_key(me, opp)}
        if keys & taken:
            continue
        if len(out) >= at52:
            me, opp = after(me, opp, best_move(me, opp))
            keys.add(canonical_key(me, opp))
            if len(legal_moves(me, opp)) < 2 or keys & taken:
                continue
        taken |= keys
        out.append((me, opp, S8R12_GAMES + index, 2 + source))
    return out


def save(path: Path, picked: list[Picked]) -> None:
    legal = np.zeros((len(picked), 65), bool)
    for i, (me, opp, *_) in enumerate(picked):
        legal[i, legal_moves(me, opp)] = True
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        obs=np.array([np.packbits(bits(me, opp)) for me, opp, *_ in picked]),
        mask=np.packbits(legal, axis=1),
        game=np.array([game for *_, game, _ in picked], np.int64),
        source=np.array([source for *_, source in picked], np.int8),
        source_names=np.array(list(SOURCES)),
        source_descriptions=np.array(list(SOURCES.values())),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Positions from GGS's random starts.")
    parser.add_argument("--db", type=Path, required=True, help="GGS's archive")
    parser.add_argument("--count", type=int, default=25000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--engine-dir", type=Path, default=ENGINE_DIR)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    scale = args.count / 25000
    at52, at51 = (round(n * scale) for n in S8R12)
    bands = [(low, high, round(n * scale)) for low, high, n in BANDS]
    low, high, _ = bands.pop()
    rest = args.count - at52 - at51 - sum(n for *_, n in bands)
    bands.append((low, high, rest))

    rng = np.random.default_rng(args.seed)
    taken: set[bytes] = set()
    games = archive_games(args.db)
    print(f"{len(games)} games in the archive", flush=True)
    picked = sample_archive(games, bands, rng, taken)
    with NeuralReversi(ENGINE_LEVEL, args.engine_dir) as engine:

        def best_move(me: int, opp: int) -> int:
            scores = engine.analyse(me, opp).scores
            return max(scores, key=lambda move: scores[move])

        picked += sample_starts(at52, at51, rng, taken, best_move)
    # so that any range of them is a fair share of the labelling
    picked = [picked[i] for i in rng.permutation(len(picked))]
    save(args.out, picked)
    print(f"{args.out}: {len(picked)} positions")


if __name__ == "__main__":
    main()
