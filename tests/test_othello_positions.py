"""The programs in games/othello that make engine-labelled positions, with a script in the engine's place."""

import json
import random
import sqlite3
import struct
import subprocess
import sys
import zlib
from hashlib import blake2b
from pathlib import Path

import ggs_set
import label_positions
import numpy as np
import pytest
from board import SYMMETRIES, flips, legal_moves, play, square
from neural_reversi import MoveScores, NeuralReversi

ENGINE_SET = Path(__file__).parent.parent / "games/othello/engine_set.py"
START = (1 << 28 | 1 << 35, 1 << 27 | 1 << 36)  # black's discs, to move, and white's
# scores a move by its square, less 30, and says it searched up to 26 moves ahead, pruning if that many are left
FAKE = """#!{python}
import sys
sys.path.insert(0, {games!r})
from board import legal_moves
print("Neural Reversi (fake)", *sys.argv[1:], file=sys.stderr, flush=True)
for number, line in enumerate(open(sys.argv[2]), 1):
    me, opp = (sum(1 << i for i in range(64) if line[i] == c) for c in "XO")
    empty = line[:64].count("-")
    if empty == 1:
        sys.exit("no more")
    print(f"Position #{{number}}  Depth: {{min(empty, 26)}}{{'@73%' * (empty >= 26)}}")
    print("| Score | Principal variation |")
    for move in legal_moves(me, opp):
        print(f"|  {{move - 30:+03d}}  | {{'abcdefgh'[move % 8]}}{{move // 8 + 1}} A1 b2")
    print("Time: 0:00.002", flush=True)
"""


@pytest.fixture
def engine_dir(tmp_path):
    program = tmp_path / "engine/target/release/cli"
    program.parent.mkdir(parents=True)
    games = str(ENGINE_SET.parent)
    program.write_text(FAKE.format(python=sys.executable, games=games))
    program.chmod(0o755)
    return tmp_path / "engine"


def random_positions(seed: int) -> list[tuple[int, int]]:
    """Those of one random game, but for the last."""
    rng, position, positions = random.Random(seed), START, []
    while moves := legal_moves(*position):
        positions.append(position)
        position = ggs_set.after(*position, rng.choice(moves))
    return positions


def some_positions(path: Path, count: int) -> dict[str, np.ndarray]:
    """A file of positions with two moves or more."""
    choices = [
        (*p, game, game % 2)
        for game in range(4)
        for p in random_positions(game)
        if len(legal_moves(*p)) > 1
    ]
    ggs_set.save(path, random.Random(0).sample(choices, count))
    with np.load(path) as file:
        return dict(file)


def image(board: int, symmetry: np.ndarray) -> int:
    return sum(1 << i for i, s in enumerate(symmetry) if board >> int(s) & 1)


def test_the_rules():
    assert sorted(legal_moves(*START)) == [square(s) for s in ("d3", "c4", "f5", "e6")]
    assert play(*START, square("D3")) == (START[0] | 1 << 19 | 1 << 27, 1 << 36)
    with pytest.raises(ValueError, match="illegal move 0"):
        play(*START, 0)
    ends = 0
    for me, opp in (p for seed in range(8) for p in random_positions(seed)):
        moves = legal_moves(me, opp)
        empty = [m for m in range(64) if not (me | opp) >> m & 1]
        assert moves == [m for m in empty if flips(me, opp, m)]
        ends += any(m % 8 in (0, 7) for m in moves)
        for s in SYMMETRIES:
            turned = legal_moves(image(me, s), image(opp, s))
            assert turned == sorted(int(np.flatnonzero(s == m)[0]) for m in moves)
    assert ends > 100
    assert len({tuple(s) for s in SYMMETRIES}) == 8


def test_a_player_without_a_move_passes():
    # a1 against b1 and c1: only the first can move, to d1
    assert ggs_set.with_a_move(0b110, 0b1) == (0b1, 0b110)
    assert ggs_set.with_a_move(0b1, 0b110) == (0b1, 0b110)
    assert ggs_set.with_a_move(0b1, 0b1000) == (0b1, 0b1000)


def test_a_position_shares_its_key_with_its_images_and_no_other():
    me, opp = random_positions(0)[9]
    key = ggs_set.canonical_key(me, opp)
    for s in SYMMETRIES:
        assert ggs_set.canonical_key(image(me, s), image(opp, s)) == key
    assert ggs_set.canonical_key(opp, me) != key


@pytest.mark.parametrize("n", [5, 12, 14])
def test_random_setup_drops_its_discs_near_the_center(n):
    rng = np.random.default_rng(0)
    for _ in range(100):
        me, opp = ggs_set.random_setup(n, rng)
        assert (me | opp).bit_count() == n and not me & opp
        assert not any((me | opp) >> s & 1 for s in ggs_set.AVOID)
        assert all((me | opp) >> s & 1 for s in (27, 28, 35, 36))
        assert abs(opp.bit_count() - n / 2) <= (n // 2 + 1) // 3 + 1


def test_random_setup_2_plays_moves_to_a_balanced_position():
    rng = np.random.default_rng(1)
    boxed = 0
    for _ in range(200):
        me, opp = ggs_set.random_setup_2(12, rng)
        assert (me | opp).bit_count() == 12 and not me & opp
        assert not any((me | opp) >> s & 1 for s in ggs_set.AVOID)
        assert min(me.bit_count(), opp.bit_count()) > 3
        boxed += not (me | opp) & ~ggs_set.CENTRAL_BOX
    assert boxed < 40  # `random_setup` never leaves the box
    assert len(ggs_set.AVOID) == 16


def archive(path: Path, games: int) -> None:
    """Random games from random starts, and some that aren't to be used."""
    db = sqlite3.connect(path)
    db.execute(
        "CREATE TABLE games (id, at, type, start, moves, black_rating, white_rating, ending)"
    )
    rng, picks = np.random.default_rng(0), random.Random(0)
    for game in range(games):
        first = me, opp = ggs_set.with_a_move(*ggs_set.random_setup(14, rng))
        moves = []
        while legal := legal_moves(me, opp):
            move = picks.choice(legal)
            moves.append(["abcdefgh"[move % 8] + str(move // 8 + 1), 0.5, 1])
            passes = not legal_moves(*play(me, opp, move)[::-1])
            me, opp = ggs_set.after(me, opp, move)
            if passes and legal_moves(me, opp):
                moves.append(["pass"])
        # black to move in every other game
        marks = "*O" if game % 2 else "O*"
        cells = "".join(
            marks[0] if first[0] >> i & 1 else marks[1] if first[1] >> i & 1 else "-"
            for i in range(64)
        )
        blob = zlib.compress(json.dumps(moves).encode())
        row = [game, ggs_set.SINCE, "s8r14", cells + marks[0], blob, 2700, 2600, ""]
        db.execute("INSERT INTO games VALUES (?, ?, ?, ?, ?, ?, ?, ?)", row)
        # with the same start, and before it by id: one that isn't to be used would take its place
        others = {1: ggs_set.SINCE - 1, 2: "8", 5: 2599, 6: 2599, 7: "timeout"}
        for column, value in others.items():
            other = [-100 * column - game, *row[1:]]
            other[column] = value
            db.execute("INSERT INTO games VALUES (?, ?, ?, ?, ?, ?, ?, ?)", other)
        again = [1000 + game, *row[1:]]
        db.execute("INSERT INTO games VALUES (?, ?, ?, ?, ?, ?, ?, ?)", again)
    db.commit()
    db.close()


def test_sampling(tmp_path, engine_dir, monkeypatch):
    archive(tmp_path / "ggs.sqlite", 26)
    out = tmp_path / "positions.npz"
    args = [
        "",
        "--db",
        str(tmp_path / "ggs.sqlite"),
        "--count",
        "100",
        "--out",
        str(out),
    ]
    monkeypatch.setattr(sys, "argv", [*args, "--engine-dir", str(engine_dir)])
    ggs_set.main()

    with np.load(out) as file:
        positions = dict(file)
    planes = np.unpackbits(positions["obs"], axis=1).reshape(-1, 64, 2)
    empty = 64 - planes.sum((1, 2))
    counts = [((empty >= a) & (empty <= b)).sum() for a, b, _ in ggs_set.BANDS]
    assert counts == [20, 20, 25, 20, 9]
    assert (empty == 52).sum() == 3 and (empty == 51).sum() == 3
    legal = np.unpackbits(positions["mask"], axis=1)[:, :65]
    keys = set()
    for discs, moves in zip(planes, legal):
        me, opp = (sum(1 << int(i) for i in np.flatnonzero(p)) for p in discs.T)
        assert np.flatnonzero(moves).tolist() == legal_moves(me, opp)
        assert moves.sum() >= 2
        keys.add(ggs_set.canonical_key(me, opp))
    assert len(keys) == 100
    old = positions["game"] < 1000
    assert positions["game"].min() >= 0
    assert (old == (empty <= 50)).all()
    assert (positions["game"][~old] > ggs_set.S8R12_GAMES).all()
    assert np.unique(positions["game"], return_counts=True)[1].max() <= 4
    assert (positions["source"][old] == 0).all()  # the archive's starts here are boxed
    assert sorted(positions["source"][~old]) == [2, 2, 2, 3, 3, 3]


def test_a_position_without_a_choice_is_not_sampled():
    me, opp = START
    args = [(60, 60, 1)], np.random.default_rng(0)
    picked = ggs_set.sample_archive([(7, 1, [(me, opp, 2)])], *args, set())
    assert picked == [(me, opp, 7, 1)]
    with pytest.raises(ValueError, match="60-60 empty squares: 0 positions, not 1"):
        ggs_set.sample_archive([(7, 1, [(me, opp, 1)])], *args, set())


def test_the_engine(engine_dir):
    with NeuralReversi(26, engine_dir, end_depth=24) as engine:
        found = engine.analyse(*START)
        assert found == MoveScores({19: -11, 26: -4, 37: 7, 44: 14}, 26, exact=False)
        late = next(p for p in random_positions(1) if (p[0] | p[1]).bit_count() == 40)
        found = engine.analyse(*late)
        assert found.exact and found.depth == 24
        assert list(found.scores) == legal_moves(*late)
        with pytest.raises(RuntimeError, match=r"position 3: .*--end-depth 24"):
            engine.analyse(2**63 - 1, 0)
    with pytest.raises(FileNotFoundError, match="setup_neural_reversi"):
        NeuralReversi(26, engine_dir / "elsewhere")


def test_labels_become_the_training_programs_file(tmp_path, engine_dir, monkeypatch):
    path = tmp_path / "positions.npz"
    positions = some_positions(path, 30)
    parts = [tmp_path / "labels/0.npz", tmp_path / "labels/1.npz"]
    for part, bounds in zip(parts, (["--last", "12"], ["--first", "12"])):
        where = ["--engine-dir", str(engine_dir), "--out", str(part)]
        args = ["", "label", str(path), "--workers", "3", *bounds, *where]
        monkeypatch.setattr(sys, "argv", args)
        label_positions.main()
    out = tmp_path / "set.npz"
    args = ["", "assemble", str(path), *map(str, parts), "--out", str(out)]
    monkeypatch.setattr(sys, "argv", args)
    label_positions.main()

    with np.load(out) as file:
        labelled = dict(file)
    for name, values in positions.items():
        np.testing.assert_array_equal(labelled[name], values)
    legal = np.unpackbits(positions["mask"], axis=1)[:, :65].astype(bool)
    scores = np.where(legal, np.arange(65) - 30, label_positions.ILLEGAL)
    np.testing.assert_array_equal(labelled["scores"], scores)
    np.testing.assert_array_equal(labelled["exact"], labelled["empties"] < 26)
    np.testing.assert_array_equal(labelled["depth"], labelled["empties"].clip(max=26))
    assert labelled["labeller_names"].tolist() == ["neural-reversi level 26"]

    subprocess.run([sys.executable, ENGINE_SET, out], check=True, capture_output=True)
    row = np.dtype([("me", "<u8"), ("opp", "<u8"), ("scores", "i1", 64)])
    written = np.fromfile(out.with_suffix(".bin"), row)
    assert len(written) == 30
    # each position is turned by the symmetry a hash of its discs picks: undo that
    turned = {}
    for obs, moves in zip(positions["obs"], scores):
        me, opp = (
            sum(1 << int(i) for i in np.flatnonzero(p))
            for p in np.unpackbits(obs).reshape(64, 2).T
        )
        s = SYMMETRIES[blake2b(obs.tobytes(), digest_size=1).digest()[0] % 8]
        key = image(me, s), image(opp, s)
        turned[key] = [m if m != label_positions.ILLEGAL else -128 for m in moves[s]]
    for me, opp, moves in written:
        assert turned[int(me), int(opp)] == moves.tolist()


def test_start_file(tmp_path):
    out, positions = tmp_path / "starts.npz", random_positions(1)[8:20]
    me, opp = np.array(positions, np.uint64).T
    np.savez(out, me=me, opp=opp, ply=np.zeros(12, np.uint8))
    script = ENGINE_SET.parent / "start_file.py"
    subprocess.run([sys.executable, script, out], check=True)
    data = out.with_suffix(".bin").read_bytes()
    assert list(struct.iter_unpack("<QQ", data)) == positions


def test_every_position_needs_labels_once(tmp_path):
    positions = some_positions(tmp_path / "positions.npz", 3)
    parts = []
    for i, index in enumerate(([0, 1], [2], [1, 2])):
        parts.append(tmp_path / f"{i}.npz")
        scores = np.zeros((len(index), 65), np.int16)
        zeros = np.zeros(len(index), np.int8)
        np.savez(parts[-1], index=index, scores=scores, depth=zeros, exact=zeros)
    assert len(label_positions.assemble(positions, parts[:2], "a")["scores"]) == 3
    with pytest.raises(ValueError, match="1 positions have no labels, and 0"):
        label_positions.assemble(positions, parts[:1], "a")
    with pytest.raises(ValueError, match="0 positions have no labels, and 1"):
        label_positions.assemble(positions, [parts[0], parts[2]], "a")
