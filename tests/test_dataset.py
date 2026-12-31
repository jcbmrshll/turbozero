"""games/othello/dataset.py, on a small file that the generator made: six games of run #1780's network.

build/generate --weights r1780-e1105.weights --dir tests/data --files 0 --file-games 6 --play-batch 64 --games 128 --opening-share 0
"""

import re
import shutil
from pathlib import Path

import numpy as np
import pytest
from board import legal_moves, play
from dataset import COLUMNS, DEEP_MOVE, MOVE, PASS, Games, check, describe
from test_othello_positions import random_positions

FILE = Path(__file__).parent / "data/000000.games"


def test_the_file_is_right():
    file = Games(FILE)
    check(file)
    assert list(file.game_ids) == list(range(6))
    text = describe([file], 20_000_000)
    assert all(name in text for name in COLUMNS)


@pytest.mark.parametrize("name", COLUMNS)
def test_a_wrong_number_is_noticed(tmp_path, name):
    """One in the middle of any column, but for moves' values: where the search's is proven, late in a game, it
    needn't be their average."""
    path = Path(shutil.copy(FILE, tmp_path))
    file = Games(path)
    bytes_, column = bytearray(path.read_bytes()), file[name]
    row = 0 if name in ("q", "early_q") else len(column) // 2
    at = offset_of(path, name) + row * column[0].nbytes
    value = column.reshape(len(column), -1)[row, :1].copy()
    if column.dtype.kind == "f":
        value[:] = np.nan_to_num(value) + 30
    else:
        value ^= value.dtype.type(1)
    bytes_[at : at + value.nbytes] = value.tobytes()
    path.write_bytes(bytes_)
    with pytest.raises(ValueError, match=re.escape(str(path))):
        check(Games(path))


def offset_of(path: Path, name: str) -> int:
    """Where a column's numbers begin, by the head alone."""
    head = path.read_bytes().split(b"\n\n")
    at = -(-(len(head[0]) + len(head[1]) + 4) // 64) * 64
    for line in head[1].decode().splitlines():
        column, kind, count, width = line.split()
        if column == name:
            return at
        at += -(-int(count) * int(width) * int(kind[1]) // 64) * 64
    raise KeyError(name)


def test_a_file_that_is_cut_off(tmp_path):
    path = tmp_path / "000000.games"
    path.write_bytes(FILE.read_bytes()[:-64])
    with pytest.raises(ValueError, match="cut short"):
        Games(path)
    path.write_bytes(FILE.read_bytes() + bytes(64))
    with pytest.raises(ValueError, match="longer"):
        Games(path)


def test_the_rules_are_those_of_board():
    """The reader's rules, for many boards at once, against the plain ones."""
    from dataset import legal_moves as all_legal
    from dataset import play as all_play

    boards = np.array([p for seed in range(5) for p in random_positions(seed)], "u8")
    legal = all_legal(boards[:, 0], boards[:, 1])
    for (me, opp), found in zip(boards.tolist(), legal.tolist()):
        assert [m for m in range(64) if found >> m & 1] == legal_moves(me, opp)
        for move in legal_moves(me, opp):
            after = all_play(*np.array([[me], [opp], [move]], "u8"))
            mine, theirs = play(me, opp, move)
            assert (int(after[0][0]), int(after[1][0])) == (theirs, mine)


def test_dense_columns():
    file = Games(FILE)
    for name in (n for n, (_, per, _) in COLUMNS.items() if per in (MOVE, DEEP_MOVE)):
        deep = COLUMNS[name][1] == DEEP_MOVE
        count = len(file.deep) if deep else len(file.game)
        rows = np.random.default_rng(0).permutation(count)[: count // 2]
        dense, positions = file.dense(name, rows), file.deep[rows] if deep else rows
        counts = np.append(file.deep_move_at if deep else file.move_at, len(file[name]))
        for row, at, given in zip(rows, positions, dense):
            legal = int(file["legal"][at])
            actions = [a for a in range(64) if legal >> a & 1] or [PASS]
            np.testing.assert_array_equal(
                given[actions], file[name][counts[row] : counts[row + 1]]
            )
            assert not np.delete(given, actions).any()
