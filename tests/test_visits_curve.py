"""games/othello/visits_curve.py, with a script in the training program's place."""

import json
import stat
import sys
from pathlib import Path

import numpy as np
import pytest
import visits_curve
from board import legal_moves

# plays a position's first or last legal move at 1 visit, by the weights' first letter, and its best at 2 and 4
FAKE = """#!{python}
import sys
import numpy as np
mode, chosen, out, weights, visits, temperature = sys.argv[1:]
assert (mode, visits, temperature) == ("curve", "4", "1.5")
scores = np.fromfile(chosen, "u1").reshape(-1, 80)[:, 16:].view("i1")
first = open(weights).read(1) == "f"
moves = [[np.flatnonzero(s != -128)[0 if first else -1], s.argmax(), s.argmax()] for s in scores]
np.array(moves, "u1").tofile(out)
open(weights + ".times", "a").write("x")
"""


def test_positions_are_midgame_ones_in_which_a_side_can_move() -> None:
    boards = (visits_curve.HERE / "visits_curve_positions.txt").read_text().split()
    pairs = [(int(a, 16), int(b, 16)) for a, b in zip(boards[::2], boards[1::2])]
    assert len(set(pairs)) == 1000
    for me, opp in pairs:
        assert not me & opp and legal_moves(me, opp)
        assert 30 <= 64 - (me | opp).bit_count() <= 52


def engine_set(folder: Path) -> tuple[Path, Path]:
    entries = np.zeros(3, visits_curve.POSITION)
    entries["me"], entries["opp"] = [1, 2, 3], [16, 32, 64]
    entries["scores"] = visits_curve.ILLEGAL
    for i, scores in enumerate(([4, 10, -2], [0, 6, 6], [-8, -8, -20])):
        entries["scores"][i, [3, 20, 40]] = scores
    entries.tofile(folder / "set.bin")
    (folder / "boards.txt").write_text(f"{3:016x} {64:016x}\n{1:016x} {16:016x}\n")
    return folder / "set.bin", folder / "boards.txt"


def test_curve(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    scored, boards = engine_set(tmp_path)
    program = tmp_path / "program"
    program.write_text(FAKE.format(python=sys.executable))
    program.chmod(program.stat().st_mode | stat.S_IXUSR)
    for run, text in (("a", "first"), ("b", "last"), ("c", "first")):
        (tmp_path / run / "weights").mkdir(parents=True)
        (tmp_path / run / "weights/000001.weights").write_text("neither")
        (tmp_path / run / "weights/000002.weights").write_text(text)
    out = tmp_path / "out"
    networks = [f"plain={tmp_path}/a,{tmp_path}/b", f"<new>={tmp_path}/c@{program}"]
    options = ["--visits", "4", "--engine-set", scored, "--positions", boards]
    options += ["--program", program, "--out", out]
    monkeypatch.setattr(sys, "argv", ["visits_curve.py", *networks, *map(str, options)])
    for _ in range(2):
        visits_curve.main()

    found = json.loads((out / "curve.json").read_text())
    # the first moves lose 0 and 6 discs, the last ones 12 and 12
    assert found["runs"] == {"plain": [[3, 0, 0], [12, 0, 0]], "<new>": [[3, 0, 0]]}
    assert found["lost"]["plain"] == [7.5, 0, 0]
    # the differences are -6 and -3
    assert found["difference"]["<new>"]["mean"] == [-4.5, 0, 0]
    assert found["difference"]["<new>"]["range"] == [2.94, 0, 0]
    assert (found["visits"], found["positions"]) == ([1, 2, 4], 2)
    page = (out / "curve.html").read_text()
    assert "/*DATA*/" not in page and json.dumps(found) in page
    assert "(-4.500 ±2.940)" in capsys.readouterr().out
    times = tmp_path / "a/weights/000002.weights.times"
    assert times.read_text() == "x", "measured again though nothing had changed"

    options[1] = "4"
    (tmp_path / "a/weights/000002.weights").write_text("last again")
    visits_curve.main()
    assert times.read_text() == "xx"
    assert json.loads((out / "curve.json").read_text())["lost"]["plain"] == [12, 0, 0]


def test_a_position_without_scores_is_an_error(tmp_path: Path) -> None:
    scored, boards = engine_set(tmp_path)
    boards.write_text(boards.read_text() + f"{5:016x} {8:016x}\n")
    with pytest.raises(SystemExit, match="1 of the 3 positions"):
        visits_curve.positions(scored, boards)


def test_an_illegal_move_is_an_error(tmp_path: Path) -> None:
    entries = visits_curve.positions(*engine_set(tmp_path))
    with pytest.raises(ValueError):
        visits_curve.discs_lost(entries, np.array([[3], [4]]))
