"""games/connect_four/solved.py, with a script or a short search in the solver's place."""

from collections.abc import Sequence

import numpy as np
import pytest
import solved
from solved import FULL, Solver


class OneMove:
    """Knows only the wins it can take at once, and scores all else 0."""

    def analyse(self, positions: Sequence[str]) -> np.ndarray:
        return np.stack([self.scores(position) for position in positions])

    def scores(self, position: str) -> np.ndarray:
        heights, mine = [0] * 7, set()
        for ply, c in enumerate(int(c) - 1 for c in position):
            if (len(position) - ply) % 2 == 0:
                mine.add((c, heights[c]))
            heights[c] += 1
        row = np.zeros(7, np.int16)
        for c, r in enumerate(heights):
            if r == 6:
                row[c] = FULL
            elif any(
                self.run(mine, c, r, *d) for d in ((1, 0), (0, 1), (1, 1), (1, -1))
            ):
                row[c] = (43 - len(position)) // 2
        return row

    @staticmethod
    def run(mine: set, c: int, r: int, dc: int, dr: int) -> bool:
        line = "".join(
            "01"[(c + i * dc, r + i * dr) in mine or i == 0] for i in range(-3, 4)
        )
        return "1111" in line


def fake_solver(directory, body: str):
    (directory / "7x6.book").write_text("")
    program = directory / "c4solver"
    program.write_text("#!/bin/sh\n" + body)
    program.chmod(0o755)
    return directory


def test_the_solver_is_asked_each_position_once(tmp_path):
    body = f"""while IFS= read -r line; do
        echo "asked $line" >>{tmp_path}/log
        n=${{#line}}
        echo "$line $n $n $n $n $n $n -1000"
    done"""
    solver = Solver(fake_solver(tmp_path, body), workers=2)
    scores = solver.analyse(["", "12", "", "345"])
    assert scores.tolist() == [[n] * 6 + [FULL] for n in (0, 2, 0, 3)]
    assert solver.analyse(["12"]).tolist() == [[2] * 6 + [FULL]]
    solver.close()
    asked = sorted((tmp_path / "log").read_text().splitlines())
    assert asked == ["asked ", "asked 12", "asked 345"]


def test_a_solver_that_is_missing_or_stops(tmp_path):
    with pytest.raises(FileNotFoundError, match="setup_solver"):
        Solver(tmp_path)
    solver = Solver(fake_solver(tmp_path, "read -r line"), workers=1)
    with pytest.raises(RuntimeError, match="stopped on position '1'"):
        solver.analyse(["1"])
    solver.close()


def test_mirror_images_and_move_orders_count_once():
    assert solved.canonical("1234") == solved.canonical("7654")
    assert solved.canonical("1234") == solved.canonical("3214")
    assert solved.canonical("1234") != solved.canonical("2134")


def test_positions_are_distinct_and_have_a_choice(monkeypatch):
    monkeypatch.setattr(solved, "GAMES", 16)
    solver = OneMove()
    positions = solved.sample(solver, [0.5, 1.0], 200, seed=0)
    assert len({solved.canonical(p) for p, _ in positions}) == 400
    for position, scores in positions:
        assert (scores != FULL).sum() >= 2
        assert scores.tolist() == solver.scores(position).tolist()
        # no game had ended before
        assert not any(
            solved.wins_now(solver.scores(position[:n])[int(position[n]) - 1], n)
            for n in range(len(position))
        )
    again = solved.sample(solver, [0.5, 1.0], 200, seed=0)
    assert [p for p, _ in again] == [p for p, _ in positions]
    assert solved.text([("", np.array([1, -2, 0, 0, 0, 0, FULL]))]).endswith(
        "column x. A third each from games with 10%, 30% and 100% of moves at random.\n"
        "- 1 -2 0 0 0 0 x\n"
    )


def test_a_source_that_runs_dry(monkeypatch):
    class AlwaysTheFirst(OneMove):
        def scores(self, position: str) -> np.ndarray:
            row = super().scores(position)
            return np.where(row == FULL, FULL, -np.arange(7))

    monkeypatch.setattr(solved, "GAMES", 4)
    with pytest.raises(ValueError, match="0% random moves: only .* positions"):
        solved.sample(AlwaysTheFirst(), [0.0], 1000, seed=0)
