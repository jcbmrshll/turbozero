"""engines.py: the rules, and the engines, with their pipes scripted, and with the real ones where
they're installed."""

import sys
import threading
from pathlib import Path
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "examples" / "othello"))

from engines import (
    Board,
    Edax,
    Egaroucid,
    ExactSolver,
    NeuralReversi,
    build_digest,
    flips,
)
from game import action


def moves(line):
    return [action(line[i : i + 2]) for i in range(0, len(line), 2)]


def test_the_board_starts_with_the_standard_four_moves():
    assert sorted(Board().legal()) == sorted(moves("d3c4f5e6"))


def test_the_board_turns_discs_along_every_line():
    board = Board()
    board.play(action("f5"))
    assert board.color == "w"
    assert board.margin() == 3
    assert sorted(board.legal()) == sorted(moves("f4f6d6"))
    with pytest.raises(ValueError):
        board.play(action("a1"))


def test_the_board_does_not_wrap_around_edges():
    # h4 and a5 are neighbouring bits, but not neighbouring squares
    assert (
        flips(1 << action("c5"), 1 << action("a5") | 1 << action("b5"), action("h4"))
        == 0
    )


def test_the_board_passes_for_a_player_with_no_move():
    board = Board()
    # with b1 gone, white has no disc left to move from, and black has c3
    board.discs = [
        1 << action("a1") | 1 << action("a3"),
        1 << action("b1") | 1 << action("b3"),
    ]
    board.play(action("c1"))
    assert board.color == "b"
    assert board.legal() == [action("c3")]


class Script:
    """Stands in for a process's pipes."""

    def __init__(self, replies):
        self.sent = []
        self.replies = list(replies)
        self.stdin = self
        self.stdout = self

    def write(self, text):
        self.sent.append(text.strip())

    def flush(self):
        pass

    def readline(self):
        return self.replies.pop(0) if self.replies else ""


def opened(moves):
    board = Board()
    for name in moves:
        board.play(action(name))
    return board


def test_threads_reach_each_engine_only_once():
    for engine, flag in ((Edax, "-n"), (Egaroucid, "-threads")):
        fake: Any = engine.__new__(engine)
        fake.threads = 8
        command = fake.command_line(Path("/x"), 12)
        assert command.count(flag) == 1
        assert command[command.index(flag) + 1] == "8"


def test_neural_reversi_takes_a_board_with_setboard():
    engine: Any = NeuralReversi.__new__(NeuralReversi)
    engine.process = Script(["= \n", "\n"])
    board = opened(["f5"])
    engine.set_position(board.discs[0], board.discs[1], board.color)
    command, squares, side = engine.process.sent[0].split()
    assert (command, side) == ("setboard", "W")
    assert squares[action("f5")] == squares[action("e5")] == "X"


def test_neural_reversi_is_its_upstream_build_whatever_patch_logs_its_searches(
    tmp_path,
):
    release = tmp_path / "target" / "release"
    release.mkdir(parents=True)
    (release / "cli").write_bytes(b"patched")
    (release / "upstream.sha256").write_text("ab" * 32 + "\n")
    first = build_digest(NeuralReversi.name, tmp_path)
    (release / "cli").write_bytes(b"patched again")
    assert build_digest(NeuralReversi.name, tmp_path) == first
    (release / "upstream.sha256").write_text("cd" * 32 + "\n")
    assert build_digest(NeuralReversi.name, tmp_path) != first


def test_neural_reversi_reads_its_board():
    engine: Any = NeuralReversi.__new__(NeuralReversi)
    rows = ["= ", "   a b c d e f g h", "  +-+-+-+-+-+-+-+-+"]
    for row in range(1, 9):
        cells = {4: "| | | |O|X| | | |", 5: "| | | |X|X|X| | |"}.get(
            row, "| | | | | | | | |"
        )
        rows += [f"{row} {cells} White(O)'s turn" if row == 1 else f"{row} {cells}"]
    engine.process = Script([line + "\n" for line in rows] + ["\n"])
    black, white, color = engine.position()
    board = opened(["f5"])
    assert (black, white, color) == (board.discs[0], board.discs[1], "w")


@pytest.mark.skipif(
    not NeuralReversi.installed(NeuralReversi.default_dir()),
    reason="Neural Reversi isn't installed",
)
def test_the_real_neural_reversi_takes_a_board():
    board = opened(["f5", "d6", "c3", "d3", "c4"])
    engine = NeuralReversi(NeuralReversi.default_dir(), level=2)
    try:
        engine.set_position(board.discs[0], board.discs[1], board.color)
        assert engine.position() == (board.discs[0], board.discs[1], board.color)
        assert engine.genmove(board.color) in board.legal()
    finally:
        engine.close()


# stands in for Neural Reversi's `cli solve FILE`: notes its arguments, then reads FILE a
# position at a time and answers each with a row of its table, the score the mover's discs less
# the opponent's; a position with none of the mover's discs ends it, as a crash would
FAKE_SOLVE = """#!{python}
import sys
from pathlib import Path

Path(sys.argv[0]).with_name("calls").open("a").write(" ".join(sys.argv[1:]) + "\\n")
print("Neural Reversi (fake)", flush=True)
print("|   #   | Depth  | Score |    Time     |", flush=True)
with open(sys.argv[2]) as positions:
    for n, line in enumerate(positions, 1):
        board = line.split()[0]
        if "X" not in board:
            print("no discs", file=sys.stderr)
            sys.exit(1)
        print(f"|  {{n:4d}} |   20   |  {{board.count('X') - board.count('O'):+03d}}  |    0:00.001 |", flush=True)
"""


@pytest.fixture
def fake_solver_dir(tmp_path):
    cli = tmp_path / "target" / "release" / "cli"
    cli.parent.mkdir(parents=True)
    cli.write_text(FAKE_SOLVE.format(python=sys.executable))
    cli.chmod(0o755)
    return tmp_path


def test_one_solver_process_answers_every_solve(fake_solver_dir):
    with ExactSolver(3, fake_solver_dir) as solve:
        assert solve(0b111, 1 << 63) == 2
        assert solve(0b1, 0b1111 << 60) == -3
        assert solve(0b1, 0) == 1
    calls = (fake_solver_dir / "target" / "release" / "calls").read_text().splitlines()
    assert calls == ["solve /dev/stdin --exact --threads 3 --hash-size 1024"]


def test_solves_from_many_threads_each_get_their_own_answer(fake_solver_dir):
    got: dict[int, int] = {}
    with ExactSolver(1, fake_solver_dir) as solve:

        def solving(k: int) -> None:
            got[k] = solve((1 << (k + 1)) - 1, 1 << 63)

        threads = [threading.Thread(target=solving, args=(k,)) for k in range(20)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
    assert got == {k: k for k in range(20)}


def test_a_solver_that_dies_is_raised_with_what_it_said(fake_solver_dir):
    with ExactSolver(1, fake_solver_dir) as solve:
        assert solve(0b11, 0) == 2
        with pytest.raises(RuntimeError, match="position 2.*no discs"):
            solve(0, 0b11)
