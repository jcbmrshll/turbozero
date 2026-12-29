"""Othello engines to test against, each driven as a subprocess, over GTP (the Go Text
Protocol, which Edax and Egaroucid speak for Othello) or the engine's own protocol. One
process plays one game.

- Edax (https://github.com/okuhara/edax-reversi-AVX): build it with `setup_edax.sh`
- Egaroucid (https://github.com/Nyanyan/Egaroucid): build it with `setup_egaroucid.sh`
- Neural Reversi (https://github.com/natsutteatsuiyone/neural-reversi): build it with
  `setup_neural_reversi.sh`

Each plays at a "level" L, with its opening book off: up to level 10, it searches L moves
ahead, and solves the game exactly once 2L or fewer squares are empty.

To score every move of a position rather than play one, Edax and Neural Reversi have analysts
(`EdaxAnalyst`, `NeuralReversiAnalyst`), and Neural Reversi an exact solver (`ExactSolver`).
"""

import hashlib
import os
import re
import subprocess
import tempfile
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Self

import numpy as np
from game import PASS, action, square

CACHE_DIR = (
    Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    / "turbozero"
    / "othello"
)


DIRECTIONS = (1, -1, 8, -8, 9, -9, 7, -7)


def flips(mine: int, theirs: int, move: int) -> int:
    """The discs that `move` turns, as a bitboard (bit 0 is a1, bit 7 h1, bit 63 h8)."""
    result = 0
    for step in DIRECTIONS:
        run, at = 0, move
        while True:
            column = at % 8
            at += step
            # off the board, or wrapped around from one edge to the other
            if not 0 <= at < 64 or abs(at % 8 - column) > 1:
                run = 0
                break
            if theirs >> at & 1:
                run |= 1 << at
            else:
                if not mine >> at & 1:
                    run = 0
                break
        result |= run
    return result


def board_string(
    black: int,
    white: int,
    black_char: str = "*",
    white_char: str = "O",
    empty: str = "-",
) -> str:
    """The 64 squares a1, b1, ..., h1, a2, ..., h8 of bitboards, a character each."""
    return "".join(
        black_char if black >> i & 1 else white_char if white >> i & 1 else empty
        for i in range(64)
    )


# how a row of a printed board starts
BOARD_ROWS = tuple(f"{row} " for row in range(1, 9))


def read_board(
    text: str, black_char: str, white_char: str, black_to_move: str
) -> tuple[int, int, str]:
    """(black's discs, white's, who's to move) of a board an engine printed: rows "1 ..." to
    "8 ...", a square a token after the row's number; black to move if `black_to_move` is in
    `text`."""
    black = white = 0
    rows = [
        line.split()
        for line in text.splitlines()
        if line[:2] in BOARD_ROWS and len(line.split()) >= 9
    ]
    assert len(rows) == 8, f"no board in {text!r}"
    for row in rows:
        for column, cell in enumerate(row[1:9]):
            bit = 1 << ((int(row[0]) - 1) * 8 + column)
            black |= bit if cell == black_char else 0
            white |= bit if cell == white_char else 0
    return black, white, "b" if black_to_move in text else "w"


class Board:
    """The rules, enough to referee: the discs, who's to move, and passes."""

    def __init__(self) -> None:
        # bits for black's and white's discs (d5 and e4 are black, d4 and e5 white)
        self.discs = [1 << 28 | 1 << 35, 1 << 27 | 1 << 36]
        self.black_to_move = True

    @classmethod
    def at(cls, black: int, white: int, color: str) -> "Board":
        """A position given whole: the discs as bitboards, and who's to move, "b" or "w"."""
        board = cls()
        board.discs = [black, white]
        board.black_to_move = color == "b"
        return board

    @property
    def color(self) -> str:
        return "b" if self.black_to_move else "w"

    def legal(self) -> list[int]:
        """The moves of the player to move."""
        mine = self.discs[not self.black_to_move]
        theirs = self.discs[self.black_to_move]
        taken = mine | theirs
        return [m for m in range(64) if not taken >> m & 1 and flips(mine, theirs, m)]

    def play(self, move: int) -> None:
        """Plays a legal `move`, then passes for the next player if they have no move."""
        side = not self.black_to_move
        turned = flips(self.discs[side], self.discs[not side], move)
        if not turned:
            raise ValueError(f"illegal move {square(move)}")
        self.discs[side] |= turned | 1 << move
        self.discs[not side] &= ~turned
        self.black_to_move = not self.black_to_move
        if not self.legal():
            self.black_to_move = not self.black_to_move

    def margin(self) -> int:
        """Black's discs less white's."""
        return self.discs[0].bit_count() - self.discs[1].bit_count()


@dataclass(frozen=True)
class Analysis:
    """What an engine's search made of one move of a position.

    Attributes:
        line: the moves it expects, the move first; just the move, from an engine that
            doesn't say more
        score: the disc margin it expects at the end, for the player making the move
        depth: how many moves ahead it searched
        bound: 0 if `score` is exact; -1 if the move is worth at most `score`, +1 at least
            (a search stops on a move once it knows the move is no better than another)
    """

    line: list[int]
    score: int
    depth: int
    bound: int = 0


# under CACHE_DIR, where the setup scripts build the engines; a new build goes in a new
# directory, since a rating belongs to a build
ENGINE_BUILDS = "engines-2026-10"


@cache
def _file_sha256(path: Path, size: int, modified: int) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def file_sha256(path: Path) -> str:
    """A file's hash, worked out once a process unless the file changes."""
    stat = path.stat()
    return _file_sha256(path, stat.st_size, stat.st_mtime_ns)


class GTPEngine:
    """An engine process. Subclasses say how to start it and how to read its board."""

    name = ""

    def __init__(
        self,
        engine_dir: Path,
        level: int,
        args: Sequence[str] = (),
        threads: int = 1,
    ):
        self.threads = threads
        self.process = subprocess.Popen(
            [*self.command_line(engine_dir, level), *args],
            cwd=self.working_dir(engine_dir),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
        )
        self.command("boardsize 8")
        self.command("clear_board")

    @classmethod
    def default_dir(cls) -> Path:
        return CACHE_DIR / ENGINE_BUILDS / cls.name

    @classmethod
    def installed(cls, engine_dir: Path) -> bool:
        raise NotImplementedError

    def command_line(self, engine_dir: Path, level: int) -> list[str]:
        raise NotImplementedError

    def working_dir(self, engine_dir: Path) -> Path:
        return engine_dir

    def command(self, command: str) -> str:
        """Sends a command and returns the response (without its leading "= ")."""
        assert self.process.stdin is not None and self.process.stdout is not None
        self.process.stdin.write(command + "\n")
        self.process.stdin.flush()
        # a response is one or more lines, the first starting "=" (or "?" for an error),
        # then a blank line
        lines = []
        while True:
            line = self.process.stdout.readline()
            if line == "":
                raise RuntimeError(f"{self.name} exited after {command!r}")
            if not lines and not line.startswith(("=", "?")):
                continue
            if line.strip():
                lines.append(line.rstrip())
            elif lines:
                break
        if lines[0].startswith("?"):
            raise RuntimeError(f"{self.name} rejected {command!r}: {lines[0]}")
        return "\n".join([lines[0].lstrip("=").strip(), *lines[1:]])

    def play(self, color: str, move: int) -> None:
        """Tells the engine about a move by `color` ("b" or "w")."""
        # both engines pass by themselves: a command for one color passes for the other
        # if it has no move, and an explicit pass would then be one too many
        if move != PASS:
            self.command(f"play {color} {square(move)}")

    def set_position(self, black: int, white: int, color: str) -> None:
        """Starts the game from a position given whole, one moves can't reach (see `Board.at`)."""
        raise NotImplementedError(f"{self.name}'s GTP can't take a board")

    def genmove(self, color: str) -> int:
        """The engine's move for `color`, which it also plays."""
        return action(self.command(f"genmove {color}"))

    def discs(self) -> tuple[int, int]:
        """(black, white) discs on the engine's board."""
        raise NotImplementedError

    def close(self) -> None:
        self.process.kill()
        self.process.wait()


# a move in Edax's logs: a square, "f5" or "F5" (the case is the color), or a pass, "pa"
EDAX_MOVE = r"[a-hA-H][1-8]|[pP][aA]"


class Edax(GTPEngine):
    name = "edax"

    @classmethod
    def installed(cls, engine_dir: Path) -> bool:
        return (engine_dir / "bin" / "edax").exists()

    def command_line(self, engine_dir: Path, level: int) -> list[str]:
        # It finds its weights in data/eval.dat, under its working directory
        return [str(engine_dir / "bin" / "edax"), "-gtp", "-q", "-l", str(level),
                "-n", str(self.threads), "-book-usage", "off"]  # fmt: skip

    def discs(self) -> tuple[int, int]:
        counts = {}
        for line in self.command("showboard").splitlines():
            if "discs =" in line:
                counts[line.split(":")[0].split()[-1]] = int(
                    line.split("discs =")[1].split()[0]
                )
        return counts["*"], counts["O"]

    def set_position(self, black: int, white: int, color: str) -> None:
        # its GTP has no command to set a board, but loads a game from a file, a GGF one
        # starting from its board, BO (no GM, which it reads only in lower case)
        side = "*" if color == "b" else "O"
        with tempfile.TemporaryDirectory(prefix="edax-") as directory:
            path = Path(directory) / "start.ggf"
            path.write_text(f"(;BO[8 {board_string(black, white)} {side}];)\n")
            self.command(f"loadsgf {path}")

    def position(self) -> tuple[int, int, str]:
        """(black's discs, white's, who's to move) on its board, read from `showboard`."""
        return read_board(self.command("showboard"), "*", "O", "* to move")


class EdaxAnalyst:
    """An Edax process at a level that scores every legal move of a position it's given,
    each with the line it expects after it, over the NBoard protocol, whose `hint` searches
    each move with a full window. NBoard's reply cuts each line to 4 moves, so Edax also logs
    each search, line and all, to a file."""

    def __init__(self, engine_dir: Path, level: int):
        self.log_dir = tempfile.TemporaryDirectory(prefix="edax-")
        path = Path(self.log_dir.name) / "nboard.log"
        # there to be read from the start, before Edax opens it to write
        path.touch()
        self.log = open(path)  # noqa: SIM115 - read all its life, closed by close()
        # at verbosity 1 it logs each search's result, its line as long as fits the width
        command = [str(engine_dir / "bin" / "edax"), "-nboard", "-verbose", "1",
                   "-width", "250", "-ui-log-file", str(path), "-l", str(level),
                   "-n", "1", "-book-usage", "off"]  # fmt: skip
        # its errors, on stderr, come in line with its replies
        self.process = subprocess.Popen(
            command,
            cwd=engine_dir,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        self.pings = 0
        self.send("nboard 1")

    def send(self, command: str) -> None:
        assert self.process.stdin is not None
        self.process.stdin.write(command + "\n")
        self.process.stdin.flush()

    def sync(self, after: str) -> list[str]:
        """Waits for Edax to have handled everything sent so far, and returns what it wrote
        meanwhile; an error it reported (a position it couldn't read, say) is raised."""
        assert self.process.stdout is not None
        self.pings += 1
        self.send(f"ping {self.pings}")
        lines = []
        while (
            line := self.process.stdout.readline().rstrip("\n")
        ) != f"pong {self.pings}":
            if line == "" and self.process.poll() is not None:
                raise RuntimeError(f"edax exited after {after!r}")
            if line.startswith("Error"):
                raise RuntimeError(f"edax rejected {after!r}: {line}")
            lines.append(line)
        return lines

    def analyse(self, board: np.ndarray, color: str) -> list[Analysis]:
        """Each legal move of the position, best first.

        Args:
            board: (64) the squares, a1, b1, ..., h8: 0 empty, 1 black, 2 white
            color: who's to move, "b" or "w", with a legal move
        """
        cells = "".join("-*O"[c] for c in board)
        side = "*" if color == "b" else "O"
        self.send(f"game (;GM[Othello]PC[NBoard]SZ[8]BO[8 {cells} {side}];)")
        self.send("hint 64")
        # a reply per move, "search <line> <score> 0 <depth>", best first
        replies = [
            line.split() for line in self.sync("hint") if line.startswith("search")
        ]
        # and a log line per move, in the same order, ending in the move's line, "D6 c3
        # D3 c4 F4 c5", after the depth, score, time, nodes and speed
        logged = [
            line for line in self.log.read().splitlines() if line.startswith("edax>")
        ]
        assert len(logged) == len(replies), (
            f"{len(replies)} moves but {len(logged)} logged"
        )
        return [
            Analysis(
                [action(t) for t in re.findall(rf"(?<!\S)(?:{EDAX_MOVE})(?!\S)", log)],
                int(score),
                int(depth),
            )
            for (_, _, score, _, depth), log in zip(replies, logged)
        ]

    def close(self) -> None:
        self.process.kill()
        self.process.wait()
        self.log.close()
        self.log_dir.cleanup()


class Egaroucid(GTPEngine):
    name = "egaroucid"

    @classmethod
    def installed(cls, engine_dir: Path) -> bool:
        return (engine_dir / "bin" / "Egaroucid_for_Console.out").exists()

    def command_line(self, engine_dir: Path, level: int) -> list[str]:
        return [str(engine_dir / "bin" / "Egaroucid_for_Console.out"), "-gtp",
                "-quiet", "-nobook", "-level", str(level),
                "-threads", str(self.threads)]  # fmt: skip

    def working_dir(self, engine_dir: Path) -> Path:
        # it finds its weights in resources/, under its working directory
        return engine_dir / "bin"

    def discs(self) -> tuple[int, int]:
        # its final_score counts for the side to move, not black; count the board
        # instead, where X is black and O is white
        rows = [
            line.split()[1:9]
            for line in self.command("showboard").splitlines()
            if line.split() and line.split()[0].isdigit()
        ]
        cells = [c for row in rows for c in row]
        assert len(cells) == 64, "unexpected showboard output"
        return cells.count("X"), cells.count("O")


class NeuralReversi(GTPEngine):
    """Neural Reversi (https://github.com/natsutteatsuiyone/neural-reversi), an engine that
    searches like Edax with a neural network's evaluation, built with
    `setup_neural_reversi.sh`, over GTP. Its levels are its own (up to 30): up to 10, L moves
    ahead and exact from 2L empties, as Edax's, but with ProbCut at 86% in the middle game.
    It has no opening book."""

    name = "neural-reversi"

    @classmethod
    def default_dir(cls) -> Path:
        return CACHE_DIR / "engines-2026-11" / cls.name

    @classmethod
    def installed(cls, engine_dir: Path) -> bool:
        return (engine_dir / "target" / "release" / "cli").exists()

    def command_line(self, engine_dir: Path, level: int) -> list[str]:
        return [str(engine_dir / "target" / "release" / "cli"), "gtp",
                "--level", str(level), "--threads", str(self.threads)]  # fmt: skip

    def set_position(self, black: int, white: int, color: str) -> None:
        side = "B" if color == "b" else "W"
        self.command(f"setboard {board_string(black, white, 'X', 'O', '-')} {side}")

    def position(self) -> tuple[int, int, str]:
        """(black's discs, white's, who's to move) on its board, read from `showboard`: rows
        "4 | | |.|O|X| | | |", "." a legal move."""
        text = self.command("showboard")
        black = white = 0
        for line in text.splitlines():
            if line[:2] in BOARD_ROWS and "|" in line:
                row = int(line[0]) - 1
                for column, cell in enumerate(line.split("|")[1:9]):
                    black |= (cell == "X") << (row * 8 + column)
                    white |= (cell == "O") << (row * 8 + column)
        return black, white, "b" if "Black(X)'s turn" in text else "w"

    def discs(self) -> tuple[int, int]:
        black, white, _ = self.position()
        return black.bit_count(), white.bit_count()


# a row of `cli solve`'s table, "|     2 |   15   |  +00  |    0:00.002 | ...": the position's
# number, from 1, and its exact score for the player to move
_SOLVE_ROW = re.compile(r"\|\s*(\d+)\s*\|\s*\d+\s*\|\s*([+-]\d+)\s*\|")


class ExactSolver:
    """Neural Reversi's exact solver (`cli solve --exact`, the fastest public endgame solver),
    called as solve(the mover's discs, the opponent's): the position's final margin for the
    player to move, with perfect play by both.

    One process answers every solve, reading positions from its stdin a line at a time: its
    start-up (loading its networks) takes about 0.75 s, against 5-30 ms for a solve from 20
    empties. It clears its hash table before each position, so each is solved as if alone.
    Solves from several threads take turns: each one uses all `threads`."""

    def __init__(
        self, threads: int, engine_dir: Path | None = None, hash_mb: int = 1024
    ):
        engine_dir = engine_dir or NeuralReversi.default_dir()
        # what it says on stderr, for an error; kept as long as it runs
        self.errors = tempfile.TemporaryFile("w+")  # noqa: SIM115
        self.process = subprocess.Popen(
            [str(engine_dir / "target" / "release" / "cli"), "solve", "/dev/stdin",
             "--exact", "--threads", str(threads), "--hash-size", str(hash_mb)],
            cwd=engine_dir, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=self.errors, text=True, bufsize=1,
        )  # fmt: skip
        self.solved = 0
        self.lock = threading.Lock()

    def __call__(self, me: int, opp: int) -> int:
        process = self.process
        assert process.stdin is not None and process.stdout is not None
        with self.lock:
            process.stdin.write(f"{board_string(me, opp, 'X', 'O', '-')} X\n")
            process.stdin.flush()
            self.solved += 1
            output = []
            while line := process.stdout.readline():
                output.append(line)
                row = _SOLVE_ROW.match(line)
                if row is not None and int(row[1]) == self.solved:
                    return int(row[2])
        self.errors.seek(0)
        raise RuntimeError(
            f"cli solve ended without solving position {self.solved}: "
            f"{''.join(output)[-500:]}{self.errors.read()[-500:]}"
        )

    def close(self) -> None:
        if self.process.stdin is not None:
            self.process.stdin.close()
        try:
            self.process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
        if self.process.stdout is not None:
            self.process.stdout.close()
        self.errors.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


# `cli solve --all-moves`: a position's header, "Position #3  Depth: 26@73%" (no "@" for a
# search without ProbCut), and a row per legal move, "|  -08  | h6 H7 a7 B2 ...", best first
_ALL_MOVES_HEADER = re.compile(r"Position #(\d+)\s+Depth:\s*(\d+)(@\d+%)?")
_ALL_MOVES_ROW = re.compile(r"\|\s*([+-]?\d+)\s*\|\s*([a-hA-H][1-8])")


@dataclass(frozen=True)
class MoveScores:
    """Neural Reversi's scores of every legal move of a position (see `NeuralReversiAnalyst`).

    Attributes:
        scores: each legal move's final disc margin for the player making it, by action
        depth: how many moves ahead it searched
        exact: whether that search was exact, the whole rest of the game without ProbCut
    """

    scores: dict[int, int]
    depth: int
    exact: bool


class NeuralReversiAnalyst:
    """Neural Reversi scoring every legal move of positions (`cli solve --all-moves`), one
    process reading them a line at a time, one search thread. At a level it searches as it
    plays at that level: at 26, exactly (every move to the end of the game) up to 30
    empty squares, and 26 moves ahead with ProbCut beyond. With `end_depth` (a build with
    neural_reversi_end_depth.patch), exactly only up to that many empty squares, and `level`
    moves ahead beyond: at 24, no position costs much more than another. It clears its hash
    table before each position, so a position's scores don't depend on the ones before it.

    Called as analyse(the mover's discs, the opponent's), a position with a legal move."""

    def __init__(
        self,
        level: int,
        engine_dir: Path | None = None,
        hash_mb: int = 512,
        end_depth: int | None = None,
    ):
        engine_dir = engine_dir or NeuralReversi.default_dir()
        self.errors = tempfile.TemporaryFile("w+")  # noqa: SIM115
        depth = [] if end_depth is None else ["--end-depth", str(end_depth)]
        self.process = subprocess.Popen(
            [str(engine_dir / "target" / "release" / "cli"), "solve", "/dev/stdin",
             "--all-moves", "--level", str(level), *depth, "--threads", "1",
             "--hash-size", str(hash_mb)],
            cwd=engine_dir, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=self.errors, text=True, bufsize=1,
        )  # fmt: skip
        self.analysed = 0

    def analyse(self, me: int, opp: int) -> MoveScores:
        process = self.process
        assert process.stdin is not None and process.stdout is not None
        process.stdin.write(f"{board_string(me, opp, 'X', 'O', '-')} X\n")
        process.stdin.flush()
        self.analysed += 1
        header = None
        scores: dict[int, int] = {}
        output = []
        # the position's header, its rows, then a line "Time: ..." ends it
        while line := process.stdout.readline():
            output.append(line)
            if header is None:
                found = _ALL_MOVES_HEADER.match(line)
                if found is not None and int(found[1]) == self.analysed:
                    header = found
            elif line.startswith("Time:"):
                depth = int(header[2])
                empties = 64 - (me | opp).bit_count()
                return MoveScores(scores, depth, header[3] is None and depth >= empties)
            elif (row := _ALL_MOVES_ROW.match(line)) is not None:
                scores[action(row[2])] = int(row[1])
        self.errors.seek(0)
        raise RuntimeError(
            f"cli solve ended without position {self.analysed}: "
            f"{''.join(output)[-500:]}{self.errors.read()[-500:]}"
        )

    def close(self) -> None:
        if self.process.stdin is not None:
            self.process.stdin.close()
        try:
            self.process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
        if self.process.stdout is not None:
            self.process.stdout.close()
        self.errors.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


ENGINES: dict[str, type[GTPEngine]] = {
    e.name: e for e in (Edax, Egaroucid, NeuralReversi)
}


def default_dir(name: str) -> Path:
    """Where `name`'s setup script builds it."""
    return ENGINES[name].default_dir()


# the files each engine plays with, from its build's directory: what a host needs of it to play,
# and what its build's digest is of (`build_digest`)
RUNTIME: dict[str, tuple[str, ...]] = {
    Edax.name: ("bin", "data"),
    Egaroucid.name: ("bin",),
    # its weights are in the binary; upstream.sha256 is what the binary is (see `build_digest`)
    NeuralReversi.name: ("target/release/cli", "target/release/upstream.sha256"),
}


def runtime_files(name: str, engine_dir: Path | None = None) -> list[Path]:
    """Every file `name` plays with, in its build `engine_dir` (by default its setup script's)."""
    root = engine_dir if engine_dir is not None else default_dir(name)
    files = []
    for part in RUNTIME[name]:
        path = root / part
        if not path.exists():
            raise FileNotFoundError(f"{path}: build {name} first (see engines.py)")
        files += (
            [path]
            if path.is_file()
            else sorted(p for p in path.rglob("*") if p.is_file())
        )
    return files


# files whose identity is another's content: Neural Reversi's binary is its upstream build's,
# whose sha256 its setup script keeps before patching it to log its searches, which doesn't change
# how it plays (setup_neural_reversi.sh)
IDENTITY_FILES: dict[str, dict[str, str]] = {
    NeuralReversi.name: {"target/release/cli": "target/release/upstream.sha256"},
}


def build_digest(name: str, engine_dir: Path | None = None) -> str:
    """What `name`'s build is, by what's in the files it plays with: a rebuild that changes
    any of them is another build (but see `IDENTITY_FILES`)."""
    root = engine_dir if engine_dir is not None else default_dir(name)
    standing_in = IDENTITY_FILES.get(name, {})
    digest = hashlib.sha256()
    for path in runtime_files(name, root):
        part = str(path.relative_to(root))
        if part in standing_in.values():
            continue
        sha = (
            (root / standing_in[part]).read_text().strip()
            if part in standing_in
            else file_sha256(path)
        )
        digest.update(f"{part}\0{sha}\n".encode())
    return digest.hexdigest()[:16]


def available_cpus() -> int:
    """The cores this process may run on (and the engine processes it starts, which inherit
    them, e.g. from `taskset`), or all of them where that can't be told."""
    if hasattr(os, "sched_getaffinity"):
        return len(os.sched_getaffinity(0))
    return os.cpu_count() or 1
