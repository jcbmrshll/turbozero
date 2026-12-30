"""Neural Reversi (https://github.com/natsutteatsuiyone/neural-reversi), the engine that scores
positions here. setup_neural_reversi.sh builds it."""

import os
import re
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Self

from board import square

CACHE = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
ENGINE_DIR = CACHE / "turbozero/othello/engines-2026-11/neural-reversi"
# a position's header, "Position #3  Depth: 26@73%" (no "@" for a search that prunes nothing), and
# a row per legal move, "|  -08  | h6 H7 a7 B2 ...", best first
HEADER = re.compile(r"Position #(\d+)\s+Depth:\s*(\d+)(@\d+%)?")
ROW = re.compile(r"\|\s*([+-]?\d+)\s*\|\s*([a-hA-H][1-8])")


@dataclass(frozen=True)
class MoveScores:
    """Attributes:
    scores: each legal move's final disc margin, for the player making it
    depth: how many moves ahead it searched
    exact: whether that was the whole rest of the game, with nothing pruned
    """

    scores: dict[int, int]
    depth: int
    exact: bool


class NeuralReversi:
    """One process, with one thread, that scores every legal move of a position at a time. At level 26
    it searches 26 moves ahead, and exactly up to 30 empty squares. With `end_depth`, exactly only up to
    that many. It clears its hash table before each position, so none depends on those before it."""

    def __init__(
        self,
        level: int,
        engine_dir: Path = ENGINE_DIR,
        end_depth: int | None = None,
        hash_mb: int = 512,
    ):
        program = engine_dir / "target/release/cli"
        if not program.exists():
            raise FileNotFoundError(f"no {program}: run setup_neural_reversi.sh")
        self.errors = tempfile.TemporaryFile("w+")  # noqa: SIM115 - closed by close()
        depth = [] if end_depth is None else ["--end-depth", str(end_depth)]
        self.process = subprocess.Popen(
            [str(program), "solve", "/dev/stdin", "--all-moves", "--level", str(level),
             *depth, "--threads", "1", "--hash-size", str(hash_mb)],
            cwd=engine_dir, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=self.errors, text=True, bufsize=1,
        )  # fmt: skip
        self.analysed = 0

    def analyse(self, me: int, opp: int) -> MoveScores:
        """`me` is the discs of the player to move, who has a move."""
        process = self.process
        assert process.stdin is not None and process.stdout is not None
        cells = (
            "X" if me >> i & 1 else "O" if opp >> i & 1 else "-" for i in range(64)
        )
        output = []
        self.analysed += 1
        try:
            process.stdin.write("".join(cells) + " X\n")
            process.stdin.flush()
        except BrokenPipeError:
            pass  # what it wrote before it ended says why
        header = None
        scores: dict[int, int] = {}
        # the position's header, its rows, then a line "Time: ..." ends it
        while line := process.stdout.readline():
            output.append(line)
            if header is None:
                found = HEADER.match(line)
                if found is not None and int(found[1]) == self.analysed:
                    header = found
            elif line.startswith("Time:"):
                depth, empty = int(header[2]), 64 - (me | opp).bit_count()
                return MoveScores(scores, depth, header[3] is None and depth >= empty)
            elif (row := ROW.match(line)) is not None:
                scores[square(row[2])] = int(row[1])
        self.errors.seek(0)
        raise RuntimeError(
            f"Neural Reversi ended without position {self.analysed}: "
            f"{''.join(output)[-500:]}{self.errors.read()[-500:]}"
        )

    def close(self) -> None:
        assert self.process.stdin is not None and self.process.stdout is not None
        try:
            self.process.stdin.close()
        except BrokenPipeError:
            pass
        try:
            self.process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
        self.process.stdout.close()
        self.errors.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
