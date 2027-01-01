"""games/othello/opening_filter.h against flipsight_eval/reachability.py, which it repeats."""

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from flipsight_eval import reachability

ROOT = Path(__file__).parents[1]
SOURCE = "games/othello/tests/opening_filter_test.cu"
SET = Path.home() / ".cache/turbozero/othello/engine-sets/flipsight-val-2k.meta.npz"
CLASSES = ["in_dist", "soft_ood", "hard_ood"]  # OpeningClass


@pytest.fixture(scope="module")
def program(tmp_path_factory):
    if not shutil.which("g++"):
        pytest.skip("no g++")
    to = tmp_path_factory.mktemp("opening_filter") / "program"
    build = f". ./toolchain.sh && compile {SOURCE} {to} cpu -O1"
    subprocess.run(
        ["bash", "-c", build],
        cwd=ROOT,
        env={"CPU": "1", "PATH": "/usr/bin:/bin"},
        check=True,
    )
    return to


def assert_same_classes(program, boards):
    lines = "".join(f"{me} {opp}\n" for me, opp in boards)
    out = subprocess.run(
        [program, "classify"], input=lines, capture_output=True, text=True, check=True
    )
    found = [CLASSES[int(line)] for line in out.stdout.split()]
    assert found == [reachability.classify_opening(*board).category for board in boards]
    return found


def test_random_openings(program):
    rng = np.random.default_rng(1792)
    boards = [reachability.sample_flipsight_opening(rng) for _ in range(2000)]
    assert set(assert_same_classes(program, boards)) == set(CLASSES)


def test_boards_that_are_no_opening(program):
    """Random discs, not always 12, with moves or without; and two discs on one square."""
    rng = np.random.default_rng(5)
    box = np.array([s for s in range(64) if reachability.CENTRAL_BOX >> s & 1])
    boards = [(reachability.CENTRAL_BOX, reachability.CENTRE)]
    for _ in range(2000):
        squares = rng.permutation(box if rng.random() < 0.7 else 64)
        n = int(rng.choice([11, 12, 12, 12, 13]))
        mine = int(rng.integers(2, n - 1))
        me, opp = (
            sum(1 << int(s) for s in part) for part in (squares[:mine], squares[mine:n])
        )
        boards.append((me, opp))
    assert_same_classes(program, boards)


@pytest.mark.skipif(not SET.is_file(), reason=f"no {SET.name} here")
def test_the_validation_set(program):
    with np.load(SET) as meta:
        boards = list(zip(meta["opening_me"].tolist(), meta["opening_opp"].tolist()))
        in_dist, hard = meta["is_in_dist"], meta["is_hard_ood"]
    assert len(boards) == 2000
    assert assert_same_classes(program, boards) == [
        "in_dist" if i else "hard_ood" if h else "soft_ood"
        for i, h in zip(in_dist, hard)
    ]
