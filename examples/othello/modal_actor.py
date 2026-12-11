"""A self-play actor on a Modal CPU container: donnager's self-play library playing Othello on all
its cores, fed weights from the run's weights volume and writing games to its shards volume (see
`core/distributed/CONTRACT.md` and `core.distributed.actor.ActorWorker`).

The image is small: Ubuntu, g++ and make for donnager's library (built at the given commit for
x86-64-v4 and v3), NumPy and zstandard; no JAX, no CUDA. A container on a CPU that doesn't meet
`cpu_req` (`hardware.fits`) returns `modal_hosts.WRONG_CPU` and its model before touching a
volume, so the caller can spawn another in its place, as `ModalHosts.reroll` does.

The orchestrator (`modal_dist.py`) deploys this app and spawns `actor` (with
`.with_options(cpu=..., memory=...)` for other sizes). When this module is imported, donnager's
source comes from the local checkout `TZ_DONNAGER_DIR` if set, else from GitHub at
`TZ_DONNAGER_COMMIT`. By hand:

    TZ_DONNAGER_DIR=~/repos/donnager uv run modal run examples/othello/modal_actor.py --run-id <run>
"""

import os
import uuid
from pathlib import Path
from typing import Any

import modal
import numpy as np
from modal_hosts import WRONG_CPU

APP_NAME = "tz-selfplay-actor"
DONNAGER_REPO = "https://github.com/jcbmrshll/donnager"
DONNAGER_COMMIT = os.environ.get("TZ_DONNAGER_COMMIT", "main")
# a local donnager checkout to build instead of the commit from GitHub
DONNAGER_LOCAL = os.environ.get("TZ_DONNAGER_DIR") or None
DONNAGER_DIR = "/opt/donnager"
# what `make LEVEL=<level> selfplay` builds, best first: v4 where the CPU has AVX-512
LEVELS = ("v4", "v3")
LIBRARY = "libdonnager_selfplay.so"

WEIGHTS_VOLUME = "tz-al-weights"
SHARDS_VOLUME = "tz-al-shards"
WEIGHTS_MOUNT = "/vol/weights"
SHARDS_MOUNT = "/vol/shards"

# a container's size unless the caller's `with_options` says otherwise
CPUS = 16
MEMORY_GIB = 8
HOURS = 24

HERE = Path(__file__).resolve().parent
XOT_PATH = HERE / "xot-openings.txt"
# where the image keeps this module and its files (Modal's place for the function's module)
IN_IMAGE = Path("/root")


def image(
    donnager_commit: str = DONNAGER_COMMIT, donnager_dir: str | None = DONNAGER_LOCAL
) -> modal.Image:
    """Ubuntu 24.04 with donnager's self-play library built at `donnager_commit`, or from the
    local checkout `donnager_dir` as it is (unpushed changes too, no GitHub login: the repo is
    private), and the pure Python the actor needs: `core.distributed`, `core.evals.hardware`,
    this module and `modal_hosts` (for `WRONG_CPU`), and the XOT openings (as text: `xot.py`
    needs JAX)."""
    repo = HERE.parents[1]
    builds = " && ".join(f"make LEVEL={level} selfplay" for level in LEVELS)
    img = (
        modal.Image.from_registry("ubuntu:24.04", add_python="3.12")
        .apt_install("g++", "git", "make")
        .pip_install("numpy", "zstandard")
    )
    if donnager_dir:
        img = img.add_local_dir(
            Path(donnager_dir).expanduser(),
            DONNAGER_DIR,
            copy=True,
            ignore=["build", "weights", ".git"],
        ).run_commands(f"cd {DONNAGER_DIR} && {builds}")
    else:
        img = img.run_commands(
            f"git clone {DONNAGER_REPO} {DONNAGER_DIR}"
            f" && cd {DONNAGER_DIR} && git checkout {donnager_commit} && {builds}"
        )
    for module in (
        "core/__init__",
        "core/evals/__init__",
        "core/evals/hardware",
        "core/distributed/__init__",
        "core/distributed/contract",
        "core/distributed/transport",
        "core/distributed/actor",
    ):
        img = img.add_local_file(repo / f"{module}.py", str(IN_IMAGE / f"{module}.py"))
    # (this module itself Modal adds, as the function's)
    for name in ("modal_hosts.py", XOT_PATH.name):
        img = img.add_local_file(HERE / name, str(IN_IMAGE / name))
    return img


def library_path(root: str | Path = DONNAGER_DIR) -> Path:
    """The best build of donnager's self-play library this CPU runs: v4 (AVX-512) if it can."""
    from core.evals.hardware import _cpuinfo

    flags = _cpuinfo()[1]
    v4 = {"avx512f", "avx512bw", "avx512vl", "avx512dq", "avx512cd"} <= flags
    for level in LEVELS if v4 else LEVELS[1:]:
        path = Path(root) / "build" / level / LIBRARY
        if path.exists():
            return path
    raise FileNotFoundError(f"no {LIBRARY} for this CPU under {root}/build")


# --- XOT openings as bitboards (NumPy and Python ints: the image has no JAX) ---

_FULL = (1 << 64) - 1
_NOT_A = 0xFEFEFEFEFEFEFEFE  # every square but column a's
_NOT_H = 0x7F7F7F7F7F7F7F7F  # every square but column h's
# (shift, the squares a step that way may land on): squares are r*8 + c, a1 = 0
_DIRECTIONS = (
    (1, _NOT_A),
    (-1, _NOT_H),
    (8, _FULL),
    (-8, _FULL),
    (9, _NOT_A),
    (-9, _NOT_H),
    (7, _NOT_H),
    (-7, _NOT_A),
)
# the standard start, Black to move: Black on d5 and e4, White on d4 and e5
_BLACK = (1 << 35) | (1 << 28)
_WHITE = (1 << 27) | (1 << 36)


def _step(x: int, shift: int, mask: int) -> int:
    return ((x << shift) if shift > 0 else (x >> -shift)) & mask


def flips(me: int, opp: int, square: int) -> int:
    """The opponent discs a move on `square` turns (0 if it isn't a legal move)."""
    if (me | opp) >> square & 1:
        return 0
    out = 0
    for shift, mask in _DIRECTIONS:
        line, x = 0, _step(1 << square, shift, mask)
        while x & opp:
            line |= x
            x = _step(x, shift, mask)
        if x & me:
            out |= line
    return out


def play(moves: list[int]) -> tuple[int, int, int]:
    """The position after `moves` (squares) from the standard start, as (the player to move's
    discs, the opponent's, moves played), passing for a player with no move."""
    me, opp = _BLACK, _WHITE
    for square in moves:
        if not any(flips(me, opp, sq) for sq in range(64)):
            me, opp = opp, me
        turned = flips(me, opp, square)
        if not turned:
            raise ValueError(f"illegal move {square} in {moves}")
        me, opp = opp & ~turned, me | turned | (1 << square)
    return me, opp, len(moves)


def xot_openings(path: str | Path = XOT_PATH) -> Any:
    """`xot.load_xot`'s openings, played out, as `core.distributed.actor.Openings`."""
    from core.distributed.actor import Openings

    positions = []
    for line in Path(path).read_text().split():
        squares = [
            (int(line[i + 1]) - 1) * 8 + "abcdefgh".index(line[i])
            for i in range(0, len(line), 2)
        ]
        positions.append(play(squares))
    me, opp, ply = zip(*positions, strict=True)
    return Openings(
        np.array(me, dtype=np.uint64),
        np.array(opp, dtype=np.uint64),
        np.array(ply, dtype=np.uint8),
    )


# --- the Modal function ---

app = modal.App(APP_NAME)
weights_vol = modal.Volume.from_name(WEIGHTS_VOLUME, create_if_missing=True, version=2)
shards_vol = modal.Volume.from_name(SHARDS_VOLUME, create_if_missing=True, version=2)


@app.function(
    image=image() if modal.is_local() else None,
    cpu=float(CPUS),
    memory=MEMORY_GIB * 1024,
    volumes={WEIGHTS_MOUNT: weights_vol, SHARDS_MOUNT: shards_vol},
    timeout=HOURS * 3600,
    # a container a call: one on the wrong CPU mustn't take the call made in its place
    retries=0,
    single_use_containers=True,
    scaledown_window=2,
)
def actor(
    run_id: str,
    cpu_req: str | None = "avx512-vnni",
    threads: int | None = None,
    worker_id: str | None = None,
    max_seconds: float | None = None,
    poll_seconds: float = 15.0,
    flush_seconds: float = 12.0,
    seed: int | None = None,
) -> Any:
    """Plays self-play games for `run_id` until its control says stop (or `max_seconds`); returns
    what it did (`ActorResult`'s fields), or `WRONG_CPU` and this CPU's model on a CPU that
    doesn't meet `cpu_req`, before anything else."""
    from core.evals.hardware import cpu_id, fits

    task = os.environ.get("MODAL_TASK_ID", "")
    if cpu_req and not fits(cpu_req):
        return f"{WRONG_CPU}{cpu_id()} in {task or 'a container'}"
    from dataclasses import asdict

    from core.distributed.actor import ActorSettings, ActorWorker, CtypesSelfplayEngine
    from core.distributed.contract import SearchConfig
    from core.distributed.transport import ModalVolumeTransport

    lib = library_path()
    openings = xot_openings()
    worker_id = worker_id or task or uuid.uuid4().hex[:12]
    seed = seed if seed is not None else uuid.uuid4().int & ((1 << 63) - 1)
    transport = ModalVolumeTransport(
        run_id, WEIGHTS_MOUNT, SHARDS_MOUNT, weights_vol, shards_vol
    )

    def make_engine(search: SearchConfig) -> CtypesSelfplayEngine:
        return CtypesSelfplayEngine(lib, search, openings, seed=seed)

    settings = ActorSettings(
        worker_id=worker_id,
        threads=threads or CPUS,
        poll_seconds=poll_seconds,
        flush_seconds=flush_seconds,
        max_seconds=max_seconds,
        tmp_dir="/tmp/tz-actor",
    )
    print(f"{worker_id}: {lib.parent.name} build on {cpu_id()}", flush=True)
    result = ActorWorker(transport, make_engine, settings).run()
    return {"worker_id": worker_id, "library": lib.parent.name, **asdict(result)}


@app.local_entrypoint()
def main(
    run_id: str,
    cpu_req: str = "avx512-vnni",
    max_seconds: float = 0.0,
    rerolls: int = 20,
) -> None:
    """Runs one actor for `run_id`, on another container each time one lands on the wrong CPU."""
    for _ in range(rerolls + 1):
        said = actor.remote(run_id, cpu_req or None, max_seconds=max_seconds or None)
        print(said, flush=True)
        if not (isinstance(said, str) and said.startswith(WRONG_CPU)):
            return
