"""A self-play actor on a Modal CPU container: donnager's self-play library playing Othello on all
its cores, fed weights from the run's weights volume and writing games to its shards volume (see
`core/distributed/CONTRACT.md` and `core.distributed.actor.ActorWorker`).

The image is small: Ubuntu, a pinned Rust toolchain, and donnager's library built for x86-64-v4
(AVX-512 with VNNI) and v3 (AVX2), with NumPy and zstandard; no JAX, no CUDA. A container on a
CPU that doesn't meet `cpu_req` (`hardware.fits`) returns `{"wrong_cpu": <its model>, ...}`
before touching a volume, so the caller can spawn another in its place.

The orchestrator (`modal_dist.py`) deploys this app and spawns `actor` (with
`.with_options(cpu=..., memory=...)` for other sizes). donnager's source is a commit of a local
checkout as `git archive` gives it (`modal_dist.donnager_source`), so a commit builds the same
image every time, uncommitted edits and build outputs stay out, and the private repository needs
no login. The image takes it from the directory `TZ_DONNAGER_SOURCE` names when this module is
imported.
"""

import os
import time
import uuid
from pathlib import Path
from typing import Any

import modal
import numpy as np

APP_NAME = "tz-selfplay-actor"
DONNAGER_DIR = "/opt/donnager"
# the Rust donnager is built and tested with
RUST_TOOLCHAIN = "1.96.1"
# what `make LEVEL=<level> selfplay` builds, best first: v4 needs AVX-512 with VNNI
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


def image(source: str | Path, targets: tuple[str, ...] = ("selfplay",)) -> modal.Image:
    """Ubuntu 24.04 with Rust `RUST_TOOLCHAIN` and donnager's `targets` (its self-play library;
    `selfplay-bench` too for a benchmark) built from `source` (see `modal_dist.donnager_source`; read when
    the image is built) at each of `LEVELS`, and the pure Python the actor needs:
    `core.distributed`, `core.evals.hardware`, this module, and the XOT openings (as text:
    `xot.py` needs JAX)."""
    repo = HERE.parents[1]
    builds = " && ".join(f"make LEVEL={level} {' '.join(targets)}" for level in LEVELS)
    img = (
        modal.Image.from_registry("ubuntu:24.04", add_python="3.12")
        .apt_install("curl", "g++", "make")
        .run_commands(
            "curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal "
            f"--default-toolchain {RUST_TOOLCHAIN}"
        )
        .pip_install("numpy", "zstandard")
        .add_local_dir(source, DONNAGER_DIR, copy=True)
        .run_commands(f"cd {DONNAGER_DIR} && {builds}")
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
    return img.add_local_file(XOT_PATH, str(IN_IMAGE / XOT_PATH.name))


def build_level(flags: set[str]) -> tuple[str, ...]:
    """The library builds a CPU with these `/proc/cpuinfo` flags runs, best first: v4 is
    compiled for AVX-512 with VNNI, and dies on an AVX-512 CPU without it."""
    from core.evals.hardware import AVX512_VNNI_FLAGS

    return LEVELS if AVX512_VNNI_FLAGS <= flags else LEVELS[1:]


def library_path(root: str | Path = DONNAGER_DIR) -> Path:
    """The best build of donnager's self-play library this CPU runs."""
    from core.evals.hardware import _cpuinfo

    for level in build_level(_cpuinfo()[1]):
        path = Path(root) / "build" / level / LIBRARY
        if path.exists():
            return path
    raise FileNotFoundError(f"no {LIBRARY} for this CPU under {root}/build")


def container_started() -> float:
    """When this container's process started, in seconds since the epoch: Modal bills a
    container from about then, image loading included."""
    ticks = int(Path("/proc/self/stat").read_text().rsplit(")", 1)[1].split()[19])
    uptime = float(Path("/proc/uptime").read_text().split()[0])
    return time.time() - uptime + ticks / os.sysconf("SC_CLK_TCK")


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


# --- GGS s8r12 openings as bitboards (pure Python + NumPy, no JAX) ---

_CORNERS = (0, 7, 56, 63)
_AVOID = frozenset(
    s
    for s in range(64)
    if any(abs(s % 8 - c % 8) <= 1 and abs(s // 8 - c // 8) <= 1 for c in _CORNERS)
)
_RINGS: tuple[tuple[int, ...], ...] = tuple(
    tuple(
        s
        for s in range(64)
        if s not in _AVOID
        and (max(abs(2 * (s % 8) - 7), abs(2 * (s // 8) - 7)) - 1) // 2 == r
    )
    for r in range(4)
)
_PLAYABLE_SQUARES: tuple[int, ...] = tuple(s for s in range(64) if s not in _AVOID)
S8R12_POOL_SIZE = 20_000


def _shuffle(
    items: list[int], rng: np.random.Generator, end: int | None = None
) -> None:
    """GGS `shuffle_with_rand` (Fisher-Yates matching `examples/othello/ggs.py`)."""
    end = len(items) if end is None else end
    for i in range(1, end):
        j = int(rng.integers(i + 1))
        items[i], items[j] = items[j], items[i]


def _ggs_random_setup(n: int, rng: np.random.Generator) -> tuple[int, int, int]:
    """GGS `random_setup(n)` -> (black, white, side_to_move 0=black/1=white)."""
    n = max(n, 4)
    order: list[int] = []
    for ring in _RINGS:
        r = list(ring)
        _shuffle(r, rng)
        order.extend(r)
    n = min(n, len(order))
    _shuffle(order, rng, n)
    whites = n // 2
    if n % 2 and int(rng.integers(2)):
        whites += 1
    imbalance = whites // 3
    whites += int(rng.integers(2 * imbalance + 1)) - imbalance
    colors = [1] * whites + [0] * (n - whites)
    _shuffle(colors, rng)
    black = 0
    white = 0
    for sq, c in zip(order[:n], colors, strict=True):
        if c == 0:
            black |= 1 << sq
        else:
            white |= 1 << sq
    return black, white, n % 2


def _ggs_random_setup_2(
    n: int, rng: np.random.Generator, tries: int = 5
) -> tuple[int, int, int]:
    """GGS `random_setup_2(n)` (Nicolet) -> (black, white, side_to_move 0=black/1=white)."""
    least = max(n // 4, 3)
    for _ in range(tries):
        black, white, side = _ggs_random_setup(5, rng)
        discs = [black, white]
        ok = True
        for _ in range(n - 5):
            me, opp = discs[side], discs[1 - side]
            occupied = me | opp
            moves = [
                (sq, turned)
                for sq in _PLAYABLE_SQUARES
                if not ((occupied >> sq) & 1) and (turned := flips(me, opp, sq)) != 0
            ]
            if not moves:
                ok = False
                break
            sq, turned = moves[int(rng.integers(len(moves)))]
            discs[side] = me | (1 << sq) | turned
            discs[1 - side] = opp & ~turned
            side = 1 - side
        if ok and min(discs[0].bit_count(), discs[1].bit_count()) > least:
            return discs[0], discs[1], side
    return _ggs_random_setup(n, rng)


def _has_any_legal(me: int, opp: int) -> bool:
    occupied = me | opp
    for sq in range(64):
        if not ((occupied >> sq) & 1) and flips(me, opp, sq):
            return True
    return False


def s8r12_openings(count: int = S8R12_POOL_SIZE, seed: int = 0) -> Any:
    """`count` fresh GGS `s8r12` openings (50% `random_setup(12)` + 50% `random_setup_2(12)`),
    each guaranteed playable for `me`, as `core.distributed.actor.Openings`."""
    from core.distributed.actor import Openings

    rng = np.random.default_rng(seed)
    me_arr = np.empty(count, dtype=np.uint64)
    opp_arr = np.empty(count, dtype=np.uint64)
    ply_arr = np.empty(count, dtype=np.uint8)
    for i in range(count):
        while True:
            if int(rng.integers(2)):
                black, white, side = _ggs_random_setup_2(12, rng)
            else:
                black, white, side = _ggs_random_setup(12, rng)
            me, opp = (white, black) if side else (black, white)
            ply = 8
            if _has_any_legal(me, opp):
                break
            if _has_any_legal(opp, me):
                me, opp, ply = opp, me, 9
                break
        me_arr[i] = me
        opp_arr[i] = opp
        ply_arr[i] = ply
    return Openings(me_arr, opp_arr, ply_arr)


def build_openings(search: Any, seed: int, xot_path: str | Path = XOT_PATH) -> Any:
    """Actor opening pool for `search`: XOT by default, seeded `s8r12` pool when
    `search.s8r12_starts > 0` (mixed proportionally with XOT if `< 1`)."""
    from core.distributed.actor import Openings

    s8r12_frac = float(getattr(search, "s8r12_starts", 0.0))
    if s8r12_frac <= 0.0:
        return xot_openings(xot_path)
    if s8r12_frac >= 1.0:
        return s8r12_openings(S8R12_POOL_SIZE, seed=seed)
    xot = xot_openings(xot_path)
    n_s8r12 = max(1, round(len(xot.me) * s8r12_frac / (1.0 - s8r12_frac)))
    ggs = s8r12_openings(n_s8r12, seed=seed)
    return Openings(
        np.concatenate([xot.me, ggs.me]),
        np.concatenate([xot.opp, ggs.opp]),
        np.concatenate([xot.ply, ggs.ply]),
    )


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
    image=image(os.environ.get("TZ_DONNAGER_SOURCE", "TZ_DONNAGER_SOURCE unset"))
    if modal.is_local()
    else None,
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
    """Plays self-play games for `run_id` until its control says stop (or `max_seconds`);
    returns what it did (`ActorResult`'s fields, with when its container started and
    ended, which a poll may see minutes later), or `{"wrong_cpu": <this CPU's model>, ...}`
    on a CPU that doesn't meet `cpu_req`, before anything else. Its shards and heartbeat go
    under `worker_id` suffixed with Modal's task id, so a container Modal restarts on the same
    call (after a preemption) never writes over its predecessor's shards."""
    from core.evals.hardware import cpu_id, fits

    task = os.environ.get("MODAL_TASK_ID") or uuid.uuid4().hex[:12]
    started = container_started()
    if cpu_req and not fits(cpu_req):
        return {
            "wrong_cpu": cpu_id(),
            "task": task,
            "container_started": started,
            "ended": time.time(),
        }
    from dataclasses import asdict

    from core.distributed.actor import ActorSettings, ActorWorker, CtypesSelfplayEngine
    from core.distributed.contract import SearchConfig
    from core.distributed.transport import ModalVolumeTransport

    lib = library_path()
    worker_id = f"{worker_id}-{task}" if worker_id else task
    seed = seed if seed is not None else uuid.uuid4().int & ((1 << 63) - 1)
    transport = ModalVolumeTransport(
        run_id, WEIGHTS_MOUNT, SHARDS_MOUNT, weights_vol, shards_vol
    )

    def make_engine(search: SearchConfig) -> CtypesSelfplayEngine:
        t0 = time.monotonic()
        openings = build_openings(search, seed=seed)
        if search.s8r12_starts > 0:
            print(
                f"{worker_id}: built {len(openings.me)} openings "
                f"(s8r12_starts={search.s8r12_starts:g}) in {time.monotonic() - t0:.2f}s",
                flush=True,
            )
        return CtypesSelfplayEngine(lib, search, openings, seed=seed)

    settings = ActorSettings(
        worker_id=worker_id,
        threads=threads or 2 * CPUS,
        poll_seconds=poll_seconds,
        flush_seconds=flush_seconds,
        max_seconds=max_seconds,
        tmp_dir="/tmp/tz-actor",
        container_started=started,
    )
    print(f"{worker_id}: {lib.parent.name} build on {cpu_id()}", flush=True)
    result = ActorWorker(transport, make_engine, settings).run()
    return {
        "worker_id": worker_id,
        "library": lib.parent.name,
        "container_started": started,
        "ended": time.time(),
        **asdict(result),
    }


@app.local_entrypoint()
def main(run_id: str, cpu_req: str = "avx512-vnni", max_seconds: float = 0.0) -> None:
    """Runs one actor for `run_id` (once: on the wrong CPU it says so and ends)."""
    print(actor.remote(run_id, cpu_req or None, max_seconds=max_seconds or None))
