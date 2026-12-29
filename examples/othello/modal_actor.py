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
# Target-only RUSTFLAGS per level: passing `--target` with target-scoped flags compiles
# host build scripts (e.g. `ring`) for baseline x86-64 so Modal's image builder doesn't
# SIGILL when building `v4` on a non-AVX-512 host.
TARGET_TRIPLE = "x86_64-unknown-linux-gnu"
LEVEL_RUSTFLAGS = (
    ("v4", "-C target-cpu=x86-64-v4 -C target-feature=+avx512vnni"),
    ("v3", "-C target-cpu=x86-64-v3"),
)
# best first: v4 needs AVX-512 with VNNI
LEVELS = tuple(level for level, _ in LEVEL_RUSTFLAGS)
LIBRARY = "libdonnager_selfplay.so"
_TARGET_SPECS = {
    "selfplay": ("-p donnager-selfplay", LIBRARY),
    "selfplay-bench": ("--bin selfplay_bench", "selfplay_bench"),
}

WEIGHTS_VOLUME = "tz-al-weights"
SHARDS_VOLUME = "tz-al-shards"
WEIGHTS_MOUNT = "/vol/weights"
SHARDS_MOUNT = "/vol/shards"

# a container's size unless the caller's `with_options` says otherwise (32 threads peaked at
# 0.7 GiB on the 12x128)
CPUS = 16
MEMORY_GIB = 4
HOURS = 24

HERE = Path(__file__).resolve().parent
XOT_PATH = HERE / "xot-openings.txt"
# where the image keeps this module and its files (Modal's place for the function's module)
IN_IMAGE = Path("/root")


def _build_command(targets: tuple[str, ...]) -> str:
    """Shell command building `targets` at every `LEVEL_RUSTFLAGS` level inside `DONNAGER_DIR`.
    Uses `--target` + target-scoped `CARGO_TARGET_*_RUSTFLAGS` so host build scripts (e.g. `ring`)
    never inherit `x86-64-v4` instructions and SIGILL on non-AVX-512 Modal image builders."""
    unknown = [t for t in targets if t not in _TARGET_SPECS]
    if unknown:
        raise ValueError(f"unknown donnager build target(s): {', '.join(unknown)}")
    env_key = f"CARGO_TARGET_{TARGET_TRIPLE.upper().replace('-', '_')}_RUSTFLAGS"
    steps = [
        'export PATH="$HOME/.cargo/bin:$PATH"',
        f"cd {DONNAGER_DIR}",
        "sh scripts/weights.sh",
    ]
    for level, rustflags in LEVEL_RUSTFLAGS:
        steps.append(f"mkdir -p build/{level}")
        for target in targets:
            cargo_args, artifact = _TARGET_SPECS[target]
            steps.append(
                f'{env_key}="{rustflags}" '
                f'DONNAGER_VERSION="dev" DONNAGER_COMMIT="" DONNAGER_LEVEL="{level}" '
                f'WEIGHTS_DIR="{DONNAGER_DIR}/weights/" PROFILES_DIR="{DONNAGER_DIR}/profiles/" '
                f"cargo build --release --target {TARGET_TRIPLE} --target-dir target/{level} {cargo_args} "
                f"&& cp target/{level}/{TARGET_TRIPLE}/release/{artifact} build/{level}/{artifact}"
            )
    return " && ".join(steps)


def image(source: str | Path, targets: tuple[str, ...] = ("selfplay",)) -> modal.Image:
    """Ubuntu 24.04 with Rust `RUST_TOOLCHAIN` and donnager's `targets` (its self-play library;
    `selfplay-bench` too for a benchmark) built from `source` (see `modal_dist.donnager_source`; read when
    the image is built) at each of `LEVELS`, and the pure Python the actor needs:
    `core.distributed`, `core.evals.hardware`, this module, and the XOT openings (as text:
    `xot.py` needs JAX)."""
    repo = HERE.parents[1]
    img = (
        modal.Image.from_registry("ubuntu:24.04", add_python="3.12")
        .apt_install("curl", "g++", "make")
        .run_commands(
            "curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal "
            f"--default-toolchain {RUST_TOOLCHAIN}"
        )
        .pip_install("numpy", "zstandard")
        .add_local_dir(source, DONNAGER_DIR, copy=True)
        .run_commands(_build_command(targets))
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


def load_openings_npz(path: str | Path) -> Any:
    """Bitboard openings saved as `me` (uint64), `opp` (uint64), `ply` (uint8) in an `.npz`."""
    from core.distributed.actor import Openings

    with np.load(path) as data:
        return Openings(
            np.ascontiguousarray(data["me"], dtype=np.uint64),
            np.ascontiguousarray(data["opp"], dtype=np.uint64),
            np.ascontiguousarray(data["ply"], dtype=np.uint8),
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

    engine_index = 0

    def make_engine(search: SearchConfig) -> CtypesSelfplayEngine:
        nonlocal engine_index
        # Decorrelate the RNG stream on in-place engine restarts (e.g. --sim-schedule)
        engine_seed = (seed + engine_index * 0x9E3779B97F4A7C15) & ((1 << 63) - 1)
        engine_index += 1
        if search.s8r12_starts >= 1.0:
            openings = None
        elif search.openings_file:
            openings = load_openings_npz(
                Path(WEIGHTS_MOUNT) / run_id / search.openings_file
            )
        else:
            openings = xot_openings()
        return CtypesSelfplayEngine(lib, search, openings, seed=engine_seed)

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
