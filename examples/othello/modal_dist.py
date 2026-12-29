"""Launches and looks after a distributed actor-learner run on Modal: one GPU learner
(`modal_learner.py`) and N CPU self-play actors (`modal_actor.py`), talking over two Modal
Volumes v2 (see core/distributed/CONTRACT.md).

    uv run examples/othello/modal_dist.py up --run-id scan9x64-al-01 --gpu L40S --hours 12 \\
        --train-seconds 5 --max-dollars 60 --autoscale --max-workers 160 \\
        --branch-from ~/.cache/turbozero/othello/.../state-3600.npz \\
        --watch --log-dir runs/scan9x64-al-01 -- --epochs 3750 --passes-per-position 7
    uv run examples/othello/modal_dist.py up --plan --train-seconds 5 ... -- ...
    uv run examples/othello/modal_dist.py watch --run-id scan9x64-al-01 --log-dir ...
    uv run examples/othello/modal_dist.py set --run-id scan9x64-al-01 --max-dollars 80
    uv run examples/othello/modal_dist.py status --run-id scan9x64-al-01 [--json]
    uv run examples/othello/modal_dist.py sync --run-id scan9x64-al-01 [--dest DIR] [--states]
    uv run examples/othello/modal_dist.py stop --run-id scan9x64-al-01 [--now]

`up` puts the run's inputs on the weights volume (the train.py state it branches from, the
engine-labelled set it validates on), deploys the actors' app (`tz-al-actors-<run>`, donnager's
self-play library built from a commit of a local checkout), starts the learner
(`tz-al-learner-<run>`, from a turbozero commit on GitHub), and keeps what it started in
`~/.local/state/turbozero-dist/<run>.json`. Given `--train-seconds` (the learner's training time
an epoch) it starts as many actors as keep the learner busy (`size_run`), unless `--workers`
says otherwise; `--plan` prints that sizing and stops. The learner takes its parent's
train.py arguments as defaults (see modal_learner.py), so the flags after -- are only what
changes.

The run goes on without this machine, but only `watch` (or `up --watch`) keeps it to its spec:
each pass it replaces actors that left, spawning the first once the learner has published
weights. A slot asks for --prefer-cpu first (Granite Rapids: 1.41 times Genoa's evaluations for
the same price), for up to --prefer-rerolls containers in a row, then for any CPU that meets
--cpu-req (`hardware.fits`), up to --rerolls more, and then takes whatever CPU it gets: on some
days almost no Modal host has AVX-512 VNNI, and a slower actor beats an empty slot. With
--autoscale it resizes the fleet from what it measures, the learner's training time and the
samples an actor makes (`autoscale`). With
`--log-dir DIR` it copies the learner's run files (core/monitoring/run_dir.py's format) into
DIR as they're written, each metrics row with the fleet's numbers added (`fleet_metrics`), and
with `--sync-dest DIR` it brings the run's checkpoints there, each checked against the
learner's manifest, and the final state at the end. With `--stop-on-exit` a SIGTERM, SIGHUP or
SIGINT stops the whole run at once. `watch` exits 0 when the learner finished its epochs.

A run stops on `stop`, at --max-dollars or --hours (spend estimated from `modal_spec`'s prices
and each container's time since it started), or when its learner ends. Stopping writes
`control.stop` for the actors to flush their last games and leave; actors still there after
--stop-grace seconds are cancelled, and the learner after --learner-grace more. `stop --now`
cancels everything at once.

Modal's volumes can show a file at its final size before its bytes have arrived, to any reader
but the container that wrote it: every read here waits out a file that is empty, holds NULs, or
doesn't match the manifest, and tries again on the next pass.

Orchestration (`Orchestrator`) only talks to Modal through a `Backend` and to the volumes
through `RunVolumes`, so the tests run it offline against fakes and local directories.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import importlib
import io
import json
import math
import os
import re
import signal
import subprocess
import sys
import tarfile
import time
import warnings
from collections.abc import Callable, Generator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Protocol

import modal_learner
from modal_jobs import resolve_commit
from modal_spec import (
    CORE_PER_SECOND,
    GIB_PER_SECOND,
    GPU_PER_SECOND,
    billed_cores,
)

from core.distributed.contract import (
    Control,
    ControlUnreadable,
    LiveOverride,
    SearchConfig,
    WorkerStatus,
    apply_search_override,
    merge_override,
)
from core.distributed.transport import LocalDirTransport
from core.evals.hardware import AVX512_VNNI, CPU_NAMES, GRANITE_RAPIDS

STATE_DIR = Path.home() / ".local" / "state" / "turbozero-dist"
SYNC_ROOT = Path.home() / ".cache" / "turbozero" / "dist"
WEIGHTS_VOLUME = "tz-al-weights"
SHARDS_VOLUME = "tz-al-shards"
# the learner's compiled programs, kept across runs and restarts
CACHE_VOLUME = "tz-al-cache"
CACHE_MOUNT = "/vol/cache"
# where the learner writes its run files (run_dir.py's) in the run's directory
RUN_FILES = "run"
# the learner's checkpoints and states, and the manifest of what it has written there
CHECKPOINTS = "checkpoints"
MANIFEST = f"{CHECKPOINTS}/manifest.jsonl"
# where the run's inputs (the engine-labelled set) go in the run's directory
INPUTS = "inputs"
DONNAGER_CHECKOUT = Path.home() / "repos" / "donnager"
# where `git archive` unpacks a donnager commit for the actors' image, a directory a commit
DONNAGER_SOURCES = Path.home() / ".cache" / "turbozero" / "donnager-src"
# Modal's limit on one call
MAX_CALL_HOURS = 24


def learner_app_name(run_id: str) -> str:
    return f"tz-al-learner-{run_id}"


def actors_app_name(run_id: str) -> str:
    return f"tz-al-actors-{run_id}"


def resolve_donnager_commit(checkout: Path, commit: str) -> str:
    """`commit` of the donnager checkout `checkout`, as a full hash."""
    return subprocess.run(
        ["git", "-C", str(checkout), "rev-parse", "--verify", f"{commit}^{{commit}}"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def donnager_source(checkout: Path, commit: str, root: Path = DONNAGER_SOURCES) -> Path:
    """donnager's tree at `commit` (a full hash) of the checkout `checkout`, unpacked once
    under `root/<commit>`: uncommitted edits, build outputs and the weights never go into the
    actors' image."""
    dest = root / commit
    if dest.is_dir():
        return dest
    tmp = root / f".{commit}.part"
    subprocess.run(["rm", "-rf", str(tmp)], check=True)
    tmp.mkdir(parents=True)
    archive = subprocess.run(
        ["git", "-C", str(checkout), "archive", "--format=tar", commit],
        check=True,
        capture_output=True,
    ).stdout
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        tar.extractall(tmp, filter="data")
    tmp.rename(dest)
    return dest


# --- what a run is, and what it has started ---

# what a slot asks of its next container's CPU (`RunSpec.cpu_tier`)
PREFERRED = "preferred"  # --prefer-cpu
REQUIRED = "required"  # --cpu-req
ANY_CPU = "any"  # nothing more, after its rerolls


@dataclass
class RunSpec:
    """A run's settings: sizes, limits and where its code comes from."""

    run_id: str
    gpu: str = "L40S"
    hours: float = 12.0
    learner_cpu: float = 8.0
    learner_mem: int = 64  # GiB
    worker_cpus: float = 16.0  # Modal's cpu: the cores requested
    worker_mem: int = 4  # GiB
    # self-play threads an actor; None: two a requested core. Each is billed as a core
    # (`modal_spec.billed_cores`)
    worker_threads: int | None = None
    cpu_req: str | None = AVX512_VNNI
    # the CPU a slot holds out for before it settles for cpu_req, and how many containers in a
    # row it tries for one (0: no preference). At run arm-1709's 24 s a try, 25 leave a slot
    # empty for 10 minutes at most, and find a CPU that 1 host in 20 has 72% of the time
    prefer_cpu: str | None = GRANITE_RAPIDS
    prefer_rerolls: int = 25
    max_dollars: float | None = None
    # --autoscale's ceiling on the actors
    max_workers: int | None = None
    # new positions the learner takes an epoch (train steps x batch / passes per position)
    epoch_positions: float | None = None
    autoscale: bool = False
    # containers a slot asks to meet cpu_req in a row (after prefer_rerolls) before it takes
    # any CPU (0 = unlimited: keep rerolling forever while cpu_req is set)
    rerolls: int = 10
    # actors a slot may lose (died, preempted) before it's given up
    restarts: int = 10
    # after control.stop: seconds actors have to leave, then the learner more on top
    stop_grace_s: float = 180.0
    learner_grace_s: float = 600.0
    commit: str = ""
    donnager_dir: str = str(DONNAGER_CHECKOUT)
    donnager_commit: str = ""
    learner_args: list[str] = field(default_factory=list)
    # a local train.py state the learner continues (see modal_learner's --branch-from)
    branch_from: str | None = None
    # the local engine-labelled set the learner validates on; None for no validation
    engine_set: str | None = None
    # optional local .npz bitboard openings pool uploaded to inputs/ for actors
    openings_file: str | None = None
    weights_volume: str = WEIGHTS_VOLUME
    shards_volume: str = SHARDS_VOLUME
    cache_volume: str = CACHE_VOLUME

    def learner_dollars_per_s(self) -> float:
        return (
            GPU_PER_SECOND[self.gpu]
            + self.learner_cpu * CORE_PER_SECOND
            + self.learner_mem * GIB_PER_SECOND
        )

    def worker_dollars_per_s(self) -> float:
        cores = billed_cores(self.worker_cpus, self.threads())
        return cores * CORE_PER_SECOND + self.worker_mem * GIB_PER_SECOND

    def threads(self) -> int:
        return self.worker_threads or max(1, round(2 * self.worker_cpus))

    def preferred_tries(self) -> int:
        """The containers a slot asks to be prefer_cpu before it settles for cpu_req. None
        unless cpu_req is `AVX512_VNNI`, which leaves a choice of models: no cpu_req asks for
        no rerolls at all, and a model for that model."""
        if self.prefer_cpu is None or self.cpu_req != AVX512_VNNI:
            return 0
        return self.prefer_rerolls

    def cpu_tier(self, rerolls: int) -> tuple[str, str | None]:
        """What a slot asks of its next container's CPU after `rerolls` wrong ones in a row:
        the tier, and what `hardware.fits` checks (None: nothing)."""
        preferred = self.preferred_tries()
        if rerolls < preferred:
            return PREFERRED, self.prefer_cpu
        if self.rerolls == 0 or rerolls < preferred + self.rerolls:
            return REQUIRED, self.cpu_req
        return ANY_CPU, None


@dataclass
class CallRecord:
    """One Modal call this run made: the learner, or an actor in a slot."""

    call_id: str
    kind: str  # "learner" or "actor"
    started: float  # when it was spawned
    dollars_per_s: float
    slot: int | None = None
    worker_id: str | None = None
    ended: float | None = None
    # "returned", "failed", "wrong_cpu", "preempted" or "cancelled"
    outcome: str | None = None
    detail: str = ""
    cpu_model: str = ""
    # when its container started, once it says (Modal bills from about then, not from the
    # spawn: a call can wait in Modal's queue first)
    container_started: float | None = None
    # it has sent a heartbeat: it got past the CPU check and plays
    landed: bool = False
    # an actor's: what it was asked of its CPU (`RunSpec.cpu_tier`)
    cpu_tier: str = ""

    def dollars(self, now: float) -> float:
        start = (
            self.started if self.container_started is None else self.container_started
        )
        end = self.ended if self.ended is not None else now
        return max(0.0, end - start) * self.dollars_per_s


@dataclass
class Slot:
    """A place for one actor: its call, and how often it has had to start another."""

    index: int
    call_id: str | None = None
    rerolls: int = 0  # containers on the wrong CPU in a row
    restarts: int = 0  # actors lost
    retired: str | None = None  # why it's given up, if it is


@dataclass
class RunState:
    """What `up` started and `watch` keeps going, kept in `STATE_DIR/<run>.json`."""

    spec: RunSpec
    target_workers: int
    created: float
    slots: list[Slot] = field(default_factory=list)
    calls: dict[str, CallRecord] = field(default_factory=dict)
    learner_call: str | None = None
    learner_app_id: str | None = None
    actors_app_id: str | None = None
    next_worker: int = 1
    # the learner has published weights: actors have something to play
    weights_live: bool = False
    # when the actors' target last changed (`scale`, `set`, autoscaling)
    last_scaled: float | None = None
    stop_requested: float | None = None
    stop_reason: str | None = None
    finished: float | None = None

    @property
    def run_id(self) -> str:
        return self.spec.run_id

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RunState:
        return cls(
            **{
                **data,
                "spec": RunSpec(**data["spec"]),
                "slots": [Slot(**slot) for slot in data["slots"]],
                "calls": {k: CallRecord(**v) for k, v in data["calls"].items()},
            }
        )

    def live_calls(self) -> list[CallRecord]:
        return [rec for rec in self.calls.values() if rec.ended is None]

    def live_actors(self) -> list[CallRecord]:
        return [rec for rec in self.live_calls() if rec.kind == "actor"]

    def learner(self) -> CallRecord | None:
        return self.calls.get(self.learner_call) if self.learner_call else None

    def dollars_spent(self, now: float) -> float:
        return sum(rec.dollars(now) for rec in self.calls.values())

    def dollars_per_hour(self) -> float:
        return 3600 * sum(rec.dollars_per_s for rec in self.live_calls())


def state_path(run_id: str, state_dir: Path = STATE_DIR) -> Path:
    return state_dir / f"{run_id}.json"


def save_state(state: RunState, state_dir: Path = STATE_DIR) -> None:
    path = state_path(state.run_id, state_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state.to_dict(), indent=1))
    os.replace(tmp, path)


def load_state(run_id: str, state_dir: Path = STATE_DIR) -> RunState:
    path = state_path(run_id, state_dir)
    if not path.exists():
        raise SystemExit(f"no run {run_id} here ({path})")
    return RunState.from_dict(json.loads(path.read_text()))


@contextmanager
def locked_state(run_id: str, state_dir: Path = STATE_DIR) -> Generator[RunState]:
    """The run's state, saved after the block; one process at a time (watch, set, stop)."""
    state_dir.mkdir(parents=True, exist_ok=True)
    with open(state_dir / f"{run_id}.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        state = load_state(run_id, state_dir)
        try:
            yield state
        finally:  # calls made before a failure are in it
            save_state(state, state_dir)


# --- the volumes, as the orchestrator sees them ---


class RunVolumes(Protocol):
    """A run's two volumes, read and written from outside the containers."""

    run_id: str

    def get_control(self) -> Control | None:
        """The run's control, None if it has none; `ControlUnreadable` if it can't be read
        yet."""
        ...

    def put_control(self, control: Control) -> None: ...
    def put_override(self, override: LiveOverride) -> None: ...
    def get_override(self) -> LiveOverride | None: ...
    def list_worker_statuses(self) -> list[WorkerStatus]: ...
    def list_shards(self) -> list[str]: ...
    # files of the run's directory on the weights volume, under `prefix`: {relpath: size}
    def weights_files(self, prefix: str = "") -> dict[str, int]: ...
    def read_weights_file(self, relpath: str, start: int = 0) -> bytes | None: ...
    def download_weights_file(self, relpath: str, path: str | Path) -> bool: ...
    def upload_weights_file(self, relpath: str, path: str | Path) -> None: ...


def read_control(
    read: Callable[[], bytes | None],
    tries: int = 3,
    wait_s: float = 1.0,
    sleep: Callable[[float], None] = time.sleep,
) -> Control | None:
    """The control `read` gives (None if there's no file), tried again `tries` times `wait_s`
    apart while it's empty, holds NULs or doesn't parse, then `ControlUnreadable`."""
    for attempt in range(tries):
        raw = read()
        if raw is None:
            return None
        if raw.strip() and b"\0" not in raw:
            try:
                return Control.from_bytes(raw)
            except (ValueError, KeyError, TypeError):
                pass
        if attempt + 1 < tries:
            sleep(wait_s)
    raise ControlUnreadable(f"control.json unreadable after {tries} tries")


class LocalVolumes(LocalDirTransport):
    """`RunVolumes` on local directories (`LocalDirTransport`'s layout): tests, local runs."""

    def get_control(self) -> Control | None:
        path = self.weights_dir / "control.json"
        return read_control(lambda: path.read_bytes() if path.exists() else None)

    def weights_files(self, prefix: str = "") -> dict[str, int]:
        root = self.weights_dir / prefix
        if not root.exists():
            return {}
        return {
            str(p.relative_to(self.weights_dir)): p.stat().st_size
            for p in sorted(root.rglob("*"))
            if p.is_file() and not p.name.startswith(".")
        }

    def read_weights_file(self, relpath: str, start: int = 0) -> bytes | None:
        path = self.weights_dir / relpath
        return path.read_bytes()[start:] if path.is_file() else None

    def download_weights_file(self, relpath: str, path: str | Path) -> bool:
        source = self.weights_dir / relpath
        if not source.is_file():
            return False
        _write_aside(Path(path), lambda f: f.write(source.read_bytes()))
        return True

    def upload_weights_file(self, relpath: str, path: str | Path) -> None:
        dest = self.weights_dir / relpath
        dest.parent.mkdir(parents=True, exist_ok=True)
        _write_aside(dest, lambda f: f.write(Path(path).read_bytes()))


def _write_aside(path: Path, write: Callable[[io.BufferedWriter], Any]) -> None:
    """Writes `path` whole or not at all: to a sibling, then renamed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.part")
    try:
        with open(tmp, "wb") as f:
            write(f)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _read_range(volume: Any, path: str, start: int) -> bytes:
    """Bytes `start` on of the volume file `path`. Modal's `Volume.read_file` reads a whole
    file, and the learner's metrics grow every epoch, so this asks Modal's API for the range,
    as `read_file` does for the whole: each block's bytes, its omitted trailing zeros put
    back. (Modal's internal API: an SDK upgrade may need this changed.)"""
    from modal._utils.async_utils import synchronizer
    from modal._utils.blob_utils import BLOCK_SIZE
    from modal._utils.http_utils import ClientSessionRegistry
    from modal_proto import api_pb2

    # a handle from `Volume.from_name` has no client until something looks it up
    impl: Any = synchronizer._translate_in(volume.hydrate())
    warnings.filterwarnings("ignore", message=".*Client.stub", category=Warning)

    async def read() -> bytes:
        response = await impl.client.stub.VolumeGetFile2(
            api_pb2.VolumeGetFile2Request(
                volume_id=impl.object_id,
                path=path,
                start=start,
                client_pads_blocks=True,
            )
        )
        out, pos = [], start
        session = ClientSessionRegistry.get_session()
        for url in response.get_urls:
            end = min(response.size, (pos // BLOCK_SIZE + 1) * BLOCK_SIZE)
            async with session.get(url) as got:
                got.raise_for_status()
                out.append((await got.read()).ljust(end - pos, b"\0"))
            pos = end
        return b"".join(out)

    blocking: Any = synchronizer.create_blocking(read)
    return blocking()


class ModalVolumes:
    """`RunVolumes` over Modal's Volume API (no mount: from this machine)."""

    def __init__(self, run_id: str, weights_volume: str, shards_volume: str):
        import modal

        self.run_id = run_id
        self.weights = modal.Volume.from_name(
            weights_volume, create_if_missing=True, version=2
        )
        self.shards = modal.Volume.from_name(
            shards_volume, create_if_missing=True, version=2
        )

    def _read(self, volume: Any, path: str) -> bytes | None:
        from modal.exception import NotFoundError

        try:
            return b"".join(volume.read_file(path))
        except (NotFoundError, FileNotFoundError):
            return None

    def _files(self, volume: Any, prefix: str) -> dict[str, int]:
        """{path relative to the run's directory: size} under `prefix` of it."""
        from modal.exception import NotFoundError
        from modal.types import FileEntryType

        root = f"{self.run_id}/{prefix}".rstrip("/")
        try:
            entries = volume.listdir(root, recursive=True)
        except (NotFoundError, FileNotFoundError):
            return {}
        out = {}
        for entry in entries:
            if entry.type != FileEntryType.FILE:
                continue
            rel = entry.path.lstrip("/").removeprefix(f"{self.run_id}/")
            if not rel.rsplit("/", 1)[-1].startswith("."):
                out[rel] = entry.size
        return out

    def get_control(self) -> Control | None:
        return read_control(
            lambda: self._read(self.weights, f"{self.run_id}/control.json")
        )

    def put_control(self, control: Control) -> None:
        with self.weights.batch_upload(force=True) as batch:
            batch.put_file(
                io.BytesIO(control.to_bytes()), f"{self.run_id}/control.json"
            )
        if control.stop:
            with self.shards.batch_upload(force=True) as batch:
                batch.put_file(io.BytesIO(b"stop\n"), f"{self.run_id}/stop")

    def put_override(self, override: LiveOverride) -> None:
        with self.shards.batch_upload(force=True) as batch:
            batch.put_file(
                io.BytesIO(override.to_bytes()), f"{self.run_id}/override.json"
            )

    def get_override(self) -> LiveOverride | None:
        raw = self._read(self.shards, f"{self.run_id}/override.json")
        if raw is None or not raw.strip() or b"\0" in raw:
            return None
        try:
            return LiveOverride.from_bytes(raw)
        except (ValueError, KeyError, TypeError):
            return None

    def list_worker_statuses(self) -> list[WorkerStatus]:
        out = []
        for rel in self._files(self.shards, "workers"):
            raw = self._read(self.shards, f"{self.run_id}/{rel}")
            if raw is None or not rel.endswith(".json"):
                continue
            try:
                out.append(WorkerStatus.from_bytes(raw))
            except (ValueError, TypeError, KeyError):
                pass
        return out

    def list_shards(self) -> list[str]:
        return sorted(
            r for r in self._files(self.shards, "shards") if r.endswith(".tzs.zst")
        )

    def weights_files(self, prefix: str = "") -> dict[str, int]:
        return self._files(self.weights, prefix)

    def read_weights_file(self, relpath: str, start: int = 0) -> bytes | None:
        from modal.exception import NotFoundError

        path = f"{self.run_id}/{relpath}"
        if start == 0:
            return self._read(self.weights, path)
        try:
            return _read_range(self.weights, path, start)
        except (NotFoundError, FileNotFoundError):
            return None

    def download_weights_file(self, relpath: str, path: str | Path) -> bool:
        from modal.exception import NotFoundError

        try:
            _write_aside(
                Path(path),
                lambda f: self.weights.read_file_into_fileobj(
                    f"{self.run_id}/{relpath}", f
                ),
            )
        except (NotFoundError, FileNotFoundError):
            return False
        return True

    def upload_weights_file(self, relpath: str, path: str | Path) -> None:
        with self.weights.batch_upload(force=True) as batch:
            batch.put_file(str(path), f"{self.run_id}/{relpath}")


# --- Modal, behind an interface ---


@dataclass(frozen=True)
class CallResult:
    """A call's state: still going, or done with what it returned or how it failed."""

    done: bool
    value: Any = None
    error: str | None = None


class Backend(Protocol):
    """What the orchestrator asks of Modal."""

    def deploy_actors(self, spec: RunSpec) -> str:
        """Deploys the actors' app for the run; its app id."""
        ...

    def launch_learner(self, spec: RunSpec) -> tuple[str, str]:
        """Starts the learner; (its app id, its call id)."""
        ...

    def spawn_actor(self, spec: RunSpec, worker_id: str, cpu_req: str | None) -> str:
        """Spawns one actor call named `worker_id` that leaves at once on a CPU that doesn't
        meet `cpu_req`; its call id."""
        ...

    def poll(self, call_id: str) -> CallResult: ...

    def cancel(self, call_id: str, terminate: bool) -> None:
        """Cancels a call; with `terminate`, kills its container at once."""
        ...

    def stop_app(self, app_id: str) -> None: ...

    def volumes(self, spec: RunSpec) -> RunVolumes: ...


class ModalBackend:
    """`Backend` on Modal's SDK. The actors' app is deployed (so any later process can spawn
    more by name); the learner's runs detached, as `modal_learner.py launch` does."""

    def __init__(self) -> None:
        self._actor_fns: dict[str, Any] = {}

    def deploy_actors(self, spec: RunSpec) -> str:
        import modal

        # modal_actor builds its image, when imported, from this
        source = donnager_source(Path(spec.donnager_dir), spec.donnager_commit)
        os.environ["TZ_DONNAGER_SOURCE"] = str(source)
        modal_actor = importlib.reload(importlib.import_module("modal_actor"))
        with modal.enable_output():
            modal_actor.app.deploy(name=actors_app_name(spec.run_id))
        return modal_actor.app.app_id or actors_app_name(spec.run_id)

    def launch_learner(self, spec: RunSpec) -> tuple[str, str]:
        import modal

        image = (
            modal.Image.debian_slim(python_version="3.12")
            .apt_install("git", "g++")
            .pip_install("uv")
            .run_commands(
                f"git clone {modal_learner.REPO_URL} /src",
                f"git -C /src checkout {spec.commit}",
                "cd /src && uv sync --frozen --extra cuda",
            )
            .add_local_file(
                Path(modal_learner.__file__).resolve(), "/root/modal_learner.py"
            )
        )

        def volume(name: str) -> Any:
            return modal.Volume.from_name(name, create_if_missing=True, version=2)

        app = modal.App(learner_app_name(spec.run_id))
        function = app.function(
            image=image,
            gpu=None if spec.gpu == "CPU" else spec.gpu,
            cpu=spec.learner_cpu,
            memory=spec.learner_mem * 1024,
            volumes={
                modal_learner.WEIGHTS_MOUNT: volume(spec.weights_volume),
                modal_learner.SHARDS_MOUNT: volume(spec.shards_volume),
                CACHE_MOUNT: volume(spec.cache_volume),
            },
            timeout=int(min(spec.hours, MAX_CALL_HOURS) * 3600),
            # Modal starts a preempted learner again on its own, and it resumes from its
            # newest saved state; a crash would only crash again (run arm-1475 failed 4 times
            # on a network with no native export)
            retries=0,
            scaledown_window=2,
            serialized=True,
        )(modal_learner.container_main)
        with modal.enable_output(), app.run(detach=True):
            call = function.spawn(learner_argv(spec))
        return app.app_id or learner_app_name(spec.run_id), call.object_id

    def _actor_fn(self, spec: RunSpec) -> Any:
        fn = self._actor_fns.get(spec.run_id)
        if fn is None:
            import modal

            fn = modal.Function.from_name(actors_app_name(spec.run_id), "actor")
            fn = fn.with_options(
                cpu=spec.worker_cpus,
                memory=spec.worker_mem * 1024,
                timeout=int(min(spec.hours, MAX_CALL_HOURS) * 3600),
            )
            self._actor_fns[spec.run_id] = fn
        return fn

    def spawn_actor(self, spec: RunSpec, worker_id: str, cpu_req: str | None) -> str:
        call = self._actor_fn(spec).spawn(
            spec.run_id, cpu_req, threads=spec.threads(), worker_id=worker_id
        )
        return call.object_id

    def poll(self, call_id: str) -> CallResult:
        import modal
        from modal.types import InputStatus

        call = modal.FunctionCall.from_id(call_id)
        try:
            value = call.get(timeout=0)
        except TimeoutError:  # (the builtin: modal's own is a call's timeout)
            return CallResult(False)
        except Exception as error:
            # only a call Modal says is over has ended: a network error must not look like
            # a dead actor, or its replacement would run beside it
            graph = call.get_call_graph()
            ours = [i for i in graph if i.function_call_id == call_id] or graph
            if not ours or any(i.status == InputStatus.PENDING for i in ours):
                raise
            return CallResult(True, error=f"{type(error).__name__}: {error}"[-500:])
        return CallResult(True, value=value)

    def cancel(self, call_id: str, terminate: bool) -> None:
        import modal

        modal.FunctionCall.from_id(call_id).cancel(terminate_containers=terminate)

    def stop_app(self, app_id: str) -> None:
        subprocess.run(
            [sys.executable, "-m", "modal", "app", "stop", "--yes", app_id],
            check=False,
            capture_output=True,
            timeout=60,
        )

    def volumes(self, spec: RunSpec) -> RunVolumes:
        return ModalVolumes(spec.run_id, spec.weights_volume, spec.shards_volume)


def input_relpath(local_path: str | Path) -> str:
    """Where `up` puts an input file (the engine-labelled set) in the run's directory."""
    return f"{INPUTS}/{Path(local_path).name}"


def learner_argv(spec: RunSpec) -> list[str]:
    """`modal_learner.py learn`'s arguments in the container: the run's, on the volumes, with
    its run files, compiled programs and inputs where the container has them. A learner on a
    CPU keeps no compiled programs: JAX's cache doesn't tell Modal's CPU hosts apart, and run
    arm-1485's learner, loading programs another host compiled, took over 20 minutes on an
    epoch its predecessor trained in 35 s."""
    run_dir = f"{modal_learner.WEIGHTS_MOUNT}/{spec.run_id}"
    validation = (
        ["--engine-set", f"{run_dir}/{input_relpath(spec.engine_set)}"]
        if spec.engine_set is not None
        else []
    )
    branch = (
        [
            "--branch-from",
            modal_learner.branch_mount_path(spec.run_id, spec.branch_from),
        ]
        if spec.branch_from is not None
        else []
    )
    openings = (
        ["--openings-file", input_relpath(spec.openings_file)]
        if spec.openings_file is not None
        else []
    )
    cache = ["--compile-cache", f"{CACHE_MOUNT}/jax"] if spec.gpu != "CPU" else []
    return [
        "--run-id",
        spec.run_id,
        *spec.learner_args,
        *validation,
        *branch,
        *openings,
        "--log-dir",
        f"{run_dir}/{RUN_FILES}",
        *cache,
        "--weights-volume",
        spec.weights_volume,
        "--shards-volume",
        spec.shards_volume,
        "--weights-root",
        modal_learner.WEIGHTS_MOUNT,
        "--shards-root",
        modal_learner.SHARDS_MOUNT,
    ]


# --- what a run is doing ---


def call_of(worker_id: str) -> str:
    """The worker name a call was spawned with, from the one its actor reports: the actor
    adds its container's task id (`w0012-ta-01J...` is `w0012`'s)."""
    return worker_id.split("-", 1)[0]


@dataclass
class RunStatus:
    """A look at a run: the volumes' side (control, heartbeats, shards) and, with its local
    state, the calls' side (workers, spend)."""

    run_id: str
    at: float
    version: int | None = None
    paused: bool | None = None
    stop: bool | None = None
    sims: int | None = None
    pcr_prob: float | None = None
    pcr_fast_sims: int | None = None
    override_rev: int = 0
    learner: str = "?"
    target_workers: int | None = None
    live_workers: int | None = None
    landed_workers: int | None = None
    retired_slots: int = 0
    # the CPU preferred, if one is, and the slots whose actor holds out for it, whose actor
    # settles for --cpu-req, and whose actor, past --rerolls, takes any CPU
    prefer_cpu: str | None = None
    preferred_slots: int = 0
    required_slots: int = 0
    settled_slots: int = 0
    wrong_cpu: int = 0  # containers that landed on another CPU so far
    preempted: int = 0
    reporting: int = 0  # workers whose heartbeats count below
    workers_by_cpu: dict[str, int] = field(default_factory=dict)
    paused_workers: int = 0
    weight_versions: list[int] = field(default_factory=list)
    evals_per_s: float = 0.0
    games_per_s: float = 0.0
    samples_per_s: float = 0.0
    shards: int = 0  # shard files on the volume (the learner deletes them once saved)
    dollars_per_hour: float | None = None
    dollars_spent: float | None = None
    hours: float | None = None
    stopping: str | None = None
    finished: bool = False


def aggregate_status(
    run_id: str,
    now: float,
    control: Control | None,
    heartbeats: list[WorkerStatus],
    shards: int,
    state: RunState | None = None,
    stale_s: float = 120.0,
    override: LiveOverride | None = None,
) -> RunStatus:
    """Sums the heartbeats of the workers that are there: those with a live call, given the
    run's state, else those heard from in the last `stale_s` seconds."""
    if state is not None:
        live = {rec.worker_id for rec in state.live_actors()}
        current = [hb for hb in heartbeats if call_of(hb.worker_id) in live]
    else:
        current = [hb for hb in heartbeats if now - hb.ts <= stale_s]
    by_cpu: dict[str, int] = {}
    for hb in current:
        by_cpu[hb.cpu_model] = by_cpu.get(hb.cpu_model, 0) + 1
    status = RunStatus(
        run_id=run_id,
        at=now,
        version=control.version if control else None,
        paused=control.paused if control else None,
        stop=control.stop if control else None,
        sims=control.search.sims if control else None,
        pcr_prob=control.search.pcr_prob if control else None,
        pcr_fast_sims=control.search.pcr_fast_sims if control else None,
        override_rev=override.rev if override else 0,
        reporting=len(current),
        workers_by_cpu=dict(sorted(by_cpu.items(), key=lambda kv: (-kv[1], kv[0]))),
        paused_workers=sum(hb.paused for hb in current),
        weight_versions=sorted({hb.weight_version for hb in current}),
        evals_per_s=sum(hb.evals_per_s for hb in current),
        games_per_s=sum(hb.games_per_s for hb in current),
        samples_per_s=sum(hb.samples_per_s for hb in current),
        shards=shards,
    )
    if state is not None:
        learner = state.learner()
        if learner is None:
            status.learner = "not started"
        elif learner.ended is None:
            status.learner = "running"
        else:
            status.learner = f"{learner.outcome}"
        actors = state.live_actors()
        status.target_workers = state.target_workers
        status.live_workers = len(actors)
        status.landed_workers = sum(rec.landed for rec in actors)
        status.retired_slots = sum(slot.retired is not None for slot in state.slots)
        if state.spec.preferred_tries() > 0:
            status.prefer_cpu = state.spec.prefer_cpu
        tiers = [rec.cpu_tier for rec in actors]
        status.preferred_slots = tiers.count(PREFERRED)
        status.required_slots = tiers.count(REQUIRED)
        status.settled_slots = tiers.count(ANY_CPU)
        outcomes = [rec.outcome for rec in state.calls.values()]
        status.wrong_cpu = outcomes.count("wrong_cpu")
        status.preempted = outcomes.count("preempted")
        status.dollars_per_hour = state.dollars_per_hour()
        status.dollars_spent = state.dollars_spent(now)
        status.hours = (now - state.created) / 3600
        status.stopping = state.stop_reason if state.stop_requested else None
        status.finished = state.finished is not None
    return status


def _si(x: float) -> str:
    for scale, suffix in ((1e9, "G"), (1e6, "M"), (1e3, "k")):
        if abs(x) >= scale:
            return f"{x / scale:.2f}{suffix}"
    return f"{x:.1f}"


def format_status(status: RunStatus) -> str:
    """One line: what `watch` prints each poll."""
    parts = [time.strftime("%H:%M:%S", time.localtime(status.at)), status.run_id]
    if status.version is not None:
        v = f"v{status.version}" + (" paused" if status.paused else "")
        if status.sims is not None:
            pcr = (
                f"/{status.pcr_fast_sims}"
                if status.pcr_prob is not None and status.pcr_prob < 1.0
                else ""
            )
            v += f" {status.sims}{pcr}s"
        if status.override_rev:
            v += f" ov{status.override_rev}"
        parts.append(v)
    else:
        parts.append("no weights yet")
    if status.hours is not None:
        parts.append(f"{status.hours:.2f}h learner {status.learner}")
    workers = f"actors {status.reporting}"
    if status.live_workers is not None:
        workers += f"/{status.live_workers} live/{status.target_workers}"
    if status.workers_by_cpu:
        workers += (
            " ("
            + ", ".join(f"{m}: {n}" for m, n in status.workers_by_cpu.items())
            + ")"
        )
    parts.append(workers)
    if status.wrong_cpu or status.retired_slots or status.preempted:
        tiers = f"slots taking any cpu {status.settled_slots}"
        if status.prefer_cpu is not None or status.preferred_slots:
            tiers = (
                f"slots asking for {status.prefer_cpu or 'a preferred cpu'} "
                f"{status.preferred_slots}, falling back {status.required_slots}, {tiers}"
            )
        parts.append(
            f"wrong cpu {status.wrong_cpu}, {tiers}, "
            f"given up {status.retired_slots}, preempted {status.preempted}"
        )
    parts.append(
        f"{_si(status.evals_per_s)} evals/s {status.games_per_s:.1f} games/s "
        f"{_si(status.samples_per_s)} samples/s"
    )
    if status.weight_versions:
        lo, hi = status.weight_versions[0], status.weight_versions[-1]
        parts.append(f"actors on v{lo}" + (f"-v{hi}" if hi != lo else ""))
    parts.append(f"shards {status.shards}")
    if status.dollars_per_hour is not None and status.dollars_spent is not None:
        parts.append(
            f"${status.dollars_per_hour:.2f}/h ${status.dollars_spent:.2f} spent"
        )
    if status.finished:
        parts.append(f"finished: {status.stopping}")
    elif status.stopping:
        parts.append(f"stopping: {status.stopping}")
    return " | ".join(parts)


def fleet_metrics(status: RunStatus) -> dict[str, float]:
    """The fleet's numbers that `watch --log-dir` adds to each of the learner's metrics
    rows."""
    out = {
        "fleet_actors": float(status.reporting),
        "fleet_paused_actors": float(status.paused_workers),
        "fleet_evals_per_s": status.evals_per_s,
        "fleet_samples_per_s": status.samples_per_s,
        "fleet_games_per_s": status.games_per_s,
        "fleet_wrong_cpu": float(status.wrong_cpu),
        "fleet_preempted": float(status.preempted),
    }
    if status.target_workers is not None:
        out["fleet_target_actors"] = float(status.target_workers)
    if status.dollars_per_hour is not None and status.dollars_spent is not None:
        out["dollars_per_hour"] = status.dollars_per_hour
        out["dollars_spent"] = status.dollars_spent
    return out


# --- the orchestrator ---


def wrong_cpu_reply(value: Any) -> tuple[str, float | None, float | None] | None:
    """(the CPU model, when its container started and when it ended) an actor on the wrong
    CPU returned, or None if it didn't say that."""
    if isinstance(value, dict) and "wrong_cpu" in value:
        return (
            str(value["wrong_cpu"]),
            value.get("container_started"),
            value.get("ended"),
        )
    return None


class Orchestrator:
    """Starts a run and keeps it to its spec: `tick` is one look at every call, after which
    actors that left are replaced, the run's limits are checked, and a stopping run is driven
    to its end. All of a run's facts live in `state`, saved by the caller."""

    def __init__(
        self,
        state: RunState,
        backend: Backend,
        volumes: RunVolumes,
        *,
        clock: Callable[[], float] = time.time,
        log: Callable[[str], None] = lambda line: print(
            line, file=sys.stderr, flush=True
        ),
    ):
        self.state = state
        self.backend = backend
        self.volumes = volumes
        self.clock = clock
        self._log = log
        # the actors' last heartbeats, as the last tick read them
        self.heartbeats: list[WorkerStatus] = []
        self.control: Control | None = None

    @property
    def spec(self) -> RunSpec:
        return self.state.spec

    def log(self, text: str) -> None:
        self._log(f"[{self.state.run_id}] {text}")

    # starting

    def launch(self) -> None:
        """Puts the learner's inputs on the weights volume (if they aren't there already),
        deploys the actors' app and starts the learner; actors follow once it has published
        weights. A learner that won't start takes the actors' app down with it."""
        s, spec = self.state, self.spec
        if spec.branch_from is not None:
            self.put_input(
                spec.branch_from, modal_learner.branch_relpath(spec.branch_from)
            )
        if spec.engine_set is not None:
            self.put_input(spec.engine_set, input_relpath(spec.engine_set))
        if spec.openings_file is not None:
            self.put_input(spec.openings_file, input_relpath(spec.openings_file))
        s.actors_app_id = self.backend.deploy_actors(spec)
        self.log(f"actors' app {s.actors_app_id}")
        try:
            s.learner_app_id, call_id = self.backend.launch_learner(spec)
        except BaseException:
            self.backend.stop_app(s.actors_app_id)
            raise
        s.calls[call_id] = CallRecord(
            call_id, "learner", self.clock(), spec.learner_dollars_per_s()
        )
        s.learner_call = call_id
        s.last_scaled = self.clock()
        self.log(f"learner: app {s.learner_app_id}, call {call_id}, {spec.gpu}")

    def put_input(self, local_path: str, relpath: str) -> None:
        size = Path(local_path).stat().st_size
        there = self.volumes.weights_files(relpath.rsplit("/", 1)[0])
        if there.get(relpath) == size:
            self.log(f"{relpath} is on the weights volume already")
            return
        self.log(f"putting {local_path} ({size / 2**20:.0f} MiB) at {relpath}")
        self.volumes.upload_weights_file(relpath, local_path)

    def _spawn(self, slot: Slot) -> bool:
        s = self.state
        worker_id = f"w{s.next_worker:04d}"
        tier, cpu = self.spec.cpu_tier(slot.rerolls)
        # by its model: a run's deployed actors may be from before the CPU had a name
        cpu_req = CPU_NAMES.get(cpu, cpu) if cpu else None
        try:
            call_id = self.backend.spawn_actor(self.spec, worker_id, cpu_req)
        except Exception as error:  # noqa: BLE001 - Modal's: the next tick tries again
            self.log(f"slot {slot.index}: spawning failed: {str(error)[-300:]}")
            return False
        s.next_worker += 1
        s.calls[call_id] = CallRecord(
            call_id,
            "actor",
            self.clock(),
            self.spec.worker_dollars_per_s(),
            slot=slot.index,
            worker_id=worker_id,
            cpu_tier=tier,
        )
        slot.call_id = call_id
        return True

    def _cancel(self, rec: CallRecord, terminate: bool) -> None:
        try:
            self.backend.cancel(rec.call_id, terminate)
        except Exception as error:  # noqa: BLE001 - it may have ended already
            self.log(f"cancelling {rec.worker_id or rec.kind}: {error}")
        rec.ended = self.clock()
        rec.outcome = rec.outcome or "cancelled"

    def accepting_workers(self) -> bool:
        learner = self.state.learner()
        return (
            self.state.stop_requested is None
            and self.state.weights_live
            and learner is not None
            and learner.ended is None
        )

    def reconcile(self) -> None:
        """Makes the slots the target's number, each with a call unless it's given up: excess
        slots are retired empty/unlanded first, then slowest landed actors first (keeping fast
        VNNI hosts on mixed fleets; tie-break youngest first), cancelled gently so they flush."""
        s = self.state
        if not self.accepting_workers():
            return

        rates: dict[str, float] = {}
        for hb in self.heartbeats:
            key = call_of(hb.worker_id)
            rates[key] = max(rates.get(key, 0.0), hb.samples_per_s)

        def _drop_rank(i: int) -> tuple[int, float, float, int]:
            sl = s.slots[i]
            if sl.call_id is None:
                return (3, 0.0, 0.0, sl.index)
            rec = s.calls[sl.call_id]
            if not rec.landed:
                return (2, 0.0, rec.started, sl.index)
            return (1, -rates.get(rec.worker_id or "", 0.0), rec.started, sl.index)

        while len(s.slots) > s.target_workers:
            slot = s.slots.pop(max(range(len(s.slots)), key=_drop_rank))
            if slot.call_id is not None:
                rec = s.calls[slot.call_id]
                self._cancel(rec, terminate=not rec.landed)
                self.log(f"slot {slot.index}: {rec.worker_id} cancelled (scaled down)")
        while len(s.slots) < s.target_workers:
            next_idx = max((sl.index for sl in s.slots), default=-1) + 1
            s.slots.append(Slot(next_idx))
        spawned = []
        for slot in s.slots:
            if slot.call_id is not None or slot.retired is not None:
                continue
            if not self._spawn(slot):
                break
            spawned.append(s.calls[slot.call_id or ""].worker_id or "")
        if spawned:
            self.log(f"spawned {', '.join(spawned)}")

    def scale(self, workers: int) -> None:
        """A new target for the workers, taken up at the next tick; given-up slots get another
        chance, and every slot tries for its CPU from the start."""
        if workers < 0:
            raise ValueError(f"workers must be >= 0, got {workers}")
        s = self.state
        self.log(f"actors: {s.target_workers} -> {workers}")
        s.target_workers = workers
        s.last_scaled = self.clock()
        for slot in s.slots:
            slot.retired, slot.rerolls, slot.restarts = None, 0, 0

    # watching

    def _slot(self, index: int | None) -> Slot | None:
        for slot in self.state.slots:
            if slot.index == index:
                return slot
        return None

    def _read_heartbeats(self) -> list[WorkerStatus]:
        try:
            return self.volumes.list_worker_statuses()
        except Exception as error:  # noqa: BLE001 - Modal away: the next tick reads again
            self.log(f"reading heartbeats failed: {error!r}")
            return self.heartbeats

    def _landed(self) -> None:
        """Marks the live actors whose workers have sent a heartbeat as landed, with when
        their containers started."""
        by_call: dict[str, list[WorkerStatus]] = {}
        for hb in self.heartbeats:
            by_call.setdefault(call_of(hb.worker_id), []).append(hb)
        for rec in self.state.live_actors():
            beats = by_call.get(rec.worker_id or "")
            if not beats:
                continue
            starts = [hb.container_started for hb in beats if hb.container_started]
            if starts and rec.container_started is None:
                rec.container_started = min(starts)
            if not rec.landed:
                rec.landed = True

    def _ended(self, rec: CallRecord, result: CallResult) -> None:
        s, spec, now = self.state, self.spec, self.clock()
        rec.ended = now
        wrong = wrong_cpu_reply(result.value)
        if isinstance(result.value, dict) and result.value.get("ended"):
            rec.ended = min(now, float(result.value["ended"]))
        if result.error is not None:
            rec.outcome, rec.detail = "failed", result.error
        elif wrong is not None:
            model, started, _ = wrong
            rec.cpu_model = model
            if rec.landed:
                # Modal restarted a preempted actor on the same call, on the wrong CPU: its
                # spend counts from its first container
                rec.outcome = "preempted"
                rec.detail = f"preempted, then restarted on {model}"
            else:
                rec.outcome, rec.detail = "wrong_cpu", model
                rec.container_started = started
        else:
            rec.outcome, rec.detail = "returned", repr(result.value)[-500:]
        if rec.kind == "learner":
            self.log(f"learner {rec.outcome}: {rec.detail}")
            return
        slot = self._slot(rec.slot)
        if slot is None or slot.call_id != rec.call_id:
            return
        slot.call_id = None
        if rec.outcome == "wrong_cpu":
            before, _ = spec.cpu_tier(slot.rerolls)
            slot.rerolls += 1
            tier, cpu = spec.cpu_tier(slot.rerolls)
            if tier != before:
                self.log(
                    f"slot {slot.index}: {slot.rerolls} containers in a row on the wrong "
                    f"CPU, now taking {cpu or 'any CPU'}"
                )
            return
        # a lost actor's replacement tries for its CPU from the start
        slot.rerolls = 0
        if s.stop_requested is not None:
            return
        slot.restarts += 1
        self.log(f"slot {slot.index}: {rec.worker_id} {rec.outcome}: {rec.detail}")
        if slot.restarts > spec.restarts:
            slot.retired = f"{slot.restarts} actors lost"
            self.log(f"slot {slot.index}: giving up: {slot.retired}")

    def limit_reached(self, control: Control | None) -> str | None:
        """Why the run should stop now, if it should."""
        s, spec, now = self.state, self.spec, self.clock()
        learner = s.learner()
        if learner is not None and learner.ended is not None:
            return f"learner {learner.outcome}"
        if control is not None and control.stop:
            return "control.json says stop"
        spent = s.dollars_spent(now)
        if spec.max_dollars is not None and spent >= spec.max_dollars:
            return f"${spent:.2f} spent, limit ${spec.max_dollars:.2f}"
        if now - s.created >= spec.hours * 3600:
            return f"{spec.hours:g} hours up"
        return None

    def _read_control(self) -> tuple[Control | None, bool]:
        """The run's control and whether it could be read: an unreadable one is for the next
        pass, never taken for a missing one."""
        try:
            control = self.volumes.get_control()
        except ControlUnreadable as error:
            self.log(f"{error}: next pass")
            return None, False
        self.control = control
        if control is not None and control.version >= 1:
            self.state.weights_live = True
        return control, True

    def tick(self) -> None:
        """One pass: every live call polled and handled, limits checked, then either the slots
        filled or the stop driven on."""
        s = self.state
        if s.finished is not None:
            return
        self.heartbeats = self._read_heartbeats()
        self._landed()
        for rec in s.live_calls():
            result = self.backend.poll(rec.call_id)
            if result.done:
                self._ended(rec, result)
        control, readable = self._read_control()
        if s.stop_requested is None:
            reason = self.limit_reached(control)
            if reason is not None:
                self.request_stop(reason)
                return
            self.reconcile()
        else:
            self._drive_stop(control, readable)

    # stopping

    def _write_stop(self, control: Control | None) -> None:
        if control is None:
            control = Control(run_id=self.state.run_id)
        self.volumes.put_control(replace(control, stop=True, updated_at=time.time()))

    def request_stop(self, reason: str, now: bool = False) -> None:
        """Tells the actors (and a learner that listens) to stop, through `control.stop`; with
        `now`, cancels every call too."""
        s = self.state
        if s.stop_requested is None:
            s.stop_requested, s.stop_reason = self.clock(), reason
            self.log(f"stopping: {reason}")
        if now:
            try:
                control, readable = self._read_control()
                if readable and (control is None or not control.stop):
                    self._write_stop(control)
            except Exception as error:  # noqa: BLE001 - still cancel calls and stop apps
                self.log(f"writing stop control failed: {error}")
            for rec in s.live_calls():
                self._cancel(rec, terminate=True)
            self.log("every call cancelled")
            self._drive_stop(None, readable=False)
            return
        control, readable = self._read_control()
        if readable and (control is None or not control.stop):
            self._write_stop(control)
        self._drive_stop(*self._read_control())

    def _drive_stop(self, control: Control | None, readable: bool = True) -> None:
        """Keeps `control.stop` set (a learner publishing weights may write over it), cancels
        what's still there after its grace, and closes the run once nothing is."""
        s, spec = self.state, self.spec
        assert s.stop_requested is not None
        waited = self.clock() - s.stop_requested
        if readable and (control is None or not control.stop):
            self._write_stop(control)
        actors = s.live_actors()
        if actors and waited >= spec.stop_grace_s:
            for rec in actors:
                self._cancel(rec, terminate=True)
            self.log(
                f"{len(actors)} actors still there after {waited:.0f} s: cancelled"
            )
        learner = s.learner()
        if (
            learner is not None
            and learner.ended is None
            and waited >= spec.stop_grace_s + spec.learner_grace_s
        ):
            self._cancel(learner, terminate=True)
            self.log(f"learner still there after {waited:.0f} s: cancelled")
        if not s.live_calls():
            for app_id in (s.actors_app_id, s.learner_app_id):
                if app_id:
                    try:
                        self.backend.stop_app(app_id)
                    except Exception as error:  # noqa: BLE001 - still stop the other app
                        self.log(f"stopping app {app_id}: {error}")
            s.finished = self.clock()
            self.log(
                f"finished ({s.stop_reason}): ${s.dollars_spent(s.finished):.2f} spent"
            )

    def status(self) -> RunStatus:
        """The run as the last tick saw it (no reads of its own but the shards' count)."""
        return aggregate_status(
            self.state.run_id,
            self.clock(),
            self.control,
            self.heartbeats,
            len(self.volumes.list_shards()),
            self.state,
            override=self.volumes.get_override(),
        )


def read_status(
    volumes: RunVolumes, now: float, state: RunState | None = None
) -> RunStatus:
    """A look at the run that changes nothing: its saved state as it stands, and the
    volumes."""
    try:
        control = volumes.get_control()
    except ControlUnreadable:
        control = None
    return aggregate_status(
        volumes.run_id,
        now,
        control,
        volumes.list_worker_statuses(),
        len(volumes.list_shards()),
        state,
        override=volumes.get_override(),
    )


# --- sizing ---

# an actor's self-play evaluations a second per requested core, by threads a requested core, on
# a host with AVX-512 VNNI, measured on the 9x64 scan net at 2048 sims (AMD Genoa, run
# scan9x64-r1472-2048x512-e3600-3750's heartbeats: 283k evals/s at 16 threads on 16 cores,
# 558k at 32: the second thread does as much as the first, and is billed as much)
EVALS_PER_CORE_S = {1: 17_700.0, 2: 34_900.0}
# AMD Milan (Zen 3, no AVX-512) against Genoa: donnager's v3 build at 32 threads on 16 cores
# made 262k evals/s on the same net (selfplay_bench)
MILAN_SPEED = 262 / 558
# actor-sized containers that landed on a host with AVX-512 VNNI, the rest Milan: 4 of 160 in
# December 2026's probes (30 each pinned to the us, eu and ap regions, 30 and 40 unpinned)
VNNI_HIT_RATE = 4 / 160
# evaluations a searched move costs: (this) x the nominal iterations + (that), fitted to two
# runs' heartbeats (2048 sims at 0.25:512: 3,122 evals a sample; 128 at 0.25:32: 232), for the
# tree a move reuses and each search's fixed cost
EVALS_PER_ITERATION = 0.86
EVALS_PER_SEARCH = 9.8


def evals_per_sample(sims: int, full_probability: float, fast: int) -> float:
    """Self-play's evaluations for each training sample: a sample is a fully searched move,
    one in `1 / full_probability` of them (playout cap randomization), and the moves between
    are searched with `fast` iterations."""
    nominal = full_probability * sims + (1 - full_probability) * fast
    return (EVALS_PER_ITERATION * nominal + EVALS_PER_SEARCH) / full_probability


def vnni_share(spec: RunSpec, hit_rate: float = VNNI_HIT_RATE) -> float:
    """The actors expected on a VNNI host: a slot tries --rerolls containers for one, then
    takes any CPU (--rerolls 0 retries forever). At least this many: the tries for
    --prefer-cpu come before those, and aren't counted, as how often Modal has that CPU for a
    whole fleet isn't measured."""
    if not spec.cpu_req:
        return hit_rate
    if spec.rerolls == 0:
        return 1.0
    return 1 - (1 - hit_rate) ** spec.rerolls


@dataclass(frozen=True)
class Sizing:
    """How many actors keep a learner busy, and what that costs (see `size_run`)."""

    evals_per_sample: float
    samples_per_s_per_actor: float  # at the expected mix of hosts
    vnni_share: float
    positions_per_epoch: float
    train_seconds: float
    actors: int  # for the learner never to wait, at the expected mix
    actors_vnni: int  # the same, every actor on a VNNI host
    actors_milan: int  # every actor on Milan
    dollars_per_hour: float
    dollars_per_epoch: float
    epochs_per_hour: float


def size_run(
    spec: RunSpec,
    sims: int,
    full_probability: float,
    fast: int,
    train_steps: int,
    train_batch: int,
    passes_per_position: float,
    train_seconds: float,
    evals_per_core_s: float | None = None,
) -> Sizing:
    """The actors whose samples keep up with a learner that trains `train_seconds` an epoch on
    `train_steps x train_batch` samples, each read `passes_per_position` times on average.
    The work is evaluations a sample (`evals_per_sample`); the rate, an actor's cores at the
    measured evaluations a core, mixed between VNNI hosts and Milan as `vnni_share` expects."""
    per_core = (
        evals_per_core_s
        or EVALS_PER_CORE_S[2 if spec.threads() >= 2 * spec.worker_cpus else 1]
    )
    cost = evals_per_sample(sims, full_probability, fast)
    vnni = per_core * spec.worker_cpus / cost
    share = vnni_share(spec)
    per_actor = vnni * (share + (1 - share) * MILAN_SPEED)
    positions = train_steps * train_batch / passes_per_position
    need = positions / train_seconds

    def actors(rate: float) -> int:
        return max(1, math.ceil(need / rate))

    count = actors(per_actor)
    per_hour = 3600 * (
        spec.learner_dollars_per_s() + count * spec.worker_dollars_per_s()
    )
    epochs = 3600 / train_seconds
    return Sizing(
        cost,
        per_actor,
        share,
        positions,
        train_seconds,
        count,
        actors(vnni),
        actors(vnni * MILAN_SPEED),
        per_hour,
        per_hour / epochs,
        epochs,
    )


def format_sizing(sizing: Sizing, workers: int) -> str:
    s = sizing
    starved = workers * s.samples_per_s_per_actor
    epoch_at = max(s.train_seconds, s.positions_per_epoch / max(starved, 1e-9))
    return (
        f"{s.evals_per_sample:,.0f} evals a sample; an epoch takes "
        f"{s.positions_per_epoch:,.0f} positions; an actor makes "
        f"{s.samples_per_s_per_actor:.0f} samples/s with {s.vnni_share:.0%} on VNNI hosts. "
        f"{s.actors} actors keep the learner busy ({s.train_seconds:g} s an epoch; "
        f"{s.actors_vnni} all on VNNI hosts, {s.actors_milan} all on AMD Milan): "
        f"${s.dollars_per_hour:.2f}/h, ${s.dollars_per_epoch:.3f}/epoch, "
        f"{s.epochs_per_hour:.0f} epochs/h. With {workers}: {epoch_at:.1f} s an epoch, "
        f"{3600 / epoch_at:.0f} epochs/h"
    )


# --- autoscaling ---


@dataclass(frozen=True)
class AutoscaleSettings:
    """`autoscale`'s settings."""

    epochs: int = (
        10  # up to this many recent epochs measured (median resists save spikes)
    )
    min_epochs: int = 3  # minimum epochs before scaling
    cooldown_s: float = 180.0  # between changes
    most_factor: float = 2.0  # the most one change multiplies the actors by
    margin: float = 1.05  # actors over the measured need
    slack: float = 0.25  # wider downward deadband so noise doesn't thrash
    scale_down_wait_s: float = 1.0  # never scale down while median wait exceeds this


def _median(values: list[float]) -> float:
    s = sorted(values)
    mid = len(s) // 2
    return s[mid] if len(s) % 2 else 0.5 * (s[mid - 1] + s[mid])


def landing_seconds(state: RunState, now: float) -> float:
    """How long a new actor takes to land, from the run so far: a container's time on the
    wrong CPU, times the misses for each that landed."""
    actors = [r for r in state.calls.values() if r.kind == "actor"]
    misses = [r for r in actors if r.outcome == "wrong_cpu"]
    landed = sum(r.landed for r in actors)
    if not misses:
        return 0.0
    per_miss = sum((r.ended or now) - r.started for r in misses) / len(misses)
    return per_miss * len(misses) / max(landed, 1)


MEASURED = (
    "learner_wait_seconds",
    "epoch_seconds",
    "fleet_actors",
    "fleet_samples_per_s",
)


def autoscale(
    state: RunState,
    rows: list[dict[str, Any]],
    now: float,
    settings: AutoscaleSettings | None = None,
) -> tuple[int, str] | None:
    """A new target for the actors, and why, or None to leave it: `size_run`'s model with
    measured numbers. From the learner's last epochs (`rows`, its metrics with the fleet's),
    the seconds it trains an epoch (its epoch less its wait for samples), and the samples/s
    an unpaused actor makes, whatever hosts it landed on; the target is the actors whose
    samples are the epoch's new positions in that time. Never past --max-workers, nor more
    than `most_factor` times the target at once, and no more while the last ones are still
    landing. (--max-dollars stops the run through `limit_reached`, rather than starving the
    GPU to stretch spend across --hours.)"""
    settings = settings or AutoscaleSettings()
    spec = state.spec
    target = state.target_workers
    cap = spec.max_workers if spec.max_workers is not None else 10**6
    if target > cap:
        return cap, f"limit {cap}"
    since = now - (state.last_scaled or state.created)
    recent = [
        r
        for r in rows
        if all(k in r for k in MEASURED)
        and r["fleet_actors"] > r.get("fleet_paused_actors", 0)
    ]
    # after an in-run --sim-schedule or live override switch, measure only the contiguous tail
    # at the current search/override settings
    if recent:

        def _tail_key(r: dict[str, Any]) -> tuple[Any, Any, Any]:
            return (
                r.get("selfplay_sims"),
                r.get("selfplay_pcr_fast_sims"),
                r.get("override_rev"),
            )

        latest_key = _tail_key(recent[-1])
        if any(v is not None for v in latest_key):
            tail: list[dict[str, Any]] = []
            for row in reversed(recent):
                if _tail_key(row) != latest_key:
                    break
                tail.append(row)
            recent = list(reversed(tail))
    recent = recent[-settings.epochs :]
    if since < settings.cooldown_s or len(recent) < settings.min_epochs:
        return None
    train_s = _median(
        [max(r["epoch_seconds"] - r["learner_wait_seconds"], 1e-3) for r in recent]
    )
    wait_s = _median([float(r["learner_wait_seconds"]) for r in recent])
    per_actor = _median(
        [
            r["fleet_samples_per_s"]
            / (r["fleet_actors"] - r.get("fleet_paused_actors", 0))
            for r in recent
        ]
    )
    positions = spec.epoch_positions or _median(
        [float(r.get("positions_taken", 0)) for r in recent]
    )
    if per_actor <= 0 or positions <= 0:
        return None
    need = positions / train_s / per_actor
    want = math.ceil(settings.margin * need)
    want = max(1, min(want, cap, math.ceil(max(target, 1) * settings.most_factor)))
    # up as soon as the target falls short of the need; down only past the wider slack
    # and only when the learner is not waiting
    if want == target or need <= target <= want * (1 + settings.slack):
        return None
    if want < target and wait_s >= settings.scale_down_wait_s:
        return None
    landed = sum(rec.landed for rec in state.live_actors())
    if want > target and landed < target and since < landing_seconds(state, now):
        return None
    return want, (
        f"the learner trains {train_s:.1f} s an epoch on {positions:,.0f} positions; "
        f"an actor makes {per_actor:.0f} samples/s"
    )


# --- following the learner's run files ---


class RunFiles:
    """Follows the learner's run files (`<run>/run/` on the weights volume, run_dir.py's
    format) into a local directory as they're written, so whatever reads that format sees the
    run live: each new complete metrics row, with the fleet's numbers added, appended to
    `metrics.jsonl`; `config.json` as the learner's with the run's spec under `distributed`;
    `status` as the learner's and the fleet's. How far the remote metrics have been copied is
    kept in `.remote-offset`, so a follower started again carries on. A read that comes back
    with NULs (bytes not there yet) is cut there and taken next pass."""

    def __init__(self, volumes: RunVolumes, log_dir: str | Path):
        self.volumes = volumes
        self.dir = Path(log_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.learner_status = ""
        self._sizes: dict[str, int] = {}

    @property
    def offset(self) -> int:
        path = self.dir / ".remote-offset"
        return int(path.read_text() or 0) if path.exists() else 0

    def _replace(self, name: str, text: str) -> None:
        tmp = self.dir / f".{name}.tmp"
        tmp.write_text(text)
        os.replace(tmp, self.dir / name)

    def copy(self, fleet: dict[str, float], spec: RunSpec) -> list[dict[str, Any]]:
        """One pass; the learner's new rows (without the fleet's numbers)."""
        files = self.volumes.weights_files(RUN_FILES)
        rows: list[dict[str, Any]] = []
        size = files.get(f"{RUN_FILES}/metrics.jsonl", 0)
        offset = self.offset
        if size > offset:
            raw = self.volumes.read_weights_file(f"{RUN_FILES}/metrics.jsonl", offset)
            raw = (raw or b"").split(b"\0", 1)[0]
            whole = raw[: raw.rfind(b"\n") + 1]
            lines = []
            for line in whole.splitlines():
                row = json.loads(line)
                rows.append(row)
                lines.append(
                    json.dumps(
                        {**row, **{k: v for k, v in fleet.items() if k not in row}}
                    )
                )
            if lines:
                with open(self.dir / "metrics.jsonl", "a") as f:
                    f.write("\n".join(lines) + "\n")
            if whole:
                self._replace(".remote-offset", str(offset + len(whole)))
        config = f"{RUN_FILES}/config.json"
        if config in files and files[config] != self._sizes.get(config):
            raw = self.volumes.read_weights_file(config)
            if raw and b"\0" not in raw:
                remote = json.loads(raw)
                self._replace(
                    "config.json",
                    json.dumps({**remote, "distributed": asdict(spec)}, indent=1),
                )
                self._sizes[config] = files[config]
        if f"{RUN_FILES}/status" in files:
            raw = self.volumes.read_weights_file(f"{RUN_FILES}/status")
            if raw is not None and b"\0" not in raw:
                lines = raw.decode(errors="replace").splitlines()
                self.learner_status = lines[0] if lines else ""
        return rows

    def write_status(self, text: str) -> None:
        self._replace("status", text)


def recent_rows(log_dir: Path, n: int) -> list[dict[str, Any]]:
    """The last `n` metrics rows a follower has copied into `log_dir`."""
    path = log_dir / "metrics.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines()[-n:] if line]


# a learner that logs no epoch for this long, and for this many of its typical epochs, is
# flagged on the run's status line (its own status can lag: the volume shows it at a commit)
STALL_S = 300.0
STALL_EPOCHS = 5.0


def stall_note(rows: list[dict[str, Any]], quiet_s: float) -> str | None:
    """What the run's status line says of a learner quiet for `quiet_s` since its last new
    metrics row, given its recent `rows`, or None if that's not long for it."""
    epochs = sorted(r["epoch_seconds"] for r in rows if "epoch_seconds" in r)
    typical = epochs[len(epochs) // 2] if epochs else 0.0
    if quiet_s < max(STALL_S, STALL_EPOCHS * typical):
        return None
    return f"no new epoch for {quiet_s / 60:.0f} min"


def fleet_line(status: RunStatus) -> str:
    """The fleet, in the few words a run's status line has room for."""
    parts = [f"{status.reporting}/{status.target_workers} actors"]
    if status.samples_per_s:
        parts.append(f"{_si(status.samples_per_s)} samples/s")
    if status.dollars_per_hour is not None and status.dollars_spent is not None:
        parts.append(
            f"${status.dollars_per_hour:.2f}/h, ${status.dollars_spent:.2f} spent"
        )
    return ", ".join(parts)


# --- sync ---


def sync_run(
    volumes: RunVolumes,
    dest: Path,
    sync_state: Path,
    *,
    states: str = "none",
) -> list[str]:
    """Brings the run's checkpoints to `dest` (`checkpoints/X` to `dest/X`, as train.py's
    --ckpt-dir lays them out): each file the learner's manifest lists, checked against its
    sha256, a mismatch (a file whose bytes haven't all arrived) left for the next pass. Of the
    learner's whole saved states, `states` takes "none", the newest ("final") or "all". A
    line per file brought."""
    record = json.loads(sync_state.read_text()) if sync_state.exists() else {}
    offset = record.get("manifest_offset", 0)
    pending: dict[str, dict[str, Any]] = record.get("pending", {})
    done: dict[str, str] = record.get("done", {})
    raw = volumes.read_weights_file(MANIFEST, offset) or b""
    raw = raw.split(b"\0", 1)[0]
    whole = raw[: raw.rfind(b"\n") + 1]
    for line in whole.splitlines():
        entry = json.loads(line)
        if done.get(entry["path"]) != entry["sha256"]:
            pending[entry["path"]] = entry
    offset += len(whole)
    there = volumes.weights_files(CHECKPOINTS)
    state_files = sorted(
        (p for p in pending if re.fullmatch(r"state-\d+\.npz", p.rsplit("/", 1)[-1])),
        key=lambda p: int(re.findall(r"\d+", p.rsplit("/", 1)[-1])[0]),
    )
    wanted = {
        "none": set(),
        "final": set(state_files[-1:]),
        "all": set(state_files),
    }[states]
    out = []
    for path, entry in sorted(pending.items()):
        if path not in there:  # pruned since (an old state)
            del pending[path]
            continue
        if path in state_files and path not in wanted:
            continue
        local = dest / path.removeprefix(f"{CHECKPOINTS}/")
        part = local.with_name(f".{local.name}.check")
        if not volumes.download_weights_file(path, part):
            continue
        if hashlib.sha256(part.read_bytes()).hexdigest() != entry["sha256"]:
            part.unlink()
            continue
        os.replace(part, local)
        done[path] = entry["sha256"]
        del pending[path]
        out.append(str(local))
    sync_state.parent.mkdir(parents=True, exist_ok=True)
    record.update(manifest_offset=offset, pending=pending, done=done)
    sync_state.write_text(json.dumps(record))
    return out


# --- the CLI ---


class _Stopped(Exception):
    """A signal asked `watch --stop-on-exit` to stop the run."""


def default_engine_set() -> Path:
    from engine_set import DEFAULT_PATH

    return DEFAULT_PATH


def spec_from_args(args: argparse.Namespace, learner_args: list[str]) -> RunSpec:
    if args.gpu not in GPU_PER_SECOND:
        raise SystemExit(f"--gpu is one of {', '.join(GPU_PER_SECOND)}")
    for flag in ("--run-id", "--branch-from", "--engine-set", "--log-dir"):
        if flag in learner_args:
            raise SystemExit(f"{flag} goes before --, not after")
    branch_from = None
    if args.branch_from is not None:
        if not Path(args.branch_from).is_file():
            raise SystemExit(f"--branch-from {args.branch_from}: no such state file")
        branch_from = str(Path(args.branch_from).expanduser().resolve())
    validating = not (
        "--validate-every" in learner_args
        and int(learner_args[learner_args.index("--validate-every") + 1]) <= 0
    )
    engine_set = None
    if validating:
        engine_set = Path(args.engine_set or default_engine_set()).expanduser()
        if not engine_set.is_file():
            raise SystemExit(
                f"no engine-labelled set at {engine_set}: the learner validates on one "
                "every epoch, as train.py does. Pass --engine-set, or --validate-every 0 "
                "after -- to run without"
            )
        engine_set = str(engine_set.resolve())
    openings_file = None
    donnager_dir_override = None
    donnager_commit_override = None
    cleaned_learner_args: list[str] = []
    i = 0
    while i < len(learner_args):
        tok = learner_args[i]
        if tok == "--openings-file":
            if i + 1 >= len(learner_args):
                raise SystemExit("--openings-file requires a path")
            raw_openings = learner_args[i + 1]
            i += 2
        elif tok.startswith("--openings-file="):
            raw_openings = tok.split("=", 1)[1]
            i += 1
        elif tok == "--donnager-dir":
            if i + 1 >= len(learner_args):
                raise SystemExit("--donnager-dir requires a path")
            donnager_dir_override = learner_args[i + 1]
            i += 2
            continue
        elif tok.startswith("--donnager-dir="):
            donnager_dir_override = tok.split("=", 1)[1]
            i += 1
            continue
        elif tok == "--donnager-commit":
            if i + 1 >= len(learner_args):
                raise SystemExit("--donnager-commit requires a commit")
            donnager_commit_override = learner_args[i + 1]
            i += 2
            continue
        elif tok.startswith("--donnager-commit="):
            donnager_commit_override = tok.split("=", 1)[1]
            i += 1
            continue
        else:
            cleaned_learner_args.append(tok)
            i += 1
            continue
        p = Path(raw_openings).expanduser()
        if not p.is_file():
            raise SystemExit(f"--openings-file {raw_openings}: no such file")
        openings_file = str(p.resolve())
    learner_args = cleaned_learner_args
    donnager_dir = (
        Path(donnager_dir_override or args.donnager_dir).expanduser().resolve()
    )
    if not (donnager_dir / "Makefile").exists():
        raise SystemExit(f"{donnager_dir} isn't a donnager checkout (--donnager-dir)")
    donnager_commit = donnager_commit_override or args.donnager_commit
    return RunSpec(
        run_id=args.run_id,
        gpu=args.gpu,
        hours=args.hours,
        learner_cpu=args.learner_cpu,
        learner_mem=args.learner_mem,
        worker_cpus=args.worker_cpus,
        worker_mem=args.worker_mem,
        worker_threads=args.worker_threads,
        cpu_req=args.cpu_req or None,
        prefer_cpu=args.prefer_cpu or None,
        prefer_rerolls=args.prefer_rerolls,
        max_dollars=args.max_dollars,
        max_workers=args.max_workers,
        autoscale=args.autoscale,
        rerolls=args.rerolls,
        restarts=args.restarts,
        stop_grace_s=args.stop_grace,
        learner_grace_s=args.learner_grace,
        commit=args.commit,
        donnager_dir=str(donnager_dir),
        donnager_commit=resolve_donnager_commit(donnager_dir, donnager_commit),
        learner_args=learner_args,
        branch_from=branch_from,
        engine_set=engine_set,
        openings_file=openings_file,
        weights_volume=args.weights_volume,
        shards_volume=args.shards_volume,
        cache_volume=args.cache_volume,
    )


class Cli:
    """The subcommands, with what they reach outside injected: Modal (`make_backend`), the
    state's directory, the clock. A command's result goes to `out` (stdout), what the
    orchestrator does to `err` (stderr)."""

    def __init__(
        self,
        make_backend: Callable[[], Backend] = ModalBackend,
        state_dir: Path = STATE_DIR,
        clock: Callable[[], float] = time.time,
        sleep: Callable[[float], None] = time.sleep,
        out: Callable[[str], None] = lambda line: print(line, flush=True),
        err: Callable[[str], None] = lambda line: print(
            line, file=sys.stderr, flush=True
        ),
    ):
        self.make_backend = make_backend
        self.state_dir = state_dir
        self.clock = clock
        self.sleep = sleep
        self.out = out
        self.err = err
        self._backend: Backend | None = None

    @property
    def backend(self) -> Backend:
        if self._backend is None:
            self._backend = self.make_backend()
        return self._backend

    def orchestrator(self, state: RunState) -> Orchestrator:
        return Orchestrator(
            state,
            self.backend,
            self.backend.volumes(state.spec),
            clock=self.clock,
            log=self.err,
        )

    @contextmanager
    def run(self, run_id: str) -> Generator[Orchestrator]:
        with locked_state(run_id, self.state_dir) as state:
            yield self.orchestrator(state)

    def up(self, args: argparse.Namespace, learner_args: list[str]) -> bool:
        if state_path(args.run_id, self.state_dir).exists() and not args.plan:
            raise SystemExit(f"run {args.run_id} exists: pick another --run-id")
        args.commit = resolve_commit(args.commit) if not args.plan else args.commit
        spec = spec_from_args(args, learner_args)
        learn = modal_learner.parse_learn_args(
            learner_argv(spec), branch_state=spec.branch_from
        )
        spec.epoch_positions = (
            learn.train_steps * learn.train_batch / learn.passes_per_position
        )
        workers: int | None = args.workers
        if workers is None and args.train_seconds is None:
            raise SystemExit(
                "give --workers, or --train-seconds to size the actors from"
            )
        if args.train_seconds is not None:
            cap = learn.playout_cap
            sizing = size_run(
                spec,
                learn.sims,
                1.0 if cap is None else cap.full_probability,
                0 if cap is None else cap.fast_iterations,
                learn.train_steps,
                learn.train_batch,
                learn.passes_per_position,
                args.train_seconds,
            )
            if workers is None:
                workers = sizing.actors
            self.out(format_sizing(sizing, workers))
        if args.plan:
            return True
        assert workers is not None
        state = RunState(spec, workers, self.clock())
        orch = self.orchestrator(state)
        if orch.volumes.get_control() is not None:
            self.err(
                f"{spec.run_id} has a control.json already: the learner resumes it"
            )
        save_state(state, self.state_dir)
        try:
            orch.launch()
        except BaseException:
            # nothing of it runs (see `Orchestrator.launch`): the run id is free again
            state_path(spec.run_id, self.state_dir).unlink()
            raise
        save_state(state, self.state_dir)
        if args.watch:
            return self.watch(
                spec.run_id,
                args.poll,
                log_dir=args.log_dir,
                sync_dest=args.sync_dest,
                sync_every=args.sync_every,
                stop_on_exit=args.stop_on_exit,
            )
        return True

    def watch(
        self,
        run_id: str,
        poll: float,
        *,
        log_dir: Path | None = None,
        sync_dest: Path | None = None,
        sync_every: float = 120.0,
        stop_on_exit: bool = False,
    ) -> bool:
        """Keeps the run going until it finishes; True if its learner finished its epochs (or,
        not following its run files, simply ended)."""
        handlers = {}
        if stop_on_exit:

            def stop(signum: int, _: Any) -> None:
                raise _Stopped(signal.Signals(signum).name)

            for sig in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT):
                handlers[sig] = signal.signal(sig, stop)
        try:
            return self._watch(run_id, poll, log_dir, sync_dest, sync_every)
        except _Stopped as why:
            # ignore further hangup/pipe/term signals while tearing down Modal apps:
            # `tmux kill-session` closes the pty (making stderr raise EIO) and sends SIGHUP
            prev_pipe = signal.getsignal(signal.SIGPIPE)
            for sig in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT, signal.SIGPIPE):
                signal.signal(sig, signal.SIG_IGN)
            real_err = self.err

            def quiet_err(line: str) -> None:
                try:
                    real_err(line)
                except OSError:
                    pass

            self.err = quiet_err
            try:
                self.err(f"[{run_id}] {why}: stopping the run")
                self.stop(run_id, now=True)
                if log_dir is not None:
                    try:
                        RunFiles(
                            self.backend.volumes(RunSpec(run_id)), log_dir
                        ).write_status(f"cancelled ({why})")
                    except OSError:
                        pass
            finally:
                self.err = real_err
                signal.signal(signal.SIGPIPE, prev_pipe)
            return False
        finally:
            for sig, handler in handlers.items():
                signal.signal(sig, handler)

    def _watch(
        self,
        run_id: str,
        poll: float,
        log_dir: Path | None,
        sync_dest: Path | None,
        sync_every: float,
    ) -> bool:
        last_sync = -float("inf")
        files: RunFiles | None = None
        last_epoch = self.clock()
        while True:
            try:
                with self.run(run_id) as orch:
                    orch.tick()
                    status = orch.status()
                    state = orch.state
                    if log_dir is not None:
                        files = files or RunFiles(orch.volumes, log_dir)
                        if files.copy(fleet_metrics(status), state.spec):
                            last_epoch = self.clock()
                        line = files.learner_status or "starting"
                        if state.finished is not None and state.stop_reason:
                            line = f"{line} ({state.stop_reason})"
                        stalled = (
                            stall_note(
                                recent_rows(log_dir, 10), self.clock() - last_epoch
                            )
                            if state.weights_live and state.finished is None
                            else None
                        )
                        if stalled:
                            line = f"{line}, {stalled}"
                        files.write_status(f"{line} | {fleet_line(status)}")
                        if state.spec.autoscale and state.stop_requested is None:
                            change = autoscale(
                                state, recent_rows(log_dir, 10), self.clock()
                            )
                            if change is not None:
                                orch.log(f"autoscaling: {change[1]}")
                                orch.scale(change[0])
            except SystemExit:
                raise
            except _Stopped:
                raise
            except Exception as error:  # noqa: BLE001 - Modal away: the next poll tries again
                self.err(f"[{run_id}] poll failed: {error!r}")
                self.sleep(poll)
                continue
            self.out(format_status(status))
            finished = state.finished is not None
            if sync_every and (finished or self.clock() - last_sync >= sync_every):
                last_sync = self.clock()
                try:
                    self._sync(state, sync_dest, states="final" if finished else "none")
                except Exception as error:  # noqa: BLE001 - Modal away
                    self.err(f"[{run_id}] sync failed: {error!r}")
            if finished:
                if files is not None:
                    return files.learner_status == "finished"
                learner = state.learner()
                return learner is not None and learner.outcome == "returned"
            self.sleep(poll)

    def set(
        self,
        run_id: str,
        changes: dict[str, Any],
        respawn: bool,
        override_changes: dict[str, Any] | None = None,
    ) -> None:
        """Changes a live run's limits, sizes, and/or learner+search hot config; `watch`
        takes orchestrator changes at its next pass and the learner applies `override.json`
        at its next epoch boundary (zero restart)."""
        with self.run(run_id) as orch:
            spec = orch.state.spec
            fields = {k: v for k, v in changes.items() if k != "workers"}
            for name, value in fields.items():
                orch.log(f"{name}: {getattr(spec, name)} -> {value}")
            orch.state.spec = replace(spec, **fields)
            if fields.keys() & {"cpu_req", "prefer_cpu", "prefer_rerolls"}:
                # containers that weren't the old CPU say nothing of the new one
                for slot in orch.state.slots:
                    slot.rerolls = 0
            if changes.get("workers") is not None:
                orch.scale(changes["workers"])
            if override_changes:
                prev = orch.volumes.get_override()
                control = None
                try:
                    control = orch.volumes.get_control()
                except ControlUnreadable:
                    pass
                merged_changes = dict(override_changes)
                if merged_changes.pop("save_state", False):
                    merged_changes["save_state_seq"] = (
                        (prev.save_state_seq or 0) if prev is not None else 0
                    ) + 1
                # If --sims was given without --playout-cap, resolve proportional PCR
                # against the live search config so cumulative override.json stays explicit.
                if (
                    merged_changes.get("sims") is not None
                    and merged_changes.get("pcr_prob") is None
                    and merged_changes.get("pcr_fast_sims") is None
                ):
                    base_search = (
                        control.search if control is not None else SearchConfig()
                    )
                    probe = LiveOverride(rev=1, sims=merged_changes["sims"])
                    resolved = apply_search_override(base_search, probe)
                    merged_changes["pcr_prob"] = resolved.pcr_prob
                    merged_changes["pcr_fast_sims"] = resolved.pcr_fast_sims
                override = merge_override(prev, **merged_changes)
                # Validate against current search before uploading so bad flags fail fast.
                if control is not None:
                    apply_search_override(control.search, override)
                orch.volumes.put_override(override)
                if merged_changes.get("passes_per_position") is not None:
                    # Keep autoscale's epoch_positions aligned with hot passes_per_position.
                    learn = modal_learner.parse_learn_args(
                        learner_argv(orch.state.spec),
                        branch_state=orch.state.spec.branch_from,
                    )
                    orch.state.spec = replace(
                        orch.state.spec,
                        epoch_positions=learn.train_steps
                        * learn.train_batch
                        / float(merged_changes["passes_per_position"]),
                    )
                summary = ", ".join(
                    f"{k}={v!r}" for k, v in sorted(merged_changes.items())
                )
                orch.log(f"live override rev {override.rev} written: {summary}")
            if respawn:
                for rec in orch.state.live_actors():
                    orch._cancel(rec, terminate=False)
                    slot = orch._slot(rec.slot)
                    if slot is not None:  # the next pass fills it
                        slot.call_id, slot.rerolls = None, 0
                orch.log("live actors cancelled, to be replaced with the new settings")
            elif fields.keys() & {
                "worker_threads",
                "cpu_req",
                "prefer_cpu",
                "prefer_rerolls",
            }:
                orch.log(
                    "new actor settings apply to actors spawned from now (--respawn: all)"
                )

    def status(self, run_id: str, as_json: bool) -> None:
        """Reads the run, changes nothing: its saved state, and the volumes."""
        if state_path(run_id, self.state_dir).exists():
            state = load_state(run_id, self.state_dir)
            volumes = self.backend.volumes(state.spec)
        else:  # a run started elsewhere: the volumes' side only
            state, volumes = None, self.backend.volumes(RunSpec(run_id))
        status = read_status(volumes, self.clock(), state)
        self.out(
            json.dumps(asdict(status), indent=1) if as_json else format_status(status)
        )

    def stop(self, run_id: str, now: bool) -> None:
        with self.run(run_id) as orch:
            if not now:
                orch.tick()
            orch.request_stop("asked to stop", now=now)

    def _sync(self, state: RunState, dest: Path | None, states: str) -> None:
        run_id = state.run_id
        lines = sync_run(
            self.backend.volumes(state.spec),
            dest or SYNC_ROOT / run_id,
            self.state_dir / f"{run_id}.sync.json",
            states=states,
        )
        for line in lines:
            self.err(f"[{run_id}] {line}")

    def sync(self, run_id: str, dest: Path | None, states: bool) -> None:
        if state_path(run_id, self.state_dir).exists():
            state = load_state(run_id, self.state_dir)
        else:
            state = RunState(RunSpec(run_id), 0, self.clock())
        self._sync(state, dest, "all" if states else "none")


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Distributed actor-learner runs on Modal.")
    commands = p.add_subparsers(dest="command", required=True)

    up = commands.add_parser("up", help="start a run; the learner's arguments after --")
    up.add_argument(
        "--commit", default="HEAD", help="turbozero's, on GitHub, for the learner"
    )
    up.add_argument("--gpu", default="L40S", help=", ".join(GPU_PER_SECOND))
    up.add_argument("--hours", type=float, default=12.0, help="the run's limit")
    up.add_argument("--learner-cpu", type=float, default=8.0, help="physical cores")
    up.add_argument("--learner-mem", type=int, default=64, help="GiB")
    up.add_argument(
        "--workers",
        type=int,
        default=None,
        help="actors to start with (default: the sizing's, from --train-seconds)",
    )
    up.add_argument("--worker-cpus", type=float, default=16.0, help="physical cores")
    up.add_argument("--worker-mem", type=int, default=RunSpec.worker_mem, help="GiB")
    up.add_argument(
        "--worker-threads", type=int, default=None, help="default two a core"
    )
    up.add_argument(
        "--cpu-req",
        default=RunSpec.cpu_req,
        help="hardware.fits'; '' for any, with no rerolls or preference",
    )
    up.add_argument(
        "--prefer-cpu",
        default=RunSpec.prefer_cpu,
        help="a CPU model to try for before settling for --cpu-req; '' for none",
    )
    up.add_argument(
        "--prefer-rerolls",
        type=int,
        default=RunSpec.prefer_rerolls,
        help="containers a slot tries for --prefer-cpu (0: none)",
    )
    up.add_argument("--max-dollars", type=float, default=None)
    up.add_argument(
        "--autoscale",
        action="store_true",
        help="resize the fleet from the learner's training time and the samples an actor "
        "makes (see autoscale)",
    )
    up.add_argument("--max-workers", type=int, default=None, help="autoscaling's most")
    up.add_argument("--rerolls", type=int, default=RunSpec.rerolls)
    up.add_argument("--restarts", type=int, default=RunSpec.restarts)
    up.add_argument("--stop-grace", type=float, default=RunSpec.stop_grace_s)
    up.add_argument("--learner-grace", type=float, default=RunSpec.learner_grace_s)
    up.add_argument(
        "--donnager-dir",
        default=str(DONNAGER_CHECKOUT),
        help="the local donnager checkout the actors' library is built from",
    )
    up.add_argument(
        "--donnager-commit", default="HEAD", help="of --donnager-dir (git archive)"
    )
    up.add_argument("--weights-volume", default=WEIGHTS_VOLUME)
    up.add_argument("--shards-volume", default=SHARDS_VOLUME)
    up.add_argument("--cache-volume", default=CACHE_VOLUME)
    up.add_argument(
        "--branch-from",
        default=None,
        metavar="STATE",
        help="a local train.py state-<EPOCH>.npz for the learner to continue: put on the "
        "weights volume, then the learner starts from it, with its run's arguments as "
        "defaults (see modal_learner.py)",
    )
    up.add_argument(
        "--engine-set",
        default=None,
        metavar="PATH",
        help="the engine-labelled set the learner validates on (default train.py's); put "
        "on the weights volume",
    )
    up.add_argument(
        "--train-seconds",
        type=float,
        default=None,
        help="the learner's training seconds an epoch (epoch_seconds less "
        "learner_wait_seconds), to size the actors from",
    )
    up.add_argument(
        "--plan", action="store_true", help="print the sizing and launch nothing"
    )
    up.add_argument("--watch", action="store_true")

    watch = commands.add_parser(
        "watch", help="keep a run going: replace actors, limits, its files here"
    )
    set_ = commands.add_parser(
        "set", help="change a live run's limits, sizes, or hot learner/search config"
    )
    set_.add_argument("--workers", type=int, default=None)
    set_.add_argument("--max-workers", type=int, default=None)
    set_.add_argument("--max-dollars", type=float, default=None)
    set_.add_argument("--hours", type=float, default=None)
    set_.add_argument("--worker-threads", type=int, default=None)
    set_.add_argument(
        "--rerolls",
        type=int,
        default=None,
        help="wrong-CPU retries per slot (0: forever)",
    )
    set_.add_argument(
        "--cpu-req", type=str, default=None, help="hardware.fits'; '' for any"
    )
    set_.add_argument(
        "--prefer-cpu",
        default=None,
        help="a CPU model to try for before settling for --cpu-req; '' for none",
    )
    set_.add_argument(
        "--prefer-rerolls",
        type=int,
        default=None,
        help="containers a slot tries for --prefer-cpu (0: none)",
    )
    set_.add_argument("--autoscale", choices=["on", "off"], default=None)
    set_.add_argument(
        "--respawn", action="store_true", help="replace the live actors too"
    )
    # Hot learner & self-play overrides (written to shards_vol/override.json; zero restart)
    set_.add_argument("--lr", type=float, default=None, help="hot-change optimizer LR")
    set_.add_argument(
        "--weight-decay", type=float, default=None, help="hot-change trunk weight decay"
    )
    set_.add_argument(
        "--average-epochs", type=float, default=None, help="hot-change EMA window"
    )
    set_.add_argument(
        "--long-average-epochs",
        type=float,
        default=None,
        help="hot-change shadow long EMA window (0 disables)",
    )
    set_.add_argument(
        "--passes-per-position",
        type=float,
        default=None,
        help="hot-change passes per position ratio",
    )
    set_.add_argument(
        "--epochs", type=int, default=None, help="hot-change total target epochs"
    )
    set_.add_argument(
        "--save-state",
        action="store_true",
        help="trigger a kept state-<epoch>.npz snapshot at the end of the current epoch",
    )
    set_.add_argument(
        "--save-state-every",
        type=int,
        default=None,
        help="hot-change periodic state save interval (epochs)",
    )
    set_.add_argument(
        "--sims", type=int, default=None, help="hot-change actor MCTS iterations"
    )
    set_.add_argument(
        "--playout-cap",
        type=str,
        default=None,
        help="hot-change PCR PROB:FAST or 'off'",
    )
    set_.add_argument(
        "--move-temperature",
        type=str,
        default=None,
        help="hot-change EARLY:LATE:HALFLIFE:START or 'off'",
    )
    set_.add_argument(
        "--sampling-moves", type=int, default=None, help="hot-change sampling moves"
    )
    set_.add_argument(
        "--margin-tau", type=float, default=None, help="hot-change margin PUCT tau"
    )
    set_.add_argument(
        "--s8r12-starts", type=float, default=None, help="hot-change s8r12 start share"
    )
    set_.add_argument(
        "--dirichlet-epsilon",
        type=float,
        default=None,
        help="hot-change root Dirichlet noise epsilon",
    )
    set_.add_argument(
        "--micro-solve-empties",
        type=int,
        default=None,
        help="hot-change actor MCTS leaf micro-solve empties (0..12)",
    )
    status = commands.add_parser("status", help="what a run is doing (changes nothing)")
    status.add_argument("--json", action="store_true")
    sync = commands.add_parser("sync", help="bring the run's checkpoints here")
    sync.add_argument(
        "--dest", type=Path, default=None, help=f"default {SYNC_ROOT}/<run>"
    )
    sync.add_argument(
        "--states", action="store_true", help="the learner's saved states too"
    )
    stop = commands.add_parser("stop", help="stop a run")
    stop.add_argument("--now", action="store_true", help="cancel every call at once")
    for sub in (up, watch, set_, status, sync, stop):
        sub.add_argument("--run-id", required=True)
    for sub in (up, watch):
        sub.add_argument("--poll", type=float, default=10.0, help="seconds")
        sub.add_argument(
            "--log-dir",
            type=Path,
            default=None,
            metavar="DIR",
            help="keep the learner's run files here (core/monitoring/run_dir.py's format), "
            "with the fleet's numbers",
        )
        sub.add_argument(
            "--sync-dest",
            type=Path,
            default=None,
            metavar="DIR",
            help=f"where checkpoints go (default {SYNC_ROOT}/<run>)",
        )
        sub.add_argument(
            "--sync-every", type=float, default=120.0, help="seconds; 0 for never"
        )
        sub.add_argument(
            "--stop-on-exit",
            action="store_true",
            help="a SIGTERM, SIGHUP or SIGINT stops the whole run at once",
        )
    return p


def main(argv: list[str] | None = None, cli: Cli | None = None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    learner_args: list[str] = []
    if "--" in argv:
        split = argv.index("--")
        argv, learner_args = argv[:split], argv[split + 1 :]
    args = parser().parse_args(argv)
    cli = cli or Cli()
    ok = True
    if args.command == "up":
        ok = cli.up(args, learner_args)
    elif learner_args:
        raise SystemExit("only up takes arguments after --")
    elif args.command == "watch":
        ok = cli.watch(
            args.run_id,
            args.poll,
            log_dir=args.log_dir,
            sync_dest=args.sync_dest,
            sync_every=args.sync_every,
            stop_on_exit=args.stop_on_exit,
        )
    elif args.command == "set":
        changes = {
            k: v
            for k, v in {
                "max_dollars": args.max_dollars,
                "hours": args.hours,
                "worker_threads": args.worker_threads,
                "rerolls": args.rerolls,
                "prefer_rerolls": args.prefer_rerolls,
                "max_workers": args.max_workers,
                "workers": args.workers,
            }.items()
            if v is not None
        }
        if args.cpu_req is not None:
            changes["cpu_req"] = args.cpu_req or None
        if args.prefer_cpu is not None:
            changes["prefer_cpu"] = args.prefer_cpu or None
        if args.autoscale is not None:
            changes["autoscale"] = args.autoscale == "on"
        override_changes = {
            k: v
            for k, v in {
                "lr": args.lr,
                "weight_decay": args.weight_decay,
                "average_epochs": args.average_epochs,
                "long_average_epochs": args.long_average_epochs,
                "passes_per_position": args.passes_per_position,
                "num_epochs": args.epochs,
                "save_state_every": args.save_state_every,
                "sims": args.sims,
                "sampling_moves": args.sampling_moves,
                "margin_tau": args.margin_tau,
                "s8r12_starts": args.s8r12_starts,
                "dirichlet_epsilon": args.dirichlet_epsilon,
                "micro_solve_empties": args.micro_solve_empties,
            }.items()
            if v is not None
        }
        if args.save_state:
            override_changes["save_state"] = True
        if args.playout_cap is not None:
            if args.playout_cap.strip().lower() == "off":
                override_changes["pcr_prob"] = 1.0
                override_changes["pcr_fast_sims"] = 0
            else:
                prob_s, sep, fast_s = args.playout_cap.partition(":")
                if not sep:
                    raise SystemExit(
                        f"--playout-cap {args.playout_cap!r}: expected PROB:FAST or 'off'"
                    )
                override_changes["pcr_prob"] = float(prob_s)
                override_changes["pcr_fast_sims"] = int(fast_s)
        if args.move_temperature is not None:
            override_changes["move_temperature"] = (
                ""
                if args.move_temperature.strip().lower() == "off"
                else args.move_temperature.strip()
            )
        cli.set(args.run_id, changes, args.respawn, override_changes or None)
    elif args.command == "status":
        cli.status(args.run_id, args.json)
    elif args.command == "sync":
        cli.sync(args.run_id, args.dest, args.states)
    elif args.command == "stop":
        cli.stop(args.run_id, args.now)
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
