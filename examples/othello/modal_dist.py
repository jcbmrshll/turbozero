"""Launches and looks after a distributed actor-learner run on Modal: one GPU learner
(`modal_learner.py`) and N CPU self-play actors (`modal_actor.py`), talking over two Modal
Volumes v2 (see core/distributed/CONTRACT.md).

    uv run examples/othello/modal_dist.py up --run-id scan9x64-al-01 --gpu L40S --hours 12 \\
        --workers 8 --max-dollars 60 --watch -- --net resnet:9x64,... --epochs 300
    uv run examples/othello/modal_dist.py watch --run scan9x64-al-01
    uv run examples/othello/modal_dist.py scale --run scan9x64-al-01 --workers 16
    uv run examples/othello/modal_dist.py status --run scan9x64-al-01 [--json]
    uv run examples/othello/modal_dist.py sync --run scan9x64-al-01
    uv run examples/othello/modal_dist.py stop --run scan9x64-al-01 [--now]

`up` deploys the actors' app (`tz-al-actors-<run>`, donnager's self-play library built from a
local checkout as it is, so unpushed donnager commits run without a GitHub login; its HEAD, and
"+dirty" if it differs, is in the run's config as `code.donnager`), starts the learner
(`tz-al-learner-<run>`, built from this checkout's tracked files as they are: the code that runs
is the code here, pushed or not), spawns the workers, and keeps what it started in
`~/.local/state/turbozero-dist/<run>.json`. The run goes on without this machine, but
only `watch` (or any of `scale`, `status`... which do one pass of it) replaces actors: one on a
CPU that doesn't meet --cpu-req (`modal_hosts.WRONG_CPU`) at once, up to --rerolls times a slot;
one that dies (preempted, crashed) while the learner lives, up to --restarts times a slot.

A run stops on `stop`, at --max-dollars or --hours (spend estimated from `modal_spec`'s prices
and each call's time since it was spawned), or when its learner ends. Stopping writes
`control.stop` for the actors to flush their last games and leave; actors still there after
--stop-grace seconds are cancelled, and the learner after --learner-grace more. `stop --now`
cancels everything at once.

Under armada ($ARM_RUN_DIR set), `up --watch` and `watch` are the run: each pass copies the
learner's run files (`<run>/arm/` on the weights volume, see `modal_learner.container_main`) into
$ARM_RUN_DIR and writes a status line with the fleet's state and spend; they exit 0 when the
learner finished its epochs and non-zero otherwise (it failed or stopped early, or the run hit
--max-dollars or --hours), and SIGTERM or SIGHUP (armada cancelling the run) stops the run at
once, as `stop --now`. Anywhere, `watch` exits that way once the run has ended.

Orchestration (`Orchestrator`) only talks to Modal through a `Backend` and to the volumes
through `RunVolumes`, so the tests run it offline against fakes and local directories.
"""

from __future__ import annotations

import argparse
import fcntl
import io
import json
import os
import re
import signal
import subprocess
import sys
import time
from collections.abc import Callable, Generator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Protocol

import modal_learner
from modal_hosts import WRONG_CPU
from modal_spec import CORE_PER_SECOND, GIB_PER_SECOND, GPU_PER_SECOND

from core.distributed.contract import Control, WorkerStatus
from core.distributed.transport import LocalDirTransport
from core.monitoring import armlog

# this checkout, which the learner's image is built from
REPO = Path(__file__).resolve().parents[2]
STATE_DIR = Path.home() / ".local" / "state" / "turbozero-dist"
SYNC_ROOT = Path.home() / ".cache" / "turbozero" / "dist"
WEIGHTS_VOLUME = "tz-al-weights"
SHARDS_VOLUME = "tz-al-shards"
# where --donnager-dir looks when it isn't given, first found
DONNAGER_DIRS = (Path.home() / "repos" / "donnager",)
# Modal's limit on one call
MAX_CALL_HOURS = 24


def learner_app_name(run_id: str) -> str:
    return f"tz-al-learner-{run_id}"


def actors_app_name(run_id: str) -> str:
    return f"tz-al-actors-{run_id}"


# --- what a run is, and what it has started ---


@dataclass
class RunSpec:
    """A run's settings: sizes, limits and where its code comes from."""

    run_id: str
    gpu: str = "L40S"
    hours: float = 12.0
    learner_cpu: float = 8.0
    learner_mem: int = 64  # GiB
    worker_cpus: float = 8.0  # Modal's cpu: physical cores
    worker_mem: int = 4  # GiB
    worker_threads: int | None = None  # self-play threads an actor; None: worker_cpus'
    cpu_req: str | None = "avx512-vnni"
    max_dollars: float | None = None
    # containers on the wrong CPU a slot may start in a row before it's given up
    rerolls: int = 20
    # actors a slot may lose (died, preempted) before it's given up
    restarts: int = 10
    # after control.stop: seconds actors have to leave, then the learner more on top
    stop_grace_s: float = 180.0
    learner_grace_s: float = 600.0
    commit: str = ""  # of the code the learner runs: HEAD, "+dirty" if it differs
    donnager_dir: str | None = None
    donnager_commit: str | None = None
    # the donnager the actors are built from: donnager_dir's HEAD ("+dirty" if it differs),
    # or donnager_commit
    donnager_code: str = ""
    learner_args: list[str] = field(default_factory=list)
    weights_volume: str = WEIGHTS_VOLUME
    shards_volume: str = SHARDS_VOLUME

    def learner_dollars_per_s(self) -> float:
        return (
            GPU_PER_SECOND[self.gpu]
            + self.learner_cpu * CORE_PER_SECOND
            + self.learner_mem * GIB_PER_SECOND
        )

    def worker_dollars_per_s(self) -> float:
        return self.worker_cpus * CORE_PER_SECOND + self.worker_mem * GIB_PER_SECOND

    def threads(self) -> int:
        return self.worker_threads or max(1, round(self.worker_cpus))


@dataclass
class CallRecord:
    """One Modal call this run made: the learner, or an actor in a slot."""

    call_id: str
    kind: str  # "learner" or "actor"
    started: float
    dollars_per_s: float
    slot: int | None = None
    worker_id: str | None = None
    ended: float | None = None
    # "returned", "failed", "wrong_cpu" or "cancelled"
    outcome: str | None = None
    detail: str = ""
    cpu_model: str = ""

    def dollars(self, now: float) -> float:
        end = self.ended if self.ended is not None else now
        return max(0.0, end - self.started) * self.dollars_per_s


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
    """The run's state, saved after the block; one process at a time (watch, scale, stop)."""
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

    def get_control(self) -> Control | None: ...
    def put_control(self, control: Control) -> None: ...
    def list_worker_statuses(self) -> list[WorkerStatus]: ...
    def list_shards(self) -> list[str]: ...
    # files of the run's directory on the weights volume, under `prefix`: {relpath: size}
    def weights_files(self, prefix: str = "") -> dict[str, int]: ...
    def read_weights_file(self, relpath: str, start: int = 0) -> bytes | None: ...
    def download_weights_file(self, relpath: str, path: str | Path) -> bool: ...


class LocalVolumes(LocalDirTransport):
    """`RunVolumes` on local directories (`LocalDirTransport`'s layout): tests, local runs."""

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
        raw = self._read(self.weights, f"{self.run_id}/control.json")
        return Control.from_bytes(raw) if raw is not None else None

    def put_control(self, control: Control) -> None:
        with self.weights.batch_upload(force=True) as batch:
            batch.put_file(
                io.BytesIO(control.to_bytes()), f"{self.run_id}/control.json"
            )
        if control.stop:
            with self.shards.batch_upload(force=True) as batch:
                batch.put_file(io.BytesIO(b"stop\n"), f"{self.run_id}/stop")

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
        raw = self._read(self.weights, f"{self.run_id}/{relpath}")
        return raw[start:] if raw is not None else None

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

    def spawn_actor(self, spec: RunSpec, worker_id: str) -> str:
        """Spawns one actor call named `worker_id`; its call id."""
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
        # {app id: name} of the apps this process deployed
        self._deployed: dict[str, str] = {}

    def deploy_actors(self, spec: RunSpec) -> str:
        import modal

        # modal_actor builds its image when imported, from these
        if spec.donnager_dir:
            os.environ["TZ_DONNAGER_DIR"] = spec.donnager_dir
        elif spec.donnager_commit:
            os.environ.pop("TZ_DONNAGER_DIR", None)
            os.environ["TZ_DONNAGER_COMMIT"] = spec.donnager_commit
        import modal_actor

        name = actors_app_name(spec.run_id)
        with modal.enable_output():
            modal_actor.app.deploy(name=name)
        app_id = modal_actor.app.app_id or name
        self._deployed[app_id] = name
        return app_id

    def launch_learner(self, spec: RunSpec) -> tuple[str, str]:
        import modal

        keep = code_paths(REPO)
        image = (
            modal.Image.debian_slim(python_version="3.12")
            .apt_install("git", "g++")
            .pip_install("uv")
            # no GPU ("CPU": a tiny net, to try the harness out): JAX on the CPU
            .env({"JAX_PLATFORMS": "cpu"} if spec.gpu == "CPU" else {})
            # the dependencies first, a layer that only changes with the lock
            .add_local_file(REPO / "pyproject.toml", "/src/pyproject.toml", copy=True)
            .add_local_file(REPO / "uv.lock", "/src/uv.lock", copy=True)
            .run_commands(
                "cd /src && uv sync --frozen --extra cuda --no-install-project"
            )
            .add_local_dir(
                REPO, "/src", copy=True, ignore=lambda p: _relative(p) not in keep
            )
            .run_commands("cd /src && uv sync --frozen --extra cuda")
            .add_local_file(
                Path(modal_learner.__file__).resolve(), "/root/modal_learner.py"
            )
        )
        weights = modal.Volume.from_name(
            spec.weights_volume, create_if_missing=True, version=2
        )
        shards = modal.Volume.from_name(
            spec.shards_volume, create_if_missing=True, version=2
        )
        app = modal.App(learner_app_name(spec.run_id))
        function = app.function(
            image=image,
            gpu=None if spec.gpu == "CPU" else spec.gpu,
            cpu=spec.learner_cpu,
            memory=spec.learner_mem * 1024,
            volumes={
                modal_learner.WEIGHTS_MOUNT: weights,
                modal_learner.SHARDS_MOUNT: shards,
            },
            timeout=int(min(spec.hours, MAX_CALL_HOURS) * 3600),
            # a preempted or crashed learner starts again from its newest saved state
            retries=modal.Retries(max_retries=3, initial_delay=30.0),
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

    def spawn_actor(self, spec: RunSpec, worker_id: str) -> str:
        call = self._actor_fn(spec).spawn(
            spec.run_id, spec.cpu_req, threads=spec.threads(), worker_id=worker_id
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
        # (its calls are cancelled already: this tidies up.) An app this process deployed is
        # stopped through the SDK, which needs nothing from an environment armada has removed
        # by then; any other with `modal app stop`, which may be gone with it (a cancelled
        # learner's app stops by itself).
        import modal

        if name := self._deployed.get(app_id):
            try:
                modal.App.lookup(name).stop()
            except Exception as error:  # noqa: BLE001 - the CLI then
                print(f"stopping {name}: {error!r}", flush=True)
            else:
                return
        try:
            subprocess.run(
                ["modal", "app", "stop", "--yes", app_id],
                check=False,
                capture_output=True,
                timeout=60,
            )
        except (OSError, subprocess.SubprocessError):
            pass

    def volumes(self, spec: RunSpec) -> RunVolumes:
        return ModalVolumes(spec.run_id, spec.weights_volume, spec.shards_volume)


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *args], capture_output=True, text=True, check=True
    ).stdout


def code_paths(repo: Path) -> set[str]:
    """What of `repo` the learner's image takes: its tracked files as they are in the working
    tree, and the directories holding them (relative paths)."""
    keep = set()
    for name in _git(repo, "ls-files", "-z").split("\0"):
        if name:
            keep.add(name)
            keep.update(str(parent) for parent in Path(name).parents if parent.parts)
    return keep


def _relative(path: Path) -> str:
    """`path` relative to the repo, as Modal's `ignore` may get it either way."""
    return str(path.relative_to(REPO) if path.is_absolute() else path)


def code_commit(repo: Path) -> str:
    """The commit the learner's code is: HEAD, with "+dirty" if a tracked file differs."""
    head = _git(repo, "rev-parse", "HEAD").strip()
    dirty = _git(repo, "status", "--porcelain", "--untracked-files=no").strip()
    return head + ("+dirty" if dirty else "")


def donnager_code(checkout: Path) -> str:
    """What donnager a local checkout is: `code_commit`'s, or, outside git, a note saying so."""
    try:
        return code_commit(checkout)
    except (OSError, subprocess.CalledProcessError):
        return f"{checkout} (not a git checkout)"


def learner_argv(spec: RunSpec) -> list[str]:
    """`modal_learner.py learn`'s arguments in the container: the run's, on the volumes."""
    return [
        "--run-id",
        spec.run_id,
        *spec.learner_args,
        "--code",
        f"turbozero={spec.commit}",
        "--code",
        f"donnager={spec.donnager_code}",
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


@dataclass
class RunStatus:
    """A look at a run: the volumes' side (control, heartbeats, shards) and, with its local
    state, the calls' side (workers, spend)."""

    run_id: str
    at: float
    version: int | None = None
    paused: bool | None = None
    stop: bool | None = None
    learner: str = "?"
    target_workers: int | None = None
    live_workers: int | None = None
    retired_slots: int = 0
    wrong_cpu: int = 0  # containers that landed on another CPU so far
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
) -> RunStatus:
    """Sums the heartbeats of the workers that are there: those with a live call, given the
    run's state, else those heard from in the last `stale_s` seconds."""
    if state is not None:
        live = {rec.worker_id for rec in state.live_actors()}
        current = [hb for hb in heartbeats if hb.worker_id in live]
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
        status.target_workers = state.target_workers
        status.live_workers = len(state.live_actors())
        status.retired_slots = sum(slot.retired is not None for slot in state.slots)
        status.wrong_cpu = sum(
            rec.outcome == "wrong_cpu" for rec in state.calls.values()
        )
        status.dollars_per_hour = state.dollars_per_hour()
        status.dollars_spent = state.dollars_spent(now)
        status.hours = (now - state.created) / 3600
        status.stopping = state.stop_reason if state.stop_requested else None
        status.finished = state.finished is not None
    return status


def read_status(
    volumes: RunVolumes, now: float, state: RunState | None = None
) -> RunStatus:
    return aggregate_status(
        volumes.run_id,
        now,
        volumes.get_control(),
        volumes.list_worker_statuses(),
        len(volumes.list_shards()),
        state,
    )


def _si(x: float) -> str:
    for scale, suffix in ((1e9, "G"), (1e6, "M"), (1e3, "k")):
        if abs(x) >= scale:
            return f"{x / scale:.2f}{suffix}"
    return f"{x:.1f}"


def format_status(status: RunStatus) -> str:
    """One line: what `watch` prints each poll."""
    parts = [time.strftime("%H:%M:%S", time.localtime(status.at)), status.run_id]
    if status.version is not None:
        parts.append(f"v{status.version}" + (" paused" if status.paused else ""))
    else:
        parts.append("no control yet")
    if status.hours is not None:
        parts.append(f"{status.hours:.2f}h learner {status.learner}")
    workers = f"workers {status.reporting}"
    if status.live_workers is not None:
        workers += f"/{status.live_workers} live/{status.target_workers}"
    if status.workers_by_cpu:
        workers += (
            " ("
            + ", ".join(f"{m}: {n}" for m, n in status.workers_by_cpu.items())
            + ")"
        )
    parts.append(workers)
    if status.wrong_cpu or status.retired_slots:
        parts.append(
            f"wrong cpu {status.wrong_cpu}, slots given up {status.retired_slots}"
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


def arm_status(learner: str | None, status: RunStatus, spec: RunSpec) -> str:
    """The run's status line under armada: the learner's own (what it is doing, or how it
    ended), then the fleet's workers, self-play rate, spend and time against the limits."""
    parts = [learner or f"learner {status.learner}"]
    parts.append(f"workers {status.live_workers} of {status.target_workers}")
    parts.append(f"{status.games_per_s:.1f} games/s")
    spent = f"${status.dollars_spent or 0:.2f}"
    if spec.max_dollars is not None:
        spent += f" of ${spec.max_dollars:.2f}"
    parts.append(f"{spent} at ${status.dollars_per_hour or 0:.2f}/h")
    parts.append(f"{status.hours or 0:.2f} of {spec.hours:g} h")
    if status.finished:
        parts.append(f"ended: {status.stopping}")
    elif status.stopping:
        parts.append(f"stopping: {status.stopping}")
    return " | ".join(parts)


def exit_code(state: RunState) -> int:
    """0 if the run's learner finished its epochs (its call returned "finished: ..."), else 1."""
    learner = state.learner()
    finished = (
        learner is not None
        and learner.outcome == "returned"
        and learner.detail.startswith("finished")
    )
    return 0 if finished else 1


# --- the orchestrator ---


def wrong_cpu_model(value: Any) -> str | None:
    """The CPU model an actor on the wrong CPU said it had, or None if it didn't say that."""
    if isinstance(value, str) and value.startswith(WRONG_CPU):
        return value.removeprefix(WRONG_CPU).rsplit(" in ", 1)[0]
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
        log: Callable[[str], None] = lambda line: print(line, flush=True),
    ):
        self.state = state
        self.backend = backend
        self.volumes = volumes
        self.clock = clock
        self._log = log

    @property
    def spec(self) -> RunSpec:
        return self.state.spec

    def log(self, text: str) -> None:
        self._log(f"[{self.state.run_id}] {text}")

    # starting

    def launch(self) -> None:
        """Deploys the actors' app, starts the learner, then the workers. A learner that won't
        start takes the actors' app down with it."""
        s, spec = self.state, self.spec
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
        self.log(f"learner: app {s.learner_app_id}, call {call_id}, {spec.gpu}")
        self.reconcile()

    def _spawn(self, slot: Slot) -> bool:
        s = self.state
        worker_id = f"w{s.next_worker:04d}"
        try:
            call_id = self.backend.spawn_actor(self.spec, worker_id)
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
            and learner is not None
            and learner.ended is None
        )

    def reconcile(self) -> None:
        """Makes the slots the target's number, each with a call unless it's given up: excess
        slots are retired empty/unlanded first, then youngest calls first (preserving landed
        workers), cancelled gently so they flush."""
        s = self.state
        if not self.accepting_workers():
            return

        def _drop_rank(i: int) -> tuple[int, float, int]:
            sl = s.slots[i]
            if sl.call_id is None:
                return (2, 0.0, sl.index)
            return (1, s.calls[sl.call_id].started, sl.index)

        while len(s.slots) > s.target_workers:
            slot = s.slots.pop(max(range(len(s.slots)), key=_drop_rank))
            if slot.call_id is not None:
                rec = s.calls[slot.call_id]
                self._cancel(rec, terminate=False)
                self.log(f"slot {slot.index}: {rec.worker_id} cancelled (scaled down)")
        while len(s.slots) < s.target_workers:
            next_idx = max((sl.index for sl in s.slots), default=-1) + 1
            s.slots.append(Slot(next_idx))
        spawned = []
        for slot in s.slots:
            if slot.call_id is None and slot.retired is None:
                if not self._spawn(slot):
                    break
                spawned.append(s.calls[slot.call_id or ""].worker_id or "")
        if spawned:
            self.log(f"spawned {', '.join(spawned)}")

    def scale(self, workers: int) -> None:
        """A new target for the workers; given-up slots get another chance."""
        if workers < 0:
            raise ValueError(f"workers must be >= 0, got {workers}")
        s = self.state
        self.log(f"workers: {s.target_workers} -> {workers}")
        s.target_workers = workers
        for slot in s.slots:
            slot.retired, slot.rerolls, slot.restarts = None, 0, 0
        self.tick()

    # watching

    def _slot(self, index: int | None) -> Slot | None:
        for slot in self.state.slots:
            if slot.index == index:
                return slot
        return None

    def _ended(self, rec: CallRecord, result: CallResult) -> None:
        s, spec = self.state, self.spec
        rec.ended = self.clock()
        model = wrong_cpu_model(result.value)
        if result.error is not None:
            rec.outcome, rec.detail = "failed", result.error
        elif model is not None:
            rec.outcome, rec.detail, rec.cpu_model = (
                "wrong_cpu",
                str(result.value),
                model,
            )
        else:
            value = result.value
            text = value if isinstance(value, str) else repr(value)
            rec.outcome, rec.detail = "returned", text[-500:]
        if rec.kind == "learner":
            self.log(f"learner {rec.outcome}: {rec.detail}")
            return
        slot = self._slot(rec.slot)
        if slot is None or slot.call_id != rec.call_id:
            return
        slot.call_id = None
        if model is not None:
            slot.rerolls += 1
            if slot.rerolls > spec.rerolls:
                slot.retired = f"{slot.rerolls} containers on the wrong CPU"
                self.log(f"slot {slot.index}: {model}, giving up: {slot.retired}")
            return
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

    def tick(self) -> None:
        """One pass: every live call polled and handled, limits checked, then either the slots
        filled or the stop driven on."""
        s = self.state
        if s.finished is not None:
            return
        for rec in s.live_calls():
            result = self.backend.poll(rec.call_id)
            if result.done:
                self._ended(rec, result)
        control = self.volumes.get_control()
        if s.stop_requested is None:
            reason = self.limit_reached(control)
            if reason is not None:
                self.request_stop(reason)
                return
            self.reconcile()
        else:
            self._drive_stop(control)

    # stopping

    def _write_stop(self, control: Control | None) -> None:
        if control is None:
            control = Control(run_id=self.state.run_id)
        self.volumes.put_control(replace(control, stop=True, updated_at=time.time()))

    def request_stop(self, reason: str, now: bool = False) -> None:
        """Tells the actors (and a learner that listens) to stop, through `control.stop`; with
        `now`, cancels every call first."""
        s = self.state
        if s.stop_requested is None:
            s.stop_requested, s.stop_reason = self.clock(), reason
            self.log(f"stopping: {reason}")
        if now:
            for rec in s.live_calls():
                self._cancel(rec, terminate=True)
            self.log("every call cancelled")
        control = self.volumes.get_control()
        if control is None or not control.stop:
            self._write_stop(control)
        self._drive_stop(self.volumes.get_control())

    def _drive_stop(self, control: Control | None) -> None:
        """Keeps `control.stop` set (a learner publishing weights may write over it), cancels
        what's still there after its grace, and closes the run once nothing is."""
        s, spec = self.state, self.spec
        assert s.stop_requested is not None
        waited = self.clock() - s.stop_requested
        if control is None or not control.stop:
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
                    self.backend.stop_app(app_id)
            s.finished = self.clock()
            self.log(
                f"finished ({s.stop_reason}): ${s.dollars_spent(s.finished):.2f} spent"
            )

    def status(self) -> RunStatus:
        return read_status(self.volumes, self.clock(), self.state)


# --- sync ---


def sync_run(
    volumes: RunVolumes, dest: Path, sync_state: Path, *, states: bool = False
) -> list[str]:
    """Brings the run's checkpoints (without the learner's whole saved states unless `states`)
    and control.json to `dest`, each file again only when its size has changed. A line per
    file brought."""
    record = json.loads(sync_state.read_text()) if sync_state.exists() else {}
    files: dict[str, int] = record.setdefault("files", {})
    out = []
    for rel, size in sorted(volumes.weights_files("").items()):
        if rel != "control.json" and not rel.startswith("checkpoints/"):
            continue
        # (control.json changes in place, the same size)
        if rel != "control.json" and files.get(rel) == size:
            continue
        if not states and re.fullmatch(r"state-\d+\.npz", rel.rsplit("/", 1)[-1]):
            continue
        if volumes.download_weights_file(rel, dest / rel):
            if rel not in files or (rel != "control.json" and files.get(rel) != size):
                out.append(f"{dest / rel}")
            files[rel] = size
    sync_state.parent.mkdir(parents=True, exist_ok=True)
    sync_state.write_text(json.dumps(record))
    return out


# --- the CLI ---


def default_donnager_dir() -> str | None:
    for path in DONNAGER_DIRS:
        if (path / "Makefile").exists():
            return str(path)
    return None


def spec_from_args(args: argparse.Namespace, learner_args: list[str]) -> RunSpec:
    if args.gpu not in GPU_PER_SECOND:
        raise SystemExit(f"--gpu is one of {', '.join(GPU_PER_SECOND)}")
    if "--run-id" in learner_args:
        raise SystemExit("--run-id goes before --, not after")
    donnager_dir = args.donnager_dir
    if donnager_dir is None and args.donnager_commit is None:
        donnager_dir = default_donnager_dir()
        if donnager_dir is None:
            raise SystemExit(
                "no donnager checkout found: --donnager-dir or --donnager-commit"
            )
    if donnager_dir is not None:
        donnager_dir = str(Path(donnager_dir).expanduser().resolve())
        if not (Path(donnager_dir) / "Makefile").exists():
            raise SystemExit(f"{donnager_dir} isn't a donnager checkout")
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
        max_dollars=args.max_dollars,
        rerolls=args.rerolls,
        restarts=args.restarts,
        stop_grace_s=args.stop_grace,
        learner_grace_s=args.learner_grace,
        commit=args.commit,
        donnager_dir=donnager_dir,
        donnager_commit=args.donnager_commit if donnager_dir is None else None,
        donnager_code=(
            donnager_code(Path(donnager_dir))
            if donnager_dir is not None
            else args.donnager_commit or ""
        ),
        learner_args=learner_args,
        weights_volume=args.weights_volume,
        shards_volume=args.shards_volume,
    )


# what Modal's SDK imports only when a stop first needs it (volume uploads)
LAZY_MODAL_MODULES = (
    "aiohttp",
    "ipaddress",
    "psutil",
    "modal._utils.bytes_io_segment_payload",
)


def ready_to_stop_without_environment() -> None:
    """Makes ready for a stop after armada has removed the run's environment (it does as soon
    as it cancels the run): imports now what Modal's SDK would import only then, and points TLS
    at a copy of certifi's CA bundle outside the environment, for new connections."""
    import importlib

    for name in LAZY_MODAL_MODULES:
        try:
            importlib.import_module(name)
        except ImportError:
            pass
    try:
        import certifi
    except ImportError:
        return
    import tempfile

    with open(certifi.where(), "rb") as f:
        bundle = f.read()
    fd, path = tempfile.mkstemp(prefix="tz-dist-ca-", suffix=".pem")
    with os.fdopen(fd, "wb") as f:
        f.write(bundle)
    os.environ["SSL_CERT_FILE"] = os.environ["REQUESTS_CA_BUNDLE"] = path


class Cli:
    """The subcommands, with what they reach outside injected: Modal (`make_backend`), the
    state's directory, the clock."""

    def __init__(
        self,
        make_backend: Callable[[], Backend] = ModalBackend,
        state_dir: Path = STATE_DIR,
        clock: Callable[[], float] = time.time,
        sleep: Callable[[float], None] = time.sleep,
        out: Callable[[str], None] = lambda line: print(line, flush=True),
        exit: Callable[[int], Any] = os._exit,
    ):
        self.make_backend = make_backend
        self.state_dir = state_dir
        self.clock = clock
        self.sleep = sleep
        self.out = out
        self._backend: Backend | None = None
        self.exit = exit
        # the signal that cancelled the run (under armada), once one has
        self.cancelled: int | None = None
        # under armada: the run being watched, and whether it's still being launched
        self._watching: Orchestrator | None = None
        self._launching = False
        # the learner's status as last read (a read may find none for a moment)
        self._learner_status: str | None = None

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
            log=lambda line: self.out(line),  # (`catch_cancel` may replace `out`)
        )

    @contextmanager
    def run(self, run_id: str) -> Generator[Orchestrator]:
        with locked_state(run_id, self.state_dir) as state:
            yield self.orchestrator(state)

    def catch_cancel(self, run_id: str) -> None:
        """Under armada: SIGTERM or SIGHUP (armada cancelling the run kills its terminal) stops
        the run at once, as `stop --now`, from the handler, and exits 128 + the signal. armada
        removes the run's directory and environment right after, so the stop doesn't wait for
        the main loop, needs nothing more it hasn't imported, and logs to the state's directory
        (`<run>.log`) rather than to a terminal that is gone. A signal while the run is being
        launched waits for the launch to finish, so nothing it starts is left untracked."""

        def cancel(signum: int, _frame: Any) -> None:
            if self.cancelled is not None:
                return
            self.cancelled = signum
            out = self.out
            log = self.state_dir / f"{run_id}.log"

            def to_log(line: str) -> None:
                try:
                    with open(log, "a") as f:
                        f.write(f"{time.strftime('%F %T')} {line}\n")
                except OSError:
                    pass
                try:
                    out(line)
                except OSError:
                    pass

            self.out = to_log
            if signum == signal.SIGHUP:
                sys.stdout = sys.stderr = open(os.devnull, "w")  # noqa: SIM115
            if not self._launching:
                self.exit(self._stop_now(run_id, signum))

        ready_to_stop_without_environment()
        for sig in (signal.SIGTERM, signal.SIGHUP):
            signal.signal(sig, cancel)

    def up(self, args: argparse.Namespace, learner_args: list[str]) -> int:
        if state_path(args.run_id, self.state_dir).exists():
            raise SystemExit(f"run {args.run_id} exists: pick another --run-id")
        args.commit = code_commit(REPO)
        spec = spec_from_args(args, learner_args)
        modal_learner.learn_parser().parse_args(learner_argv(spec))
        state = RunState(spec, args.workers, self.clock())
        orch = self.orchestrator(state)
        if orch.volumes.get_control() is not None:
            self.out(
                f"{spec.run_id} has a control.json already: the learner resumes it"
            )
        save_state(state, self.state_dir)
        if args.watch and os.environ.get("ARM_RUN_DIR"):
            self._launching = True
            self.catch_cancel(spec.run_id)
        armlog.status(f"launching: building images, {spec.commit[:12]}")
        try:
            orch.launch()
        except BaseException:
            # nothing of it runs (see `Orchestrator.launch`): the run id is free again
            state_path(spec.run_id, self.state_dir).unlink()
            raise
        finally:
            self._launching = False
        save_state(state, self.state_dir)
        if args.watch:
            return self.watch(spec.run_id, args.poll, args.sync_every)
        return 0

    def _pause(self, seconds: float) -> None:
        """Sleeps `seconds`, in steps short enough to see a cancel soon."""
        end = self.clock() + seconds
        while self.cancelled is None and (left := end - self.clock()) > 0:
            self.sleep(min(left, 1.0))

    def _follow(self, orch: Orchestrator, status: RunStatus) -> None:
        """Under armada, copies the learner's run files into $ARM_RUN_DIR and writes the run's
        status line (`arm_status`)."""
        if not os.environ.get("ARM_RUN_DIR"):
            return
        volumes = orch.volumes
        try:
            learner = armlog.copy_remote(
                lambda name, start: volumes.read_weights_file(f"arm/{name}", start)
            )
        except Exception as error:  # noqa: BLE001 - Modal away: the next pass copies it
            self.out(f"[{orch.state.run_id}] copying the run's files failed: {error!r}")
            learner = None
        self._learner_status = learner or self._learner_status
        armlog.status(arm_status(self._learner_status, status, orch.spec))

    def _stop_now(self, run_id: str, signum: int) -> int:
        """Stops a cancelled run at once (`stop --now`): the run being watched as it stands in
        memory, else as saved. Returns the exit status the signal gives."""
        self.out(f"[{run_id}] signal {signum}: stopping the run now")
        orch = self._watching
        if orch is None:
            orch = self.orchestrator(load_state(run_id, self.state_dir))
        try:
            orch.request_stop(f"cancelled (signal {signum})", now=True)
        except Exception as error:  # noqa: BLE001 - its calls are cancelled first
            self.out(f"[{run_id}] stopping: {error!r}")
        finally:
            save_state(orch.state, self.state_dir)
        return 128 + signum

    def watch(self, run_id: str, poll: float, sync_every: float = 0.0) -> int:
        """Keeps the run going until it ends (see the module); its exit status."""
        if os.environ.get("ARM_RUN_DIR") and self.cancelled is None:
            self.catch_cancel(run_id)
        last_sync = -float("inf")
        while True:
            if self.cancelled is not None:  # it came while launching
                return self._stop_now(run_id, self.cancelled)
            try:
                with self.run(run_id) as orch:
                    self._watching = orch
                    orch.tick()
                    status = orch.status()
                    state = orch.state
                    self._follow(orch, status)
            except SystemExit:
                raise
            except Exception as error:  # noqa: BLE001 - Modal away: the next poll tries again
                self.out(f"[{run_id}] poll failed: {error!r}")
                self._pause(poll)
                continue
            self.out(format_status(status))
            finished = state.finished is not None
            if sync_every and (finished or self.clock() - last_sync >= sync_every):
                last_sync = self.clock()
                try:
                    self._sync(state, None, states=False)
                except Exception as error:  # noqa: BLE001 - Modal away: the next sync
                    self.out(f"[{run_id}] sync failed: {error!r}")
            if finished:
                return exit_code(state)
            self._pause(poll)

    def scale(self, run_id: str, workers: int) -> None:
        with self.run(run_id) as orch:
            orch.scale(workers)
            self.out(format_status(orch.status()))

    def status(self, run_id: str, as_json: bool) -> None:
        if state_path(run_id, self.state_dir).exists():
            with self.run(run_id) as orch:
                orch.tick()
                status = orch.status()
        else:  # a run started elsewhere: the volumes' side only
            volumes = self.backend.volumes(RunSpec(run_id))
            status = read_status(volumes, self.clock())
        self.out(
            json.dumps(asdict(status), indent=1) if as_json else format_status(status)
        )

    def stop(self, run_id: str, now: bool) -> None:
        with self.run(run_id) as orch:
            orch.tick()
            orch.request_stop("asked to stop", now=now)

    def _sync(self, state: RunState, dest: Path | None, states: bool) -> None:
        run_id = state.run_id
        lines = sync_run(
            self.backend.volumes(state.spec),
            dest or SYNC_ROOT / run_id,
            self.state_dir / f"{run_id}.sync.json",
            states=states,
        )
        for line in lines:
            self.out(f"[{run_id}] {line}")

    def sync(self, run_id: str, dest: Path | None, states: bool) -> None:
        if state_path(run_id, self.state_dir).exists():
            state = load_state(run_id, self.state_dir)
        else:
            state = RunState(RunSpec(run_id), 0, self.clock())
        self._sync(state, dest, states)


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Distributed actor-learner runs on Modal.")
    commands = p.add_subparsers(dest="command", required=True)

    up = commands.add_parser("up", help="start a run; the learner's arguments after --")
    up.add_argument("--run-id", required=True)
    up.add_argument("--gpu", default="L40S", help=", ".join(GPU_PER_SECOND))
    up.add_argument("--hours", type=float, default=12.0, help="the run's limit")
    up.add_argument("--learner-cpu", type=float, default=8.0, help="physical cores")
    up.add_argument("--learner-mem", type=int, default=64, help="GiB")
    up.add_argument("--workers", type=int, default=4)
    up.add_argument("--worker-cpus", type=float, default=8.0, help="physical cores")
    up.add_argument("--worker-mem", type=int, default=4, help="GiB")
    up.add_argument("--worker-threads", type=int, default=None)
    up.add_argument(
        "--cpu-req", default="avx512-vnni", help="hardware.fits'; '' for any"
    )
    up.add_argument("--max-dollars", type=float, default=None)
    up.add_argument("--rerolls", type=int, default=RunSpec.rerolls)
    up.add_argument("--restarts", type=int, default=RunSpec.restarts)
    up.add_argument("--stop-grace", type=float, default=RunSpec.stop_grace_s)
    up.add_argument("--learner-grace", type=float, default=RunSpec.learner_grace_s)
    source = up.add_mutually_exclusive_group()
    source.add_argument(
        "--donnager-dir",
        default=None,
        help=f"a local checkout (default the first of {', '.join(map(str, DONNAGER_DIRS))})",
    )
    source.add_argument("--donnager-commit", default=None, help="from GitHub instead")
    up.add_argument("--weights-volume", default=WEIGHTS_VOLUME)
    up.add_argument("--shards-volume", default=SHARDS_VOLUME)
    up.add_argument("--watch", action="store_true")

    watch = commands.add_parser(
        "watch", help="keep a run going: replace actors, limits"
    )
    scale = commands.add_parser("scale", help="change the number of workers")
    scale.add_argument("--workers", type=int, required=True)
    status = commands.add_parser("status", help="what a run is doing")
    status.add_argument("--json", action="store_true")
    sync = commands.add_parser("sync", help="bring checkpoints here")
    sync.add_argument(
        "--dest", type=Path, default=None, help=f"default {SYNC_ROOT}/<run>"
    )
    sync.add_argument(
        "--states", action="store_true", help="the learner's saved states too"
    )
    stop = commands.add_parser("stop", help="stop a run")
    stop.add_argument("--now", action="store_true", help="cancel every call at once")
    for sub in (watch, scale, status, sync, stop):
        sub.add_argument("--run", required=True)
    for sub in (up, watch):
        sub.add_argument("--poll", type=float, default=10.0, help="seconds")
        sub.add_argument(
            "--sync-every", type=float, default=120.0, help="seconds; 0 for never"
        )
    return p


def main(argv: list[str] | None = None, cli: Cli | None = None) -> int:
    """Runs a subcommand; its exit status (`up --watch` and `watch`: see the module)."""
    argv = list(sys.argv[1:] if argv is None else argv)
    learner_args: list[str] = []
    if "--" in argv:
        split = argv.index("--")
        argv, learner_args = argv[:split], argv[split + 1 :]
    args = parser().parse_args(argv)
    cli = cli or Cli()
    if args.command == "up":
        return cli.up(args, learner_args)
    if learner_args:
        raise SystemExit("only up takes arguments after --")
    if args.command == "watch":
        return cli.watch(args.run, args.poll, args.sync_every)
    if args.command == "scale":
        cli.scale(args.run, args.workers)
    elif args.command == "status":
        cli.status(args.run, args.json)
    elif args.command == "sync":
        cli.sync(args.run, args.dest, args.states)
    elif args.command == "stop":
        cli.stop(args.run, args.now)
    return 0


if __name__ == "__main__":
    sys.exit(main())
