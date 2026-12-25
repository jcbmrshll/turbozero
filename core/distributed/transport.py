"""Transport abstraction for actor-learner runs: local directories (tests) and Modal Volumes v2.

Two-volume design (`weights_vol` + `shards_vol`):
- `weights_vol`: 1 writer (learner), N readers (actors). Holds `control.json`, `weights/v*.npz`,
  and learner checkpoints.
- `shards_vol`: N writers (actors), 1 reader (learner). Holds immutable `shards/<worker>/<seq>.tzs.zst`
  and `workers/<worker>.json`.

Keeping the two volumes separate guarantees that committing a shard on `shards_vol` never races
with `weights_vol.reload()`, and that `reload()` is only ever called with zero open file handles.
"""

from __future__ import annotations

import os
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol

from core.distributed.contract import (
    Control,
    ControlUnreadable,
    LiveOverride,
    WorkerStatus,
    weights_relpath,
)


def _atomic_write(path: Path, data: bytes) -> None:
    """Writes `data` to `path` via a sibling temp file + `os.replace`, closing the fd before return."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


class Transport(Protocol):
    """Shared storage operations for one run (`run_id`)."""

    run_id: str

    # --- Weights & control (weights_vol) ---
    def reload_weights(self) -> None: ...
    def commit_weights(self) -> None: ...
    def put_weights(self, version: int, data: bytes) -> str: ...
    def get_weights(self, relpath: str) -> bytes | None: ...
    def weights_local_path(self, relpath: str) -> Path: ...
    def put_control(self, control: Control) -> None: ...
    def get_control(self) -> Control | None:
        """`control.json`, or None if there is none yet. Raises `ControlUnreadable` if it's
        there but can't be read: the caller skips what depends on it for that pass."""
        ...

    # --- Shards & worker heartbeats (shards_vol) ---
    def reload_shards(self) -> None: ...
    def commit_shards(self) -> None: ...
    def put_shard(
        self,
        worker_id: str,
        seq: int,
        data: bytes,
        status: WorkerStatus | None = None,
    ) -> str: ...
    def list_shards(self) -> list[str]: ...
    def get_shard(self, relpath: str) -> bytes | None: ...
    def delete_shards(self, relpaths: list[str]) -> int: ...
    def put_worker_status(self, status: WorkerStatus) -> None: ...
    def list_worker_statuses(self) -> list[WorkerStatus]: ...
    def put_stop_signal(self) -> None: ...
    def has_stop_signal(self) -> bool: ...
    def put_override(self, override: LiveOverride) -> None: ...
    def get_override(self) -> LiveOverride | None: ...


class LocalDirTransport:
    """Plain local filesystem transport for offline unit tests and local E2E runs.

    Uses two separate subdirectories (`weights_root` and `shards_root`) to mirror the two-volume
    Modal layout exactly.

    `get_control` reads `control.json` up to `control_reads` times, `control_retry_s` apart
    (slept with `sleep`), before it gives up on one it can't parse.
    """

    def __init__(
        self,
        run_id: str,
        weights_root: str | Path,
        shards_root: str | Path | None = None,
        control_reads: int = 3,
        control_retry_s: float = 1.0,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self.run_id = run_id
        self.control_reads = control_reads
        self.control_retry_s = control_retry_s
        self.sleep = sleep
        self.weights_dir = Path(weights_root) / run_id
        self.shards_dir = (
            Path(shards_root) / run_id
            if shards_root is not None
            else Path(weights_root) / f"{run_id}-shards"
        )
        self.weights_dir.mkdir(parents=True, exist_ok=True)
        self.shards_dir.mkdir(parents=True, exist_ok=True)

    # No-ops locally; overridden by ModalVolumeTransport.
    def reload_weights(self) -> None:
        pass

    def commit_weights(self) -> None:
        pass

    def reload_shards(self) -> None:
        pass

    def commit_shards(self) -> None:
        pass

    def weights_local_path(self, relpath: str) -> Path:
        return self.weights_dir / relpath

    def put_weights(self, version: int, data: bytes) -> str:
        rel = weights_relpath(version)
        _atomic_write(self.weights_dir / rel, data)
        return rel

    def get_weights(self, relpath: str) -> bytes | None:
        path = self.weights_dir / relpath
        try:
            return path.read_bytes()
        except FileNotFoundError:
            return None

    def put_control(self, control: Control) -> None:
        _atomic_write(self.weights_dir / "control.json", control.to_bytes())

    def get_control(self) -> Control | None:
        """`control.json`, None if it doesn't exist. One that's empty, holds NULs or doesn't
        parse is read again (on Modal, a file can show at its size before its bytes arrive),
        and still so after `control_reads` reads, raises `ControlUnreadable`."""
        path = self.weights_dir / "control.json"
        problem = ""
        for read in range(self.control_reads):
            if read:
                self.sleep(self.control_retry_s)
                self.reload_weights()
            try:
                raw = path.read_bytes()
            except FileNotFoundError:
                return None
            if not raw:
                problem = "empty"
            elif b"\0" in raw:
                problem = f"NULs in its {len(raw)} bytes"
            else:
                try:
                    return Control.from_bytes(raw)
                except (ValueError, KeyError, TypeError) as e:
                    problem = repr(e)
        raise ControlUnreadable(f"{path} after {self.control_reads} reads: {problem}")

    def put_shard(
        self,
        worker_id: str,
        seq: int,
        data: bytes,
        status: WorkerStatus | None = None,
    ) -> str:
        rel = f"shards/{worker_id}/{seq:06d}.tzs.zst"
        _atomic_write(self.shards_dir / rel, data)
        if status is not None:
            _atomic_write(
                self.shards_dir / "workers" / f"{worker_id}.json",
                status.to_bytes(),
            )
        return rel

    def list_shards(self) -> list[str]:
        root = self.shards_dir / "shards"
        if not root.is_dir():
            return []
        found: list[str] = []
        for entry in sorted(root.iterdir()):
            if not entry.is_dir():
                continue
            for f in sorted(entry.iterdir()):
                if f.name.endswith(".tzs.zst") and not f.name.startswith("."):
                    found.append(f"shards/{entry.name}/{f.name}")
        return found

    def get_shard(self, relpath: str) -> bytes | None:
        path = self.shards_dir / relpath
        try:
            return path.read_bytes()
        except FileNotFoundError:
            return None

    def delete_shards(self, relpaths: list[str]) -> int:
        deleted = 0
        for rel in relpaths:
            try:
                (self.shards_dir / rel).unlink()
                deleted += 1
            except FileNotFoundError:
                pass
        return deleted

    def put_worker_status(self, status: WorkerStatus) -> None:
        _atomic_write(
            self.shards_dir / "workers" / f"{status.worker_id}.json",
            status.to_bytes(),
        )

    def list_worker_statuses(self) -> list[WorkerStatus]:
        root = self.shards_dir / "workers"
        if not root.is_dir():
            return []
        out: list[WorkerStatus] = []
        for f in sorted(root.iterdir()):
            if not f.name.endswith(".json") or f.name.startswith("."):
                continue
            try:
                out.append(WorkerStatus.from_bytes(f.read_bytes()))
            except (OSError, ValueError, KeyError):
                pass
        return out

    def put_stop_signal(self) -> None:
        _atomic_write(self.shards_dir / "stop", b"stop\n")

    def has_stop_signal(self) -> bool:
        return (self.shards_dir / "stop").is_file()

    def put_override(self, override: LiveOverride) -> None:
        _atomic_write(self.shards_dir / "override.json", override.to_bytes())

    def get_override(self) -> LiveOverride | None:
        path = self.shards_dir / "override.json"
        try:
            raw = path.read_bytes()
        except FileNotFoundError:
            return None
        if not raw or b"\0" in raw:
            return None
        try:
            return LiveOverride.from_bytes(raw)
        except (ValueError, KeyError, TypeError):
            return None


class ModalVolumeTransport(LocalDirTransport):
    """Two-volume Modal Volumes v2 transport.

    Every read/write method in `LocalDirTransport` opens and closes its file descriptor before
    returning, so `reload_weights()` and `reload_shards()` are safe to call between operations
    without hitting Modal's "open file handle on reload" error.
    """

    def __init__(
        self,
        run_id: str,
        weights_mount: str | Path,
        shards_mount: str | Path,
        weights_vol: Any,
        shards_vol: Any,
        **kwargs: Any,
    ):
        """`kwargs` go to `LocalDirTransport` (e.g. `control_reads`)."""
        super().__init__(run_id, weights_mount, shards_mount, **kwargs)
        self._weights_vol = weights_vol
        self._shards_vol = shards_vol

    def reload_weights(self) -> None:
        self._weights_vol.reload()

    def commit_weights(self) -> None:
        self._weights_vol.commit()

    def reload_shards(self) -> None:
        self._shards_vol.reload()

    def commit_shards(self) -> None:
        self._shards_vol.commit()
