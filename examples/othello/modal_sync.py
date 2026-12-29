"""Brings Modal jobs' results here (see modal_jobs.py): their files to the paths a local run would
write."""

import json
import os
import re
from pathlib import Path
from typing import Any

from modal_spec import STATE as STATE_PATTERN
from modal_spec import job_key, path_of
from modal_store import Store, get_json

TERMINAL = ("done", "failed", "stopped", "timeout")
APPEND_ONLY = (".log", ".jsonl")
STATE = re.compile(STATE_PATTERN)


def write_atomic(path: Path, data: bytes) -> None:
    tmp = Path(str(path) + ".sync-tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def jobs_in(store: Store) -> list[str]:
    return sorted(statuses_in(store))


def statuses_in(store: Store) -> dict[str, int | None]:
    """Each job, with the size of its status.json (None before it has one)."""
    listing = store.sizes("jobs/")
    return {
        key.split("/")[1]: listing.get(key.removesuffix("job.json") + "status.json")
        for key in sorted(listing)
        if key.count("/") == 2 and key.endswith("/job.json")
    }


class Sync:
    def __init__(
        self,
        store: Store,
        home: str,
        state_path: str | Path,
    ):
        self.store, self.home = store, home
        self.state_path = Path(state_path)
        self.state: dict[str, Any] = (
            json.loads(self.state_path.read_text()) if self.state_path.exists() else {}
        )
        # jobs whose last pass failed
        self.failed: list[str] = []

    def _save(self) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        write_atomic(self.state_path, json.dumps(self.state).encode())

    def run(self) -> list[str]:
        """Brings what's new of every job not yet done; what it did, a line each. A job that
        fails (the bucket away) is a line too, and tried again next time; the others
        go on."""
        out: list[str] = []
        self.failed = []
        for name, status_size in statuses_in(self.store).items():
            record = self.state.setdefault(name, {"files": {}})
            try:
                if record.get("complete"):
                    if not self._resumed(name, record, status_size):
                        continue
                    out.append(f"{name}: running again")
                out += self._job(name, record, status_size)
            except Exception as e:  # noqa: BLE001
                self.failed.append(name)
                out.append(f"{name}: sync failed, will retry: {e!r}")
            # what it brought before a failure is here: the record says so
            self._save()
        return out

    def _resumed(
        self, name: str, record: dict[str, Any], status_size: int | None
    ) -> bool:
        """Whether a job synced to its end has run again since (`resume`): its status.json,
        read only when it has changed size, has attempts the end didn't."""
        if status_size == record.get("status_size"):
            return False
        status = get_json(self.store, job_key(name, "status.json")) or {}
        attempts = len(status.get("attempts", []))
        if status.get("state") in TERMINAL and attempts <= record.get(
            "attempts", attempts
        ):
            record["status_size"], record["attempts"] = status_size, attempts
            return False
        del record["complete"]
        return True

    def _job(
        self, name: str, record: dict[str, Any], status_size: int | None
    ) -> list[str]:
        # read before anything else: if it says the job is over, what follows is all there is
        status = get_json(self.store, job_key(name, "status.json")) or {}
        out = self._files(name, record)
        if status.get("state") in TERMINAL:
            record["complete"] = True
            # the size listed may be an older status's: then the next pass reads it again
            record["status_size"] = status_size
            record["attempts"] = len(status.get("attempts", []))
            out.append(f"{name}: {status['state']}, all here")
        return out

    def _files(self, name: str, record: dict[str, Any]) -> list[str]:
        manifest = get_json(self.store, job_key(name, "manifest.json")) or {}
        job = get_json(self.store, job_key(name, "job.json")) or {}
        files, out = record["files"], []
        for key, sig in manifest.items():
            if files.get(key) == sig:
                continue
            if job.get("states_in_bucket") and STATE.fullmatch(key.rsplit("/", 1)[-1]):
                continue  # the job keeps its states there (see `Job.states_in_bucket`)
            path = path_of(key, self.home)
            if key not in files and os.path.exists(path):
                out.append(f"{name}: {path} is already here: left alone")
                files[key] = sig
                continue
            self._pull(key, path, key in files)
            files[key] = sig
            out.append(f"{name}: {path}")
        # train.py deleted it there, as it would here: only ever a file brought here by this
        for key in [key for key in files if key not in manifest]:
            Path(path_of(key, self.home)).unlink(missing_ok=True)
            del files[key]
            out.append(f"{name}: {path_of(key, self.home)} dropped, as the run did")
        return out

    def _pull(self, key: str, path: str, had_it: bool) -> None:
        """A file the job may have added to since the last time: only the new part of it, and of
        rows only whole ones (a job that starts again drops the part of a row it had sent)."""
        rows = path.endswith(".jsonl")
        if rows or (had_it and path.endswith(APPEND_ONLY) and os.path.exists(path)):
            start = os.path.getsize(path) if os.path.exists(path) else 0
            more = self.store.get_bytes(key, start) or b""
            if rows:
                more = more[: more.rfind(b"\n") + 1]
                os.makedirs(os.path.dirname(path), exist_ok=True)
            if more:
                with open(path, "ab") as f:
                    f.write(more)
            return
        self.store.get_file(key, path)
