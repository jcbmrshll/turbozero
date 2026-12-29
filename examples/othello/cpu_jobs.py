"""Commands split over cloud hosts (`modal_hosts.ModalHosts`), which `launch` runs to their end:
evaluate.py's matches and label_positions.py's scoring.

    uv run examples/othello/cpu_jobs.py follow NAME        (outputs' new lines, as written)

A job is {"name": ..., "cmd": [...], "outputs": [...]}: its command runs in examples/othello on the
host, with the venv's python first on PATH, and the last line of JSON it prints is its result.
Files it writes and names in "outputs" (optional, paths from examples/othello) go to the bucket
every 20 s while it runs, for `follow`, and come back to OUT-files/SLOT/NAME/ beside the launch's
`out` when it ends. The jobs are split over the hosts in order. A host waits for its CPUs to go
idle before its first job. Each result goes to the bucket as it ends and to `out` here; a host
that ends early is replaced (up to `attempts` times a slot), the replacement skipping what's done.
Launch it again with the same name to pick up a job that was cut short.

What a host has: this checkout's files as they are now (uncommitted and new ones too, not ignored),
and the launch's `files`, under the same ~/.cache/turbozero/othello. The bucket and its key are
modal_jobs.py's.
"""

import argparse
import hashlib
import io
import json
import re
import subprocess
import tarfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol

from cpu_runner import result_key
from modal_jobs import open_store
from modal_store import Store, get_json, put_json

CACHE = Path.home() / ".cache" / "turbozero" / "othello"
REPO = Path(__file__).resolve().parents[2]
PREFIX = "cpu-jobs"
LABEL = "tz-cpu-job"
POLL_SECONDS = 20.0
NAME = re.compile(r"[a-z][a-z0-9-]{0,30}")


class Cloud(Protocol):
    """Where hosts run: each has its slot's jobs, `hours` from its start at most."""

    # how often `watch` looks at the hosts and the bucket
    poll_seconds: float

    def create(
        self,
        name: str,
        labels: dict[str, str],
        metadata: dict[str, str],
        hours: float,
    ) -> str | None:
        """A host: None if it was started, else why not."""
        ...

    def instances(self, job: str | None) -> list[dict[str, str]]:
        """The hosts still going, of `job` or of every job: name, job, slot."""
        ...

    def delete(self, names: list[str]) -> None: ...
    def close(self) -> None: ...


def split_jobs(jobs: list[dict[str, Any]], vms: int) -> dict[str, list[dict[str, Any]]]:
    """Each slot's jobs, dealt out in turn."""
    names = [job["name"] for job in jobs]
    if len(set(names)) != len(names):
        raise SystemExit("job names must be unique")
    slots = {str(slot): [] for slot in range(min(vms, len(jobs)))}
    for index, job in enumerate(jobs):
        slots[str(index % len(slots))].append(job)
    return slots


def tar_gz(add: Callable[[tarfile.TarFile], None]) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        add(tar)
    return buffer.getvalue()


def code_archive(repo: Path = REPO) -> bytes:
    """The checkout's files as they are on disk, new ones too, but not what git ignores."""
    listed = subprocess.run(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
        cwd=repo,
        capture_output=True,
        check=True,
    ).stdout.decode()
    files = [f for f in listed.split("\0") if f and (repo / f).is_file()]

    def add(tar: tarfile.TarFile) -> None:
        for f in files:
            tar.add(repo / f, arcname=f)

    return tar_gz(add)


def input_key(path: str, cache: Path = CACHE) -> str:
    """Where a path under `cache` goes in the bucket: by what's in it (names, sizes, times), so
    unchanged inputs are uploaded once."""
    root = cache / path
    if not root.exists():
        raise SystemExit(f"{root} isn't here")
    files = sorted(
        p for p in ([root] if root.is_file() else root.rglob("*")) if p.is_file()
    )
    digest = hashlib.sha256()
    for p in files:
        stat = p.stat()
        digest.update(
            f"{p.relative_to(cache)}\0{stat.st_size}\0{stat.st_mtime_ns}\n".encode()
        )
    return f"{PREFIX}/inputs/{digest.hexdigest()[:24]}.tar.gz"


def upload_inputs(store: Store, paths: list[str], cache: Path = CACHE) -> list[str]:
    keys = []
    for path in paths:
        key = input_key(path, cache)
        if not store.sizes(key):
            print(f"uploading {path}", flush=True)
            store.put_bytes(
                key, tar_gz(lambda tar, p=path: tar.add(cache / p, arcname=p))
            )
        keys.append(key)
    return keys


def slot_done(store: Store, prefix: str, slot: str, jobs: list[dict[str, Any]]) -> bool:
    finished = store.sizes(f"{prefix}/results/{slot}/")
    return all(result_key(prefix, int(slot), job["name"]) in finished for job in jobs)


def watch(
    store: Store,
    cloud: Cloud,
    name: str,
    spec: dict[str, Any],
    out: Path,
    attempts: int,
    pause: Callable[[float], None] = time.sleep,
) -> dict[str, str]:
    """Keeps a host on each slot with jobs left until they're done or it has started `attempts`,
    writing results to `out` as they come, and the files jobs name as `outputs` beside it. Each
    slot's outcome: done or failed."""
    prefix = f"{PREFIX}/{name}"
    launched = {slot: 0 for slot in spec["slots"]}
    seen = (
        {json.loads(line)["key"] for line in out.read_text().splitlines()}
        if out.exists()
        else set()
    )
    # each job's `outputs`, beside `out`, by slot and job
    files = out.with_name(out.stem + "-files")
    outcome: dict[str, str] = {}
    while True:
        # hosts first: one that has gone wrote its results before it went, so the look at the
        # bucket after this sees them
        running = {host["slot"] for host in cloud.instances(name)}
        for key in sorted(store.sizes(f"{prefix}/results/")):
            if key not in seen:
                record = {"key": key, **get_json(store, key)}
                # its outputs first: a line in `out` says they're here
                where = f"{prefix}/outputs/{record['slot']}/{record['name']}/"
                for output in store.sizes(where):
                    target = files / str(record["slot"]) / record["name"]
                    store.get_file(output, str(target / output[len(where) :]))
                with out.open("a") as f:
                    f.write(json.dumps(record) + "\n")
                seen.add(key)
                print(
                    f"{record['name']} (slot {record['slot']}): {record['seconds']} s, returncode {record['returncode']}",
                    flush=True,
                )
        for slot, jobs in spec["slots"].items():
            if slot in outcome:
                continue
            if slot_done(store, prefix, slot, jobs):
                outcome[slot] = "done"
            elif slot not in running:
                if launched[slot] >= attempts:
                    outcome[slot] = "failed"
                    continue
                host = f"tz-{name}-{slot}-{launched[slot]}"
                error = cloud.create(
                    host,
                    {LABEL: name, "tz-cpu-slot": slot},
                    {
                        "tz-bucket": spec["bucket"],
                        "tz-prefix": prefix,
                        "tz-slot": slot,
                        "tz-inputs": " ".join(spec["inputs"]),
                    },
                    spec["hours"],
                )
                why = "" if error is None else f": {error.splitlines()[-1]}"
                print(f"slot {slot}: {host}{why}", flush=True)
                # a try whether it started or not: a cloud that never starts one doesn't loop forever
                launched[slot] += 1
        if len(outcome) == len(spec["slots"]):
            return outcome
        pause(cloud.poll_seconds)


def new_lines(store: Store, prefix: str, offsets: dict[str, int]) -> list[str]:
    """The complete lines added to a job's outputs since `offsets` (key: bytes read), each as
    "SLOT/JOB: line"; a file that shrank, rewritten, is read again from its start."""
    out = []
    where = f"{prefix}/outputs/"
    for key, size in sorted(store.sizes(where).items()):
        start = offsets.get(key, 0)
        if size < start:
            start = 0
        if size == start:
            continue
        data = store.get_bytes(key, start) or b""
        complete = data[: data.rfind(b"\n") + 1]
        offsets[key] = start + len(complete)
        slot, job = key[len(where) :].split("/")[:2]
        out += [f"{slot}/{job}: {line}" for line in complete.decode().splitlines()]
    return out


def follow(args: argparse.Namespace) -> None:
    """Prints what jobs add to their outputs, as the hosts send it, until every slot is done."""
    store, _ = open_store()
    prefix = f"{PREFIX}/{args.name}"
    spec = get_json(store, f"{prefix}/spec.json")
    if spec is None:
        raise SystemExit(f"no job {args.name}")
    offsets: dict[str, int] = {}
    while True:
        done = all(slot_done(store, prefix, s, j) for s, j in spec["slots"].items())
        for line in new_lines(store, prefix, offsets):
            print(line, flush=True)
        if done:
            return
        time.sleep(POLL_SECONDS)


def launch(
    store: Store,
    cloud: Cloud,
    name: str,
    jobs: list[dict[str, Any]],
    out: Path,
    vms: int = 1,
    hours: float = 2.0,
    attempts: int = 3,
    files: list[str] | None = None,
    bucket: str = "",
) -> dict[str, str]:
    """Runs `jobs` on `cloud`'s hosts as the job `name`, or continues `name` as it was, until
    they're done; each slot's outcome. Hosts get `files` from ~/.cache/turbozero/othello. Every host
    of it is deleted when it ends, however it ends."""
    if not NAME.fullmatch(name):
        raise SystemExit(f"{name}: lowercase letters, digits and -, up to 31")
    prefix = f"{PREFIX}/{name}"
    spec = get_json(store, f"{prefix}/spec.json")
    if spec is None:
        spec = {
            "slots": split_jobs(jobs, vms),
            "bucket": bucket,
            "hours": hours,
            "inputs": upload_inputs(store, files or []),
        }
        store.put_bytes(f"{prefix}/code.tar.gz", code_archive())
        put_json(store, f"{prefix}/spec.json", spec)
    else:
        print(f"{name} exists: continuing it, its jobs, files and code as they were")
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        outcome = watch(store, cloud, name, spec, out, attempts)
    finally:
        left = cloud.instances(name)
        if left:
            names = [host["name"] for host in left]
            cloud.delete(names)
            print(f"deleted {', '.join(names)}")
        cloud.close()
    print(json.dumps(outcome))
    return outcome


def main() -> None:
    parser = argparse.ArgumentParser(description="Commands on cloud hosts.")
    commands = parser.add_subparsers(dest="command", required=True)

    p = commands.add_parser(
        "follow", help="lines jobs add to their outputs, as written"
    )
    p.add_argument("name")
    p.set_defaults(fn=follow)

    args = parser.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
