"""Training runs on Modal's GPUs. README.md, "Training on Modal", has a whole example.

    uv run cloud.py start runs/a othello/12x128 --gpu L40S --dollars 15 -- --epochs 400
    uv run cloud.py sync runs/a     # its progress, metrics and newest weights; sends runs/a/live
    uv run cloud.py stop runs/a     # it saves and ends
    uv run cloud.py start runs/a    # it goes on, with a new limit if --dollars is given

The game's program runs in a container as it would here, in a directory on the container's own disk.
`Container` runs it and copies its files to a Modal Volume, where a run's folder has

    job.json             what `start` was asked for; files that came with it are in given/ and home/
    start.json           the newest start: its token, its limit in dollars, its call
    live, stop.json      what `sync` and `stop` send
    spent/<id>.json      each container's dollars so far
    parts/0001-<id>/     what one container wrote: metrics, weights, its two newest saves, the
                         program, and record.json, which has the size and SHA-256 of each file

A container writes only files of its own, so one that is late, or that should have ended, spoils
nothing. The last part is the run's, and a new one goes on from the newest save that is whole.
"""

import argparse
import hashlib
import io
import json
import os
import re
import secrets
import shutil
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any, NoReturn

REPO = Path(__file__).resolve().parent
VOLUME = "turbozero"
# dollars a second (modal.com/pricing, 2026-12-29), and nvcc's name for the architecture
GPUS = {
    "L4": (0.000206, "sm_89"),
    "A10": (0.000275, "sm_86"),
    "L40S": (0.000553, "sm_89"),
    "A100-40GB": (0.000608, "sm_80"),
    "A100-80GB": (0.000747, "sm_80"),
    "H100": (0.001192, "sm_90"),
}
CORE, GIB = 0.0000131, 0.00000222
# pip's nvidia-*, for nvcc and cuBLAS
NVIDIA = ("cublas", "cuda-cccl", "cuda-crt", "cuda-nvcc", "cuda-runtime", "nvvm")

# seconds
CYCLE = 30  # between two copies to the Volume
SILENT = 90  # a container that has written nothing for as long is gone
PATIENCE = 180  # how long a new one waits for the one before it
STARTING = 60  # paid for before a container's Python runs, at most
SPARE = 90  # to stop and save in, before the dollars are spent
ATTEMPT = 23.5 * 3600  # Modal ends a call after 24 hours

Signature = list[Any]  # a file's size and SHA-256


def place(pieces: Iterable[bytes], to: Path) -> Signature:
    """Writes a file aside, then gives it its name: `to` is never half a file."""
    to.parent.mkdir(parents=True, exist_ok=True)
    aside, size, sha = to.with_name(to.name + ".part"), 0, hashlib.sha256()
    with open(aside, "wb") as file:
        for piece in pieces:
            file.write(piece)
            sha.update(piece)
            size += len(piece)
    aside.replace(to)
    return [size, sha.hexdigest()]


def pieces_of(path: Path) -> Iterator[bytes]:
    with open(path, "rb") as file:
        while piece := file.read(1 << 22):
            yield piece


def copy(path: Path, to: Path) -> Signature:
    if path.suffix != ".jsonl":
        return place(pieces_of(path), to)
    text = path.read_bytes()  # without the line that is being written
    return place([text[: text.rfind(b"\n") + 1]], to)


def is_whole(path: Path, wanted: Signature) -> bool:
    if not path.exists() or path.stat().st_size != wanted[0]:
        return False
    with open(path, "rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest() == wanted[1]


def parse(text: bytes) -> dict[str, Any]:
    """Empty for a file whose bytes haven't arrived yet."""
    try:
        return json.loads(text)
    except ValueError:
        return {}


def read(path: Path) -> dict[str, Any]:
    return parse(path.read_bytes()) if path.exists() else {}


def dump(data: dict[str, Any]) -> bytes:
    return json.dumps(data, indent=1).encode()


# In the container


class Ended(Exception):
    """Why a container leaves the run alone."""


class Again(Exception):
    """A day is over. Modal starts the call again, and the run goes on."""


def parts_of(run: Path) -> list[Path]:
    return sorted((run / "parts").glob("*"))


def newest_save(run: Path) -> tuple[Path, str] | None:
    """The part and the name of the newest whole save, or None if the run has never saved. If all
    its saves are damaged it must not start over, so that is an error."""
    damaged = False
    for part in reversed(parts_of(run)):
        record = read(part / "record.json")
        for save, files in reversed(record.get("saves", {}).items()):
            if all(is_whole(part / save / name, files[name]) for name in files):
                return part, save
            damaged = True
        damaged |= not record and any(part.glob("save-*"))
    if damaged:
        raise Ended(f"none of the saves of {run.name} is whole")
    return None


class Container:
    """Runs the program until it ends or has to, and keeps the Volume up to date."""

    def __init__(
        self, volume: Any, run: Path, token: str, me: str, work: Path, built: Path
    ):
        self.volume, self.run, self.token, self.me = volume, run, token, me
        self.work, self.dir = work, work / "run"  # `dir` is the program's --dir
        self.built = built  # the program and its data, if this start built them
        self.began = time.time()
        self.others = 0.0  # the other containers' dollars
        self.record: dict[str, Any] = {
            "token": token,
            "beat": 0,
            "files": {},
            "saves": {},
        }
        self.stamps: dict[str, Any] = {}  # of the files as last copied
        self.saves = 0
        self.part = Path()  # its folder in parts/, once the run is its own
        self.told: str | None = None  # why to stop, by what the Volume says
        self.done = threading.Event()
        volume.reload()
        self.job, self.start = read(run / "job.json"), read(run / "start.json")

    def main(self) -> str:
        """Returns how the run ended."""
        self.take_over()
        try:
            command = self.prepare()
        except Ended as e:
            self.leave(str(e))
        self.surely_exchange()
        ended = self.reason() or self.watch(command)
        self.record["ended"] = ended
        self.surely_exchange()
        if ended == "a day is over":
            raise Again
        return ended

    # One container at a time

    def take_over(self) -> None:
        """Waits until the container before this one has ended, then makes the last part. If that one
        is only cut off, it sees the new part before its next copy, and ends."""
        began = changed = time.time()
        before = None
        while parts := parts_of(self.run):
            record = read(parts[-1] / "record.json")
            if record != before:
                before, changed = record, time.time()
            if record.get("ended") or time.time() - changed > SILENT:
                break
            if time.time() - began > PATIENCE:
                self.leave("another container has the run, and goes on")
            time.sleep(5)
            self.volume.reload()
        number = int(parts[-1].name[:4]) + 1 if parts else 1
        self.part = self.run / "parts" / f"{number:04}-{self.me}"
        place([dump(self.record)], self.part / "record.json")
        self.volume.commit()
        time.sleep(3)  # another may be doing the same
        self.volume.reload()
        if not self.is_mine():
            self.leave("another container has the run")

    def is_mine(self) -> bool:
        token = read(self.run / "start.json").get("token", self.token)
        return token == self.token and parts_of(self.run)[-1:] == [self.part]

    def leave(self, why: str) -> NoReturn:
        self.count()
        if self.part.name:
            self.record["ended"] = why
            place([dump(self.record)], self.part / "record.json")
        self.volume.commit()
        raise Ended(why)

    # The program

    def prepare(self) -> list[str]:
        """Lays out the program, its data and the save it goes on from. Returns its command."""
        (self.dir / "weights").mkdir(parents=True)
        program, flags = self.work / "program", list(self.job["flags"])
        if found := newest_save(self.run):
            part, save = found
            record = read(part / "record.json")
            for name in record["saves"][save]:
                copy(part / save / name, self.dir / name)
            for name, wanted in record["program"].items():
                if not is_whole(part / "program" / name, wanted):
                    raise Ended(f"the run's program is damaged: {name}")
            shutil.copytree(part / "program", program)
        else:
            shutil.copytree(self.built, program)
            if source := self.job["from"]:
                given = self.run / "given" / source
                if not given.exists():
                    other = newest_save(self.run.parent / source)
                    if not other:
                        raise Ended(f"{source} has no save to start from")
                    given = other[0] / other[1] / "state"
                copy(given, self.work / "from" / given.name)
                weights = given.name if given.suffix == ".weights" else ""
                flags += ["--from", str(self.work / "from" / weights)]
        # it stays with the run, which goes on with the same one
        self.record["program"] = {
            str(path.relative_to(program)): copy(
                path, self.part / "program" / path.relative_to(program)
            )
            for path in program.rglob("*")
            if path.is_file()
        }
        if (self.run / "home").exists():
            shutil.copytree(self.run / "home", Path.home(), dirs_exist_ok=True)
        self.volume.commit()
        (program / "program").chmod(0o755)
        return [str(program / "program"), "--dir", str(self.dir), *flags]

    def watch(self, command: list[str]) -> str:
        with open(self.dir / "log", "ab") as log:
            # in a session of its own: a signal for this process isn't for the program
            child = subprocess.Popen(
                command,
                cwd=self.work / "program",
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        copier = threading.Thread(target=self.keep_exchanging, daemon=True)
        copier.start()
        why = None
        try:
            while child.poll() is None:
                time.sleep(0.5)
                if not why and (why := self.reason()):
                    child.terminate()
                elif why and self.dollars() > self.start["dollars"]:
                    child.kill()
        except BaseException:  # Modal wants the machine back, in 30 seconds
            child.terminate()
            try:
                child.wait(12)
            except subprocess.TimeoutExpired:
                child.kill()
            self.done.set()
            copier.join()
            self.record["ended"] = "interrupted"
            self.surely_exchange()
            raise
        self.done.set()
        copier.join()
        if why and child.returncode == -signal.SIGKILL:
            return f"{why}, before it could save"
        if child.returncode and not why:
            last = (self.dir / "log").read_text(errors="replace").splitlines()[-1:]
            return f"crashed: {last[0] if last else child.returncode}"
        return why or "finished"

    def dollars(self) -> float:
        """The whole run's."""
        return self.others + self.job["rate"] * (time.time() - self.began + STARTING)

    def reason(self) -> str | None:
        """Why the program has to stop now."""
        limit = self.start["dollars"]
        if self.dollars() > limit - self.job["rate"] * SPARE:
            return f"stopped: ${self.dollars():.2f} of ${limit:.2f} are spent"
        if time.time() - self.began > ATTEMPT:
            return "a day is over"
        return self.told

    # The Volume

    def keep_exchanging(self) -> None:
        while not self.done.wait(CYCLE):
            self.try_exchange()

    def surely_exchange(self) -> None:
        for _ in range(20):
            if self.try_exchange():
                return
            time.sleep(5)
        raise ConnectionError("the Volume can't be reached")

    def try_exchange(self) -> bool:
        try:
            self.exchange()
        except Exception as e:  # noqa: BLE001 - the network's; the next one copies it all
            self.stamps.clear()
            print(f"a copy to the Volume failed: {e!r}", flush=True)
            return False
        return True

    def exchange(self) -> None:
        """Reads what is there for this container, and copies what is new. No file on the Volume may
        be open at the reload, so while the program runs nothing else here touches it."""
        self.volume.reload()
        mine = self.is_mine()
        if not mine:
            self.told = "another container has the run"
        elif read(self.run / "stop.json").get("token") == self.token:
            self.told = "stopped"
        if self.is_new(self.run / "live"):
            copy(self.run / "live", self.dir / "live")
        self.count()
        saves = self.record["saves"]
        if self.is_new(self.dir / "state"):
            self.saves += 1
            # the logs after it, as they need all it counts on
            logs = [self.dir / name for name in ("metrics.jsonl", "changes.jsonl")]
            saves[f"save-{self.saves:05}"] = {
                path.name: copy(path, self.part / f"save-{self.saves:05}" / path.name)
                for path in (self.dir / "state", *logs)
                if path.exists()
            }
        names = ("status", "config.json", "metrics.jsonl", "changes.jsonl", "log")
        for path in (
            *self.dir.glob("weights/*.weights"),
            *map(self.dir.joinpath, names),
        ):
            if self.is_new(path):
                name = str(path.relative_to(self.dir))
                self.record["files"][name] = copy(path, self.part / name)
        self.volume.commit()
        # then the record that vouches for them, and only then what it no longer names goes
        for name in list(saves)[:-2]:
            del saves[name]
        self.record["beat"] += 1
        place([dump(self.record)], self.part / "record.json")
        self.volume.commit()
        if mine and len(saves) == 2:
            own = [self.part / name for name in saves]
            for save in self.run.glob("parts/*/save-*"):
                if save.parent <= self.part and save not in own:
                    shutil.rmtree(save, ignore_errors=True)
            self.volume.commit()

    def is_new(self, path: Path) -> bool:
        if not path.exists():
            return False
        stat, last = path.stat(), self.stamps.get(path.name)
        self.stamps[path.name] = (stat.st_ino, stat.st_size, stat.st_mtime_ns)
        return self.stamps[path.name] != last

    def count(self) -> None:
        mine = self.run / "spent" / f"{self.me}.json"
        place([dump({"dollars": self.dollars() - self.others})], mine)
        files = [path for path in mine.parent.glob("*.json") if path != mine]
        self.others = sum(read(path).get("dollars", 0) for path in files)


def train(name: str, token: str, cores: int) -> str:
    """What Modal calls."""
    import modal

    # the program starts a thread for each CPU it may use: more than are paid for would only wait
    os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:cores])
    volume, me = modal.Volume.from_name(VOLUME), os.environ["MODAL_TASK_ID"]
    run, work = Path("/volume") / name, Path("/work")
    try:
        return Container(volume, run, token, me, work, Path("/built")).main()
    except Ended as e:
        return str(e)


# Here


class Modal:
    """All that is asked of Modal from here. It prints nothing, as its links name the account."""

    def __init__(self) -> None:
        import modal

        self.modal = modal
        self.volume = modal.Volume.from_name(VOLUME, create_if_missing=True, version=2)

    def pieces(self, path: str) -> Iterator[bytes]:
        return self.volume.read_file(path)  # FileNotFoundError if there is none

    def names(self, folder: str) -> list[str]:
        try:
            return sorted(Path(e.path).name for e in self.volume.listdir(folder))
        except (self.modal.exception.NotFoundError, FileNotFoundError):
            return []

    def write(self, files: dict[str, Path | bytes]) -> None:
        with self.volume.batch_upload(force=True) as batch:
            for to, file in files.items():
                batch.put_file(
                    io.BytesIO(file) if isinstance(file, bytes) else file, to
                )

    def is_running(self, call: str) -> bool:
        errors = self.modal.exception
        try:
            self.modal.FunctionCall.from_id(call).get(timeout=0)
        except TimeoutError:
            return True
        except (errors.ConnectionError, errors.ServiceError, errors.AuthError):
            raise  # it may be
        except (Exception, errors.InputCancellation):  # noqa: BLE001 - what ended it
            return False
        return False

    def start(
        self, name: str, job: dict[str, Any], token: str, build: bool, seconds: float
    ) -> str:
        """Starts a container, for `seconds` in all. Returns the call's id."""
        cores, mib = job["cores"], job["memory"] * 1024
        app = self.modal.App(f"turbozero-{name}")
        function = app.function(
            image=self.image(job, build),
            gpu=job["gpu"],
            # no more than is asked for, as Modal would charge for it
            cpu=(cores, cores),
            memory=(mib, mib),
            volumes={"/volume": self.volume},
            timeout=int(min(seconds, 24 * 3600)),
            startup_timeout=600,
            retries=int(seconds / ATTEMPT),
            max_containers=1,
            single_use_containers=True,
            scaledown_window=2,
        )(train)
        with app.run(detach=True):
            return function.spawn(name, token, cores).object_id

    def image(self, job: dict[str, Any], build: bool) -> Any:
        """Has the cuBLAS of the run's program and, for a new run, builds that by build.sh."""
        image = (
            self.modal.Image.from_registry("ubuntu:24.04", add_python="3.12")
            .apt_install("g++")
            .pip_install(*(f"nvidia-{n}=={v}" for n, v in job["nvidia"].items()))
        )
        if not build:
            return image
        for name in ("core", "games"):
            image = image.add_local_dir(
                REPO / name, f"/src/{name}", copy=True, ignore=["**/*.py", "**/tests"]
            )
        for name in ("build.sh", "toolchain.sh"):
            image = image.add_local_file(REPO / name, f"/src/{name}", copy=True)
        game, arch = job["game"], GPUS[job["gpu"]][1]
        return image.run_commands(
            f"cd /src && VENV=/usr/local GPU_ARCH={arch} ./build.sh {game}",
            f"mkdir /built && cp /src/build/{Path(game).name} /built/program",
            # and the games' data, at their paths in the repo, where the program is started
            "cd /src && find games -name '*.txt' -exec cp --parents {} /built ';'",
        )


def fetch(cloud: Modal, path: str) -> dict[str, Any]:
    try:
        return parse(b"".join(cloud.pieces(path)))
    except FileNotFoundError:
        return {}


def spent(cloud: Modal, name: str) -> float:
    files = [f"{name}/spent/{file}" for file in cloud.names(f"{name}/spent")]
    return sum(fetch(cloud, file).get("dollars", 0) for file in files)


def new_job(
    cloud: Modal, args: argparse.Namespace
) -> tuple[dict[str, Any], dict[str, Path | bytes]]:
    """What a new run is, and the files that go with it."""
    if not (args.game and args.gpu and args.dollars):
        raise SystemExit("a new run needs a game, --gpu and --dollars")
    if not (REPO / "games" / args.game / "train.cu").exists():
        raise SystemExit(f"there is no games/{args.game}/train.cu")
    if (args.dir / "state").exists() or (args.dir / "config.json").exists():
        raise SystemExit(f"{args.dir} has a run that isn't on Modal")
    flags, source = args.flags, ""
    files: dict[str, Path | bytes] = {}
    if "--from" in flags:
        at = flags.index("--from")
        given = Path(flags[at + 1])
        flags, source = flags[:at] + flags[at + 2 :], given.name
        if given.suffix == ".weights":
            files[f"given/{source}"] = given
        elif not cloud.names(f"{source}/parts"):
            source = "state"
            files["given/state"] = given / "state"
    for path in args.files:
        if not path.absolute().is_relative_to(Path.home()):
            raise SystemExit("--with is for files in the home directory")
        files[f"home/{path.absolute().relative_to(Path.home())}"] = path
    if (args.dir / "live").exists():
        files["live"] = args.dir / "live"
    for path in files.values():
        if isinstance(path, Path) and not path.is_file():
            raise SystemExit(f"there is no {path}")
    cores, memory = args.cores or 2, args.memory or 8
    lock = (REPO / "uv.lock").read_text()
    job = {
        "game": args.game,
        "gpu": args.gpu,
        "cores": cores,
        "memory": memory,
        "flags": flags,
        "from": source,
        "rate": GPUS[args.gpu][0] + cores * CORE + memory * GIB,
        "nvidia": {
            name: re.findall(rf'name = "nvidia-{name}"\nversion = "(.+)"', lock)[0]
            for name in NVIDIA
        },
    }
    return job, files


def start(cloud: Modal, args: argparse.Namespace) -> None:
    name = args.dir.name
    job, last = fetch(cloud, f"{name}/job.json"), fetch(cloud, f"{name}/start.json")
    files: dict[str, Path | bytes] = {}
    if not job:
        job, files = new_job(cloud, args)
    elif args.game or args.gpu or args.cores or args.memory or args.files or args.flags:
        raise SystemExit(
            f"{name} is on Modal already, and goes on as it is: only --dollars can be given. Its"
            " `live` changes what can change, and --from starts another run"
        )
    elif "call" in last and cloud.is_running(last["call"]):
        raise SystemExit(f"{name} is running")
    so_far, dollars = spent(cloud, name), args.dollars or last.get("dollars", 0)
    seconds = (dollars - so_far) / job["rate"]
    if seconds < 2 * (STARTING + SPARE):
        raise SystemExit(
            f"${so_far:.2f} of ${dollars:.2f} are spent: give a higher limit with --dollars"
        )
    print(
        f"{name}: {job['gpu']}, ${job['rate'] * 3600:.2f} an hour. ${so_far:.2f} of"
        f" ${dollars:.2f} are spent, the rest is for {seconds / 3600:.1f} hours",
        flush=True,
    )
    beginning = {"token": secrets.token_hex(8), "dollars": dollars}
    if files:
        cloud.write({f"{name}/{to}": file for to, file in files.items()})
    cloud.write({f"{name}/start.json": dump(beginning)})
    cloud.write({f"{name}/job.json": dump(job)})  # last: without it there is no run
    has_saved = any(
        fetch(cloud, f"{name}/parts/{part}/record.json").get("saves")
        for part in cloud.names(f"{name}/parts")
    )
    # ten minutes over what the container allows itself, in case it hangs
    call = cloud.start(name, job, beginning["token"], not has_saved, seconds + 600)
    cloud.write({f"{name}/start.json": dump({**beginning, "call": call})})
    print("started")


def sync(cloud: Modal, args: argparse.Namespace) -> None:
    if not args.follow:
        bring_home(cloud, args)
        return
    ended = ""
    while not ended:
        try:
            ended = bring_home(cloud, args)
        except Exception as e:  # noqa: BLE001 - the network's: a run goes on for hours
            print(f"a sync failed: {e!r}", flush=True)
        if not ended:
            time.sleep(CYCLE)
    if not ended.startswith(("finished", "stopped")):
        raise SystemExit(1)


def bring_home(cloud: Modal, args: argparse.Namespace) -> str:
    """Returns how the run ended, or nothing while it goes on."""
    name, here = args.dir.name, args.dir
    job, last = fetch(cloud, f"{name}/job.json"), fetch(cloud, f"{name}/start.json")
    if not job:
        raise SystemExit(f"there is no run {name} on Modal")
    running = "call" in last and cloud.is_running(last["call"])
    here.mkdir(parents=True, exist_ok=True)
    if (here / "live").exists():
        cloud.write({f"{name}/live": here / "live"})
    record: dict[str, Any] = {}
    files: dict[str, tuple[str, Signature]] = {}  # each from the last part that has it
    for part in cloud.names(f"{name}/parts"):
        folder = f"{name}/parts/{part}"
        record = fetch(cloud, f"{folder}/record.json")
        for file, wanted in record.get("files", {}).items():
            files[file] = f"{folder}/{file}", wanted
        for save, inside in record.get("saves", {}).items():
            if args.all and not (args.follow and running):  # a large file: once
                files["state"] = f"{folder}/{save}/state", inside["state"]
    weights = sorted(file for file in files if file.startswith("weights/"))
    for file in [] if args.all else weights[:-1]:
        del files[file]
    for file, (path, wanted) in files.items():
        if is_whole(here / file, wanted):
            continue
        aside = here / f"{file}.new"
        try:
            if place(cloud.pieces(path), aside) == wanted:
                aside.replace(here / file)
                continue
        except FileNotFoundError:
            pass
        aside.unlink(missing_ok=True)
        print(f"{file} is being written: the next sync has it")
    # the last part may be from before the newest start, or have no status yet
    newest = record.get("token") == last["token"]
    ended = record.get("ended") if newest else None
    has_status = newest and "status" in record["files"] and (here / "status").exists()
    text = ended or ((here / "status").read_text() if has_status else "starting")
    if not running and not ended:
        text += ". Its container is gone: start it again"
    place([text.encode()], here / "status")
    print(f"{name}: {text}", flush=True)
    metrics = here / "metrics.jsonl"
    if metrics.exists() and (rows := metrics.read_text().splitlines()):
        row = json.loads(rows[-1])
        print(f"epoch {row['step']}: loss {row['loss']}, {row['epoch_seconds']:.0f} s")
    print(
        f"${spent(cloud, name):.2f} of ${last['dollars']:.2f} spent,"
        f" ${job['rate'] * 3600:.2f} an hour",
        flush=True,
    )
    return "" if running else text


def stop(cloud: Modal, args: argparse.Namespace) -> None:
    name = args.dir.name
    last = fetch(cloud, f"{name}/start.json")
    # without a call, `start` was cut off: its container may be there, and is paid for
    if not last or ("call" in last and not cloud.is_running(last["call"])):
        raise SystemExit(f"{name} isn't running")
    cloud.write({f"{name}/stop.json": dump({"token": last["token"]})})
    print(f"{name} saves and ends within a minute or two; sync says when")


def main(argv: list[str], cloud: Any = Modal) -> None:
    parser = argparse.ArgumentParser(description="Training runs on Modal's GPUs")
    commands = parser.add_subparsers(required=True)
    for command in (start, sync, stop):
        sub = commands.add_parser(command.__name__)
        sub.set_defaults(command=command)
        sub.add_argument("dir", type=Path, help="the run's directory here")
        if command is start:
            sub.epilog = "The program's own flags come after --"
            sub.add_argument("game", nargs="?", help="its folder in games/")
            sub.add_argument("--gpu", choices=GPUS)
            sub.add_argument("--dollars", type=float, help="the whole run's limit")
            sub.add_argument("--cores", type=int, help="2 if not given")
            sub.add_argument("--memory", type=int, help="GiB, 8 if not given")
            sub.add_argument("--with", dest="files", type=Path, action="append", default=[],
                             help="a file in the home directory that the game reads")  # fmt: skip
        if command is sync:
            sub.add_argument(
                "--all", action="store_true", help="all weights, and the save"
            )
            sub.add_argument(
                "--follow", action="store_true",
                help="again every 30 s, until the run has ended; fails if it went wrong",
            )  # fmt: skip
    at = argv.index("--") if "--" in argv else len(argv)
    args = parser.parse_args(argv[:at])
    args.dir, args.flags = args.dir.absolute(), argv[at + 1 :]
    if not re.fullmatch(r"\w[\w.-]*", args.dir.name):
        raise SystemExit("a run's name has letters, digits, dots, - and _")
    args.command(cloud(), args)


if __name__ == "__main__":
    main(sys.argv[1:])
