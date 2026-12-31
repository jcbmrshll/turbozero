"""Training runs on Modal's GPUs. README.md, "Training on Modal", has a whole example.

    uv run cloud.py start runs/a othello/12x128 --gpu L40S --dollars 15 -- --epochs 400
    uv run cloud.py sync runs/a     # its progress, metrics and newest weights; sends runs/a/live
    uv run cloud.py stop runs/a     # it saves and ends
    uv run cloud.py start runs/a    # it goes on, with a new limit if --dollars is given
    uv run cloud.py start runs/a -- --learning-rate 0.0005      # and with another setting

    uv run cloud.py start runs/b othello/12x128 --gpu H100 --actors 9 --actor-gpu L40S --dollars 80
    uv run cloud.py change runs/b --actors 5 --dollars 90    # while it goes on; sends runs/b/live too

The game's program runs in a container as it would here, in a directory on the container's own disk.
Its files are copied to a Modal Volume, where a run's folder has

    job.json             what `start` was asked for; files that came with it are in given/, files/ and home/
    start.json           the newest start: its token, its call
    live, stop.json      what `sync` and `stop` send
    wanted.json          the limit in dollars, and how many actors there should be of each kind
    spent/<id>.json      each container's dollars: up to when, how many a second since, and whose
    play/                what the learner and its actors pass each other (core/exchange.h)
    parts/0001-<id>/     what one container wrote: metrics, weights, its two newest saves, those that
                         stay (--keep-every), the program, and record.json, which has the size and
                         SHA-256 of each file

With --actors the run's container is the learner, and others play for it. cloud_container.py has what
runs in them.
"""

import argparse
import io
import json
import re
import secrets
import subprocess
import sys
import time
from collections.abc import Iterator
from itertools import pairwise
from pathlib import Path
from typing import Any

from cloud_container import (
    CYCLE,
    PATIENCE,
    SILENT,
    SPARE,
    STARTING,
    VOLUME,
    Calls,
    Signature,
    dollars_of,
    dump,
    is_whole,
    parse,
    place,
    play,
    rate_of,
    train,
)

REPO = Path(__file__).resolve().parent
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
# GiB, for each machine of a run with actors, and for one that plays alone, which has each game's search tree
# twice, to begin an epoch again. That is up to 2.1 MiB a game of Othello at 1024 visits, or 3.4, for 4096 games
MEMORY, MEMORY_ALONE = 16, 24
# pip's nvidia-*, for nvcc and cuBLAS
NVIDIA = ("cublas", "cuda-cccl", "cuda-crt", "cuda-nvcc", "cuda-runtime", "nvvm")
# a GPU actor's cores, if the run chooses them, and those it begins with
CORES, FIRST_CORES = (8, 12, 16, 24, 32), 16
# an actor's call at most, in seconds: one that hangs with no learner to end it costs no more
SHIFT = 4 * 3600


class Modal(Calls):
    """All that is asked of Modal from here. It prints nothing, as its links name the account."""

    def __init__(self) -> None:
        super().__init__()
        self.volume = self.modal.Volume.from_name(
            VOLUME, create_if_missing=True, version=2
        )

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

    def apps(self, name: str) -> list[str]:
        """The ids of the run's apps that haven't stopped."""
        return [
            row["app_id"]
            for row in json.loads(self.command("list", "--json"))
            if row["description"] == f"turbozero-{name}" and row["state"] != "stopped"
        ]

    def end(self, app: str) -> None:
        """Ends all its containers."""
        self.command("stop", "--yes", app)

    def command(self, *argv: str) -> str:
        words = [sys.executable, "-m", "modal", "app", *argv]
        # quietly, as it may name the account. One that failed has printed no list, which is an error
        return subprocess.run(words, capture_output=True, text=True, check=False).stdout

    def start(self, name: str, job: dict[str, Any], token: str, build: bool) -> str:
        """Starts the run's container. Returns the call's id."""
        app, image = self.modal.App(f"turbozero-{name}"), self.image(job, build)

        def function(called: Any, on: dict[str, Any], **options: Any) -> Any:
            return self.function(app, image, called, on, **options)

        learner = function(
            train,
            job,
            timeout=24 * 3600,
            retries=10,  # it goes on in another container when a day is over
            max_containers=1,
        )
        actors = {
            f"{kind}-{cores}": function(
                play,
                {**on, "cores": int(cores)},
                name=f"play-{kind}-{cores}",
                timeout=SHIFT,
                max_containers=on["most"],
            )
            for kind, on in job.get("actors", {}).items()
            for cores in on["rates"]
        }
        with app.run(detach=True):
            ids = {which: function.object_id for which, function in actors.items()}
            return learner.spawn(name, token, job["cores"], ids).object_id

    def function(
        self, app: Any, image: Any, called: Any, on: dict[str, Any], **options: Any
    ) -> Any:
        """A function of the app, which runs `called` on such a machine."""
        mib = on["memory"] * 1024
        return app.function(
            image=image,
            gpu=on["gpu"],
            # no more than is asked for, as Modal would charge for it
            cpu=(on["cores"], on["cores"]),
            memory=(mib, mib),
            volumes={"/volume": self.volume},
            startup_timeout=600,
            single_use_containers=True,
            scaledown_window=2,
            **options,
        )(called)

    def image(self, job: dict[str, Any], build: bool) -> Any:
        """Has the cuBLAS of the run's program and, for a new run, builds that by build.sh."""
        image = (
            self.modal.Image.from_registry("ubuntu:24.04", add_python="3.12")
            .apt_install("g++", "curl", "ca-certificates")
            .pip_install(*(f"nvidia-{n}=={v}" for n, v in job["nvidia"].items()))
        )
        fetch = f"games/{Path(job['game']).parts[0]}/fetch.sh"
        if (REPO / fetch).exists():  # what the game keeps elsewhere
            image = image.add_local_file(REPO / fetch, "/fetch.sh", copy=True)
            image = image.run_commands("sh /fetch.sh")
        if not build:
            return image
        for name in ("core", "games"):
            image = image.add_local_dir(
                REPO / name, f"/src/{name}", copy=True, ignore=["**/*.py", "**/tests"]
            )
        for name in ("build.sh", "toolchain.sh"):
            image = image.add_local_file(REPO / name, f"/src/{name}", copy=True)
        game, built = job["game"], f"/src/build/{Path(job['game']).stem}"
        # for every GPU, as actors may have others, and later starts too
        archs = " ".join(sorted({arch for _, arch in GPUS.values()}))
        commands = [
            f"cd /src && VENV=/usr/local GPU_ARCH='{archs}' ./build.sh {game}",
            f"mkdir /built && cp {built} /built/program",
        ]
        if "cpu" in job.get("actors", {}):
            commands += [
                f"cd /src && CPU_ARCH=x86-64-v3 ./build.sh {game} --cpu",
                f"cp {built}-cpu /built/program-cpu",
            ]
        return image.run_commands(
            *commands,
            # and the games' data, at their paths in the repo, where the program is started
            "cd /src && find games -name '*.txt' -exec cp --parents {} /built ';'",
        )


def fetch(cloud: Modal, path: str) -> dict[str, Any]:
    try:
        return parse(b"".join(cloud.pieces(path)))
    except FileNotFoundError:
        return {}


def spent(cloud: Modal, name: str) -> list[dict[str, Any]]:
    return [
        fetch(cloud, f"{name}/spent/{file}") for file in cloud.names(f"{name}/spent")
    ]


def machine(gpu: str | None, cores: int, memory: int) -> dict[str, Any]:
    rate = (GPUS[gpu][0] if gpu else 0) + cores * CORE + memory * GIB
    return {"gpu": gpu, "cores": cores, "memory": memory, "rate": rate}


def actors(
    gpu: str | None, cores: tuple[int, ...], memory: int, most: int
) -> dict[str, Any]:
    """Up to `most` machines of one kind, with a rate for each number of cores they may have."""
    first = FIRST_CORES if FIRST_CORES in cores else cores[0]
    rates = {str(n): machine(gpu, n, memory)["rate"] for n in cores}
    return {"gpu": gpu, "cores": first, "memory": memory, "most": most, "rates": rates}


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
        flags = flags[:at] + flags[at + 2 :]
        source, there = source_of(cloud, given)
        if given.suffix == ".weights":
            files[f"given/{source}"] = given
        elif not there:
            if not (given / "state").is_file():
                raise SystemExit(f"there is no {given}/state")
            files[f"given/{source}/state"] = given / "state"
            # the files that its settings name, but for those that a flag has another for
            for name, value in settings_in(given / "state").items():
                flag, is_file = f"--{name.replace('_', '-')}", Path(value).is_file()
                if is_file and not is_number(value) and flag not in ("--from", *flags):
                    flags = [*flags, flag, value]
    flags, named = files_of(flags)
    files |= named
    for path in args.files:
        if not path.absolute().is_relative_to(Path.home()):
            raise SystemExit("--with is for files in the home directory")
        files[f"home/{path.absolute().relative_to(Path.home())}"] = path
    if (args.dir / "live").exists():
        files["live"] = args.dir / "live"
    for path in files.values():
        if isinstance(path, Path) and not path.is_file():
            raise SystemExit(f"there is no {path}")
    is_alone = args.actors is None and not args.cpu_actors
    job = {
        "gpu": args.gpu,
        "memory": args.memory or (MEMORY_ALONE if is_alone else MEMORY),
        "game": args.game,
        "flags": flags,
        "from": source,
        "nvidia": nvidia(),
    }
    return job, files


def nvidia() -> dict[str, str]:
    """The versions of nvcc and cuBLAS that are used here."""
    lock = (REPO / "uv.lock").read_text()
    return {
        name: re.findall(rf'name = "nvidia-{name}"\nversion = "(.+)"', lock)[0]
        for name in NVIDIA
    }


def files_of(flags: list[str]) -> tuple[list[str], dict[str, Path | bytes]]:
    """The flags as the program gets them, and the files here that some name."""
    flags, files = list(flags), {}
    for i, (flag, value) in enumerate(pairwise(flags)):
        if flag.startswith("--") and not is_number(value) and Path(value).is_file():
            # beside the program's own folder in every container, so that the actors find it there too
            to = f"files/{flag[2:]}/{Path(value).name}"
            files[to], flags[i + 1] = Path(value), f"../{to}"
            print(f"{flag} is a file, {value}: it goes with the run", flush=True)
    return flags, files


def source_of(cloud: Modal, given: Path) -> tuple[str, bool]:
    """The run that --from names, or one of its saves that stay, a/states/000400. And whether that is on
    Modal."""
    if given.suffix == ".weights":
        return given.name, False
    if given.parent.name != "states":
        return given.name, bool(cloud.names(f"{given.name}/parts"))
    run = given.parent.parent.name
    kept = [file.split("/")[1] for file in files_there(cloud, run) if "states/" in file]
    if given.name not in kept and not (given / "state").is_file():
        raise SystemExit(
            f"{run} has no save {given.name}. On Modal it has {', '.join(kept) or 'none that stay'}"
        )
    return f"{run}/states/{given.name}", given.name in kept


def files_there(cloud: Modal, name: str) -> dict[str, tuple[str, Signature]]:
    """A run's files on the Volume but for its newest saves, each from the last part that has it."""
    return {
        file: (f"{name}/parts/{part}/{file}", signature)
        for part in cloud.names(f"{name}/parts")
        for file, signature in fetch(cloud, f"{name}/parts/{part}/record.json")
        .get("files", {})
        .items()
    }


def settings_in(state: Path) -> dict[str, str]:
    """The settings in a save: the second of its texts (Run::keep), each after its size."""
    with open(state, "rb") as file:
        text = b""
        for _ in range(2):
            size = int.from_bytes(file.read(64 + 8)[64:], "little")
            text = file.read(64 + size)[64:]
    lines = [line.partition(" ") for line in text.decode().splitlines()]
    return {name: value for name, _, value in lines}


def set_actors(job: dict[str, Any], args: argparse.Namespace, is_new: bool) -> None:
    """Which machines play for the run, by the flags of `start`. A run that is there has actors only
    if it began with them, and a program for the CPU too."""
    given = (args.actor_gpu, args.actor_cores, args.cpu_actors, args.most_gpus)
    if args.actors is None and not any(given):
        return
    on = job.setdefault("actors", {})
    last = on.get("gpu", {"gpu": job["gpu"], "rates": CORES, "most": 9})
    cores = (args.actor_cores,) if args.actor_cores else tuple(map(int, last["rates"]))
    if args.actor_cores == "auto":
        cores = CORES
    most = args.most_gpus - 1 if args.most_gpus else last["most"]  # one is the run's
    on["gpu"] = actors(args.actor_gpu or last["gpu"], cores, job["memory"], most)
    if args.cpu_actors and (is_new or "cpu" in on):
        on["cpu"] = actors(None, (args.cpu_actor_cores,), job["memory"], 100)


def wanted(
    job: dict[str, Any], args: argparse.Namespace, last: dict[str, Any]
) -> dict[str, Any]:
    """The limit in dollars and the numbers of actors: what is given, and what it was before."""
    new = {"dollars": args.dollars, "gpu": args.actors, "cpu": args.cpu_actors}
    new = {key: last.get(key, 0) if one is None else one for key, one in new.items()}
    for kind in ("gpu", "cpu"):
        most = job.get("actors", {}).get(kind, {"most": 0})["most"]
        if not 0 <= (1 if new[kind] == "auto" else new[kind]) <= most:
            raise SystemExit(
                f"{new[kind]} {kind.upper()} actors: this run can have {most}"
            )
    if new["gpu"] == "auto" and new["cpu"]:
        raise SystemExit("--actors auto is for GPU actors alone")
    return new


def is_number(text: str) -> bool:
    try:
        float(text)
    except ValueError:
        return False
    return True


def count_of(text: str) -> int | str:
    return text if text == "auto" else int(text)


def price(cloud: Modal, name: str, job: dict[str, Any], new: dict[str, Any]) -> str:
    """The machines, their dollars an hour, and how far the limit goes."""
    text, rate = job["gpu"], job["rate"]
    for kind in ("gpu", "cpu"):
        if count := new[kind]:
            on = job["actors"][kind]
            if count == "auto":
                count, text = on["most"], text + " and up to"
            else:
                text += " and"
            text += f" {count} {on['gpu'] or str(on['cores']) + '-core'} actors"
            rate += count * on["rates"][str(on["cores"])]
    so_far = dollars_of(spent(cloud, name), time.time())
    left = new["dollars"] - so_far
    text += f", ${rate * 3600:.2f} an hour. ${so_far:.2f} of ${new['dollars']:.2f} are spent"
    if left / rate < 2 * (STARTING + SPARE):
        raise SystemExit(f"{name}: {text}: give a higher limit with --dollars")
    least = "at least " if new["gpu"] == "auto" else ""
    return f"{text}, the rest is for {least}{left / rate / 3600:.1f} hours"


def start(cloud: Modal, args: argparse.Namespace) -> None:
    name = args.dir.name
    job, last = fetch(cloud, f"{name}/job.json"), fetch(cloud, f"{name}/start.json")
    files: dict[str, Path | bytes] = {}
    if is_new := not job:
        job, files = new_job(cloud, args)
    elif args.game or args.gpu or args.memory or args.files or "--from" in args.flags:
        raise SystemExit(
            f"{name} is on Modal already: only --dollars, --cores, its actors and the program's flags can be"
            " given. It goes on from its own save: --from it, with another name, starts another run"
        )
    elif "call" in last and cloud.is_running(last["call"]):
        raise SystemExit(f"{name} is running: `change` is for meanwhile")
    has_saved = not is_new and any(
        fetch(cloud, f"{name}/parts/{part}/record.json").get("saves")
        for part in cloud.names(f"{name}/parts")
    )
    if not is_new:
        # a save has the flags so far. So one that the program refuses is only this start's
        flags, files = files_of(args.flags)
        job["flags"] = flags if has_saved else [*job["flags"], *flags]
    if is_new or "actors" in job:
        set_actors(job, args, is_new)
    new = wanted(job, args, fetch(cloud, f"{name}/wanted.json"))
    # one that plays alone needs as many cores as an actor. With actors it plays only while it waits for games
    usual = job.get("cores") or (8 if new["gpu"] or new["cpu"] else FIRST_CORES)
    job |= machine(job["gpu"], args.cores or usual, job["memory"])
    text = price(cloud, name, job, new)
    print(f"{name}: {text}", flush=True)
    beginning = {"token": secrets.token_hex(8)}
    if files:
        cloud.write({f"{name}/{to}": file for to, file in files.items()})
    cloud.write({f"{name}/start.json": dump(beginning)})
    cloud.write({f"{name}/wanted.json": dump(new)})
    cloud.write({f"{name}/job.json": dump(job)})  # last: without it there is no run
    call = cloud.start(name, job, beginning["token"], not has_saved)
    cloud.write({f"{name}/start.json": dump({**beginning, "call": call})})
    print("started")


def change(cloud: Modal, args: argparse.Namespace) -> None:
    """What can change while a run goes on. Its containers see it within a minute."""
    name = args.dir.name
    job = fetch(cloud, f"{name}/job.json")
    if not job:
        raise SystemExit(f"there is no run {name} on Modal")
    new = wanted(job, args, fetch(cloud, f"{name}/wanted.json"))
    text = price(cloud, name, job, new)
    files: dict[str, Path | bytes] = {f"{name}/wanted.json": dump(new)}
    if (args.dir / "live").exists():
        files[f"{name}/live"] = args.dir / "live"
    cloud.write(files)
    print(f"{name}: {text}")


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
    files = files_there(cloud, name)
    for part in cloud.names(f"{name}/parts"):
        folder = f"{name}/parts/{part}"
        record = fetch(cloud, f"{folder}/record.json")
        for save, inside in record.get("saves", {}).items():
            if args.all and not (args.follow and running):  # a large file: once
                for file in {"state", "trees"} & inside.keys():
                    files[file] = f"{folder}/{save}/{file}", inside[file]
    weights = sorted(file for file in files if file.startswith("weights/"))
    for file in [] if args.all else weights[:-1]:
        del files[file]
    states = [file for file in files if file.startswith("states/")]
    wanted_state = f"states/{args.state:06}/state" if args.state is not None else ""
    if wanted_state and wanted_state not in states and not args.follow:
        raise SystemExit(f"{name} has no save that stays after {args.state} epochs")
    for file in states:
        if file != wanted_state:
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
    if newest and "warnings" in record["files"] and (here / "warnings").exists():
        print((here / "warnings").read_text(), end="")
    metrics = here / "metrics.jsonl"
    if metrics.exists() and (rows := metrics.read_text().splitlines()):
        row = json.loads(rows[-1])
        print(f"epoch {row['step']}: loss {row['loss']}, {row['epoch_seconds']:.0f} s")
    if states:
        print("saves that stay on Modal: " + ", ".join(s.split("/")[1] for s in states))
    containers = spent(cloud, name)
    limit = fetch(cloud, f"{name}/wanted.json")
    for kind in ("gpu", "cpu") if running else ():
        count = limit[kind]
        of_kind = [one for one in containers if one.get("who", "").startswith(kind)]
        play = sum(
            time.time() - one["at"] < SILENT and not one["ended"] for one in of_kind
        )
        if count == "auto":
            count = record.get("auto", 2)
        if count or play:
            print(f"{play} of {count} {kind.upper()} actors run")
        crashes = [one for one in of_kind if one["ended"].startswith("crashed")]
        if crashes:
            print(
                f"{len(crashes)} have {max(crashes, key=lambda one: one['at'])['ended']}"
            )
    print(
        f"${dollars_of(containers, time.time()):.2f} of ${limit['dollars']:.2f} spent,"
        f" ${rate_of(containers) * 3600:.2f} an hour",
        flush=True,
    )
    return "" if running else text


def stop(cloud: Modal, args: argparse.Namespace) -> None:
    """Asks the run to save and end, then sees to it that nothing of it is left."""
    name = args.dir.name
    last = fetch(cloud, f"{name}/start.json")
    # without a call, `start` was cut off: its container may be there, and is paid for
    if not last or not (apps := cloud.apps(name)):
        raise SystemExit(f"{name} isn't running")
    cloud.write({f"{name}/stop.json": dump({"token": last["token"]})})
    print(f"{name} saves and ends within a minute or two", flush=True)
    asked = time.time()
    while apps and time.time() - asked < 2 * PATIENCE:
        time.sleep(5)
        # all that is left of it once its own container has ended, or doesn't answer. A dataset has several
        calls = last.get("calls") or ([last["call"]] if "call" in last else [])
        if time.time() - asked > PATIENCE or (
            calls and not any(map(cloud.is_running, calls))
        ):
            for app in apps:
                cloud.end(app)
        apps = cloud.apps(name)
    if apps:
        raise SystemExit(f"{name} still runs on Modal: see its dashboard, or try again")
    print(f"nothing of {name} runs any more")


def main(argv: list[str], cloud: Any = Modal) -> None:
    parser = argparse.ArgumentParser(description="Training runs on Modal's GPUs")
    commands = parser.add_subparsers(required=True)
    for command in (start, sync, change, stop):
        sub = commands.add_parser(command.__name__)
        sub.set_defaults(command=command)
        sub.add_argument("dir", type=Path, help="the run's directory here")
        if command is start:
            sub.epilog = "The program's own flags come after --"
            sub.add_argument("game", nargs="?", help="its folder in games/")
            sub.add_argument("--gpu", choices=GPUS)
            sub.add_argument("--cores", type=int, help="16 if not given, 8 with actors")
            sub.add_argument(
                "--memory", type=int, help="GiB, 24 if not given, 16 with actors"
            )
            sub.add_argument("--actor-gpu", choices=GPUS, help="--gpu if not given")
            sub.add_argument("--actor-cores", type=count_of, help="auto if not given")
            sub.add_argument(
                "--cpu-actor-cores", type=int, default=16, help="16 if not given"
            )
            sub.add_argument(
                "--most-gpus", type=int, help="all the run's: 10 if not given"
            )
            sub.add_argument("--with", dest="files", type=Path, action="append", default=[],
                             help="a file in the home directory that the game reads")  # fmt: skip
        if command in (start, change):
            sub.add_argument("--dollars", type=float, help="the whole run's limit")
            sub.add_argument(
                "--actors", type=count_of, help="other GPUs that play for it, or auto"
            )
            sub.add_argument("--cpu-actors", type=int, help="and machines without one")
        if command is sync:
            sub.add_argument(
                "--all", action="store_true", help="all weights, and the save"
            )
            sub.add_argument(
                "--state",
                type=int,
                help="the save after so many epochs, by --keep-every",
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
