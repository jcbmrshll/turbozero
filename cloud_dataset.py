"""Makes a dataset on Modal's GPUs: games that a network plays against itself, with all that its searches found.
games/othello/generate.cuh makes the files, games/othello/dataset.py reads and checks them.

    uv run cloud_dataset.py start data/a othello/12x128/generate.cu --weights r1780.weights \\
        --files 490 --machines 10 --dollars 45 -- --seed 1
    uv run cloud_dataset.py sync data/a --follow    # brings the files, until all are here
    uv run cloud_dataset.py stop data/a             # those that are whole stay
    uv run cloud_dataset.py start data/a --dollars 60               # makes those that are missing
    uv run cloud_dataset.py start data/a --files 600 --dollars 75   # and more of them

`start` shares the missing files out to the machines. A file has the same bytes whichever makes it, so nothing is
lost but time when one goes away. They stop at one limit in dollars, all together. What is on the Volume, in a folder
named like the one here:

    job.json          what the first `start` was asked for, and teacher.weights
    start.json        the newest start: its token, its calls
    stop.json         what `stop` sends
    wanted.json       the limit in dollars, and how many files
    spent/<id>.json   each machine's dollars, and why it ended
    made/             000012.games, and 000012.games.json with its size and SHA-256 once it is whole
    logs/             what each machine's program printed
"""

import argparse
import hashlib
import re
import secrets
import sys
import time
from pathlib import Path
from typing import Any

import cloud
from cloud_container import (
    CYCLE,
    SPARE,
    STARTING,
    dollars_of,
    dump,
    make,
    pieces_of,
    place,
    rate_of,
)


class Modal(cloud.Modal):
    def start_makers(
        self, name: str, job: dict[str, Any], token: str, shares: list[list[int]]
    ) -> list[str]:
        """Starts a machine for each share of the files. Returns the calls' ids."""
        app, image = self.modal.App(f"turbozero-{name}"), self.image(job, True)
        # Modal starts one again by itself if it takes the machine away. What it makes then is what is missing
        maker = self.function(
            app, image, make, job, timeout=24 * 3600, max_containers=len(shares)
        )
        with app.run(detach=True):
            return [
                maker.spawn(
                    name, token, f"maker-{i + 1}", job["cores"], share
                ).object_id
                for i, share in enumerate(shares)
            ]


def sources() -> str:
    """A hash of all that the program is built from: files of one dataset are to be one program's."""
    sha = hashlib.sha256()
    paths = [
        p for folder in ("core", "games") for p in (cloud.REPO / folder).rglob("*")
    ]
    paths += [cloud.REPO / "build.sh", cloud.REPO / "toolchain.sh"]
    for path in sorted(paths):
        if path.suffix in (".h", ".cuh", ".cu", ".sh") and "tests" not in path.parts:
            sha.update(str(path.relative_to(cloud.REPO)).encode() + path.read_bytes())
    return sha.hexdigest()


def made(cloud_: Modal, name: str) -> dict[int, str]:
    """The files that are whole on the Volume."""
    return {
        int(file.split(".")[0]): file[: -len(".json")]
        for file in cloud_.names(f"{name}/made")
        if file.endswith(".json")
    }


def start(cloud_: Modal, args: argparse.Namespace) -> None:
    name = args.dir.name
    job = cloud.fetch(cloud_, f"{name}/job.json")
    last = cloud.fetch(cloud_, f"{name}/start.json")
    wanted = cloud.fetch(cloud_, f"{name}/wanted.json")
    files: dict[str, Path | bytes] = {}
    if any(map(cloud_.is_running, last.get("calls", []))):
        raise SystemExit(f"{name} is being made: stop it first")
    if is_new := not job:
        if not (args.program and args.weights and args.files and args.dollars):
            raise SystemExit(
                "a new one needs a program, --weights, --files and --dollars"
            )
        if not (cloud.REPO / "games" / args.program).is_file():
            raise SystemExit(f"there is no games/{args.program}")
        sha = hashlib.sha256()
        for piece in pieces_of(args.weights):
            sha.update(piece)
        job = {
            "game": args.program,
            "flags": args.flags,
            "nvidia": cloud.nvidia(),
            "weights": [args.weights.stat().st_size, sha.hexdigest()],
            "sources": sources(),
        }
        files[f"{name}/teacher.weights"] = args.weights
    elif args.program or args.weights or args.flags:
        raise SystemExit(
            f"{name} is there: its program, weights and flags stay as they are"
        )
    elif job["sources"] != sources() or job["nvidia"] != cloud.nvidia():
        raise SystemExit(
            f"{name} was begun by another version of the program, whose other files these would not fit."
            " Go back to that commit"
        )
    gpu = args.gpu or job.get("gpu", "L40S")
    if not is_new and gpu != job["gpu"]:
        raise SystemExit(
            f"{name} is made on {job['gpu']}: another GPU rounds otherwise"
        )
    cores = args.cores or job.get("cores", 8)
    job |= cloud.machine(gpu, cores, args.memory or job.get("memory", cloud.MEMORY))
    wanted = {
        "dollars": args.dollars or wanted["dollars"],
        "files": args.files or wanted["files"],
    }
    there = made(cloud_, name)
    missing = [n for n in range(wanted["files"]) if n not in there]
    if not missing:
        raise SystemExit(f"all {wanted['files']} files of {name} are made")
    count = min(args.machines, len(missing))
    shares = [missing[i::count] for i in range(count)]
    so_far = dollars_of(cloud.spent(cloud_, name), time.time())
    left, rate = wanted["dollars"] - so_far, count * job["rate"]
    text = f"{len(missing)} of {wanted['files']} files on {count} {gpu} with {cores} cores, ${rate * 3600:.2f} an hour"
    text += f". ${so_far:.2f} of ${wanted['dollars']:.2f} are spent"
    if left / rate < 2 * (STARTING + SPARE):
        raise SystemExit(f"{text}: give a higher limit with --dollars")
    print(f"{name}: {text}, the rest is for {left / rate / 3600:.1f} hours", flush=True)
    if not args.yes:
        raise SystemExit("nothing is started: --yes does it")
    token = secrets.token_hex(8)
    files[f"{name}/start.json"] = dump({"token": token})
    files[f"{name}/wanted.json"] = dump(wanted)
    cloud_.write(files)
    cloud_.write({f"{name}/job.json": dump(job)})  # last: without it there is none
    calls = cloud_.start_makers(name, job, token, shares)
    cloud_.write({f"{name}/start.json": dump({"token": token, "calls": calls})})
    print("started")


def bring_home(cloud_: Modal, args: argparse.Namespace) -> bool:
    """Copies the files that aren't here yet. Returns whether any machine is still at it."""
    name = args.dir.name
    wanted = cloud.fetch(cloud_, f"{name}/wanted.json")
    if not wanted:
        raise SystemExit(f"there is no dataset {name} on Modal")
    calls = cloud.fetch(cloud_, f"{name}/start.json").get("calls", [])
    running = sum(map(cloud_.is_running, calls))
    there = made(cloud_, name)
    for file in there.values():
        here = args.dir / file
        if here.exists():  # it got its name once it was whole
            continue
        signature = cloud.fetch(cloud_, f"{name}/made/{file}.json")["file"]
        aside = args.dir / f"{file}.new"
        if place(cloud_.pieces(f"{name}/made/{file}"), aside) == signature:
            aside.replace(here)
        else:
            aside.unlink()
            print(f"{file} came damaged: the next sync tries again")
    here = sum((args.dir / file).exists() for file in there.values())
    spent = cloud.spent(cloud_, name)
    print(
        f"{len(there)}/{wanted['files']} files made, {here} here. {running} of {len(calls)} machines run."
        f" ${dollars_of(spent, time.time()):.2f} of ${wanted['dollars']:.2f} spent, ${rate_of(spent) * 3600:.2f} an hour",
        flush=True,
    )
    for one in spent:
        if one and one["ended"] not in ("", "finished", "interrupted"):
            print(f"{one['who']}: {one['ended']}")
    return bool(running)


def sync(cloud_: Modal, args: argparse.Namespace) -> None:
    running = True
    while running:
        try:
            running = bring_home(cloud_, args)
        except Exception as e:
            if not args.follow:
                raise
            print(f"a sync failed: {e!r}", flush=True)
        if not args.follow:
            return
        if running:
            time.sleep(CYCLE)


def main(argv: list[str], cloud_: Any = Modal) -> None:
    parser = argparse.ArgumentParser(description="Makes a dataset on Modal's GPUs")
    commands = parser.add_subparsers(required=True)
    for name, command in (("start", start), ("sync", sync), ("stop", cloud.stop)):
        sub = commands.add_parser(name)
        sub.set_defaults(command=command)
        sub.add_argument("dir", type=Path, help="where the files go here")
        if command is start:
            sub.epilog = "The program's own flags come after --"
            sub.add_argument("program", nargs="?", help="its source in games/")
            sub.add_argument("--weights", type=Path, help="the network that plays")
            sub.add_argument(
                "--files", type=int, help="how many there are to be in all"
            )
            sub.add_argument("--machines", type=int, default=10, help="10 if not given")
            sub.add_argument("--dollars", type=float, help="the limit of all it costs")
            sub.add_argument("--gpu", choices=cloud.GPUS, help="L40S if not given")
            sub.add_argument("--cores", type=int, help="8 if not given")
            sub.add_argument("--memory", type=int, help="GiB, 16 if not given")
            sub.add_argument("--yes", action="store_true",
                             help="without it, only says what it would do and cost")  # fmt: skip
        if command is sync:
            sub.add_argument(
                "--follow", action="store_true", help="until all has ended"
            )
    at = argv.index("--") if "--" in argv else len(argv)
    args = parser.parse_args(argv[:at])
    args.dir, args.flags = args.dir.absolute(), argv[at + 1 :]
    if not re.fullmatch(r"\w[\w.-]*", args.dir.name):
        raise SystemExit("a dataset's name has letters, digits, dots, - and _")
    args.command(cloud_(), args)


if __name__ == "__main__":
    main(sys.argv[1:])
