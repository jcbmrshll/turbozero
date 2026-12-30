"""What runs in a container on Modal: a run's own, a `Learner`, and those that play for it, each an
`Actor`. cloud.py starts the first, and says what is where on the Volume. A `Maker` is something else: one of
the machines that make a dataset, which cloud_dataset.py starts.

A container writes only files of its own, so one that is late, or that should have ended, spoils
nothing. The last part is the run's, and a new one goes on from the newest save that is whole.

The learner starts the actors, one call to Modal for each, and another for one that is lost. The
programs meet in play/ as they would on one disk: `Learner` and `Actor` carry its files over the
Volume every PLAY seconds. All count the dollars of all, so they stop at the same limit, and an actor
that hears nothing of the learner for LOST seconds ends.
"""

import hashlib
import json
import math
import os
import shutil
import signal
import subprocess
import threading
import time
import zlib
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any, NoReturn

VOLUME = "turbozero"

# seconds
CYCLE = 30  # between two copies to the Volume
PLAY = 5  # between two looks at what the learner and its actors sent
SILENT = 90  # a container that has written nothing for as long is gone
PATIENCE = 180  # how long a new one waits for the one before it
# an actor that has heard nothing of its learner for as long ends, and is ended if it says nothing
LOST = 600
STARTING = 60  # paid for before a container's Python runs, at most
AWAITED = 900  # how long the run goes easy on idle GPUs while an actor is on its way
SPARE = 90  # to stop and save in, before the dollars are spent
ATTEMPT = 23.5 * 3600  # Modal ends a call after 24 hours

STARVED = 3  # the program's exit status if a GPU had too little to do
# the run does after these, in another container
GOES_ON = ("interrupted", "a day is over")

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


def is_parcel(path: Path) -> bool:
    """Whether a file of play/ is whole (core/exchange.h)."""
    if not path.exists():
        return False
    head, _, rest = path.read_bytes().partition(b"\n")
    return head == b"%d %d" % (len(rest), zlib.crc32(rest))


def head_of(path: Path) -> bytes:
    """Its first line, which tells two of them apart."""
    if not path.exists():
        return b""
    with open(path, "rb") as file:
        return file.readline(64)


def dollars_of(spent: Iterable[dict[str, Any]], read_at: float) -> float:
    """What containers cost by now, by what they wrote before `read_at`. One that hasn't said that it
    ended is paid for until it has been silent for SILENT seconds."""
    now = time.time()
    return sum(
        one["dollars"]
        + one["rate"] * max(0, min(now - one["at"], SILENT + now - read_at))
        for one in spent
        if one
    )


def rate_of(spent: Iterable[dict[str, Any]]) -> float:
    """Dollars a second, of those that run."""
    return sum(one["rate"] for one in spent if one and time.time() - one["at"] < SILENT)


def best_fleet(
    row: dict[str, Any], learner: float, actor: float, most: int
) -> tuple[int, str] | None:
    """How many actors make an epoch cheapest, by an epoch's metrics and what a learner and an actor
    cost a second, and why. It is one of the two whole numbers around what the training can use: with
    the lower the learner plays too, and with the higher some positions are dropped."""
    if not row.get("fleet_samples_per_s"):
        return None
    each = row["fleet_samples_per_s"] / row["fleet_actors"]
    busy, wait = (
        row["train_seconds"] + row["other_seconds"],
        row["learner_wait_seconds"],
    )
    made, own = row["positions_made"], row["positions_own"]
    here = own / wait if own and wait else each  # what the learner plays a second

    def seconds(count: int) -> float:
        return busy + max(0, made - count * each * busy) / (count * each + here)

    def dollars(count: int) -> float:
        return (learner + count * actor) * seconds(count)

    needed = made / (each * busy)
    around = {min(max(n, 1), most) for n in (math.floor(needed), math.ceil(needed))}
    order = sorted(around, key=dollars)
    prices = [f"{n}: {seconds(n):.1f} s and ${dollars(n):.4f}" for n in order]
    why = f"training can use {needed:.1f}; an epoch with {', with '.join(prices)}"
    return order[0], why


def best_cores(row: dict[str, Any], sizes: list[int]) -> tuple[int, str] | None:
    """How many cores an actor should have, by an epoch's metrics, and why."""
    if not (needed := row.get("fleet_cores_needed")):
        return None
    enough = [n for n in sizes if n >= needed] or [max(sizes)]
    return min(enough), f"its GPU keeps {needed:.1f} busy"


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


def source_state(runs: Path, source: str) -> Path:
    """The save of another run to start from: its newest, or of a/states/000400 that one."""
    name, _, kept = source.partition("/")
    if not kept:
        if not (found := newest_save(runs / name)):
            raise Ended(f"{name} has no save to start from")
        return found[0] / found[1] / "state"
    for part in reversed(parts_of(runs / name)):
        wanted = read(part / "record.json").get("files", {}).get(f"{kept}/state")
        if wanted and is_whole(part / kept / "state", wanted):
            return part / kept / "state"
    raise Ended(f"{source} isn't there, or isn't whole")


class Container:
    """Runs a program until it ends or has to, and counts the dollars, its own and the others'."""

    who = "learner"

    def __init__(self, volume: Any, run: Path, token: str, me: str, work: Path):
        self.volume, self.run, self.token, self.me = volume, run, token, me
        self.work, self.dir = work, work / "run"  # `dir` is the program's
        self.began, self.pause = time.time(), CYCLE  # between two exchanges
        self.others: list[dict[str, Any]] = []  # what others wrote in spent/
        self.looked = self.counted = 0.0  # when it read that, and when it wrote its own
        self.told: str | None = None  # why to stop, by what the Volume says
        self.ended = ""  # why it did
        self.done = threading.Event()
        volume.reload()
        self.job, self.wanted = read(run / "job.json"), read(run / "wanted.json")
        self.rate = self.job["rate"]
        if (run / "home").exists():
            shutil.copytree(run / "home", Path.home(), dirs_exist_ok=True)
        if (run / "files").exists():  # those that the program's flags name
            shutil.copytree(run / "files", work / "files")

    def exchange(self) -> None:
        """Reads what is on the Volume for this container, and copies what is new. No file there may be
        open at the reload, so while the program runs nothing else here touches it."""
        raise NotImplementedError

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
                elif why and self.dollars() > self.wanted["dollars"]:
                    child.kill()
        except BaseException:  # Modal wants the machine back, in 30 seconds
            child.terminate()
            try:
                child.wait(12)
            except subprocess.TimeoutExpired:
                child.kill()
            self.done.set()
            copier.join()
            self.ended = "interrupted"
            self.surely_exchange()
            raise
        self.done.set()
        copier.join()
        if why and child.returncode == -signal.SIGKILL:
            return f"{why}, before it could save"
        if child.returncode == STARVED:
            return (self.dir / "status").read_text()
        if child.returncode and not why:
            last = (self.dir / "log").read_text(errors="replace").splitlines()[-1:]
            return f"crashed: {last[0] if last else child.returncode}"
        return why or "finished"

    def reason(self) -> str | None:
        """Why the program has to stop now."""
        limit = self.wanted["dollars"]
        if self.dollars() > limit - (self.rate + rate_of(self.others)) * SPARE:
            return f"stopped: ${self.dollars():.2f} of ${limit:.2f} are spent"
        if time.time() - self.began > ATTEMPT:
            return "a day is over"
        return self.told

    def guard(self) -> None:
        """Ends this process ten minutes after the dollars are spent, in case it hangs."""
        while self.dollars() < self.wanted["dollars"] + 600 * self.rate:
            time.sleep(10)
        os._exit(1)

    def own_dollars(self) -> float:
        return self.rate * (time.time() - self.began + STARTING)

    def dollars(self) -> float:
        """The whole run's."""
        return self.own_dollars() + dollars_of(self.others, self.looked)

    def count(self) -> None:
        """Says what it spent, and reads what the others did and what is wanted by now."""
        one = {
            "who": self.who,
            "dollars": self.own_dollars(),
            "at": time.time(),
            "rate": 0 if self.ended else self.rate,
            "ended": self.ended,
        }
        mine = self.run / "spent" / f"{self.me}.json"
        place([dump(one)], mine)
        files = [path for path in mine.parent.glob("*.json") if path != mine]
        self.others = [read(path) for path in files]
        self.looked = self.counted = time.time()
        self.wanted = read(self.run / "wanted.json") or self.wanted

    def keep_exchanging(self) -> None:
        while not self.done.wait(self.pause):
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
            self.failed()
            print(f"a copy to the Volume failed: {e!r}", flush=True)
            return False
        return True

    def failed(self) -> None:
        pass


class Actor(Container):
    """Plays for the run while there is a learner, and brings it the positions."""

    def __init__(self, *args: Any, who: str, cores: int):
        super().__init__(*args)
        self.who, self.kind, self.pause = who, who.split("-")[0], PLAY
        rates = self.job["actors"][self.kind]["rates"]
        self.rate = rates[str(cores)]
        # the learner knows it by this, which no two containers share
        self.flags = ["--name", f"{who}-{self.me.split('-')[-1][-6:]}"]
        if cores < max(map(int, rates)):
            self.flags += ["--max-gpu-idle", "1"]  # `replace_starved` sees to it
        self.learner: tuple[Path, dict[str, Any]] = Path(), {}  # its part and record
        self.heard = self.began  # when that last changed

    def main(self) -> str:
        """Returns why it ended."""
        self.dir.mkdir(parents=True)
        self.surely_exchange()
        while not self.reason() and not self.has_program():
            time.sleep(PLAY)
            self.surely_exchange()
        program = "program" if self.kind == "gpu" else "program-cpu"
        command = [str(self.work / "program" / program), "--play", str(self.dir)]
        command += self.flags
        self.ended = self.reason() or self.watch(command)
        self.surely_exchange()
        return self.ended

    def has_program(self) -> bool:
        """Copies the learner's, once that is there."""
        part, record = self.learner
        if record.get("token") != self.token or "program" not in record:
            return False
        for name, wanted in record["program"].items():
            if copy(part / "program" / name, self.work / "program" / name) != wanted:
                return False
            (self.work / "program" / name).chmod(0o755)
        return True

    def exchange(self) -> None:
        self.volume.reload()
        self.look()
        if self.ended or time.time() - self.counted >= CYCLE:
            self.count()
        network, mine = self.run / "play/network", self.dir / "play/network"
        if head_of(network) != head_of(mine) and is_parcel(network):
            copy(network, mine)
        made = [p for p in self.dir.glob("play/positions/*/*") if not p.suffix]
        for path in made:
            copy(path, self.run / path.relative_to(self.dir))
        self.volume.commit()
        for path in made:
            path.unlink()

    def look(self) -> None:
        now, part = time.time(), (parts_of(self.run) or [Path()])[-1]
        if (learner := (part, read(part / "record.json"))) != self.learner:
            self.learner, self.heard = learner, now
        record = self.learner[1]
        ended = record.get("token") == self.token and record.get("ended")
        if read(self.run / "start.json").get("token", self.token) != self.token:
            self.told = "the run was started again"
        elif read(self.run / "stop.json").get("token") == self.token:
            self.told = "stopped"
        elif ended and ended not in GOES_ON:
            self.told = "the run has ended"
        elif now - self.heard > LOST:
            self.told = "the learner is lost"


class Learner(Container):
    """The run's container. It trains, and starts the actors if there are to be any."""

    def __init__(self, *args: Any, built: Path, cloud: Any, functions: dict[str, str]):
        super().__init__(*args)
        self.built = built  # the program and its data, if this start built them
        self.cloud, self.functions = cloud, functions  # actors are calls of these
        self.record: dict[str, Any] = {
            "token": self.token,
            "beat": 0,
            "files": {},
            "saves": {},
            "calls": {},  # the actors', and when they were made
            "again": [],  # when one was made in the place of one that had ended
            # how many GPU actors there should be, and the cores of the next, if `choose` is to say
            "auto": 2,
            "cores": self.job["actors"]["gpu"]["cores"] if "actors" in self.job else 0,
            "starved": [],  # the actors replaced as their GPUs had too little to do, by their programs' names
            "least": 0,  # cores, as fewer were too few for one of those
        }
        self.stamps: dict[str, Any] = {}  # of the files as last copied
        self.saves = 0
        self.part = Path()  # its folder in parts/, once the run is its own
        self.carried: set[str] = set()  # the files of positions that came
        self.covered: set[str] = set()  # those that the save before the last has
        self.exchanges = 0
        if "actors" in self.job:
            self.pause = PLAY

    def main(self) -> str:
        """Returns how the run ended."""
        self.take_over()
        try:
            command = self.prepare()
        except Ended as e:
            self.leave(str(e))
        self.surely_exchange()
        self.ended = self.reason() or self.watch(command)
        self.surely_exchange()
        if self.ended == "a day is over":
            raise Again
        for call in self.record["calls"].values():
            self.cloud.cancel(call["id"])
        return self.ended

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
        if before and before.get("token") == self.token:  # its actors go on
            kept = ("calls", "again", "auto", "cores", "starved", "least")
            self.record |= {key: before[key] for key in kept}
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
        self.ended = why
        self.count()
        if self.part.name:
            self.vouch()
        self.volume.commit()
        raise Ended(why)

    # The program

    def prepare(self) -> list[str]:
        """Lays out the program, its data and the save it goes on from. Returns its command."""
        (self.dir / "weights").mkdir(parents=True)
        program, flags = self.work / "program", list(self.job["flags"])
        if "actors" in self.job:
            flags += ["--distributed", "1"]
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
                given, to = self.run / "given" / source, self.work / "from" / source
                if not given.exists():
                    given = source_state(self.run.parent, source).parent
                    # and the files that its settings name, which the actors need too
                    other = self.run.parent / source.partition("/")[0]
                    for path in (other / "files").glob("*/*"):
                        name = path.relative_to(other)
                        if not (self.run / name).exists():
                            copy(path, self.run / name)
                            copy(path, self.work / name)
                if given.suffix == ".weights":
                    copy(given, to)
                else:
                    copy(given / "state", to / "state")
                flags += ["--from", f"../from/{source}"]
        # it stays with the run, which goes on with the same one
        self.record["program"] = {
            str(path.relative_to(program)): copy(
                path, self.part / "program" / path.relative_to(program)
            )
            for path in program.rglob("*")
            if path.is_file()
        }
        self.volume.commit()
        (program / "program").chmod(0o755)
        return [str(program / "program"), "--dir", str(self.dir), *flags]

    # The Volume

    def failed(self) -> None:
        self.stamps.clear()

    def exchange(self) -> None:
        self.volume.reload()
        mine = self.is_mine()
        if not mine:
            self.told = "another container has the run"
        elif read(self.run / "stop.json").get("token") == self.token:
            self.told = "stopped"
        elif "actors" in self.job:
            self.carry()
        if not self.done.is_set() and self.exchanges % round(CYCLE / self.pause):
            self.volume.commit()
            self.exchanges += 1
            return
        if self.is_new(self.run / "live"):
            copy(self.run / "live", self.dir / "live")
        self.count()
        rate = self.rate + rate_of(self.others)
        money = f"dollars_spent {self.dollars()}\ndollars_per_hour {rate * 3600}\n"
        place([(money + self.choose()).encode()], self.dir / "add")
        # The program deletes a file of positions here once a save has it, so before the look at the save
        gone = {name for name in self.carried if not (self.dir / name).exists()}
        saves = self.record["saves"]
        if has_saved := self.is_new(self.dir / "state"):
            self.saves += 1
            # the logs after it, as they need all it counts on
            logs = [self.dir / name for name in ("metrics.jsonl", "changes.jsonl")]
            saves[f"save-{self.saves:05}"] = {
                path.name: copy(path, self.part / f"save-{self.saves:05}" / path.name)
                for path in (self.dir / "state", self.dir / "trees", *logs)
                if path.exists()
            }
        names = ("status", "warnings", "config.json", "metrics.jsonl", "changes.jsonl")
        names += ("log", "from.json")
        kept = list(self.dir.glob("states/*/state"))
        for path in (
            *kept,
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
        self.vouch()
        for path in kept:  # large, and safe there from now on
            path.unlink()
        if mine and len(saves) == 2:
            own = [self.part / name for name in saves]
            for save in self.run.glob("parts/*/save-*"):
                if save.parent <= self.part and save not in own:
                    shutil.rmtree(save, ignore_errors=True)
            if has_saved:  # both saves have these
                for name in self.covered:
                    (self.run / name).unlink(missing_ok=True)
                self.carried -= self.covered
            self.volume.commit()
        if has_saved:
            self.covered = gone & self.carried
        if (
            "actors" in self.job
            and mine
            and not self.done.is_set()
            and not self.reason()
        ):
            self.tend()
        self.exchanges += 1

    def vouch(self) -> None:
        self.record["beat"] += 1
        if self.ended:
            self.record["ended"] = self.ended
        place([dump(self.record)], self.part / "record.json")
        self.volume.commit()

    def is_new(self, path: Path) -> bool:
        if not path.exists():
            return False
        stat, last = path.stat(), self.stamps.get(str(path))
        self.stamps[str(path)] = (stat.st_ino, stat.st_size, stat.st_mtime_ns)
        return self.stamps[str(path)] != last

    # The actors

    def carry(self) -> None:
        """The network to them, and to the program here what they played."""
        if self.is_new(network := self.dir / "play/network"):
            copy(network, self.run / "play/network")
        for path in self.run.glob("play/positions/*/*"):
            name = str(path.relative_to(self.run))
            if name not in self.carried and not path.suffix and is_parcel(path):
                copy(path, self.dir / name)
                self.carried.add(name)

    def choose(self) -> str:
        """How many GPU actors there should be, and the cores of those that start from now on, where
        that is left to the run. Returns the metrics that say so."""
        path, text = self.dir / "metrics.jsonl", ""
        lines = path.read_text().split("\n")[-4:-1] if path.exists() else []
        rows, on = (
            [json.loads(line) for line in lines],
            self.job.get("actors", {}).get("gpu"),
        )
        if on and len(sizes := [int(n) for n in on["rates"]]) > 1:
            enough = [n for n in sizes if n >= self.record["least"]]
            found = [best_cores(row, enough) for row in rows]
            cores = self.agreed("cores", found, "cores for each new actor")
            text += f"fleet_cores_wanted {cores}\n"
        if self.wanted["gpu"] == "auto":
            rate = on["rates"][str(self.record["cores"])]
            found = [best_fleet(row, self.rate, rate, on["most"]) for row in rows]
            text += f"fleet_actors_wanted {self.agreed('auto', found, 'actors')}\n"
        return text

    def agreed(self, key: str, found: list[tuple[int, str] | None], what: str) -> int:
        """The number in the record: another once three epochs in a row say so."""
        numbers = {one[0] if one else None for one in found}
        if len(found) == 3 and len(numbers) == 1 and found[2]:
            number, why = found[2]
            if number != self.record[key]:
                self.record[key] = number
                with open(self.dir / "log", "a") as log:
                    log.write(f"{number} {what} from now on: {why}\n")
        return self.record[key]

    def players(self) -> dict[str, tuple[str, int]]:
        """By the program's list of its actors, for each of ours the name of its program and for how many
        epochs in a row its GPU had too little to do."""
        path = self.dir / "play/actors"
        rows = path.read_text().splitlines()[1:] if path.exists() else []
        return {
            name.rpartition("-")[0]: (name, int(epochs))
            for name, *_, epochs in map(str.split, rows)
            if name not in self.record["starved"]
        }

    def replace_starved(self) -> None:
        """Ends each actor whose GPU had too little to do for two epochs, if it can have more cores. The
        program ends the run after three where that can't be."""
        calls, sizes = self.record["calls"], self.job["actors"]["gpu"]["rates"]
        for who, (name, epochs) in self.players().items():
            if epochs < 2 or who not in calls:
                continue
            if not (more := [n for n in map(int, sizes) if n > calls[who]["cores"]]):
                continue
            self.record["least"] = max(self.record["least"], min(more))
            self.record["cores"] = max(self.record["cores"], self.record["least"])
            self.record["starved"].append(name)
            with open(self.dir / "log", "a") as log:
                log.write(f"{who} had too few cores, {calls[who]['cores']}: another"
                          f" with {self.record['cores']} takes its place\n")  # fmt: skip
            self.cloud.cancel(calls.pop(who)["id"])

    def tend(self) -> None:
        """Starts actors where some are missing, and ends those that are too many. One that waits for a
        machine is a call that runs, and costs nothing."""
        now, calls, again = time.time(), self.record["calls"], self.record["again"]
        wanted, before = self.wanted, dump(self.record)
        counts = {k: wanted[k] for k in self.job["actors"]}
        if counts.get("gpu") == "auto":
            counts["gpu"] = self.record["auto"]
        names = [f"{k}-{i + 1}" for k in counts for i in range(counts[k])]
        again[:] = [at for at in again if at > now - 3600]
        try:
            self.replace_starved()
            for name in calls.keys() - set(names):
                self.cloud.cancel(calls[name]["id"])
                del calls[name]
            for name in names:
                if name in calls:
                    call = calls[name]
                    said = [one for one in self.others if one.get("who") == name]
                    last = max(said, key=lambda one: one["at"], default={"at": 0})
                    if (
                        call["at"] < last["at"] < self.looked - LOST
                        and not last["ended"]
                    ):
                        self.cloud.cancel(call["id"])  # it hangs
                    elif self.cloud.is_running(call["id"]):
                        continue
                    if len(again) >= max(5, 2 * len(names)):
                        print("too many actors ended in an hour", flush=True)
                        break
                    again.append(now)
                kind, cores = name.split("-")[0], self.record["cores"]
                if kind == "cpu":
                    cores = self.job["actors"]["cpu"]["cores"]
                call = self.cloud.spawn(
                    self.functions[f"{kind}-{cores}"],
                    self.run.name,
                    self.token,
                    name,
                    cores,
                )
                calls[name] = {"id": call, "at": now, "cores": cores}
        except Exception as e:  # noqa: BLE001 - the network's; the next time does it
            print(f"the actors can't be seen to: {e!r}", flush=True)
        here, awaited = self.players(), self.dir / "play/awaited"
        if any(n not in here and now - calls[n]["at"] < AWAITED for n in calls):
            place([b""], awaited)
        else:
            awaited.unlink(missing_ok=True)
        if dump(self.record) != before:
            self.vouch()


class Maker(Container):
    """Makes files of a dataset (cloud_dataset.py). Each is copied to the Volume once it is whole, with its
    size and SHA-256 beside it, by which it counts as made."""

    # without another file for so long, the program hangs. One takes minutes
    SLOW: float = 1800

    def __init__(self, *args: Any, who: str, files: list[int], built: Path):
        super().__init__(*args)
        self.who, self.files, self.built = who, files, built
        self.newest = self.began  # when it made its last file

    def main(self) -> str:
        """Returns why it ended."""
        self.dir.mkdir(parents=True)
        shutil.copytree(self.built, self.work / "program")
        weights = self.work / "teacher.weights"
        if copy(self.run / "teacher.weights", weights) != self.job["weights"]:
            raise Ended("the weights are damaged")
        self.surely_exchange()
        # those that are there already are from this call too, if Modal has moved it to another machine
        there = made(self.run)
        left = " ".join(str(n) for n in self.files if n not in there)
        command = [str(self.work / "program/program"), "--weights", str(weights)]
        command += ["--dir", str(self.dir), "--files", left, *self.job["flags"]]
        self.ended = self.reason() or (self.watch(command) if left else "finished")
        self.surely_exchange()
        return self.ended

    def exchange(self) -> None:
        self.volume.reload()
        if read(self.run / "stop.json").get("token") == self.token:
            self.told = "stopped"
        elif read(self.run / "start.json").get("token", self.token) != self.token:
            self.told = "the dataset was started again"
        elif time.time() - self.newest > self.SLOW:
            self.told = f"it hangs: no file in {self.SLOW / 60:.0f} minutes"
        self.count()
        whole = sorted(self.dir.glob("*.games"))
        for path in whole:
            signature = copy(path, self.run / "made" / path.name)
            place(
                [dump({"file": signature})],
                self.run / "made" / f"{path.name}.json",
            )
            self.newest = time.time()
        if (self.dir / "log").exists():
            copy(self.dir / "log", self.run / "logs" / f"{self.who}-{self.me}")
        self.volume.commit()
        for path in whole:
            path.unlink()


def made(dataset: Path) -> set[int]:
    """The numbers of the files that are whole on the Volume."""
    return {int(p.name.split(".")[0]) for p in dataset.glob("made/*.json")}


class Calls:
    """Modal's calls of functions: each is a container, or waits for one."""

    def __init__(self) -> None:
        import modal

        self.modal = modal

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

    def spawn(self, function: str, *args: Any) -> str:
        return self.modal.Function.from_id(function).spawn(*args).object_id

    def cancel(self, call: str) -> None:
        self.modal.FunctionCall.from_id(call).cancel(terminate_containers=True)


def container(name: str, token: str, cores: int) -> tuple[Any, Path, str, str, Path]:
    """What a container is made of, in Modal."""
    import modal

    # the program starts a thread for each CPU it may use: more than are paid for would only wait
    os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:cores])
    print(f"{len(os.sched_getaffinity(0))} CPUs, {cores} asked for", flush=True)
    volume, me = modal.Volume.from_name(VOLUME), os.environ["MODAL_TASK_ID"]
    return volume, Path("/volume") / name, token, me, Path("/work")


def train(name: str, token: str, cores: int, functions: dict[str, str]) -> str:
    """What `start` calls."""
    args = container(name, token, cores)
    learner = Learner(*args, built=Path("/built"), cloud=Calls(), functions=functions)
    threading.Thread(target=learner.guard, daemon=True).start()
    try:
        return learner.main()
    except Ended as e:
        return str(e)


def play(name: str, token: str, who: str, cores: int) -> str:
    """What the learner calls, once for each actor."""
    actor = Actor(*container(name, token, cores), who=who, cores=cores)
    threading.Thread(target=actor.guard, daemon=True).start()
    return actor.main()


def make(name: str, token: str, who: str, cores: int, files: list[int]) -> str:
    """What cloud_dataset.py calls, once for each machine."""
    args = container(name, token, cores)
    maker = Maker(*args, who=who, files=files, built=Path("/built"))
    threading.Thread(target=maker.guard, daemon=True).start()
    try:
        return maker.main()
    except Ended as e:
        return str(e)
