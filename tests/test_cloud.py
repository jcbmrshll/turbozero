"""cloud.py without Modal: a folder stands in for the Volume, and the containers run the core's toy
game on the CPU. A container's view of the Volume is a copy, as on Modal: it shows others' files only
after a reload, and others see its files only after a commit."""

import fcntl
import json
import os
import random
import shutil
import subprocess
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest

import cloud
import cloud_container

FLAGS = ["--epochs", "24", "--save-every", "2"]


class Dead(BaseException):
    """The container is gone, without a word."""


class Clock:
    """Stands in for `time`. `when` makes something happen the next time the test's own thread sleeps,
    where the learner runs. With one container a sleep only sets the clock on; with others beside it,
    it runs 250 times as fast."""

    def __init__(self):
        self.now, self.events, self.fast = 1000.0, [], 250
        self.others, self.last, self.lock = 0, 0.0, threading.Lock()
        self.cancelled = set()  # threads

    def time(self):
        with self.lock:
            real = time.monotonic()
            if self.others:
                # a busy machine may stop them all for seconds, which would be minutes here
                self.now += min(real - self.last, 0.02) * self.fast
            self.last = real
            return self.now

    def sleep(self, seconds):
        if self.others:
            time.sleep(seconds / self.fast)
        else:
            self.now += seconds
            time.sleep(0.002)
        me = threading.current_thread()
        if me in self.cancelled:
            self.cancelled.remove(me)
            raise KeyboardInterrupt
        if me is not threading.main_thread():
            return
        for event in list(self.events):
            condition, action = event
            if event in self.events and condition():
                self.events.remove(event)
                action()

    def beside(self, body) -> threading.Thread:
        """Runs it in a thread of its own."""

        def runs():
            try:
                body()
            except (KeyboardInterrupt, ConnectionError):
                pass
            finally:
                self.joins(-1)

        self.joins(1)
        thread = threading.Thread(target=runs, daemon=True)
        thread.start()
        return thread

    def joins(self, count):
        self.time()
        with self.lock:
            self.others += count

    def when(self, condition, action):
        self.events.append((condition, action))


class Volume:
    """One container's view, `mount`, of what is on the Volume, `server`. The files in both are the
    same ones, so nothing may write into one that is there."""

    lock = threading.Lock()

    def __init__(self, server: Path, mount: Path):
        self.server, self.mount = server, mount
        self.base: dict[str, tuple] = {}
        self.before_commit = lambda: None
        self.dead = False

    def files(self, root: Path) -> dict[str, tuple]:
        paths = [p for p in root.rglob("*") if p.is_file()]
        return {
            str(p.relative_to(root)): (p.stat().st_ino, p.stat().st_mtime_ns)
            for p in paths
        }

    def reload(self):
        if self.dead:
            raise ConnectionError
        for fd in os.listdir("/proc/self/fd"):
            try:
                path = os.readlink(f"/proc/self/fd/{fd}")
            except FileNotFoundError:  # another thread has closed it
                continue
            assert not path.startswith(f"{self.mount}/"), f"{path} is open"
        shutil.rmtree(self.mount, ignore_errors=True)
        with self.lock:
            shutil.copytree(self.server, self.mount, copy_function=os.link)
        self.base = self.files(self.mount)

    def commit(self):
        self.before_commit()
        if self.dead:
            raise ConnectionError
        files = self.files(self.mount)
        with self.lock:
            for name, stamp in files.items():
                if self.base.get(name) != stamp:
                    path = self.server / name
                    path.parent.mkdir(parents=True, exist_ok=True)
                    aside = path.with_name(path.name + ".new")
                    os.link(self.mount / name, aside)
                    aside.replace(path)
            for name in self.base.keys() - files.keys():
                path = self.server / name
                path.unlink(missing_ok=True)
                if path.parent.exists() and not any(path.parent.iterdir()):
                    path.parent.rmdir()
        self.base = files


class World:
    """The Volume seen from here, in place of cloud.Modal, and the containers that `start` began."""

    def __init__(self, tmp: Path, toy: Path, clock: Clock):
        self.tmp, self.toy, self.clock = tmp, toy, clock
        self.server = tmp / "server"
        self.server.mkdir()
        self.calls, self.running = [], set()
        self.actors = {}  # by their call: the container, and its thread
        self.spawned = []  # who, each time one was asked for
        self.cores = []  # and with how many
        self.has_machines = True
        self.waits = set()  # the calls of those without a machine
        self.lives = []  # what `apps` says
        self.stopper = threading.Thread()
        self.before = []  # who was asked for until `stops`
        self.here = tmp / "runs" / "a"
        self.run = self.server / "a"

    def pieces(self, path):
        yield (self.server / path).read_bytes()

    def names(self, folder):
        folder = self.server / folder
        return sorted(p.name for p in folder.iterdir()) if folder.exists() else []

    def write(self, files):
        for to, file in files.items():
            path = self.server / to
            with Volume.lock:
                path.parent.mkdir(parents=True, exist_ok=True)
                aside = path.with_name(path.name + ".new")
                aside.write_bytes(
                    file if isinstance(file, bytes) else file.read_bytes()
                )
                aside.replace(path)

    def is_running(self, call):
        return call in self.running

    def start(self, name, job, token, build):
        self.calls.append((name, token, build))
        self.lives.append(f"app-{len(self.calls)}")
        return f"call-{len(self.calls)}"

    def spawn(self, function, name, token, who, cores):
        assert function == f"function-{who.split('-')[0]}-{cores}"
        self.spawned.append(who)
        self.cores.append(cores)
        call = f"actor-{len(self.spawned)}"
        self.running.add(call)
        if not self.has_machines:
            self.waits.add(call)
            return call
        volume = Volume(self.server, self.tmp / call / "volume")
        args = volume, volume.mount / name, token, call, self.tmp / call / "work"
        actor = cloud_container.Actor(*args, who=who, cores=cores)

        def runs():
            try:
                actor.main()
            finally:
                self.running.discard(call)

        self.actors[call] = actor, self.clock.beside(runs)
        return call

    def cancel(self, call):
        self.waits.discard(call)
        if call in self.actors and call in self.running:
            self.clock.cancelled.add(self.actors[call][1])
        else:
            self.running.discard(call)

    def apps(self, name):
        return list(self.lives)

    def end(self, app):
        self.lives.remove(app)

    def ends(self):
        """Waits for the actors. Returns why each ended."""
        for _, thread in self.actors.values():
            thread.join(20)
            assert not thread.is_alive()
        return [actor.ended for actor, _ in self.actors.values()]

    def __call__(self, *argv):
        cloud.main([str(a) for a in argv], cloud=lambda: self)

    def begin(self, *flags, dollars=None):
        # with actors a second here is 250 there: a busy machine would spend 5 in a test
        dollars = dollars or (100 if "--actors" in flags else 5)
        game = ("othello", "--gpu", "L40S", "--cores", 2, "--memory", 8)
        game, flags = (*game, "--dollars", dollars), flags or FLAGS
        self("start", self.here, *game, *(flags if "--" in flags else ("--", *flags)))

    def stops(self):
        """`stop`, while a container goes on."""
        self.before = list(self.spawned)
        self.stopper = self.clock.beside(lambda: self("stop", self.here))

    def stopped(self):
        """Once that has ended, nothing is left."""
        self.running.clear()
        self.stopper.join(20)
        assert not self.lives

    def container(self, me: str, call: int = -1) -> cloud_container.Learner:
        name, token, build = self.calls[call]
        volume = Volume(self.server, self.tmp / me / "volume")
        built = self.toy if build else self.tmp / "nothing"
        work = self.tmp / me / "work"
        args = volume, volume.mount / name, token, me, work
        actors = cloud_container.read(self.run / "job.json").get("actors", {})
        kinds = [
            f"{kind}-{cores}" for kind in actors for cores in actors[kind]["rates"]
        ]
        functions = {which: f"function-{which}" for which in kinds}
        return cloud_container.Learner(
            *args, built=built, cloud=self, functions=functions
        )

    def part(self, container) -> Path:
        return self.run / "parts" / container.part.name

    def published(self, container, epoch: int):
        """Whether the container's program has got that far."""
        return lambda: (container.dir / f"weights/{epoch:06}.weights").exists()

    def saved(self, container, count: int):
        """Whether the Volume has had that many of its saves."""

        def there():
            record = cloud_container.read(self.part(container) / "record.json")
            return any(int(s[5:]) >= count for s in record.get("saves", {}))

        return there

    def die(self, container):
        def dies():
            container.volume.dead = True
            raise Dead

        return dies


def raises(error):
    def action():
        raise error

    return action


@pytest.fixture(scope="session")
def toy(tmp_path_factory) -> Path:
    """The program as an image has it, built once for all of pytest's processes, and what an unbroken
    run publishes, in run/."""
    shared = tmp_path_factory.getbasetemp()
    if "PYTEST_XDIST_WORKER" in os.environ:
        shared = shared.parent
    built = shared / "toy"
    with open(shared / "toy.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not (shared / "run" / "status").exists():
            program = cloud.REPO / "build/toy-cpu"
            sources = [*cloud.REPO.glob("core/**/*"), *cloud.REPO.glob("*.sh")]
            newest = max(path.stat().st_mtime for path in sources)
            if not program.exists() or program.stat().st_mtime < newest:
                build = ["./build.sh", "core/tests/toy", "--cpu"]
                subprocess.run(build, cwd=cloud.REPO, check=True, capture_output=True)
            built.mkdir()
            for name in ("program", "program-cpu"):
                shutil.copy(program, built / name)
            (built / "games").mkdir()
            (built / "games/data.txt").write_text("data")
            unbroken = [built / "program", "--dir", shared / "run", *FLAGS]
            subprocess.run(unbroken, check=True, capture_output=True)
    return built


@pytest.fixture(scope="session", autouse=True)
def two_cpus():
    """The programs start a thread for each CPU they may use, and many run at once."""
    cpus = sorted(os.sched_getaffinity(0))
    at = 2 * int(os.environ.get("PYTEST_XDIST_WORKER", "gw0")[2:]) % len(cpus)
    os.sched_setaffinity(0, cpus[at : at + 2])


@pytest.fixture(autouse=True)
def programs(monkeypatch):
    """They end with the tests, however these end, though they are in sessions of their own. And none
    starts while a file is written: it would hold that open for a moment, and if the file is another
    container's program, which are all in this one process here, that couldn't start."""
    one_at_a_time, place = threading.Lock(), cloud_container.place

    def places(pieces, to):
        with one_at_a_time:
            return place(pieces, to)

    class Bound(subprocess.Popen):
        def __init__(self, command, **options):
            if options.get("start_new_session"):
                command = ["setpriv", "--pdeathsig", "KILL", *command]
            with one_at_a_time:
                super().__init__(command, **options)

    monkeypatch.setattr(subprocess, "Popen", Bound)
    monkeypatch.setattr(cloud_container, "place", places)


@pytest.fixture
def world(tmp_path, toy, monkeypatch) -> World:
    clock = Clock()
    for file in (cloud, cloud_container):
        monkeypatch.setattr(file, "time", clock)
        monkeypatch.setattr(file, "CYCLE", 0.02)
    monkeypatch.setattr(cloud_container, "PLAY", 0.02)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    (tmp_path / "home").mkdir()
    return World(tmp_path, toy, clock)


def total(world: Any) -> float:
    return cloud_container.dollars_of(cloud.spent(world, "a"), world.clock.now)


def rows_of(world: World) -> list[dict]:
    world("sync", world.here)
    return [json.loads(row) for row in (world.here / "metrics.jsonl").open()]


def same_as_unbroken(world: World):
    unbroken = world.toy.parent / "run"
    names = sorted(p.name for p in (unbroken / "weights").iterdir())
    assert len(names) == 24
    assert sorted(p.name for p in (world.here / "weights").iterdir()) == names
    for name in names:
        ours = (world.here / "weights" / name).read_bytes()
        assert ours == (unbroken / "weights" / name).read_bytes(), name
    rows = (world.here / "metrics.jsonl").read_text().splitlines()
    assert [json.loads(row)["step"] for row in rows] == [
        json.loads(row)["step"]
        for row in (unbroken / "metrics.jsonl").read_text().splitlines()
    ]


def test_a_run_from_start_to_finish(world, capsys):
    world.begin()
    assert world.container("c1").main() == "finished"
    world("sync", world.here)
    assert "a: finished" in capsys.readouterr().out
    # the newest weights alone, and with --all the rest
    assert [p.name for p in (world.here / "weights").iterdir()] == ["000023.weights"]
    world("sync", world.here, "--all")
    same_as_unbroken(world)
    # it goes on here, too
    program = [world.toy / "program", "--dir", world.here]
    subprocess.run(program, check=True, capture_output=True)
    # the hour's price: 2 cores and 8 GiB beside the GPU
    assert cloud_container.read(world.run / "job.json")["rate"] * 3600 == pytest.approx(
        2.149, abs=1e-3
    )


def test_memory(world):
    """Enough for the search trees of 4096 games of Othello, of which one that plays alone has two."""
    for flags, gib in (((), 24), (("--actors", 2), 16), (("--memory", 4), 4)):
        game = ("othello", "--gpu", "L40S", "--dollars", 90, *flags)
        world("start", world.here.parent / f"m{gib}", *game)
        job = cloud_container.read(world.run.parent / f"m{gib}/job.json")
        assert job["memory"] == gib
        assert not flags or gib == 4 or job["actors"]["gpu"]["memory"] == gib


def test_goes_on_after_any_end(world, capsys):
    """Stopped, moved to another machine and lost: the same bits as if nothing had happened."""
    world.begin()
    first = world.container("c1")
    world.clock.when(world.published(first, 5), raises(KeyboardInterrupt))
    with pytest.raises(KeyboardInterrupt):
        first.main()
    assert (
        cloud_container.read(world.part(first) / "record.json")["ended"]
        == "interrupted"
    )
    second = world.container("c2")  # Modal starts it again by itself
    world.clock.when(world.saved(second, 3), world.die(second))
    before, began = world.clock.now, []
    there = (second.dir / "log").exists
    world.clock.when(there, lambda: began.append(world.clock.now))
    with pytest.raises(ConnectionError):  # from its last copy
        second.main()
    assert (
        began[0] - before < cloud_container.SILENT
    )  # the first said that it had ended
    assert "ended" not in cloud_container.read(world.part(second) / "record.json")
    world("sync", world.here)
    assert "Its container is gone" in capsys.readouterr().out
    third = world.container("c3")
    before = world.clock.now
    world.running.add("call-1")
    published = world.published(third, 15)
    world.clock.when(published, world.stops)
    assert third.main() == "stopped"
    assert world.clock.now - before > cloud_container.SILENT  # the second didn't
    world.stopped()
    world("start", world.here)
    assert not world.calls[-1][2]  # with the program it had
    world.running.add("call-2")
    capsys.readouterr()
    world("sync", world.here)
    assert (
        "a: starting\n" in capsys.readouterr().out
    )  # not what the last start ended with
    world.running.clear()
    assert (
        world.container("c4").main() == "finished"
    )  # last time's stop doesn't stop it
    world("sync", world.here, "--all")
    same_as_unbroken(world)
    assert (third.work / "program/games/data.txt").read_text() == "data"


def test_damaged_saves(world):
    world.begin()
    learner = world.container("c1")
    learner.take_over()
    learner.prepare()
    for save in ("one", "two", "three"):
        (learner.dir / "state").write_text(save)
        learner.exchange()
    part = next((world.run / "parts").iterdir())
    # it keeps two saves
    older, newer = sorted(part.glob("save-*"))
    for damage in (
        lambda f: f.write_bytes(f.read_bytes()[:-1]),
        lambda f: f.write_bytes(bytes(f.stat().st_size)),
        lambda f: f.unlink(),
    ):
        whole = (newer / "state").read_bytes()
        assert cloud_container.newest_save(world.run) == (part, newer.name)
        damage(newer / "state")
        assert cloud_container.newest_save(world.run) == (part, older.name)
        (newer / "state").write_bytes(whole)
    (newer / "state").unlink()
    (older / "state").unlink()
    world("start", world.here)
    with pytest.raises(cloud_container.Ended, match="none of the saves of a is whole"):
        world.container("c2").main()
    # nor when the record is lost with them
    shutil.rmtree(max((world.run / "parts").iterdir()))
    (part / "record.json").write_text("{")
    with pytest.raises(cloud_container.Ended, match="none of the saves"):
        cloud_container.newest_save(world.run)


def test_dollars(world, capsys):
    """The limit is for all the containers together, and nothing goes over it."""
    world.begin("--epochs", "1000000", dollars=0.25)
    rate = cloud_container.read(world.run / "job.json")["rate"]
    first = world.container("c1")
    hundred_seconds = first.began + 100
    world.clock.when(
        lambda: world.clock.now > hundred_seconds, raises(KeyboardInterrupt)
    )
    with pytest.raises(KeyboardInterrupt):
        first.main()
    ended = world.container("c2").main()
    assert ended.startswith("stopped: $0.2") and ended.endswith("of $0.25 are spent")
    spent = total(world)
    assert 0.25 - rate * cloud_container.SPARE < spent < 0.25
    # that is what the clock says, with each one's start
    seconds = world.clock.now - first.began + 2 * cloud_container.STARTING
    assert spent == pytest.approx(rate * seconds, rel=0.05)
    assert spent > 1.5 * rate * 100
    with pytest.raises(SystemExit, match="higher limit"):
        world("start", world.here)
    world("start", world.here, "--dollars", 1)
    world("sync", world.here)
    assert "of $1.00 spent, $0.00 an hour" in capsys.readouterr().out


def test_another_limit_while_it_runs(world):
    world.begin("--epochs", "1000000", dollars=0.25)
    learner = world.container("c1")

    def changes():
        with pytest.raises(SystemExit, match="higher limit"):  # it couldn't save
            world("change", world.here, "--dollars", 0.1)
        world("change", world.here, "--dollars", 0.35)

    later = learner.began + 100
    world.clock.when(lambda: world.clock.now > later, changes)
    assert learner.main().endswith("of $0.35 are spent")
    assert 0.27 < total(world) < 0.35


def test_a_container_that_hangs(world, monkeypatch):
    world.begin(dollars=0.25)
    learner = world.container("c1")
    monkeypatch.setattr(os, "_exit", lambda status: None)
    learner.guard()
    assert learner.dollars() == pytest.approx(0.25 + 600 * learner.rate, rel=0.05)


def test_a_program_that_does_not_stop(world, tmp_path):
    world.begin(dollars=0.2)
    program = tmp_path / "deaf" / "program"
    program.parent.mkdir()
    program.write_text("#!/bin/bash\ntrap '' TERM\nwhile true; do sleep 0.01; done\n")
    container = world.container("c1")
    container.built = program.parent
    ended = container.main()
    assert ended.endswith("before it could save")
    assert total(world) == pytest.approx(0.2, abs=0.002)


def test_follow(world, monkeypatch, capsys):
    """What a dashboard that reads the directory sees, to the end."""
    world.begin()
    world.running.add("call-1")
    status, seen, names = world.here / "status", [], world.names
    printed = []

    def ends():
        seen.append(status.read_text())
        container = world.container("c1")

        def looks():  # while the run goes on
            world("sync", world.here)
            printed.append(capsys.readouterr().out)
            assert "of $5.00 spent, $2.15 an hour" in printed[-1]
            seen.append(status.read_text())
            assert (world.here / "metrics.jsonl").exists()

        world.clock.when(world.saved(container, 2), looks)
        assert container.main() == "finished"
        monkeypatch.setattr(world, "names", fails)
        world.running.clear()

    def fails(folder):
        monkeypatch.setattr(world, "names", names)
        raise ConnectionError

    world.clock.when(status.exists, ends)
    monkeypatch.setattr(world, "names", fails)  # the first time already
    world("sync", world.here, "--all", "--follow")
    printed.append(capsys.readouterr().out)
    assert "".join(printed).count("a sync failed") == 2
    assert seen[0] == "starting" and seen[1].startswith("epoch ")
    assert status.read_text() == "finished"
    assert (world.here / "state").exists()
    same_as_unbroken(world)
    # an end that needs somebody is a failure
    world("start", world.here)
    with pytest.raises(SystemExit):
        world("sync", world.here, "--follow")
    assert "gone" in status.read_text()


def test_a_crash_says_why(world, capsys):
    world.begin("--epochs", "nonsense")
    assert "epochs" in world.container("c1").main()
    world("sync", world.here)
    assert "a: crashed: " in capsys.readouterr().out


def test_live(world):
    world.begin("--epochs", "1000000")
    container = world.container("c1")
    world.running.add("call-1")

    def change():
        world.here.mkdir(parents=True)
        (world.here / "live").write_text("learning_rate 0.005\n")
        world("sync", world.here)
        world.clock.when(changed, world.stops)

    def changed():
        return (container.dir / "changes.jsonl").exists()

    world.clock.when(world.published(container, 2), change)
    assert container.main() == "stopped"
    world.stopped()
    world("sync", world.here)
    changes = (world.here / "changes.jsonl").read_text()
    assert json.loads(changes)["learning_rate"] == 0.005


def test_from_weights_and_from_runs(world, tmp_path):
    world.begin("--epochs", "4", "--save-every", "2")
    assert world.container("c1").main() == "finished"
    world("sync", world.here, "--all")
    weights = world.here / "weights/000003.weights"
    game = ("othello", "--gpu", "L4", "--dollars", 5, "--with", tmp_path / "home/x/set")
    (tmp_path / "home/x").mkdir()
    (tmp_path / "home/x/set").write_text("a set")
    starts = {
        "b": weights,  # a file here
        "c": tmp_path / "elsewhere" / "a",  # a run on the Volume, of that name
        "d": tmp_path / "local",  # a run here
    }
    (tmp_path / "local").mkdir()
    shutil.copy(world.here / "state", tmp_path / "local/state")
    for name, source in starts.items():
        run = tmp_path / "runs" / name
        world("start", run, *game, "--", "--from", source, "--epochs", "5")
        shutil.rmtree(tmp_path / "home/x", ignore_errors=True)
        container = world.container(f"container-{name}")
        assert container.main() == "finished", name
        log = (container.dir / "log").read_text()
        assert "starting anew" in log if name == "b" else "after its 4 epochs" in log
        assert (tmp_path / "home/x/set").read_text() == "a set"


def test_goes_on_with_other_flags(world):
    world.begin("--epochs", "4", "--save-every", "2", "--learning-rate", "0.01")
    assert world.container("c1").main() == "finished"
    world("start", world.here, "--", "--epochs", "6", "--learning-rate", "0.005")
    assert world.container("c2").main() == "finished"
    # Modal may start its container again, with the same flags: they don't undo what `live` changed since
    world.write({"a/live": b"learning_rate 0.002\nepochs 8\n"})
    for again in ("c3", "c4"):
        assert world.container(again).main() == "finished"
    rates = {row["step"]: row["learning_rate"] for row in rows_of(world)}
    wanted = [0.01] * 4 + [0.005] * 2 + [0.002] * 2
    assert rates == {epoch: pytest.approx(rate) for epoch, rate in enumerate(wanted)}
    changes = (world.here / "changes.jsonl").read_text().splitlines()
    assert [
        [json.loads(line)[name] for name in ("step", "epochs", "learning_rate")]
        for line in changes
    ] == [[4, 6, 0.005], [6, 8, 0.002]]
    # one that it refuses is only for that start
    world("start", world.here, "--", "--wieght", "3")
    assert "no setting is named wieght" in world.container("c5").main()
    world("start", world.here)
    assert world.container("c6").main() == "finished"


def test_saves_that_stay(world, tmp_path, capsys):
    world.begin("--epochs", "5", "--keep-every", "2")
    container = world.container("c1")
    commit, seen, fails = container.volume.commit, set(), [OSError("the network")]

    def commits():
        """Whenever a container may be lost, each is still in it or on the Volume and vouched for."""
        record = cloud_container.read(world.part(container) / "record.json")
        seen.update(container.dir.glob("states/*/state"))
        for path in seen:
            name = str(path.relative_to(container.dir))
            there = world.part(container) / name
            wanted = record.get("files", {}).get(name)
            assert path.exists() or cloud_container.is_whole(there, wanted)
        if seen and fails:
            raise fails.pop()
        commit()

    container.volume.commit = commits
    assert container.main() == "finished" and not fails
    assert len(seen) == 2 and not any(path.exists() for path in seen)

    capsys.readouterr()
    world("sync", world.here, "--all")
    assert "stay on Modal: 000002, 000004\n" in capsys.readouterr().out
    assert not (world.here / "states").exists()
    world("sync", world.here, "--state", 4)
    assert [p.parent.name for p in world.here.glob("states/*/state")] == ["000004"]
    with pytest.raises(SystemExit, match="no save that stays after 3"):
        world("sync", world.here, "--state", 3)

    game = ("othello", "--gpu", "L4", "--dollars", 5, "--", "--from")
    run = tmp_path / "runs/b"
    with pytest.raises(SystemExit, match="On Modal it has 000002, 000004"):
        world("start", run, *game, world.here / "states/000003")
    world("start", run, *game, world.here / "states/000002", "--learning-rate", "0.002")
    assert not (world.server / "b/given").exists()
    assert world.container("c2").main() == "finished"
    world("sync", run)
    assert json.loads((run / "from.json").read_text()) == {
        "from": "../from/a/states/000002",
        "epochs": 2,
        "changed": {"learning_rate": [0.01, 0.002]},
        "unknown": {},
    }
    assert '"step": 2,' in (run / "metrics.jsonl").read_text().splitlines()[0]


def test_files_of_the_run_it_starts_from(world, tmp_path):
    """They come along, from the Volume or from here, but for one that a flag has another for."""
    world.begin("--epochs", "1")
    assert world.container("c1").main() == "finished"
    world.write({"a/files/start-file/some.bin": b"some starts"})
    game = ("othello", "--gpu", "L4", "--dollars", 5, "--", "--from")
    world("start", tmp_path / "runs/b", *game, "a")
    learner = world.container("c2")
    learner.take_over()
    learner.prepare()
    for root in (learner.work, world.server / "b"):
        assert (root / "files/start-file/some.bin").read_text() == "some starts"

    (tmp_path / "some.bin").write_text("some starts")
    (tmp_path / "local").mkdir()
    state = b""
    settings = (
        f"epochs 3\nfrom {tmp_path / 'some.bin'}\nstart_file {tmp_path / 'some.bin'}\n"
    )
    for text in ("", settings):
        state += bytes(64) + len(text).to_bytes(8, "little") + bytes(64) + text.encode()
    (tmp_path / "local/state").write_bytes(state)
    world("start", tmp_path / "runs/c", *game, tmp_path / "local")
    job = cloud_container.read(world.server / "c/job.json")
    assert job["flags"] == ["--start-file", "../files/start-file/some.bin"]
    assert (world.server / "c/files/start-file/some.bin").read_text() == "some starts"
    world("start", tmp_path / "runs/d", *game, tmp_path / "local", "--start-file", "x")
    assert cloud_container.read(world.server / "d/job.json")["flags"][1] == "x"


def test_stop_after_a_start_that_was_cut_off(world, monkeypatch):
    """Its call was never written down, but its container runs."""
    started = world.start

    def cut_off(*args):
        started(*args)
        raise KeyboardInterrupt

    monkeypatch.setattr(world, "start", cut_off)
    with pytest.raises(KeyboardInterrupt):
        world.begin("--epochs", "1000000")
    container = world.container("c1")
    published = world.published(container, 2)
    world.clock.when(published, world.stops)
    assert container.main() == "stopped"
    world.stopped()


def test_what_start_refuses(world, tmp_path):
    def refused(why, *argv):
        with pytest.raises(SystemExit, match=why):
            world(*argv)

    refused("needs a game", "start", world.here, "--dollars", 5)
    refused(
        "no games/chess", "start", world.here, "chess", "--gpu", "L4", "--dollars", 5
    )
    refused("no run a", "sync", world.here)
    refused("isn't running", "stop", world.here)
    # a folder that was only half made isn't a run, and is made again
    world.write({"a/start.json": b"{}", "a/given/x.weights": b""})
    refused("no run a", "sync", world.here)
    world.begin()
    before = {p: p.read_bytes() for p in world.run.rglob("*") if p.is_file()}
    for change in (
        ["othello"],
        ["--gpu", "L4"],
        ["--memory", 4],
        ["--", "--from", "runs/b"],
    ):
        refused("only --dollars", "start", world.here, *change)
    world.running.add("call-1")
    refused("a is running", "start", world.here)
    assert before == {p: p.read_bytes() for p in world.run.rglob("*") if p.is_file()}
    (tmp_path / "local").mkdir()
    (tmp_path / "local/state").touch()
    refused("isn't on Modal", "start", tmp_path / "local", "othello", "--gpu", "L4", "--dollars", 5)  # fmt: skip


# Two containers for one run


def test_a_newer_start_ends_the_older(world):
    """The older one's call was never written down, so `start` couldn't know that it was running."""
    world.begin("--epochs", "1000000")
    old = world.container("c1")
    newer = []

    def start_again():
        world("start", world.here)
        newer.append(world.container("c2"))

    world.clock.when(world.saved(old, 2), start_again)
    assert old.main() == "another container has the run"
    save = cloud_container.newest_save(world.run)
    assert save and save[0].name == "0001-c1"
    # it said that it had ended, so the newer one doesn't wait, and goes on from its last save
    world.clock.when(world.published(newer[0], 1), lambda: None)
    before = world.clock.now
    newer[0].take_over()
    assert world.clock.now - before < cloud_container.SILENT
    # and one that begins with the old token does nothing
    late = world.container("c3", call=0)
    with pytest.raises(cloud_container.Ended, match="another container"):
        late.take_over()


def test_waits_for_the_one_before(world):
    """While it writes, and until it ends or falls silent; but not for ever."""
    world.begin()
    old = world.container("c1")
    old.take_over()

    def beat(then=None):
        old.record["beat"] += 1
        old.record["ended"] = then
        path = old.part / "record.json"
        cloud_container.place([cloud_container.dump(old.record)], path)
        old.volume.commit()

    start = world.clock.now
    for i in range(1, 100):
        world.clock.when(lambda i=i: world.clock.now > start + 20 * i, beat)
    with pytest.raises(cloud_container.Ended, match="goes on"):
        world.container("c2").take_over()
    assert world.clock.now - start == pytest.approx(cloud_container.PATIENCE, abs=10)
    world.clock.events.clear()
    end = world.clock.now + 40
    world.clock.when(lambda: world.clock.now > end, lambda: beat("interrupted"))
    third = world.container("c3")
    third.take_over()
    assert world.clock.now - end < 15
    assert third.part.name == "0002-c3"


def test_two_at_once(world):
    """Both see that nobody has the run. One of them gets it."""
    world.begin()
    a, b = world.container("c1"), world.container("c2")  # what they see is from now
    world.clock.when(lambda: True, b.take_over)  # after a has made its part
    with pytest.raises(cloud_container.Ended, match="another container has the run"):
        a.take_over()
    b.volume.reload()
    assert b.is_mine()


def test_an_old_container_comes_back(world):
    """Cut off for minutes in the middle of a copy, it goes on writing after another took over. What
    it writes lands, and nothing of the run is lost by it."""
    world.begin("--epochs", "1000000")
    old = world.container("c1")
    old.take_over()
    old.prepare()
    epochs = iter(range(1, 100))

    def save(container):
        epoch = next(epochs)
        (container.dir / "state").write_text(f"{container.me} {epoch}")
        (container.dir / "metrics.jsonl").write_text(f"{epoch}\n" * epoch)

    for _ in range(3):
        save(old)
        old.exchange()
    taken = []

    def takes_over():
        old.volume.before_commit = lambda: None
        new = world.container("c2")
        new.take_over()
        new.prepare()
        taken.append((new.dir / "state").read_text())
        for _ in range(3):
            save(new)
            new.exchange()

    # after its look at who has the run, before its files are there
    save(old)
    old.volume.before_commit = takes_over
    old.exchange()
    assert taken == ["c1 3"]
    assert not old.told
    whole = cloud_container.newest_save(world.run)
    assert whole and whole[0].name == "0002-c2"
    assert (whole[0] / whole[1] / "state").read_text() == "c2 7"
    # its next look tells it, and it leaves the other's saves alone
    save(old)
    old.exchange()
    assert old.told == "another container has the run"
    assert cloud_container.newest_save(world.run) == whole
    # even with only its own part damaged after that
    shutil.rmtree(world.part(old))
    assert cloud_container.newest_save(world.run) == whole


def test_the_save_another_starts_from(world):
    """The old container leaves it where it is, though it has newer ones by then."""
    world.begin("--epochs", "1000000")
    old = world.container("c1")
    old.take_over()
    old.prepare()
    for i in range(6):
        if i == 3:
            new = world.container("c2")
            world.clock.when(lambda new=new: new.part.name, raises(Dead))
            with pytest.raises(Dead):
                new.take_over()
        (old.dir / "state").write_text(f"{i}")
        old.exchange()
    save = world.part(old) / "save-00003/state"
    assert save.read_text() == "2"


def test_a_line_that_is_being_written(tmp_path):
    (tmp_path / "metrics.jsonl").write_text('{"step": 1}\n{"st')
    cloud_container.copy(tmp_path / "metrics.jsonl", tmp_path / "copy")
    assert (tmp_path / "copy").read_text() == '{"step": 1}\n'


def test_errors_of_the_network(world):
    """A copy that fails is made again, and what it left half done is never taken for whole."""
    world.begin()
    container = world.container("c1")
    commits, chance = [], random.Random(1)

    def commit():
        commits.append(len(commits) > 1 and chance.random() < 0.25)
        if commits[-1]:
            raise ConnectionError

    container.volume.before_commit = commit
    assert container.main() == "finished"
    assert sum(commits) > 3
    world("sync", world.here, "--all")
    same_as_unbroken(world)


def test_what_modal_is_asked_for(monkeypatch):
    """Modal's own classes take it, up to where they would need the network."""
    import modal

    asked = {}
    function = modal.App.function

    class Function:
        def __init__(self, called):
            self.object_id = f"function-{called}"

        def spawn(self, *args):
            asked["spawn"] = (self.object_id, *args)
            return Function("call")

    def takes(self, **options):
        function(self, **options)
        name = options.get("name", "train")
        asked[name] = options
        return lambda called: Function(name)

    @contextmanager
    def run(app, detach):
        assert detach
        yield

    monkeypatch.setattr(modal.App, "function", takes)
    monkeypatch.setattr(modal.App, "run", run)
    monkeypatch.setattr(modal.Function, "from_id", lambda i: Function(i))
    job = {
        **cloud.machine("H100", 2, 8),
        "game": "othello/12x128",
        "nvidia": {"cublas": "13.8.1.7"},
    }
    ours = cloud.Modal()
    assert ours.start("a", job, "token", True) == "function-call"
    assert asked["spawn"] == ("function-train", "a", "token", 2, {})
    train = asked["train"]
    assert train["cpu"] == (2, 2) and train["memory"] == (8192, 8192)
    assert train["timeout"] == 24 * 3600 and train["retries"] == 10
    job["actors"] = {
        "gpu": cloud.actors("L40S", (6, 12), 8, most=9),
        "cpu": cloud.actors(None, (16,), 8, most=100),
    }
    ours.start("a", job, "token", False)
    kinds = ("gpu-6", "gpu-12", "cpu-16")
    assert asked["spawn"][-1] == {kind: f"function-play-{kind}" for kind in kinds}
    train, gpu, cpu = asked["train"], asked["play-gpu-6"], asked["play-cpu-16"]
    assert (train["gpu"], gpu["gpu"], cpu["gpu"]) == ("H100", "L40S", None)
    assert gpu["cpu"] == (6, 6) and cpu["cpu"] == (16, 16)
    assert asked["play-gpu-12"]["cpu"] == (12, 12)
    assert gpu["max_containers"] == 9 and gpu["timeout"] == cloud.SHIFT
    assert ours.spawn("x", "a", "token", "gpu-1") == "function-call"
    assert asked["spawn"] == ("function-x", "a", "token", "gpu-1")

    rows = [
        {"app_id": "ap-1", "description": "turbozero-a", "state": "ephemeral"},
        {"app_id": "ap-2", "description": "turbozero-a", "state": "stopped"},
        {"app_id": "ap-3", "description": "turbozero-ab", "state": "ephemeral"},
    ]
    monkeypatch.setattr(ours, "command", lambda *argv: json.dumps(rows))
    assert ours.apps("a") == ["ap-1"]

    errors = modal.exception
    for error, running in (
        (TimeoutError(), True),
        (errors.OutputExpiredError(), False),
        (errors.FunctionTimeoutError(), False),
        (errors.RemoteError(), False),
        (cloud_container.Again(), False),
        (None, False),
    ):

        class Call:
            @staticmethod
            def from_id(call):
                return Call

            @staticmethod
            def cancel(terminate_containers):
                asked["cancelled"] = terminate_containers

            @staticmethod
            def get(timeout, error=error):
                if error:
                    raise error

        monkeypatch.setattr(modal, "FunctionCall", Call)
        assert ours.is_running("fc-1") == running, error
    ours.cancel("fc-1")
    assert asked["cancelled"]


# Actors

# epochs of about 0.15 s, or 40 on the clock, in which the actors write some 20 files
LONG = ("--epochs", "1000000", "--positions", "100000", "--passes", "0.2")
LONG += ("--save-every", "2")


def parcel(number: int) -> bytes:
    body = b"epoch 0\n\n%d" % number
    return b"%d %d\n" % (len(body), cloud_container.zlib.crc32(body)) + body


def begun(world, actors: int | str = 1) -> cloud_container.Learner:
    """The learner of a run whose actors have no machines. Its program doesn't run."""
    world.begin("--actors", actors, "--", *LONG)
    world.has_machines = False
    learner = world.container("c1")
    learner.take_over()
    learner.prepare()
    return learner


def plays(world, actor: str):
    """Whether the Volume has had positions from it."""
    return lambda: any((world.tmp / actor / "work/run/play/positions").glob("*"))


def rows_by_now(container) -> list[dict]:
    path = container.dir / "metrics.jsonl"
    return [json.loads(row) for row in path.read_text().splitlines()]


def test_actors_from_start_to_finish(world, capsys):
    """The run goes on without this machine, whatever comes of its actors."""
    with pytest.raises(SystemExit, match="10 GPU actors: this run can have 9"):
        world.begin("--actors", 10, "--", *LONG)
    world.begin("--actors", 2, "--actor-gpu", "L4", "--", *LONG)
    world.running.add("call-1")
    assert "a: L40S and 2 L4 actors, $5.27" in capsys.readouterr().out
    learner = world.container("c1")

    def has(condition):
        return lambda: (
            (learner.dir / "metrics.jsonl").exists()
            and any(map(condition, rows_by_now(learner)))
        )

    def one_dies():
        world("sync", world.here)
        assert "2 of 2 GPU actors run" in capsys.readouterr().out
        world.actors["actor-1"][0].volume.dead = True  # and Modal says that it is gone
        world.cancel("actor-1")
        world.clock.when(lambda: "actor-3" in world.actors, fewer)

    def fewer():
        world("change", world.here, "--actors", 1)
        world.clock.when(
            lambda: (
                "actor-2" not in world.running and has(lambda row: row["step"] > 5)()
            ),
            world.stops,
        )

    world.clock.when(has(lambda row: row["fleet_actors"] == 2), one_dies)
    assert learner.main() == "stopped"
    world.stopped()
    assert world.before == ["gpu-1", "gpu-2", "gpu-1"]
    ended = world.ends()
    assert ended[1] == "interrupted" and ended[2] in ("interrupted", "stopped")
    rows = rows_of(world)
    assert [row["step"] for row in rows] == list(range(len(rows)))
    assert sum(row["positions_own"] < row["positions_made"] for row in rows) > 3
    assert rows[-1]["dollars_spent"] == pytest.approx(total(world), rel=0.1)
    assert max(row["dollars_per_hour"] for row in rows) > 4


def test_positions_stay_until_two_saves_have_them(world):
    """A learner that goes on from the older save needs those that came after it."""
    learner = begun(world)

    def arrives(number):
        world.write({f"a/play/positions/x/{number:06}": parcel(number)})

    def there():
        return [int(name) for name in world.names("a/play/positions/x")]

    def used(*numbers):  # by the program, which then saves and deletes them
        (learner.dir / "state").write_text(f"{numbers}")
        for number in numbers:
            (learner.dir / f"play/positions/x/{number:06}").unlink()

    for number in range(1, 4):
        arrives(number)
    world.write({"a/play/positions/x/000004": b"99 1\nhalf of it"})
    learner.exchange()
    came = sorted((learner.dir / "play/positions/x").iterdir())
    assert [path.name for path in came] == ["000001", "000002", "000003"]
    used(1)
    learner.exchange()
    assert there() == [1, 2, 3, 4]
    learner.exchange()  # no new save
    assert there() == [1, 2, 3, 4]
    used(2)
    arrives(4)

    def fails():
        raise ConnectionError

    learner.volume.before_commit = fails
    assert not learner.try_exchange()
    learner.volume.before_commit = lambda: None
    assert there() == [1, 2, 3, 4]
    learner.exchange()
    assert there() == [2, 3, 4]
    learner.exchange()  # no new save
    assert there() == [2, 3, 4]
    used(3, 4)
    learner.exchange()
    assert there() == [3, 4]
    # nothing comes a second time
    assert not any((learner.dir / "play/positions/x").iterdir())


def test_a_learner_that_moves_keeps_its_actors(world):
    world.begin("--actors", 2, "--", *LONG)
    first = world.container("c1")
    world.clock.when(plays(world, "actor-2"), world.die(first))
    with pytest.raises(ConnectionError):
        first.main()
    second = world.container("c2")
    world.clock.when(world.saved(second, 3), world.stops)
    assert second.main() == "stopped"
    world.stopped()
    assert world.before == ["gpu-1", "gpu-2"]
    world.ends()
    rows = rows_of(world)
    assert [row["step"] for row in rows] == list(range(len(rows)))


def test_actors_without_a_learner(world, monkeypatch):
    """They end by themselves once they have heard nothing of it for LOST seconds."""
    monkeypatch.setattr(cloud_container, "LOST", 400)
    world.begin("--actors", 2, "--", *LONG)
    learner = world.container("c1")
    world.clock.when(plays(world, "actor-2"), world.die(learner))
    with pytest.raises(ConnectionError):
        learner.main()
    assert world.ends() == ["the learner is lost"] * 2


def test_the_dollars_of_all(world):
    """One limit, and every container stops before it."""
    world.clock.fast = 100
    world.begin("--actors", 3, "--actor-cores", 8, "--", *LONG, dollars=0.8)
    learner = world.container("c1")
    ended = learner.main()
    assert ended.startswith("stopped: $0.") and ended.endswith("of $0.80 are spent")
    world.ends()
    assert world.cores == [8] * 3 and "fleet_cores_wanted" not in rows_of(world)[-1]
    job = cloud_container.read(world.run / "job.json")
    rate = job["rate"] + 3 * job["actors"]["gpu"]["rates"]["8"]
    assert 0.8 - rate * (cloud_container.SPARE + 30) < total(world) < 0.8
    # one that fell silent is paid for as long as it may have run
    now, path = world.clock.now, next((world.run / "spent").glob("actor-1*"))
    before, one = total(world), cloud_container.read(path)
    path.write_bytes(cloud_container.dump({**one, "rate": 1, "at": now - 1000}))
    assert total(world) - before == pytest.approx(cloud_container.SILENT)
    path.write_bytes(cloud_container.dump({**one, "rate": 1, "at": now - 10}))
    assert total(world) - before == pytest.approx(10)


def test_no_machine_for_an_actor(world, capsys):
    """It costs nothing, isn't counted, and is asked for once."""
    world.begin("--actors", 2, "--", *LONG)
    world.has_machines = False
    learner = world.container("c1")
    world.running.add("call-1")

    def looks():
        world("sync", world.here)
        assert "0 of 2 GPU actors run" in capsys.readouterr().out
        world.stops()

    world.clock.when(world.saved(learner, 4), looks)
    assert learner.main() == "stopped"
    world.stopped()
    assert world.before == ["gpu-1", "gpu-2"] and not world.waits
    assert rows_of(world)[-1]["dollars_per_hour"] == pytest.approx(2.15, abs=0.01)


def test_actors_that_crash(world, monkeypatch, capsys):
    """Another is started for each, but not for ever."""
    world.begin("--actors", 1, "--cpu-actors", 1, "--cpu-actor-cores", 4, "--", *LONG)
    has_program = cloud_container.Actor.has_program

    def broken(actor):
        found = has_program(actor)
        if found:
            program = actor.work / "program" / "program"
            program.unlink()
            program.write_text("#!/bin/bash\necho no such thing\nexit 1\n")
            program.chmod(0o755)
        return found

    monkeypatch.setattr(cloud_container.Actor, "has_program", broken)
    learner = world.container("c1")
    world.running.add("call-1")

    def looks():
        world("sync", world.here)
        assert "crashed: no such thing" in capsys.readouterr().out
        world.stops()

    def all_have():
        enough = world.clock.now + 100
        world.clock.when(lambda: world.clock.now > enough, looks)

    world.clock.when(lambda: len(world.spawned) >= 7, all_have)
    assert learner.main() == "stopped"
    world.stopped()
    assert world.before.count("gpu-1") == 1 + 5
    assert world.before.count("cpu-1") == 1


def test_an_actor_that_hangs(world, monkeypatch):
    """It is silent, and Modal says that it runs: it is ended, and another plays."""
    monkeypatch.setattr(cloud_container, "LOST", 400)
    world.begin("--actors", 1, "--", *LONG)
    learner = world.container("c1")

    def hangs():
        actor = world.actors["actor-1"][0]
        actor.volume.dead = True
        world.clock.when(plays(world, "actor-2"), world.stops)

    world.clock.when(plays(world, "actor-1"), hangs)
    assert learner.main() == "stopped"
    world.stopped()
    assert world.before == ["gpu-1", "gpu-1"]


def test_stop_without_a_learner(world, capsys):
    """It ends what doesn't end by itself, and says so once it has looked."""
    world.begin("--actors", 1, "--", *LONG)
    world.running.add("call-1")  # it hangs
    before = world.clock.now
    world("stop", world.here)
    assert "nothing of a runs any more" in capsys.readouterr().out
    assert (
        cloud_container.PATIENCE
        < world.clock.now - before
        < cloud_container.PATIENCE + 20
    )
    world.lives, world.end = ["app-1"], lambda app: None  # it can't
    with pytest.raises(SystemExit, match="still runs"):
        world("stop", world.here)


def test_what_actors_refuses(world):
    world.begin()
    for argv in (
        ["change", world.here, "--actors", 1],
        ["start", world.here, "--actors", 1],
    ):
        with pytest.raises(SystemExit, match="actors"):
            world(*argv)
    assert "actors" not in cloud_container.read(world.run / "job.json")


def test_files_that_flags_name(world, monkeypatch, capsys):
    """They reach the learner and its actors, at the path the flag then has."""
    monkeypatch.chdir(world.tmp)
    Path("24").write_text("not meant: it is a number of epochs")
    Path("starts.bin").write_text("some starts")
    Path("x.weights").write_text("some weights")
    named = ["--start-file", "starts.bin", "--from", "x.weights", "--kind", "bin"]
    world.begin("--actors", 1, "--", "--epochs", "24", *named)
    assert capsys.readouterr().out.count("is a file") == 1
    learner = world.container("c1")
    learner.take_over()
    command = learner.prepare()
    flags = dict(zip(command[1::2], command[2::2]))
    assert flags["--epochs"] == "24" and flags["--kind"] == "bin"
    given = learner.work / "program" / flags["--from"]
    assert given.read_text() == "some weights"
    volume = Volume(world.server, world.tmp / "x/volume")
    args = volume, volume.mount / "a", learner.token, "x", world.tmp / "x/work"
    for container in (learner, cloud_container.Actor(*args, who="gpu-1", cores=16)):
        path = container.work / "program" / flags["--start-file"]
        (container.work / "program").mkdir(parents=True, exist_ok=True)
        assert path.read_text() == "some starts"


def test_what_an_actor_brings(world):
    learner = begun(world)
    world.write({"a/home/x/set": b"a set"})  # what --with sent
    volume = Volume(world.server, world.tmp / "x/volume")
    args = volume, volume.mount / "a", learner.token, "x", world.tmp / "x/work"
    actor = cloud_container.Actor(*args, who="gpu-1", cores=24)
    assert actor.rate == learner.job["actors"]["gpu"]["rates"]["24"]
    # one that can have more cores isn't what the program ends the run for
    assert actor.flags == ["--name", "gpu-1-x", "--max-gpu-idle", "1"]
    most = cloud_container.Actor(*args, who="gpu-1", cores=32)
    assert most.flags == ["--name", "gpu-1-x"]
    assert (Path.home() / "x/set").read_text() == "a set"
    learner.exchange()
    actor.exchange()
    actor.token = "of another start"
    assert not actor.has_program()
    actor.token = learner.token
    assert actor.has_program()

    network = actor.dir / "play/network"
    for number in (1, 2):
        world.write({"a/play/network": parcel(number)})
        actor.exchange()
        assert network.read_bytes() == parcel(number)
    world.write({"a/play/network": b"9" + parcel(3)})  # half there
    actor.exchange()
    assert network.read_bytes() == parcel(2)

    def plays(number):
        cloud_container.place(
            [parcel(number)], actor.dir / f"play/positions/x/{number:06}"
        )

    def here():
        return len(list(actor.dir.glob("play/positions/x/*")))

    plays(1)
    volume.before_commit = raises(ConnectionError)
    assert not actor.try_exchange() and here() == 1
    volume.before_commit = lambda: None
    actor.exchange()
    assert world.names("a/play/positions/x") == ["000001"] and here() == 0

    # why it ends
    for ended, told in (
        ("interrupted", None),
        ("a day is over", None),
        ("finished", "the run has ended"),
    ):
        actor.told, learner.ended = None, ended
        learner.exchange()
        actor.exchange()
        assert actor.told == told
    del learner.record["ended"]
    learner.ended, actor.told = "", None
    learner.exchange()
    world.write({"a/stop.json": cloud_container.dump({"token": learner.token})})
    actor.exchange()
    assert actor.reason() == "stopped"
    world.clock.now += cloud_container.LOST + 1
    (world.run / "stop.json").unlink()
    actor.exchange()
    assert actor.reason() == "the learner is lost"
    world.write({"a/start.json": cloud_container.dump({"token": "another"})})
    actor.exchange()
    assert actor.reason() == "the run was started again"


def test_when_an_actor_is_replaced(world):
    learner = begun(world)
    learner.exchange()
    assert world.spawned == ["gpu-1"]
    said = {"who": "gpu-1", "at": world.clock.now + 1, "ended": "", "dollars": 0}
    learner.others = [{**said, "rate": 0}]
    learner.looked = world.clock.now + 2
    world.clock.now += (
        cloud_container.LOST + 100
    )  # in a copy to the Volume that took as long
    learner.tend()
    assert world.spawned == ["gpu-1"]
    learner.looked = world.clock.now  # it was silent
    learner.tend()
    assert world.spawned == ["gpu-1"] * 2
    # none that ended because the run does, by the word of `stop` or by the dollars
    world.running.clear()
    learner.wanted["dollars"] = 100
    world.write({"a/stop.json": cloud_container.dump({"token": learner.token})})
    learner.exchange()
    assert learner.told == "stopped" and world.spawned == ["gpu-1"] * 2
    learner.told = None
    learner.others = [{**said, "at": world.clock.now, "rate": 1, "dollars": 20}]
    assert (learner.reason() or "").startswith(
        "stopped: $"
    )  # to save costs all of them


def test_a_finished_run_ends_its_actors(world):
    world.begin("--actors", 1, "--", *LONG[2:], "--epochs", "4")
    learner = world.container("c1")
    assert learner.main() == "finished"
    assert learner.carried
    world.ends()
    assert not world.running


def test_changes_while_it_runs(world):
    """`change` sends all at once: the learner has it at its next epoch, and the actors with the next
    network. Nothing starts again."""
    world.begin("--actors", 1, "--", *LONG)
    learner = world.container("c1")

    def searched(epoch: int) -> float:
        """The evaluations for a move, in what the actors sent from then on. With 128 visits and not
        16 they are about twice as many, as most of so small a game's are found again."""
        visits = moves = 0
        with Volume.lock:
            files = [p.read_bytes() for p in world.run.glob("play/positions/*/*")]
        for file in files:
            head = file.split(b"\n\n")[0].decode().splitlines()[1:]
            lines = {line.split()[0]: line.split()[1] for line in head}
            if int(lines["epoch"]) >= epoch:
                visits += float(lines["positions_evaluated"])
                visits += float(lines["evaluations_reused"])
                moves += float(lines["moves_played"])
        return visits / moves if moves else 0

    before = []

    def changes():
        before.append(searched(0))
        world.here.mkdir(parents=True, exist_ok=True)
        (world.here / "live").write_text("full_visits 128\n")
        world("change", world.here, "--actors", 2, "--dollars", 120)
        world.clock.when(taken, world.stops)

    def taken():
        path = learner.dir / "changes.jsonl"
        if not path.exists() or "actor-2" not in world.actors:
            return False
        epoch = json.loads(path.read_text().splitlines()[0])["step"]
        return searched(epoch + 1) > 1.5 * before[0]

    world.clock.when(lambda: searched(0) > 0, changes)
    assert learner.main() == "stopped"
    world.stopped()
    world.ends()
    assert world.before == ["gpu-1", "gpu-2"]
    assert (
        b"full_visits 128\n"
        in (world.actors["actor-1"][0].dir / "play/network")
        .read_bytes()
        .partition(b"\n\n")[0]
        + b"\n"
    )
    assert learner.wanted == {"dollars": 120, "gpu": 2, "cpu": 0}
    assert all(one.wanted == learner.wanted for one, _ in world.actors.values())
    # one that is half there changes nothing
    world.write({"a/wanted.json": b"{"})
    learner.volume.reload()
    learner.count()
    assert learner.wanted["gpu"] == 2


def test_other_flags_reach_the_actors(world):
    def has_them(actor):
        network = world.tmp / actor / "work/run/play/network"
        return network.exists() and b"\nfull_visits 24\n" in network.read_bytes()

    def begins(actor, when, *flags):
        if flags:
            world("start", world.here, "--", *flags)
        learner = world.container(f"learner-of-{actor}")
        too_late = world.published(learner, 100)
        world.clock.when(lambda: when() or too_late(), world.stops)
        assert learner.main() == "stopped"
        world.stopped()
        world.ends()

    world.begin("--actors", 1, "--", *LONG)
    begins("actor-1", plays(world, "actor-1"))
    assert not has_them("actor-1")
    # it may have the network of the start before at first
    begins("actor-2", lambda: has_them("actor-2"), "--full-visits", "24")
    assert has_them("actor-2")


def an_epoch(**fields) -> dict[str, Any]:
    """Of 1000 positions, 100 s of training, and two actors that play 2 positions a second each."""
    return {
        "step": 7,
        "loss": 1,
        "epoch_seconds": 200,
        "fleet_actors": 2,
        "fleet_samples_per_s": 4,
        "train_seconds": 90,
        "other_seconds": 10,
        "learner_wait_seconds": 100,
        "positions_made": 1000,
        "positions_own": 200,
    } | fields


def test_cores_that_are_not_given(world, tmp_path):
    """A machine that plays alone has as many as an actor, and one that others play for has eight."""

    def cores(run, *flags):
        game = ("othello", "--gpu", "L40S", "--dollars", 50, *flags)
        world("start", tmp_path / run, *game)
        return cloud_container.read(world.server / run / "job.json")["cores"]

    assert cores("b") == 16 and cores("c", "--actors", 0) == 16
    assert cores("d", "--actors", 1) == 8 and cores("e", "--cpu-actors", 1) == 8
    assert cores("f", "--actors", "auto") == 8


def test_actors_of_another_kind(world):
    """What a later start doesn't give stays as it was."""
    world.begin("--actors", 1, "--actor-gpu", "L4", "--most-gpus", 5, "--", *LONG)

    def after(*flags):
        world("start", world.here, *flags)
        on = cloud_container.read(world.run / "job.json")["actors"]["gpu"]
        return on["gpu"], on["cores"], len(on["rates"]), on["most"]

    assert after() == ("L4", 16, 5, 4)
    assert after("--actor-cores", 12) == ("L4", 12, 1, 4)
    assert after("--actor-gpu", "A10") == ("A10", 12, 1, 4)
    assert after("--actor-cores", "auto") == ("A10", 16, 5, 4)


def test_actors_whose_gpus_have_too_little_to_do(world, monkeypatch, capsys):
    """Each gets more cores, twice. With the most there are the run ends, and everything with it."""
    monkeypatch.setenv("TOY_IDLE", "--play")
    world.begin("--actors", 2, "--", *LONG, "--max-gpu-idle", "0.1")
    learner = world.container("c1")
    world.clock.when(world.published(learner, 100), world.stops)  # far too late
    ended = learner.main()
    assert ended.startswith(
        "starved: for 3 epochs in a row over max_gpu_idle, 0.1. gpu-"
    )
    assert "s GPU had nothing to do for 100.0% of epoch" in ended
    assert sorted(world.cores) == [16, 16, 24, 24, 32, 32]
    world.ends()
    assert not world.running
    world("sync", world.here)
    said = capsys.readouterr().out
    assert "a: starved: for 3 epochs" in said and "\nWARNING: gpu-" in said
    # it goes on, with another number of cores
    monkeypatch.delenv("TOY_IDLE")
    epochs = len(rows_of(world))
    world("start", world.here, "--cores", 6, "--actors", 0)
    assert cloud_container.read(world.run / "job.json")["cores"] == 6
    second = world.container("c2")
    world.clock.when(world.published(second, epochs + 1), world.stops)
    assert second.main() == "stopped"
    world.stopped()
    assert [row["step"] for row in rows_of(world)][: epochs + 2] == [*range(epochs + 2)]


def test_a_learner_whose_gpu_has_too_little_to_do(world, monkeypatch):
    """What it waits for are more actors: it ends once those that were asked for are there."""
    monkeypatch.setenv("TOY_IDLE", "--dir")
    world.begin("--actors", 1, "--", *LONG, "--max-gpu-idle", "0.1")
    learner = world.container("c1")
    world.clock.when(world.published(learner, 100), world.stops)  # far too late
    assert "training waits for games. Start more players" in learner.main()
    assert any(row["fleet_actors"] for row in rows_of(world))
    world.ends()
    assert not world.running


def test_actors_on_their_way(world):
    learner = begun(world, 2)
    awaited = learner.dir / "play/awaited"

    def play(**epochs):
        """For how many epochs in a row each actor's GPU had too little to do."""
        rows = [
            f"{who.replace('_', '-')} 1 2 3 4 5% {n}\n" for who, n in epochs.items()
        ]
        cloud_container.place([("header\n" + "".join(rows)).encode()], learner.dir / "play/actors")  # fmt: skip
        learner.tend()
        return awaited.exists()

    assert play()
    assert play(gpu_1_aa=1)  # the second is still to come
    assert world.cores == [16, 16]
    # one is replaced while another arrives, once, though its row stays for a while
    assert play(gpu_1_aa=2)
    assert (world.spawned[2:], world.cores[2:]) == (["gpu-1"], [24])
    assert world.running == {"actor-2", "actor-3"}
    assert play(gpu_1_aa=2, gpu_2_bb=0)
    assert len(world.cores) == 3
    assert not play(gpu_1_aa=2, gpu_1_cc=0, gpu_2_bb=0)
    assert b"gpu-1 had too few cores, 16: another with 24" in (learner.dir / "log").read_bytes()  # fmt: skip
    # the next to be replaced has as many, though the metrics say that fewer would do
    rows = [json.dumps(an_epoch(fleet_cores_needed=8)) + "\n"] * 3
    (learner.dir / "metrics.jsonl").write_text("".join(rows))
    assert "fleet_cores_wanted 24\n" in learner.choose()
    # it isn't waited for for ever
    assert play(gpu_1_cc=0)
    world.clock.now += cloud_container.AWAITED
    assert not play(gpu_1_cc=0)


def test_the_best_number_of_actors():
    def best(learner, actor, most=9, **fields):
        found = cloud_container.best_fleet(an_epoch(**fields), learner, actor, most)
        assert found
        return found

    # 5 are what it can use
    assert best(1, 1)[0] == 5
    assert best(1, 1, most=3)[0] == 3
    # 2.5: with 3 an epoch has 100 s, and with 2 there are 200 positions left for 2 + 2 x 4 a second
    count, why = best(1, 1, fleet_samples_per_s=8)
    assert count == 2
    assert why == (
        "training can use 2.5; an epoch with 2: 120.0 s and $360.0000, with 3: 100.0 s and $400.0000"
    )
    # to wait is dear if the learner is
    assert best(4, 1, fleet_samples_per_s=8)[0] == 3
    # one at least, though the learner could do it all
    assert best(1, 1, fleet_samples_per_s=80)[0] == 1
    # it never waited: it would play as fast as one of them
    fast = {"learner_wait_seconds": 0, "positions_own": 0}
    assert best(1, 1, fleet_samples_per_s=8, **fast)[1].startswith("training can use 2.5; an epoch with 2: 116.7 s")  # fmt: skip
    assert not cloud_container.best_fleet(an_epoch(fleet_samples_per_s=0), 1, 1, 9)


def test_the_cores_of_an_actor(world):
    learner = begun(world, "auto")

    def epochs(*needed, play=0):
        fields = {"fleet_samples_per_s": play}
        rows = [an_epoch(fleet_cores_needed=n, **fields) for n in needed]
        text = "".join(json.dumps(row) + "\n" for row in rows)
        (learner.dir / "metrics.jsonl").write_text(text)
        learner.exchange()
        added = (learner.dir / "add").read_text()
        return int(added.split("fleet_cores_wanted ")[1].split()[0])

    assert epochs() == 16
    assert epochs(8.7, 8.7) == 16  # too soon
    assert epochs(8.7, 7, 8.7) == 16  # they don't agree
    assert epochs(0, 0, 0) == 16  # nothing is known
    # those that run keep theirs, and more have the new number, at its price
    assert epochs(8.7, 9, 12, play=4) == 12
    assert world.cores == [16, 16, 12, 12, 12]
    log = (learner.dir / "log").read_text()
    assert "12 cores for each new actor from now on: its GPU keeps 12.0 busy" in log
    rate = learner.rate + 5 * learner.job["actors"]["gpu"]["rates"]["12"]
    assert f"with 5: 100.0 s and ${100 * rate:.4f}" in log
    # and so has one in the place of another, in the next container too
    world.running.discard("actor-2")
    learner.exchange()
    assert (world.spawned[-1], world.cores[-1]) == ("gpu-2", 12)
    world.clock.now += cloud_container.SILENT
    second = world.container("c2")
    second.take_over()
    assert second.record["cores"] == 12
    assert epochs(50, 50, 50) == 32  # the most there is


def test_a_fleet_that_sizes_itself(world, capsys):
    learner = begun(world, "auto")
    assert "L40S and up to 9 L40S actors, $27.43" in capsys.readouterr().out
    metrics = learner.dir / "metrics.jsonl"

    def epochs(*rates):
        with open(metrics, "a") as file:
            file.writelines(
                json.dumps(an_epoch(fleet_samples_per_s=rate)) + "\n" for rate in rates
            )
        learner.exchange()
        added = (learner.dir / "add").read_text()
        count = int(added.split("fleet_actors_wanted ")[1])
        assert len(learner.record["calls"]) == count
        return count

    assert epochs() == 2
    assert epochs(4, 4) == 2  # too soon
    assert epochs(4) == 5
    assert (
        "5 actors from now on: training can use 5.0;"
        in (learner.dir / "log").read_text()
    )
    assert epochs(2.9, 4, 2.9) == 5  # they don't agree
    with open(metrics, "a") as file:
        file.write('{"step": ')  # being written
    assert epochs() == 5
    metrics.write_text("")
    assert epochs(0, 0, 0) == 5  # none played
    assert epochs(20, 20, 20) == 1
    # another container goes on with that
    world.clock.now += cloud_container.SILENT
    world.running.add("call-1")
    second = world.container("c2")
    second.take_over()
    assert "fleet_actors_wanted 1\n" in second.choose()
    world("sync", world.here)
    assert "0 of 1 GPU actors run" in capsys.readouterr().out
    # a number given wins
    world("change", world.here, "--actors", 4)
    second.prepare()
    second.exchange()
    assert len(second.record["calls"]) == 4
    assert "fleet_actors_wanted" not in (second.dir / "add").read_text()
