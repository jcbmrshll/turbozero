"""cloud.py without Modal: a folder stands in for the Volume, and the containers run the core's toy
game on the CPU. A container's view of the Volume is a copy, as on Modal: it shows others' files only
after a reload, and others see its files only after a commit."""

import fcntl
import json
import os
import random
import shutil
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path

import pytest

import cloud

FLAGS = ["--epochs", "24", "--save-every", "2"]


class Dead(BaseException):
    """The container is gone, without a word."""


class Clock:
    """Stands in for `time`. `when` makes something happen the next time a container sleeps."""

    def __init__(self):
        self.now, self.events = 1000.0, []

    def time(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds
        time.sleep(0.002)
        for event in list(self.events):
            condition, action = event
            if event in self.events and condition():
                self.events.remove(event)
                action()

    def when(self, condition, action):
        self.events.append((condition, action))


class Volume:
    """One container's view, `mount`, of what is on the Volume, `server`."""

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
            path = os.path.realpath(f"/proc/self/fd/{fd}")
            assert not path.startswith(f"{self.mount}/"), f"{path} is open"
        shutil.rmtree(self.mount, ignore_errors=True)
        shutil.copytree(self.server, self.mount)
        self.base = self.files(self.mount)

    def commit(self):
        self.before_commit()
        if self.dead:
            raise ConnectionError
        files = self.files(self.mount)
        for name, stamp in files.items():
            if self.base.get(name) != stamp:
                (self.server / name).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(self.mount / name, self.server / name)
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
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(file if isinstance(file, bytes) else file.read_bytes())

    def is_running(self, call):
        return call in self.running

    def start(self, name, job, token, build, seconds):
        self.calls.append((name, token, build, seconds))
        return f"call-{len(self.calls)}"

    def __call__(self, *argv):
        cloud.main([str(a) for a in argv], cloud=lambda: self)

    def begin(self, *flags, dollars=5):
        game = ("othello", "--gpu", "L40S", "--dollars", dollars)
        self("start", self.here, *game, "--", *(flags or FLAGS))

    def container(self, me: str, call: int = -1) -> cloud.Container:
        name, token, build, _ = self.calls[call]
        volume = Volume(self.server, self.tmp / me / "volume")
        built = self.toy if build else self.tmp / "nothing"
        work = self.tmp / me / "work"
        return cloud.Container(volume, volume.mount / name, token, me, work, built)

    def part(self, container) -> Path:
        return self.run / "parts" / container.part.name

    def published(self, container, epoch: int):
        """Whether the container's program has got that far."""
        return lambda: (container.dir / f"weights/{epoch:06}.weights").exists()

    def saved(self, container, count: int):
        """Whether the Volume has had that many of its saves."""

        def there():
            record = cloud.read(self.part(container) / "record.json")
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
            build = ["./build.sh", "core/tests/toy", "--cpu"]
            subprocess.run(build, cwd=cloud.REPO, check=True, capture_output=True)
            built.mkdir()
            shutil.copy(cloud.REPO / "build/toy-cpu", built / "program")
            (built / "games").mkdir()
            (built / "games/data.txt").write_text("data")
            program = [built / "program", "--dir", shared / "run", *FLAGS]
            subprocess.run(program, check=True, capture_output=True)
    return built


@pytest.fixture
def world(tmp_path, toy, monkeypatch) -> World:
    clock = Clock()
    monkeypatch.setattr(cloud, "time", clock)
    monkeypatch.setattr(cloud, "CYCLE", 0.02)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    (tmp_path / "home").mkdir()
    return World(tmp_path, toy, clock)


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
    # a part keeps two saves
    assert len(list(world.run.glob("parts/*/save-*"))) == 2
    # the hour's price: 2 cores and 8 GiB beside the GPU
    assert cloud.read(world.run / "job.json")["rate"] * 3600 == pytest.approx(
        2.149, abs=1e-3
    )


def test_goes_on_after_any_end(world, capsys):
    """Stopped, moved to another machine and lost: the same bits as if nothing had happened."""
    world.begin()
    first = world.container("c1")
    world.clock.when(world.published(first, 5), raises(KeyboardInterrupt))
    with pytest.raises(KeyboardInterrupt):
        first.main()
    assert cloud.read(world.part(first) / "record.json")["ended"] == "interrupted"
    second = world.container("c2")  # Modal starts it again by itself
    world.clock.when(world.saved(second, 3), world.die(second))
    before, began = world.clock.now, []
    there = (second.dir / "log").exists
    world.clock.when(there, lambda: began.append(world.clock.now))
    with pytest.raises(ConnectionError):  # from its last copy
        second.main()
    assert began[0] - before < cloud.SILENT  # the first said that it had ended
    assert "ended" not in cloud.read(world.part(second) / "record.json")
    world("sync", world.here)
    assert "Its container is gone" in capsys.readouterr().out
    third = world.container("c3")
    before = world.clock.now
    world.running.add("call-1")
    published = world.published(third, 15)
    world.clock.when(published, lambda: world("stop", world.here))
    assert third.main() == "stopped"
    assert world.clock.now - before > cloud.SILENT  # the second didn't
    world.running.clear()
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
    assert world.container("c1").main() == "finished"
    part = next((world.run / "parts").iterdir())
    older, newer = sorted(part.glob("save-*"))
    for damage in (
        lambda f: f.write_bytes(f.read_bytes()[:-1]),
        lambda f: f.write_bytes(bytes(f.stat().st_size)),
        lambda f: f.unlink(),
    ):
        whole = (newer / "state").read_bytes()
        assert cloud.newest_save(world.run) == (part, newer.name)
        damage(newer / "state")
        assert cloud.newest_save(world.run) == (part, older.name)
        (newer / "state").write_bytes(whole)
    (newer / "state").unlink()
    (older / "state").unlink()
    world("start", world.here)
    with pytest.raises(cloud.Ended, match="none of the saves of a is whole"):
        world.container("c2").main()
    # nor when the record is lost with them
    shutil.rmtree(max((world.run / "parts").iterdir()))
    (part / "record.json").write_text("{")
    with pytest.raises(cloud.Ended, match="none of the saves"):
        cloud.newest_save(world.run)


def test_dollars(world, capsys):
    """The limit is for all the containers together, and nothing goes over it."""
    world.begin("--epochs", "1000000", dollars=0.25)
    rate = cloud.read(world.run / "job.json")["rate"]
    first = world.container("c1")
    hundred_seconds = first.began + 100
    world.clock.when(
        lambda: world.clock.now > hundred_seconds, raises(KeyboardInterrupt)
    )
    with pytest.raises(KeyboardInterrupt):
        first.main()
    ended = world.container("c2").main()
    assert ended.startswith("stopped: $0.2") and ended.endswith("of $0.25 are spent")
    spent = cloud.spent(world, "a")
    assert 0.25 - rate * cloud.SPARE < spent < 0.25
    # that is what the clock says, with each one's start
    seconds = world.clock.now - first.began + 2 * cloud.STARTING
    assert spent == pytest.approx(rate * seconds, rel=0.05)
    assert spent > 1.5 * rate * 100
    with pytest.raises(SystemExit, match="higher limit"):
        world("start", world.here)
    world("start", world.here, "--dollars", 1)
    assert world.calls[-1][3] == pytest.approx((1 - spent) / rate + 600)
    world("sync", world.here)
    assert "of $1.00 spent, $2.15 an hour" in capsys.readouterr().out


def test_a_program_that_does_not_stop(world, tmp_path):
    world.begin(dollars=0.2)
    program = tmp_path / "deaf" / "program"
    program.parent.mkdir()
    program.write_text("#!/bin/bash\ntrap '' TERM\nwhile true; do sleep 0.01; done\n")
    container = world.container("c1")
    container.built = program.parent
    ended = container.main()
    assert ended.endswith("before it could save")
    assert cloud.spent(world, "a") == pytest.approx(0.2, abs=0.002)


def test_follow(world, monkeypatch, capsys):
    """What a dashboard that reads the directory sees, to the end."""
    world.begin()
    world.running.add("call-1")
    status, seen, names = world.here / "status", [], world.names

    def ends():
        seen.append(status.read_text())
        container = world.container("c1")

        def looks():  # while the run goes on
            world("sync", world.here)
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
    assert capsys.readouterr().out.count("a sync failed") == 2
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
        world.clock.when(changed, lambda: world("stop", world.here))

    def changed():
        return (container.dir / "changes.jsonl").exists()

    world.clock.when(world.published(container, 2), change)
    assert container.main() == "stopped"
    world("sync", world.here)
    changes = (world.here / "changes.jsonl").read_text()
    assert json.loads(changes)["learning_rate"] == 0.005


def test_from_weights_and_from_runs(world, tmp_path):
    world.begin()
    assert world.container("c1").main() == "finished"
    world("sync", world.here, "--all")
    weights = world.here / "weights/000023.weights"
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
        world("start", run, *game, "--", "--from", source, "--epochs", "25")
        shutil.rmtree(tmp_path / "home/x", ignore_errors=True)
        container = world.container(f"container-{name}")
        assert container.main() == "finished", name
        log = (container.dir / "log").read_text()
        assert "starting anew" in log if name == "b" else "after its 24 epochs" in log
        assert (tmp_path / "home/x/set").read_text() == "a set"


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
    world.clock.when(published, lambda: world("stop", world.here))
    assert container.main() == "stopped"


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
        ["--cores", 4],
        ["--", "--epochs", "9"],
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
    save = cloud.newest_save(world.run)
    assert save and save[0].name == "0001-c1"
    # it said that it had ended, so the newer one doesn't wait, and goes on from its last save
    world.clock.when(world.published(newer[0], 1), lambda: None)
    before = world.clock.now
    newer[0].take_over()
    assert world.clock.now - before < cloud.SILENT
    # and one that begins with the old token does nothing
    late = world.container("c3", call=0)
    with pytest.raises(cloud.Ended, match="another container"):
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
        cloud.place([cloud.dump(old.record)], path)
        old.volume.commit()

    start = world.clock.now
    for i in range(1, 100):
        world.clock.when(lambda i=i: world.clock.now > start + 20 * i, beat)
    with pytest.raises(cloud.Ended, match="goes on"):
        world.container("c2").take_over()
    assert world.clock.now - start == pytest.approx(cloud.PATIENCE, abs=10)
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
    with pytest.raises(cloud.Ended, match="another container has the run"):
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
    whole = cloud.newest_save(world.run)
    assert whole and whole[0].name == "0002-c2"
    assert (whole[0] / whole[1] / "state").read_text() == "c2 7"
    # its next look tells it, and it leaves the other's saves alone
    save(old)
    old.exchange()
    assert old.told == "another container has the run"
    assert cloud.newest_save(world.run) == whole
    # even with only its own part damaged after that
    shutil.rmtree(world.part(old))
    assert cloud.newest_save(world.run) == whole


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
    cloud.copy(tmp_path / "metrics.jsonl", tmp_path / "copy")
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
        object_id = "fc-1"

        def spawn(self, *args):
            asked["args"] = args
            return self

    def takes(self, **options):
        asked.update(options)
        function(self, **options)
        return lambda train: Function()

    @contextmanager
    def run(app, detach):
        assert detach
        yield

    monkeypatch.setattr(modal.App, "function", takes)
    monkeypatch.setattr(modal.App, "run", run)
    job = {
        "game": "othello/12x128",
        "gpu": "L40S",
        "cores": 2,
        "memory": 8,
        "nvidia": {"cublas": "13.8.1.7"},
    }
    ours = cloud.Modal()
    assert ours.start("a", job, "token", True, 48 * 3600) == "fc-1"
    assert asked["args"] == ("a", "token", 2)
    assert asked["cpu"] == (2, 2) and asked["memory"] == (8192, 8192)
    assert asked["timeout"] == 24 * 3600 and asked["retries"] == 2
    ours.start("a", job, "token", False, 1000)
    assert asked["timeout"] == 1000 and asked["retries"] == 0

    errors = modal.exception
    for error, running in (
        (TimeoutError(), True),
        (errors.OutputExpiredError(), False),
        (errors.FunctionTimeoutError(), False),
        (errors.RemoteError(), False),
        (cloud.Again(), False),
        (None, False),
    ):

        class Call:
            @staticmethod
            def from_id(call):
                return Call

            @staticmethod
            def get(timeout, error=error):
                if error:
                    raise error

        monkeypatch.setattr(modal, "FunctionCall", Call)
        assert ours.is_running("fc-1") == running, error
