"""cloud_dataset.py without Modal: test_cloud.py's stand-ins for the Volume and the clock, and a script in the
program's place."""

import json
from pathlib import Path
from typing import Any

import pytest

# what a test does without
from test_cloud import Clock, Volume, programs  # noqa: F401

import cloud
import cloud_container
import cloud_dataset

PROGRAM = """#!/usr/bin/env python3
import sys, time
from pathlib import Path
flags = dict(zip(sys.argv[1::2], sys.argv[2::2]))
mode, out = Path("mode").read_text(), Path(flags["--dir"])
assert Path(flags["--weights"]).read_text() == "weights"
print("asked for", flags["--files"], flush=True)
for i, n in enumerate(flags["--files"].split()):
    if mode == "crashes" and i == 1:
        sys.exit("no more memory")
    if mode == "starves" and i == 1:
        (out / "status").write_text("the GPU had nothing to do")
        sys.exit(3)
    while mode == "hangs" and i == 1:
        time.sleep(0.01)
    part = out / f"{int(n):06}.part"
    part.write_text(f"file {n} by {flags['--seed']}")
    part.rename(out / f"{int(n):06}.games")
    time.sleep(0.03)
"""


class World:
    """The Volume seen from here, in place of cloud_dataset.Modal, and the machines that `start` began."""

    def __init__(self, tmp: Path, clock: Clock):
        self.tmp, self.clock, self.server = tmp, clock, tmp / "server"
        self.here, self.weights = tmp / "data" / "a", tmp / "teacher"
        self.weights.write_text("weights")
        self.built = tmp / "built"
        self.built.mkdir()
        self.server.mkdir()
        (self.built / "program").write_text(PROGRAM)
        (self.built / "program").chmod(0o755)
        self.mode("works")
        self.started: list[tuple[Any, ...]] = []  # what each start asked for
        self.running: set[str] = set()
        self.count = 0

    def mode(self, mode: str) -> None:
        (self.built / "mode").write_text(mode)

    def pieces(self, path):
        yield (self.server / path).read_bytes()

    def names(self, folder):
        folder = self.server / folder
        return sorted(p.name for p in folder.iterdir()) if folder.exists() else []

    def write(self, files):
        for to, file in files.items():
            path = self.server / to
            path.parent.mkdir(parents=True, exist_ok=True)
            aside = path.with_name(path.name + ".new")
            aside.write_bytes(file if isinstance(file, bytes) else file.read_bytes())
            aside.replace(path)

    def is_running(self, call):
        return call in self.running

    def start_makers(self, name, job, token, shares):
        self.started.append((name, job, token, shares))
        return [f"call-{i}" for i in range(len(shares))]

    def __call__(self, *argv):
        cloud_dataset.main([str(a) for a in argv], cloud_=lambda: self)

    def begin(self, *more, flags=("--seed", 7)):
        new = ("othello/12x128/generate.cu", "--weights", self.weights, "--yes")
        self("start", self.here, *new, *more, "--", *flags)

    def maker(self, number: int) -> cloud_container.Maker:
        """The machine of the newest start's call of that number."""
        name, _, token, shares = self.started[-1]
        self.count += 1
        me = f"machine-{self.count}"
        volume = Volume(self.server, self.tmp / me / "volume")
        args = volume, volume.mount / name, token, me, self.tmp / me / "work"
        maker = cloud_container.Maker(
            *args, who=f"maker-{number + 1}", files=shares[number], built=self.built
        )
        maker.SLOW = 120  # each look at the clock takes a while here
        return maker

    def made(self):
        return sorted(int(n.split(".")[0]) for n in self.names("a/made") if n.endswith(".json"))  # fmt: skip


@pytest.fixture
def world(tmp_path, monkeypatch) -> World:
    clock = Clock()
    for file in (cloud, cloud_container, cloud_dataset):
        monkeypatch.setattr(file, "time", clock)
        monkeypatch.setattr(file, "CYCLE", 0.01)
    return World(tmp_path, clock)


def test_from_start_to_finish(world, capsys):
    world.begin("--files", 7, "--machines", 3, "--dollars", 5)
    _, job, _, shares = world.started[0]
    assert shares == [[0, 3, 6], [1, 4], [2, 5]]
    assert (job["gpu"], job["cores"], job["memory"]) == ("L40S", 8, 16)
    assert job["rate"] == pytest.approx(0.000553 + 8 * 0.0000131 + 16 * 0.00000222)
    assert "$7.49 an hour" in capsys.readouterr().out
    assert [world.maker(i).main() for i in range(3)] == ["finished"] * 3
    assert world.made() == list(range(7))

    world("sync", world.here)
    assert "7/7 files made, 7 here. 0 of 3 machines run" in capsys.readouterr().out
    for n in range(7):
        assert (world.here / f"{n:06}.games").read_text() == f"file {n} by 7"
    assert sorted(p.suffix for p in world.here.iterdir()) == [".games"] * 7

    with pytest.raises(SystemExit, match="all 7 files of a are made"):
        world("start", world.here, "--yes")
    world("start", world.here, "--files", 9, "--yes")
    assert world.started[-1][3] == [[7], [8]] and world.started[-1][1]["flags"] == [
        "--seed",
        "7",
    ]


def test_only_yes_starts_it(world, capsys):
    program = ("othello/12x128/generate.cu", "--weights", world.weights)
    with pytest.raises(SystemExit, match="nothing is started"):
        world("start", world.here, *program, "--files", 3, "--dollars", 5)
    assert not world.started and not list(world.server.iterdir())
    assert "3 of 3 files on 3 L40S with 8 cores" in capsys.readouterr().out


def test_a_machine_that_modal_moves(world):
    """What was whole stays, and the same call makes the rest elsewhere."""
    world.begin("--files", 30, "--machines", 1, "--dollars", 5)
    first = world.maker(0)

    def interrupted():
        raise KeyboardInterrupt

    world.clock.when(lambda: len(world.made()) > 3, interrupted)
    with pytest.raises(KeyboardInterrupt):
        first.main()
    before = world.made()
    assert 3 < len(before) < 30
    second = world.maker(0)
    assert second.main() == "finished"
    assert world.made() == list(range(30))
    log = next(p for p in (world.server / "a/logs").iterdir() if second.me in p.name)
    asked = log.read_text().splitlines()[0]
    assert asked == "asked for " + " ".join(
        str(n) for n in range(30) if n not in before
    )


@pytest.mark.parametrize(
    ("mode", "why"),
    [
        ("crashes", "crashed: no more memory"),
        ("starves", "the GPU had nothing to do"),
        ("hangs", "it hangs: no file in 2 minutes"),
    ],
)
def test_a_program_that_fails(world, capsys, mode, why):
    world.begin("--files", 4, "--machines", 1, "--dollars", 100)
    world.mode(mode)
    assert world.maker(0).main() == why
    assert world.made() == [0]  # what it had made is kept
    world("sync", world.here)
    assert f"maker-1: {why}" in capsys.readouterr().out
    world.mode("works")
    world("start", world.here, "--yes")
    assert world.started[-1][3] == [[1], [2], [3]]


def test_dollars(world):
    """All machines count what all have spent."""
    world.begin("--files", 4, "--machines", 2, "--dollars", 2)
    world.mode("hangs")
    other = {"who": "maker-2", "dollars": 1.9, "at": world.clock.now, "rate": 0, "ended": "finished"}  # fmt: skip
    world.write({"a/spent/other.json": json.dumps(other).encode()})
    maker = world.maker(0)
    maker.SLOW = 1e9
    assert maker.main().startswith("stopped: $1.9")
    assert maker.dollars() < 2
    with pytest.raises(SystemExit, match="give a higher limit"):
        world("start", world.here, "--yes")
    world("start", world.here, "--dollars", 5, "--yes")


def test_stop(world):
    world.begin("--files", 4, "--machines", 1, "--dollars", 100)
    world.mode("hangs")
    token = world.started[0][2]
    world.write({"a/stop.json": json.dumps({"token": token}).encode()})
    assert world.maker(0).main() == "stopped"
    # and `stop` sends that, then sees to it that nothing is left
    lives = ["app"]
    world.apps, world.end = lambda name: list(lives), lives.remove
    (world.server / "a/stop.json").unlink()
    world("stop", world.here)
    assert not lives
    assert json.loads((world.server / "a/stop.json").read_text()) == {"token": token}


def test_damaged_files(world, capsys):
    world.begin("--files", 2, "--machines", 1, "--dollars", 5)
    world.maker(0).main()
    path = world.server / "a/made/000001.games"
    whole = path.read_bytes()
    path.write_bytes(whole[:-1])
    world("sync", world.here)
    assert "000001.games came damaged" in capsys.readouterr().out
    assert [p.name for p in world.here.iterdir()] == ["000000.games"]
    path.write_bytes(whole)
    world("sync", world.here)
    assert (world.here / "000001.games").read_bytes() == whole
    (world.server / "a/teacher.weights").write_text("other")
    with pytest.raises(cloud_container.Ended, match="weights are damaged"):
        world.maker(0).main()


def test_what_start_refuses(world, monkeypatch):
    with pytest.raises(SystemExit, match="a new one needs"):
        world("start", world.here, "--yes")
    world.begin("--files", 2, "--dollars", 5)
    with pytest.raises(SystemExit, match="stay as they are"):
        world.begin()
    with pytest.raises(SystemExit, match="another GPU rounds otherwise"):
        world("start", world.here, "--gpu", "H100", "--yes")
    world.running.add("call-1")
    with pytest.raises(SystemExit, match="is being made"):
        world("start", world.here, "--yes")
    world.running.clear()
    monkeypatch.setattr(cloud_dataset, "sources", lambda: "others")
    with pytest.raises(SystemExit, match="another version of the program"):
        world("start", world.here, "--yes")
    assert len(world.started) == 1


def test_what_modal_is_asked_for(monkeypatch):
    """Modal's own class takes it, up to where it would need the network."""
    import modal

    asked: list[Any] = []
    function = modal.App.function

    class Maker:
        object_id = "call"

        def spawn(self, *args):
            asked.append(args)
            return self

    def takes(self, **options):
        function(self, **options)
        asked.append(options)
        return lambda called: Maker()

    class Runs:
        def __init__(self, app, detach):
            assert detach

        def __enter__(self): ...
        def __exit__(self, *error): ...

    monkeypatch.setattr(modal.App, "function", takes)
    monkeypatch.setattr(modal.App, "run", lambda app, detach: Runs(app, detach))
    job = cloud.machine("L40S", 8, 16)
    job |= {"game": "othello/12x128/generate.cu", "nvidia": cloud.nvidia()}
    ours = cloud_dataset.Modal()
    assert ours.start_makers("a", job, "token", [[0, 2], [1]]) == ["call", "call"]
    options, *spawned = asked
    assert (options["gpu"], options["cpu"], options["memory"]) == (
        "L40S",
        (8, 8),
        (16384, 16384),
    )
    assert options["max_containers"] == 2 and "retries" not in options
    assert spawned == [
        ("a", "token", "maker-1", 8, [0, 2]),
        ("a", "token", "maker-2", 8, [1]),
    ]
