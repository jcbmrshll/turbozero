"""Modal jobs, with a directory as the bucket and a stand-in for train.py that writes what it
writes (checkpoints, states, armada's run files), so a job's whole trip runs in seconds."""

import dataclasses
import json
import socket
import textwrap
import threading
import time
from pathlib import Path

import pytest
from example_modules import load_example

modal_jobs, modal_run, modal_spec, modal_store, modal_sync = load_example(
    "othello", "modal_jobs", "modal_run", "modal_spec", "modal_store", "modal_sync"
)

# as train.py: weights every --save-weights-every epochs, states, --resume, a run that continues
FAKE_TRAIN = """
import argparse, json, os, re, signal, sys, time
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--epochs", type=int)
p.add_argument("--ckpt-dir")
p.add_argument("--save-weights-every", type=int, default=1)
p.add_argument("--save-state-at", default="")
p.add_argument("--save-state-every", type=int)
# as train.py's: a run starts one of these ways
start = p.add_mutually_exclusive_group()
start.add_argument("--init-from")
start.add_argument("--resume", action="store_true")
start.add_argument("--branch-from")
p.add_argument("--init-without-buffers", action="store_true")
p.add_argument("--die-at", type=int)
p.add_argument("--fail-at", type=int)
p.add_argument("--hang-at", type=int)
p.add_argument("--epoch-seconds", type=float, default=0.0)
args = p.parse_args()
ckpt = Path(args.ckpt_dir)
start = 0
if args.resume:
    states = sorted(int(re.fullmatch(r"state-(\\d+).npz", f.name).group(1)) for f in ckpt.glob("state-*.npz"))
    start = states[-1]
    print(f"resuming from {start}", flush=True)
if args.init_from:
    assert Path(args.init_from).exists()
if args.branch_from:
    assert Path(args.branch_from).exists()
    print(f"branching from {args.branch_from}", flush=True)
at = {int(e) for e in args.save_state_at.split(",") if e}
for epoch in range(start, args.epochs):
    if epoch == args.die_at and not os.path.exists(str(ckpt) + ".died"):
        Path(str(ckpt) + ".died").touch()
        time.sleep(0.5)  # a mirror tick gets what's there
        os.kill(os.getpid(), signal.SIGKILL)
    if epoch == args.fail_at:
        sys.exit(3)
    if epoch == args.hang_at:
        time.sleep(60)
    time.sleep(args.epoch_seconds)
    if epoch % args.save_weights_every == 0:
        (ckpt / "avg4").mkdir(exist_ok=True)
        (ckpt / "avg4" / f"{epoch}.eqx").write_text("net")
    print(f"Epoch {epoch}: {{'loss': 1.0}}", flush=True)
    if os.environ.get("ARM_RUN_DIR"):  # as armlog writes them
        arm = Path(os.environ["ARM_RUN_DIR"])
        with open(arm / "metrics.jsonl", "a") as f:
            f.write(json.dumps({"step": epoch, "time": time.time(), "loss": 1.0 / (epoch + 1)}) + "\\n")
        (arm / "status").write_text(f"epoch {epoch}/{args.epochs}")
        (arm / "config.json").write_text(json.dumps({"ckpt": str(ckpt)}))
    done = epoch + 1
    if done in at or (args.save_state_every and done % args.save_state_every == 0):
        path = ckpt / f"state-{done}.npz"
        path.with_suffix(".tmp").write_text("{}")
        os.replace(path.with_suffix(".tmp"), path)
        if args.save_state_every:
            for f in ckpt.glob("state-*.npz"):
                e = int(f.name[6:-4])
                if e < done and e % args.save_state_every == 0 and e not in at:
                    f.unlink()
"""


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Scene:
    """A home here, a bucket, and a pretend container's repo and run directory."""

    def __init__(self, tmp: Path):
        self.home = tmp / "home"
        self.root = self.home / ".cache" / "turbozero"
        self.store = modal_store.DirStore(tmp / "bucket")
        self.repo = tmp / "repo"
        script = self.repo / "examples" / "othello" / "train.py"
        script.parent.mkdir(parents=True)
        script.write_text(textwrap.dedent(FAKE_TRAIN))
        self.tmp = tmp
        self.store.put_bytes(
            ".cache/x", b""
        )  # an unrelated object: nothing should trip on it
        self.store.put_bytes(
            "files/.cache/turbozero/othello/engine-sets/nr26-evals-29k.npz", b"set"
        )

    def job(self, *steps: str, hours: float = 1.0, name: str = "j", **more):
        job = modal_spec.Job(
            name=name,
            commit="abc",
            gpu="L40S",
            hours=hours,
            home=str(self.home),
            steps=[modal_spec.parse_step(step, str(self.home)) for step in steps],
            **more,
        )
        modal_store.put_json(
            self.store, modal_spec.job_key(name, "job.json"), job.to_dict()
        )
        return job

    def place(self):
        import sys

        return modal_run.Place(
            repo=str(self.repo),
            python=sys.executable,
            arm_dir=str(self.tmp / "container-arm"),
            mirror_seconds=0.1,
            poll_seconds=0.02,
        )

    def wipe_container(self):
        """What a preemption does to the container's disk: only the bucket survives."""
        import shutil

        shutil.rmtree(self.home, ignore_errors=True)
        shutil.rmtree(self.tmp / "container-arm", ignore_errors=True)

    def runner(self, name: str = "j"):
        return modal_run.Runner(
            self.store, name, self.place(), describe_gpu=lambda: {"chip": "fake"}
        )

    def sync(self):
        return modal_sync.Sync(self.store, str(self.home), self.tmp / "sync.json")

    def rows(self, name: str) -> list[dict]:
        """The job's armada rows in the bucket."""
        data = self.store.get_bytes(modal_spec.job_key(name, "arm", "metrics.jsonl"))
        return [json.loads(line) for line in (data or b"").decode().splitlines()]


@pytest.fixture
def scene(tmp_path):
    return Scene(tmp_path)


def step(name: str, flags: str = "--epochs 5", home: str = "~") -> str:
    return (
        f"examples/othello/train.py {flags} "
        f"--ckpt-dir {home}/.cache/turbozero/c/{name} > {home}/.cache/turbozero/l/{name}.log 2>&1"
    )


# --- steps


def test_parse_step_takes_a_local_command():
    parsed = modal_spec.parse_step(
        "PYTHONUNBUFFERED=1 taskset -c 0-7 uv run --extra cuda examples/othello/train.py --epochs 2 "
        "--notes 'a test' --ckpt-dir ~/.cache/turbozero/c > ~/.cache/turbozero/l.log 2>&1 < /dev/null",
        "/h",
    )
    assert parsed.log == "/h/.cache/turbozero/l.log"
    assert parsed.ckpt_dir == "/h/.cache/turbozero/c"
    assert parsed.argv == [
        "--epochs",
        "2",
        "--notes",
        "a test",
        "--ckpt-dir",
        "/h/.cache/turbozero/c",
    ]


@pytest.mark.parametrize(
    "text, says",
    [
        ("python other.py --ckpt-dir ~/.cache/turbozero/c > ~/.cache/turbozero/l", "train.py"),
        ("examples/othello/train.py --ckpt-dir ~/.cache/turbozero/c", "> LOG"),
        ("examples/othello/train.py > ~/.cache/turbozero/l", "--ckpt-dir"),
        ("examples/othello/train.py --ckpt-dir /tmp/c > ~/.cache/turbozero/l", "wouldn't come back"),
        ("examples/othello/train.py --resume --ckpt-dir ~/.cache/turbozero/c > ~/.cache/turbozero/l", "--resume"),
        (
            "examples/othello/train.py --init-from ~/.cache/turbozero/dir --ckpt-dir ~/.cache/turbozero/c > ~/.cache/turbozero/l",
            "state-<EPOCH>",
        ),
        (
            "examples/othello/train.py --branch-from ~/.cache/turbozero/dir --ckpt-dir ~/.cache/turbozero/c > ~/.cache/turbozero/l",
            "--branch-from names a state-<EPOCH>",
        ),
        (
            "examples/othello/train.py --branch-from /tmp/state-1.npz --ckpt-dir ~/.cache/turbozero/c > ~/.cache/turbozero/l",
            "wouldn't come back",
        ),
    ],
)  # fmt: skip
def test_parse_step_refuses_what_wouldnt_work(text, says):
    with pytest.raises(ValueError, match=says):
        modal_spec.parse_step(text, "/h")


def test_cost_per_hour_is_the_list_prices():
    job = modal_spec.Job("j", "c", "L40S", 1, "/h", [], cpu=4, memory_gb=16)
    assert job.dollars_per_hour() == pytest.approx(1.951 + 0.189 + 0.128, abs=0.01)


# --- a whole job


def test_a_sequence_ends_up_here_like_a_local_run(scene):
    home = scene.home
    scene.job(
        step(
            "trunk",
            "--epochs 25 --save-weights-every 10 --save-state-at 20",
        ),
        step(
            "fork",
            f"--epochs 3 --init-from {home}/.cache/turbozero/c/trunk/state-20.npz",
        ),
    )
    assert scene.runner().run() == "done"
    container = sorted(p.name for p in (scene.root / "c" / "trunk").iterdir())
    scene.wipe_container()
    lines = scene.sync().run()
    assert any("done, all here" in line for line in lines)

    trunk = scene.root / "c" / "trunk"
    names = {p.name for p in trunk.iterdir()}
    # as a local run keeps them: the weights of multiples of 10, the state asked for
    assert names == {"avg4", "state-20.npz", "modal-job.json"}
    assert {p.name for p in (trunk / "avg4").iterdir()} == {"0.eqx", "10.eqx", "20.eqx"}
    assert "state-10.npz" not in names  # only saved to continue from
    assert "state-20.npz" in container
    assert {p.name for p in (scene.root / "c" / "fork" / "avg4").glob("*.eqx")} == {"0.eqx", "1.eqx", "2.eqx"}  # fmt: skip

    log = (scene.root / "l" / "trunk.log").read_text()
    assert "Epoch 24:" in log

    record = json.loads((trunk / "modal-job.json").read_text())
    assert record["commit"] == "abc"
    assert record["attempts"][0]["chip"] == "fake"
    assert record["outcome"] == "done"
    assert record["seconds"] > 0

    # both steps' rows, one after the other, in the job's run files
    assert [row["step"] for row in scene.rows("j")] == [*range(25), *range(3)]
    config = modal_store.get_json(scene.store, modal_spec.job_key("j", "arm", "config.json"))  # fmt: skip
    assert config["ckpt"].endswith("/c/fork")


def test_a_preempted_job_goes_on_from_its_state_on_a_new_machine(scene):
    scene.job(
        step("done-first", "--epochs 2"),
        step("t", "--epochs 12 --save-weights-every 5 --save-state-at 12 --die-at 8"),
        name="p",
        resume_every=5,
    )
    with pytest.raises(RuntimeError, match="lost"):
        scene.runner("p").run()
    died = scene.root / "c" / "t.died"  # the stand-in's own memory of having died once
    assert died.exists()
    keep = died.read_text()
    scene.wipe_container()
    died.parent.mkdir(parents=True)
    died.write_text(keep)

    assert scene.runner("p").run() == "done"
    status = modal_store.get_json(scene.store, modal_spec.job_key("p", "status.json"))
    assert len(status["attempts"]) == 2

    log = (scene.root / "l" / "t.log").read_text()
    assert "resuming from 5" in log
    # the step finished on the first attempt isn't run again
    assert not (scene.root / "c" / "done-first").exists()

    scene.wipe_container()
    scene.sync().run()
    names = {p.name for p in (scene.root / "c" / "t").iterdir()}
    assert names == {"avg4", "state-12.npz", "modal-job.json"}
    weights = {p.name for p in (scene.root / "c" / "t" / "avg4").iterdir()}
    assert weights == {"0.eqx", "5.eqx", "10.eqx"}
    # both attempts' rows: the epochs since the state, again, the later ones the ones that count
    steps = [row["step"] for row in scene.rows("p")]
    assert steps[:2] == [0, 1]
    assert steps[-7:] == [5, 6, 7, 8, 9, 10, 11]


def test_steps_finished_before_a_preemption_keep_their_files_in_the_manifest(scene):
    # two segments done, the third branched from the second's end and preempted
    c = f"{scene.home}/.cache/turbozero/c"
    scene.job(
        step("a", "--epochs 2 --save-state-at 2"),
        step("b", f"--epochs 4 --save-state-at 4 --branch-from {c}/a/state-2.npz"),
        step("t", f"--epochs 12 --die-at 8 --branch-from {c}/b/state-4.npz"),
        name="p",
        resume_every=5,
    )
    with pytest.raises(RuntimeError, match="lost"):
        scene.runner("p").run()
    manifest_key = modal_spec.job_key("p", "manifest.json")
    before = modal_store.get_json(scene.store, manifest_key)
    earlier = sorted(k for k in before if "/c/a/" in k or "/c/b/" in k)
    assert any(k.endswith("/c/a/avg4/1.eqx") for k in earlier)
    assert any(k.endswith("/c/b/modal-job.json") for k in earlier)
    died = scene.root / "c" / "t.died"
    keep = died.read_text()
    scene.wipe_container()
    died.parent.mkdir(parents=True)
    died.write_text(keep)

    # the new machine runs only the third; the first two's files aren't on its disk (but
    # b's final state, which the third branches from), and aren't gone from the run
    assert scene.runner("p").run() == "done"
    assert not (scene.root / "c" / "a").exists()
    after = modal_store.get_json(scene.store, manifest_key)
    assert {k: after.get(k) for k in earlier} == {k: before[k] for k in earlier}
    scene.wipe_container()
    scene.sync().run()
    assert {p.name for p in (scene.root / "c" / "a").iterdir()} == {"avg4", "state-2.npz", "modal-job.json"}  # fmt: skip
    assert {p.name for p in (scene.root / "c" / "a" / "avg4").iterdir()} == {"0.eqx", "1.eqx"}  # fmt: skip
    # (the stand-in's branch plays from epoch 0)
    assert {p.name for p in (scene.root / "c" / "b" / "avg4").iterdir()} == {"0.eqx", "1.eqx", "2.eqx", "3.eqx"}  # fmt: skip


def test_a_forked_step_takes_its_states_and_resumes_without_them(scene):
    # states of runs here, which the launch uploads
    trunk = f"{scene.home}/.cache/turbozero/c/trunk/state-20.npz"
    scene.store.put_bytes(trunk.replace(f"{scene.home}/", "files/"), b"{}")
    job = scene.job(
        step("t", f"--epochs 12 --die-at 8 --init-from {trunk}"),
        name="p",
        resume_every=5,
    )
    assert modal_jobs.inputs_to_upload(job)[1:] == [trunk]
    with pytest.raises(RuntimeError, match="lost"):
        scene.runner("p").run()
    died = scene.root / "c" / "t.died"
    keep = died.read_text()
    scene.wipe_container()
    died.parent.mkdir(parents=True)
    died.write_text(keep)

    # the new machine goes on from the step's state, without how the step started
    assert scene.runner("p").run() == "done"
    assert "resuming from 5" in (scene.root / "l" / "t.log").read_text()


def test_a_branched_step_takes_its_state_and_resumes_without_it(scene):
    # a run's state here, which the launch uploads: e.g. a step at a lower learning rate
    trunk = f"{scene.home}/.cache/turbozero/c/trunk/state-20.npz"
    scene.store.put_bytes(trunk.replace(f"{scene.home}/", "files/"), b"{}")
    job = scene.job(
        step(
            "t",
            f"--epochs 32 --die-at 28 --branch-from {trunk}",
        ),
        name="p",
        resume_every=5,
    )
    assert modal_jobs.inputs_to_upload(job)[1:] == [trunk]
    with pytest.raises(RuntimeError, match="lost"):
        scene.runner("p").run()
    assert "branching from" in (scene.root / "l" / "t.log").read_text()
    died = scene.root / "c" / "t.died"
    keep = died.read_text()
    scene.wipe_container()
    died.parent.mkdir(parents=True)
    died.write_text(keep)

    # the new machine goes on from the branch's own state: --branch-from was how the branch
    # started (train.py refuses it with --resume)
    assert scene.runner("p").run() == "done"
    log = (scene.root / "l" / "t.log").read_text()
    # (the log goes on from the first machine's)
    assert "resuming from 25" in log and log.count("branching from") == 1


def test_a_branch_of_an_earlier_steps_state_isnt_uploaded(scene):
    first = f"{scene.home}/.cache/turbozero/c/a"
    job = scene.job(
        step("a", "--epochs 4 --save-state-at 4"),
        step("b", f"--epochs 6 --branch-from {first}/state-4.npz"),
        name="p",
    )
    assert modal_jobs.inputs_to_upload(job)[1:] == []
    assert scene.runner("p").run() == "done"
    assert (scene.root / "c" / "b" / "avg4" / "5.eqx").exists()


def test_a_step_interrupted_before_its_first_state_starts_over(scene):
    scene.job(step("t", "--epochs 4 --die-at 1"), name="p", resume_every=10)
    with pytest.raises(RuntimeError):
        scene.runner("p").run()
    died = (scene.root / "c" / "t.died").read_text()
    scene.wipe_container()
    (scene.root / "c").mkdir(parents=True)
    (scene.root / "c" / "t.died").write_text(died)
    assert scene.runner("p").run() == "done"
    assert "attempt 2, from the start" in (scene.root / "l" / "t.log").read_text()
    assert [row["step"] for row in scene.rows("p")] == [0, 0, 1, 2, 3]


def test_a_failing_step_ends_the_job_without_retrying(scene):
    scene.job(step("t", "--epochs 4 --fail-at 1"), step("u"), name="f")
    assert scene.runner("f").run() == "failed"
    status = modal_store.get_json(scene.store, modal_spec.job_key("f", "status.json"))
    assert status["state"] == "failed"
    assert not (scene.root / "c" / "u").exists()
    assert "Epoch 0:" in (scene.store.get_bytes("files/.cache/turbozero/l/t.log") or b"").decode()  # fmt: skip


def test_the_time_limit_stops_a_job_across_attempts(scene):
    # long enough for its first epoch to log, however slowly the machine starts it
    scene.job(step("t", "--epochs 4 --hang-at 1"), name="l", hours=5 / 3600)
    assert scene.runner("l").run() == "timeout"
    status = modal_store.get_json(scene.store, modal_spec.job_key("l", "status.json"))
    assert status["state"] == "timeout"


def test_a_stop_in_the_bucket_stops_a_job(scene):
    scene.job(step("t", "--epochs 4"), name="s")
    modal_store.put_json(
        scene.store, modal_spec.job_key("s", "stop.json"), {"stop": True}
    )
    assert scene.runner("s").run() == "stopped"


def test_a_job_whose_app_is_stopped_ends_as_stopped(scene):
    """`stop --now`: the stop asked for, then the container interrupted before the runner
    has looked at it."""
    import os
    import signal

    scene.job(step("t", "--epochs 4 --hang-at 0"), name="s")
    place = dataclasses.replace(scene.place(), mirror_seconds=60)
    runner = modal_run.Runner(scene.store, "s", place, describe_gpu=dict)
    log = scene.root / "l" / "t.log"

    def stop_now():
        deadline = time.time() + 20
        while time.time() < deadline and not log.exists():  # the step has begun
            time.sleep(0.02)
        modal_store.put_json(scene.store, modal_spec.job_key("s", "stop.json"), {"stop": True})  # fmt: skip
        os.kill(os.getpid(), signal.SIGINT)

    thread = threading.Thread(target=stop_now)
    thread.start()
    with pytest.raises(KeyboardInterrupt):
        runner.run()
    thread.join()
    status = modal_store.get_json(scene.store, modal_spec.job_key("s", "status.json"))
    assert status["state"] == "stopped"


def test_a_bucket_outage_doesnt_stop_training(scene):
    scene.job(step("t", "--epochs 3"), name="o")

    class Flaky(modal_store.DirStore):
        failures = 3

        def put_bytes(self, key, data):
            if Flaky.failures > 0 and "manifest" in key:
                Flaky.failures -= 1
                raise OSError("bucket away")
            super().put_bytes(key, data)

    flaky = Flaky(scene.store.root)
    runner = modal_run.Runner(flaky, "o", scene.place(), describe_gpu=dict)
    assert runner.run() == "done"
    assert Flaky.failures == 0
    assert modal_store.get_json(scene.store, modal_spec.job_key("o", "manifest.json"))


def test_a_heartbeat_in_flight_at_the_end_doesnt_undo_the_final_status(scene):
    """A slow bucket holds the mirror thread's heartbeat until the job's final status is written
    (or a quarter second): written after it, its "running" would be the job's last word."""
    scene.job(step("t", "--epochs 2"), name="h")

    class Slow(modal_store.DirStore):
        # held while a heartbeat of the mirror thread's is written
        writing = threading.Lock()
        in_flight = threading.Event()
        final = threading.Event()

        def put_bytes(self, key, data):
            if not key.endswith("status.json"):
                return super().put_bytes(key, data)
            if threading.current_thread() is not threading.main_thread():
                with Slow.writing:
                    Slow.in_flight.set()
                    Slow.final.wait(0.25)
                    super().put_bytes(key, data)
                    Slow.in_flight.clear()
            elif json.loads(data)["state"] == "running":
                super().put_bytes(key, data)
            else:
                Slow.in_flight.wait(0.25)
                super().put_bytes(key, data)
                Slow.final.set()

    # ticking often enough that one is under way however soon the step ends
    place = dataclasses.replace(scene.place(), mirror_seconds=0.01)
    runner = modal_run.Runner(Slow(scene.store.root), "h", place, dict)
    assert runner.run() == "done"
    with Slow.writing:  # what was still being written has landed
        status = modal_store.get_json(
            scene.store, modal_spec.job_key("h", "status.json")
        )
    assert status["state"] == "done"


class Recording(modal_store.DirStore):
    """A bucket that notes each key written to it."""

    def __init__(self, root):
        super().__init__(root)
        self.puts: list[str] = []

    def put_file(self, key, path):
        self.puts.append(key)
        super().put_file(key, path)

    def put_bytes(self, key, data):
        self.puts.append(key)
        super().put_bytes(key, data)


def test_a_new_attempt_doesnt_send_back_the_state_it_branches_from(scene):
    # a job's step saved a state and the job ended; a step added later branches from it
    c = f"{scene.home}/.cache/turbozero/c"
    scene.job(step("a", "--epochs 3 --save-state-at 3"), name="p")
    assert scene.runner("p").run() == "done"
    manifest_key = modal_spec.job_key("p", "manifest.json")
    state_key = "files/.cache/turbozero/c/a/state-3.npz"
    before = modal_store.get_json(scene.store, manifest_key)[state_key]
    branch = step("b", f"--epochs 2 --branch-from {c}/a/state-3.npz")
    modal_jobs.extend_job(
        scene.store, "p", [modal_spec.parse_step(branch, str(scene.home))]
    )
    scene.wipe_container()
    store = Recording(scene.store.root)
    runner = modal_run.Runner(store, "p", scene.place(), describe_gpu=dict)
    assert runner.run() == "done"
    assert "branching from" in (scene.root / "l" / "b.log").read_text()
    assert state_key not in store.puts
    # nor does the manifest say it changed: the sync would bring it again
    assert modal_store.get_json(scene.store, manifest_key)[state_key] == before


def test_a_new_attempt_doesnt_send_back_what_it_resumes_from(scene):
    scene.job(
        step("t", "--epochs 12 --save-weights-every 5 --die-at 8"),
        name="p",
        resume_every=5,
    )
    with pytest.raises(RuntimeError, match="lost"):
        scene.runner("p").run()
    died = scene.root / "c" / "t.died"
    keep = died.read_text()
    scene.wipe_container()
    died.parent.mkdir(parents=True)
    died.write_text(keep)

    store = Recording(scene.store.root)
    runner = modal_run.Runner(store, "p", scene.place(), describe_gpu=dict)
    assert runner.run() == "done"
    assert "resuming from 5" in (scene.root / "l" / "t.log").read_text()
    resume_key = modal_spec.job_key("p", "resume", "0", "state.npz")
    # the state it went on from was in the bucket: only the next one, of epoch 10, is sent
    assert store.puts.count(resume_key) == 1
    assert modal_store.get_json(scene.store, resume_key + ".json") == {"epoch": 10}
    # a checkpoint it brought back and didn't write again
    assert "files/.cache/turbozero/c/t/avg4/0.eqx" not in store.puts


def test_a_state_on_its_way_doesnt_hold_up_the_rest(scene):
    """A big state takes minutes to send: meanwhile the checkpoints, the log, the run's rows
    and the manifest go on arriving."""
    scene.job(step("t", "--epochs 6 --save-state-at 2"), name="g")
    manifest_key = modal_spec.job_key("g", "manifest.json")

    class Gate(modal_store.DirStore):
        release = threading.Event()

        def put_bytes(self, key, data):
            if key.endswith(".npz"):
                assert Gate.release.wait(30)
            super().put_bytes(key, data)

    seen = {}

    def watch():
        deadline = time.time() + 20
        while time.time() < deadline:
            manifest = modal_store.get_json(scene.store, manifest_key) or {}
            if "files/.cache/turbozero/c/t/avg4/5.eqx" in manifest and len(scene.rows("g")) == 6:  # fmt: skip
                seen["manifest"] = manifest
                break
            time.sleep(0.05)
        Gate.release.set()

    thread = threading.Thread(target=watch)
    thread.start()
    runner = modal_run.Runner(Gate(scene.store.root), "g", scene.place(), dict)
    assert runner.run() == "done"
    thread.join()
    assert "manifest" in seen, "the rest waited for the state"
    state_key = "files/.cache/turbozero/c/t/state-2.npz"
    assert state_key not in seen["manifest"]  # listed once it's there, not before
    assert state_key in modal_store.get_json(scene.store, manifest_key)
    assert scene.store.sizes(state_key)


# --- sync


def make_finished_job(scene, name="j", flags="--epochs 3"):
    scene.job(step(name, flags), name=name)
    assert scene.runner(name).run() == "done"
    scene.wipe_container()


def test_sync_leaves_alone_a_file_it_didnt_bring(scene):
    make_finished_job(scene)
    mine = scene.root / "c" / "j" / "avg4" / "2.eqx"
    mine.parent.mkdir(parents=True)
    mine.write_text("a local run's")
    lines = scene.sync().run()
    assert mine.read_text() == "a local run's"
    assert any("left alone" in line for line in lines)


def test_sync_drops_only_checkpoints_the_run_rolled_off(scene):
    make_finished_job(scene)
    manifest_key = modal_spec.job_key("j", "manifest.json")
    status_key = modal_spec.job_key("j", "status.json")
    status = modal_store.get_json(scene.store, status_key)
    modal_store.put_json(scene.store, status_key, {**status, "state": "running"})
    sync = scene.sync()
    sync.run()
    manifest = modal_store.get_json(scene.store, manifest_key)
    gone = next(key for key in manifest if key.endswith("1.eqx"))
    other = scene.root / "c" / "j" / "not-brought-here"
    other.write_text("mine")
    del manifest[gone]
    modal_store.put_json(scene.store, manifest_key, manifest)
    sync.run()
    assert not (scene.root / "c" / "j" / "avg4" / "1.eqx").exists()
    assert (scene.root / "c" / "j" / "avg4" / "2.eqx").exists()
    assert other.exists()
    assert scene.store.get_bytes(gone) is not None  # nothing leaves the bucket


def test_a_finished_job_is_left_alone_after_its_last_sync(scene):
    make_finished_job(scene)
    sync = scene.sync()
    assert sync.run()
    assert sync.run() == []


def test_one_jobs_failure_doesnt_stop_the_others(scene):
    make_finished_job(scene, name="a")
    make_finished_job(scene, name="b")

    class Away(modal_store.DirStore):
        def get_bytes(self, key, start=0):
            if key == modal_spec.job_key("a", "manifest.json"):
                raise TimeoutError("timed out")
            return super().get_bytes(key, start)

    sync = modal_sync.Sync(
        Away(scene.store.root), str(scene.home), scene.tmp / "sync.json"
    )
    lines = sync.run()
    assert any(line.startswith("a: sync failed") for line in lines)
    assert sync.failed == ["a"]
    assert (scene.root / "l" / "b.log").exists()
    assert any("b: done, all here" in line for line in lines)
    # tried again next time, and done then
    lines = scene.sync().run()
    assert any("a: done, all here" in line for line in lines)


def test_a_job_run_again_after_its_end_is_synced_again(scene):
    make_finished_job(scene)
    sync = scene.sync()
    sync.run()
    assert sync.run() == []
    # a status rewritten without a new attempt (a last heartbeat): still over
    status_key = modal_spec.job_key("j", "status.json")
    status = modal_store.get_json(scene.store, status_key)
    modal_store.put_json(scene.store, status_key, {**status, "heartbeat": 12345678.9})
    assert sync.run() == []
    # `resume`: a new attempt, running
    attempts = [*status["attempts"], {"start": 1.0, "seconds": 0.0}]
    modal_store.put_json(scene.store, status_key, {**status, "state": "running", "attempts": attempts})  # fmt: skip
    log_key = "files/.cache/turbozero/l/j.log"
    scene.store.put_bytes(log_key, scene.store.get_bytes(log_key) + b"more\n")
    manifest_key = modal_spec.job_key("j", "manifest.json")
    manifest = modal_store.get_json(scene.store, manifest_key)
    manifest[log_key] = [manifest[log_key][0] + 5, 1]
    modal_store.put_json(scene.store, manifest_key, manifest)
    lines = scene.sync().run()  # a sync started since, from what the last one saved
    assert "j: running again" in lines
    assert (scene.root / "l" / "j.log").read_text().endswith("more\n")


def test_jobs_in_finds_jobs(scene):
    scene.job(step("a"), name="a")
    scene.job(step("b"), name="b")
    assert modal_sync.jobs_in(scene.store) == ["a", "b"]


# --- jobs that grow: a driver appends segments as they run


def test_a_following_job_runs_steps_added_while_it_waits(scene):
    home = scene.home
    first = f"{home}/.cache/turbozero/c/a"
    scene.job(
        step("a", "--epochs 3 --save-state-at 3"),
        name="p",
        follow_minutes=0.05,
        states_in_bucket=True,
    )
    runner = scene.runner("p")
    added = threading.Event()

    def driver():
        # once the first segment is done, as a driver would
        while not (Path(first) / "state-3.npz").exists():
            threading.Event().wait(0.05)
        threading.Event().wait(0.3)
        modal_jobs.extend_job(
            scene.store,
            "p",
            [
                modal_spec.parse_step(
                    step("b", f"--epochs 2 --branch-from {first}/state-3.npz"),
                    str(home),
                )
            ],
        )
        added.set()

    thread = threading.Thread(target=driver)
    thread.start()
    assert runner.run() == "done"
    thread.join()
    assert added.is_set()
    assert "branching from" in (scene.root / "l" / "b.log").read_text()
    # its states stay in the bucket: the sync leaves them there
    scene.wipe_container()
    scene.sync().run()
    assert (scene.root / "c" / "a" / "avg4" / "2.eqx").exists()
    assert not (scene.root / "c" / "a" / "state-3.npz").exists()
    assert scene.store.sizes("files/.cache/turbozero/c/a/state-3.npz")


def test_a_following_job_ends_when_nothing_more_comes(scene):
    scene.job(step("a", "--epochs 2"), name="p", follow_minutes=0.01)
    assert scene.runner("p").run() == "done"


def test_a_job_of_segments_keeps_only_the_newest_states_on_its_disk(scene):
    c = f"{scene.home}/.cache/turbozero/c"
    scene.job(
        step("s0", "--epochs 2 --save-state-at 2"),
        # long enough for the mirror to send s0's state before s2 starts
        step(
            "s1",
            f"--epochs 2 --save-state-at 2 --epoch-seconds 0.3 --branch-from {c}/s0/state-2.npz",
        ),
        step("s2", f"--epochs 2 --save-state-at 2 --branch-from {c}/s1/state-2.npz"),
        name="p",
        states_in_bucket=True,
    )
    assert scene.runner("p").run() == "done"
    # s2 needed only s1's: s0's left the disk, and the bucket keeps every one
    assert not (scene.root / "c" / "s0" / "state-2.npz").exists()
    assert (scene.root / "c" / "s1" / "state-2.npz").exists()
    for name in ("s0", "s1", "s2"):
        assert scene.store.sizes(f"files/.cache/turbozero/c/{name}/state-2.npz")


def test_extending_a_job_refuses_a_step_it_already_has_or_a_taken_place(scene):
    scene.job(step("a"), name="p")
    home = str(scene.home)
    with pytest.raises(SystemExit, match="already a step's"):
        modal_jobs.extend_job(
            scene.store, "p", [modal_spec.parse_step(step("a"), home)]
        )
    taken = scene.root / "c" / "b"
    taken.mkdir(parents=True)
    (taken / "x").write_text("a local run's")
    with pytest.raises(SystemExit, match="already has files"):
        modal_jobs.extend_job(
            scene.store, "p", [modal_spec.parse_step(step("b"), home)]
        )
    job = modal_jobs.extend_job(
        scene.store, "p", [modal_spec.parse_step(step("c"), home)], hours=3
    )
    assert [Path(s.ckpt_dir).name for s in job.steps] == ["a", "c"] and job.hours == 3


def test_a_job_stopped_while_it_waits_for_more_steps_ends_as_stopped(scene):
    scene.job(step("a", "--epochs 2"), name="p", follow_minutes=0.2)
    done = scene.root / "c" / "a" / "avg4" / "1.eqx"

    def stop_once_done():
        while not done.exists():
            threading.Event().wait(0.05)
        threading.Event().wait(0.3)
        modal_store.put_json(
            scene.store, modal_spec.job_key("p", "stop.json"), {"stop": True}
        )

    thread = threading.Thread(target=stop_once_done)
    thread.start()
    assert scene.runner("p").run() == "stopped"
    thread.join()


def test_a_step_whose_start_was_never_sent_runs_the_step_that_makes_it_again(scene):
    c = f"{scene.home}/.cache/turbozero/c"
    scene.job(
        step("a", "--epochs 3 --save-state-at 3"),
        step("b", f"--epochs 4 --die-at 1 --branch-from {c}/a/state-3.npz"),
        name="p",
        resume_every=10,
    )
    with pytest.raises(RuntimeError, match="lost"):
        scene.runner("p").run()
    # the machine was lost before a's final state reached the bucket
    (scene.tmp / "bucket" / "files/.cache/turbozero/c/a/state-3.npz").unlink()
    died = (scene.root / "c" / "b.died").read_text()
    scene.wipe_container()
    (scene.root / "c").mkdir(parents=True)
    (scene.root / "c" / "b.died").write_text(died)

    assert scene.runner("p").run() == "done"
    assert "attempt 2, from the start" in (scene.root / "l" / "a.log").read_text()
    assert scene.store.sizes("files/.cache/turbozero/c/a/state-3.npz")


# --- an armada run (`modal_jobs.py run`): the job's run files, followed into $ARM_RUN_DIR


def arm_rows(arm: Path) -> list[dict]:
    return [json.loads(line) for line in (arm / "metrics.jsonl").read_text().splitlines()]  # fmt: skip


def test_an_armada_run_gets_every_steps_rows_across_a_preemption(scene, monkeypatch):
    arm = scene.tmp / "arm-run"
    arm.mkdir()
    monkeypatch.setenv("ARM_RUN_DIR", str(arm))
    scene.job(
        step("a", "--epochs 2"),
        step("t", "--epochs 12 --die-at 8"),
        name="p",
        resume_every=5,
    )
    seen: list[str] = []

    def attempt(_seconds):
        """Between the follower's passes, the job's next attempt on a new machine."""
        seen.append((arm / "status").read_text())
        if len(seen) == 1:
            with pytest.raises(RuntimeError, match="lost"):
                scene.runner("p").run()
            died = (scene.root / "c" / "t.died").read_text()
            scene.wipe_container()
            (scene.root / "c").mkdir(parents=True)
            (scene.root / "c" / "t.died").write_text(died)
        else:
            seen.append((arm / "metrics.jsonl").read_text())
            assert scene.runner("p").run() == "done"

    assert modal_jobs.follow(scene.store, "p", outcome=lambda: None, sleep=attempt) == "done"  # fmt: skip
    assert seen[0] == "modal job p: starting"
    assert seen[1].startswith("modal job p: lost, waiting for Modal to try again (")
    # appended to, never rewritten: rows of epochs run again come twice
    assert (arm / "metrics.jsonl").read_text().startswith(seen[2])
    steps = [row["step"] for row in arm_rows(arm)]
    assert steps[:3] == [0, 1, 0]
    assert steps[-7:] == [5, 6, 7, 8, 9, 10, 11]
    assert set(steps[2:]) == set(range(12))
    assert (arm / "status").read_text().startswith("modal job p: done (")
    assert json.loads((arm / "config.json").read_text())["ckpt"].endswith("/c/t")


@pytest.mark.parametrize(
    "said, state",
    [("done", "done"), ("timeout", "timeout"), ("lost", "lost")],
)
def test_a_job_that_never_says_it_ended_ends_with_its_call(
    scene, monkeypatch, said, state
):
    arm = scene.tmp / "arm-run"
    arm.mkdir()
    monkeypatch.setenv("ARM_RUN_DIR", str(arm))
    scene.job(step("a"), name="p")
    # the runner's last status: it never wrote its final one
    modal_store.put_json(
        scene.store,
        modal_spec.job_key("p", "status.json"),
        {"state": "lost", "attempts": [{"start": 0.0, "seconds": 60.0}]},
    )
    calls = iter([None, said])
    assert modal_jobs.follow(scene.store, "p", outcome=lambda: next(calls), sleep=lambda _: None) == state  # fmt: skip
    assert (arm / "status").read_text().startswith(f"modal job p: {state} (1.0 min")


def test_restoring_the_run_files_drops_a_half_written_row(scene):
    scene.job(step("a"), name="p")
    key = modal_spec.job_key("p", "arm", "metrics.jsonl")
    scene.store.put_bytes(key, b'{"step": 0}\n{"step": 1}\n{"st')
    runner = scene.runner("p")
    modal_run.restore_arm(runner.mirror, str(scene.tmp / "arm"))
    assert (scene.tmp / "arm" / "metrics.jsonl").read_bytes() == b'{"step": 0}\n{"step": 1}\n'  # fmt: skip


def test_a_cancelled_run_stops_its_job_at_once(scene, monkeypatch):
    import os
    import signal
    from argparse import Namespace

    monkeypatch.setenv("HOME", str(scene.home))
    monkeypatch.setenv("ARM_RUN_DIR", str(scene.tmp))
    monkeypatch.setattr(modal_jobs, "open_store", lambda: (scene.store, {}))
    monkeypatch.setattr(modal_jobs, "keep_ca_bundle", lambda: None)
    monkeypatch.setattr(modal_jobs, "STOP_SETTLE_SECONDS", 0.0)
    stopped: list[dict] = []
    monkeypatch.setattr(modal_jobs, "stop_app", stopped.append)

    def hard_exit(code):
        raise SystemExit(code)

    monkeypatch.setattr(modal_jobs, "hard_exit", hard_exit)

    def spawn(job, store):
        modal_store.put_json(store, modal_spec.job_key(job.name, "app.json"), {"app_id": "ap-1", "call_id": "fc-1"})  # fmt: skip

    def follow(*_args):
        os.kill(os.getpid(), signal.SIGHUP)  # armada's tmux kill-session
        time.sleep(10)
        raise AssertionError("not cancelled")

    monkeypatch.setattr(modal_jobs, "spawn", spawn)
    monkeypatch.setattr(modal_jobs, "follow", follow)
    args = Namespace(
        name="arm-7", gpu="CPU", hours=0.1, step=[step("a")], commit="HEAD",
        cpu=2.0, memory=16, resume_every=10, follow=0.0,
        states_in_bucket=False, every=30.0,
    )  # fmt: skip
    before = signal.getsignal(signal.SIGHUP)
    with pytest.raises(SystemExit) as exited:
        modal_jobs.run(args)
    assert exited.value.code == 128 + signal.SIGHUP
    assert signal.getsignal(signal.SIGHUP) == before
    assert stopped == [{"app_id": "ap-1", "call_id": "fc-1"}]
    stop = modal_store.get_json(scene.store, modal_spec.job_key("arm-7", "stop.json"))
    assert stop == {"stop": True}
    # it never started, so only the stop says it ended
    status = modal_store.get_json(scene.store, modal_spec.job_key("arm-7", "status.json"))  # fmt: skip
    assert status == {"state": "stopped"}
    assert (scene.tmp / "status").read_text() == "modal job arm-7: stopped (SIGHUP)"


@pytest.mark.parametrize(
    "result, outcome",
    [
        (TimeoutError(), None),  # what get(timeout=0) raises while the call runs
        ("done", "done"),
        (RuntimeError("step 0 lost: try again"), "lost"),
    ],
)
def test_modals_word_on_a_call(scene, monkeypatch, result, outcome):
    modal = pytest.importorskip("modal")

    class Call:
        def get(self, timeout=None):
            if isinstance(result, BaseException):
                raise result
            return result

    monkeypatch.setattr(modal.FunctionCall, "from_id", lambda _id: Call())
    assert modal_jobs.call_outcome(scene.store, "p") is None  # no call yet
    key = modal_spec.job_key("p", "app.json")
    modal_store.put_json(scene.store, key, {"app_id": "ap-1", "call_id": "fc-1"})
    assert modal_jobs.call_outcome(scene.store, "p") == outcome


def test_a_stop_now_outlasts_the_dying_containers_heartbeats(scene, monkeypatch):
    scene.job(step("a"), name="p")
    key = modal_spec.job_key("p", "status.json")
    running = {"state": "running", "attempts": [{"start": 0.0, "seconds": 1.0}]}
    modal_store.put_json(scene.store, key, running)
    modal_store.put_json(scene.store, modal_spec.job_key("p", "app.json"), {"app_id": "ap-1", "call_id": "fc-1"})  # fmt: skip
    monkeypatch.setattr(modal_jobs, "stop_app", lambda app: None)
    beats = iter([True, False, True, False])

    def sleep(_seconds):
        if next(beats, False):  # the container's heartbeat, after the stop's
            modal_store.put_json(scene.store, key, running)

    assert modal_jobs.stop_job(scene.store, "p", now=True, settle=12.0, sleep=sleep)
    assert modal_store.get_json(scene.store, key)["state"] == "stopped"
    assert modal_store.get_json(scene.store, key)["attempts"] == running["attempts"]
