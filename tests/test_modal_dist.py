"""The distributed-run orchestrator, offline: a fake Modal (calls that run until a test ends them)
and the run's volumes as local directories, on a clock the tests move."""

import json
import os
import signal
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from example_modules import load_example

from core.distributed.contract import Control, WorkerStatus

modal_dist, modal_hosts, modal_spec = load_example(
    "othello", "modal_dist", "modal_hosts", "modal_spec"
)
CallResult = modal_dist.CallResult
WRONG = f"{modal_hosts.WRONG_CPU}AuthenticAMD-25-1 in ta-123"
RUN = "al-test"


class Clock:
    def __init__(self, t: float = 1_000_000.0) -> None:
        self.t = t

    def __call__(self) -> float:
        return self.t

    def advance(self, seconds: float) -> None:
        self.t += seconds


class FakeBackend:
    """Modal's calls as records a test ends by hand."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.results: dict[str, Any] = {}
        self.kinds: dict[str, str] = {}
        self.worker_ids: dict[str, str] = {}
        self.spawned: list[str] = []
        self.cancelled: list[tuple[str, bool]] = []
        self.stopped_apps: list[str] = []
        self.fail_spawns = 0
        self._volumes: Any = None

    def _new(self, kind: str) -> str:
        call_id = f"fc-{len(self.results) + 1}"
        self.results[call_id] = CallResult(False)
        self.kinds[call_id] = kind
        return call_id

    def deploy_actors(self, spec: Any) -> str:
        return "ap-actors"

    def launch_learner(self, spec: Any) -> tuple[str, str]:
        return "ap-learner", self._new("learner")

    def spawn_actor(self, spec: Any, worker_id: str) -> str:
        if self.fail_spawns:
            self.fail_spawns -= 1
            raise ConnectionError("Modal away")
        call_id = self._new("actor")
        self.worker_ids[worker_id] = call_id
        self.spawned.append(worker_id)
        return call_id

    def poll(self, call_id: str) -> Any:
        return self.results[call_id]

    def cancel(self, call_id: str, terminate: bool) -> None:
        self.cancelled.append((call_id, terminate))
        self.results[call_id] = CallResult(True, error="InputCancellation")

    def stop_app(self, app_id: str) -> None:
        self.stopped_apps.append(app_id)

    def volumes(self, spec: Any) -> Any:
        if self._volumes is None:
            self._volumes = modal_dist.LocalVolumes(
                spec.run_id, self.root / "weights", self.root / "shards"
            )
        return self._volumes

    # for the tests

    def end(self, worker_id: str, value: Any = None, error: str | None = None) -> None:
        self.results[self.worker_ids[worker_id]] = CallResult(True, value, error)

    def end_learner(self, value: Any = None, error: str | None = None) -> None:
        (call_id,) = [c for c, k in self.kinds.items() if k == "learner"]
        self.results[call_id] = CallResult(True, value, error)

    def live(self) -> list[str]:
        return [w for w, c in self.worker_ids.items() if not self.results[c].done]


class Scene:
    def __init__(self, tmp_path: Path, workers: int = 3, **spec: Any) -> None:
        self.clock = Clock()
        self.backend = FakeBackend(tmp_path)
        self.lines: list[str] = []
        self.state = modal_dist.RunState(
            modal_dist.RunSpec(RUN, **spec), workers, self.clock()
        )
        self.volumes = self.backend.volumes(self.state.spec)
        self.orch = modal_dist.Orchestrator(
            self.state,
            self.backend,
            self.volumes,
            clock=self.clock,
            log=self.lines.append,
        )

    def slot(self, worker_id: str) -> Any:
        (rec,) = [r for r in self.state.calls.values() if r.worker_id == worker_id]
        return self.state.slots[rec.slot]

    def record(self, worker_id: str) -> Any:
        return self.state.calls[self.backend.worker_ids[worker_id]]

    def control(self) -> Control:
        control = self.volumes.get_control()
        assert control is not None
        return control


@pytest.fixture
def scene(tmp_path: Path) -> Scene:
    scene = Scene(tmp_path)
    scene.orch.launch()
    return scene


def test_launch_starts_the_learner_then_workers_with_unique_ids(scene, tmp_path):
    assert scene.backend.spawned == ["w0001", "w0002", "w0003"]
    assert [slot.call_id for slot in scene.state.slots] == [
        scene.backend.worker_ids[w] for w in ("w0001", "w0002", "w0003")
    ]
    assert scene.state.learner_app_id == "ap-learner"
    assert scene.state.actors_app_id == "ap-actors"
    learner = scene.state.learner()
    assert learner is not None and learner.kind == "learner"
    # the state survives a save and a load whole
    modal_dist.save_state(scene.state, tmp_path / "state")
    again = modal_dist.load_state(RUN, tmp_path / "state")
    assert again == scene.state


def test_a_learner_that_wont_start_takes_the_actors_app_down(tmp_path):
    scene = Scene(tmp_path)

    def fail(spec):
        raise RuntimeError("image build failed")

    scene.backend.launch_learner = fail
    with pytest.raises(RuntimeError):
        scene.orch.launch()
    assert scene.backend.stopped_apps == ["ap-actors"]
    assert scene.backend.spawned == []


def test_an_actor_on_the_wrong_cpu_is_replaced_by_a_fresh_worker(scene):
    scene.backend.end("w0002", WRONG)
    scene.orch.tick()
    assert scene.backend.spawned == ["w0001", "w0002", "w0003", "w0004"]
    old = scene.record("w0002")
    assert (old.outcome, old.cpu_model) == ("wrong_cpu", "AuthenticAMD-25-1")
    slot = scene.slot("w0004")
    assert slot.index == 1 and slot.rerolls == 1 and slot.restarts == 0


def test_rerolls_stop_at_the_cap_and_reset_once_one_lands(tmp_path):
    scene = Scene(tmp_path, workers=2, rerolls=2)
    scene.orch.launch()
    worker = "w0001"
    for expected in ("w0003", "w0004"):
        scene.backend.end(worker, WRONG)
        scene.orch.tick()
        assert scene.backend.spawned[-1] == expected
        worker = expected
    scene.backend.end(worker, WRONG)
    scene.orch.tick()
    # the third in a row: the slot is given up, the other slot goes on
    assert scene.backend.spawned[-1] == "w0004"
    assert scene.state.slots[0].retired is not None
    assert scene.state.slots[0].call_id is None
    assert scene.state.slots[1].call_id is not None
    status = scene.orch.status()
    assert (status.retired_slots, status.wrong_cpu) == (1, 3)
    # a container that lands (and later dies) resets its slot's count
    scene.backend.end("w0002", WRONG)
    scene.orch.tick()
    scene.backend.end("w0005", error="preempted")
    scene.orch.tick()
    assert scene.state.slots[1].rerolls == 0
    assert scene.state.slots[1].restarts == 1


def test_a_dead_actor_is_replaced_while_the_learner_lives(scene):
    scene.backend.end("w0001", error="ExecutionError: preempted")
    scene.backend.end("w0003", {"reason": "signal", "shards": 4})
    scene.orch.tick()
    assert scene.backend.spawned[3:] == ["w0004", "w0005"]
    assert scene.record("w0001").outcome == "failed"
    assert scene.record("w0003").outcome == "returned"
    assert scene.slot("w0004").restarts == 1
    assert sorted(scene.backend.live()) == ["w0002", "w0004", "w0005"]


def test_a_slot_that_keeps_losing_actors_is_given_up(tmp_path):
    scene = Scene(tmp_path, workers=1, restarts=1)
    scene.orch.launch()
    scene.backend.end("w0001", error="crash")
    scene.orch.tick()
    scene.backend.end("w0002", error="crash")
    scene.orch.tick()
    assert scene.backend.spawned == ["w0001", "w0002"]
    assert scene.state.slots[0].retired == "2 actors lost"


def test_spawning_that_fails_is_tried_again_next_tick(scene):
    scene.backend.end("w0001", error="crash")
    scene.backend.fail_spawns = 1
    scene.orch.tick()
    assert scene.backend.spawned == ["w0001", "w0002", "w0003"]
    assert scene.state.slots[0].call_id is None
    scene.orch.tick()
    assert scene.backend.spawned[-1] == "w0004"
    assert scene.state.slots[0].call_id == scene.backend.worker_ids["w0004"]


def test_no_replacements_once_the_learner_has_ended(scene):
    scene.volumes.put_control(Control(run_id=RUN, version=7))
    scene.backend.end_learner(error="FunctionTimeoutError")
    scene.backend.end("w0001", error="crash")
    scene.orch.tick()
    assert scene.backend.spawned == ["w0001", "w0002", "w0003"]
    assert scene.state.stop_reason == "learner failed"
    # the actors are told to stop, keeping the learner's control otherwise
    control = scene.control()
    assert control.stop and control.version == 7


def test_no_replacements_while_stopping(scene):
    scene.orch.request_stop("asked to stop")
    assert scene.control().stop
    scene.backend.end("w0001", {"reason": "stop"})
    scene.backend.end("w0002", error="crash")
    scene.orch.tick()
    assert scene.backend.spawned == ["w0001", "w0002", "w0003"]
    assert scene.backend.cancelled == []  # within the grace period
    assert scene.state.finished is None


def test_scale_up_takes_fresh_ids_and_down_cancels_the_newest(scene):
    scene.orch.scale(5)
    assert scene.backend.spawned[3:] == ["w0004", "w0005"]
    scene.orch.scale(2)
    cancelled = [call for call, _ in scene.backend.cancelled]
    assert cancelled == [
        scene.backend.worker_ids[w] for w in ("w0005", "w0004", "w0003")
    ]
    # gently: the actor gets to flush its games
    assert not any(terminate for _, terminate in scene.backend.cancelled)
    assert scene.record("w0005").outcome == "cancelled"
    assert len(scene.state.slots) == 2
    scene.orch.tick()
    assert len(scene.backend.spawned) == 5
    assert sorted(scene.backend.live()) == ["w0001", "w0002"]
    # ids are never reused
    scene.orch.scale(3)
    assert scene.backend.spawned[-1] == "w0006"
    assert len(set(scene.backend.spawned)) == len(scene.backend.spawned)


def test_scale_down_prefers_younger_rerolling_slots_over_landed_workers(tmp_path):
    scene = Scene(tmp_path, workers=3, rerolls=5)
    scene.orch.launch()
    # Slot 0 rerolls later while slot 2 stays landed from t=0
    scene.clock.advance(60)
    scene.backend.end("w0001", WRONG)
    scene.orch.tick()
    assert scene.backend.spawned[-1] == "w0004"  # slot 0's younger reroll
    scene.orch.scale(2)
    cancelled = [call for call, _ in scene.backend.cancelled]
    assert cancelled == [scene.backend.worker_ids["w0004"]]
    assert sorted(scene.backend.live()) == ["w0002", "w0003"]


def test_scale_gives_given_up_slots_another_chance(tmp_path):
    scene = Scene(tmp_path, workers=1, rerolls=0)
    scene.orch.launch()
    scene.backend.end("w0001", WRONG)
    scene.orch.tick()
    assert scene.state.slots[0].retired is not None
    scene.orch.scale(1)
    assert scene.backend.spawned == ["w0001", "w0002"]


def test_budget_stops_the_run_then_cancels_what_stays(tmp_path):
    scene = Scene(tmp_path, max_dollars=1.0, stop_grace_s=60, learner_grace_s=300)
    scene.orch.launch()
    scene.volumes.put_control(Control(run_id=RUN, version=3))
    spec = scene.state.spec
    per_s = spec.learner_dollars_per_s() + 3 * spec.worker_dollars_per_s()
    scene.clock.advance(0.99 / per_s)
    scene.orch.tick()
    assert scene.state.stop_requested is None
    scene.clock.advance(0.02 / per_s)
    scene.orch.tick()
    assert scene.state.stop_reason is not None
    assert scene.state.stop_reason.startswith("$1.0")
    assert scene.control().stop and scene.control().version == 3
    # one actor leaves as told; the others are cancelled after the grace
    scene.backend.end("w0001", {"reason": "stop"})
    scene.clock.advance(30)
    scene.orch.tick()
    assert scene.backend.cancelled == []
    scene.clock.advance(31)
    scene.orch.tick()
    learner_call = scene.state.learner_call
    assert sorted(scene.backend.cancelled) == sorted(
        (scene.backend.worker_ids[w], True) for w in ("w0002", "w0003")
    )
    assert scene.state.finished is None  # the learner has its own grace
    scene.clock.advance(300)
    scene.orch.tick()
    assert scene.backend.cancelled[-1] == (learner_call, True)
    assert scene.state.finished is not None
    assert scene.backend.stopped_apps == ["ap-actors", "ap-learner"]
    assert scene.backend.spawned == ["w0001", "w0002", "w0003"]
    # a finished run's spend stops growing
    spent = scene.state.dollars_spent(scene.clock())
    scene.clock.advance(1000)
    assert scene.state.dollars_spent(scene.clock()) == spent


def test_hours_limit_stops_the_run(tmp_path):
    scene = Scene(tmp_path, hours=0.5)
    scene.orch.launch()
    scene.clock.advance(1799)
    scene.orch.tick()
    assert scene.state.stop_requested is None
    scene.clock.advance(1)
    scene.orch.tick()
    assert scene.state.stop_reason == "0.5 hours up"
    assert scene.control().stop


def test_a_learner_that_finishes_ends_the_run(scene):
    scene.volumes.put_control(Control(run_id=RUN, version=9, stop=True))
    scene.backend.end_learner()
    for worker in ("w0001", "w0002", "w0003"):
        scene.backend.end(worker, {"reason": "stop"})
    scene.orch.tick()
    assert scene.state.stop_reason == "learner returned"
    assert scene.state.finished is not None
    assert scene.backend.cancelled == []


def test_stop_is_kept_when_the_learner_writes_over_it(scene):
    scene.orch.request_stop("asked to stop")
    # the learner publishes another version, its control without the stop
    scene.volumes.put_control(Control(run_id=RUN, version=4))
    scene.orch.tick()
    assert scene.control().stop and scene.control().version == 4


def test_stop_now_cancels_everything_at_once(scene):
    scene.orch.request_stop("asked to stop", now=True)
    assert len(scene.backend.cancelled) == 4
    assert all(terminate for _, terminate in scene.backend.cancelled)
    assert scene.state.finished is not None
    assert scene.backend.stopped_apps == ["ap-actors", "ap-learner"]
    # nothing more happens to a finished run
    scene.orch.tick()
    assert len(scene.backend.spawned) == 3


def heartbeat(worker_id: str, cpu: str, ts: float, **rates: Any) -> WorkerStatus:
    return WorkerStatus(
        worker_id=worker_id,
        cpu_model=cpu,
        isa=["avx512f"],
        threads=8,
        weight_version=rates.pop("version", 5),
        evals_per_s=rates.get("evals", 0.0),
        games_per_s=rates.get("games", 0.0),
        samples_per_s=rates.get("samples", 0.0),
        total_evals=0,
        total_games=0,
        total_samples=0,
        paused=rates.get("paused", False),
        ts=ts,
    )


def test_status_sums_the_live_workers_and_prices_the_run(scene):
    now = scene.clock()
    volumes = scene.volumes
    volumes.put_control(Control(run_id=RUN, version=5, paused=True))
    sapphire, genoa = "GenuineIntel-6-143", "AuthenticAMD-25-17"
    volumes.put_worker_status(
        heartbeat("w0001", sapphire, now, evals=1000, games=2, samples=100)
    )
    volumes.put_worker_status(
        heartbeat("w0002", sapphire, now, evals=1500, games=3, samples=150, version=4)
    )
    volumes.put_worker_status(
        heartbeat("w0003", genoa, now, evals=500, games=1, samples=50, paused=True)
    )
    # a worker that's gone (its call ended) doesn't count, however fresh its heartbeat
    volumes.put_worker_status(
        heartbeat("w0099", genoa, now, evals=9999, games=99, samples=999)
    )
    for seq in (1, 2):
        volumes.put_shard("w0001", seq, b"shard")
    scene.clock.advance(100)
    status = scene.orch.status()
    assert status.workers_by_cpu == {sapphire: 2, genoa: 1}
    assert (status.evals_per_s, status.games_per_s, status.samples_per_s) == (
        3000,
        6,
        300,
    )
    assert status.weight_versions == [4, 5]
    assert (status.version, status.paused, status.paused_workers) == (5, True, 1)
    assert status.shards == 2
    assert (status.live_workers, status.target_workers, status.reporting) == (3, 3, 3)
    # L40S + 8 cores + 64 GiB, and three workers of 8 cores + 4 GiB
    learner = 0.000542 + 8 * 0.0000131 + 64 * 0.00000222
    worker = 8 * 0.0000131 + 4 * 0.00000222
    assert status.dollars_per_hour == pytest.approx(3600 * (learner + 3 * worker))
    assert status.dollars_spent == pytest.approx(100 * (learner + 3 * worker))
    assert learner == pytest.approx(
        modal_spec.GPU_PER_SECOND["L40S"]
        + 8 * modal_spec.CORE_PER_SECOND
        + 64 * modal_spec.GIB_PER_SECOND
    )
    line = modal_dist.format_status(status)
    for part in ("v5 paused", f"{sapphire}: 2", "3.00k evals/s", "shards 2", "/h $"):
        assert part in line, line
    # a worker that dies stops costing and counting
    scene.backend.end("w0003", error="crash")
    scene.orch.tick()
    status = scene.orch.status()
    assert genoa not in status.workers_by_cpu or status.workers_by_cpu[genoa] == 0
    assert status.dollars_per_hour == pytest.approx(3600 * (learner + 3 * worker))


def test_status_without_local_state_counts_fresh_heartbeats(tmp_path):
    volumes = modal_dist.LocalVolumes(RUN, tmp_path / "w", tmp_path / "s")
    volumes.put_worker_status(heartbeat("a", "x", 1000.0, evals=10))
    volumes.put_worker_status(heartbeat("b", "x", 800.0, evals=20))
    status = modal_dist.read_status(volumes, 1010.0)
    assert (status.reporting, status.evals_per_s, status.version) == (1, 10, None)
    assert status.dollars_per_hour is None
    assert "no control yet" in modal_dist.format_status(status)


def test_sync_brings_checkpoints(tmp_path):
    volumes = modal_dist.LocalVolumes(RUN, tmp_path / "w", tmp_path / "s")
    volumes.put_control(Control(run_id=RUN, version=2))
    ckpt = volumes.weights_dir / "checkpoints"
    (ckpt / "avg4").mkdir(parents=True)
    (ckpt / "avg4" / "10.eqx").write_bytes(b"net10")
    (ckpt / "state-10.npz").write_bytes(b"big state")
    volumes.put_weights(2, b"native")  # weights/: the actors', not brought
    (volumes.weights_dir / "arm").mkdir()
    (volumes.weights_dir / "arm" / "status").write_text(
        "x"
    )  # the follower's, not brought
    dest = tmp_path / "dest"
    sync_state = tmp_path / "state" / f"{RUN}.sync.json"

    def sync(**kwargs):
        return modal_dist.sync_run(volumes, dest, sync_state, **kwargs)

    sync()
    assert (dest / "checkpoints" / "avg4" / "10.eqx").read_bytes() == b"net10"
    assert not (dest / "checkpoints" / "state-10.npz").exists()
    assert not (dest / "weights").exists() and not (dest / "arm").exists()
    assert Control.from_bytes((dest / "control.json").read_bytes()).version == 2
    # again: only what's new
    (ckpt / "avg4" / "11.eqx").write_bytes(b"net11")
    volumes.put_control(Control(run_id=RUN, version=3))
    lines = sync()
    assert lines == [str(dest / "checkpoints" / "avg4" / "11.eqx")]
    assert Control.from_bytes((dest / "control.json").read_bytes()).version == 3
    sync(states=True)
    assert (dest / "checkpoints" / "state-10.npz").read_bytes() == b"big state"


# --- the CLI, with the fake Modal ---


def cli_for(tmp_path: Path, scene: Scene) -> tuple[Any, list[str]]:
    out: list[str] = []
    cli = modal_dist.Cli(
        make_backend=lambda: scene.backend,
        state_dir=tmp_path / "state",
        clock=scene.clock,
        sleep=lambda s: scene.clock.advance(s),
        out=out.append,
    )
    modal_dist.save_state(scene.state, tmp_path / "state")
    return cli, out


def test_cli_scale_status_and_stop(scene, tmp_path):
    cli, out = cli_for(tmp_path, scene)
    modal_dist.main(["scale", "--run", RUN, "--workers", "4"], cli)
    assert scene.backend.spawned[-1] == "w0004"
    state = modal_dist.load_state(RUN, tmp_path / "state")
    assert state.target_workers == 4 and len(state.live_actors()) == 4
    out.clear()
    modal_dist.main(["status", "--run", RUN, "--json"], cli)
    status = json.loads(out[-1])
    assert (status["live_workers"], status["learner"]) == (4, "running")
    modal_dist.main(["stop", "--run", RUN, "--now"], cli)
    state = modal_dist.load_state(RUN, tmp_path / "state")
    assert state.finished is not None and not state.live_calls()


def test_cli_watch_replaces_actors_until_the_run_ends(scene, tmp_path):
    cli, out = cli_for(tmp_path, scene)
    scene.backend.end("w0002", WRONG)
    ticks = []

    def sleep(seconds: float) -> None:
        ticks.append(seconds)
        scene.clock.advance(seconds)
        # two passes, 5 s apart in 1 s steps: the learner finishes, the actors leave as told
        if len(ticks) == 10:
            scene.backend.end_learner()
            for worker in scene.backend.live():
                scene.backend.end(worker, {"reason": "stop"})

    cli.sleep = sleep
    modal_dist.main(["watch", "--run", RUN, "--poll", "5", "--sync-every", "0"], cli)
    state = modal_dist.load_state(RUN, tmp_path / "state")
    assert "w0004" in scene.backend.spawned
    assert state.finished is not None and ticks == [1] * 10
    assert sum(RUN in line and "workers" in line for line in out) == 3


def test_cli_up_parses_the_spec(tmp_path):
    donnager = tmp_path / "donnager"
    donnager.mkdir()
    (donnager / "Makefile").write_text("")
    args = modal_dist.parser().parse_args(
        [
            "up",
            "--run-id",
            RUN,
            "--gpu",
            "H100",
            "--workers",
            "6",
            "--worker-cpus",
            "4",
            "--cpu-req",
            "",
            "--max-dollars",
            "25",
            "--donnager-dir",
            str(donnager),
        ]
    )
    args.commit = "abc123"
    spec = modal_dist.spec_from_args(args, ["--net", "resnet:2x32", "--epochs", "3"])
    assert (spec.gpu, spec.worker_cpus, spec.cpu_req, spec.max_dollars) == (
        "H100",
        4.0,
        None,
        25.0,
    )
    assert spec.donnager_dir == str(donnager.resolve()) and spec.donnager_commit is None
    assert spec.threads() == 4
    argv = modal_dist.learner_argv(spec)
    assert argv[:2] == ["--run-id", RUN]
    # the code the run is made of goes into the learner's config
    assert spec.donnager_code == f"{donnager.resolve()} (not a git checkout)"
    learn = modal_dist.modal_learner.learn_parser().parse_args(argv)
    assert learn.code == ["turbozero=abc123", f"donnager={spec.donnager_code}"]
    assert "--weights-volume" in argv and "tz-al-weights" in argv
    with pytest.raises(SystemExit):
        modal_dist.spec_from_args(args, ["--run-id", "other"])
    args.gpu = "TPU"
    with pytest.raises(SystemExit):
        modal_dist.spec_from_args(args, [])


def test_wrong_cpu_model_reads_the_actors_message():
    assert modal_dist.wrong_cpu_model(WRONG) == "AuthenticAMD-25-1"
    assert modal_dist.wrong_cpu_model({"reason": "stop"}) is None
    assert modal_dist.wrong_cpu_model("fine") is None


def test_cli_watch_ends_a_finished_run_even_if_sync_fails(scene, tmp_path):
    cli, out = cli_for(tmp_path, scene)

    def broken_sync(*args, **kwargs):
        raise ConnectionError("Modal away")

    cli._sync = broken_sync
    scene.orch.request_stop("asked to stop", now=True)
    modal_dist.save_state(scene.state, tmp_path / "state")
    # stopped before the learner finished: a failure
    assert modal_dist.main(["watch", "--run", RUN, "--sync-every", "60"], cli) == 1
    assert any("sync failed" in line for line in out)


def test_cli_up_launches_and_frees_the_run_id_if_launch_fails(tmp_path, monkeypatch):
    monkeypatch.setattr(modal_dist, "code_commit", lambda repo: "f" * 40)
    donnager = tmp_path / "donnager"
    donnager.mkdir()
    (donnager / "Makefile").write_text("")
    scene = Scene(tmp_path)
    out: list[str] = []
    cli = modal_dist.Cli(
        make_backend=lambda: scene.backend,
        state_dir=tmp_path / "state",
        clock=scene.clock,
        out=out.append,
    )
    argv = ["up", "--run-id", RUN, "--workers", "2", "--donnager-dir", str(donnager)]
    learner = ["--", "--net", "resnet:2x32", "--epochs", "3"]

    def fail(spec):
        raise RuntimeError("image build failed")

    real, scene.backend.launch_learner = scene.backend.launch_learner, fail
    with pytest.raises(RuntimeError):
        modal_dist.main(argv + learner, cli)
    assert not modal_dist.state_path(RUN, tmp_path / "state").exists()
    scene.backend.launch_learner = real
    modal_dist.main(argv + learner, cli)
    state = modal_dist.load_state(RUN, tmp_path / "state")
    assert state.spec.commit == "f" * 40 and state.spec.learner_args[:2] == [
        "--net",
        "resnet:2x32",
    ]
    assert scene.backend.spawned == ["w0001", "w0002"]
    with pytest.raises(SystemExit):
        modal_dist.main(argv + learner, cli)


# --- under armada: the follower ---


@pytest.fixture
def arm_dir(tmp_path, monkeypatch):
    """$ARM_RUN_DIR set, and the signal handlers a test's follower installs put back."""
    arm = tmp_path / "arm"
    arm.mkdir()
    monkeypatch.setenv("ARM_RUN_DIR", str(arm))
    # the follower points TLS at its own copy of the CA bundle: put the variables back after
    for name in ("SSL_CERT_FILE", "REQUESTS_CA_BUNDLE"):
        monkeypatch.delenv(name, raising=False)
    # a hangup sends the follower's output to /dev/null: put pytest's back after
    monkeypatch.setattr(sys, "stdout", sys.stdout)
    monkeypatch.setattr(sys, "stderr", sys.stderr)
    handlers = {sig: signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGHUP)}
    yield arm
    for sig, handler in handlers.items():
        signal.signal(sig, handler)


def learner_writes(scene: Scene, rows: list[dict], status: str, tail: str = "") -> None:
    """What the learner's armlog leaves in `<run>/arm/` on the weights volume."""
    arm = scene.volumes.weights_dir / "arm"
    arm.mkdir(exist_ok=True)
    with open(arm / "metrics.jsonl", "a") as f:
        f.write("".join(json.dumps(row) + "\n" for row in rows) + tail)
    (arm / "status").write_text(status)
    (arm / "config.json").write_text('{"distributed": {"run_id": "al-test"}}')


def test_the_follower_copies_the_learners_files_and_exits_0_when_it_finishes(
    tmp_path, arm_dir
):
    scene = Scene(tmp_path, workers=2, max_dollars=5.0, hours=2.0)
    scene.orch.launch()
    cli, _ = cli_for(tmp_path, scene)
    learner_writes(scene, [{"step": 0, "loss": 2.0}], "epoch 1/2: training", '{"st')
    passes = []
    sleeps = []

    def sleep(seconds: float) -> None:
        sleeps.append(seconds)
        scene.clock.advance(seconds)
        if len(sleeps) == 1:  # after the first pass, the learner finishes
            passes.append((arm_dir / "status").read_text())
            learner_writes(scene, [], "finished: done", 'ep": 1, "loss": 1.0}\n')
            scene.backend.end_learner("finished: done")
            for worker in scene.backend.live():
                scene.backend.end(worker, {"reason": "stop"})

    cli.sleep = sleep
    code = modal_dist.main(
        ["watch", "--run", RUN, "--poll", "5", "--sync-every", "0"], cli
    )
    assert code == 0
    # the learner's rows as it wrote them, the half line once whole
    rows = [json.loads(x) for x in (arm_dir / "metrics.jsonl").read_text().splitlines()]
    assert rows == [{"step": 0, "loss": 2.0}, {"step": 1, "loss": 1.0}]
    assert json.loads((arm_dir / "config.json").read_text())["distributed"]
    # its status, then the fleet's
    first = passes[0].split(" | ")
    assert first[:2] == ["epoch 1/2: training", "workers 2 of 2"]
    assert first[3].startswith("$") and "of $5.00" in first[3]
    assert first[4].endswith("of 2 h")
    last = (arm_dir / "status").read_text()
    assert last.startswith("finished: done | workers 0 of 2")
    assert "ended: learner returned" in last


def test_the_follower_fails_when_the_run_hits_its_budget(tmp_path, arm_dir):
    scene = Scene(tmp_path, workers=2, max_dollars=1.0, stop_grace_s=0.0)
    scene.orch.launch()
    cli, _ = cli_for(tmp_path, scene)
    ended: list[bool] = []

    def sleep(seconds: float) -> None:
        scene.clock.advance(seconds)
        # the learner sees control.stop and leaves early
        control = scene.volumes.get_control()
        if control is not None and control.stop and not ended:
            ended.append(True)
            learner_writes(scene, [], "stopped: external stop")
            scene.backend.end_learner("stopped: external stop")

    cli.sleep = sleep
    code = modal_dist.main(
        ["watch", "--run", RUN, "--poll", "600", "--sync-every", "0"], cli
    )
    assert code == 1
    state = modal_dist.load_state(RUN, tmp_path / "state")
    assert state.stop_reason is not None and state.stop_reason.startswith("$")
    assert "ended: $" in (arm_dir / "status").read_text()


def test_a_failed_learner_fails_the_run(scene):
    scene.backend.end_learner(error="CalledProcessError: exit 1")
    scene.orch.tick()
    assert modal_dist.exit_code(scene.state) == 1


def test_a_learner_that_stopped_early_fails_the_run(scene):
    scene.backend.end_learner("stopped: no shards for 1800 s")
    scene.orch.tick()
    assert scene.state.learner().detail == "stopped: no shards for 1800 s"
    assert modal_dist.exit_code(scene.state) == 1


class Exited(BaseException):
    """The follower's `os._exit`, for a test to catch."""


def test_cancelling_the_follower_stops_the_run_at_once(tmp_path, arm_dir):
    scene = Scene(tmp_path, workers=2)
    scene.orch.launch()
    cli, out = cli_for(tmp_path, scene)

    def exit(code: int) -> None:
        raise Exited(code)

    cli.exit = exit
    sleeps = []

    def sleep(seconds: float) -> None:
        sleeps.append(seconds)
        scene.clock.advance(seconds)
        if len(sleeps) == 3:  # armada kills the run's terminal
            signal.raise_signal(signal.SIGHUP)

    cli.sleep = sleep
    with pytest.raises(Exited) as exited:
        modal_dist.main(
            ["watch", "--run", RUN, "--poll", "60", "--sync-every", "0"], cli
        )
    # it stopped from the handler, mid-sleep, and cancelled every call
    assert exited.value.args == (128 + signal.SIGHUP,)
    assert sleeps == [1.0] * 3
    state = modal_dist.load_state(RUN, tmp_path / "state")
    assert state.finished is not None and not state.live_calls()
    assert state.stop_reason == f"cancelled (signal {int(signal.SIGHUP)})"
    assert len(scene.backend.cancelled) == 3
    assert all(terminate for _, terminate in scene.backend.cancelled)
    assert scene.control().stop
    # with the terminal gone, what it says goes to the state's directory too
    log = (tmp_path / "state" / f"{RUN}.log").read_text()
    assert "stopping the run now" in log and "every call cancelled" in log
    assert any("stopping the run now" in line for line in out)
    # TLS's CA bundle is a copy outside the environment armada removes
    bundle = os.environ["SSL_CERT_FILE"]
    assert os.environ["REQUESTS_CA_BUNDLE"] == bundle and ".venv" not in bundle
    assert Path(bundle).stat().st_size > 0
    os.unlink(bundle)


def test_a_cancel_while_launching_stops_the_run_once_it_is_up(tmp_path, arm_dir):
    donnager = tmp_path / "donnager"
    donnager.mkdir()
    (donnager / "Makefile").write_text("")
    scene = Scene(tmp_path)
    cli = modal_dist.Cli(
        make_backend=lambda: scene.backend,
        state_dir=tmp_path / "state",
        clock=scene.clock,
        sleep=scene.clock.advance,
        out=[].append,
    )
    real = scene.backend.launch_learner

    def launch_learner(spec):
        signal.raise_signal(signal.SIGTERM)  # armada cancels while images build
        return real(spec)

    scene.backend.launch_learner = launch_learner
    argv = ["up", "--run-id", RUN, "--workers", "2", "--donnager-dir", str(donnager)]
    code = modal_dist.main(argv + ["--watch", "--", "--net", "resnet:2x32"], cli)
    assert code == 128 + signal.SIGTERM
    state = modal_dist.load_state(RUN, tmp_path / "state")
    # the launch finished, then everything it started was cancelled
    assert state.learner() is not None and len(state.calls) == 3
    assert state.finished is not None and not state.live_calls()


def test_outside_armada_watch_writes_no_run_files(scene, tmp_path, monkeypatch):
    monkeypatch.delenv("ARM_RUN_DIR", raising=False)
    monkeypatch.chdir(tmp_path)
    cli, _ = cli_for(tmp_path, scene)
    learner_writes(scene, [{"step": 0}], "epoch 0/1: training")
    scene.orch.request_stop("asked to stop", now=True)
    modal_dist.save_state(scene.state, tmp_path / "state")
    before = sorted(p.name for p in tmp_path.iterdir())
    modal_dist.main(["watch", "--run", RUN, "--sync-every", "0"], cli)
    assert sorted(p.name for p in tmp_path.iterdir()) == before
    assert cli.cancelled is None


def test_the_learners_image_takes_the_tracked_files_as_they_are(tmp_path):
    repo = tmp_path / "repo"
    (repo / "core" / "sub").mkdir(parents=True)
    (repo / "core" / "sub" / "a.py").write_text("a = 1\n")
    (repo / "top.toml").write_text("")
    (repo / "scratch.txt").write_text("not tracked")
    (repo / ".venv").mkdir()
    (repo / ".venv" / "x").write_text("")

    def git(*args: str) -> None:
        subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)

    git("init", "-q")
    git("add", "core", "top.toml")
    git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "c")
    assert modal_dist.code_paths(repo) == {
        "core",
        "core/sub",
        "core/sub/a.py",
        "top.toml",
    }
    head = modal_dist.code_commit(repo)
    assert len(head) == 40
    # untracked files don't make it dirty (they aren't shipped); a changed tracked one does
    (repo / "top.toml").write_text("x = 1\n")
    assert modal_dist.code_commit(repo) == head + "+dirty"
    # the actors' donnager is stamped the same way
    assert modal_dist.donnager_code(repo) == head + "+dirty"
