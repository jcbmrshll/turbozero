"""The distributed-run orchestrator, offline: a fake Modal (calls that run until a test ends them)
and the run's volumes as local directories, on a clock the tests move."""

import hashlib
import itertools
import json
import math
import os
import signal
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from example_modules import load_example

from core.distributed.contract import Control, ControlUnreadable, WorkerStatus

modal_dist, modal_spec, train = load_example(
    "othello", "modal_dist", "modal_spec", "train"
)
CallResult = modal_dist.CallResult
RUN = "al-test"
MILAN = "AuthenticAMD-25-1"
GRANITE = "GenuineIntel-6-173"
VNNI = "avx512-vnni"


def wrong(started: float | None = None, ended: float | None = None) -> dict:
    """What an actor on the wrong CPU returns."""
    return {
        "wrong_cpu": MILAN,
        "task": "ta-123",
        "container_started": started,
        "ended": ended,
    }


@pytest.fixture(autouse=True)
def importable_train(monkeypatch):
    # modal_learner imports train.py when it checks the learner's arguments
    monkeypatch.setitem(sys.modules, "train", train)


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
        self.cpu_reqs: list[str | None] = []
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

    def spawn_actor(self, spec: Any, worker_id: str, cpu_req: str | None) -> str:
        if self.fail_spawns:
            self.fail_spawns -= 1
            raise ConnectionError("Modal away")
        call_id = self._new("actor")
        self.worker_ids[worker_id] = call_id
        self.spawned.append(worker_id)
        self.cpu_reqs.append(cpu_req)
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
        container_started=rates.get("started"),
    )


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

    def start(self) -> None:
        """Launches, then the learner publishes its first weights and a tick spawns actors."""
        self.orch.launch()
        self.volumes.put_control(Control(run_id=RUN, version=1))
        self.orch.tick()

    def land(self, *workers: str, started: float | None = None) -> None:
        """The workers send heartbeats, and a tick sees them."""
        for worker in workers:
            self.volumes.put_worker_status(
                heartbeat(
                    f"{worker}-ta-{worker}",
                    "GenuineIntel-6-143",
                    self.clock(),
                    started=started,
                )
            )
        self.orch.tick()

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
    scene.start()
    return scene


def test_actors_start_once_the_learner_has_published_weights(tmp_path):
    scene = Scene(tmp_path)
    scene.orch.launch()
    assert scene.state.learner_app_id == "ap-learner"
    assert scene.state.actors_app_id == "ap-actors"
    scene.orch.tick()
    assert scene.backend.spawned == []  # nothing to play yet
    scene.volumes.put_control(Control(run_id=RUN, version=1))
    scene.orch.tick()
    assert scene.backend.spawned == ["w0001", "w0002", "w0003"]
    assert [slot.call_id for slot in scene.state.slots] == [
        scene.backend.worker_ids[w] for w in ("w0001", "w0002", "w0003")
    ]
    # the state survives a save and a load whole
    modal_dist.save_state(scene.state, tmp_path / "state")
    assert modal_dist.load_state(RUN, tmp_path / "state") == scene.state


def test_a_learner_that_wont_start_takes_the_actors_app_down(tmp_path):
    scene = Scene(tmp_path)

    def fail(spec):
        raise RuntimeError("image build failed")

    scene.backend.launch_learner = fail
    with pytest.raises(RuntimeError):
        scene.orch.launch()
    assert scene.backend.stopped_apps == ["ap-actors"]
    assert scene.backend.spawned == []


def test_a_wrong_cpu_actor_is_replaced_and_costs_its_containers_time(scene):
    t = scene.clock()
    scene.clock.advance(40)  # its spawn waited in Modal's queue, then a 3-s container
    scene.backend.end("w0002", wrong(started=t + 30, ended=t + 33))
    scene.orch.tick()
    assert scene.backend.spawned == ["w0001", "w0002", "w0003", "w0004"]
    old = scene.record("w0002")
    assert (old.outcome, old.cpu_model) == ("wrong_cpu", MILAN)
    assert old.dollars(scene.clock()) == pytest.approx(3 * old.dollars_per_s)
    slot = scene.slot("w0004")
    assert slot.index == 1 and slot.rerolls == 1 and slot.restarts == 0


def test_a_slot_takes_any_cpu_after_its_rerolls(tmp_path):
    scene = Scene(tmp_path, workers=1, rerolls=3, prefer_rerolls=0)
    scene.start()
    for n in range(3):
        scene.backend.end(scene.backend.spawned[-1], wrong())
        scene.orch.tick()
    assert scene.backend.spawned == ["w0001", "w0002", "w0003", "w0004"]
    assert scene.backend.cpu_reqs == ["avx512-vnni"] * 3 + [None]
    assert "slots taking any cpu 1" in modal_dist.format_status(scene.orch.status())
    # its actor, lost, is replaced by one that tries for the CPU again
    scene.land("w0004")
    scene.backend.end("w0004", error="crash")
    scene.orch.tick()
    assert scene.backend.cpu_reqs[-1] == "avx512-vnni"
    assert scene.state.slots[0].retired is None


def miss(scene: Scene, times: int) -> None:
    """The one slot's container lands on the wrong CPU, `times` times in a row."""
    for _ in range(times):
        scene.backend.end(scene.backend.spawned[-1], wrong())
        scene.orch.tick()


def test_a_slot_prefers_one_cpu_then_settles_for_the_required_then_for_any(tmp_path):
    scene = Scene(tmp_path, workers=1, prefer_rerolls=2, rerolls=3)
    scene.start()

    def slots() -> tuple[int, int, int]:
        status = scene.orch.status()
        return status.preferred_slots, status.required_slots, status.settled_slots

    miss(scene, 1)
    assert slots() == (1, 0, 0)
    line = modal_dist.format_status(scene.orch.status())
    assert "wrong cpu 1, slots asking for granite-rapids 1, falling back 0" in line
    miss(scene, 1)
    assert slots() == (0, 1, 0)
    miss(scene, 3)
    assert slots() == (0, 0, 1)
    assert scene.backend.cpu_reqs == [GRANITE] * 2 + [VNNI] * 3 + [None]
    changes = [line for line in scene.lines if "in a row" in line]
    assert len(changes) == 2
    assert "2 containers" in changes[0] and changes[0].endswith("taking avx512-vnni")
    assert "5 containers" in changes[1] and changes[1].endswith("taking any CPU")
    # landed, it's still counted as it was asked, though a new target clears its rerolls
    scene.land("w0006")
    scene.orch.scale(1)
    scene.orch.tick()
    assert slots() == (0, 0, 1)
    # its actor, lost, is replaced by one that holds out for the preferred CPU again
    scene.backend.end("w0006", error="crash")
    scene.orch.tick()
    assert scene.backend.cpu_reqs[-1] == GRANITE and slots() == (1, 0, 0)


def test_unlimited_rerolls_never_settle_past_the_required_cpu(tmp_path):
    scene = Scene(tmp_path, workers=1, prefer_rerolls=2, rerolls=0)
    scene.start()
    miss(scene, 40)
    assert scene.backend.cpu_reqs == [GRANITE] * 2 + [VNNI] * 39
    assert scene.orch.status().settled_slots == 0


@pytest.mark.parametrize("cpu_req", [None, "AuthenticAMD-25-17", GRANITE])
def test_a_cpu_is_preferred_only_among_those_with_avx512_vnni(tmp_path, cpu_req):
    """--cpu-req '' asks for any CPU with no rerolls, and a model for that model."""
    spec = modal_dist.RunSpec(RUN, cpu_req=cpu_req, rerolls=3)
    assert spec.prefer_cpu is not None and spec.preferred_tries() == 0
    assert [spec.cpu_tier(n)[1] for n in range(4)] == [cpu_req] * 3 + [None]
    scene = Scene(tmp_path, workers=1, cpu_req=cpu_req)
    scene.start()
    assert scene.backend.cpu_reqs == [cpu_req]
    assert scene.orch.status().prefer_cpu is None


def test_a_state_saved_before_there_was_a_preferred_cpu_loads(scene):
    data = json.loads(json.dumps(scene.state.to_dict()))
    data["spec"]["worker_mem"] = 8
    for name in ("prefer_cpu", "prefer_rerolls"):
        del data["spec"][name]
    for rec in data["calls"].values():
        del rec["cpu_tier"]
    state = modal_dist.RunState.from_dict(data)
    default = modal_dist.RunSpec(RUN)
    assert state.spec == replace(default, worker_mem=8)
    assert all(rec.cpu_tier == "" for rec in state.calls.values())


def test_a_preempted_actor_restarted_on_the_wrong_cpu_is_a_restart(scene):
    scene.land("w0001", started=scene.clock() - 5)
    rec = scene.record("w0001")
    assert rec.landed and rec.container_started == scene.clock() - 5
    scene.clock.advance(600)
    # Modal restarted the call after a preemption, and the new container was Milan
    scene.backend.end("w0001", wrong(started=scene.clock() - 2, ended=scene.clock()))
    scene.orch.tick()
    assert rec.outcome == "preempted"
    # its spend runs from its first container, not the restart's
    assert rec.dollars(scene.clock()) == pytest.approx(605 * rec.dollars_per_s)
    slot = scene.state.slots[rec.slot]
    assert (slot.rerolls, slot.restarts) == (0, 1)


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
    scene.start()
    scene.backend.end("w0001", error="crash")
    scene.orch.tick()
    scene.backend.end("w0002", error="crash")
    scene.orch.tick()
    assert scene.backend.spawned == ["w0001", "w0002"]
    assert scene.state.slots[0].retired == "2 actors lost"
    # a new target gives it another chance
    scene.orch.scale(1)
    scene.orch.tick()
    assert scene.backend.spawned == ["w0001", "w0002", "w0003"]


def test_spawning_that_fails_is_tried_again_next_tick(scene):
    scene.backend.end("w0001", error="crash")
    scene.backend.fail_spawns = 1
    scene.orch.tick()
    assert scene.backend.spawned == ["w0001", "w0002", "w0003"]
    assert scene.state.slots[0].call_id is None
    scene.orch.tick()
    assert scene.backend.spawned[-1] == "w0004"


def test_no_replacements_once_the_learner_has_ended(scene):
    scene.volumes.put_control(Control(run_id=RUN, version=7))
    scene.backend.end_learner(error="FunctionTimeoutError")
    scene.backend.end("w0001", error="crash")
    scene.orch.tick()
    assert scene.backend.spawned == ["w0001", "w0002", "w0003"]
    assert scene.state.stop_reason == "learner failed"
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


def test_scale_up_takes_fresh_ids_and_down_cancels_the_unlanded_first(scene):
    scene.land("w0001", "w0002", "w0003")
    scene.orch.scale(5)
    scene.orch.tick()
    assert scene.backend.spawned[3:] == ["w0004", "w0005"]
    scene.orch.scale(2)
    scene.orch.tick()
    cancelled = [call for call, _ in scene.backend.cancelled]
    # the two still landing go first (at once: they play nothing), then the youngest landed
    assert cancelled == [
        scene.backend.worker_ids[w] for w in ("w0005", "w0004", "w0003")
    ]
    assert [t for _, t in scene.backend.cancelled] == [True, True, False]
    assert len(scene.state.slots) == 2
    assert sorted(scene.backend.live()) == ["w0001", "w0002"]
    scene.orch.scale(3)
    scene.orch.tick()
    assert scene.backend.spawned[-1] == "w0006"  # ids are never reused


def test_budget_stops_the_run_then_cancels_what_stays(tmp_path):
    scene = Scene(tmp_path, max_dollars=1.0, stop_grace_s=60, learner_grace_s=300)
    scene.start()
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
    assert scene.state.finished is None
    scene.clock.advance(300)
    scene.orch.tick()
    assert scene.backend.cancelled[-1] == (learner_call, True)
    assert scene.state.finished is not None
    assert scene.backend.stopped_apps == ["ap-actors", "ap-learner"]
    spent = scene.state.dollars_spent(scene.clock())
    scene.clock.advance(1000)
    assert scene.state.dollars_spent(scene.clock()) == spent


def test_hours_limit_stops_the_run(tmp_path):
    scene = Scene(tmp_path, hours=0.5)
    scene.start()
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
    scene.volumes.put_control(Control(run_id=RUN, version=4))
    scene.orch.tick()
    assert scene.control().stop and scene.control().version == 4


def test_stop_now_cancels_everything_at_once(scene):
    scene.orch.request_stop("asked to stop", now=True)
    assert len(scene.backend.cancelled) == 4
    assert all(terminate for _, terminate in scene.backend.cancelled)
    assert scene.state.finished is not None
    assert scene.backend.stopped_apps == ["ap-actors", "ap-learner"]
    scene.orch.tick()
    assert len(scene.backend.spawned) == 3


def test_an_unreadable_control_waits_for_the_next_pass(scene, monkeypatch):
    """Modal can show control.json at its size before its bytes: a reader that can't parse it
    must not take the run to have none, which would write a fresh control over it."""
    scene.volumes.put_control(Control(run_id=RUN, version=12))

    def unreadable():
        raise ControlUnreadable("control.json unreadable after 3 tries")

    real = scene.volumes.get_control
    monkeypatch.setattr(scene.volumes, "get_control", unreadable)
    scene.orch.tick()
    scene.orch.request_stop("asked to stop")
    scene.orch.tick()
    monkeypatch.setattr(scene.volumes, "get_control", real)
    assert scene.control().version == 12 and not scene.control().stop
    scene.orch.tick()  # readable again: the stop goes on, the version kept
    assert scene.control().version == 12 and scene.control().stop


def test_read_control_retries_nuls_and_empties(tmp_path):
    reads = iter([b"\0" * 40, b"", Control(run_id=RUN, version=3).to_bytes()])
    sleeps: list[float] = []
    control = modal_dist.read_control(lambda: next(reads), sleep=sleeps.append)
    assert control is not None and control.version == 3 and sleeps == [1.0, 1.0]
    with pytest.raises(ControlUnreadable):
        modal_dist.read_control(lambda: b"{\0\0", sleep=sleeps.append)
    assert modal_dist.read_control(lambda: None) is None


def test_status_sums_the_live_workers_and_prices_the_run(tmp_path):
    scene = Scene(tmp_path, worker_cpus=8, worker_mem=4)
    scene.start()
    now = scene.clock()
    volumes = scene.volumes
    volumes.put_control(Control(run_id=RUN, version=5, paused=True))
    sapphire, genoa = "GenuineIntel-6-143", "AuthenticAMD-25-17"
    volumes.put_worker_status(
        heartbeat("w0001-ta-1", sapphire, now, evals=1000, games=2, samples=100)
    )
    volumes.put_worker_status(
        heartbeat(
            "w0002-ta-2", sapphire, now, evals=1500, games=3, samples=150, version=4
        )
    )
    volumes.put_worker_status(
        heartbeat("w0003-ta-3", genoa, now, evals=500, games=1, samples=50, paused=True)
    )
    # a worker that's gone (its call ended) doesn't count, however fresh its heartbeat
    volumes.put_worker_status(
        heartbeat("w0099-ta-9", genoa, now, evals=9999, games=99, samples=999)
    )
    for seq in (1, 2):
        volumes.put_shard("w0001-ta-1", seq, b"shard")
    scene.clock.advance(100)
    scene.orch.tick()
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
    assert (status.live_workers, status.landed_workers, status.reporting) == (3, 3, 3)
    # L40S + 8 cores + 64 GiB, and three actors of 16 threads on 8 cores + 4 GiB: billed 16
    learner = 0.000553 + 8 * 0.0000131 + 64 * 0.00000222
    worker = 16 * 0.0000131 + 4 * 0.00000222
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
    fleet = modal_dist.fleet_metrics(status)
    assert fleet["fleet_actors"] == 3 and fleet["fleet_samples_per_s"] == 300
    assert fleet["dollars_spent"] == pytest.approx(status.dollars_spent)


@pytest.mark.parametrize(
    ("cpus", "threads", "billed"),
    [
        (16, 32, 32),  # run arm-1709's actors, on Modal's bill
        (8, 8, 8),  # a thread a core: the request
        (16, 4, 16),  # never less than the request
        (32, 64, 48),  # Modal holds a container to 16 cores over its request
    ],
)
def test_an_actor_is_priced_by_the_cores_its_threads_use(cpus, threads, billed):
    spec = modal_dist.RunSpec(RUN, worker_cpus=cpus, worker_threads=threads)
    assert spec.worker_dollars_per_s() == pytest.approx(
        billed * modal_spec.CORE_PER_SECOND + 4 * modal_spec.GIB_PER_SECOND
    )


def test_status_without_local_state_counts_fresh_heartbeats(tmp_path):
    volumes = modal_dist.LocalVolumes(RUN, tmp_path / "w", tmp_path / "s")
    volumes.put_worker_status(heartbeat("a", "x", 1000.0, evals=10))
    volumes.put_worker_status(heartbeat("b", "x", 800.0, evals=20))
    status = modal_dist.read_status(volumes, 1010.0)
    assert (status.reporting, status.evals_per_s, status.version) == (1, 10, None)
    assert status.dollars_per_hour is None
    assert "no weights yet" in modal_dist.format_status(status)


# --- the learner's run files, followed ---


def learner_rows(volumes: Any, rows: list[dict], extra: bytes = b"") -> None:
    path = volumes.weights_dir / "run" / "metrics.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "ab") as f:
        f.write(b"".join(json.dumps(r).encode() + b"\n" for r in rows) + extra)


def test_run_files_follow_the_learner_with_the_fleets_numbers(tmp_path):
    volumes = modal_dist.LocalVolumes(RUN, tmp_path / "w", tmp_path / "s")
    spec = modal_dist.RunSpec(RUN)
    run = volumes.weights_dir / "run"
    learner_rows(volumes, [{"step": 0, "loss": 2.0}], extra=b'{"step": 1, "lo')
    (run / "config.json").write_text(json.dumps({"net": "resnet:2x32"}))
    (run / "status").write_text("epoch 1/3: training")
    local = tmp_path / "log"
    files = modal_dist.RunFiles(volumes, local)
    new = files.copy({"fleet_actors": 4.0, "loss": 99.0}, spec)
    assert new == [{"step": 0, "loss": 2.0}]
    rows = [json.loads(x) for x in (local / "metrics.jsonl").read_text().splitlines()]
    # the learner's own value wins over a fleet number of the same name
    assert rows == [{"step": 0, "loss": 2.0, "fleet_actors": 4.0}]
    config = json.loads((local / "config.json").read_text())
    assert config["net"] == "resnet:2x32" and config["distributed"]["run_id"] == RUN
    assert files.learner_status == "epoch 1/3: training"
    # the half-written row arrives whole; bytes Modal hasn't got yet read as NULs
    with open(run / "metrics.jsonl", "ab") as f:
        f.write(b'ss": 1.5}\n' + b"\0" * 30)
    (run / "status").write_text("\0" * 10)
    files.copy({"fleet_actors": 5.0}, spec)
    assert files.learner_status == "epoch 1/3: training"
    # a follower started again carries on where the last one stopped
    path = run / "metrics.jsonl"
    path.write_bytes(path.read_bytes().rstrip(b"\0") + b'{"step": 2, "loss": 1.2}\n')
    again = modal_dist.RunFiles(volumes, local)
    assert again.copy({"fleet_actors": 6.0}, spec) == [{"step": 2, "loss": 1.2}]
    rows = [json.loads(x) for x in (local / "metrics.jsonl").read_text().splitlines()]
    assert [(r["step"], r["fleet_actors"]) for r in rows] == [
        (0, 4.0),
        (1, 5.0),
        (2, 6.0),
    ]


def test_a_learner_quiet_for_many_epochs_is_flagged():
    rows = [{"step": i, "epoch_seconds": 35.0} for i in range(5)]
    assert modal_dist.stall_note(rows, 299) is None
    assert modal_dist.stall_note(rows, 1020) == "no new epoch for 17 min"
    # slow epochs take longer to count as stalled: 5 of them
    slow = [{"step": i, "epoch_seconds": 120.0} for i in range(5)]
    assert modal_dist.stall_note(slow, 500) is None
    assert modal_dist.stall_note(slow, 600) is not None
    # before any epoch, the floor alone
    assert modal_dist.stall_note([], 301) is not None


# --- checkpoints, against the learner's manifest ---


def checkpoint(
    volumes: Any, rel: str, data: bytes, listed: bytes | None = None
) -> None:
    """Writes a checkpoint to the volume and lists it in the manifest (with `listed`'s hash,
    the bytes it will have, if they haven't all arrived)."""
    path = volumes.weights_dir / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    entry = {
        "path": rel,
        "size": len(listed or data),
        "sha256": hashlib.sha256(listed or data).hexdigest(),
    }
    with open(volumes.weights_dir / "checkpoints" / "manifest.jsonl", "a") as f:
        f.write(json.dumps(entry) + "\n")


def test_sync_takes_only_checkpoints_that_match_the_manifest(tmp_path):
    volumes = modal_dist.LocalVolumes(RUN, tmp_path / "w", tmp_path / "s")
    dest, record = tmp_path / "dest", tmp_path / "state" / "sync.json"

    def sync(states: str = "none") -> list[str]:
        return modal_dist.sync_run(volumes, dest, record, states=states)

    # a checkpoint at its full size, its bytes not all there yet
    checkpoint(volumes, "checkpoints/avg8/10.eqx", b"net1\0\0\0\0", listed=b"net10net")
    checkpoint(volumes, "checkpoints/state-10.npz", b"state10")
    assert sync() == []
    assert not (dest / "avg8" / "10.eqx").exists()
    (volumes.weights_dir / "checkpoints/avg8/10.eqx").write_bytes(b"net10net")
    assert sync() == [str(dest / "avg8" / "10.eqx")]
    assert (dest / "avg8" / "10.eqx").read_bytes() == b"net10net"
    assert sync() == []  # brought once
    # states: the newest one at the end, only when asked; one pruned since is forgotten
    checkpoint(volumes, "checkpoints/state-20.npz", b"state20")
    checkpoint(volumes, "checkpoints/state-30.npz", b"state30")
    (volumes.weights_dir / "checkpoints/state-10.npz").unlink()
    assert sync("final") == [str(dest / "state-30.npz")]
    assert sync("all") == [str(dest / "state-20.npz")]
    assert not (dest / "state-10.npz").exists()


# --- sizing and autoscaling ---


def test_evals_per_sample_fits_the_measured_runs():
    # scan9x64-r1472-2048x512-e3600-3750's actors: 3,122 evaluations a sample at 2048 / 0.25:512
    assert modal_dist.evals_per_sample(2048, 0.25, 512) == pytest.approx(3122, rel=0.03)
    assert modal_dist.evals_per_sample(128, 0.25, 32) == pytest.approx(232, rel=0.03)


def test_size_run_reproduces_the_live_runs_numbers():
    spec = modal_dist.RunSpec(RUN, worker_cpus=16, worker_mem=8, rerolls=10)
    sizing = modal_dist.size_run(
        spec, 2048, 0.25, 512, 128, 4096, 7.0, train_seconds=5.0
    )
    assert sizing.positions_per_epoch == pytest.approx(74_898, rel=1e-3)
    # 32 threads on 16 cores of Genoa: 558k evaluations a second, 179 samples
    assert sizing.actors_vnni == pytest.approx(74_898 / 5 / 179, abs=2)
    assert sizing.actors_milan == pytest.approx(74_898 / 5 / (179 * 262 / 558), abs=3)
    # 10 tries at 4 in 160 land about a fifth of the slots on VNNI hosts
    assert sizing.vnni_share == pytest.approx(1 - (156 / 160) ** 10)
    share = sizing.vnni_share
    assert sizing.samples_per_s_per_actor == pytest.approx(
        179 * (share + (1 - share) * 262 / 558), rel=0.03
    )
    assert sizing.actors_vnni < sizing.actors < sizing.actors_milan
    # one thread a core: 283k, as the run's 16-thread actors did
    half = modal_dist.size_run(
        modal_dist.RunSpec(RUN, worker_threads=16, cpu_req=None),
        2048,
        0.25,
        512,
        128,
        4096,
        7.0,
        5.0,
    )
    assert half.vnni_share == pytest.approx(4 / 160)
    assert half.actors_vnni == pytest.approx(74_898 / 5 / 91, abs=2)
    line = modal_dist.format_sizing(sizing, 37)
    assert f"{sizing.actors} actors keep the learner busy" in line


class FakeFleet:
    """A learner that trains `train_s` an epoch on `positions` new ones, fed by actors of
    `rate` samples/s: an epoch's metrics as the learner logs them, with the fleet's."""

    def __init__(
        self, train_s: float = 5.0, positions: float = 75_000, rate: float = 179
    ):
        self.train_s, self.positions, self.rate = train_s, positions, rate

    def epoch(self, actors: int, paused: int = 0) -> dict:
        intake = actors * self.rate
        wait = max(0.0, self.positions / intake - self.train_s) if intake else 60.0
        return {
            "learner_wait_seconds": wait,
            "epoch_seconds": self.train_s + wait,
            "positions_taken": self.positions,
            "fleet_actors": float(actors + paused),
            "fleet_paused_actors": float(paused),
            "fleet_samples_per_s": intake,
        }


def autoscaled_state(clock: Clock, workers: int, **spec: Any) -> Any:
    state = modal_dist.RunState(
        modal_dist.RunSpec(RUN, autoscale=True, epoch_positions=75_000, **spec),
        workers,
        clock(),
    )
    state.calls["l"] = modal_dist.CallRecord("l", "learner", clock(), 0.0007)
    state.learner_call = "l"
    for i in range(workers):
        state.calls[f"c{i}"] = modal_dist.CallRecord(
            f"c{i}", "actor", clock(), 0.0002, worker_id=f"w{i}"
        )
    return state


def run_autoscale(
    state: Any, fleet: FakeFleet, minutes: int, clock: Clock
) -> list[int]:
    """Epochs every 10 s; actors land at once."""
    targets, rows = [], []
    for _ in range(minutes * 6):
        clock.advance(10)
        for rec in state.live_actors():
            rec.landed = True
        rows.append(fleet.epoch(sum(r.landed for r in state.live_actors())))
        change = modal_dist.autoscale(state, rows[-10:], clock())
        if change is not None:
            state.target_workers, state.last_scaled = change[0], clock()
            live = state.live_actors()
            for rec in live[change[0] :]:
                rec.ended = clock()
            for i in range(len(live), change[0]):
                key = f"c{len(state.calls)}"
                state.calls[key] = modal_dist.CallRecord(
                    key, "actor", clock(), 0.0002, worker_id=f"w{i}"
                )
        targets.append(state.target_workers)
    return targets


def test_autoscale_sizes_the_fleet_from_what_it_measures():
    clock = Clock()
    state = autoscaled_state(clock, 60)
    targets = run_autoscale(state, FakeFleet(), 30, clock)
    # 75k positions in 5 s at 179 samples/s an actor: 84, and 5% over
    assert targets[-1] == math.ceil(1.05 * 75_000 / 5 / 179)
    # in one step, then held
    assert len(set(targets)) == 2
    # Milan's actors make less, so more of them
    clock = Clock()
    state = autoscaled_state(clock, 60)
    targets = run_autoscale(state, FakeFleet(rate=179 * 262 / 558), 30, clock)
    assert targets[-1] == math.ceil(1.05 * 75_000 / 5 / (179 * 262 / 558))


def test_autoscale_shrinks_a_fleet_the_learner_cant_use():
    clock = Clock()
    state = autoscaled_state(clock, 200)
    targets = run_autoscale(state, FakeFleet(), 10, clock)
    assert targets[-1] == math.ceil(1.05 * 75_000 / 5 / 179)


def test_autoscale_counts_only_actors_that_are_playing():
    clock = Clock()
    state = autoscaled_state(clock, 150)
    clock.advance(300)
    # 30 paused (the learner's backlog was full) make nothing: the 90 active actors' rate is the measure
    rows = [FakeFleet().epoch(90, paused=30) for _ in range(3)]
    change = modal_dist.autoscale(state, rows, clock())
    assert change is not None and change[0] == math.ceil(1.05 * 75_000 / 5 / 179)


def test_autoscale_measures_only_current_selfplay_sims_after_switch():
    """After an in-run --sim-schedule switch doubles sims (halving samples/s per actor),
    autoscale ignores older epochs at the prior sim count and scales up after 3 epochs."""
    clock = Clock()
    state = autoscaled_state(clock, 40)
    clock.advance(300)
    old_fleet = FakeFleet(rate=400.0)
    new_fleet = FakeFleet(rate=200.0)
    rows = [{**old_fleet.epoch(40), "selfplay_sims": 2048} for _ in range(10)]
    # Only 2 epochs at 4096 so far -> wait for min_epochs=3 at the new sim count
    rows.extend([{**new_fleet.epoch(40), "selfplay_sims": 4096} for _ in range(2)])
    assert modal_dist.autoscale(state, rows, clock()) is None
    # 3rd epoch at 4096 -> scales up immediately based on 200 samples/s (not 400!)
    rows.append({**new_fleet.epoch(40), "selfplay_sims": 4096})
    change = modal_dist.autoscale(state, rows, clock())
    assert change is not None and change[0] == math.ceil(1.05 * 75_000 / 5 / 200)


def test_autoscale_holds_a_target_between_the_need_and_the_slack():
    """84 actors keep the learner busy, and the margin makes 88: anything from 84 to 110
    (88 * 1.25) is left alone, so noise doesn't thrash the fleet."""
    clock = Clock()
    for workers, moves in ((83, True), (84, False), (110, False), (111, True)):
        state = autoscaled_state(clock, workers)
        clock.advance(300)
        rows = [FakeFleet().epoch(workers) for _ in range(3)]
        change = modal_dist.autoscale(state, rows, clock())
        assert (change is not None) == moves, workers
        if moves:
            assert change is not None and change[0] == 88


def test_autoscale_resists_single_slow_epoch_and_refuses_scale_down_while_waiting():
    clock = Clock()
    state = autoscaled_state(clock, 100)
    clock.advance(300)
    # 9 normal 5s epochs + 1 slow 12s state-save epoch: median train_s stays 5s -> no scale-down
    normal = FakeFleet().epoch(100)
    slow = {**normal, "epoch_seconds": 12.0, "learner_wait_seconds": 0.0}
    rows = [normal] * 9 + [slow]
    assert modal_dist.autoscale(state, rows, clock()) is None
    # even past the downward deadband, never scale down while median wait >= 1 s
    waiting_state = autoscaled_state(clock, 150)
    clock.advance(300)
    waiting = [
        {**FakeFleet().epoch(150), "learner_wait_seconds": 2.0, "epoch_seconds": 7.0}
    ] * 5
    assert modal_dist.autoscale(waiting_state, waiting, clock()) is None


def test_scale_down_evicts_slowest_actors_first(scene):
    """On a mixed Milan + Genoa fleet, scaling down drops slower Milan actors before a faster
    younger Genoa actor."""
    # mark all 3 existing actors landed; give w0003 (the youngest) Genoa throughput
    for rec in scene.state.live_actors():
        rec.landed = True
    scene.volumes.put_worker_status(
        heartbeat("w0001-t1", "Milan", scene.clock(), samples=900.0)
    )
    scene.volumes.put_worker_status(
        heartbeat("w0002-t2", "Milan", scene.clock(), samples=850.0)
    )
    scene.volumes.put_worker_status(
        heartbeat("w0003-t3", "Genoa", scene.clock(), samples=2000.0)
    )
    scene.orch.scale(1)
    scene.orch.tick()
    remaining = [rec.worker_id for rec in scene.state.live_actors()]
    assert remaining == ["w0003"]


def test_autoscale_steps_at_most_doubling():
    clock = Clock()
    state = autoscaled_state(clock, 10)
    targets = run_autoscale(state, FakeFleet(), 30, clock)
    assert all(b <= 2 * a for a, b in itertools.pairwise(targets))
    assert targets[-1] == math.ceil(1.05 * 75_000 / 5 / 179)


def test_autoscale_keeps_to_max_workers_and_ignores_hours_budget():
    clock = Clock()
    state = autoscaled_state(clock, 24, max_workers=40)
    assert max(run_autoscale(state, FakeFleet(), 20, clock)) == 40
    # a loose --hours timeout with a small --max-dollars must not slash actors below saturation:
    # starving the GPU raises $/epoch; limit_reached enforces --max-dollars directly
    clock = Clock()
    state = autoscaled_state(clock, 12, max_workers=32, max_dollars=5.0, hours=12.0)
    targets = run_autoscale(state, FakeFleet(), 20, clock)
    assert min(targets) >= 12 and targets[-1] == 32


def test_autoscale_waits_for_actors_still_landing():
    clock = Clock()
    state = autoscaled_state(clock, 24)
    # half the fleet is still rerolling, at 10 misses of 30 s for each that lands
    for i, rec in enumerate(state.live_actors()):
        rec.landed = i < 12
    for i in range(120):
        state.calls[f"m{i}"] = modal_dist.CallRecord(
            f"m{i}", "actor", clock() - 30, 0.0002, ended=clock(), outcome="wrong_cpu"
        )
    clock.advance(200)
    rows = [FakeFleet().epoch(12) for _ in range(3)]
    assert modal_dist.autoscale(state, rows, clock()) is None
    clock.advance(400)  # past the time they take to land: they should have
    assert modal_dist.autoscale(state, rows, clock()) is not None


# --- the CLI, with the fake Modal ---


def cli_for(tmp_path: Path, scene: Scene) -> tuple[Any, list[str], list[str]]:
    out: list[str] = []
    err: list[str] = []
    cli = modal_dist.Cli(
        make_backend=lambda: scene.backend,
        state_dir=tmp_path / "state",
        clock=scene.clock,
        sleep=lambda s: scene.clock.advance(s),
        out=out.append,
        err=err.append,
    )
    modal_dist.save_state(scene.state, tmp_path / "state")
    return cli, out, err


def test_cli_set_changes_what_the_next_pass_does(scene, tmp_path):
    cli, _out, err = cli_for(tmp_path, scene)
    modal_dist.main(
        [
            "set",
            "--run-id",
            RUN,
            "--max-dollars",
            "36",
            "--workers",
            "5",
            "--worker-threads",
            "24",
        ],
        cli,
    )
    state = modal_dist.load_state(RUN, tmp_path / "state")
    assert (
        state.spec.max_dollars,
        state.target_workers,
        state.spec.worker_threads,
    ) == (36.0, 5, 24)
    assert len(scene.backend.spawned) == 3  # taken up by the next pass, not by set
    assert any("spawned from now" in line for line in err)
    modal_dist.main(["set", "--run-id", RUN, "--respawn", "--autoscale", "on"], cli)
    state = modal_dist.load_state(RUN, tmp_path / "state")
    assert state.spec.autoscale and not state.live_actors()
    # the next pass fills their slots, and the two --workers added
    with cli.run(RUN) as orch:
        orch.tick()
    assert scene.backend.live() == [f"w{n:04d}" for n in range(4, 9)]
    assert not any(slot.restarts for slot in orch.state.slots)


def test_cli_set_changes_the_preferred_cpu_of_a_live_run(tmp_path):
    scene = Scene(tmp_path, workers=1, prefer_rerolls=20, rerolls=3)
    scene.start()
    miss(scene, 10)
    cli, _out, err = cli_for(tmp_path, scene)

    def change(*flags: str) -> Any:
        modal_dist.main(["set", "--run-id", RUN, *flags], cli)
        return modal_dist.load_state(RUN, tmp_path / "state")

    state = change("--prefer-rerolls", "0")
    assert state.spec.prefer_rerolls == 0 and state.spec.rerolls == 3
    # its 10 tries for the preferred CPU aren't tries for the required one
    assert state.spec.cpu_tier(state.slots[0].rerolls) == ("required", VNNI)
    assert any("spawned from now" in line for line in err)
    state = change("--prefer-rerolls", "4", "--prefer-cpu", "AuthenticAMD-25-17")
    assert state.spec.cpu_tier(3) == ("preferred", "AuthenticAMD-25-17")
    state = change("--prefer-cpu", "")
    assert state.spec.prefer_cpu is None
    assert state.spec.cpu_tier(0) == ("required", VNNI)
    state = change("--prefer-cpu", "granite-rapids", "--cpu-req", "")
    assert state.spec.cpu_tier(0)[1] is None


def test_cli_status_only_reads(scene, tmp_path):
    cli, out, err = cli_for(tmp_path, scene)
    scene.backend.end("w0002", wrong())  # a tick would replace it

    def refuse(*args, **kwargs):
        raise AssertionError("status changed the run")

    scene.backend.spawn_actor = refuse
    scene.backend.cancel = refuse
    path = modal_dist.state_path(RUN, tmp_path / "state")
    before = path.read_bytes()
    modal_dist.main(["status", "--run-id", RUN, "--json"], cli)
    assert len(out) == 1
    status = json.loads(out[0])
    assert (status["live_workers"], status["learner"]) == (3, "running")
    assert path.read_bytes() == before and err == []


def test_cli_stop_now(scene, tmp_path):
    cli, _out, _err = cli_for(tmp_path, scene)
    modal_dist.main(["stop", "--run-id", RUN, "--now"], cli)
    state = modal_dist.load_state(RUN, tmp_path / "state")
    assert state.finished is not None and not state.live_calls()


def test_cli_watch_keeps_the_run_and_its_files_until_it_finishes(scene, tmp_path):
    cli, out, _err = cli_for(tmp_path, scene)
    scene.backend.end("w0002", wrong())
    log = tmp_path / "log"
    ticks = []

    def sleep(seconds: float) -> None:
        ticks.append(seconds)
        scene.clock.advance(seconds)
        learner_rows(scene.volumes, [{"step": len(ticks), "loss": 1.0}])
        if len(ticks) == 2:  # the learner finishes, and the actors leave as told
            (scene.volumes.weights_dir / "run" / "status").write_text("finished")
            scene.backend.end_learner()
            for worker in scene.backend.live():
                scene.backend.end(worker, {"reason": "stop"})

    cli.sleep = sleep
    with pytest.raises(SystemExit) as ended:
        modal_dist.main(
            [
                "watch",
                "--run-id",
                RUN,
                "--poll",
                "5",
                "--sync-every",
                "0",
                "--log-dir",
                str(log),
            ],
            cli,
        )
        raise SystemExit(0)
    assert ended.value.code == 0
    state = modal_dist.load_state(RUN, tmp_path / "state")
    assert "w0004" in scene.backend.spawned
    assert state.finished is not None and ticks == [5, 5]
    assert sum(RUN in line and "actors" in line for line in out) == 3
    rows = [json.loads(x) for x in (log / "metrics.jsonl").read_text().splitlines()]
    assert [r["step"] for r in rows] == [1, 2] and all(
        "fleet_actors" in r for r in rows
    )
    assert (log / "status").read_text().startswith("finished")


def test_cli_watch_fails_a_run_whose_learner_didnt_finish(scene, tmp_path):
    cli, _out, _err = cli_for(tmp_path, scene)
    (scene.volumes.weights_dir / "run").mkdir(parents=True, exist_ok=True)
    (scene.volumes.weights_dir / "run" / "status").write_text(
        "crashed (in epoch 3/9: training)"
    )
    scene.backend.end_learner(error="ExecutionError")
    with pytest.raises(SystemExit) as ended:
        modal_dist.main(
            [
                "watch",
                "--run-id",
                RUN,
                "--sync-every",
                "0",
                "--log-dir",
                str(tmp_path / "log"),
            ],
            cli,
        )
    assert ended.value.code == 1


def test_cli_watch_stops_the_run_on_a_signal(scene, tmp_path):
    cli, _out, _err = cli_for(tmp_path, scene)
    cli.sleep = lambda s: os.kill(os.getpid(), signal.SIGTERM)
    before = signal.getsignal(signal.SIGTERM)
    with pytest.raises(SystemExit) as ended:
        modal_dist.main(
            [
                "watch",
                "--run-id",
                RUN,
                "--sync-every",
                "0",
                "--stop-on-exit",
                "--log-dir",
                str(tmp_path / "log"),
            ],
            cli,
        )
    assert ended.value.code == 1
    state = modal_dist.load_state(RUN, tmp_path / "state")
    assert state.finished is not None and not state.live_calls()
    assert all(terminate for _, terminate in scene.backend.cancelled)
    assert (tmp_path / "log" / "status").read_text().startswith("cancelled")
    assert signal.getsignal(signal.SIGTERM) == before


def test_cli_watch_stops_apps_on_sighup_with_closed_stderr(scene, tmp_path):
    """When `tmux kill-session` cancels a run, it closes the pty (making stderr raise EIO)
    and sends SIGHUP: teardown must still cancel every call and stop both Modal apps."""
    import errno

    cli, _out, _err = cli_for(tmp_path, scene)

    def broken_err(_line: str) -> None:
        raise OSError(errno.EIO, "Input/output error")

    def hangup(_s: float) -> None:
        cli.err = broken_err
        os.kill(os.getpid(), signal.SIGHUP)

    cli.sleep = hangup
    before = signal.getsignal(signal.SIGHUP)
    with pytest.raises(SystemExit) as ended:
        modal_dist.main(
            [
                "watch",
                "--run-id",
                RUN,
                "--sync-every",
                "0",
                "--stop-on-exit",
                "--log-dir",
                str(tmp_path / "log"),
            ],
            cli,
        )
    assert ended.value.code == 1
    state = modal_dist.load_state(RUN, tmp_path / "state")
    assert state.finished is not None and not state.live_calls()
    assert set(scene.backend.stopped_apps) == {
        state.actors_app_id,
        state.learner_app_id,
    }
    assert signal.getsignal(signal.SIGHUP) == before


def test_cli_watch_ends_a_finished_run_even_if_sync_fails(scene, tmp_path):
    cli, _out, err = cli_for(tmp_path, scene)

    def broken_sync(*args, **kwargs):
        raise ConnectionError("Modal away")

    cli._sync = broken_sync
    scene.orch.request_stop("asked to stop", now=True)
    modal_dist.save_state(scene.state, tmp_path / "state")
    with pytest.raises(SystemExit):
        modal_dist.main(["watch", "--run-id", RUN, "--sync-every", "60"], cli)
    assert any("sync failed" in line for line in err)


def donnager_checkout(tmp_path: Path) -> tuple[Path, str]:
    """A git checkout with a Makefile committed, and an uncommitted edit."""
    repo = tmp_path / "donnager"
    repo.mkdir()
    (repo / "Makefile").write_text("selfplay:\n")
    git = ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t"]
    subprocess.run([*git, "init", "-q"], check=True)
    subprocess.run([*git, "add", "."], check=True)
    subprocess.run([*git, "commit", "-qm", "x"], check=True)
    (repo / "Makefile").write_text("edited\n")
    (repo / "target").mkdir()
    sha = subprocess.run(
        [*git, "rev-parse", "HEAD"], check=True, capture_output=True, text=True
    ).stdout.strip()
    return repo, sha


def test_donnager_source_is_the_commit_alone(tmp_path):
    repo, sha = donnager_checkout(tmp_path)
    assert modal_dist.resolve_donnager_commit(repo, "HEAD") == sha
    source = modal_dist.donnager_source(repo, sha, tmp_path / "sources")
    assert source == tmp_path / "sources" / sha
    assert (source / "Makefile").read_text() == "selfplay:\n"
    assert not (source / "target").exists()


def up_args(tmp_path: Path, *more: str) -> Any:
    repo, _ = donnager_checkout(tmp_path)
    engine = tmp_path / "engine-set.npz"
    engine.write_bytes(b"positions")
    return modal_dist.parser().parse_args(
        [
            "up",
            "--run-id",
            RUN,
            "--donnager-dir",
            str(repo),
            "--engine-set",
            str(engine),
            *more,
        ]
    )


def test_cli_up_parses_the_spec(tmp_path):
    args = up_args(
        tmp_path,
        "--gpu",
        "H100",
        "--worker-cpus",
        "4",
        "--cpu-req",
        "",
        "--max-dollars",
        "25",
    )
    args.commit = "abc123"
    spec = modal_dist.spec_from_args(args, ["--epochs", "3"])
    assert (spec.gpu, spec.worker_cpus, spec.cpu_req, spec.max_dollars) == (
        "H100",
        4.0,
        None,
        25.0,
    )
    assert spec.worker_mem == 4 and spec.preferred_tries() == 0
    assert len(spec.donnager_commit) == 40
    assert spec.threads() == 8  # two a core
    argv = modal_dist.learner_argv(spec)
    assert argv[:2] == ["--run-id", RUN]
    assert (
        argv[argv.index("--engine-set") + 1]
        == f"/vol/weights/{RUN}/inputs/engine-set.npz"
    )
    assert argv[argv.index("--log-dir") + 1] == f"/vol/weights/{RUN}/run"
    assert argv[argv.index("--compile-cache") + 1] == "/vol/cache/jax"
    # no compiled programs kept for a CPU learner: Modal's hosts differ
    assert "--compile-cache" not in modal_dist.learner_argv(replace(spec, gpu="CPU"))
    for flag in ("--run-id", "--engine-set", "--branch-from", "--log-dir"):
        with pytest.raises(SystemExit, match="before --"):
            modal_dist.spec_from_args(args, [flag, "x"])
    args.gpu = "TPU"
    with pytest.raises(SystemExit):
        modal_dist.spec_from_args(args, [])


def test_cli_up_takes_a_preferred_cpu_and_the_actors_memory(tmp_path):
    args = up_args(tmp_path)
    spec = modal_dist.spec_from_args(args, [])
    assert (spec.cpu_req, spec.prefer_cpu) == (VNNI, "granite-rapids")
    assert spec.preferred_tries() == spec.prefer_rerolls > 0
    more = ["--prefer-cpu", GRANITE, "--prefer-rerolls", "7", "--worker-mem", "8"]
    args = modal_dist.parser().parse_args(
        ["up", "--run-id", RUN, *more, "--donnager-dir", args.donnager_dir]
    )
    args.engine_set = str(tmp_path / "engine-set.npz")
    spec = modal_dist.spec_from_args(args, [])
    assert (spec.prefer_cpu, spec.preferred_tries(), spec.worker_mem) == (GRANITE, 7, 8)
    args.prefer_cpu = ""
    assert modal_dist.spec_from_args(args, []).preferred_tries() == 0


def test_cli_up_wants_an_engine_set_unless_validation_is_off(tmp_path):
    args = up_args(tmp_path)
    args.engine_set = str(tmp_path / "missing.npz")
    with pytest.raises(SystemExit, match="engine-labelled set"):
        modal_dist.spec_from_args(args, [])
    spec = modal_dist.spec_from_args(args, ["--validate-every", "0"])
    assert spec.engine_set is None
    assert "--engine-set" not in modal_dist.learner_argv(spec)


def test_cli_up_plan_prints_the_sizing_and_launches_nothing(tmp_path):
    scene = Scene(tmp_path)
    cli, out, _err = cli_for(tmp_path, scene)
    args = up_args(tmp_path)
    argv = [
        "up",
        "--run-id",
        "planned",
        "--donnager-dir",
        args.donnager_dir,
        "--engine-set",
        args.engine_set,
        "--plan",
        "--train-seconds",
        "5",
        "--workers",
        "37",
        "--",
        "--epochs",
        "3",
        "--sims",
        "2048",
        "--playout-cap",
        "0.25:512",
        "--train-steps",
        "128",
        "--passes-per-position",
        "7",
    ]
    modal_dist.main(argv, cli)
    assert len(out) == 1 and "actors keep the learner busy" in out[0], out
    assert "With 37:" in out[0]
    assert not modal_dist.state_path("planned", tmp_path / "state").exists()


def test_cli_up_launches_and_frees_the_run_id_if_launch_fails(tmp_path, monkeypatch):
    monkeypatch.setattr(modal_dist, "resolve_commit", lambda commit: "f" * 40)
    args = up_args(tmp_path)
    scene = Scene(tmp_path)
    cli = modal_dist.Cli(
        make_backend=lambda: scene.backend,
        state_dir=tmp_path / "state",
        clock=scene.clock,
        out=lambda line: None,
        err=lambda line: None,
    )
    argv = [
        "up",
        "--run-id",
        RUN,
        "--workers",
        "2",
        "--donnager-dir",
        args.donnager_dir,
        "--engine-set",
        args.engine_set,
    ]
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
    assert state.spec.commit == "f" * 40
    assert state.spec.learner_args[:2] == ["--net", "resnet:2x32"]
    # its inputs are on the weights volume, and no actor runs before the first weights
    assert scene.volumes.read_weights_file("inputs/engine-set.npz") == b"positions"
    assert scene.backend.spawned == []
    with pytest.raises(SystemExit):
        modal_dist.main(argv + learner, cli)


def test_a_branched_run_puts_its_state_on_the_weights_volume_once(tmp_path):
    state_file = tmp_path / "state-3530.npz"
    state_file.write_bytes(b"a saved state")
    scene = Scene(
        tmp_path, branch_from=str(state_file), learner_args=["--net", "resnet:2x32"]
    )
    learned: list[list[str]] = []
    scene.backend.launch_learner = lambda spec: (
        learned.append(modal_dist.learner_argv(spec)) or ("ap-learner", "fc-learner")
    )
    scene.orch.launch()
    assert scene.volumes.read_weights_file("parent/state-3530.npz") == b"a saved state"
    argv = learned[0]
    assert (
        argv[argv.index("--branch-from") + 1]
        == f"/vol/weights/{RUN}/parent/state-3530.npz"
    )

    def refuse(relpath, path):
        raise AssertionError(f"{relpath} put again")

    scene.volumes.upload_weights_file = refuse
    scene.orch.launch()
    assert any("already" in line for line in scene.lines)


def test_openings_file_uploads_to_inputs_and_rewrites_learner_argv(tmp_path):
    openings = tmp_path / "lopsided.npz"
    openings.write_bytes(b"npz-openings")
    args = up_args(tmp_path)
    spec = modal_dist.spec_from_args(
        args,
        [
            "--net",
            "resnet:2x32",
            "--s8r12-starts",
            "0.7",
            "--openings-file",
            str(openings),
        ],
    )
    assert spec.openings_file == str(openings.resolve())
    assert "--openings-file" not in spec.learner_args
    argv = modal_dist.learner_argv(spec)
    assert argv[argv.index("--openings-file") + 1] == "inputs/lopsided.npz"
    scene = Scene(
        tmp_path,
        openings_file=spec.openings_file,
        learner_args=spec.learner_args,
    )
    scene.orch.launch()
    assert scene.volumes.read_weights_file("inputs/lopsided.npz") == b"npz-openings"


def test_rerolls_zero_keeps_rerolling_forever(tmp_path):
    scene = Scene(tmp_path, workers=1, rerolls=0, prefer_rerolls=0)
    scene.start()
    for _ in range(15):
        scene.backend.end(scene.backend.spawned[-1], wrong())
        scene.orch.tick()
    assert len(scene.backend.cpu_reqs) == 16
    assert all(req == "avx512-vnni" for req in scene.backend.cpu_reqs)
    status = scene.orch.status()
    assert status.settled_slots == 0 and status.wrong_cpu == 15
    assert modal_dist.vnni_share(scene.state.spec) == 1.0


def test_cli_set_writes_cumulative_hot_override_and_scales_pcr(scene, tmp_path):
    from core.distributed.contract import SearchConfig

    scene.volumes.put_control(
        Control(
            run_id=RUN,
            version=1,
            weights_path="weights/v000001-native.npz",
            search=SearchConfig(sims=128, pcr_prob=0.25, pcr_fast_sims=32),
        )
    )
    cli, _out, err = cli_for(tmp_path, scene)
    modal_dist.main(
        [
            "set",
            "--run-id",
            RUN,
            "--lr",
            "5e-4",
            "--weight-decay",
            "0.25",
            "--average-epochs",
            "8",
            "--sims",
            "256",
            "--micro-solve-empties",
            "11",
            "--rerolls",
            "0",
            "--max-workers",
            "16",
        ],
        cli,
    )
    ov = scene.volumes.get_override()
    assert ov is not None and ov.rev == 1
    assert (ov.lr, ov.weight_decay, ov.average_epochs) == (5e-4, 0.25, 8.0)
    assert (ov.sims, ov.pcr_prob, ov.pcr_fast_sims, ov.micro_solve_empties) == (
        256,
        0.25,
        64,
        11,
    )
    state = modal_dist.load_state(RUN, tmp_path / "state")
    assert state.spec.rerolls == 0 and state.spec.max_workers == 16
    assert any("live override rev 1 written" in line for line in err)

    # Second set merges cumulatively without losing rev 1 fields, and --save-state bumps save_state_seq.
    modal_dist.main(
        [
            "set",
            "--run-id",
            RUN,
            "--playout-cap",
            "off",
            "--move-temperature",
            "off",
            "--save-state",
            "--save-state-every",
            "25",
        ],
        cli,
    )
    ov2 = scene.volumes.get_override()
    assert ov2 is not None and ov2.rev == 2
    assert (
        ov2.lr,
        ov2.sims,
        ov2.pcr_prob,
        ov2.pcr_fast_sims,
        ov2.move_temperature,
        ov2.save_state_seq,
        ov2.save_state_every,
    ) == (
        5e-4,
        256,
        1.0,
        0,
        "",
        1,
        25,
    )
    line = modal_dist.format_status(
        modal_dist.read_status(scene.volumes, 1000.0, state)
    )
    assert "128/32s ov2" in line
