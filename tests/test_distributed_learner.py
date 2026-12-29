"""The distributed learner, offline: its ratio controller, replay buffer splices, shard ingestion,
and whole runs on a tiny Othello net against a fake actor writing shards to local directories."""

import hashlib
import json
import os
import threading
from dataclasses import replace
from functools import partial
from typing import Any, cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from example_modules import load_example

from core.distributed import learner as learner_module
from core.distributed.contract import (
    SAMPLE_DTYPE,
    Control,
    ControlUnreadable,
    ShardMeta,
    encode_shard,
    unpack_samples,
)
from core.distributed.learner import (
    Learner,
    LearnerSettings,
    ReplaySplicer,
    ShardIngestor,
    StagedShard,
    _EpochData,
    experience_template,
    learner_trainer,
    saved_state_epochs,
)
from core.distributed.ratio import RatioController
from core.distributed.transport import LocalDirTransport
from core.memory.replay_memory import EpisodeReplayBuffer
from core.training.loss_fns import az_default_loss_fn
from core.training.train import (
    SavedState,
    TrainLoopOutput,
    injected_hyperparams,
    with_hyperparams,
)

game, train = load_example("othello", "game", "train")

TINY_NET = (
    "resnet:2x16,pool_every=1,heads=pooled,pool_channels=8,layout=pre,block=convnext,"
    "expand=2,scan=rays,value_head=wdl,score_head=margin"
)
_SHIFTS = np.arange(64, dtype=np.uint64)


def pack(bits: np.ndarray) -> np.ndarray:
    return (bits.astype(np.uint64) << _SHIFTS).sum(axis=1, dtype=np.uint64)


def make_samples(
    rng: np.random.Generator, n: int, version: int, first: int = 0
) -> np.ndarray:
    """`n` plausible self-play samples played by weights `version`, their `root_q`s
    `first`, `first + 1`, ... (scaled into [-1, 1]) to tell them apart."""
    occupied = rng.random((n, 64)) < 0.5
    mine = occupied & (rng.random((n, 64)) < 0.5)
    legal = ~occupied & (rng.random((n, 64)) < 0.4)
    no_move = np.asarray(~legal.any(axis=1))
    s = np.zeros(n, SAMPLE_DTYPE)
    s["me_bits"] = pack(mine)
    s["opp_bits"] = pack(occupied & ~mine)
    s["legal_squares"] = pack(legal)
    s["legal_pass"] = no_move.astype(np.uint8)
    mask = np.concatenate([legal, no_move[:, None]], axis=1)
    s["visits"] = rng.integers(1, 40, (n, 65)) * mask
    s["root_q"] = (first + np.arange(n)) / 1e6
    s["weight_version"] = version
    s["game_id"] = np.arange(n) // 30
    outcome = rng.choice([-1, 0, 1], n)
    s["outcome"] = outcome
    s["margin"] = outcome * 2 * rng.integers(1, 20, n)
    s["cur_player"] = rng.integers(0, 2, n)
    s["ply"] = rng.integers(0, 60, n)
    return s


def shard_bytes(
    worker: str, seq: int, samples: np.ndarray, num_solves: int = 0
) -> bytes:
    meta = ShardMeta(
        worker_id=worker,
        seq=seq,
        num_samples=len(samples),
        num_games=1,
        num_moves=len(samples),
        num_evals=0,
        elapsed_s=0.1,
        num_solves=num_solves,
        created_at=float(seq),
    )
    return encode_shard(meta, samples)


# the ratio controller


def test_ratio_waits_for_actors_then_steps():
    ratio = RatioController(
        passes_per_position=8.0, train_batch=64, max_backlog_positions=100
    )
    assert ratio.allowed_steps() == 0
    # 2 steps of 64 at 8 passes need 16 positions
    assert ratio.positions_needed(2) == 16
    ratio.ingested(15)
    assert ratio.allowed_steps() == 1
    assert ratio.positions_needed(2) == 1
    ratio.ingested(1)
    assert ratio.allowed_steps() == 2
    ratio.trained(2)
    assert ratio.allowed_steps() == 0
    assert ratio.passes_per_position_run == pytest.approx(8.0)
    # an overshoot comes off the next steps' need
    ratio.ingested(20)
    assert ratio.positions_needed(2) == 0
    assert ratio.allowed_steps() == 2


def test_ratio_holds_non_integer_passes():
    ratio = RatioController(
        passes_per_position=7.2, train_batch=4096, max_backlog_positions=0
    )
    for _ in range(1000):
        ratio.ingested(ratio.positions_needed(256))
        assert ratio.allowed_steps() >= 256
        ratio.trained(256)
    assert ratio.passes_per_position_run == pytest.approx(7.2, rel=1e-6)


def test_backlog_pauses_with_hysteresis():
    ratio = RatioController(
        passes_per_position=8.0, train_batch=64, max_backlog_positions=1000
    )
    assert not ratio.update_pause(1000)
    assert ratio.update_pause(1001)
    # stays paused until under half
    assert ratio.update_pause(600)
    assert ratio.update_pause(500)
    assert not ratio.update_pause(499)
    assert not ratio.update_pause(900)

    # None disables actor pausing altogether
    no_pause = RatioController(passes_per_position=8.0, train_batch=64)
    assert not no_pause.update_pause(10**9)


def test_ratio_caps_banked_credit_when_actors_outrun_learner():
    # 1 epoch = 2 steps * 64 / 8 = 16 positions; cap surplus credit at 1 epoch
    ratio = RatioController(
        passes_per_position=8.0, train_batch=64, max_credit_positions=16.0
    )
    ratio.ingested(1000)
    ratio.trained(2)
    # Surplus credit capped at 16, so only 1 more epoch can run before pacing resumes
    assert ratio.credit_positions == pytest.approx(16.0)
    assert ratio.positions_needed(2) == 0
    ratio.trained(2)
    assert ratio.credit_positions == pytest.approx(0.0)
    assert ratio.positions_needed(2) == 16
    assert ratio.passes_per_position_run == pytest.approx(256 / 1000)


def test_ratio_counters_restore():
    ratio = RatioController(
        passes_per_position=8.0, train_batch=64, max_backlog_positions=10
    )
    ratio.ingested(123)
    ratio.trained(7)
    again = RatioController(
        passes_per_position=8.0, train_batch=64, max_backlog_positions=10
    )
    again.restore(ratio.counters())
    assert (again.positions_ingested, again.train_steps) == (123, 7)


# the replay buffer splice


@pytest.mark.parametrize("score", [True, False])
def test_splice_wraps_pads_and_never_recompiles(score):
    rng = np.random.default_rng(0)
    capacity, chunk = 10, 4
    buffer = EpisodeReplayBuffer(capacity)
    state = buffer.init(1, experience_template(score))
    splicer = ReplaySplicer(capacity, chunk)
    # the ring as it should be: each batch's newest `capacity` rows go in from `next_idx` on
    ring = np.zeros(capacity, np.float32)
    next_idx = written = first = 0
    places = np.zeros(0, int)
    for n in (3, 9, 1, 25, 6):
        unpacked = unpack_samples(make_samples(rng, n, 1, first))
        state = splicer.add_batch(state, unpacked)
        first += n
        kept = unpacked.search_value[-capacity:]
        places = (next_idx + np.arange(len(kept))) % capacity
        ring[places] = kept
        next_idx = (next_idx + len(kept)) % capacity
        written += len(kept)
        filled = min(written, capacity)
        assert int(state.next_idx[0]) == next_idx
        assert int(state.episode_start_idx[0]) == next_idx
        assert np.asarray(state.populated[0]).sum() == filled
        assert np.asarray(state.has_reward[0]).all()
        np.testing.assert_array_equal(np.asarray(state.buffer.search_value[0]), ring)
        if written < capacity:
            # the padded chunk's rows went nowhere
            assert not np.asarray(state.populated[0, written:]).any()
    assert splicer.traces == 1
    # the last batch's 6 rows, every field
    if score:
        assert state.buffer.score is not None
        np.testing.assert_array_equal(
            np.asarray(state.buffer.score[0, places]), unpacked.score
        )
        assert np.isfinite(np.asarray(state.buffer.score[0])).all()
    else:
        assert state.buffer.score is None
    for name in ("observation_nn", "policy_mask", "policy_weights", "reward"):
        np.testing.assert_array_equal(
            np.asarray(getattr(state.buffer, name)[0, places]), getattr(unpacked, name)
        )
    np.testing.assert_array_equal(
        np.asarray(state.buffer.cur_player_id[0, places]), unpacked.cur_player_id
    )
    assert buffer.sample_mask(state).sum() == capacity


# shard ingestion


def test_ingestor_stages_new_shards_oldest_first(tmp_path):
    transport = LocalDirTransport("run", tmp_path / "w", tmp_path / "s")
    rng = np.random.default_rng(1)
    ingestor = ShardIngestor(transport, threading.Lock())
    transport.put_shard("b", 2, shard_bytes("b", 2, make_samples(rng, 5, 1)))
    transport.put_shard("a", 3, shard_bytes("a", 3, make_samples(rng, 7, 1)))
    assert ingestor.poll() == 12
    assert ingestor.poll() == 0
    assert ingestor.staged_positions == 12
    taken = ingestor.take(1)
    assert [s.relpath for s in taken] == ["shards/b/000002.tzs.zst"]
    assert (taken[0].games, taken[0].moves) == (1, 5)
    assert ingestor.staged_positions == 7


class TornShards(LocalDirTransport):
    """Serves some shards as a Modal volume can, to a reader outside their writer's container:
    `served[relpath]` is what each read gets until that list runs out (b"" for nothing yet,
    zeros at the shard's full size, its header then zeros), then the real bytes."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.served: dict[str, list[bytes]] = {}
        self.reads: dict[str, int] = {}

    def get_shard(self, relpath):
        self.reads[relpath] = self.reads.get(relpath, 0) + 1
        queued = self.served.get(relpath)
        if queued:
            return queued.pop(0)
        return super().get_shard(relpath)


def test_a_shard_read_before_its_bytes_arrive_is_read_again_not_deleted(tmp_path):
    transport = TornShards("run", tmp_path / "w", tmp_path / "s")
    now = [0.0]
    ingestor = ShardIngestor(
        transport, threading.Lock(), bad_after_s=120.0, clock=lambda: now[0]
    )
    rng = np.random.default_rng(2)
    real = shard_bytes("w", 1, make_samples(rng, 9, 1))
    relpath = transport.put_shard("w", 1, real)
    header = 8 + int.from_bytes(real[4:8], "little")
    transport.served[relpath] = [
        b"",
        bytes(len(real)),
        real[:header] + bytes(len(real) - header),
    ]
    for _ in range(3):
        assert ingestor.poll() == 0
        now[0] += 30.0
    assert relpath in ingestor.failing and relpath not in ingestor.seen
    # 90 s after it was first listed, its bytes are there
    assert ingestor.poll() == 9
    assert ingestor.take_all()[0].relpath == relpath
    assert transport.reads[relpath] == 4
    assert ingestor.take_bad() == []
    assert (ingestor.dropped_shards, ingestor.dropped_positions) == (0, 0)
    assert relpath in transport.list_shards() and not ingestor.failing
    # taken in once
    assert ingestor.poll() == 0 and transport.reads[relpath] == 4


def test_a_shard_unreadable_past_the_limit_is_dropped_and_counted(tmp_path):
    transport = TornShards("run", tmp_path / "w", tmp_path / "s")
    now = [0.0]
    ingestor = ShardIngestor(
        transport, threading.Lock(), bad_after_s=120.0, clock=lambda: now[0]
    )
    rng = np.random.default_rng(3)
    real = shard_bytes("w", 1, make_samples(rng, 11, 1))
    header = 8 + int.from_bytes(real[4:8], "little")
    # its header readable, its samples never: 11 positions lost
    torn = transport.put_shard("w", 1, real)
    transport.served[torn] = [real[:header] + bytes(len(real) - header)] * 100
    # nothing readable at all
    zeros = transport.put_shard("w", 2, real)
    transport.served[zeros] = [bytes(len(real))] * 100
    assert ingestor.poll() == 0
    now[0] = 119.0
    assert ingestor.poll() == 0
    assert ingestor.take_bad() == [] and ingestor.dropped_shards == 0
    now[0] = 120.0
    assert ingestor.poll() == 0
    assert sorted(ingestor.take_bad()) == [torn, zeros]
    assert (ingestor.dropped_shards, ingestor.dropped_positions) == (2, 11)
    # given up on: not read again
    reads = dict(transport.reads)
    assert ingestor.poll() == 0 and transport.reads == reads


def test_get_control_reads_a_torn_control_json_again(tmp_path):
    sleeps: list[float] = []
    reloads = 0
    transport = LocalDirTransport(
        "run", tmp_path / "w", tmp_path / "s", sleep=sleeps.append
    )
    real = Control(run_id="run", version=7)
    path = transport.weights_dir / "control.json"

    def reload_weights() -> None:
        nonlocal reloads
        reloads += 1

    transport.reload_weights = reload_weights  # type: ignore[method-assign]
    assert transport.get_control() is None and reloads == 0

    # the bytes arrive after the first read, once the volume reloads
    path.write_bytes(bytes(len(real.to_bytes())))

    def arrive_on_reload() -> None:
        nonlocal reloads
        reloads += 1
        transport.put_control(real)

    transport.reload_weights = arrive_on_reload  # type: ignore[method-assign]
    control = transport.get_control()
    assert control is not None and control.version == 7
    assert sleeps == [1.0] and reloads == 1

    # never: 3 reads 1 s apart (2 reloads), then ControlUnreadable, not "no control"
    sleeps.clear()
    reloads = 0
    transport.reload_weights = reload_weights  # type: ignore[method-assign]
    for torn in (b"", b"\0" * 40, b'{"run_id": "ru'):
        path.write_bytes(torn)
        with pytest.raises(ControlUnreadable):
            transport.get_control()
    assert sleeps == [1.0, 1.0] * 3 and reloads == 6


def test_run_dir_monitor_commits_weights_volume(tmp_path):
    from core.distributed.learner import _CommittingMonitor
    from core.monitoring.run_dir import RunDirMonitor

    now = [100.0]
    commits: list[str] = []
    run_dir = tmp_path / "run"
    inner = RunDirMonitor(run_dir)
    mon = _CommittingMonitor(
        inner,
        threading.Lock(),
        lambda: commits.append(
            (run_dir / "status").read_text()
            if (run_dir / "status").exists()
            else "init"
        ),
        activity_interval_s=15.0,
        clock=lambda: now[0],
    )
    mon.start(config={"a": 1})
    assert len(commits) == 1
    # blocking startup / wait phases commit immediately, even right after start
    mon.activity("compiling train_epoch")
    assert commits[-1] == "compiling train_epoch"
    mon.activity("epoch 0: waiting for 65536 positions")
    assert commits[-1] == "epoch 0: waiting for 65536 positions"
    before = len(commits)
    # repeated wait countdown within 15s does not spam commits
    now[0] += 2.0
    mon.activity("epoch 0: waiting for 50000 positions")
    assert len(commits) == before
    # after 15s, waiting count commits again
    now[0] += 14.0
    mon.activity("epoch 0: waiting for 10000 positions")
    assert len(commits) == before + 1 and "10000" in commits[-1]
    # steady-state log commits immediately, and fast training/validation right after don't spam
    mon.log(0, {"loss": 1.2})
    after_log = len(commits)
    now[0] += 1.0
    mon.activity("epoch 1: training")
    now[0] += 4.0
    mon.activity("epoch 1: validation")
    assert len(commits) == after_log
    # finish always commits
    mon.finish("finished")
    assert len(commits) == after_log + 1 and commits[-1] == "finished"


# whole runs


class FakeMonitor:
    def __init__(self):
        self.run_id: str | None = None
        self.logged: list[tuple[int, dict]] = []
        self.statuses: list[str] = []
        self.configs: list[dict] = []

    def start(self, config=None, total=None):
        self.configs.append(config or {})
        self.run_id = self.run_id or "fake-run"

    def log(self, step, data):
        self.logged.append((step, dict(data)))

    def finish(self, status="finished"):
        self.statuses.append(status)

    def activity(self, text):
        pass

    def metrics(self) -> dict[int, dict]:
        out: dict[int, dict] = {}
        for step, data in self.logged:
            out.setdefault(step, {}).update(data)
        return out


class FakeValidator:
    def __init__(self):
        self.calls = 0

    def __call__(self, params):
        self.calls += 1
        weights, _ = params
        norm = sum(jnp.sum(jnp.square(x)) for x in jax.tree.leaves(weights))
        return {"engine_value_mse": norm / (norm + 1.0)}

    def get_config(self):
        return {"name": "fake"}


class FakeActor(threading.Thread):
    """Writes a shard of 10-40 positions every few milliseconds, stamped with the version
    `control.json` names, once there is one."""

    def __init__(self, transport, worker="w0", seed=0):
        super().__init__(daemon=True)
        self.transport, self.worker = transport, worker
        self.rng = np.random.default_rng(seed)
        self.done = threading.Event()
        self.seq = 0

    def run(self):
        while not self.done.wait(0.01):
            control = self.transport.get_control()
            if control is None or control.version < 1:
                continue
            self.seq += 1
            n = int(self.rng.integers(10, 41))
            data = shard_bytes(
                self.worker, self.seq, make_samples(self.rng, n, control.version)
            )
            self.transport.put_shard(self.worker, self.seq, data)


def make_learner(
    transport,
    num_epochs,
    monitor,
    validator,
    lr=1e-3,
    buffer_positions=256,
    branch_from=None,
    **trainer_kwargs,
):
    network, network_state = game.make_network(TINY_NET)
    trainer = learner_trainer(
        network,
        network_state,
        partial(az_default_loss_fn),
        game.make_optimizer(lr),
        train_batch_size=32,
        train_steps_per_epoch=2,
        buffer_positions=buffer_positions,
        score_targets=True,
        data_transform_fns=game.SYMMETRY_TRANSFORM_FNS,
        validators=[validator],
        ckpt_dir=str(transport.weights_local_path("checkpoints")),
        monitor=cast(Any, monitor),
        average_epochs=2.0,
        average_warmup=1.0,
        average_norm_batches=2,
        **trainer_kwargs,
    )
    exports: list[int] = []

    def export(network, nn_state, observations):
        assert observations.ndim == 4 and observations.shape[1:] == (8, 8, 2)
        exports.append(len(observations))
        return b"fake-weights"

    learner = Learner(
        trainer,
        transport,
        export,
        LearnerSettings(
            num_epochs=num_epochs,
            # 2 steps x 32 samples at 4 passes: 16 new positions an epoch
            passes_per_position=4.0,
            ingest_poll_seconds=0.02,
            publish_early_epochs=2,
            publish_every_epochs=2,
            calibration_positions=64,
            save_state_every=2,
            idle_timeout_s=120.0,
            splice_chunk=64,
        ),
        branch_from=branch_from,
    )
    return learner, exports


def test_learner_trains_publishes_saves_prunes_and_resumes(tmp_path):
    transport = LocalDirTransport("run", tmp_path / "weights", tmp_path / "shards")
    monitor, validator = FakeMonitor(), FakeValidator()
    learner, exports = make_learner(transport, 4, monitor, validator)
    actor = FakeActor(transport)
    actor.start()
    try:
        learner.run()
    finally:
        actor.done.set()
        actor.join()

    # weights: v1 at the start (the initial net, calibrated on nothing), then after epochs 1
    # and 2 (the early schedule) and 4 (every 2)
    assert learner.version == 4
    assert exports[0] == 0 and exports[1:] == [64, 64, 64]
    weights = sorted(p.name for p in (transport.weights_dir / "weights").iterdir())
    assert weights == [f"v{v:06d}-native.npz" for v in (1, 2, 3, 4)]
    assert transport.get_weights("weights/v000003-native.npz") == b"fake-weights"
    control = transport.get_control()
    assert control is not None
    assert (control.version, control.stop, control.weights_path) == (
        4,
        True,
        "weights/v000004-native.npz",
    )

    # the ratio: 8 epochs' samples over 4 passes, always draining all arrived shards
    # so passes_per_position_run stays at or below target and actors never pause
    ratio = learner.ratio
    assert ratio.train_steps == 8
    assert ratio.positions_ingested >= 64
    assert ratio.passes_per_position_run <= 4.0
    assert not ratio.paused

    # metrics, every epoch
    metrics = monitor.metrics()
    assert sorted(metrics) == [0, 1, 2, 3]
    for m in metrics.values():
        for k in (
            "loss",
            "policy_kl",
            "value_loss",
            "passes_per_position_run",
            "weights_lag",
            "weights_lag_max",
            "ingest_pos_per_s",
            "train_steps_per_s",
            "backlog_positions",
            "active_version",
            "paused",
            "engine_value_mse",
            "moves",
            "episodes",
            "buffer_samples",
            "buffer_distinct_fraction",
        ):
            assert k in m, k
        assert m["weights_lag"] >= 0 and m["weights_lag_max"] >= m["weights_lag"]
        assert (m["dropped_shards"], m["dropped_positions"]) == (0, 0)
    assert [metrics[e]["active_version"] for e in range(4)] == [2, 3, 3, 4]
    assert validator.calls == 4
    assert monitor.statuses == ["finished"]

    # checkpoints, a saved state, and every shard it covers gone
    ckpt = transport.weights_local_path("checkpoints")
    assert sorted(p.name for p in (ckpt / "avg2").iterdir()) == [
        f"{e}.eqx" for e in range(4)
    ]
    assert saved_state_epochs(ckpt) == [2, 4]
    with SavedState(str(ckpt / "state-4.npz")) as saved:
        meta = json.loads(str(saved["meta"]))
    assert meta["version"] == 4
    assert meta["ratio"] == ratio.counters()
    spliced = set(meta["covered"])
    assert spliced and not spliced & set(transport.list_shards())
    assert learner.splicer.traces == 1

    # a shard a dead learner's state covered but it didn't get to delete goes on resuming
    stale = meta["covered"][0]
    transport.put_shard("w0", int(stale.split("/")[-1].split(".")[0]), b"stale")
    assert stale in transport.list_shards()

    resumed_monitor = FakeMonitor()
    resumed, exports = make_learner(transport, 6, resumed_monitor, FakeValidator())
    actor = FakeActor(transport, seed=1)
    actor.seq = 10_000
    actor.start()
    try:
        resumed.run()
    finally:
        actor.done.set()
        actor.join()
    assert stale not in transport.list_shards()
    # it carried on: epochs 4 and 5, its first weights v5 from the saved average
    assert sorted(resumed_monitor.metrics()) == [4, 5]
    assert resumed_monitor.run_id == "fake-run"
    assert resumed.epoch == 6
    assert resumed.ratio.train_steps == 12
    assert resumed.version == 6
    assert saved_state_epochs(ckpt) == [4, 6]

    # every file written under checkpoints/ is in the manifest, once, as it is on disk
    manifest = [
        json.loads(line) for line in (ckpt / "manifest.jsonl").read_text().splitlines()
    ]
    listed = [entry["path"] for entry in manifest]
    assert len(listed) == len(set(listed))
    on_disk = {
        str(f.relative_to(transport.weights_dir))
        for f in ckpt.rglob("*")
        if f.is_file() and f.name != "manifest.jsonl"
    }
    # state-2.npz listed, then let go
    assert set(listed) == on_disk | {"checkpoints/state-2.npz"}
    for entry in manifest:
        path = transport.weights_dir / entry["path"]
        if path.exists():
            data = path.read_bytes()
            assert entry["size"] == len(data)
            assert entry["sha256"] == hashlib.sha256(data).hexdigest()


def test_a_state_saves_in_the_background_loads_back_equal_and_resumes(
    tmp_path, monkeypatch
):
    transport = LocalDirTransport("run", tmp_path / "weights", tmp_path / "shards")
    learner, _ = make_learner(transport, 10, FakeMonitor(), FakeValidator())
    learner.start()
    rng = np.random.default_rng(6)
    for seq in (1, 2):
        transport.put_shard("w", seq, shard_bytes("w", seq, make_samples(rng, 40, 1)))
    learner.ingestor.poll()
    learner.fill(2, _EpochData())
    learner.train_epoch()
    learner.epoch += 1
    snapshot = jax.tree.map(
        np.array,
        (
            learner.train_state,
            learner.average,
            learner.long_average,
            learner.buffer_state,
        ),
    )
    covered = list(learner.uncovered)

    # the write waits until let go: training goes on meanwhile
    go, writing = threading.Event(), threading.Event()
    write = learner_module.write_state_arrays

    def held_write(path, arrays):
        writing.set()
        assert go.wait(10)
        write(path, arrays)

    monkeypatch.setattr(learner_module, "write_state_arrays", held_write)
    path = learner.save_state()
    assert writing.wait(10)
    assert not os.path.exists(path) and learner.uncovered == []
    # the arrays saved are copies: the buffer they came from is donated by the next splice
    transport.put_shard("w", 3, shard_bytes("w", 3, make_samples(rng, 40, 2)))
    learner.ingestor.poll()
    learner.fill(2, _EpochData())
    learner.train_epoch()
    assert set(covered) <= set(transport.list_shards())
    go.set()
    assert learner.wait_for_save() == path
    assert os.path.exists(path)
    assert not set(covered) & set(transport.list_shards())
    entry = json.loads(
        (transport.weights_local_path("checkpoints") / "manifest.jsonl")
        .read_text()
        .splitlines()[-1]
    )
    assert entry["path"] == "checkpoints/state-1.npz"

    resumed, _ = make_learner(transport, 10, FakeMonitor(), FakeValidator())
    resumed.start()
    assert resumed.epoch == 1
    loaded = (
        resumed.train_state,
        resumed.average,
        resumed.long_average,
        resumed.buffer_state,
    )
    for saved, back in zip(
        jax.tree.leaves(snapshot), jax.tree.leaves(loaded), strict=True
    ):
        np.testing.assert_array_equal(saved, np.asarray(back))


def test_intake_counts_the_shards_games_moves_and_solves(tmp_path):
    transport = LocalDirTransport("run", tmp_path / "weights", tmp_path / "shards")
    learner, _ = make_learner(
        transport,
        1,
        FakeMonitor(),
        FakeValidator(),
        episode_metrics_fn=game.episode_metrics,
    )
    learner.start()
    rng = np.random.default_rng(7)
    # 60 samples: games 0 and 1 (30 each), and 45: games 0 and 1 (30 and 15)
    for seq, (n, solves) in enumerate([(60, 5), (45, 7)], 1):
        transport.put_shard(
            "w", seq, shard_bytes("w", seq, make_samples(rng, n, 1), solves)
        )
    learner.ingestor.poll()
    data = _EpochData()
    before = jnp.copy(learner.buffer_state.next_idx)
    learner.fill(2, data)
    metrics = learner.intake_metrics(data, before)
    assert (metrics["moves"], metrics["episodes"]) == (105, 2)
    assert data.episode_games == 4 and 0 <= metrics["episode_draw"] <= 1
    # solves are counted only when actors solve
    assert "solve_positions" not in metrics
    learner.search = replace(learner.search, solve_empties=18)
    assert learner.intake_metrics(data, before)["solve_positions"] == 12


def test_lag_counts_versions_behind_the_published_one(tmp_path):
    transport = LocalDirTransport("run", tmp_path / "weights", tmp_path / "shards")
    learner, _ = make_learner(transport, 1, FakeMonitor(), FakeValidator())
    learner.start()
    learner.version = 5
    rng = np.random.default_rng(3)
    shards = [
        StagedShard(f"shards/w/{v}", "w", 0.0, unpack_samples(make_samples(rng, 4, v)))
        for v in (2, 5)
    ]
    data = _EpochData()
    learner.splice(shards, data)
    assert data.positions == 8
    assert data.lag_sum / data.positions == pytest.approx(1.5)
    assert data.lag_max == 3
    assert learner.ratio.positions_ingested == 8


def test_fill_drains_all_staged_shards_without_pausing(tmp_path):
    transport = LocalDirTransport("run", tmp_path / "weights", tmp_path / "shards")
    learner, _ = make_learner(transport, 1, FakeMonitor(), FakeValidator())
    learner.start()
    rng = np.random.default_rng(5)
    # Stage far more positions than 1 epoch needs (16): fill must take all of them
    transport.put_shard("w", 1, shard_bytes("w", 1, make_samples(rng, 40, 1)))
    transport.put_shard("w", 2, shard_bytes("w", 2, make_samples(rng, 50, 1)))
    learner.ingestor.poll()
    assert learner.ingestor.staged_positions == 90
    data = _EpochData()
    assert learner.fill(2, data)
    assert data.positions == 90
    assert learner.ingestor.staged_positions == 0
    assert learner.ratio.positions_ingested == 90
    assert not learner.ratio.paused


def test_backlog_pauses_actors_through_control(tmp_path):
    transport = LocalDirTransport("run", tmp_path / "weights", tmp_path / "shards")
    learner, _ = make_learner(transport, 1, FakeMonitor(), FakeValidator())
    learner.ratio.max_backlog_positions = 20
    learner.start()
    rng = np.random.default_rng(4)
    transport.put_shard("w", 1, shard_bytes("w", 1, make_samples(rng, 25, 1)))
    learner.ingestor.poll()
    learner._update_pause()
    control = transport.get_control()
    assert control is not None and control.paused
    learner.ingestor.take(15)
    learner._update_pause()
    control = transport.get_control()
    assert control is not None and not control.paused


# branching from a synchronous run's state


def perturbed(tree, rng):
    """`tree` with noise on its float arrays, so that nothing in it is its initial value."""

    def noise(x):
        x = np.asarray(x)
        if not np.issubdtype(x.dtype, np.floating):
            return jnp.asarray(x)
        return jnp.asarray(x + rng.normal(size=x.shape).astype(x.dtype))

    return jax.tree.map(noise, tree)


def save_train_py_state(directory, epoch=37, averaged=5):
    """A state train.py saved: a tiny net's run with 3 environments of 8 positions (one held
    out), its weights, optimizer, both averages and buffer all random, at `epoch`. Returns its
    path and what it holds."""
    parser = train.make_parser()
    args = parser.parse_args(
        [
            *("--net", TINY_NET, "--envs", "3", "--buffer", "8", "--sims", "4"),
            *("--solve-empties", "off", "--holdout-envs", "1", "--lr", "3e-4"),
            *("--ckpt-dir", str(directory)),
        ]
    )
    train.check_args(parser, args)
    network, network_state = game.make_network(args.net)
    trainer = train.make_trainer(
        args, network, network_state, train.make_evaluator(args, network), []
    )
    rng = np.random.default_rng(0)
    collection = trainer.init_collection_state(jax.random.PRNGKey(1))
    buffer = collection.buffer_state
    shape = buffer.populated.shape
    populated = rng.random(shape) < 0.8
    fields = {
        name: jnp.asarray(rng.random(x.shape) < 0.5)
        if x.dtype == jnp.bool_
        else jnp.asarray(rng.integers(0, 2, x.shape), x.dtype)
        if jnp.issubdtype(x.dtype, jnp.integer)
        else jnp.asarray(rng.normal(size=x.shape), x.dtype)
        for name, x in vars(buffer.buffer).items()
    }
    buffer = EpisodeReplayBuffer(8).init(3, experience_template(True))
    buffer = replace(
        buffer,
        buffer=type(buffer.buffer)(**fields),
        populated=jnp.asarray(populated),
        # a fifth of the positions are of games in progress
        has_reward=jnp.asarray(~(populated & (rng.random(shape) < 0.2))),
        next_idx=jnp.asarray(rng.integers(0, 8, 3), jnp.int32),
    )
    train_state = trainer.init_train_state()
    train_state = replace(
        train_state,
        params=perturbed(train_state.params, rng),
        nn_state=perturbed(train_state.nn_state, rng),
        # the moments, not the hyperparameters
        opt_state=with_hyperparams(
            perturbed(train_state.opt_state, rng),
            injected_hyperparams(train_state.opt_state),
        ),
    )
    state = TrainLoopOutput(
        collection_state=replace(collection, buffer_state=buffer),
        train_state=train_state,
        average=perturbed(train_state.params, rng),
        long_average=perturbed(train_state.params, rng),
        key=jax.random.PRNGKey(2),
        averaged=averaged,
        cur_epoch=epoch,
    )
    return trainer.save_state(state), state


def test_a_learner_branched_from_a_train_py_state_holds_what_the_state_does(tmp_path):
    path, saved = save_train_py_state(tmp_path / "sync")
    transport = LocalDirTransport("run", tmp_path / "weights", tmp_path / "shards")
    learner, _ = make_learner(
        transport,
        40,
        FakeMonitor(),
        FakeValidator(),
        lr=1e-4,
        buffer_positions=32,
        branch_from=str(tmp_path / "sync"),
        long_average_epochs=8.0,
    )

    learner.start()

    def same(a, b):
        return all(
            np.array_equal(np.asarray(x), np.asarray(y))
            for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b), strict=True)
        )

    assert learner.epoch == 37 and learner.averaged == 5
    assert same(learner.train_state.params, saved.train_state.params)
    assert same(learner.train_state.nn_state, saved.train_state.nn_state)
    assert same(learner.average, saved.average)
    assert same(learner.long_average, saved.long_average)
    # the optimizer's state, its learning rate the learner's (train.py's was 3e-4)
    opt_state = learner.train_state.opt_state
    assert float(injected_hyperparams(opt_state)["learning_rate"]) == pytest.approx(
        1e-4
    )
    assert same(
        with_hyperparams(opt_state, {"learning_rate": 3e-4}),
        saved.train_state.opt_state,
    )
    # every finished position of every environment, the held out one's too, and nothing else
    # (32 places for at most 24): by age, as `EpisodeReplayBuffer.merged` orders them
    buffer = saved.collection_state.buffer_state
    finished = np.asarray(buffer.populated & buffer.has_reward)
    expected = EpisodeReplayBuffer(32).merged(jax.tree.map(np.asarray, buffer))
    assert same(learner.buffer_state, expected)
    count = int(finished.sum())
    assert learner.buffered == count
    np.testing.assert_array_equal(
        np.sort(np.asarray(learner.buffer_state.buffer.search_value[0, :count])),
        np.sort(np.asarray(buffer.buffer.search_value)[finished]),
    )
    parent = learner.get_config()["parent"]
    assert parent["path"] == path and parent["epoch"] == 37 and parent["branch"]


def test_a_branched_learner_trains_on_and_resumes_its_own_state(tmp_path):
    _, saved = save_train_py_state(tmp_path / "sync")
    transport = LocalDirTransport("run", tmp_path / "weights", tmp_path / "shards")
    monitor = FakeMonitor()
    learner, exports = make_learner(
        transport,
        39,
        monitor,
        FakeValidator(),
        buffer_positions=64,
        branch_from=str(tmp_path / "sync"),
    )
    actor = FakeActor(transport)
    actor.start()
    try:
        learner.run()
    finally:
        actor.done.set()
        actor.join()
    # its metrics go on at the state's epoch; its first weights are calibrated on the buffer
    assert sorted(monitor.metrics()) == [37, 38]
    assert exports[0] == 64
    assert monitor.configs[0]["parent"]["epoch"] == 37
    # 2 epochs' 16 new positions each, at least, besides the branched ones
    assert learner.ratio.train_steps == 4 and learner.ratio.positions_ingested >= 32
    ckpt = transport.weights_local_path("checkpoints")
    assert saved_state_epochs(ckpt) == [38, 39]

    # a learner started again with the same arguments resumes its own state, not the branch
    resumed_monitor = FakeMonitor()
    resumed, _ = make_learner(
        transport,
        40,
        resumed_monitor,
        FakeValidator(),
        buffer_positions=64,
        branch_from=str(tmp_path / "sync"),
    )
    actor = FakeActor(transport, seed=1)
    actor.seq = 10_000
    actor.start()
    try:
        resumed.run()
    finally:
        actor.done.set()
        actor.join()
    assert sorted(resumed_monitor.metrics()) == [39]
    assert resumed.ratio.train_steps == 6
    assert resumed_monitor.configs[0]["parent"]["epoch"] == 37
    assert not np.array_equal(
        np.asarray(jax.tree.leaves(resumed.train_state.params)[0]),
        np.asarray(jax.tree.leaves(saved.train_state.params)[0]),
    )

    # a new learner can branch directly from the first learner's saved state (format 1)
    # without double-averaging weights, keeping the replay buffer and parent chain
    child_transport = LocalDirTransport(
        "child", tmp_path / "child_w", tmp_path / "child_s"
    )
    child_monitor = FakeMonitor()
    child, _ = make_learner(
        child_transport,
        40,
        child_monitor,
        FakeValidator(),
        buffer_positions=64,
        branch_from=str(ckpt / "state-39.npz"),
    )
    child.start()
    assert (child.epoch, child.averaged) == (39, learner.averaged)
    assert child.buffered == 64
    assert np.array_equal(
        np.asarray(jax.tree.leaves(child.average)[0]),
        np.asarray(jax.tree.leaves(learner.average)[0]),
        equal_nan=True,
    )
    parent = child.get_config()["parent"]
    assert parent["epoch"] == 39 and parent["parent"]["epoch"] == 37


def test_learner_advances_search_schedule_and_restores_on_resume(tmp_path):
    """Scheduled search switches update control.json on epoch boundaries (even when
    publish_every_epochs > 1), log selfplay_sims per epoch, and restore on resume."""
    from core.distributed.contract import SearchConfig

    transport = LocalDirTransport("sched", tmp_path / "weights", tmp_path / "shards")
    base = SearchConfig(sims=128, pcr_prob=0.25, pcr_fast_sims=32)
    s2 = SearchConfig(sims=256, pcr_prob=0.25, pcr_fast_sims=64)
    s3 = SearchConfig(sims=512, pcr_prob=0.25, pcr_fast_sims=128)
    schedule = [(2, s2), (4, s3)]

    def build(num_epochs: int, monitor: FakeMonitor) -> Learner:
        learner, _ = make_learner(transport, num_epochs, monitor, FakeValidator())
        learner.settings = replace(
            learner.settings, publish_early_epochs=0, publish_every_epochs=10
        )
        learner._base_search = base
        learner.search = base
        learner._search_schedule = tuple(schedule)
        return learner

    # First run: epochs 0, 1 (128), 2 (256), stopping after epoch 2 (epoch=3)
    m1 = FakeMonitor()
    learner1 = build(3, m1)
    actor = FakeActor(transport, seed=0)
    actor.start()
    try:
        learner1.run()
    finally:
        actor.done.set()
        actor.join()

    by_epoch = m1.metrics()
    assert by_epoch[0]["selfplay_sims"] == 128
    assert by_epoch[1]["selfplay_sims"] == 128
    assert by_epoch[2]["selfplay_sims"] == 256
    ctrl = transport.get_control()
    assert ctrl is not None and ctrl.search == s2 and ctrl.version >= 2

    # Resumed run: epochs 3 (256), 4 (512) -> restores s2 on start, switches to s3 at epoch 4
    m2 = FakeMonitor()
    learner2 = build(5, m2)
    actor = FakeActor(transport, seed=1)
    actor.seq = 5000
    actor.start()
    try:
        learner2.run()
    finally:
        actor.done.set()
        actor.join()

    by_epoch2 = m2.metrics()
    assert by_epoch2[3]["selfplay_sims"] == 256
    assert by_epoch2[4]["selfplay_sims"] == 512
    assert by_epoch2[4]["selfplay_pcr_fast_sims"] == 128
    ctrl2 = transport.get_control()
    assert ctrl2 is not None and ctrl2.search == s3


def test_learner_applies_live_hot_config_override_without_recompile(tmp_path):
    """Writing `override.json` on `shards_vol` hot-updates optimizer lr/weight_decay in place
    (zero XLA recompile), average_epochs, passes_per_position, num_epochs, and actor search
    config (publishing control.json immediately) — and persists across resume."""
    import equinox as eqx
    import optax

    from core.distributed.contract import SearchConfig, merge_override
    from core.training.train import injected_hyperparams

    transport = LocalDirTransport("hot", tmp_path / "weights", tmp_path / "shards")
    monitor = FakeMonitor()
    learner, _ = make_learner(transport, 3, monitor, FakeValidator())
    # Give trainer an optax.inject_hyperparams optimizer (like train.py's make_optimizer).
    learner.trainer.optimizer = optax.inject_hyperparams(optax.adamw)(
        learning_rate=1e-3, weight_decay=0.5
    )
    init_opt = learner.trainer.optimizer.init(
        eqx.filter(learner.trainer.nn, eqx.is_inexact_array)
    )
    learner.trainer.hyperparams = injected_hyperparams(init_opt)
    learner.settings = replace(
        learner.settings,
        publish_early_epochs=0,
        publish_every_epochs=10,
        ingest_poll_seconds=0.05,
    )
    learner._base_search = SearchConfig(sims=128, pcr_prob=0.25, pcr_fast_sims=32)
    learner.search = learner._base_search

    compiled_seen: list[object] = []
    orig_log = learner.trainer.log_metrics

    def on_log(metrics, epoch):
        orig_log(metrics, epoch)
        compiled_seen.append(learner._compiled_train_epoch)
        if epoch == 0:
            # Hot-drop LR/WD, widen average_epochs, bump sims -> 256/64 + micro_solve=11,
            # and extend num_epochs from 3 -> 4 mid-run.
            ov = merge_override(
                None,
                lr=5e-4,
                weight_decay=0.25,
                average_epochs=8.0,
                passes_per_position=8.0,
                num_epochs=4,
                save_state_every=50,
                save_state_seq=1,
                sims=256,
                micro_solve_empties=11,
            )
            transport.put_override(ov)
            learner._poll_override()

    learner.trainer.log_metrics = on_log  # type: ignore[method-assign]
    actor = FakeActor(transport, seed=0)
    actor.start()
    try:
        learner.run()
    finally:
        actor.done.set()
        actor.join()

    by_epoch = monitor.metrics()
    assert sorted(by_epoch) == [0, 1, 2, 3]
    assert by_epoch[0]["lr"] == pytest.approx(1e-3)
    assert by_epoch[0]["weight_decay"] == pytest.approx(0.5)
    assert by_epoch[0]["selfplay_sims"] == 128
    assert by_epoch[0]["override_rev"] == 0
    # Applied cleanly before epoch 1 with the exact same compiled train_epoch object.
    assert by_epoch[1]["lr"] == pytest.approx(5e-4)
    assert by_epoch[1]["weight_decay"] == pytest.approx(0.25)
    assert by_epoch[1]["average_epochs"] == pytest.approx(8.0)
    assert by_epoch[1]["selfplay_sims"] == 256
    assert by_epoch[1]["selfplay_pcr_fast_sims"] == 64
    assert by_epoch[1]["override_rev"] == 1
    assert len({id(c) for c in compiled_seen}) == 1
    ctrl = transport.get_control()
    assert ctrl is not None
    assert (
        ctrl.search.sims,
        ctrl.search.pcr_fast_sims,
        ctrl.search.micro_solve_empties,
    ) == (
        256,
        64,
        11,
    )
    # On-demand remote save_state_seq=1 saved and kept state-2.npz (after epoch 1).
    assert (tmp_path / "weights" / "hot" / "checkpoints" / "state-2.npz").is_file()
    assert 2 in learner.settings.save_state_at
    assert learner.settings.save_state_every == 50


def test_a_resumed_learner_keeps_its_live_override(tmp_path):
    """A learner restarted with its launch settings (as Modal restarts a preempted one) goes on
    with the live override its saved state had applied, not with those settings; a search
    schedule's later step stays, and so do states kept on request."""
    import equinox as eqx
    import optax

    from core.distributed.contract import merge_override
    from core.training.train import injected_hyperparams

    transport = LocalDirTransport("hot", tmp_path / "weights", tmp_path / "shards")

    def launch():
        learner, _ = make_learner(transport, 3, FakeMonitor(), FakeValidator())
        trainer = learner.trainer
        trainer.optimizer = optax.inject_hyperparams(optax.adamw)(
            learning_rate=1e-3, weight_decay=0.5
        )
        trainer.hyperparams = injected_hyperparams(
            trainer.optimizer.init(eqx.filter(trainer.nn, eqx.is_inexact_array))
        )
        learner.start()
        return learner

    def settings(learner):
        hyperparams = injected_hyperparams(learner.train_state.opt_state)
        return {
            "lr": float(hyperparams["learning_rate"]),
            "weight_decay": float(hyperparams["weight_decay"]),
            "average_epochs": learner.trainer.average_epochs,
            "long_average_epochs": learner.trainer.long_average_epochs,
            "passes_per_position": learner.settings.passes_per_position,
            "num_epochs": learner.settings.num_epochs,
            "save_state_every": learner.settings.save_state_every,
            "sims": learner.search.sims,
            "rev": learner._applied_override_rev,
        }

    learner = launch()
    override = merge_override(
        None,
        lr=5e-4,
        weight_decay=0.25,
        average_epochs=8.0,
        long_average_epochs=16.0,
        passes_per_position=8.0,
        num_epochs=9,
        save_state_every=50,
        save_state_seq=1,
        sims=256,
    )
    transport.put_override(override)
    learner._poll_override()
    learner.apply_pending_override()
    applied = settings(learner)
    assert applied["lr"] == pytest.approx(5e-4) and applied["num_epochs"] == 9
    # a --sim-schedule step after the override, and the state it asked for
    learner.search = replace(learner.search, sims=512)
    learner.epoch = 2
    learner.settings = replace(learner.settings, save_state_at=frozenset({2}))
    learner.save_state()
    learner.wait_for_save()

    resumed = launch()
    assert settings(resumed) == {**applied, "sims": 512}
    assert resumed.long_average is not None
    assert 2 in resumed.settings.save_state_at
    assert not resumed._save_state_requested

    # a state saved by the resumed learner carries the override on, and a newer one is taken up
    resumed.epoch = 4
    resumed.save_state()
    resumed.wait_for_save()
    transport.put_override(merge_override(override, lr=1e-4))
    again = settings(launch())
    assert again["lr"] == pytest.approx(1e-4)
    assert (again["num_epochs"], again["rev"]) == (9, 2)
