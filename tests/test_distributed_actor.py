"""The CPU self-play actor: donnager's C ABI as ctypes declares it, the mock engine's games, and
`ActorWorker`'s whole lifecycle over local directories (waiting for weights, shards and
heartbeats, hot reloads, a corrupted file, pause, stop, signals), with nothing on Modal."""

import ctypes
import io
import os
import signal
import threading
import time
from pathlib import Path

import numpy as np
import pytest
from example_modules import load_example

from core.distributed import (
    SAMPLE_DTYPE,
    Control,
    LocalDirTransport,
    SearchConfig,
    decode_shard,
    unpack_samples,
)
from core.distributed.actor import (
    ActorSettings,
    ActorWorker,
    CSelfplayConfig,
    CSelfplaySample,
    CSelfplayStats,
    MockSelfplayEngine,
    Openings,
    c_config,
    parse_fpu,
)

(modal_actor,) = load_example("othello", "modal_actor")

RUN = "actor-test"


# --- the C ABI ---


def test_c_sample_matches_sample_dtype():
    assert ctypes.sizeof(CSelfplaySample) == SAMPLE_DTYPE.itemsize == 304
    names = [field[0] for field in CSelfplaySample._fields_]
    assert tuple(names) == SAMPLE_DTYPE.names
    offsets = {str(name): f[1] for name, f in (SAMPLE_DTYPE.fields or {}).items()}
    for name in names:
        assert getattr(CSelfplaySample, name).offset == offsets[name], name


def test_c_config_and_stats_layout():
    # CONTRACT.md §4 under the x86-64 SysV ABI
    assert ctypes.sizeof(CSelfplayConfig) == 168
    assert CSelfplayConfig.seed.offset == 56
    assert CSelfplayConfig.xot_me.offset == 64
    assert CSelfplayConfig.num_xot.offset == 88
    assert CSelfplayConfig.solve_empties.offset == 92
    assert CSelfplayConfig.solve_stop_high.offset == 96
    assert CSelfplayConfig.solve_stop_low.offset == 100
    assert CSelfplayConfig.solve_balance_parity.offset == 104
    assert CSelfplayConfig.solve_past_labels.offset == 108
    assert CSelfplayConfig.solve_exact.offset == 112
    assert CSelfplayConfig.move_temperature_early.offset == 120
    assert CSelfplayConfig.has_move_temperature.offset == 136
    assert CSelfplayConfig.forced_playouts_k.offset == 140
    assert CSelfplayConfig.policy_target.offset == 144
    assert CSelfplayConfig.search_value.offset == 152
    assert CSelfplayConfig.margin_tau.offset == 156
    assert CSelfplayConfig.s8r12_starts.offset == 160
    assert CSelfplayConfig.micro_solve_empties.offset == 164
    assert ctypes.sizeof(CSelfplayStats) == 48
    assert CSelfplayStats.solves.offset == 32
    assert CSelfplayStats.active_weight_version.offset == 40


def test_c_sample_round_trips_through_numpy():
    """A struct written through ctypes reads back field for field as SAMPLE_DTYPE."""
    out = np.zeros(2, dtype=SAMPLE_DTYPE)
    ptr = out.ctypes.data_as(ctypes.POINTER(CSelfplaySample))
    ptr[1].me_bits = 0x0000000810000000
    ptr[1].visits[64] = 7
    ptr[1].root_q = -0.5
    ptr[1].weight_version = 3
    ptr[1].margin = -12
    ptr[1].ply = 59
    assert out[1]["me_bits"] == 0x0000000810000000
    assert out[1]["visits"][64] == 7
    assert out[1]["root_q"] == -0.5
    assert out[1]["weight_version"] == 3
    assert out[1]["margin"] == -12
    assert out[1]["ply"] == 59
    assert out[0]["me_bits"] == 0


@pytest.mark.parametrize(
    "text, parsed",
    [("-1", (-1.0, False)), ("parent", (0.0, True)), ("parent-0.2", (0.2, True))],
)
def test_parse_fpu(text, parsed):
    assert parse_fpu(text) == parsed


def test_c_config_from_search():
    openings = Openings(
        np.array([1, 2], dtype=np.uint64),
        np.array([4, 8], dtype=np.uint64),
        np.array([8, 8], dtype=np.uint8),
    )
    search = SearchConfig(
        sims=200,
        fpu="parent-0.2",
        root_fpu="-1",
        c_init=1.5,
        solve_empties=18,
        solve_stop_high=12,
        solve_stop_low=6,
        solve_balance_parity=False,
        solve_past_labels="exact",
        solve_exact=True,
        micro_solve_empties=11,
    )
    cfg = c_config(search, seed=-1, openings=openings)
    assert (cfg.sims, cfg.pcr_prob, cfg.pcr_fast_sims) == (200, 1.0, 0)
    assert cfg.c_init == pytest.approx(1.5)
    assert cfg.fpu_value == pytest.approx(0.2) and cfg.fpu_relative == 1
    assert cfg.root_fpu_value == -1.0 and cfg.root_fpu_relative == 0
    assert cfg.has_root_fpu == 1
    assert cfg.seed == 2**64 - 1
    assert cfg.num_xot == 2
    assert (cfg.xot_me[1], cfg.xot_opp[1], cfg.xot_ply[0]) == (2, 8, 8)
    assert (
        cfg.solve_empties,
        cfg.solve_stop_high,
        cfg.solve_stop_low,
        cfg.solve_balance_parity,
        cfg.solve_past_labels,
        cfg.solve_exact,
        cfg.micro_solve_empties,
    ) == (18, 12, 6, 0, 1, 1, 11)
    default_cfg = c_config(SearchConfig(), 0, None)
    assert default_cfg.has_root_fpu == 0
    assert default_cfg.solve_empties == 0
    assert default_cfg.micro_solve_empties == 0
    assert default_cfg.has_move_temperature == 0
    assert (default_cfg.forced_playouts_k, default_cfg.policy_target) == (0.0, 0)
    assert (default_cfg.search_value, default_cfg.margin_tau) == (0, 8.0)
    for bad in (-1, 13):
        with pytest.raises(ValueError, match="micro_solve_empties"):
            c_config(SearchConfig(micro_solve_empties=bad), 0, None)


def test_c_config_carries_the_exploration_settings():
    search = SearchConfig(
        move_temperature="0.75:0.15:8:8",
        forced_playouts=2.0,
        policy_target="pruned-visits",
        search_value="margin",
        margin_tau=6.0,
    )
    cfg = c_config(search, 0, None)
    assert cfg.has_move_temperature == 1
    assert (
        cfg.move_temperature_early,
        cfg.move_temperature_late,
        cfg.move_temperature_halflife,
        cfg.move_temperature_start,
    ) == pytest.approx((0.75, 0.15, 8.0, 8))
    assert (cfg.forced_playouts_k, cfg.policy_target) == (2.0, 1)
    assert (cfg.search_value, cfg.margin_tau) == (1, pytest.approx(6.0))
    with pytest.raises(ValueError):
        c_config(SearchConfig(policy_target="completed-q"), 0, None)
    with pytest.raises(ValueError):
        c_config(SearchConfig(move_temperature="0.1:0.5:8"), 0, None)
    with pytest.raises(ValueError):
        c_config(SearchConfig(search_value="score"), 0, None)
    with pytest.raises(ValueError):
        c_config(SearchConfig(margin_tau=0.0), 0, None)
    with pytest.raises(ValueError):
        c_config(SearchConfig(margin_tau=float("nan")), 0, None)


# --- the mock engine ---


class Clock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


def npz_bytes(**arrays) -> bytes:
    buf = io.BytesIO()
    np.savez(buf, **(arrays or {"w": np.arange(4)}))
    return buf.getvalue()


def test_mock_engine_plays_valid_games_while_running(tmp_path):
    clock = Clock()
    engine = MockSelfplayEngine(games_per_s=10, moves_per_game=6, clock=clock)
    good = tmp_path / "w.npz"
    good.write_bytes(npz_bytes())
    bad = tmp_path / "bad.npz"
    bad.write_bytes(b"not an npz")
    assert engine.load_weights(good, 1) is None
    assert engine.load_weights(bad, 2) is not None
    assert engine.stats().active_weight_version == 1

    engine.start(4)
    clock.now += 1.0
    samples = engine.drain_samples(1000)
    assert len(samples) == 10 * 6
    assert (samples["weight_version"] == 1).all()
    assert (samples["me_bits"] & samples["opp_bits"] == 0).all()
    assert (
        samples["legal_squares"] & (samples["me_bits"] | samples["opp_bits"]) == 0
    ).all()
    unpacked = unpack_samples(samples)
    np.testing.assert_allclose(unpacked.policy_weights.sum(axis=1), 1.0, rtol=1e-5)
    # one result a game, Black's side the same from every ply
    for game in np.unique(samples["game_id"]):
        rows = unpacked.score[samples["game_id"] == game]
        assert (rows == rows[0]).all()

    # paused or stopped, it finishes nothing new
    engine.pause()
    clock.now += 5.0
    assert len(engine.drain_samples(1000)) == 0
    engine.resume()
    clock.now += 0.5
    assert engine.load_weights(good, 2) is None
    clock.now += 0.5
    later = engine.drain_samples(1000)
    assert len(later) == 10 * 6
    assert set(later["weight_version"]) == {1, 2}
    engine.stop()
    clock.now += 5.0
    assert len(engine.drain_samples(1000)) == 0
    assert engine.stats().games == 20

    # draining takes at most what's asked, oldest first
    engine2 = MockSelfplayEngine(games_per_s=10, moves_per_game=6, clock=clock)
    engine2.load_weights(good, 1)
    engine2.start(1)
    clock.now += 1.0
    first = engine2.drain_samples(7)
    rest = engine2.drain_samples(1000)
    assert len(first) == 7 and len(rest) == 53
    assert first["game_id"][0] == 0 and rest["game_id"][-1] == 9


# --- the worker over local directories ---


def wait_until(predicate, timeout: float = 15.0, what: str = "condition"):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        value = predicate()
        if value:
            return value
        time.sleep(0.01)
    raise AssertionError(f"timed out waiting for {what}")


def shards(transport: LocalDirTransport):
    return [
        decode_shard(transport.get_shard(rel) or b"") for rel in transport.list_shards()
    ]


def publish(transport: LocalDirTransport, version: int, data: bytes, **control) -> None:
    rel = transport.put_weights(version, data)
    transport.put_control(
        Control(run_id=RUN, version=version, weights_path=rel, **control)
    )


class Harness:
    """A worker on its own thread, its engine (a fast mock) kept for checking."""

    def __init__(self, tmp_path: Path, **settings):
        self.transport = LocalDirTransport(
            RUN, tmp_path / "weights", tmp_path / "shards"
        )
        self.tmp = tmp_path / "local"
        self.engines: list[MockSelfplayEngine] = []
        self.searches: list[SearchConfig] = []
        self.lines: list[str] = []
        defaults = {
            "worker_id": "w0",
            "threads": 3,
            "poll_seconds": 0.03,
            "flush_seconds": 0.08,
            "drain_seconds": 0.02,
            "tmp_dir": self.tmp,
            "cpu_model": "Test CPU",
            "isa": ["avx2"],
            "handle_signals": False,
            "log": self.lines.append,
        }
        self.worker = ActorWorker(
            self.transport, self.make_engine, ActorSettings(**{**defaults, **settings})
        )
        self.result = None
        self.thread = threading.Thread(target=self._run, daemon=True)

    def make_engine(self, search: SearchConfig) -> MockSelfplayEngine:
        self.searches.append(search)
        engine = MockSelfplayEngine(
            games_per_s=200, moves_per_game=10, sims=search.sims
        )
        self.engines.append(engine)
        return engine

    def _run(self) -> None:
        self.result = self.worker.run()

    def start(self) -> "Harness":
        self.thread.start()
        return self

    def join(self) -> None:
        self.thread.join(timeout=15)
        assert not self.thread.is_alive(), "worker didn't leave"

    def status(self):
        found = self.transport.list_worker_statuses()
        return found[0] if found else None


def test_worker_lifecycle(tmp_path):
    h = Harness(tmp_path).start()
    t = h.transport

    # no control, then a learner still initializing: the worker waits, with no engine yet
    time.sleep(0.1)
    t.put_control(Control(run_id=RUN))
    time.sleep(0.1)
    assert h.engines == [] and t.list_shards() == []

    # version 1: loaded from a local copy, then shards and heartbeats
    publish(t, 1, npz_bytes(), search=SearchConfig(sims=64))
    wait_until(lambda: len(t.list_shards()) >= 2, what="first shards")
    engine = h.engines[0]
    assert h.searches[0].sims == 64
    assert engine.calls[:2] == [("load", 1, True), ("start", 3)]
    meta, samples = shards(t)[0]
    assert (meta.worker_id, meta.seq, meta.cpu_model) == ("w0", 1, "Test CPU")
    assert meta.num_samples == len(samples) > 0
    assert meta.num_games == len(np.unique(samples["game_id"]))
    assert (samples["weight_version"] == 1).all()
    status = h.status()
    assert status is not None
    assert (status.worker_id, status.threads, status.isa) == ("w0", 3, ["avx2"])
    assert status.weight_version == 1 and status.samples_per_s > 0
    # the local copy lives in tmp_dir; the weights directory is only read
    assert [p.name.startswith("tz-actor-w0-v000001-") for p in h.tmp.iterdir()] == [
        True
    ]

    # version 2 corrupted: refused, kept on version 1, retried while the control says 2
    s64 = SearchConfig(sims=64)
    publish(t, 2, b"PK\x03\x04 truncated", search=s64)
    wait_until(
        lambda: sum(c[:3] == ("load", 2, False) for c in engine.calls) >= 2,
        what="the corrupted file refused twice",
    )
    assert h.thread.is_alive()
    assert h.worker.weight_version == 1
    assert len(list(h.tmp.iterdir())) == 1

    # the learner writes version 2 again, whole: picked up on the next poll
    t.put_weights(2, npz_bytes(w=np.ones(3)))
    wait_until(lambda: ("load", 2, True) in engine.calls, what="v2 loaded")
    wait_until(
        lambda: any((s["weight_version"] == 2).all() for _, s in shards(t)),
        what="a shard all of v2",
    )
    versions = [set(s["weight_version"].tolist()) for _, s in shards(t)]
    first_v2 = next(i for i, v in enumerate(versions) if 2 in v)
    assert all(v == {2} for v in versions[first_v2 + 1 :])
    assert [p.name.startswith("tz-actor-w0-v000002-") for p in h.tmp.iterdir()] == [
        True
    ]
    wait_until(lambda: (h.status() or status).weight_version == 2, what="status v2")

    # paused: the engine pauses, games stop coming, heartbeats go on
    publish(t, 2, npz_bytes(w=np.ones(3)), paused=True, search=s64)
    wait_until(lambda: (h.status() or status).paused, what="paused heartbeat")
    assert engine.calls[-1] == ("pause",)
    # (the games finished before the pause are written within a flush)
    time.sleep(0.25)
    count = len(t.list_shards())
    before = (h.status() or status).ts
    time.sleep(0.3)
    assert len(t.list_shards()) == count
    assert (h.status() or status).ts > before

    # resumed: games again
    publish(t, 2, npz_bytes(w=np.ones(3)), paused=False, search=s64)
    wait_until(lambda: len(t.list_shards()) > count, what="shards after resume")
    assert ("resume",) in engine.calls

    # stop: the engine stops, its last games are written, and the worker leaves
    publish(t, 2, npz_bytes(w=np.ones(3)), stop=True, search=s64)
    h.join()
    assert h.result is not None and h.result.reason == "stop"
    assert engine.calls[-3:] == [("pause",), ("stop",), ("close",)]
    found = shards(t)
    assert [m.seq for m, _ in found] == list(range(1, len(found) + 1))
    total = sum(len(s) for _, s in found)
    assert total == h.result.samples == engine.stats().samples
    assert len(engine.drain_samples(10**6)) == 0
    assert h.result.versions_loaded == [1, 2]
    assert h.result.failed_loads >= 2
    assert list(h.tmp.iterdir()) == []
    # every game whole: each game's plies 0..9 across the shards
    plies = np.concatenate([s for _, s in found])
    _, per_game = np.unique(plies["game_id"], return_counts=True)
    assert (per_game == 10).all()


def test_worker_restarts_engine_on_search_change(tmp_path):
    """When control.json changes SearchConfig (e.g. --sim-schedule), the worker flushes the
    old engine, swaps to a new engine with the new search config and active weights, keeps
    cumulative counters monotonic, and never drops samples."""
    h = Harness(tmp_path).start()
    t = h.transport

    s1 = SearchConfig(sims=64, pcr_prob=0.25, pcr_fast_sims=16)
    publish(t, 1, npz_bytes(), search=s1)
    wait_until(
        lambda: len(t.list_shards()) >= 1 and h.status() is not None,
        what="first shard and status at 64 sims",
    )
    e0 = h.engines[0]
    st0 = h.status()
    assert st0 is not None and h.searches == [s1]

    # Switch both sims and weight version simultaneously
    s2 = SearchConfig(sims=256, pcr_prob=0.25, pcr_fast_sims=64)
    publish(t, 2, npz_bytes(w=np.ones(3)), search=s2)
    wait_until(lambda: len(h.engines) == 2, what="engine restarted for 256 sims")
    e1 = h.engines[1]
    assert h.searches == [s1, s2]
    assert e0.calls[-2:] == [("stop",), ("close",)]
    assert e1.calls[:2] == [("load", 2, True), ("start", 3)]
    wait_until(
        lambda: any((s["weight_version"] == 2).all() for _, s in shards(t)),
        what="shard from restarted engine on v2",
    )
    st1 = h.status()
    assert st1 is not None and st1.total_samples >= st0.total_samples

    # Switch sims again WITHOUT bumping weights version: reloads local v2 weights
    s3 = SearchConfig(sims=512, pcr_prob=0.25, pcr_fast_sims=128)
    t.put_control(
        Control(
            run_id=RUN, version=2, weights_path="weights/v000002-native.npz", search=s3
        )
    )
    wait_until(lambda: len(h.engines) == 3, what="engine restarted for 512 sims")
    e2 = h.engines[2]
    assert e2.calls[:2] == [("load", 2, True), ("start", 3)]
    wait_until(lambda: e2.stats().samples > 0, what="new engine playing games")

    t.put_control(
        Control(
            run_id=RUN,
            version=2,
            weights_path="weights/v000002-native.npz",
            search=s3,
            stop=True,
        )
    )
    h.join()
    assert h.result is not None and h.result.reason == "stop"
    found = shards(t)
    assert sum(len(s) for _, s in found) == h.result.samples
    assert h.result.samples == sum(e.stats().samples for e in h.engines)
    assert all(m.num_moves >= 0 and m.num_evals >= 0 for m, _ in found)


def test_worker_writes_early_once_a_shard_is_full(tmp_path):
    h = Harness(tmp_path, flush_seconds=60.0, target_shard_samples=500, drain_batch=128)
    publish(h.transport, 1, npz_bytes())
    h.start()
    wait_until(lambda: len(h.transport.list_shards()) >= 3, what="full shards")
    h.worker.request_stop("test")
    h.join()
    metas = [m for m, _ in shards(h.transport)]
    assert all(m.num_samples >= 500 for m in metas[:-1])


def test_worker_stops_before_weights(tmp_path):
    h = Harness(tmp_path)
    h.transport.put_control(Control(run_id=RUN, stop=True))
    h.start().join()
    assert h.result is not None and h.result.reason == "stop before weights"
    assert h.engines == [] and h.transport.list_shards() == []


def test_worker_waits_out_a_control_json_whose_bytes_havent_arrived(tmp_path):
    h = Harness(tmp_path)
    h.transport.control_retry_s = 0.0
    publish(h.transport, 1, npz_bytes())
    control = h.transport.weights_dir / "control.json"
    real = control.read_bytes()
    control.write_bytes(bytes(len(real)))
    h.start()
    wait_until(
        lambda: any("unreadable control.json" in line for line in h.lines),
        what="an unreadable control.json",
    )
    assert h.thread.is_alive() and h.engines == []
    control.write_bytes(real)
    wait_until(lambda: h.transport.list_shards(), what="a shard")
    h.worker.request_stop("test")
    h.join()
    assert h.result is not None and h.result.versions_loaded == [1]


def test_worker_waits_out_a_corrupted_first_version(tmp_path):
    h = Harness(tmp_path)
    publish(h.transport, 1, b"garbage")
    h.start()
    wait_until(lambda: h.engines and len(h.engines[0].calls) >= 2, what="retries")
    assert all(c[:3] == ("load", 1, False) for c in h.engines[0].calls)
    publish(h.transport, 1, npz_bytes())
    wait_until(lambda: h.transport.list_shards(), what="a shard")
    h.worker.request_stop("test")
    h.join()
    assert h.result is not None and h.result.versions_loaded == [1]


def test_worker_leaves_after_max_seconds(tmp_path):
    h = Harness(tmp_path, max_seconds=0.4, flush_seconds=10.0)
    publish(h.transport, 1, npz_bytes())
    h.start().join()
    assert h.result is not None and h.result.reason == "max_seconds"
    # one shard: everything played, written on the way out
    ((_meta, samples),) = shards(h.transport)
    assert len(samples) == h.engines[0].stats().samples > 0


def test_sigterm_stops_the_worker(tmp_path):
    """On the main thread, SIGTERM stops the worker as control's stop does, and the handler it
    replaced is back afterwards."""
    if threading.current_thread() is not threading.main_thread():
        pytest.skip("signal handlers need the main thread")
    h = Harness(tmp_path, handle_signals=True)
    publish(h.transport, 1, npz_bytes())
    before = signal.getsignal(signal.SIGTERM)

    def kill_once_playing():
        wait_until(lambda: h.transport.list_shards(), what="a shard")
        os.kill(os.getpid(), signal.SIGTERM)

    killer = threading.Thread(target=kill_once_playing, daemon=True)
    killer.start()
    result = h.worker.run()
    killer.join()
    assert result.reason == "signal"
    assert h.engines[0].calls[-2:] == [("stop",), ("close",)]
    assert signal.getsignal(signal.SIGTERM) == before


# --- the Modal entrypoint, run here ---


def test_xot_openings_match_the_environment():
    """The pure-Python XOT positions are the JAX environment's after the same moves."""
    (game,) = load_example("othello", "game")
    import jax

    openings = modal_actor.xot_openings()
    lines = modal_actor.XOT_PATH.read_text().split()
    assert len(openings.me) == len(lines) == 10784
    assert (openings.ply == 8).all()
    assert (openings.me & openings.opp == 0).all()
    discs = [int(m | o).bit_count() for m, o in zip(openings.me, openings.opp)]
    assert set(discs) == {12}

    bits = np.uint64(1) << np.arange(64, dtype=np.uint64)
    step = jax.jit(game.env.step)
    for i in (0, 1, 777, 10783):
        state = game.env.init(jax.random.PRNGKey(0))
        for k in range(0, 16, 2):
            state = step(state, game.action(lines[i][k : k + 2]))
        obs = np.asarray(state.observation).reshape(64, 2)
        assert int(state.current_player) == 0  # Black, the player to move
        assert (obs[:, 0] * bits).sum(dtype=np.uint64) == openings.me[i]
        assert (obs[:, 1] * bits).sum(dtype=np.uint64) == openings.opp[i]


def test_play_passes_and_rejects_illegal_moves():
    with pytest.raises(ValueError):
        modal_actor.play([0])
    me, opp, ply = modal_actor.play([37])  # f5
    assert ply == 1 and me.bit_count() == 1 and opp.bit_count() == 4


@pytest.mark.filterwarnings("ignore:The actor function is executing locally")
def test_actor_leaves_at_once_on_the_wrong_cpu(monkeypatch):
    from core.evals import hardware

    monkeypatch.setattr(hardware, "fits", lambda want, text=None: False)
    monkeypatch.setattr(hardware, "cpu_id", lambda text=None: "AuthenticAMD-25-1")
    monkeypatch.setenv("MODAL_TASK_ID", "ta-1")

    def touched(*_, **__):
        raise AssertionError("went past the CPU check")

    monkeypatch.setattr(modal_actor, "library_path", touched)
    monkeypatch.setattr(modal_actor, "container_started", lambda: 123.0)
    said = modal_actor.actor.local("run")
    assert said.pop("ended") >= 123.0
    assert said == {
        "wrong_cpu": "AuthenticAMD-25-1",
        "task": "ta-1",
        "container_started": 123.0,
    }


def test_container_started_is_before_now():
    import time

    started = modal_actor.container_started()
    # this test's process started before the test did, and not long before
    assert time.time() - 3600 < started < time.time()


def test_library_path_prefers_v4_where_it_runs(tmp_path, monkeypatch):
    from core.evals import hardware

    for level in ("v4", "v3"):
        (tmp_path / "build" / level).mkdir(parents=True)
        (tmp_path / "build" / level / modal_actor.LIBRARY).write_bytes(b"")
    avx512 = {"avx512f", "avx512bw", "avx512vl", "avx512dq", "avx512cd", "avx2"}
    vnni = avx512 | {"avx512_vnni"}
    monkeypatch.setattr(hardware, "_cpuinfo", lambda text=None: ("x", vnni))
    assert modal_actor.library_path(tmp_path).parent.name == "v4"
    # v4 is compiled with VNNI: AVX-512 without it (Skylake-X) takes v3
    monkeypatch.setattr(hardware, "_cpuinfo", lambda text=None: ("x", avx512))
    assert modal_actor.library_path(tmp_path).parent.name == "v3"
    monkeypatch.setattr(hardware, "_cpuinfo", lambda text=None: ("x", {"avx2"}))
    assert modal_actor.library_path(tmp_path).parent.name == "v3"


def test_build_command_scopes_rustflags_to_target():
    cmd = modal_actor._build_command(("selfplay",))
    # Never bare RUSTFLAGS= (which would compile host build scripts with AVX-512)
    assert " RUSTFLAGS=" not in cmd
    assert "CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_RUSTFLAGS=" in cmd
    assert "--target x86_64-unknown-linux-gnu" in cmd
    assert "build/v4/libdonnager_selfplay.so" in cmd
    assert "build/v3/libdonnager_selfplay.so" in cmd
    with pytest.raises(ValueError, match="unknown donnager build target"):
        modal_actor._build_command(("nope",))
