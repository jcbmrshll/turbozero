"""The CPU self-play actor: a self-play engine playing games on all of a host's cores, and the
worker that feeds it the learner's weights and ships its games back as shards.

`ActorWorker` runs the actor side of `CONTRACT.md`'s lifecycle over any `Transport`: it waits for
the learner's first weights, hot-loads each new version from a local copy (so it never holds a
file open on the weights volume across a reload), follows `control.json`'s pause and stop, and
every flush interval writes the games finished since as one immutable `.tzs.zst` shard along with
a `WorkerStatus` heartbeat.

The engine behind it is a `SelfplayEngine`: `CtypesSelfplayEngine` wraps donnager's
`libdonnager_selfplay.so` (the C ABI of `CONTRACT.md` §4); `MockSelfplayEngine` makes valid
random games at a set rate, for tests and for timing the I/O pipeline without the C++ build.

Standard library and NumPy only (plus `zstandard` through `contract`): the actor's image has no
JAX.
"""

from __future__ import annotations

import ctypes
import io
import math
import os
import signal
import tempfile
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import NamedTuple, Protocol

import numpy as np

from core.distributed.contract import (
    SAMPLE_BYTES,
    SAMPLE_DTYPE,
    Control,
    ControlUnreadable,
    SearchConfig,
    ShardMeta,
    WorkerStatus,
    encode_shard,
)
from core.distributed.transport import Transport


@dataclass(frozen=True)
class EngineStats:
    """An engine's counters since it started (`SelfplayStats`)."""

    evals: int = 0
    moves: int = 0
    games: int = 0
    samples: int = 0
    solves: int = 0
    active_weight_version: int = 0


class Openings(NamedTuple):
    """Starting positions as bitboards (square `r*8 + c`, a1 = 0): the player to move's discs, the
    opponent's, and the moves played to reach each (its first sample's `ply`)."""

    me: np.ndarray  # (N,) uint64
    opp: np.ndarray  # (N,) uint64
    ply: np.ndarray  # (N,) uint8


# why donnager's sp_load_weights refused a file, by its code (c_api.h)
LOAD_ERRORS = {
    1: "no handle or path",
    2: "unreadable",
    3: "not a well-formed .npz or it evaluates to NaN or an infinity",
    4: "a network of another architecture (donnager runs width 64 or 128, heads 32, pre-activation, and margin search requires a margin head)",
}


class SelfplayEngine(Protocol):
    """A self-play engine: plays games on its own threads with the weights last loaded, and
    queues each finished game's samples (`SAMPLE_DTYPE`) until drained."""

    def load_weights(self, npz_path: str | Path, version: int) -> str | None:
        """Loads a `-native.npz` net as `version`; None if it did, else why not (the previous
        net kept)."""
        ...

    def start(self, threads: int) -> None: ...
    def pause(self) -> None: ...
    def resume(self) -> None: ...
    def stop(self) -> None: ...

    def drain_samples(self, max_samples: int) -> np.ndarray:
        """Up to `max_samples` samples of finished games, oldest first."""
        ...

    def stats(self) -> EngineStats: ...
    def close(self) -> None: ...


# --- donnager's C ABI (CONTRACT.md §3-§4) ---


class CSelfplayConfig(ctypes.Structure):
    _fields_ = [
        ("sims", ctypes.c_int32),
        ("pcr_prob", ctypes.c_float),
        ("pcr_fast_sims", ctypes.c_int32),
        ("dirichlet_alpha", ctypes.c_float),
        ("dirichlet_epsilon", ctypes.c_float),
        ("sampling_moves", ctypes.c_int32),
        ("c_init", ctypes.c_float),
        ("prior_temperature", ctypes.c_float),
        ("fpu_value", ctypes.c_float),
        ("fpu_relative", ctypes.c_int32),
        ("root_fpu_value", ctypes.c_float),
        ("root_fpu_relative", ctypes.c_int32),
        ("has_root_fpu", ctypes.c_int32),
        ("standard_starts", ctypes.c_float),
        ("seed", ctypes.c_uint64),
        ("xot_me", ctypes.POINTER(ctypes.c_uint64)),
        ("xot_opp", ctypes.POINTER(ctypes.c_uint64)),
        ("xot_ply", ctypes.POINTER(ctypes.c_uint8)),
        ("num_xot", ctypes.c_int32),
        ("solve_empties", ctypes.c_int32),
        ("solve_stop_high", ctypes.c_int32),
        ("solve_stop_low", ctypes.c_int32),
        ("solve_balance_parity", ctypes.c_int32),
        ("solve_past_labels", ctypes.c_int32),
        ("solve_exact", ctypes.c_int32),
        ("_pad_solve", ctypes.c_int32),
        ("move_temperature_early", ctypes.c_float),
        ("move_temperature_late", ctypes.c_float),
        ("move_temperature_halflife", ctypes.c_float),
        ("move_temperature_start", ctypes.c_int32),
        ("has_move_temperature", ctypes.c_int32),
        ("forced_playouts_k", ctypes.c_float),
        ("policy_target", ctypes.c_int32),
        ("_pad_targets", ctypes.c_int32),
        ("search_value", ctypes.c_int32),
        ("margin_tau", ctypes.c_float),
        ("s8r12_starts", ctypes.c_float),
        ("micro_solve_empties", ctypes.c_int32),
    ]


class CSelfplaySample(ctypes.Structure):
    _fields_ = [
        ("me_bits", ctypes.c_uint64),
        ("opp_bits", ctypes.c_uint64),
        ("legal_squares", ctypes.c_uint64),
        ("visits", ctypes.c_uint32 * 65),
        ("root_q", ctypes.c_float),
        ("weight_version", ctypes.c_uint32),
        ("game_id", ctypes.c_uint32),
        ("legal_pass", ctypes.c_uint8),
        ("outcome", ctypes.c_int8),
        ("margin", ctypes.c_int8),
        ("cur_player", ctypes.c_uint8),
        ("ply", ctypes.c_uint8),
        ("_pad", ctypes.c_uint8 * 3),
    ]


class CSelfplayStats(ctypes.Structure):
    _fields_ = [
        ("evals", ctypes.c_uint64),
        ("moves", ctypes.c_uint64),
        ("games", ctypes.c_uint64),
        ("samples", ctypes.c_uint64),
        ("solves", ctypes.c_uint64),
        ("active_weight_version", ctypes.c_uint32),
        ("_pad", ctypes.c_uint32),
    ]


assert ctypes.sizeof(CSelfplaySample) == SAMPLE_BYTES == SAMPLE_DTYPE.itemsize == 304


def parse_fpu(text: str) -> tuple[float, bool]:
    """An FPU as `core.evaluators.mcts.action_selection.FPU.parse` reads it, as (value,
    relative): "-1" a fixed Q; "parent" the parent's Q; "parent-0.2" that less 0.2 x sqrt(the
    prior on visited children) (value 0.2). Here rather than imported: that module needs JAX."""
    text = text.strip()
    if not text.startswith("parent"):
        return float(text), False
    rest = text[len("parent") :]
    if not rest:
        return 0.0, True
    if rest[0] not in "+-":
        raise ValueError(f"fpu {text!r}: parent, parent-R or parent+R")
    return -float(rest), True


# `SearchConfig.policy_target` as `SelfplayConfig.policy_target`
POLICY_TARGETS = {"visits": 0, "pruned-visits": 1}
# `SearchConfig.search_value` as `SelfplayConfig.search_value`
SEARCH_VALUES = {"wdl": 0, "margin": 1}


def parse_move_temperature(text: str) -> tuple[float, float, float, int]:
    """`SearchConfig.move_temperature`, "EARLY:LATE:HALFLIFE[:START]", as its numbers (see
    `core.training.exploration.MoveTemperature`)."""
    parts = text.split(":")
    if len(parts) not in (3, 4):
        raise ValueError(f"move_temperature {text!r}: EARLY:LATE:HALFLIFE[:START]")
    early, late, halflife = map(float, parts[:3])
    start = int(parts[3]) if len(parts) == 4 else 0
    if not (0 < late <= early and halflife > 0 and start >= 0):
        raise ValueError(
            f"move_temperature {text!r}: 0 < LATE <= EARLY, a positive HALFLIFE, START >= 0"
        )
    return early, late, halflife, start


def c_config(
    search: SearchConfig, seed: int, openings: Openings | None
) -> CSelfplayConfig:
    """`search` as donnager's `SelfplayConfig`. Its XOT pointers point into `openings`' arrays,
    which must outlive the config and any engine made from it."""
    fpu, fpu_relative = parse_fpu(search.fpu)
    root = parse_fpu(search.root_fpu) if search.root_fpu is not None else None
    if search.solve_past_labels not in ("outcome", "exact"):
        raise ValueError(
            f"solve_past_labels must be 'outcome' or 'exact', got {search.solve_past_labels!r}"
        )
    if search.policy_target not in POLICY_TARGETS:
        raise ValueError(
            f"policy_target must be one of {', '.join(POLICY_TARGETS)}, got "
            f"{search.policy_target!r}"
        )
    if search.search_value not in SEARCH_VALUES:
        raise ValueError(
            f"search_value must be one of {', '.join(SEARCH_VALUES)}, got "
            f"{search.search_value!r}"
        )
    if not (search.margin_tau > 0 and math.isfinite(search.margin_tau)):
        raise ValueError(
            f"margin_tau must be positive and finite, got {search.margin_tau!r}"
        )
    if not (0 <= search.micro_solve_empties <= 12):
        raise ValueError(
            f"micro_solve_empties must be in 0..12, got {search.micro_solve_empties!r}"
        )
    temperature = (
        parse_move_temperature(search.move_temperature)
        if search.move_temperature is not None
        else (0.0, 0.0, 0.0, 0)
    )
    cfg = CSelfplayConfig(
        sims=search.sims,
        pcr_prob=search.pcr_prob,
        pcr_fast_sims=search.pcr_fast_sims,
        dirichlet_alpha=search.dirichlet_alpha,
        dirichlet_epsilon=search.dirichlet_epsilon,
        sampling_moves=search.sampling_moves,
        c_init=search.c_init,
        prior_temperature=search.prior_temperature,
        fpu_value=fpu,
        fpu_relative=int(fpu_relative),
        root_fpu_value=root[0] if root else 0.0,
        root_fpu_relative=int(root[1]) if root else 0,
        has_root_fpu=int(root is not None),
        standard_starts=search.standard_starts,
        seed=seed & 0xFFFFFFFFFFFFFFFF,
        solve_empties=search.solve_empties,
        solve_stop_high=search.solve_stop_high,
        solve_stop_low=search.solve_stop_low,
        solve_balance_parity=int(search.solve_balance_parity),
        solve_past_labels=1 if search.solve_past_labels == "exact" else 0,
        solve_exact=int(search.solve_exact),
        move_temperature_early=temperature[0],
        move_temperature_late=temperature[1],
        move_temperature_halflife=temperature[2],
        move_temperature_start=temperature[3],
        has_move_temperature=int(search.move_temperature is not None),
        forced_playouts_k=search.forced_playouts,
        policy_target=POLICY_TARGETS[search.policy_target],
        search_value=SEARCH_VALUES[search.search_value],
        margin_tau=search.margin_tau,
        s8r12_starts=search.s8r12_starts,
        micro_solve_empties=search.micro_solve_empties,
    )
    if openings is not None and len(openings.me):
        cfg.xot_me = openings.me.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64))
        cfg.xot_opp = openings.opp.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64))
        cfg.xot_ply = openings.ply.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
        cfg.num_xot = len(openings.me)
    return cfg


def _bind(lib: ctypes.CDLL) -> None:
    """Declares the `sp_*` functions' signatures (CONTRACT.md §4)."""
    handle = ctypes.c_void_p
    lib.sp_new.argtypes = [ctypes.POINTER(CSelfplayConfig)]
    lib.sp_new.restype = handle
    lib.sp_free.argtypes = [handle]
    lib.sp_free.restype = None
    lib.sp_load_weights.argtypes = [handle, ctypes.c_char_p, ctypes.c_uint32]
    lib.sp_load_weights.restype = ctypes.c_int32
    lib.sp_start.argtypes = [handle, ctypes.c_int32]
    lib.sp_start.restype = ctypes.c_int32
    for name in ("sp_pause", "sp_resume", "sp_stop"):
        getattr(lib, name).argtypes = [handle]
        getattr(lib, name).restype = None
    lib.sp_drain_samples.argtypes = [
        handle,
        ctypes.POINTER(CSelfplaySample),
        ctypes.c_int32,
    ]
    lib.sp_drain_samples.restype = ctypes.c_int32
    lib.sp_stats.argtypes = [handle, ctypes.POINTER(CSelfplayStats)]
    lib.sp_stats.restype = None
    lib.sp_config_size.argtypes = []
    lib.sp_config_size.restype = ctypes.c_uint32


class CtypesSelfplayEngine:
    """donnager's self-play engine (`libdonnager_selfplay.so`) through its C ABI.

    The config, and the XOT arrays it points into, are kept for the engine's life: the library
    may read them after `sp_new` returns.
    """

    def __init__(
        self,
        lib_path: str | Path,
        config: SearchConfig,
        xot_openings: Openings | None = None,
        *,
        seed: int = 0,
    ):
        self._lib = ctypes.CDLL(str(lib_path))
        # a library built from another version of the ABI would read the config wrong
        if not hasattr(self._lib, "sp_config_size"):
            raise RuntimeError(
                f"{lib_path} has no sp_config_size: build donnager at a matching commit"
            )
        _bind(self._lib)
        size = self._lib.sp_config_size()
        if size != ctypes.sizeof(CSelfplayConfig):
            raise RuntimeError(
                f"{lib_path}'s SelfplayConfig is {size} bytes, this actor's "
                f"{ctypes.sizeof(CSelfplayConfig)}: build donnager at a matching commit"
            )
        if xot_openings is not None:
            xot_openings = Openings(
                np.ascontiguousarray(xot_openings.me, dtype=np.uint64),
                np.ascontiguousarray(xot_openings.opp, dtype=np.uint64),
                np.ascontiguousarray(xot_openings.ply, dtype=np.uint8),
            )
        self._openings = xot_openings
        self._config = c_config(config, seed, xot_openings)
        handle = self._lib.sp_new(ctypes.byref(self._config))
        if not handle:
            raise RuntimeError(f"sp_new failed ({lib_path})")
        self._handle: int | None = handle

    def _h(self) -> int:
        if self._handle is None:
            raise RuntimeError("engine is closed")
        return self._handle

    def load_weights(self, npz_path: str | Path, version: int) -> str | None:
        code = self._lib.sp_load_weights(self._h(), os.fsencode(str(npz_path)), version)
        if code == 0:
            return None
        return LOAD_ERRORS.get(code, f"error {code}")

    def start(self, threads: int) -> None:
        code = self._lib.sp_start(self._h(), threads)
        if code != 0:
            raise RuntimeError(f"sp_start({threads}) failed: {code}")

    def pause(self) -> None:
        self._lib.sp_pause(self._h())

    def resume(self) -> None:
        self._lib.sp_resume(self._h())

    def stop(self) -> None:
        self._lib.sp_stop(self._h())

    def drain_samples(self, max_samples: int) -> np.ndarray:
        out = np.zeros(max_samples, dtype=SAMPLE_DTYPE)
        n = self._lib.sp_drain_samples(
            self._h(),
            out.ctypes.data_as(ctypes.POINTER(CSelfplaySample)),
            max_samples,
        )
        if n < 0:
            raise RuntimeError(f"sp_drain_samples failed: {n}")
        return out[:n]

    def stats(self) -> EngineStats:
        raw = CSelfplayStats()
        self._lib.sp_stats(self._h(), ctypes.byref(raw))
        return EngineStats(
            evals=raw.evals,
            moves=raw.moves,
            games=raw.games,
            samples=raw.samples,
            solves=raw.solves,
            active_weight_version=raw.active_weight_version,
        )

    def close(self) -> None:
        if self._handle is not None:
            self._lib.sp_free(self._handle)
            self._handle = None


class MockSelfplayEngine:
    """An engine of random but well-formed games, finished at `games_per_s` while running (not
    paused, not stopped) and tagged with the weight version loaded when drained: for tests, and
    for timing the shard pipeline without donnager.

    `load_weights` accepts any file NumPy opens as an `.npz`, and nothing else.

    Each game is `moves_per_game` samples (plies 0..), from the player to move's side: disjoint
    random discs, legal squares among the empty ones, `sims` visits on them, and one outcome and
    margin for the game, flipped each ply.
    """

    def __init__(
        self,
        *,
        games_per_s: float = 50.0,
        moves_per_game: int = 60,
        sims: int = 128,
        evals_per_move: int | None = None,
        seed: int = 0,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.games_per_s = games_per_s
        self.moves_per_game = moves_per_game
        self.sims = sims
        self.evals_per_move = sims if evals_per_move is None else evals_per_move
        self._rng = np.random.default_rng(seed)
        self._clock = clock
        self._lock = threading.Lock()
        self._version = 0
        self._threads = 0
        self._running = False
        self._paused = False
        self._stopped = False
        self._closed = False
        # time spent running, up to `_since` (when it last started running, if it is)
        self._run_time = 0.0
        self._since = 0.0
        self._games = 0
        self._queue: list[np.ndarray] = []
        self._samples = 0
        # every call, for tests: ("load", version, ok), ("start", threads), ("pause",), ...
        self.calls: list[tuple] = []

    def load_weights(self, npz_path: str | Path, version: int) -> str | None:
        try:
            loaded = np.load(io.BytesIO(Path(npz_path).read_bytes()))
            if not isinstance(loaded, np.lib.npyio.NpzFile):
                raise TypeError("not an .npz archive")
            loaded.close()
        except Exception as error:  # noqa: BLE001 - any unreadable file is refused
            self.calls.append(("load", version, False, str(error)))
            return str(error)
        with self._lock:
            self._produce()
            self._version = version
        self.calls.append(("load", version, True))
        return None

    def _active(self) -> bool:
        return self._running and not self._paused and not self._stopped

    def _produce(self) -> None:
        """Queues the games finished by now (under the lock)."""
        run_time = self._run_time
        if self._active():
            now = self._clock()
            run_time += now - self._since
            self._run_time, self._since = run_time, now
        due = int(run_time * self.games_per_s) - self._games
        if due <= 0 or self._version < 1:
            return
        games = self._make_games(due)
        self._games += due
        self._queue.append(games)
        self._samples += len(games)

    def _make_games(self, n: int) -> np.ndarray:
        m = self.moves_per_game
        rng = self._rng
        out = np.zeros(n * m, dtype=SAMPLE_DTYPE)
        squares = rng.random((n * m, 64))
        bit = np.uint64(1) << np.arange(64, dtype=np.uint64)
        me = squares < 0.3
        opp = (squares >= 0.3) & (squares < 0.6)
        legal = (squares >= 0.6) & (squares < 0.7)
        # a position with no legal square has a pass
        legal_pass = legal.sum(axis=1) == 0
        out["me_bits"] = (me * bit).sum(axis=1, dtype=np.uint64)
        out["opp_bits"] = (opp * bit).sum(axis=1, dtype=np.uint64)
        out["legal_squares"] = (legal * bit).sum(axis=1, dtype=np.uint64)
        mask = np.concatenate([legal, legal_pass[:, None]], axis=1)
        weights = rng.random((n * m, 65)) * mask
        weights /= weights.sum(axis=1, keepdims=True)
        out["visits"] = np.floor(weights * self.sims).astype(np.uint32)
        out["legal_pass"] = legal_pass
        out["root_q"] = rng.uniform(-1, 1, n * m).astype(np.float32)
        out["weight_version"] = self._version
        game = self._games + np.arange(n)
        out["game_id"] = np.repeat(game, m).astype(np.uint32)
        ply = np.tile(np.arange(m), n)
        out["ply"] = ply
        out["cur_player"] = ply % 2
        # each game's margin for Black (its outcome its sign), from the mover's side each ply
        black = np.repeat(rng.integers(-64, 65, n), m)
        sign = np.where(ply % 2 == 0, 1, -1)
        out["margin"] = black * sign
        out["outcome"] = np.sign(black) * sign
        return out

    def start(self, threads: int) -> None:
        with self._lock:
            self.calls.append(("start", threads))
            self._threads = threads
            self._running = True
            self._since = self._clock()

    def pause(self) -> None:
        with self._lock:
            self._produce()
            self.calls.append(("pause",))
            self._paused = True

    def resume(self) -> None:
        with self._lock:
            self.calls.append(("resume",))
            if self._paused:
                self._paused = False
                self._since = self._clock()

    def stop(self) -> None:
        with self._lock:
            self._produce()
            self.calls.append(("stop",))
            self._stopped = True

    def drain_samples(self, max_samples: int) -> np.ndarray:
        with self._lock:
            self._produce()
            if not self._queue:
                return np.zeros(0, dtype=SAMPLE_DTYPE)
            pending = np.concatenate(self._queue)
            out, rest = pending[:max_samples], pending[max_samples:]
            self._queue = [rest] if len(rest) else []
            return out

    def stats(self) -> EngineStats:
        with self._lock:
            self._produce()
            moves = self._games * self.moves_per_game
            return EngineStats(
                evals=moves * self.evals_per_move,
                moves=moves,
                games=self._games,
                samples=self._samples,
                active_weight_version=self._version,
            )

    def close(self) -> None:
        self.calls.append(("close",))
        self._closed = True


# --- the worker ---


def _host() -> tuple[str, list[str]]:
    """This CPU's model and ISA extensions (`core.evals.hardware`)."""
    from core.evals.hardware import describe

    info = describe()
    return str(info.get("cpu") or "unknown"), list(info.get("isa") or [])


@dataclass
class ActorSettings:
    """How an `ActorWorker` runs.

    Attributes:
        worker_id: this worker's name in the shards' paths: unique among a run's workers, and
            to every call (a restarted worker under an old name would write over its shards)
        threads: the engine's threads, one game each
        poll_seconds: how often to reload the weights volume and read `control.json`
        flush_seconds: how often to write the games finished since as a shard (and heartbeat)
        drain_seconds: how often to take finished games from the engine
        target_shard_samples: a shard is written early once this many samples are waiting
        drain_batch: most samples one `drain_samples` call takes
        max_seconds: the worker drains, flushes and leaves after this long (None, never)
        tmp_dir: where local copies of the weights go (never the weights volume)
        cpu_model, isa: reported in heartbeats; this host's (`core.evals.hardware`) if None
        container_started: when the worker's container started, reported in heartbeats
        rate_window_s: the heartbeat's rates are over the last this many seconds
        handle_signals: SIGTERM and SIGINT stop the worker as `control.stop` does (from the
            main thread only)
        log: where progress lines go
        clock: monotonic seconds
    """

    worker_id: str
    threads: int
    poll_seconds: float = 15.0
    flush_seconds: float = 12.0
    drain_seconds: float = 1.0
    target_shard_samples: int = 32768
    drain_batch: int = 8192
    max_seconds: float | None = None
    tmp_dir: str | Path | None = None
    cpu_model: str | None = None
    isa: list[str] | None = None
    container_started: float | None = None
    rate_window_s: float = 60.0
    handle_signals: bool = True
    log: Callable[[str], None] = field(default=lambda line: print(line, flush=True))
    clock: Callable[[], float] = time.monotonic


@dataclass
class ActorResult:
    """What a worker did, once it has left."""

    reason: str  # "stop", "signal", "max_seconds" or "stop before weights"
    shards: int = 0
    samples: int = 0
    games: int = 0
    weight_version: int = 0
    versions_loaded: list[int] = field(default_factory=list)
    failed_loads: int = 0


class ActorWorker:
    """Runs one self-play engine against a run's `Transport` until told to stop (see the
    module's docstring)."""

    def __init__(
        self,
        transport: Transport,
        make_engine: Callable[[SearchConfig], SelfplayEngine],
        settings: ActorSettings,
    ):
        self.transport = transport
        self.make_engine = make_engine
        self.settings = settings
        if settings.cpu_model is None or settings.isa is None:
            model, isa = _host()
            settings.cpu_model = settings.cpu_model or model
            settings.isa = settings.isa if settings.isa is not None else isa
        self._wake = threading.Event()
        self._stop_reason: str | None = None
        self._tmp_dir = Path(settings.tmp_dir or tempfile.gettempdir())
        self._weights_file: Path | None = None
        self._search: SearchConfig | None = None
        self._stats_offset = EngineStats()
        self.weight_version = 0
        self.paused = False
        self.seq = 0
        self._pending: list[np.ndarray] = []
        self._pending_samples = 0
        self._last_flush = 0.0
        self._last_flush_stats = EngineStats()
        self._rates: deque[tuple[float, EngineStats]] = deque()
        self.result = ActorResult(reason="")

    def _log(self, text: str) -> None:
        self.settings.log(f"[{self.settings.worker_id}] {text}")

    def request_stop(self, reason: str = "signal") -> None:
        """Stops the worker as `control.stop` does: at its next wake, at once."""
        if self._stop_reason is None:
            self._stop_reason = reason
        self._wake.set()

    def _wait(self, seconds: float) -> None:
        if seconds > 0:
            self._wake.wait(seconds)

    def _poll(self) -> Control | None:
        """`control.json` as the weights volume has it now (no handle stays open); None if
        there's none yet or it can't be read this pass."""
        self.transport.reload_weights()
        try:
            return self.transport.get_control()
        except ControlUnreadable as error:
            # its bytes not all arrived yet (or a newer schema): skip this pass
            self._log(f"unreadable control.json: {error}")
            return None

    def _load(self, control: Control) -> bool:
        """Copies `control`'s weights to a local file and loads them in the engine; the previous
        local copy is removed once they've loaded. False (the engine's net kept) if the file
        isn't there yet or the engine refuses it."""
        assert control.weights_path is not None
        data = self.transport.get_weights(control.weights_path)
        if data is None:
            self._log(f"v{control.version}: {control.weights_path} not there yet")
            return False
        self._tmp_dir.mkdir(parents=True, exist_ok=True)
        fd, name = tempfile.mkstemp(
            prefix=f"tz-actor-{self.settings.worker_id}-v{control.version:06d}-",
            suffix=".npz",
            dir=self._tmp_dir,
        )
        local = Path(name)
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        refused = self._engine.load_weights(local, control.version)
        if refused is not None:
            local.unlink(missing_ok=True)
            self.result.failed_loads += 1
            self._log(
                f"v{control.version}: engine refused {control.weights_path} "
                f"({len(data)} bytes): {refused}; keeping v{self.weight_version}, retrying "
                "next poll"
            )
            return False
        if self._weights_file is not None:
            self._weights_file.unlink(missing_ok=True)
        self._weights_file = local
        self.weight_version = control.version
        self.result.versions_loaded.append(control.version)
        self._log(f"loaded v{control.version} ({len(data)} bytes)")
        return True

    def _total_stats(self) -> EngineStats:
        """Cumulative counters across engine restarts (for search-config switches), with the
        live engine's `active_weight_version`."""
        cur = self._engine.stats()
        off = self._stats_offset
        return EngineStats(
            evals=off.evals + cur.evals,
            moves=off.moves + cur.moves,
            games=off.games + cur.games,
            samples=off.samples + cur.samples,
            solves=off.solves + cur.solves,
            active_weight_version=cur.active_weight_version,
        )

    def _restart_engine(self, control: Control) -> None:
        """Swaps the self-play engine to a new `control.search` in place: stops, drains and
        flushes the old engine's finished games, accumulates its stats offset, builds the new
        engine, loads weights and starts threads with a fresh rate window."""
        old_search = self._search
        assert old_search is not None
        self._log(
            f"search changed (sims {old_search.sims} -> {control.search.sims}, "
            f"pcr {old_search.pcr_prob}:{old_search.pcr_fast_sims} -> "
            f"{control.search.pcr_prob}:{control.search.pcr_fast_sims}); restarting engine"
        )
        if not self.paused:
            self._engine.pause()
        self._engine.stop()
        self._drain(everything=True)
        self._flush()
        self._stats_offset = self._total_stats()
        self._engine.close()

        self._engine = self.make_engine(control.search)
        self._search = control.search
        loaded_new = (
            control.version > self.weight_version
            and control.weights_path is not None
            and self._load(control)
        )
        if not loaded_new:
            assert self._weights_file is not None
            refused = self._engine.load_weights(self._weights_file, self.weight_version)
            if refused is not None:
                raise RuntimeError(
                    f"restarted engine refused local v{self.weight_version}: {refused}"
                )
        self._engine.start(self.settings.threads)
        self.paused = False
        if control.paused:
            self._engine.pause()
            self.paused = True
        now = self.settings.clock()
        self._rates.clear()
        self._rates.append((now, self._total_stats()))
        self._log(
            f"restarted {self.settings.threads} threads on v{self.weight_version} "
            f"(sims={control.search.sims}, pcr={control.search.pcr_prob}:{control.search.pcr_fast_sims})"
        )

    def _follow(self, control: Control) -> None:
        """Takes `control`'s new search config, weights and pause state (its stop is the
        caller's)."""
        if self._search is not None and control.search != self._search:
            self._restart_engine(control)
            return
        if control.version > self.weight_version and control.weights_path:
            self._load(control)
        if control.paused != self.paused:
            if control.paused:
                self._engine.pause()
            else:
                self._engine.resume()
            self.paused = control.paused
            self._log("paused" if control.paused else "resumed")

    def _drain(self, everything: bool = False) -> None:
        """Takes the engine's finished games into the pending shard: at most a shard's worth,
        unless `everything`."""
        batch = self.settings.drain_batch
        while everything or self._pending_samples < self.settings.target_shard_samples:
            got = self._engine.drain_samples(batch)
            if len(got):
                self._pending.append(got)
                self._pending_samples += len(got)
            if len(got) < batch:
                break

    def _status(self, now: float, stats: EngineStats) -> WorkerStatus:
        rates = self._rates
        rates.append((now, stats))
        while len(rates) > 2 and now - rates[1][0] >= self.settings.rate_window_s:
            rates.popleft()
        t0, s0 = rates[0]
        dt = max(now - t0, 1e-9)
        return WorkerStatus(
            worker_id=self.settings.worker_id,
            cpu_model=self.settings.cpu_model or "unknown",
            isa=list(self.settings.isa or []),
            threads=self.settings.threads,
            weight_version=stats.active_weight_version or self.weight_version,
            evals_per_s=(stats.evals - s0.evals) / dt,
            games_per_s=(stats.games - s0.games) / dt,
            samples_per_s=(stats.samples - s0.samples) / dt,
            total_evals=stats.evals,
            total_games=stats.games,
            total_samples=stats.samples,
            paused=self.paused,
            container_started=self.settings.container_started,
        )

    def _flush(self) -> None:
        """Writes the pending samples as the next shard (none if there are none), with a
        heartbeat, and commits the shards volume."""
        now = self.settings.clock()
        stats = self._total_stats()
        status = self._status(now, stats)
        last, self._last_flush_stats = self._last_flush_stats, stats
        elapsed, self._last_flush = now - self._last_flush, now
        if self._pending_samples:
            samples = np.concatenate(self._pending)
            self._pending, self._pending_samples = [], 0
            self.seq += 1
            meta = ShardMeta(
                worker_id=self.settings.worker_id,
                seq=self.seq,
                num_samples=len(samples),
                num_games=len(np.unique(samples["game_id"])),
                num_moves=stats.moves - last.moves,
                num_evals=stats.evals - last.evals,
                num_solves=stats.solves - last.solves,
                elapsed_s=elapsed,
                cpu_model=self.settings.cpu_model or "",
            )
            self.transport.put_shard(
                self.settings.worker_id, self.seq, encode_shard(meta, samples), status
            )
            self.result.shards += 1
            self.result.samples += meta.num_samples
            self.result.games += meta.num_games
        else:
            self.transport.put_worker_status(status)
        self.transport.commit_shards()

    def _install_signals(self) -> Callable[[], None]:
        """SIGTERM/SIGINT -> `request_stop`; returns the undo."""
        if (
            not self.settings.handle_signals
            or threading.current_thread() is not threading.main_thread()
        ):
            return lambda: None
        previous = {
            sig: signal.signal(sig, lambda *_: self.request_stop("signal"))
            for sig in (signal.SIGTERM, signal.SIGINT)
        }

        def undo() -> None:
            for sig, handler in previous.items():
                signal.signal(sig, handler)

        return undo

    def run(self) -> ActorResult:
        """Waits for weights, then plays until `control.stop`, a signal or `max_seconds`; then
        stops the engine and writes its last games. Returns what it did."""
        s = self.settings
        start = s.clock()
        deadline = start + s.max_seconds if s.max_seconds is not None else None
        undo = self._install_signals()
        try:
            control = self._wait_for_version(deadline)
            if control is None:
                return self.result
            self._engine = self.make_engine(control.search)
            self._search = control.search
            try:
                self._play(control, deadline)
            finally:
                self._engine.close()
        finally:
            undo()
            if self._weights_file is not None:
                self._weights_file.unlink(missing_ok=True)
                self._weights_file = None
        self._log(
            f"left ({self.result.reason}): {self.result.shards} shards, "
            f"{self.result.samples} samples, {self.result.games} games"
        )
        return self.result

    def _check_stop(self, control: Control | None, deadline: float | None) -> bool:
        if control is not None and control.stop:
            self.request_stop("stop")
        if deadline is not None and self.settings.clock() >= deadline:
            self.request_stop("max_seconds")
        return self._stop_reason is not None

    def _wait_for_version(self, deadline: float | None) -> Control | None:
        """The first `control.json` with weights (version >= 1); None if stopped before."""
        while True:
            control = self._poll()
            if self._check_stop(control, deadline):
                self.result.reason = f"{self._stop_reason} before weights"
                return None
            if control is not None and control.version >= 1 and control.weights_path:
                return control
            self._wait(self.settings.poll_seconds)

    def _play(self, control: Control, deadline: float | None) -> None:
        s = self.settings
        # the first weights: until the engine takes a version, there's nothing to play
        while not (
            control.version >= 1 and control.weights_path and self._load(control)
        ):
            self._wait(s.poll_seconds)
            control = self._poll() or control
            if self._check_stop(control, deadline):
                self.result.reason = f"{self._stop_reason} before weights"
                return
        self._engine.start(s.threads)
        self._log(f"started {s.threads} threads on v{self.weight_version}")
        now = s.clock()
        self._last_flush = now
        self._rates.append((now, self._total_stats()))
        if control.paused:
            self._follow(control)
        next_poll = now + s.poll_seconds
        next_drain = now + s.drain_seconds
        while True:
            now = s.clock()
            if now >= next_poll:
                polled = self._poll()
                next_poll = now + s.poll_seconds
                if polled is not None:
                    control = polled
                    if not control.stop:
                        self._follow(control)
            if self._check_stop(control, deadline):
                break
            if now >= next_drain:
                self._drain()
                next_drain = now + s.drain_seconds
            if (
                self._pending_samples >= s.target_shard_samples
                or now - self._last_flush >= s.flush_seconds
            ):
                self._flush()
            wake = min(next_poll, next_drain, self._last_flush + s.flush_seconds)
            if deadline is not None:
                wake = min(wake, deadline)
            self._wait(wake - s.clock())
        self.result.reason = self._stop_reason or "stop"
        self._log(f"stopping ({self.result.reason})")
        if not self.paused:
            self._engine.pause()
        self._engine.stop()
        self._drain(everything=True)
        self._flush()
        self.result.weight_version = self.weight_version
