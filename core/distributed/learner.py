"""The distributed learner: trains on self-play positions CPU actors write to `shards_vol`, and
publishes quantized weights for them to `weights_vol` (see `CONTRACT.md`).

It reuses a `Trainer` for everything about training (its steps, weight average, validators,
checkpoints and logging) but never runs its self-play: the trainer has one environment, whose
replay buffer is the run's whole window of positions (see `learner_trainer`). Around it:

- a background thread polls `shards_vol` every `ingest_poll_seconds`, decodes new shards into
  host RAM (`ShardIngestor`) and keeps actors paused or not on the backlog (see `ratio`)
- the main loop takes staged shards into the buffer only as the passes-per-position ratio needs
  them (`ReplaySplicer`, in fixed-size chunks: one compiled program whatever the shard sizes),
  trains an epoch of steps, moves the weight average, validates it, and publishes it on its
  schedule through `export_weights_fn`
- every `save_state_every` epochs it saves its whole state to `weights_vol/<run>/checkpoints/`,
  writing it in the background while training goes on, and only once it's written deletes the
  shards that state covers: a learner that dies loses the training since its last state, and
  the next one (`Learner.run` resumes by itself) reads the shards spliced after it again.
- every file it writes under `checkpoints/` (weights, states) is listed, once in place, with
  its size and sha256 in `checkpoints/manifest.jsonl`, for copiers to take only whole files.

A run starts new, or continues a synchronous run (`Trainer`'s saved state, e.g. train.py's) with
its network, optimizer, weight averages, epoch and replay buffer (see `Learner.branch`).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import signal
import struct
import threading
import time
from collections import deque
from collections.abc import Callable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, cast

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax
import zstandard

from core.distributed.contract import (
    SAMPLE_DTYPE,
    SHARD_MAGIC,
    Control,
    ControlUnreadable,
    LiveOverride,
    SearchConfig,
    ShardMeta,
    UnpackedSamples,
    apply_search_override,
    decode_shard,
    unpack_samples,
)
from core.distributed.ratio import RatioController
from core.distributed.transport import Transport
from core.evaluators.evaluator import Evaluator
from core.memory.replay_memory import (
    BaseExperience,
    DataTransformFn,
    EpisodeReplayBuffer,
    ReplayBufferState,
    buffer_capacity,
)
from core.monitoring.run_dir import RunDirMonitor
from core.monitoring.run_monitor import RunMonitor
from core.training.train import (
    SavedState,
    Trainer,
    Validator,
    _describe,
    _to_device,
    _to_host,
    injected_hyperparams,
    latest_state_path,
    write_state_arrays,
)
from core.types import LossFn, StepMetadata, TrainState

# the network (the weight average's, in inference mode), its state, and (n, 8, 8, 2) observations
# to calibrate activation ranges on -> the bytes of a `-native.npz`
ExportWeightsFn = Callable[[Any, Any, np.ndarray], bytes]

# the learner's saved states, recorded in their metadata
LEARNER_STATE_FORMAT = 1
_STATE_FILE = re.compile(r"state-(\d+)\.npz")
# every file the learner writes under checkpoints/, a JSON line each: its path in the run's
# directory, size and sha256, appended once it's in place
MANIFEST = "manifest.jsonl"
# folded into the learner's key for its data metrics
_DATA_SALT = 0x64617461


def experiences_of(unpacked: UnpackedSamples, score: bool) -> BaseExperience:
    """Unpacked shard samples as host `BaseExperience` rows (with `score` only if the buffer
    stores it), numpy arrays in place of jax ones."""
    fields: dict[str, Any] = {
        "reward": unpacked.reward,
        "policy_weights": unpacked.policy_weights,
        "policy_mask": unpacked.policy_mask,
        "observation_nn": unpacked.observation_nn,
        "cur_player_id": unpacked.cur_player_id,
        "search_value": unpacked.search_value,
        "score": unpacked.score if score else None,
    }
    return BaseExperience(**fields)


def experience_template(score: bool) -> BaseExperience:
    """One experience of the shapes and dtypes a shard's samples unpack to."""
    rows = experiences_of(unpack_samples(np.zeros(1, SAMPLE_DTYPE)), score)
    return jax.tree.map(lambda x: jnp.asarray(x[0]), rows)


def concat_unpacked(parts: Sequence[UnpackedSamples]) -> UnpackedSamples:
    return UnpackedSamples(
        **{
            name: np.concatenate([getattr(p, name) for p in parts])
            for name in UnpackedSamples.__dataclass_fields__
        }
    )


class ReplaySplicer:
    """Bulk host -> device writes into a one-environment replay buffer, (1, capacity, ...).

    Rows go in at `next_idx` onwards, wrapping round, as finished positions (populated, with
    their rewards). They're written `chunk` at a time, the last chunk padded and its padding
    dropped, by one compiled program with the buffer donated: no recompiles whatever the sizes
    of the batches, and no second copy of the buffer."""

    def __init__(self, capacity: int, chunk: int = 8192):
        if chunk < 1:
            raise ValueError(f"chunk must be positive, got {chunk}")
        self.capacity = capacity
        # within a chunk no two rows land on one place
        self.chunk = min(chunk, capacity)
        # times the write was traced, i.e. compiled (tests check it stays 1)
        self.traces = 0
        self._write = jax.jit(self._write_chunk, donate_argnums=0)

    def _write_chunk(
        self, state: ReplayBufferState, rows: BaseExperience, count: jax.Array
    ) -> ReplayBufferState:
        self.traces += 1
        capacity = buffer_capacity(state)
        offsets = jnp.arange(self.chunk)
        # padding goes to an out-of-bounds place, which a "drop" write skips
        places = jnp.where(
            offsets < count, (state.next_idx[0] + offsets) % capacity, capacity
        )
        buffer = jax.tree.map(
            lambda x, y: x.at[0, places].set(y.astype(x.dtype), mode="drop"),
            state.buffer,
            rows,
        )
        next_idx = (state.next_idx + count) % capacity
        return replace(
            state,
            buffer=buffer,
            populated=state.populated.at[0, places].set(True, mode="drop"),
            has_reward=state.has_reward.at[0, places].set(True, mode="drop"),
            next_idx=next_idx,
            episode_start_idx=next_idx,
        )

    def add_batch(
        self, buffer_state: ReplayBufferState, unpacked: UnpackedSamples
    ) -> ReplayBufferState:
        """`buffer_state` (donated) with `unpacked`'s rows written, oldest first: of more rows
        than the buffer holds, its newest."""
        rows = experiences_of(unpacked, score=buffer_state.buffer.score is not None)
        count = len(rows.reward)
        for start in range(max(0, count - self.capacity), count, self.chunk):
            size = min(self.chunk, count - start)

            def block(
                x: np.ndarray, start: int = start, size: int = size
            ) -> np.ndarray:
                padding = [(0, self.chunk - size)] + [(0, 0)] * (x.ndim - 1)
                return np.pad(x[start : start + size], padding)

            buffer_state = self._write(
                buffer_state, jax.tree.map(block, rows), jnp.int32(size)
            )
        return buffer_state


@dataclass(frozen=True)
class StagedShard:
    """A shard read and decoded, waiting in host RAM to be spliced: its samples, and the games,
    moves and exact solves its header counts."""

    relpath: str
    worker_id: str
    created_at: float
    samples: UnpackedSamples
    games: int = 0
    moves: int = 0
    solves: int = 0

    @property
    def positions(self) -> int:
        return len(self.samples.reward)


# what decoding a torn or foreign shard raises
_SHARD_ERRORS = (ValueError, KeyError, TypeError, struct.error, zstandard.ZstdError)


def _header_positions(data: bytes) -> int:
    """The samples a shard's header says it holds, 0 if the header can't be read."""
    if len(data) < 8 or data[:4] != SHARD_MAGIC:
        return 0
    try:
        (length,) = struct.unpack("<I", data[4:8])
        return int(ShardMeta.from_dict(json.loads(data[8 : 8 + length])).num_samples)
    except _SHARD_ERRORS:
        return 0


class ShardIngestor:
    """Reads new shards from `shards_vol` into an in-memory FIFO.

    Each poll reloads the volume (holding no file open: every transport read closes its file
    before returning), reads the shards it hasn't taken in, decodes and unpacks them, and queues
    them oldest first.

    A shard that can't be read or decoded is read again at later polls: on Modal a shard can
    show at its full size, zeros where its bytes haven't arrived, to any container but its
    writer's. Only one still unreadable `bad_after_s` after it was first listed is given up on:
    set aside for `take_bad` to hand back for deletion, and counted in `dropped_shards` and
    `dropped_positions` (those its header gives, when it can be read)."""

    def __init__(
        self,
        transport: Transport,
        lock: threading.Lock,
        bad_after_s: float = 120.0,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.transport = transport
        # held around every use of shards_vol: reload with nothing being deleted
        self.lock = lock
        self.bad_after_s = bad_after_s
        self.clock = clock
        # shards taken in or given up on
        self.seen: set[str] = set()
        # shards that failed to read, by when they were first listed
        self.failing: dict[str, float] = {}
        self._queue: deque[StagedShard] = deque()
        self._queue_lock = threading.Lock()
        self._bad: list[str] = []
        self.staged_positions = 0
        # positions read since the start, and when the last shard arrived
        self.positions_read = 0
        self.last_arrival = time.monotonic()
        # shards given up on since the start, and the positions their headers gave
        self.dropped_shards = 0
        self.dropped_positions = 0

    def _read(self, relpath: str) -> StagedShard | tuple[str, int]:
        """The shard decoded, or why it can't be and the positions its header gives (0 if
        none)."""
        data = self.transport.get_shard(relpath)
        if data is None:
            return "not there", 0
        try:
            meta, samples = decode_shard(data)
            unpacked = unpack_samples(samples)
        except _SHARD_ERRORS as e:
            return f"{len(data)} bytes: {e!r}", _header_positions(data)
        return StagedShard(
            relpath,
            meta.worker_id,
            meta.created_at,
            unpacked,
            games=meta.num_games,
            moves=meta.num_moves,
            solves=meta.num_solves,
        )

    def poll(self) -> int:
        """Reads every new shard, and again those that failed; returns how many positions
        arrived."""
        with self.lock:
            self.transport.reload_shards()
            now = self.clock()
            new = [s for s in self.transport.list_shards() if s not in self.seen]
            staged: list[StagedShard] = []
            for relpath in new:
                first = self.failing.setdefault(relpath, now)
                read = self._read(relpath)
                if isinstance(read, StagedShard):
                    self.seen.add(relpath)
                    del self.failing[relpath]
                    staged.append(read)
                elif now - first >= self.bad_after_s:
                    problem, positions = read
                    print(
                        f"dropping shard {relpath}, unreadable for {now - first:.0f} s: "
                        f"{problem}",
                        flush=True,
                    )
                    self.seen.add(relpath)
                    del self.failing[relpath]
                    with self._queue_lock:
                        self._bad.append(relpath)
                    self.dropped_shards += 1
                    self.dropped_positions += positions
        staged.sort(key=lambda s: s.created_at)
        arrived = sum(s.positions for s in staged)
        with self._queue_lock:
            self._queue.extend(staged)
            self.staged_positions += arrived
        if arrived:
            self.positions_read += arrived
            self.last_arrival = time.monotonic()
        return arrived

    def take(self, positions: int) -> list[StagedShard]:
        """The oldest staged shards, whole, until they hold `positions` (all there are if
        fewer)."""
        taken: list[StagedShard] = []
        with self._queue_lock:
            got = 0
            while self._queue and got < positions:
                shard = self._queue.popleft()
                taken.append(shard)
                got += shard.positions
            self.staged_positions -= got
        return taken

    def take_all(self) -> list[StagedShard]:
        """Every staged shard currently queued, oldest first."""
        with self._queue_lock:
            taken = list(self._queue)
            self._queue.clear()
            self.staged_positions = 0
        return taken

    def take_bad(self) -> list[str]:
        """The shards given up on since the last call, to delete."""
        with self._queue_lock:
            bad, self._bad = self._bad, []
        return bad


@dataclass(frozen=True)
class LearnerSettings:
    """
    Attributes:
        num_epochs: epochs (of the trainer's `train_steps_per_epoch` steps) to train in all,
            counting those before a resume
        passes_per_position: training samples per position taken (see `ratio`)
        max_backlog_positions: positions staged but not yet spliced before actors pause; about
            an epoch's (train steps x batch / passes per position)
        min_buffer_positions: positions in the buffer before the first training step (default
            the training batch: sampling is without replacement)
        ingest_poll_seconds: seconds between polls of `shards_vol`
        publish_early_epochs: publish after every epoch for this many epochs, while the
            network changes fastest
        publish_every_epochs: then every this many epochs
        publish_interval_s: (optional) or whenever this many seconds have passed since the last
            publish, whichever comes first
        calibration_positions: buffer positions the exporter calibrates on
        save_weights_every: save the average's weights to `checkpoints/avg<H>/<epoch>.eqx`
            every this many epochs (None: never)
        save_raw_every: save the raw weights to `checkpoints/raw/<epoch>.eqx` (None: never)
        save_state_every: save the whole state every this many epochs, then prune the shards
            it covers
        save_state_at: also save it once these many epochs are done, kept whatever
            `states_kept`
        states_kept: states saved by `save_state_every` kept (older are deleted)
        weights_kept: published `-native.npz` versions kept, for actors partway through
            loading one
        idle_timeout_s: (optional) stop after this long without a new shard
        bad_shard_after_s: give up on a shard still unreadable this long after it was first
            listed (see `ShardIngestor`)
        splice_chunk: rows `ReplaySplicer` writes at a time
        seed: rng seed of a new run
    """

    num_epochs: int
    passes_per_position: float
    max_backlog_positions: int | None = None
    min_buffer_positions: int | None = None
    ingest_poll_seconds: float = 3.0
    publish_early_epochs: int = 20
    publish_every_epochs: int = 1
    publish_interval_s: float | None = None
    calibration_positions: int = 4096
    save_weights_every: int | None = 1
    save_raw_every: int | None = None
    save_state_every: int = 10
    save_state_at: frozenset[int] = frozenset()
    states_kept: int = 2
    weights_kept: int = 4
    idle_timeout_s: float | None = 1800.0
    bad_shard_after_s: float = 120.0
    splice_chunk: int = 8192
    seed: int = 0

    def __post_init__(self) -> None:
        if self.publish_every_epochs < 1 or self.save_state_every < 1:
            raise ValueError("publish_every_epochs and save_state_every are positive")
        if self.states_kept < 1 or self.weights_kept < 1:
            raise ValueError("states_kept and weights_kept are positive")


class _NoSelfPlay:
    """The learner's trainer's evaluator: it never searches."""

    def get_config(self) -> dict:
        return {}


def learner_trainer(
    nn: eqx.Module,
    nn_state: Any,
    loss_fn: LossFn,
    optimizer: optax.GradientTransformation,
    train_batch_size: int,
    train_steps_per_epoch: int,
    buffer_positions: int,
    buffer_window: int | None = None,
    score_targets: bool = False,
    data_transform_fns: Sequence[DataTransformFn] = (),
    validators: Sequence[Validator] = (),
    ckpt_dir: str = "/tmp/turbozero_checkpoints",
    monitor: RunMonitor | None = None,
    **kwargs: Any,
) -> Trainer:
    """A `Trainer` for a `Learner`: one environment whose replay buffer holds the run's
    `buffer_positions` (e.g. a synchronous run's buffer x envs), with no self-play. `kwargs` go
    to `Trainer` (e.g. `grad_accum_steps`, `average_epochs`, `average_norm_batches`,
    `long_average_epochs`, `score_thresholds`, `validate_every`), and those of its metrics the
    learner logs as train.py does: `average_probe_validator` and `average_probe_every`,
    `revive_dead_every`, `episode_metrics_fn` (of each game taken in, from its outcome), and
    `data_positions` with `position_groups`."""
    return Trainer(
        batch_size=1,
        train_batch_size=train_batch_size,
        train_steps_per_epoch=train_steps_per_epoch,
        nn=nn,
        nn_state=nn_state,
        loss_fn=loss_fn,
        optimizer=optimizer,
        evaluator=cast(Evaluator, _NoSelfPlay()),
        memory_buffer=EpisodeReplayBuffer(buffer_positions, window=buffer_window),
        max_episode_steps=1,
        env_step_fn=lambda state, _: (state, cast(StepMetadata, None)),
        env_init_fn=lambda _: (None, cast(StepMetadata, None)),
        state_to_nn_input_fn=lambda state: state,
        collection_cycles_per_epoch=0,
        score_targets=score_targets,
        data_transform_fns=data_transform_fns,
        validators=validators,
        ckpt_dir=ckpt_dir,
        monitor=monitor,
        **kwargs,
    )


@dataclass
class _EpochData:
    """What the epoch's splices took in."""

    positions: int = 0
    lag_sum: float = 0.0
    lag_max: int = 0
    workers: set[str] = field(default_factory=set)
    wait_seconds: float = 0.0
    # games, moves and exact solves the shards' headers count
    games: int = 0
    moves: int = 0
    solves: int = 0
    # sums of `episode_metrics_fn`'s metrics over the games with samples, and how many
    episode_sums: dict[str, float] = field(default_factory=dict)
    episode_games: int = 0


class _CommittingMonitor:
    """Wraps a `RunDirMonitor` writing under the weights volume so its files (`config.json`,
    `status`, `metrics.jsonl`) are committed to the volume under `lock` and show up live
    without waiting for the next weights publish. Activity commits are throttled unless a
    long phase is starting (`compiling`, `waiting`, `saving the final state`) or
    `activity_interval_s` has passed, so fast steady-state epochs don't add extra commits."""

    def __init__(
        self,
        inner: RunDirMonitor,
        lock: threading.Lock,
        commit: Callable[[], None],
        activity_interval_s: float = 15.0,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.inner = inner
        self.run_id: str | None = inner.run_id
        self._lock = lock
        self._commit = commit
        self._activity_interval_s = activity_interval_s
        self._clock = clock
        self._last_phase: str | None = None
        self._last_commit = -float("inf")

    def start(
        self, config: dict[str, Any] | None = None, total: int | None = None
    ) -> Any:
        with self._lock:
            self.inner.run_id = self.run_id
            self.inner.start(config=config, total=total)
            self.run_id = self.inner.run_id
            self._commit()
            self._last_commit = self._clock()
        return self

    def log(self, step: int, data: dict[str, Any]) -> None:
        with self._lock:
            self.inner.log(step, data)
            self._commit()
            self._last_commit = self._clock()

    def activity(self, text: str | None) -> None:
        line = text.splitlines()[0] if text else ""
        phase = re.sub(r"\d+", "", line)
        now = self._clock()
        blocking = (
            "compiling" in line or "waiting for" in line or "saving the final" in line
        )
        commit = (blocking and phase != self._last_phase) or (
            now - self._last_commit >= self._activity_interval_s
        )
        with self._lock:
            self.inner.activity(text)
            if commit:
                self._commit()
                self._last_commit = now
                self._last_phase = phase

    def finish(self, status: str = "finished") -> None:
        with self._lock:
            self.inner.finish(status)
            self._commit()
            self._last_commit = self._clock()


class Learner:
    """Trains `trainer`'s network on the shards `transport` brings, holding the ratio, and
    publishes its weight average for actors (see this module). Run it with `run`."""

    def __init__(
        self,
        trainer: Trainer,
        transport: Transport,
        export_weights_fn: ExportWeightsFn,
        settings: LearnerSettings,
        search: SearchConfig | None = None,
        search_schedule: Sequence[tuple[int, SearchConfig]] = (),
        initial_calibration: np.ndarray | None = None,
        branch_from: str | None = None,
    ):
        """
        Args:
            trainer: from `learner_trainer`; its `ckpt_dir` should be the run's `checkpoints/`
                on `weights_vol` (`transport.weights_local_path("checkpoints")`)
            transport: the run's volumes
            export_weights_fn: (network, network state, (n, 8, 8, 2) observations) -> the bytes
                of a `-native.npz` (see `ExportWeightsFn`)
            settings: the learner's schedule
            search: self-play's settings, published to actors in `control.json`
            initial_calibration: (optional) observations to calibrate the first export on,
                before the buffer has any (else it gets none)
            branch_from: (optional) a `Trainer`'s saved state (e.g. train.py's
                `state-<epoch>.npz`, or a directory to take the newest from) to continue, when
                `ckpt_dir` has no state of the learner's own yet (see `branch`)
        """
        if trainer.batch_size != 1:
            raise ValueError(
                f"a learner's trainer has 1 environment, got {trainer.batch_size}"
            )
        self.trainer = trainer
        self.transport = transport
        self.export_weights_fn = export_weights_fn
        self.settings = settings
        self._base_search = search or SearchConfig()
        self._search_schedule = tuple(sorted(search_schedule, key=lambda item: item[0]))
        self.search = self._base_search
        self.initial_calibration = initial_calibration
        self.branch_from = branch_from
        self.capacity = trainer.memory_buffer.capacity
        self.min_buffer_positions = (
            settings.min_buffer_positions
            if settings.min_buffer_positions is not None
            else trainer.train_batch_size
        )
        if self.min_buffer_positions > self.capacity:
            raise ValueError(
                f"the buffer's {self.capacity} positions can't reach "
                f"min_buffer_positions {self.min_buffer_positions}"
            )
        self.ratio = RatioController(
            settings.passes_per_position,
            trainer.train_batch_size,
            settings.max_backlog_positions,
            max_credit_positions=self.epoch_positions,
        )
        self.splicer = ReplaySplicer(self.capacity, settings.splice_chunk)
        self._weights_lock = threading.Lock()
        self._shards_lock = threading.Lock()
        self._pause_lock = threading.Lock()
        self._override_lock = threading.Lock()
        self._applied_override_rev: int = 0
        self._pending_override: LiveOverride | None = None
        # the last override applied without an error, saved for a resume (see `load_state`)
        self._applied_override: LiveOverride | None = None
        self._last_save_state_seq: int = 0
        self._save_state_requested: bool = False
        if isinstance(trainer.monitor, RunDirMonitor):
            weights_root = Path(transport.weights_local_path("")).resolve()
            if trainer.monitor.path.resolve().is_relative_to(weights_root):
                trainer.monitor = _CommittingMonitor(
                    trainer.monitor, self._weights_lock, transport.commit_weights
                )
        self.ingestor = ShardIngestor(
            transport, self._shards_lock, settings.bad_shard_after_s
        )
        # state saves write on this thread, one at a time (see `save_state`)
        self._saver = ThreadPoolExecutor(1, thread_name_prefix="state-save")
        self._saving: Future[str] | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.stop_reason: str | None = None
        n = settings.calibration_positions
        self._sample_observations = jax.jit(
            lambda key, state: state.buffer.observation_nn.reshape(
                -1, *state.buffer.observation_nn.shape[2:]
            )[
                trainer.memory_buffer.sample_indices(
                    key, state.populated & state.has_reward, n, replace=True
                )
            ]
        )
        # the run's state, set by `start`
        self.train_state: TrainState
        self.average: Any = None
        self.long_average: Any = None
        self.averaged = 0
        self.key: jax.Array
        self.epoch = 0
        self.buffer_state: ReplayBufferState
        # finished positions in the buffer (at most its capacity)
        self.buffered = 0
        self.version = 0
        self.weights_path: str | None = None
        self.params: tuple[Any, Any]
        # shards spliced since the last saved state: deleted once a state covers them
        self.uncovered: list[str] = []
        self.last_publish = time.monotonic()
        self.last_publish_epoch = 0
        # a pause change the ingestion thread couldn't write yet
        self._control_stale = False
        # pre-compiled `Trainer.train_epoch` (built before publishing v1 so actors don't
        # flood the buffer with v1 games while XLA compiles)
        self._compiled_train_epoch: Any = None

    # configuration

    @property
    def ckpt_dir(self) -> str:
        return self.trainer.ckpt_dir

    @property
    def epoch_positions(self) -> float:
        """New positions each epoch takes at the ratio."""
        return (
            self.trainer.train_steps_per_epoch
            * self.trainer.train_batch_size
            / self.settings.passes_per_position
        )

    def search_for_epoch(self, epoch: int) -> SearchConfig:
        """The `SearchConfig` active at `epoch` (latest scheduled step with `step_epoch <= epoch`,
        else the base `search`)."""
        active = self._base_search
        for step_epoch, cfg in self._search_schedule:
            if step_epoch <= epoch:
                active = cfg
            else:
                break
        return active

    def get_config(self) -> dict:
        s = self.settings
        parent = self.trainer.parent
        return {
            **self.trainer.get_config(),
            **({"parent": parent} if parent is not None else {}),
            "distributed": {
                "run_id": self.transport.run_id,
                "buffer_positions": self.capacity,
                "epoch_positions": self.epoch_positions,
                **self.ratio.get_config(),
                "min_buffer_positions": self.min_buffer_positions,
                "publish_early_epochs": s.publish_early_epochs,
                "publish_every_epochs": s.publish_every_epochs,
                "publish_interval_s": s.publish_interval_s,
                "save_state_every": s.save_state_every,
                "save_state_at": sorted(s.save_state_at),
                "bad_shard_after_s": s.bad_shard_after_s,
                "search": self.search.to_dict(),
                **(
                    {
                        "search_schedule": [
                            {"epoch": ep, **cfg.to_dict()}
                            for ep, cfg in self._search_schedule
                        ]
                    }
                    if self._search_schedule
                    else {}
                ),
            },
            **self.trainer.extra_config,
        }

    # control.json and weights

    def _write_control(self, stop: bool = False, wait: bool = True) -> bool:
        """Writes `control.json` and commits `weights_vol`. Without `wait`, gives up (False) if
        the main thread is busy writing to the volume, for the next poll to try again."""
        if not self._weights_lock.acquire(blocking=wait):
            return False
        try:
            self.transport.put_control(
                Control(
                    run_id=self.transport.run_id,
                    version=self.version,
                    weights_path=self.weights_path,
                    paused=self.ratio.paused,
                    stop=stop,
                    search=self.search,
                )
            )
            self.transport.commit_weights()
        finally:
            self._weights_lock.release()
        return True

    def calibration_observations(self) -> np.ndarray:
        """(n, 8, 8, 2) observations for the exporter: sampled from the buffer, or before it has
        any, `initial_calibration` (or none)."""
        if self.buffered == 0:
            if self.initial_calibration is not None:
                return np.asarray(self.initial_calibration)
            shape = self.buffer_state.buffer.observation_nn.shape[2:]
            return np.zeros((0, *shape), bool)
        key = jax.random.fold_in(self.key, 0x63616C)
        return np.asarray(self._sample_observations(key, self.buffer_state))

    def publish(self) -> float:
        """Exports the average (`self.params`) as the next weights version, then points
        `control.json` at it. Returns the seconds the export took."""
        started = time.perf_counter()
        params, nn_state = self.params
        network = eqx.nn.inference_mode(eqx.combine(params, self.trainer.nn_static))
        data = self.export_weights_fn(
            network, nn_state, self.calibration_observations()
        )
        seconds = time.perf_counter() - started
        with self._weights_lock:
            version = self.version + 1
            path = self.transport.put_weights(version, data)
            self.version, self.weights_path = version, path
            self.transport.put_control(
                Control(
                    run_id=self.transport.run_id,
                    version=version,
                    weights_path=path,
                    paused=self.ratio.paused,
                    stop=self._stop.is_set(),
                    search=self.search,
                )
            )
            self._prune_weights()
            self.transport.commit_weights()
        self.last_publish = time.monotonic()
        self.last_publish_epoch = self.epoch
        print(f"published weights v{version} ({len(data)} bytes)", flush=True)
        return seconds

    def published_versions(self) -> list[int]:
        """The weights versions on `weights_vol`, ascending."""
        directory = self.transport.weights_local_path("weights")
        if not directory.is_dir():
            return []
        return sorted(
            int(m.group(1))
            for f in os.listdir(directory)
            if (m := re.fullmatch(r"v(\d+)-native\.npz", f))
        )

    def _prune_weights(self) -> None:
        directory = self.transport.weights_local_path("weights")
        for version in self.published_versions()[: -self.settings.weights_kept]:
            (directory / f"v{version:06d}-native.npz").unlink(missing_ok=True)

    def publish_due(self) -> bool:
        """Whether the epoch just trained publishes (see `LearnerSettings`)."""
        s = self.settings
        if self.epoch <= s.publish_early_epochs:
            return True
        if self.epoch - self.last_publish_epoch >= s.publish_every_epochs:
            return True
        return (
            s.publish_interval_s is not None
            and time.monotonic() - self.last_publish >= s.publish_interval_s
        )

    # ingestion

    def _update_pause(self) -> None:
        """Pauses or resumes actors on the backlog, from the ingestion thread."""
        with self._pause_lock:
            before = self.ratio.paused
            after = self.ratio.update_pause(self.ingestor.staged_positions)
        if after != before:
            print(
                f"actors {'paused' if after else 'resumed'}: "
                f"{self.ingestor.staged_positions} positions staged",
                flush=True,
            )
        if after != before or self._control_stale:
            # the main thread may be saving to weights_vol: try again next poll
            self._control_stale = not self._write_control(wait=False)

    def _poll_override(self) -> None:
        """Reads `override.json` from `shards_vol` (reloaded by `ingestor.poll`) and stashes
        any revision newer than `_applied_override_rev` for the main thread."""
        with self._shards_lock:
            override = self.transport.get_override()
        if override is None:
            return
        with self._override_lock:
            if override.rev > self._applied_override_rev and (
                self._pending_override is None
                or override.rev > self._pending_override.rev
            ):
                self._pending_override = override

    def apply_pending_override(self) -> bool:
        """Applies any pending `LiveOverride` from `override.json` on the main thread.

        Optimizer hyperparameters (`lr`, `weight_decay`) update the injected scalars inside
        `train_state.opt_state` in place (zero XLA recompilation). Averaging windows,
        `passes_per_position`, `num_epochs`, and `SearchConfig` update cleanly too. Returns
        True if `self.search` changed (caller should publish updated `control.json`).
        """
        with self._override_lock:
            ov = self._pending_override
            if ov is None or ov.rev <= self._applied_override_rev:
                self._pending_override = None
                return False
            self._pending_override = None

        search_changed = False
        changes: list[str] = []
        try:
            # Validate search override first so a bad search edit leaves everything atomic.
            new_search = apply_search_override(self.search, ov)

            hp_updates: dict[str, Any] = {}
            if ov.lr is not None and "learning_rate" in self.trainer.hyperparams:
                old = float(self.trainer.hyperparams["learning_rate"])
                if ov.lr != old:
                    hp_updates["learning_rate"] = jnp.asarray(
                        ov.lr,
                        dtype=jnp.asarray(
                            self.trainer.hyperparams["learning_rate"]
                        ).dtype,
                    )
                    changes.append(f"lr {old:g} -> {ov.lr:g}")
            if (
                ov.weight_decay is not None
                and "weight_decay" in self.trainer.hyperparams
            ):
                old = float(self.trainer.hyperparams["weight_decay"])
                if ov.weight_decay != old:
                    hp_updates["weight_decay"] = jnp.asarray(
                        ov.weight_decay,
                        dtype=jnp.asarray(
                            self.trainer.hyperparams["weight_decay"]
                        ).dtype,
                    )
                    changes.append(f"weight_decay {old:g} -> {ov.weight_decay:g}")
            if hp_updates:
                self.trainer.hyperparams = {**self.trainer.hyperparams, **hp_updates}
                self.train_state = self.trainer.with_fixed_hyperparams(self.train_state)

            if (
                ov.average_epochs is not None
                and ov.average_epochs != self.trainer.average_epochs
            ):
                old = self.trainer.average_epochs
                self.trainer.average_epochs = float(ov.average_epochs)
                os.makedirs(self.trainer.weights_dir, exist_ok=True)
                changes.append(
                    f"average_epochs {old:g} -> {self.trainer.average_epochs:g}"
                )
                if (
                    ov.long_average_epochs is None
                    and self.trainer.long_average_epochs is not None
                ):
                    self.trainer.long_average_epochs = 4.0 * self.trainer.average_epochs
                    changes.append(
                        f"long_average_epochs -> {self.trainer.long_average_epochs:g}"
                    )
            if ov.long_average_epochs is not None:
                if ov.long_average_epochs == 0.0:
                    if self.trainer.long_average_epochs is not None:
                        self.trainer.long_average_epochs = None
                        self.long_average = None
                        changes.append("long_average_epochs -> off")
                else:
                    target_long = float(ov.long_average_epochs)
                    if self.trainer.long_average_epochs != target_long:
                        self.trainer.long_average_epochs = target_long
                        if self.long_average is None:
                            self.long_average = jax.tree.map(jnp.copy, self.average)
                        changes.append(f"long_average_epochs -> {target_long:g}")

            if (
                ov.passes_per_position is not None
                and ov.passes_per_position != self.settings.passes_per_position
            ):
                old = self.settings.passes_per_position
                self.settings = replace(
                    self.settings, passes_per_position=float(ov.passes_per_position)
                )
                self.ratio.passes_per_position = float(ov.passes_per_position)
                self.ratio.max_credit_positions = self.epoch_positions
                self.ratio.credit_positions = min(
                    self.ratio.credit_positions, self.epoch_positions
                )
                changes.append(
                    f"passes_per_position {old:g} -> {ov.passes_per_position:g}"
                )

            if ov.num_epochs is not None and ov.num_epochs != self.settings.num_epochs:
                old = self.settings.num_epochs
                self.settings = replace(self.settings, num_epochs=int(ov.num_epochs))
                changes.append(f"num_epochs {old} -> {self.settings.num_epochs}")

            if (
                ov.save_state_every is not None
                and ov.save_state_every != self.settings.save_state_every
            ):
                old = self.settings.save_state_every
                self.settings = replace(
                    self.settings, save_state_every=int(ov.save_state_every)
                )
                changes.append(
                    f"save_state_every {old} -> {self.settings.save_state_every}"
                )

            if (
                ov.save_state_seq is not None
                and ov.save_state_seq > self._last_save_state_seq
            ):
                self._last_save_state_seq = ov.save_state_seq
                self._save_state_requested = True
                changes.append(f"save_state requested (#{ov.save_state_seq})")

            if new_search != self.search:
                old_s = self.search
                self.search = new_search
                search_changed = True
                if new_search.sims != old_s.sims or (
                    new_search.pcr_prob,
                    new_search.pcr_fast_sims,
                ) != (old_s.pcr_prob, old_s.pcr_fast_sims):
                    changes.append(
                        f"sims {old_s.sims} ({old_s.pcr_prob}:{old_s.pcr_fast_sims}) -> "
                        f"{new_search.sims} ({new_search.pcr_prob}:{new_search.pcr_fast_sims})"
                    )
                for fname in (
                    "move_temperature",
                    "sampling_moves",
                    "margin_tau",
                    "s8r12_starts",
                    "dirichlet_epsilon",
                    "micro_solve_empties",
                ):
                    if getattr(new_search, fname) != getattr(old_s, fname):
                        changes.append(
                            f"{fname} {getattr(old_s, fname)!r} -> {getattr(new_search, fname)!r}"
                        )
        except ValueError as err:
            print(
                f"epoch {self.epoch}: ignoring invalid live override rev={ov.rev}: {err}",
                flush=True,
            )
        else:
            self._applied_override = ov
        finally:
            self._applied_override_rev = ov.rev

        if changes:
            print(
                f"epoch {self.epoch}: applied live override rev={ov.rev}: "
                + ", ".join(changes),
                flush=True,
            )
        return search_changed

    def _ingest_loop(self) -> None:
        while not self._stop.is_set():
            try:
                self.ingestor.poll()
                self._poll_override()
                if self.transport.has_stop_signal():
                    self.request_stop("external stop")
                self._update_pause()
            # a failed poll (e.g. a volume reload) is tried again next time, not the run's end
            except (OSError, RuntimeError) as e:
                print(f"shard poll failed: {e!r}", flush=True)
            self._stop.wait(self.settings.ingest_poll_seconds)

    def splice(self, shards: Sequence[StagedShard], data: _EpochData) -> None:
        """Writes `shards` into the replay buffer, counting them taken."""
        if not shards:
            return
        unpacked = concat_unpacked([s.samples for s in shards])
        self.buffer_state = self.splicer.add_batch(self.buffer_state, unpacked)
        positions = len(unpacked.reward)
        self.ratio.ingested(positions)
        self.buffered = min(self.buffered + positions, self.capacity)
        lag = self.version - unpacked.weight_version.astype(np.int64)
        data.positions += positions
        data.lag_sum += float(lag.sum())
        data.lag_max = max(data.lag_max, int(lag.max()))
        data.workers.update(s.worker_id for s in shards)
        data.games += sum(s.games for s in shards)
        data.moves += sum(s.moves for s in shards)
        data.solves += sum(s.solves for s in shards)
        episode_metrics_fn = self.trainer.episode_metrics_fn
        if episode_metrics_fn is not None:
            # each game's outcome, from its first sample (a shard holds its games whole)
            rewards = np.concatenate(
                [
                    s.samples.reward[np.unique(s.samples.game_id, return_index=True)[1]]
                    for s in shards
                ]
            )
            for name, values in jax.vmap(episode_metrics_fn)(
                jnp.asarray(rewards)
            ).items():
                total = float(jnp.sum(values))
                data.episode_sums[name] = data.episode_sums.get(name, 0.0) + total
            data.episode_games += len(rewards)
        self.uncovered.extend(s.relpath for s in shards)

    def intake_metrics(
        self, data: _EpochData, next_idx_before: jax.Array
    ) -> dict[str, Any]:
        """What an epoch took in, under the names train.py logs an epoch's self-play by (see
        `Trainer.collection_metrics` and `Trainer.data_metrics`): `moves` and `episodes` (as
        the shards' headers count them), with actors solving endgames `solve_positions` (the
        positions they solved; which games were solved, for `solve_games` and `solve_draw`,
        shards don't say), `episode_<name>` (of `episode_metrics_fn`, by each
        game's outcome), `buffer_samples` and `buffer_distinct_*`, and `data_*` on the
        positions the epoch spliced (`next_idx_before` is the buffer's before them). The data
        metrics score them with the newest average the learner has, not the older ones the
        actors played them with (`weights_lag` versions behind, on average)."""
        trainer = self.trainer
        distinct, total = trainer.count_distinct_observations(self.buffer_state)
        metrics: dict[str, Any] = {
            "moves": data.moves,
            "episodes": data.games,
            "buffer_samples": total,
            "buffer_distinct_positions": distinct,
            "buffer_distinct_fraction": distinct / jnp.maximum(total, 1),
        }
        if self.search.solve_empties:
            metrics["solve_positions"] = data.solves
        if data.episode_games:
            for name, value in data.episode_sums.items():
                metrics[f"episode_{name}"] = value / data.episode_games
        metrics.update(
            trainer.data_metrics(
                jax.random.fold_in(self.key, _DATA_SALT),
                next_idx_before,
                self.buffer_state,
                self.params,
            )
        )
        return metrics

    def fill(self, steps: int, data: _EpochData) -> bool:
        """Always drains all arrived shards into the replay buffer, waiting until `steps` steps
        are allowed by `passes_per_position` and the buffer holds `min_buffer_positions`. False
        if the learner is told to stop (or times out idle) first."""
        started = time.monotonic()
        try:
            while True:
                if self.apply_pending_override():
                    self._write_control()
                if self.epoch >= self.settings.num_epochs:
                    return False
                self.splice(self.ingestor.take_all(), data)
                needed = max(
                    self.ratio.positions_needed(steps),
                    self.min_buffer_positions - self.buffered,
                )
                if needed <= 0:
                    return True
                timeout = self.settings.idle_timeout_s
                if (
                    timeout is not None
                    and time.monotonic() - self.ingestor.last_arrival > timeout
                ):
                    self.stop_reason = f"no shards for {timeout:g} s"
                    return False
                self.trainer.set_activity(
                    f"epoch {self.epoch}: waiting for {needed} positions"
                )
                if self._stop.wait(min(0.5, self.settings.ingest_poll_seconds)):
                    return False
        finally:
            data.wait_seconds += time.monotonic() - started

    # saving and resuming

    def record(self, path: str, size: int, sha256: str) -> None:
        """Appends `path`'s line to `checkpoints/manifest.jsonl` (see `MANIFEST`), with
        `_weights_lock` held: its path relative to the run's directory on `weights_vol`, its
        size and its sha256, as a whole line, flushed. A copier takes only files listed, so it
        never copies one the volume shows before its bytes have arrived."""
        line = {
            "path": os.path.relpath(path, self.transport.weights_local_path("")),
            "size": size,
            "sha256": sha256,
        }
        with open(os.path.join(self.ckpt_dir, MANIFEST), "a") as f:
            f.write(json.dumps(line) + "\n")
            f.flush()

    def save_weights(
        self, params: Any, epoch: int, directory: str | None = None
    ) -> str:
        """`Trainer.save_weights` (the average's by default), recorded in the manifest and
        committed."""
        with self._weights_lock:
            path = self.trainer.save_weights(params, epoch, directory)
            self.record(path, *_digest(path))
            self.transport.commit_weights()
        return path

    def save_state_due(self) -> bool:
        """Whether a state is saved now, with `epoch` epochs done (see `LearnerSettings`)."""
        return (
            self.epoch % self.settings.save_state_every == 0
            or self.epoch in self.settings.save_state_at
        )

    def save_state(self) -> str:
        """Starts saving the learner's whole state to `checkpoints/state-<epochs>.npz`, once the
        last save is done, and returns its path. Only copying its arrays to host memory holds
        up training; the write goes on in the background (see `_write_state`), and
        `wait_for_save` waits for it. The shards it covers, and those given up on, are deleted
        once it's written."""
        self.wait_for_save()
        parts = {
            "train_state": self.train_state,
            "average": self.average,
            "buffer_state": self.buffer_state,
        }
        if self.long_average is not None:
            parts["long_average"] = self.long_average
        meta = {
            "format": LEARNER_STATE_FORMAT,
            "epoch": self.epoch,
            "averaged": self.averaged,
            "version": self.version,
            "override_rev": self._applied_override_rev,
            "override": self._applied_override.to_dict()
            if self._applied_override is not None
            else None,
            "save_state_seq": self._last_save_state_seq,
            "search": self.search.to_dict(),
            "average_epochs": self.trainer.average_epochs,
            "long_average_epochs": self.trainer.long_average_epochs,
            "passes_per_position": self.settings.passes_per_position,
            "num_epochs": self.settings.num_epochs,
            "ratio": self.ratio.counters(),
            # deleted after the save, and again by a learner resuming from it, in case
            "covered": self.uncovered,
            "monitor_run": self.trainer.monitor.run_id
            if self.trainer.monitor is not None
            else None,
            "config": self.get_config(),
            "leaves": {part: _describe(tree) for part, tree in parts.items()},
        }
        arrays = {
            "meta": np.array(json.dumps(meta, default=str)),
            "key": _host_copy(self.key),
            **{
                f"{part}.{i}": _host_copy(x)
                for part, tree in parts.items()
                for i, x in enumerate(jax.tree.leaves(tree))
            },
        }
        os.makedirs(self.ckpt_dir, exist_ok=True)
        path = os.path.join(self.ckpt_dir, f"state-{self.epoch}.npz")
        prune = self.uncovered + self.ingestor.take_bad()
        self.uncovered = []
        self._saving = self._saver.submit(self._write_state, path, arrays, prune)
        return path

    def _write_state(
        self, path: str, arrays: dict[str, np.ndarray], prune: list[str]
    ) -> str:
        """`save_state`'s background half: writes the arrays aside and hashes them, then with
        `_weights_lock` held renames them into place, records them in the manifest, deletes
        the states `states_kept` lets go and commits; then deletes the shards in `prune`."""
        write_state_arrays(path + ".tmp", arrays)
        size, sha256 = _digest(path + ".tmp")
        with self._weights_lock:
            os.replace(path + ".tmp", path)
            self.record(path, size, sha256)
            periodic = [
                epoch
                for epoch in saved_state_epochs(self.ckpt_dir)
                if epoch not in self.settings.save_state_at
            ]
            for epoch in periodic[: -self.settings.states_kept]:
                os.remove(os.path.join(self.ckpt_dir, f"state-{epoch}.npz"))
            self.transport.commit_weights()
        self.prune_shards(prune)
        return path

    def wait_for_save(self) -> str | None:
        """Waits for the state being saved, if one is; returns its path. Raises what the save
        raised."""
        saving, self._saving = self._saving, None
        return saving.result() if saving is not None else None

    def prune_shards(self, relpaths: list[str]) -> int:
        if not relpaths:
            return 0
        with self._shards_lock:
            deleted = self.transport.delete_shards(relpaths)
            self.transport.commit_shards()
        return deleted

    def _load_part(
        self, saved: SavedState, meta: dict, part: str, template: Any
    ) -> Any:
        expected = _describe(template)
        described = [(p, tuple(s), d) for p, s, d in meta["leaves"][part]]
        if described != expected:
            raise ValueError(
                f"the saved {part} doesn't match this learner's: "
                f"{len(described)} arrays saved, {len(expected)} here"
            )
        return jax.tree.unflatten(
            jax.tree.structure(template),
            [_to_device(saved[f"{part}.{i}"]) for i in range(len(expected))],
        )

    def load_state(self, path: str) -> dict:
        """Loads a state `save_state` saved; returns its metadata. The live override applied
        when it was saved is applied again over this learner's launch settings: Modal starts a
        preempted learner with the arguments the run was launched with."""
        with SavedState(path) as saved:
            meta = json.loads(str(saved["meta"]))
            if meta.get("format") != LEARNER_STATE_FORMAT:
                raise ValueError(
                    f"{path} is a learner state of format {meta.get('format')}, this "
                    f"version reads {LEARNER_STATE_FORMAT}"
                )
            # first: whether there's a longer average to load
            if "long_average_epochs" in meta:
                self.trainer.long_average_epochs = (
                    float(meta["long_average_epochs"])
                    if meta["long_average_epochs"] is not None
                    else None
                )
            train_template = jax.eval_shape(self.trainer.init_train_state)
            self.train_state = self.trainer.with_fixed_hyperparams(
                self._load_part(saved, meta, "train_state", train_template)
            )
            self.average = self._load_part(
                saved, meta, "average", train_template.params
            )
            if self.trainer.long_average_epochs is None:
                self.long_average = None
            elif "long_average" in meta["leaves"]:
                self.long_average = self._load_part(
                    saved, meta, "long_average", train_template.params
                )
            else:
                self.long_average = jax.tree.map(jnp.copy, self.average)
            self.buffer_state = self._load_part(
                saved, meta, "buffer_state", jax.eval_shape(self.init_buffer)
            )
            self.key = _to_device(saved["key"])
        self.epoch = meta["epoch"]
        self.averaged = meta["averaged"]
        self.version = meta["version"]
        self._last_save_state_seq = int(meta.get("save_state_seq", 0))
        # states kept on request stay kept
        self.settings = replace(
            self.settings,
            save_state_at=self.settings.save_state_at
            | set(meta["config"]["distributed"]["save_state_at"]),
        )
        if "search" in meta:
            self.search = SearchConfig.from_dict(meta["search"])
        if "average_epochs" in meta:
            self.trainer.average_epochs = float(meta["average_epochs"])
            os.makedirs(self.trainer.weights_dir, exist_ok=True)
        if "passes_per_position" in meta:
            self.settings = replace(
                self.settings, passes_per_position=float(meta["passes_per_position"])
            )
            self.ratio.passes_per_position = self.settings.passes_per_position
            self.ratio.max_credit_positions = self.epoch_positions
        self.ratio.restore(meta["ratio"])
        if meta.get("override") is not None:
            saved_override = LiveOverride.from_dict(meta["override"])
            # not its search fields: `search` is restored above, and a --sim-schedule step
            # may have changed it since the override
            search_fields = SearchConfig.__dataclass_fields__
            self._pending_override = replace(
                saved_override,
                **{
                    name: None
                    for name in LiveOverride.__dataclass_fields__
                    if name in search_fields
                },
            )
            self._applied_override_rev = 0
            self.apply_pending_override()
            self._applied_override = saved_override
        self._applied_override_rev = int(meta.get("override_rev", 0))
        self.trainer.parent = meta["config"].get("parent")
        return meta

    def init_buffer(self) -> ReplayBufferState:
        return self.trainer.memory_buffer.init(
            1, experience_template(self.trainer.score_targets)
        )

    def branch(self, path: str) -> dict:
        """Continues a `Trainer`'s or `Learner`'s saved state (`state-<epoch>.npz`, or the
        newest in a directory) with this learner's settings; returns its metadata.

        Carried over: the network and its normalization state, the optimizer state (with this
        trainer's injected hyperparameters, e.g. its learning rate: see
        `Trainer.with_fixed_hyperparams`), the weight average and the shadow longer one (if
        this trainer keeps one), the epochs averaged, and the epoch, so the run's metrics go on
        at it and `num_epochs` counts the epochs before the branch too. The replay buffer's
        finished positions, every environment's, held out or not, go into the learner's one
        buffer by age, its newest `capacity` kept (see `EpisodeReplayBuffer.merged`).

        Not carried: games in progress and games waiting for exact solves, with their search
        states (actors start new games), and the run's rng. The ratio's counts start at zero:
        the first epoch waits for an epoch's new positions, as a synchronous epoch plays its
        own before it trains. The state is recorded as the run's parent in its config."""
        path = latest_state_path(path)
        trainer = self.trainer
        with SavedState(path) as saved:
            raw_meta = json.loads(str(saved["meta"]))
            if "buffer_state" in raw_meta.get("leaves", {}):
                if raw_meta.get("format") != LEARNER_STATE_FORMAT:
                    raise ValueError(
                        f"{path} is a learner state of format {raw_meta.get('format')}, this "
                        f"version reads {LEARNER_STATE_FORMAT}"
                    )
                meta = raw_meta
                train_template = jax.eval_shape(trainer.init_train_state)
                train_state = self._load_part(
                    saved, meta, "train_state", train_template
                )
                self.average = self._load_part(
                    saved, meta, "average", train_template.params
                )
                self.averaged = meta["averaged"]
                if trainer.long_average_epochs is None:
                    self.long_average = None
                elif "long_average" in meta["leaves"]:
                    self.long_average = self._load_part(
                        saved, meta, "long_average", train_template.params
                    )
                else:
                    self.long_average = jax.tree.map(jnp.copy, self.average)
                parent_chain = meta.get("config", {}).get("parent")
            else:
                meta = trainer._read_state(path, saved)
                train_state, self.average, self.long_average, self.averaged = (
                    trainer._load_networks(path, saved, meta)
                )
                parent_chain = meta["parent"]
            buffer = saved.replay_buffer(meta)
        self.train_state = trainer.with_fixed_hyperparams(train_state)
        self.buffer_state = self._branched_buffer(path, buffer)
        self.epoch = meta["epoch"]
        self.key = jax.random.PRNGKey(self.settings.seed)
        trainer.parent = {
            "path": os.path.abspath(path),
            "epoch": meta["epoch"],
            "branch": True,
            "monitor_run": meta["monitor_run"],
            "parent": parent_chain,
        }
        print(
            f"branching from {path}: {self.epoch} epochs done, "
            f"{int(jnp.sum(self.buffer_state.populated))} positions in the replay buffer",
            flush=True,
        )
        return meta

    def _branched_buffer(
        self, path: str, saved: ReplayBufferState
    ) -> ReplayBufferState:
        """A saved state's replay buffer (see `branch`) as this learner's, on the device: the
        fields the learner stores, cast to its dtypes (a score the saved run kept and this one
        doesn't is dropped)."""
        merged = EpisodeReplayBuffer(self.capacity).merged(saved)
        template = jax.eval_shape(self.init_buffer)
        fields: dict[str, Any] = {}
        for name in BaseExperience.__dataclass_fields__:
            want = getattr(template.buffer, name)
            have = getattr(merged.buffer, name)
            if want is None:
                fields[name] = None
            elif have is None or have.shape != want.shape:
                shape = "nothing" if have is None else have.shape[2:]
                raise ValueError(
                    f"{path}'s replay buffer {name} is {shape}, this learner's "
                    f"{want.shape[2:]}"
                )
            else:
                fields[name] = have.astype(want.dtype)
        branched = replace(merged, buffer=BaseExperience(**fields))
        return jax.tree.map(_to_device, branched)

    def start(self) -> None:
        """The newest saved state's in `ckpt_dir`, or with none, `branch_from`'s (see
        `branch`), or a new run's. A resumed learner deletes the shards its state covers (in
        case it died before it did), and publishes from the version after the state's,
        `control.json`'s and the newest weights file's."""
        epochs = saved_state_epochs(self.ckpt_dir)
        if epochs:
            path = os.path.join(self.ckpt_dir, f"state-{epochs[-1]}.npz")
            meta = self.load_state(path)
            self.prune_shards(meta["covered"])
            monitor = self.trainer.monitor
            if monitor is not None and monitor.run_id is None:
                monitor.run_id = meta["monitor_run"]
            print(
                f"resuming from {path}: {self.epoch} epochs, weights v{self.version}, "
                f"{self.ratio.positions_ingested} positions taken",
                flush=True,
            )
        elif self.branch_from is not None:
            self.branch(self.branch_from)
        else:
            key = jax.random.PRNGKey(self.settings.seed)
            self.train_state = self.trainer.init_train_state()
            self.average = jax.tree.map(jnp.copy, self.train_state.params)
            self.long_average = (
                jax.tree.map(jnp.copy, self.train_state.params)
                if self.trainer.long_average_epochs is not None
                else None
            )
            self.key = key
            self.buffer_state = self.init_buffer()
        self.buffered = int(
            jnp.sum(self.buffer_state.populated & self.buffer_state.has_reward)
        )
        if not epochs:
            self.search = self.search_for_epoch(self.epoch)
        # pick up any live override already present on shards_vol (e.g. after a resume)
        with self._shards_lock:
            self.transport.reload_shards()
        self._poll_override()
        self.apply_pending_override()
        # no reload: the learner is weights_vol's only writer, so its mount is already current.
        # A learner restarted in another container may find control.json's bytes not yet
        # arrived: the weights files on the volume give the versions published too
        try:
            control = self.transport.get_control()
        except ControlUnreadable as e:
            print(
                f"control.json unreadable, going by the weights files: {e}", flush=True
            )
            control = None
        if control is not None and control.run_id == self.transport.run_id:
            self.version = max(self.version, control.version)
        self.version = max([self.version, *self.published_versions()])
        self.last_publish_epoch = self.epoch
        self.params = self.trainer.average_params(
            self.key, self.buffer_state, self.average, self.train_state.nn_state
        )

    # the loop

    def request_stop(self, reason: str = "asked to stop") -> None:
        """Stops the learner after its current epoch (thread- and signal-safe)."""
        self.stop_reason = self.stop_reason or reason
        self._stop.set()

    def train_epoch(self) -> dict[str, Any]:
        """One epoch: `train_steps_per_epoch` steps, dead channels counted and revived if due,
        the average moved and given its own network state, validation and the average probe if
        due (see `Trainer.validate`). Returns the epoch's metrics."""
        trainer = self.trainer
        steps = trainer.train_steps_per_epoch
        trainer.set_activity(f"epoch {self.epoch}: training")
        started = time.perf_counter()
        train_key, self.key = jax.random.split(self.key)
        if self._compiled_train_epoch is not None:
            self.train_state, train_metrics = self._compiled_train_epoch(
                train_key, self.buffer_state, self.train_state
            )
        else:
            self.train_state, train_metrics = trainer.train_epoch(
                train_key, self.buffer_state, self.train_state, steps
            )
        metrics: dict[str, Any] = {
            k: float(v) for k, v in jax.device_get(train_metrics).items()
        }
        metrics["train_steps_per_s"] = steps / (time.perf_counter() - started)
        self.ratio.trained(steps)
        self.train_state, dead = trainer.tend_dead_channels(
            self.key, self.epoch, self.train_state
        )
        metrics.update(dead)
        self.average, self.long_average, self.averaged = trainer.move_averages(
            self.average, self.long_average, self.averaged, self.train_state.params
        )
        self.params = trainer.average_params(
            self.key, self.buffer_state, self.average, self.train_state.nn_state
        )
        metrics.update(
            trainer.validate(
                self.epoch,
                self.key,
                self.buffer_state,
                self.params,
                self.train_state,
                self.average,
                self.long_average,
                f"epoch {self.epoch}: validation",
            )
        )
        return metrics

    def run(self) -> None:
        """Trains until `num_epochs` epochs are done in all, or it's stopped (`request_stop`,
        SIGTERM/SIGINT in the main thread, or `idle_timeout_s`), then saves its state and tells
        actors to stop. Resumes from the newest saved state in `ckpt_dir` if there is one, else
        branches from `branch_from` if given (see `start`)."""
        handlers = {}
        if threading.current_thread() is threading.main_thread():
            for sig in (signal.SIGTERM, signal.SIGINT):
                handlers[sig] = signal.signal(
                    sig, lambda signum, _: self.request_stop(f"signal {signum}")
                )
        try:
            self._run()
        finally:
            for sig, handler in handlers.items():
                signal.signal(sig, handler)

    def _run(self) -> None:
        self.start()
        trainer, monitor = self.trainer, self.trainer.monitor
        if monitor is not None:
            monitor.start(config=self.get_config(), total=self.settings.num_epochs - 1)
        status = "crashed"
        try:
            if (
                self.epoch < self.settings.num_epochs
                and isinstance(trainer, Trainer)
                and self._compiled_train_epoch is None
            ):
                trainer.set_activity("compiling train_epoch")
                self._compiled_train_epoch = Trainer.train_epoch.lower(
                    trainer,
                    self.key,
                    self.buffer_state,
                    self.train_state,
                    trainer.train_steps_per_epoch,
                ).compile()
            self.publish()
            self._thread = threading.Thread(
                target=self._ingest_loop, name="shard-ingest", daemon=True
            )
            self._thread.start()
            last_read, last_time = self.ingestor.positions_read, time.monotonic()
            dropped = (self.ingestor.dropped_shards, self.ingestor.dropped_positions)
            while self.epoch < self.settings.num_epochs and not self._stop.is_set():
                started = time.perf_counter()
                data = _EpochData()
                next_idx_before = jnp.copy(self.buffer_state.next_idx)
                if not self.fill(trainer.train_steps_per_epoch, data):
                    break
                intake = self.intake_metrics(data, next_idx_before)
                metrics = {**intake, **self.train_epoch()}
                epoch = self.epoch
                epoch_search = self.search
                epoch_hp = injected_hyperparams(self.train_state.opt_state)
                epoch_avg = self.trainer.average_epochs
                epoch_ov_rev = self._applied_override_rev
                self.epoch += 1
                search_changed = False
                if self.epoch < self.settings.num_epochs:
                    for step_epoch, cfg in self._search_schedule:
                        if step_epoch == self.epoch and cfg != self.search:
                            self.search = cfg
                            search_changed = True
                            print(
                                f"epoch {self.epoch}: search schedule -> sims={cfg.sims}, "
                                f"pcr={cfg.pcr_prob}:{cfg.pcr_fast_sims}",
                                flush=True,
                            )
                if self.apply_pending_override():
                    search_changed = True
                if self.publish_due() or search_changed:
                    trainer.set_activity(f"epoch {epoch}: publishing")
                    metrics["publish_seconds"] = self.publish()
                if (
                    self.settings.save_weights_every is not None
                    and epoch % self.settings.save_weights_every == 0
                ):
                    self.save_weights(self.params, epoch)
                if (
                    self.settings.save_raw_every is not None
                    and epoch % self.settings.save_raw_every == 0
                ):
                    raw = (self.train_state.params, self.train_state.nn_state)
                    self.save_weights(raw, epoch, trainer.raw_dir)
                if self._save_state_requested or self.save_state_due():
                    if self._save_state_requested:
                        self._save_state_requested = False
                        self.settings = replace(
                            self.settings,
                            save_state_at=self.settings.save_state_at | {self.epoch},
                        )
                    trainer.set_activity(f"epoch {epoch}: saving the state")
                    self.save_state()
                now = time.monotonic()
                read = self.ingestor.positions_read
                dropped_now = (
                    self.ingestor.dropped_shards,
                    self.ingestor.dropped_positions,
                )
                epoch_metrics: dict[str, Any] = {
                    "passes_per_position_run": self.ratio.passes_per_position_run,
                    "positions_taken": data.positions,
                    "weights_lag": data.lag_sum / max(data.positions, 1),
                    "weights_lag_max": data.lag_max,
                    "ingest_pos_per_s": (read - last_read) / max(now - last_time, 1e-3),
                    "backlog_positions": self.ingestor.staged_positions,
                    "buffer_positions": self.buffered,
                    "active_version": self.version,
                    "selfplay_sims": epoch_search.sims,
                    "selfplay_pcr_fast_sims": epoch_search.pcr_fast_sims,
                    "average_epochs": epoch_avg,
                    "override_rev": epoch_ov_rev,
                    **(
                        {"lr": float(epoch_hp["learning_rate"])}
                        if "learning_rate" in epoch_hp
                        else {}
                    ),
                    **(
                        {"weight_decay": float(epoch_hp["weight_decay"])}
                        if "weight_decay" in epoch_hp
                        else {}
                    ),
                    "paused": int(self.ratio.paused),
                    "actors_seen": len(data.workers),
                    "learner_wait_seconds": data.wait_seconds,
                    "dropped_shards": dropped_now[0] - dropped[0],
                    "dropped_positions": dropped_now[1] - dropped[1],
                    "epoch_seconds": time.perf_counter() - started,
                }
                if data.positions > 0:
                    epoch_metrics["passes_per_position_epoch"] = (
                        trainer.train_steps_per_epoch * trainer.train_batch_size
                    ) / data.positions
                metrics.update(epoch_metrics)
                last_read, last_time, dropped = read, now, dropped_now
                trainer.log_metrics(metrics, epoch)
            if self.epoch >= self.settings.num_epochs:
                self.stop_reason = self.stop_reason or "done"
            status = "finished" if self.stop_reason in (None, "done") else "stopped"
        finally:
            self._stop.set()
            if self._thread is not None:
                self._thread.join()
            try:
                if status == "crashed":
                    # a state being written is whole: let it land
                    try:
                        self.wait_for_save()
                    except OSError as e:
                        print(f"the state being saved failed too: {e!r}", flush=True)
                else:
                    trainer.set_activity("saving the final state")
                    self.wait_for_save()
                    if self.uncovered or self.epoch not in saved_state_epochs(
                        self.ckpt_dir
                    ):
                        self.save_state()
                        self.wait_for_save()
                    self._write_control(stop=True)
                    print(f"learner stopped: {self.stop_reason}", flush=True)
            finally:
                if monitor is not None:
                    monitor.finish(status)


def _host_copy(x: Any) -> np.ndarray:
    """`x` as a numpy array of its own: it outlives `x`, even once `x` is donated."""
    return np.array(_to_host(x), copy=True)


def _digest(path: str) -> tuple[int, str]:
    """`path`'s size and sha256."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 20):
            digest.update(block)
    return os.path.getsize(path), digest.hexdigest()


def saved_state_epochs(ckpt_dir: str | Path) -> list[int]:
    """Epochs of the learner states in `ckpt_dir`, ascending."""
    if not os.path.isdir(ckpt_dir):
        return []
    return sorted(
        int(m.group(1)) for f in os.listdir(ckpt_dir) if (m := _STATE_FILE.fullmatch(f))
    )


__all__ = [
    "ExportWeightsFn",
    "Learner",
    "LearnerSettings",
    "ReplaySplicer",
    "ShardIngestor",
    "StagedShard",
    "experience_template",
    "learner_trainer",
    "saved_state_epochs",
]
