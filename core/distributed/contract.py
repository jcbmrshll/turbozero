"""Wire contract shared between distributed actors (donnager-selfplay) and the JAX learner.

See `core/distributed/CONTRACT.md` for the complete cross-repo specification.
"""

from __future__ import annotations

import json
import math
import struct
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field, replace
from typing import Any

import numpy as np
import zstandard

SHARD_MAGIC = b"TZS1"
SHARD_SCHEMA = 1
CONTROL_SCHEMA = 1
OVERRIDE_SCHEMA = 1
SAMPLE_BYTES = 304
# Sentinel in SelfplaySample.margin when only WDL outcome is known (WDL-only solve).
MARGIN_UNKNOWN = -128

# Exact little-endian C ABI layout of `SelfplaySample` (304 bytes, 8-byte aligned, zero implicit padding).
SAMPLE_DTYPE = np.dtype(
    [
        ("me_bits", "<u8"),
        ("opp_bits", "<u8"),
        ("legal_squares", "<u8"),
        ("visits", "<u4", (65,)),
        ("root_q", "<f4"),
        ("weight_version", "<u4"),
        ("game_id", "<u4"),
        ("legal_pass", "u1"),
        ("outcome", "i1"),
        ("margin", "i1"),
        ("cur_player", "u1"),
        ("ply", "u1"),
        ("_pad", "u1", (3,)),
    ],
    align=False,
)
assert SAMPLE_DTYPE.itemsize == SAMPLE_BYTES, (
    f"SAMPLE_DTYPE size {SAMPLE_DTYPE.itemsize} != {SAMPLE_BYTES}"
)

_BIT_SHIFTS = np.arange(64, dtype=np.uint64)


def weights_relpath(version: int) -> str:
    """Canonical relative path of quantized weights version `version` inside a run."""
    if version < 1:
        raise ValueError(f"weight version must be >= 1, got {version}")
    return f"weights/v{version:06d}-native.npz"


@dataclass(frozen=True)
class SearchConfig:
    """Self-play settings published in `control.json` for actors: a synchronous run's (see
    examples/othello/train.py's `add_selfplay_args`), each a field of donnager's
    `SelfplayConfig` too (see `core.distributed.actor.c_config`). A new setting is a field here
    and there, and its native implementation."""

    sims: int = 128
    # playout cap randomization: a move's chance of a full search (1: every move), and a fast
    # search's iterations; only full searches' positions are stored, their roots noised
    pcr_prob: float = 1.0
    pcr_fast_sims: int = 0
    dirichlet_alpha: float = 0.3
    dirichlet_epsilon: float = 0.25
    sampling_moves: int = 20
    # KataGo's decaying move temperature instead of sampling_moves, "EARLY:LATE:HALFLIFE:START"
    # (see `core.training.exploration.MoveTemperature`); None for none
    move_temperature: str | None = None
    # KataGo's forced playouts' k at full searches' roots (0: none)
    forced_playouts: float = 0.0
    # the stored policy target: "visits", or "pruned-visits" (KataGo's policy target pruning,
    # see `core.evaluators.mcts.policy_targets.PrunedVisitCounts`)
    policy_target: str = "visits"
    c_init: float = 1.25
    prior_temperature: float = 1.0
    fpu: str = "-1"
    root_fpu: str | None = None
    standard_starts: float = 0.0
    s8r12_starts: float = 0.0
    # Optional custom bitboard openings .npz (me: uint64, opp: uint64, ply: uint8) inside the
    # run's weights directory, used in place of XOT for the (1 - s8r12_starts) non-standard share
    openings_file: str | None = None
    # Actor-side exact endgame solving (solve_empties == 0 disables)
    solve_empties: int = 0
    solve_stop_high: int = 12
    solve_stop_low: int = 6
    solve_balance_parity: bool = True
    solve_past_labels: str = "outcome"
    solve_exact: bool = False
    # Exact bitboard leaf micro-solving inside native self-play MCTS (0..=12; 0 disables)
    micro_solve_empties: int = 0
    # What MCTS backs up: "wdl" (value head on [-1, 1]) or "margin" (expected final disc margin
    # on [-64, 64] with parent-centred PUCT scaled by margin_tau discs)
    search_value: str = "wdl"
    margin_tau: float = 8.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SearchConfig:
        return cls(**{k: data[k] for k in cls.__dataclass_fields__ if k in data})


@dataclass(frozen=True)
class SimScheduleEntry:
    """One step of `--sim-schedule`: starting at `epoch`, switch actors to `sims` (and
    optional playout-cap settings `pcr_prob` / `pcr_fast_sims`)."""

    epoch: int
    sims: int
    pcr_fast_sims: int | None = None
    pcr_prob: float | None = None


def parse_sim_schedule(text: str) -> tuple[SimScheduleEntry, ...]:
    """Parses `--sim-schedule`, comma-separated `EPOCH:SIMS`, `EPOCH:SIMS:FAST`, or
    `EPOCH:SIMS:PROB:FAST` entries in strictly increasing epoch order."""
    raw = text.strip()
    if not raw:
        return ()
    entries: list[SimScheduleEntry] = []
    prev_epoch = -1
    for item in raw.split(","):
        item = item.strip()
        if not item:
            raise ValueError(f"empty entry in sim schedule {text!r}")
        parts = item.split(":")
        if len(parts) not in (2, 3, 4):
            raise ValueError(
                f"sim schedule entry {item!r}: expected EPOCH:SIMS, EPOCH:SIMS:FAST, "
                "or EPOCH:SIMS:PROB:FAST"
            )
        try:
            epoch = int(parts[0])
            sims = int(parts[1])
            if len(parts) == 2:
                prob, fast = None, None
            elif len(parts) == 3:
                prob, fast = None, int(parts[2])
            else:
                prob, fast = float(parts[2]), int(parts[3])
        except ValueError as err:
            raise ValueError(f"sim schedule entry {item!r}: {err}") from err
        if epoch < 0:
            raise ValueError(f"sim schedule entry {item!r}: epoch must be >= 0")
        if epoch <= prev_epoch:
            raise ValueError(
                f"sim schedule epochs must be strictly increasing, got {epoch} after {prev_epoch}"
            )
        if sims < 1:
            raise ValueError(f"sim schedule entry {item!r}: sims must be >= 1")
        if prob is not None and not (0.0 < prob <= 1.0 and math.isfinite(prob)):
            raise ValueError(f"sim schedule entry {item!r}: prob must be in (0, 1]")
        if fast is not None:
            if fast < 0 or fast >= sims:
                raise ValueError(
                    f"sim schedule entry {item!r}: fast sims must be in [0, {sims - 1}]"
                )
            if prob is not None:
                if prob == 1.0 and fast > 0:
                    raise ValueError(
                        f"sim schedule entry {item!r}: prob=1.0 requires fast=0"
                    )
                if prob < 1.0 and fast == 0:
                    raise ValueError(
                        f"sim schedule entry {item!r}: prob<1.0 requires fast>=1"
                    )
        entries.append(SimScheduleEntry(epoch, sims, pcr_fast_sims=fast, pcr_prob=prob))
        prev_epoch = epoch
    return tuple(entries)


def resolve_sim_schedule(
    base: SearchConfig, entries: Sequence[SimScheduleEntry]
) -> tuple[tuple[int, SearchConfig], ...]:
    """Resolves `entries` against `base` into `(epoch, SearchConfig)` pairs.

    - `EPOCH:SIMS` keeps `base.pcr_prob`; if `base` uses PCR (`pcr_prob < 1` and
      `pcr_fast_sims > 0`), `pcr_fast_sims` scales proportionally to `sims / base.sims`
      (clamped to `[1, sims - 1]`).
    - `EPOCH:SIMS:0` disables PCR (`pcr_prob=1.0, pcr_fast_sims=0`).
    - `EPOCH:SIMS:FAST` (with `FAST > 0`) keeps `base.pcr_prob` (requires `base.pcr_prob < 1`).
    - `EPOCH:SIMS:PROB:FAST` sets both explicitly.
    """
    resolved: list[tuple[int, SearchConfig]] = []
    for entry in entries:
        if entry.pcr_prob is not None:
            prob = entry.pcr_prob
            fast = 0 if entry.pcr_fast_sims is None else entry.pcr_fast_sims
        elif entry.pcr_fast_sims is not None:
            if entry.pcr_fast_sims == 0:
                prob, fast = 1.0, 0
            else:
                if base.pcr_prob >= 1.0:
                    raise ValueError(
                        f"sim schedule epoch {entry.epoch}: fast={entry.pcr_fast_sims} "
                        "requires --playout-cap or explicit EPOCH:SIMS:PROB:FAST"
                    )
                prob, fast = base.pcr_prob, entry.pcr_fast_sims
        elif base.pcr_prob < 1.0 and base.pcr_fast_sims > 0:
            prob = base.pcr_prob
            if entry.sims < 2:
                raise ValueError(
                    f"sim schedule epoch {entry.epoch}: sims={entry.sims} too small for PCR "
                    "(pass EPOCH:SIMS:0 to disable PCR)"
                )
            scaled = round(entry.sims * base.pcr_fast_sims / max(base.sims, 1))
            fast = min(entry.sims - 1, max(1, scaled))
        else:
            prob, fast = 1.0, 0
        resolved.append(
            (
                entry.epoch,
                replace(base, sims=entry.sims, pcr_prob=prob, pcr_fast_sims=fast),
            )
        )
    return tuple(resolved)


class ControlUnreadable(Exception):
    """`control.json` is there but can't be read: empty, holding NULs or not JSON. Modal's
    volumes can show a file at its final size before its bytes have arrived, to any reader but
    the container that wrote it, so a reader waits for the next pass rather than taking the run
    to have no control (which would reset its version)."""


@dataclass(frozen=True)
class Control:
    """Learner-published run state (`control.json` on `weights_vol`)."""

    run_id: str
    version: int = 0
    weights_path: str | None = None
    paused: bool = False
    stop: bool = False
    updated_at: float = field(default_factory=time.time)
    search: SearchConfig = field(default_factory=SearchConfig)
    schema: int = CONTROL_SCHEMA

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["search"] = self.search.to_dict()
        return d

    def to_bytes(self) -> bytes:
        return json.dumps(self.to_dict(), sort_keys=True, indent=2).encode("utf-8")

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Control:
        schema = int(data.get("schema", 1))
        if schema != CONTROL_SCHEMA:
            raise ValueError(f"unsupported control schema {schema} != {CONTROL_SCHEMA}")
        return cls(
            run_id=str(data["run_id"]),
            version=int(data.get("version", 0)),
            weights_path=data.get("weights_path"),
            paused=bool(data.get("paused", False)),
            stop=bool(data.get("stop", False)),
            updated_at=float(data.get("updated_at", 0.0)),
            search=SearchConfig.from_dict(data.get("search", {})),
            schema=schema,
        )

    @classmethod
    def from_bytes(cls, raw: bytes) -> Control:
        return cls.from_dict(json.loads(raw.decode("utf-8")))


@dataclass(frozen=True)
class LiveOverride:
    """External hot-config override written to `override.json` on `shards_vol` by
    `modal_dist.py set` and applied by the learner at the next epoch boundary.

    `override.json` is cumulative: `rev` increases monotonically on every edit and every
    non-None field carries the latest requested value (so rapid edits before the next epoch
    never clobber earlier fields, and a resumed learner always catches up).
    """

    rev: int
    updated_at: float = field(default_factory=time.time)
    # Learner / optimizer hyperparams (zero XLA recompile)
    lr: float | None = None
    weight_decay: float | None = None
    average_epochs: float | None = None
    # 0.0 disables the shadow longer average; >= 1.0 sets it explicitly; None auto-scales
    # 4 * average_epochs when average_epochs changes and a long average is already active
    long_average_epochs: float | None = None
    passes_per_position: float | None = None
    num_epochs: int | None = None
    save_state_every: int | None = None
    # Monotonic counter bumped by `modal_dist.py set --save-state`: triggers a kept
    # `state-<epoch>.npz` snapshot at the end of the current epoch (never pruned).
    save_state_seq: int | None = None
    # Self-play search overrides (applied onto current SearchConfig; triggers immediate
    # control.json update + zero-restart actor engine swap)
    sims: int | None = None
    pcr_prob: float | None = None
    pcr_fast_sims: int | None = None
    # "" clears move_temperature to None; a valid "EARLY:LATE:HALFLIFE:START" sets it
    move_temperature: str | None = None
    sampling_moves: int | None = None
    margin_tau: float | None = None
    s8r12_starts: float | None = None
    dirichlet_epsilon: float | None = None
    micro_solve_empties: int | None = None
    schema: int = OVERRIDE_SCHEMA

    def __post_init__(self) -> None:
        if self.rev < 1:
            raise ValueError(f"override rev must be >= 1, got {self.rev}")
        if self.lr is not None and not (self.lr > 0.0 and math.isfinite(self.lr)):
            raise ValueError(f"override lr must be positive finite, got {self.lr}")
        if self.weight_decay is not None and not (
            self.weight_decay >= 0.0 and math.isfinite(self.weight_decay)
        ):
            raise ValueError(
                f"override weight_decay must be >= 0 finite, got {self.weight_decay}"
            )
        if self.average_epochs is not None and not (
            self.average_epochs >= 1.0 and math.isfinite(self.average_epochs)
        ):
            raise ValueError(
                f"override average_epochs must be >= 1, got {self.average_epochs}"
            )
        if self.long_average_epochs is not None and not (
            math.isfinite(self.long_average_epochs)
            and (self.long_average_epochs == 0.0 or self.long_average_epochs >= 1.0)
        ):
            raise ValueError(
                "override long_average_epochs must be 0 or >= 1, "
                f"got {self.long_average_epochs}"
            )
        if self.passes_per_position is not None and not (
            self.passes_per_position > 0.0 and math.isfinite(self.passes_per_position)
        ):
            raise ValueError(
                "override passes_per_position must be positive finite, "
                f"got {self.passes_per_position}"
            )
        if self.num_epochs is not None and self.num_epochs < 1:
            raise ValueError(f"override num_epochs must be >= 1, got {self.num_epochs}")
        if self.save_state_every is not None and self.save_state_every < 1:
            raise ValueError(
                f"override save_state_every must be >= 1, got {self.save_state_every}"
            )
        if self.save_state_seq is not None and self.save_state_seq < 1:
            raise ValueError(
                f"override save_state_seq must be >= 1, got {self.save_state_seq}"
            )
        if self.sims is not None and self.sims < 1:
            raise ValueError(f"override sims must be >= 1, got {self.sims}")
        if self.pcr_prob is not None and not (
            0.0 < self.pcr_prob <= 1.0 and math.isfinite(self.pcr_prob)
        ):
            raise ValueError(
                f"override pcr_prob must be in (0, 1], got {self.pcr_prob}"
            )
        if self.pcr_fast_sims is not None and self.pcr_fast_sims < 0:
            raise ValueError(
                f"override pcr_fast_sims must be >= 0, got {self.pcr_fast_sims}"
            )
        if self.move_temperature is not None and self.move_temperature != "":
            _validate_move_temperature(self.move_temperature)
        if self.sampling_moves is not None and self.sampling_moves < 0:
            raise ValueError(
                f"override sampling_moves must be >= 0, got {self.sampling_moves}"
            )
        if self.margin_tau is not None and not (
            self.margin_tau > 0.0 and math.isfinite(self.margin_tau)
        ):
            raise ValueError(
                f"override margin_tau must be positive finite, got {self.margin_tau}"
            )
        if self.s8r12_starts is not None and not (
            0.0 <= self.s8r12_starts <= 1.0 and math.isfinite(self.s8r12_starts)
        ):
            raise ValueError(
                f"override s8r12_starts must be in [0, 1], got {self.s8r12_starts}"
            )
        if self.dirichlet_epsilon is not None and not (
            0.0 <= self.dirichlet_epsilon <= 1.0
            and math.isfinite(self.dirichlet_epsilon)
        ):
            raise ValueError(
                "override dirichlet_epsilon must be in [0, 1], "
                f"got {self.dirichlet_epsilon}"
            )
        if self.micro_solve_empties is not None and not (
            0 <= self.micro_solve_empties <= 12
        ):
            raise ValueError(
                "override micro_solve_empties must be in 0..12, "
                f"got {self.micro_solve_empties}"
            )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_bytes(self) -> bytes:
        return json.dumps(self.to_dict(), sort_keys=True, indent=2).encode("utf-8")

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LiveOverride:
        schema = int(data.get("schema", 1))
        if schema != OVERRIDE_SCHEMA:
            raise ValueError(
                f"unsupported override schema {schema} != {OVERRIDE_SCHEMA}"
            )
        return cls(**{k: data[k] for k in cls.__dataclass_fields__ if k in data})

    @classmethod
    def from_bytes(cls, raw: bytes) -> LiveOverride:
        return cls.from_dict(json.loads(raw.decode("utf-8")))


def _validate_move_temperature(spec: str) -> None:
    parts = spec.split(":")
    if len(parts) != 4:
        raise ValueError(
            f"move_temperature {spec!r}: expected EARLY:LATE:HALFLIFE:START"
        )
    early, late, halflife, start = (
        float(parts[0]),
        float(parts[1]),
        float(parts[2]),
        int(parts[3]),
    )
    if not (
        math.isfinite(early)
        and math.isfinite(late)
        and math.isfinite(halflife)
        and early >= 0.0
        and late >= 0.0
        and halflife > 0.0
        and start >= 0
    ):
        raise ValueError(f"invalid move_temperature {spec!r}")


def apply_search_override(base: SearchConfig, override: LiveOverride) -> SearchConfig:
    """Applies `override`'s self-play search fields onto `base`, validating the result.

    If `override.sims` changes while `override.pcr_prob` and `override.pcr_fast_sims` are
    both None and `base` uses PCR (`pcr_prob < 1` and `pcr_fast_sims > 0`), `pcr_fast_sims`
    scales proportionally to `sims / base.sims` (matching `resolve_sim_schedule`).
    """
    sims = base.sims if override.sims is None else override.sims
    if override.pcr_prob is None and override.pcr_fast_sims is None:
        pcr_prob = base.pcr_prob
        if (
            override.sims is not None
            and override.sims != base.sims
            and base.pcr_prob < 1.0
            and base.pcr_fast_sims > 0
        ):
            if sims < 2:
                raise ValueError(
                    f"sims={sims} too small for active PCR (pass pcr_prob=1.0, pcr_fast_sims=0)"
                )
            scaled = round(sims * base.pcr_fast_sims / max(base.sims, 1))
            pcr_fast_sims = min(sims - 1, max(1, scaled))
        else:
            pcr_fast_sims = base.pcr_fast_sims
    else:
        pcr_prob = base.pcr_prob if override.pcr_prob is None else override.pcr_prob
        pcr_fast_sims = (
            base.pcr_fast_sims
            if override.pcr_fast_sims is None
            else override.pcr_fast_sims
        )
    if pcr_prob == 1.0 and pcr_fast_sims > 0:
        raise ValueError("pcr_prob=1.0 requires pcr_fast_sims=0")
    if pcr_prob < 1.0 and pcr_fast_sims <= 0:
        raise ValueError("pcr_prob<1.0 requires pcr_fast_sims>=1")
    if pcr_fast_sims >= sims:
        raise ValueError(f"pcr_fast_sims ({pcr_fast_sims}) must be < sims ({sims})")

    move_temp = base.move_temperature
    if override.move_temperature is not None:
        move_temp = (
            None if override.move_temperature == "" else override.move_temperature
        )

    return replace(
        base,
        sims=sims,
        pcr_prob=pcr_prob,
        pcr_fast_sims=pcr_fast_sims,
        move_temperature=move_temp,
        sampling_moves=(
            base.sampling_moves
            if override.sampling_moves is None
            else override.sampling_moves
        ),
        margin_tau=(
            base.margin_tau if override.margin_tau is None else override.margin_tau
        ),
        s8r12_starts=(
            base.s8r12_starts
            if override.s8r12_starts is None
            else override.s8r12_starts
        ),
        dirichlet_epsilon=(
            base.dirichlet_epsilon
            if override.dirichlet_epsilon is None
            else override.dirichlet_epsilon
        ),
        micro_solve_empties=(
            base.micro_solve_empties
            if override.micro_solve_empties is None
            else override.micro_solve_empties
        ),
    )


def merge_override(prev: LiveOverride | None, **changes: Any) -> LiveOverride:
    """Merges non-None `changes` onto `prev` (if any) and increments `rev`."""
    base = prev.to_dict() if prev is not None else {}
    base.pop("schema", None)
    base["rev"] = (prev.rev if prev is not None else 0) + 1
    base["updated_at"] = time.time()
    for k, v in changes.items():
        if v is not None:
            base[k] = v
    return LiveOverride(**base)


@dataclass(frozen=True)
class WorkerStatus:
    """Periodic actor heartbeat written to `workers/<worker_id>.json` on `shards_vol`."""

    worker_id: str
    cpu_model: str
    isa: list[str]
    threads: int
    weight_version: int
    evals_per_s: float
    games_per_s: float
    samples_per_s: float
    total_evals: int
    total_games: int
    total_samples: int
    paused: bool = False
    ts: float = field(default_factory=time.time)
    # when the worker's container started (seconds since the epoch), for what it has cost
    container_started: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_bytes(self) -> bytes:
        return json.dumps(self.to_dict(), sort_keys=True).encode("utf-8")

    @classmethod
    def from_bytes(cls, raw: bytes) -> WorkerStatus:
        data = json.loads(raw.decode("utf-8"))
        return cls(**{k: data[k] for k in cls.__dataclass_fields__ if k in data})


@dataclass(frozen=True)
class ShardMeta:
    """Metadata header stored at the front of a `.tzs.zst` game shard."""

    worker_id: str
    seq: int
    num_samples: int
    num_games: int
    num_moves: int
    num_evals: int
    elapsed_s: float
    cpu_model: str = ""
    # positions the engine solved exactly while playing the shard's games
    num_solves: int = 0
    created_at: float = field(default_factory=time.time)
    schema: int = SHARD_SCHEMA

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ShardMeta:
        schema = int(data.get("schema", 1))
        if schema != SHARD_SCHEMA:
            raise ValueError(f"unsupported shard schema {schema} != {SHARD_SCHEMA}")
        return cls(**{k: data[k] for k in cls.__dataclass_fields__ if k in data})


def encode_shard(
    meta: ShardMeta,
    samples: np.ndarray,
    *,
    zstd_level: int = 3,
) -> bytes:
    """Serializes `(meta, samples)` to `.tzs.zst` wire bytes."""
    arr = np.ascontiguousarray(samples, dtype=SAMPLE_DTYPE)
    if arr.ndim != 1:
        raise ValueError(f"samples must be 1-D, got shape {arr.shape}")
    if len(arr) != meta.num_samples:
        raise ValueError(
            f"meta.num_samples ({meta.num_samples}) != len(samples) ({len(arr)})"
        )
    header = json.dumps(meta.to_dict(), separators=(",", ":")).encode("utf-8")
    compressed = zstandard.ZstdCompressor(level=zstd_level).compress(arr.tobytes())
    return SHARD_MAGIC + struct.pack("<I", len(header)) + header + compressed


def decode_shard(data: bytes) -> tuple[ShardMeta, np.ndarray]:
    """Deserializes `.tzs.zst` wire bytes back to `(ShardMeta, samples)`."""
    if len(data) < 8 or data[:4] != SHARD_MAGIC:
        raise ValueError("invalid shard magic header")
    (header_len,) = struct.unpack("<I", data[4:8])
    body_offset = 8 + header_len
    if body_offset > len(data):
        raise ValueError("truncated shard header")
    meta = ShardMeta.from_dict(json.loads(data[8:body_offset].decode("utf-8")))
    raw = zstandard.ZstdDecompressor().decompress(data[body_offset:])
    expected = meta.num_samples * SAMPLE_BYTES
    if len(raw) != expected:
        raise ValueError(
            f"decompressed shard size {len(raw)} != expected {expected} "
            f"({meta.num_samples} samples)"
        )
    samples = np.frombuffer(raw, dtype=SAMPLE_DTYPE).copy()
    return meta, samples


@dataclass(frozen=True)
class UnpackedSamples:
    """Dense NumPy arrays ready to splice into `EpisodeReplayBuffer` (`BaseExperience`)."""

    observation_nn: np.ndarray  # (N, 8, 8, 2) bool
    policy_mask: np.ndarray  # (N, 65) bool
    policy_weights: np.ndarray  # (N, 65) float32, sums to 1 over legal moves
    reward: np.ndarray  # (N, 2) float32, [black, white]
    score: np.ndarray  # (N, 2) float32, [black, white] final disc margin
    cur_player_id: np.ndarray  # (N,) int32, 0=Black, 1=White
    search_value: np.ndarray  # (N,) float32, root_q for player to move
    weight_version: np.ndarray  # (N,) int32
    game_id: np.ndarray  # (N,) uint32
    ply: np.ndarray  # (N,) uint8


def _unpack_bits64(bits: np.ndarray) -> np.ndarray:
    """(N,) uint64 bitboards -> (N, 64) bool, bit `sq` at index `sq`."""
    return ((bits[:, None] >> _BIT_SHIFTS[None, :]) & np.uint64(1)).astype(bool)


def unpack_samples(samples: np.ndarray) -> UnpackedSamples:
    """Vectorized unpack of `SAMPLE_DTYPE` structs into `BaseExperience`-compatible arrays."""
    arr = np.asarray(samples, dtype=SAMPLE_DTYPE)
    n = len(arr)

    me = _unpack_bits64(arr["me_bits"]).reshape(n, 8, 8)
    opp = _unpack_bits64(arr["opp_bits"]).reshape(n, 8, 8)
    obs = np.stack([me, opp], axis=-1)

    legal_sq = _unpack_bits64(arr["legal_squares"])
    legal_pass = arr["legal_pass"].astype(bool)[:, None]
    policy_mask = np.concatenate([legal_sq, legal_pass], axis=1)

    visits = arr["visits"].astype(np.float32)
    visits = np.where(policy_mask, visits, 0.0)
    totals = visits.sum(axis=1, keepdims=True)
    # Fallback to uniform over legal moves if visits are all zero (defensive)
    legal_cnt = np.maximum(
        policy_mask.sum(axis=1, keepdims=True).astype(np.float32), 1.0
    )
    policy_weights = np.where(
        totals > 0.0,
        visits / np.maximum(totals, 1.0),
        policy_mask.astype(np.float32) / legal_cnt,
    ).astype(np.float32)

    cur = arr["cur_player"].astype(np.int32)
    # outcome and margin are stored from player-to-move's perspective;
    # BaseExperience.reward and .score are indexed by [player_0 (Black), player_1 (White)].
    outcome_me = arr["outcome"].astype(np.float32)
    raw_margin = arr["margin"]
    margin_me = np.where(
        raw_margin == MARGIN_UNKNOWN, np.nan, raw_margin.astype(np.float32)
    ).astype(np.float32)
    sign_black = np.where(cur == 0, 1.0, -1.0).astype(np.float32)
    black_reward = outcome_me * sign_black
    black_score = margin_me * sign_black
    reward = np.stack([black_reward, -black_reward], axis=-1)
    score = np.stack([black_score, -black_score], axis=-1)

    return UnpackedSamples(
        observation_nn=obs,
        policy_mask=policy_mask,
        policy_weights=policy_weights,
        reward=reward,
        score=score,
        cur_player_id=cur,
        search_value=arr["root_q"].astype(np.float32),
        weight_version=arr["weight_version"].astype(np.int32),
        game_id=arr["game_id"].astype(np.uint32),
        ply=arr["ply"].astype(np.uint8),
    )
