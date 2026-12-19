"""Wire contract shared between distributed actors (donnager-selfplay) and the JAX learner.

See `core/distributed/CONTRACT.md` for the complete cross-repo specification.
"""

from __future__ import annotations

import json
import struct
import time
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import zstandard

SHARD_MAGIC = b"TZS1"
SHARD_SCHEMA = 1
CONTROL_SCHEMA = 1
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
    # Fraction of non-standard actor openings drawn from GGS s8r14 random 14-disc starts
    # (the rest are XOT openings); 0.0 keeps pure XOT.
    s8r14_starts: float = 0.0
    # Actor-side exact endgame solving (solve_empties == 0 disables)
    solve_empties: int = 0
    solve_stop_high: int = 12
    solve_stop_low: int = 6
    solve_balance_parity: bool = True
    solve_past_labels: str = "outcome"
    solve_exact: bool = False
    # What MCTS backs up: "wdl" (value head on [-1, 1]) or "margin" (expected final disc margin
    # on [-64, 64] with parent-centred PUCT scaled by margin_tau discs)
    search_value: str = "wdl"
    margin_tau: float = 8.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SearchConfig:
        return cls(**{k: data[k] for k in cls.__dataclass_fields__ if k in data})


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
