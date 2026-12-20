"""Distributed actor-learner training primitives (wire contract, shards, transport)."""

from core.distributed.contract import (
    MARGIN_UNKNOWN,
    SAMPLE_BYTES,
    SAMPLE_DTYPE,
    SHARD_MAGIC,
    Control,
    ControlUnreadable,
    SearchConfig,
    ShardMeta,
    SimScheduleEntry,
    UnpackedSamples,
    WorkerStatus,
    decode_shard,
    encode_shard,
    parse_sim_schedule,
    resolve_sim_schedule,
    unpack_samples,
    weights_relpath,
)
from core.distributed.transport import (
    LocalDirTransport,
    ModalVolumeTransport,
    Transport,
)

__all__ = [
    "MARGIN_UNKNOWN",
    "SAMPLE_BYTES",
    "SAMPLE_DTYPE",
    "SHARD_MAGIC",
    "Control",
    "ControlUnreadable",
    "LocalDirTransport",
    "ModalVolumeTransport",
    "SearchConfig",
    "ShardMeta",
    "SimScheduleEntry",
    "Transport",
    "UnpackedSamples",
    "WorkerStatus",
    "decode_shard",
    "encode_shard",
    "parse_sim_schedule",
    "resolve_sim_schedule",
    "unpack_samples",
    "weights_relpath",
]
