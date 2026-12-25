"""Tests for the actor-learner wire contract, shard codec, and Transport."""

from pathlib import Path

import numpy as np
import pytest

from core.distributed import (
    MARGIN_UNKNOWN,
    SAMPLE_BYTES,
    SAMPLE_DTYPE,
    Control,
    LocalDirTransport,
    ModalVolumeTransport,
    SearchConfig,
    ShardMeta,
    WorkerStatus,
    decode_shard,
    encode_shard,
    unpack_samples,
    weights_relpath,
)


def test_sample_dtype_matches_c_abi_layout():
    assert SAMPLE_DTYPE.itemsize == SAMPLE_BYTES == 304
    expected_offsets = {
        "me_bits": 0,
        "opp_bits": 8,
        "legal_squares": 16,
        "visits": 24,
        "root_q": 284,
        "weight_version": 288,
        "game_id": 292,
        "legal_pass": 296,
        "outcome": 297,
        "margin": 298,
        "cur_player": 299,
        "ply": 300,
        "_pad": 301,
    }
    fields = SAMPLE_DTYPE.fields
    assert fields is not None
    offsets = {str(name): spec[1] for name, spec in fields.items()}
    for field_name, offset in expected_offsets.items():
        assert offsets[field_name] == offset


def test_shard_roundtrip_and_compression():
    n = 128
    samples = np.zeros(n, dtype=SAMPLE_DTYPE)
    samples["me_bits"] = np.uint64((1 << 28) | (1 << 35))
    samples["opp_bits"] = np.uint64((1 << 27) | (1 << 36))
    samples["legal_squares"] = np.uint64((1 << 19) | (1 << 26) | (1 << 37) | (1 << 44))
    samples["visits"][:, 19] = 40
    samples["visits"][:, 26] = 30
    samples["visits"][:, 37] = 38
    samples["visits"][:, 44] = 20
    samples["root_q"] = np.linspace(-0.5, 0.5, n, dtype=np.float32)
    samples["weight_version"] = 7
    samples["game_id"] = np.arange(n, dtype=np.uint32) // 10
    samples["outcome"] = 1
    samples["margin"] = 12
    samples["cur_player"] = (np.arange(n) % 2).astype(np.uint8)
    samples["ply"] = (np.arange(n) % 52).astype(np.uint8)

    meta = ShardMeta(
        worker_id="w-01",
        seq=3,
        num_samples=n,
        num_games=13,
        num_moves=512,
        num_evals=29184,
        elapsed_s=10.5,
        cpu_model="AuthenticAMD-25-17",
    )
    blob = encode_shard(meta, samples)
    meta2, samples2 = decode_shard(blob)
    assert meta2 == meta
    assert np.array_equal(samples2, samples)
    # Mostly-zero visit arrays compress tightly
    assert len(blob) < n * 80


def test_unpack_samples_bitboards_and_player_signs():
    samples = np.zeros(2, dtype=SAMPLE_DTYPE)
    # Sample 0: Black to move (cur_player=0), standard Othello start, Black wins by +10
    samples[0]["me_bits"] = (1 << 28) | (1 << 35)
    samples[0]["opp_bits"] = (1 << 27) | (1 << 36)
    samples[0]["legal_squares"] = (1 << 19) | (1 << 26) | (1 << 37) | (1 << 44)
    samples[0]["legal_pass"] = 0
    samples[0]["visits"][19] = 75
    samples[0]["visits"][26] = 25
    samples[0]["visits"][0] = 999  # illegal move must be masked out
    samples[0]["root_q"] = 0.25
    samples[0]["outcome"] = 1
    samples[0]["margin"] = 10
    samples[0]["cur_player"] = 0
    samples[0]["weight_version"] = 5

    # Sample 1: White to move (cur_player=1), pass-only position, White loses by -6
    samples[1]["me_bits"] = 1 << 0
    samples[1]["opp_bits"] = 1 << 63
    samples[1]["legal_squares"] = 0
    samples[1]["legal_pass"] = 1
    samples[1]["visits"][64] = 10
    samples[1]["root_q"] = -0.8
    samples[1]["outcome"] = -1
    samples[1]["margin"] = -6
    samples[1]["cur_player"] = 1
    samples[1]["weight_version"] = 6

    u = unpack_samples(samples)
    assert u.observation_nn.shape == (2, 8, 8, 2)
    assert u.observation_nn.dtype == bool
    # Standard Othello start: e4=(3,4)=28, d5=(4,3)=35
    assert u.observation_nn[0, 3, 4, 0] and u.observation_nn[0, 4, 3, 0]
    assert u.observation_nn[0, 3, 3, 1] and u.observation_nn[0, 4, 4, 1]
    assert u.observation_nn[0].sum() == 4
    # Legal mask & normalized policy (illegal square 0 zeroed out)
    assert u.policy_mask[0, [19, 26, 37, 44]].all()
    assert u.policy_mask[0].sum() == 4
    assert np.isclose(u.policy_weights[0, 19], 0.75)
    assert np.isclose(u.policy_weights[0, 26], 0.25)
    assert u.policy_weights[0, 0] == 0.0
    # Pass-only position
    assert u.policy_mask[1, 64] and u.policy_mask[1].sum() == 1
    assert np.isclose(u.policy_weights[1, 64], 1.0)
    # Rewards & scores indexed as [Black, White]
    assert np.allclose(u.reward[0], [1.0, -1.0])
    assert np.allclose(u.score[0], [10.0, -10.0])
    # White loses by -6 -> Black wins by +6
    assert np.allclose(u.reward[1], [1.0, -1.0])
    assert np.allclose(u.score[1], [6.0, -6.0])
    assert list(u.cur_player_id) == [0, 1]
    assert list(u.weight_version) == [5, 6]

    # WDL-only solved sample: margin == MARGIN_UNKNOWN (-128) unpacks to NaN scores
    samples[0]["margin"] = MARGIN_UNKNOWN
    samples[1]["margin"] = MARGIN_UNKNOWN
    u_wdl = unpack_samples(samples)
    assert np.allclose(u_wdl.reward[0], [1.0, -1.0])
    assert np.allclose(u_wdl.reward[1], [1.0, -1.0])
    assert np.isnan(u_wdl.score).all()


def test_local_dir_transport_lifecycle(tmp_path: Path):
    tr = LocalDirTransport("run-1", tmp_path / "weights", tmp_path / "shards")
    assert tr.get_control() is None
    assert tr.list_shards() == []

    rel = tr.put_weights(1, b"fake-npz-bytes")
    assert rel == weights_relpath(1)
    assert tr.get_weights(rel) == b"fake-npz-bytes"

    ctrl = Control(
        run_id="run-1",
        version=1,
        weights_path=rel,
        search=SearchConfig(sims=64, pcr_prob=0.25, pcr_fast_sims=16),
    )
    tr.put_control(ctrl)
    got = tr.get_control()
    assert got is not None
    assert got.version == 1
    assert got.weights_path == rel
    assert got.search.sims == 64

    st = WorkerStatus(
        worker_id="w-a",
        cpu_model="GenuineIntel-6-173",
        isa=["avx512_vnni"],
        threads=8,
        weight_version=1,
        evals_per_s=350_000.0,
        games_per_s=100.0,
        samples_per_s=1500.0,
        total_evals=1000,
        total_games=10,
        total_samples=100,
    )
    shard_rel = tr.put_shard("w-a", 1, b"shard-bytes", status=st)
    assert tr.list_shards() == [shard_rel]
    assert tr.get_shard(shard_rel) == b"shard-bytes"
    statuses = tr.list_worker_statuses()
    assert len(statuses) == 1 and statuses[0].worker_id == "w-a"

    assert tr.delete_shards([shard_rel]) == 1
    assert tr.list_shards() == []


def test_modal_volume_transport_calls_commit_and_reload(tmp_path: Path):
    class FakeVol:
        def __init__(self) -> None:
            self.commits = 0
            self.reloads = 0

        def commit(self) -> None:
            self.commits += 1

        def reload(self) -> None:
            self.reloads += 1

    wv, sv = FakeVol(), FakeVol()
    tr = ModalVolumeTransport("run-2", tmp_path / "w", tmp_path / "s", wv, sv)
    tr.put_weights(1, b"w")
    tr.commit_weights()
    tr.reload_weights()
    tr.put_shard("w0", 1, b"s")
    tr.commit_shards()
    tr.reload_shards()
    assert (wv.commits, wv.reloads, sv.commits, sv.reloads) == (1, 1, 1, 1)


def test_decode_shard_rejects_bad_magic():
    with pytest.raises(ValueError, match="magic"):
        decode_shard(b"NOPE0000")


def test_a_shard_header_without_solves_counts_none():
    meta = ShardMeta(
        worker_id="w",
        seq=1,
        num_samples=0,
        num_games=0,
        num_moves=0,
        num_evals=0,
        elapsed_s=0.0,
        num_solves=9,
    )
    assert (
        decode_shard(encode_shard(meta, np.zeros(0, SAMPLE_DTYPE)))[0].num_solves == 9
    )
    older = {k: v for k, v in meta.to_dict().items() if k != "num_solves"}
    assert ShardMeta.from_dict(older).num_solves == 0


def test_parse_and_resolve_sim_schedule():
    from core.distributed import (
        SimScheduleEntry,
        parse_sim_schedule,
        resolve_sim_schedule,
    )

    assert parse_sim_schedule("") == ()
    entries = parse_sim_schedule(
        "1780:4096, 1830:8192:2048, 1880:16384:0.5:4096, 1930:512:0"
    )
    assert entries == (
        SimScheduleEntry(1780, 4096, None, None),
        SimScheduleEntry(1830, 8192, 2048, None),
        SimScheduleEntry(1880, 16384, 4096, 0.5),
        SimScheduleEntry(1930, 512, 0, None),
    )

    base_pcr = SearchConfig(sims=2048, pcr_prob=0.25, pcr_fast_sims=512, margin_tau=6.0)
    resolved = resolve_sim_schedule(base_pcr, entries)
    assert [
        (ep, c.sims, c.pcr_prob, c.pcr_fast_sims, c.margin_tau) for ep, c in resolved
    ] == [
        (1780, 4096, 0.25, 1024, 6.0),
        (1830, 8192, 0.25, 2048, 6.0),
        (1880, 16384, 0.5, 4096, 6.0),
        (1930, 512, 1.0, 0, 6.0),
    ]

    # without base PCR, 2-part keeps PCR off; 3-part with fast>0 requires explicit prob
    base_plain = SearchConfig(sims=256)
    r_plain = resolve_sim_schedule(base_plain, parse_sim_schedule("10:512"))
    assert r_plain == ((10, SearchConfig(sims=512, pcr_prob=1.0, pcr_fast_sims=0)),)
    with pytest.raises(ValueError, match="playout-cap"):
        resolve_sim_schedule(base_plain, parse_sim_schedule("10:512:128"))

    # invalid schedule syntax / ordering / bounds
    for bad in (
        "10:0",
        "-1:128",
        "20:256,10:512",
        "10:256,10:512",
        "10:256:256",
        "10:256:1.0:64",
        "10:256:0.25:0",
        "10:256:1.5:64",
        "10",
    ):
        with pytest.raises(ValueError):
            parse_sim_schedule(bad)


def test_live_override_roundtrip_merge_and_search_resolution():
    from core.distributed.contract import (
        LiveOverride,
        apply_search_override,
        merge_override,
    )

    ov1 = merge_override(None, lr=5e-4, weight_decay=0.25, average_epochs=8.0)
    assert ov1.rev == 1
    assert LiveOverride.from_bytes(ov1.to_bytes()) == ov1

    # Cumulative merge keeps earlier fields and bumps rev.
    ov2 = merge_override(
        ov1, sims=256, micro_solve_empties=11, move_temperature="0.5:0.05:8:8"
    )
    assert ov2.rev == 2
    assert (ov2.lr, ov2.weight_decay, ov2.average_epochs) == (5e-4, 0.25, 8.0)
    assert (ov2.sims, ov2.micro_solve_empties, ov2.move_temperature) == (
        256,
        11,
        "0.5:0.05:8:8",
    )

    # Proportional PCR scaling when sims changes without explicit pcr_prob/pcr_fast_sims.
    base = SearchConfig(sims=128, pcr_prob=0.25, pcr_fast_sims=32, margin_tau=6.0)
    s2 = apply_search_override(base, ov2)
    assert (s2.sims, s2.pcr_prob, s2.pcr_fast_sims, s2.micro_solve_empties) == (
        256,
        0.25,
        64,
        11,
    )
    assert s2.move_temperature == "0.5:0.05:8:8"

    # Empty string clears move_temperature back to None; explicit PCR off works.
    ov3 = merge_override(ov2, move_temperature="", pcr_prob=1.0, pcr_fast_sims=0)
    s3 = apply_search_override(s2, ov3)
    assert s3.move_temperature is None
    assert (s3.pcr_prob, s3.pcr_fast_sims) == (1.0, 0)

    # Invalid bounds rejected.
    with pytest.raises(ValueError):
        LiveOverride(rev=0)
    with pytest.raises(ValueError):
        LiveOverride(rev=1, lr=0.0)
    with pytest.raises(ValueError):
        LiveOverride(rev=1, micro_solve_empties=13)
    with pytest.raises(ValueError):
        apply_search_override(
            base, LiveOverride(rev=1, sims=64, pcr_prob=0.25, pcr_fast_sims=64)
        )
