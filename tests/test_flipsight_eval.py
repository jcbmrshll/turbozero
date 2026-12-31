"""Pure-Python unit and integration tests for games/othello/flipsight_eval."""

from __future__ import annotations

import json
import math
import stat
import sys
from dataclasses import dataclass
from pathlib import Path

import ggs_set
import numpy as np
import pytest
from flipsight_eval import build_val_set, eval_slices, reachability


def _bit(*squares: int) -> int:
    out = 0
    for sq in squares:
        out |= 1 << sq
    return out


# ---------------------------------------------------------------------------
# Reachability & FlipSight opening classifier
# ---------------------------------------------------------------------------


def test_hard_ood_detects_corners_c_x_and_low_disc_counts() -> None:
    base_me = _bit(28, 35, 19, 20, 26, 29)  # 6 discs inside central box
    base_opp = _bit(27, 36, 34, 37, 43, 44)  # 6 discs inside central box
    assert not reachability.is_hard_ood(base_me, base_opp)

    # Corner (a1 = 0), C-square (b1 = 1), X-square (b2 = 9)
    for bad_sq in (0, 1, 9, 6, 7, 14, 48, 49, 56, 57, 54, 62, 63):
        me = (base_me ^ (1 << 19)) | (1 << bad_sq)
        assert reachability.is_hard_ood(me, base_opp)
        cls = reachability.classify_opening(me, base_opp)
        assert cls.is_hard_ood is True
        assert cls.is_ggs_reachable is False
        assert cls.is_soft_ood is False
        assert cls.category == "hard_ood"

    # <= 3 discs for one side (even if all discs are inside CENTRAL_BOX)
    low_me = _bit(28, 35, 19)  # 3 discs
    high_opp = _bit(27, 36, 20, 21, 26, 29, 34, 37, 43)  # 9 discs
    assert reachability.is_hard_ood(low_me, high_opp)
    cls = reachability.classify_opening(low_me, high_opp)
    assert cls.category == "hard_ood"
    assert not cls.is_ggs_reachable


def test_scattered12_and_played_in_dist_classification() -> None:
    # Central 4x4 scattered(12) opening (6 vs 6, all inside CENTRAL_BOX, legal moves exist)
    scat_me = _bit(28, 35, 18, 19, 20, 26)
    scat_opp = _bit(27, 36, 21, 29, 34, 37)
    cls = reachability.classify_opening(scat_me, scat_opp)
    assert cls.is_ggs_reachable is True
    assert cls.via_scattered12 is True
    assert cls.is_hard_ood is False
    assert cls.is_soft_ood is False
    assert cls.category == "in_dist"

    # Completeness: every GGS s8r12 opening from random_setup(12) and random_setup_2(12)
    # must be classified as reachable in_dist.
    rng = np.random.default_rng(123)
    saw_played_outside_box = 0
    for _ in range(150):
        for gen in (ggs_set.random_setup, ggs_set.random_setup_2):
            me, opp = ggs_set.with_a_move(*gen(12, rng))
            if not reachability.legal_moves_mask(me, opp):
                continue
            c = reachability.classify_opening(me, opp)
            assert c.is_ggs_reachable, f"missed GGS start ({me:#x}, {opp:#x})"
            assert c.category == "in_dist"
            if (me | opp) & ~reachability.CENTRAL_BOX:
                saw_played_outside_box += 1
                assert not c.via_scattered12
                witness = reachability.find_played_witness(me, opp)
                if witness is None and not reachability.legal_moves_mask(opp, me):
                    witness = reachability.find_played_witness(opp, me)
                assert witness is not None
                (s_me, s_opp), moves = witness
                assert len(moves) == 7
                cm, co = s_me, s_opp
                for sq in moves:
                    assert not ((1 << sq) & reachability.NEAR_CORNERS)
                    cm, co = reachability.apply_move(cm, co, sq)
                assert min(cm.bit_count(), co.bit_count()) >= 4
    assert saw_played_outside_box > 50


def test_soft_ood_exists_and_classification_is_symmetry_invariant() -> None:
    rng = np.random.default_rng(2026)
    counts = {"in_dist": 0, "soft_ood": 0, "hard_ood": 0}
    examples: dict[str, tuple[int, int]] = {}
    for _ in range(200):
        me, opp = reachability.sample_flipsight_opening(rng)
        cls = reachability.classify_opening(me, opp)
        counts[cls.category] += 1
        examples.setdefault(cls.category, (me, opp))
        if cls.category == "soft_ood":
            assert not cls.is_ggs_reachable
            assert not cls.is_hard_ood
            assert cls.is_soft_ood
            assert not ((me | opp) & reachability.NEAR_CORNERS)
            assert min(me.bit_count(), opp.bit_count()) >= 4

    assert counts["in_dist"] > 50
    assert counts["soft_ood"] > 10
    assert counts["hard_ood"] > 20

    # All 8 dihedral symmetries must agree on canonical board & classification
    for cat, (me, opp) in examples.items():
        base_canon = reachability.canonical_board(me, opp)
        for sym in range(8):
            t_me = reachability.turn_bits(me, sym)
            t_opp = reachability.turn_bits(opp, sym)
            assert reachability.canonical_board(t_me, t_opp) == base_canon
            assert reachability.classify_opening(t_me, t_opp).category == cat


def test_replay_flipsight_opening_handles_trailing_pass() -> None:
    # Real FlipSight match 603360: 8 moves + trailing pass (-1)
    opening_sqs = [26, 18, 37, 25, 24, 32, 10, 16, -1]
    me, opp = reachability.replay_flipsight_opening(opening_sqs)
    assert (me | opp).bit_count() == 12
    assert reachability.legal_moves_mask(me, opp) != 0
    # Replaying without the explicit -1 yields the exact same position via with_a_move
    assert reachability.replay_flipsight_opening(opening_sqs[:-1]) == (me, opp)


# ---------------------------------------------------------------------------
# Closeness & empty-band bucketing
# ---------------------------------------------------------------------------


def test_closeness_and_empty_band_bucketing() -> None:
    margins = np.array(
        [-64, -17, -16, -9, -8, -2, 0, 2, 8, 9, 16, 17, 64], dtype=np.int8
    )
    expected = np.array([2, 2, 1, 1, 0, 0, 0, 0, 0, 1, 1, 2, 2], dtype=np.uint8)
    np.testing.assert_array_equal(build_val_set.closeness_buckets(margins), expected)
    for m, exp in zip(margins, expected):
        assert build_val_set.closeness_bucket(int(m)) == int(exp)

    assert build_val_set.empty_band_name(52) == "52e"
    assert build_val_set.empty_band_name(51) == "44-51e"
    assert build_val_set.empty_band_name(44) == "44-51e"
    assert build_val_set.empty_band_name(43) == "36-43e"
    assert build_val_set.empty_band_name(36) == "36-43e"
    assert build_val_set.empty_band_name(35) == "28-35e"
    assert build_val_set.empty_band_name(28) == "28-35e"
    assert build_val_set.empty_band_name(27) == "21-27e"
    assert build_val_set.empty_band_name(21) == "21-27e"
    assert build_val_set.empty_band_name(20) == "other"


# ---------------------------------------------------------------------------
# Synthetic FlipSight ndjson helper + build_val_set end-to-end tests
# ---------------------------------------------------------------------------


def _make_synthetic_ndjson(path: Path, num_matches: int = 30) -> None:
    """Write synthetic FlipSight synchro matches (2 finished legs each, with divergence)."""
    rng = np.random.default_rng(77)
    lines: list[str] = []
    for mid in range(1000, 1000 + num_matches):
        me, opp = reachability.START_BLACK, reachability.START_WHITE
        opening_sqs: list[int] = []
        for _ in range(8):
            ms = reachability.legal_moves(me, opp)
            sq = ms[int(rng.integers(len(ms)))]
            opening_sqs.append(sq)
            me, opp = reachability.apply_move(me, opp, sq)
        if not reachability.legal_moves(me, opp):
            opening_sqs.append(-1)
            me, opp = opp, me

        # Play 2 legs from the opening that share the first 3 plies then diverge
        shared_sqs: list[int] = []
        cm, co = me, opp
        for _ in range(3):
            ms = reachability.legal_moves(cm, co)
            if not ms:
                shared_sqs.append(-1)
                cm, co = co, cm
                continue
            sq = ms[int(rng.integers(len(ms)))]
            shared_sqs.append(sq)
            cm, co = reachability.apply_move(cm, co, sq)

        legs = []
        first_div_move: int | None = None
        for leg_idx in range(2):
            lm, lo = cm, co
            sqs = list(shared_sqs)
            # Pick a different first move in leg 1 if possible to guarantee divergence
            ms = reachability.legal_moves(lm, lo)
            if ms:
                if leg_idx == 0:
                    sq = ms[0]
                    first_div_move = sq
                else:
                    sq = ms[1] if len(ms) >= 2 and ms[0] == first_div_move else ms[0]
                sqs.append(sq)
                lm, lo = reachability.apply_move(lm, lo, sq)
            # Finish random game down to <= 18 empties
            while True:
                ms = reachability.legal_moves(lm, lo)
                if ms:
                    sq = ms[int(rng.integers(len(ms)))]
                    sqs.append(sq)
                    lm, lo = reachability.apply_move(lm, lo, sq)
                elif reachability.legal_moves(lo, lm):
                    sqs.append(-1)
                    lm, lo = lo, lm
                else:
                    break
            legs.append(
                {
                    "my_color": "B" if leg_idx == 0 else "W",
                    "status": "finished",
                    "squares": sqs,
                }
            )

        record = {
            "id": mid,
            "opening_mode": "random12",
            "board_size": 8,
            "me": {"rating_before": 3700.0},
            "opponent": {"rating_before": 3750.0},
            "opening_squares": opening_sqs,
            "legs": legs,
        }
        lines.append(json.dumps(record))
    path.write_text("\n".join(lines) + "\n")


@dataclass(frozen=True)
class _FakeScores:
    scores: dict[int, int]


class _FakeEngine:
    def analyse(self, me: int, opp: int) -> _FakeScores:
        ms = reachability.legal_moves(me, opp)
        # Deterministic synthetic scores in [-30, +30]
        return _FakeScores({sq: (sq % 31) - 15 for sq in ms})

    def close(self) -> None:
        return None


def test_build_val_set_estimate_only_and_tag_existing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ndjson = tmp_path / "games.ndjson"
    _make_synthetic_ndjson(ndjson, num_matches=35)

    # End-to-end --estimate-only CLI smoke
    build_val_set.main(
        [
            "--count",
            "20",
            "--starts-share",
            "0.25",
            "--divergence-share",
            "0.25",
            "--level",
            "22",
            "--threads",
            "16",
            "--sources",
            str(ndjson),
            "--estimate-only",
        ]
    )
    out = capsys.readouterr().out
    assert "FlipSight validation set breakdown (n=20):" in out
    assert "Estimated NR L22" in out
    assert "52e=5" in out

    # Build a 20-position set with fake engine, write .bin + .meta.npz
    positions = build_val_set.sample_validation_positions(
        count=20,
        starts_share=0.25,
        divergence_share=0.25,
        sources=[ndjson],
        min_rating=3500.0,
        seed=42,
    )
    scores = build_val_set.label_positions_nr(
        positions, level=16, threads=2, engine_factory=_FakeEngine
    )
    prefix = tmp_path / "fs_test"
    bin_path, meta_path = build_val_set.write_val_set(
        prefix, positions, scores, level=16
    )
    assert bin_path.stat().st_size == 20 * 80

    entries, meta = eval_slices.load_dataset(bin_path, meta_path)
    assert len(entries) == 20
    assert int(meta["is_start"].sum()) == 5
    assert int(meta["is_divergence"].sum()) >= 1
    assert set(meta["closeness"].tolist()).issubset({0, 1, 2})

    # --tag-existing must recover identical metadata from .bin + ndjson
    retagged_prefix = tmp_path / "fs_retagged"
    build_val_set.main(
        [
            "--tag-existing",
            str(bin_path),
            "--sources",
            str(ndjson),
            "--out-prefix",
            str(retagged_prefix),
        ]
    )
    _, retagged = eval_slices.load_dataset(
        bin_path, Path(f"{retagged_prefix}.meta.npz")
    )
    assert bool(retagged["opening_mapped"].all())
    np.testing.assert_array_equal(retagged["is_start"], meta["is_start"])
    np.testing.assert_array_equal(retagged["is_in_dist"], meta["is_in_dist"])
    np.testing.assert_array_equal(retagged["is_hard_ood"], meta["is_hard_ood"])
    np.testing.assert_array_equal(retagged["empties"], meta["empties"])
    np.testing.assert_array_equal(retagged["best_margin"], meta["best_margin"])
    np.testing.assert_array_equal(retagged["closeness"], meta["closeness"])
    np.testing.assert_array_equal(retagged["is_divergence"], meta["is_divergence"])


# ---------------------------------------------------------------------------
# eval_slices.py math: MCTS paired CIs, blunders, static metrics, scorer bin
# ---------------------------------------------------------------------------


def _make_synthetic_eval_set(tmp_path: Path) -> tuple[Path, Path, np.ndarray]:
    """Create a 12-position synthetic .bin + .meta.npz covering every FlipSight slice."""
    n = 12
    entries = np.empty(n, dtype=build_val_set.POSITION_DTYPE)
    entries["me"] = np.arange(1, n + 1, dtype=np.uint64)
    entries["opp"] = np.arange(101, 101 + n, dtype=np.uint64)
    entries["scores"] = build_val_set.ILLEGAL

    # Legal squares: 0 (best), 1 (loss=2), 2 (loss=4), 3 (loss=6)
    best_margins = np.array(
        [0, 2, -6, 10, -12, 16, 20, -24, 4, -8, 14, -18], dtype=np.int8
    )
    for i, bm in enumerate(best_margins):
        entries["scores"][i, 0] = bm
        entries["scores"][i, 1] = np.int8(int(bm) - 2)
        entries["scores"][i, 2] = np.int8(int(bm) - 4)
        entries["scores"][i, 3] = np.int8(int(bm) - 6)

    bin_path = tmp_path / "syn.bin"
    entries.tofile(bin_path)

    is_start = np.array(
        [
            True,
            True,
            True,
            False,
            False,
            False,
            False,
            False,
            False,
            False,
            False,
            False,
        ]
    )
    is_in_dist = np.array(
        [True, False, False, True, True, True, False, False, False, False, True, False]
    )
    is_hard_ood = np.array(
        [False, False, True, False, False, False, False, True, True, False, False, True]
    )
    empties = np.array([52, 52, 52, 48, 46, 40, 38, 32, 30, 25, 23, 21], dtype=np.uint8)
    is_divergence = np.array(
        [
            False,
            False,
            False,
            True,
            False,
            True,
            False,
            False,
            True,
            False,
            False,
            False,
        ]
    )
    closeness = build_val_set.closeness_buckets(best_margins)

    meta_path = tmp_path / "syn.meta.npz"
    np.savez(
        meta_path,
        allow_pickle=False,
        is_start=is_start,
        is_in_dist=is_in_dist,
        is_hard_ood=is_hard_ood,
        empties=empties,
        best_margin=best_margins,
        closeness=closeness,
        is_divergence=is_divergence,
        match_id=np.where(is_start, -1, np.arange(n, dtype=np.int64)),
        opening_mapped=np.ones(n, dtype=bool),
    )
    return bin_path, meta_path, entries


def test_eval_slices_moves_paired_ci_and_blunders(tmp_path: Path) -> None:
    bin_path, meta_path, entries = _make_synthetic_eval_set(tmp_path)
    n = len(entries)
    marks = (8192).bit_length()  # 14 marks: 1, 2, ..., 8192

    # Baseline plays square 2 (loss=4) on even positions at 8k, square 1 (loss=2) on odd;
    # at 128..4k plays square 1 (loss=2) everywhere.
    base_moves = np.full((n, marks), 1, dtype=np.uint8)
    base_moves[0::2, 13] = 2  # 6 blunders (>=4d) at 8k

    # Candidate plays square 0 (loss=0) at 1k..8k on first 8 positions, square 2 (loss=4) on last 4 at 8k
    cand_moves = np.full((n, marks), 1, dtype=np.uint8)
    cand_moves[:8, 10:] = 0  # 1k..8k optimal on first 8
    cand_moves[8:, 13] = 2  # 4 blunders (>=4d) at 8k

    base_p = tmp_path / "base.moves"
    cand_p = tmp_path / "cand.moves"
    base_moves.tofile(base_p)
    cand_moves.tofile(cand_p)

    out_json = tmp_path / "report.json"
    out_md = tmp_path / "report.md"
    eval_slices.main(
        [
            "--bin",
            str(bin_path),
            "--meta",
            str(meta_path),
            "--moves",
            f"base={base_p},cand={cand_p}",
            "--out-json",
            str(out_json),
            "--out-md",
            str(out_md),
        ]
    )

    report = json.loads(out_json.read_text())
    moves_res = report["moves"]
    by_slice = {r["slice"]: r for r in moves_res["slices"]}

    # Verify all required slices are present
    for expected_slice in (
        "FlipSight ALL",
        "In-Dist (all)",
        "In-Dist Starts (52e)",
        "In-Dist Games (21-51e)",
        "OOD (all)",
        "Soft-OOD (all)",
        "Hard-OOD (all)",
        "OOD Starts (52e)",
        "OOD Games (21-51e)",
        "Close (|m|<=8)",
        "Mid (9-16)",
        "Lopsided (>=17)",
        "Empties 52e",
        "Empties 44-51e",
        "Empties 36-43e",
        "Empties 28-35e",
        "Empties 21-27e",
        "Divergence",
    ):
        assert expected_slice in by_slice

    # Verify exact math on FlipSight ALL
    all_row = by_slice["FlipSight ALL"]
    assert all_row["n"] == n
    assert all_row["models"]["base"]["blunders_4d"] == 6
    assert all_row["models"]["cand"]["blunders_4d"] == 4

    base_loss = eval_slices.load_moves_discs_lost(entries, base_p)
    cand_loss = eval_slices.load_moves_discs_lost(entries, cand_p)
    diff_1k = cand_loss[:, 10:14].mean(axis=1) - base_loss[:, 10:14].mean(axis=1)
    expected_mean = float(diff_1k.mean())
    expected_ci = float(1.96 * diff_1k.std(ddof=1) / math.sqrt(n))
    assert all_row["models"]["cand"]["diff_1k_8k"]["mean"] == pytest.approx(
        expected_mean, abs=1e-4
    )
    assert all_row["models"]["cand"]["diff_1k_8k"]["ci95"] == pytest.approx(
        expected_ci, abs=1e-4
    )
    assert "### FlipSight MCTS Slices" in out_md.read_text()

    # Illegal move in .moves must fail fast
    bad_moves = base_moves.copy()
    bad_moves[0, 0] = 63  # illegal
    bad_p = tmp_path / "bad.moves"
    bad_moves.tofile(bad_p)
    with pytest.raises(ValueError, match="illegal move"):
        eval_slices.load_moves_discs_lost(entries, bad_p)


def test_eval_slices_static_metrics_and_scorer_binary(tmp_path: Path) -> None:
    bin_path, meta_path, entries = _make_synthetic_eval_set(tmp_path)
    n = len(entries)
    best = entries["scores"].max(axis=1).astype(np.float64)

    # Model A: exact value prediction, top1 always square 0 (regret=0), perfect after_values
    logits_a = np.full((n, 64), -10.0, dtype=np.float64)
    logits_a[:, 0] = 10.0
    logits_a[:, 1] = 0.0
    logits_a[:, 2] = -1.0
    logits_a[:, 3] = -2.0
    after_a = np.full((n, 64), np.nan, dtype=np.float64)
    for sq in range(4):
        after_a[:, sq] = -entries["scores"][:, sq].astype(np.float64)
    pred_a = tmp_path / "a.npz"
    np.savez(pred_a, value=best, logits=logits_a, after_values=after_a)

    # Model B: value off by +1.0 everywhere, picks square 1 (regret=2), reversed after_values
    logits_b = np.full((n, 64), -10.0, dtype=np.float64)
    logits_b[:, 0] = 0.0
    logits_b[:, 1] = 10.0
    logits_b[:, 2] = -1.0
    logits_b[:, 3] = -2.0
    after_b = -after_a  # completely inverted ranking -> v1_pair == 0.0
    pred_b = tmp_path / "b.npz"
    np.savez(pred_b, value=best + 1.0, logits=logits_b, after_values=after_b)

    out_json = tmp_path / "static_report.json"
    eval_slices.main(
        [
            "--bin",
            str(bin_path),
            "--meta",
            str(meta_path),
            "--scores",
            f"a={pred_a},b={pred_b}",
            "--out-json",
            str(out_json),
        ]
    )
    report = json.loads(out_json.read_text())
    all_row = report["static"]["slices"][0]
    ma = all_row["models"]["a"]
    mb = all_row["models"]["b"]
    assert ma["mae"] == pytest.approx(0.0, abs=1e-4)
    assert ma["even_2"] == pytest.approx(0.0, abs=1e-4)
    assert ma["top1"] == pytest.approx(1.0, abs=1e-4)
    assert ma["regret"] == pytest.approx(0.0, abs=1e-4)
    assert ma["v1_pair"] == pytest.approx(1.0, abs=1e-5)
    assert ma["slope"] == pytest.approx(1.0, abs=1e-4)

    assert mb["mae"] == pytest.approx(1.0, abs=1e-4)
    assert mb["even_2"] == pytest.approx(1.0, abs=1e-4)
    assert mb["top1"] == pytest.approx(0.0, abs=1e-4)
    assert mb["regret"] == pytest.approx(2.0, abs=1e-4)
    assert mb["v1_pair"] == pytest.approx(0.0, abs=1e-5)
    assert mb["diff_mae"]["mean"] == pytest.approx(1.0, abs=1e-4)
    assert mb["diff_mae"]["ci95"] == pytest.approx(0.0, abs=1e-4)

    # Also test --scorer-bin with a fake executable printing score_12x128 format
    fake_scorer = tmp_path / "fake_scorer.py"
    fake_scorer.write_text(
        f"#!{sys.executable}\n"
        "import sys\n"
        "print('Set: slice')\n"
        "print('checkpoint mae top1 regret exp_reg slope sl_ev v1_pair v1_dmae ev2_mae l17p')\n"
        "for i, w in enumerate(sys.argv[2:]):\n"
        "    print(f'w{i} 2.1000 0.6500 0.8000 1.4000 0.9800 0.9900 0.88500 2.7500 1.9000 2.5000')\n"
    )
    fake_scorer.chmod(fake_scorer.stat().st_mode | stat.S_IEXEC)
    w0 = tmp_path / "w0.weights"
    w0.write_bytes(b"")

    out_scorer = tmp_path / "scorer_report.json"
    eval_slices.main(
        [
            "--bin",
            str(bin_path),
            "--meta",
            str(meta_path),
            "--scorer-bin",
            str(fake_scorer),
            "--weights",
            f"m0={w0}",
            "--out-json",
            str(out_scorer),
        ]
    )
    scorer_rep = json.loads(out_scorer.read_text())
    m0 = scorer_rep["static_scorer"]["slices"][0]["models"]["m0"]
    assert m0["mae"] == pytest.approx(2.1)
    assert m0["top1"] == pytest.approx(0.65)
    assert m0["v1_pair"] == pytest.approx(0.885)
    assert m0["even_2"] == pytest.approx(1.9)
