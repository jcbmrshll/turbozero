"""Permanent FlipSight validation set builder and metadata tagger.

Builds a versioned 80-byte ``EngineScore`` binary (``<out-prefix>.bin``) together
with a sidecar ``<out-prefix>.meta.npz`` recording exact GGS ``s8r12`` reachability,
hard-OOD status, start vs. real-game origin, empty-square count, closeness bucket,
synchro divergence flag, and match ID.

Examples:
    # Estimate slice breakdown and NR22 labeling time without running Neural Reversi
    uv run games/othello/flipsight_eval/build_val_set.py \\
        --count 5000 --level 22 --threads 16 --estimate-only

    # Build a small smoke set at level 16
    uv run games/othello/flipsight_eval/build_val_set.py \\
        --count 20 --level 16 --threads 4 --out-prefix "$TMPDIR/fs_smoke"

    # Generate .meta.npz sidecar for an already-labeled .bin
    uv run games/othello/flipsight_eval/build_val_set.py \\
        --tag-existing /path/to/flipsight_2000.bin --out-prefix /path/to/flipsight_2000
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np

# Support both direct script invocation (`uv run games/othello/flipsight_eval/build_val_set.py`)
# and package imports (`from flipsight_eval import build_val_set`).
_THIS_DIR = Path(__file__).resolve().parent
_OTHELLO_DIR = _THIS_DIR.parent
if str(_OTHELLO_DIR) not in sys.path:
    sys.path.insert(0, str(_OTHELLO_DIR))

from flipsight_eval.reachability import (
    apply_move,
    canonical_board,
    classify_opening,
    legal_moves,
    legal_moves_mask,
    replay_flipsight_opening,
    sample_flipsight_opening,
    with_a_move,
)

FORMAT_VERSION = "flipsight-eval-v1"
POSITION_DTYPE = np.dtype([("me", "<u8"), ("opp", "<u8"), ("scores", "i1", 64)])
ILLEGAL = -128
EMPTY_BANDS: tuple[tuple[int, int], ...] = (
    (44, 51),
    (36, 43),
    (28, 35),
    (21, 27),
)
DEFAULT_SOURCES: tuple[Path, ...] = (
    Path.home() / ".cache/donnager/flipsight-others/games-2026-12.ndjson",
    Path.home() / ".cache/donnager/flipsight/games/games-2026-12.ndjson",
)
DEFAULT_ENGINE_DIR = (
    Path.home() / ".cache/turbozero/othello/engines-2026-11/neural-reversi"
)

# Empirical core-seconds per position on razorback (24-core Ryzen) at Neural Reversi
# level 22 with default exact endgame solving (no --end-depth cap) vs --end-depth 24.
# Measured on razorback: 52e=1.52s, 44-51e=1.02s, 36-43e=1.16s, 28-35e=1.22s;
# 21-27e triggers exact solving (27e~12s, 26e~15s, 25e~4s, 24e~3s, 21-23e~0.6s -> ~5.5-7s
# uniform across 21..27e, vs ~1.3s with --end-depth 24).
_CORE_SEC_L22_DEFAULT: dict[str, float] = {
    "52e": 1.52,
    "44-51e": 1.02,
    "36-43e": 1.16,
    "28-35e": 1.22,
    "21-27e": 6.50,
}
_CORE_SEC_L22_END24: dict[str, float] = {
    "52e": 1.52,
    "44-51e": 1.02,
    "36-43e": 1.16,
    "28-35e": 1.22,
    "21-27e": 1.35,
}
_CORE_SEC_EXACT_BY_EMPTIES: dict[int, float] = {
    21: 0.4,
    22: 0.6,
    23: 0.9,
    24: 3.5,
    25: 4.5,
    26: 18.0,
    27: 14.0,
}


class ScoreResult(Protocol):
    @property
    def scores(self) -> dict[int, int]: ...


class EngineProtocol(Protocol):
    def analyse(self, me: int, opp: int) -> ScoreResult: ...

    def close(self) -> None: ...


@dataclass(frozen=True)
class CandidatePosition:
    """An unlabeled FlipSight position with full provenance metadata."""

    me: int
    opp: int
    opening_me: int
    opening_opp: int
    is_start: bool
    is_in_dist: bool
    is_hard_ood: bool
    empties: int
    is_divergence: bool
    match_id: int  # -1 for synthetic starts


def closeness_bucket(best_margin: int) -> int:
    """Bucket ``|best_margin|``: 0 = close (<=8), 1 = mid (9..16), 2 = lopsided (>=17)."""
    m = abs(int(best_margin))
    if m <= 8:
        return 0
    if m <= 16:
        return 1
    return 2


def closeness_buckets(best_margins: np.ndarray) -> np.ndarray:
    """Vectorized closeness bucketing returning ``uint8`` array."""
    abs_m = np.abs(best_margins.astype(np.int16))
    out = np.full(len(abs_m), 2, dtype=np.uint8)
    out[abs_m <= 16] = 1
    out[abs_m <= 8] = 0
    return out


def empty_band_name(empties: int) -> str:
    """Return canonical empty-count band label for ``empties``."""
    if empties == 52:
        return "52e"
    for lo, hi in EMPTY_BANDS:
        if lo <= empties <= hi:
            return f"{lo}-{hi}e"
    return "other"


def _find_divergence_board(
    op_me: int, op_opp: int, leg0_sqs: Sequence[int], leg1_sqs: Sequence[int]
) -> tuple[int, int] | None:
    """Return ``(me, opp)`` at the first ply where two synchro legs play different moves."""
    me, opp = op_me, op_opp
    for sq0, sq1 in zip(leg0_sqs, leg1_sqs):
        if sq0 != sq1:
            me, opp = with_a_move(me, opp)
            if legal_moves_mask(me, opp):
                return me, opp
            return None
        if sq0 < 0:
            me, opp = opp, me
            continue
        me, opp = with_a_move(me, opp)
        if not ((legal_moves_mask(me, opp) >> sq0) & 1):
            return None
        me, opp = apply_move(me, opp, int(sq0))
    return None


def _extract_leg_positions(
    op_me: int, op_opp: int, leg_sqs: Sequence[int]
) -> list[tuple[int, int, int]]:
    """Replay a finished leg and return ``(me, opp, empties)`` for positions with >=2 moves."""
    me, opp = op_me, op_opp
    out: list[tuple[int, int, int]] = []
    for sq in leg_sqs:
        if sq < 0:
            me, opp = opp, me
            continue
        me, opp = with_a_move(me, opp)
        mask = legal_moves_mask(me, opp)
        if not ((mask >> sq) & 1):
            return []
        if mask.bit_count() >= 2:
            empties = 64 - (me | opp).bit_count()
            out.append((me, opp, empties))
        me, opp = apply_move(me, opp, int(sq))
    return out


def _iter_flipsight_matches(
    sources: Sequence[Path], min_rating: float
) -> list[dict[str, Any]]:
    """Read eligible 8x8 ``random12`` matches from FlipSight ndjson logs."""
    matches: list[dict[str, Any]] = []
    seen_ids: set[int] = set()
    for path in sources:
        if not path.exists():
            continue
        with path.open() as fh:
            for line in fh:
                if not line.strip():
                    continue
                d = json.loads(line)
                if d.get("opening_mode") != "random12" or d.get("board_size") != 8:
                    continue
                if min_rating > 0:
                    my_r = float((d.get("me") or {}).get("rating_before") or 0)
                    opp_r = float((d.get("opponent") or {}).get("rating_before") or 0)
                    if my_r < min_rating or opp_r < min_rating:
                        continue
                mid = int(d.get("id", -1))
                if mid >= 0 and mid in seen_ids:
                    continue
                if mid >= 0:
                    seen_ids.add(mid)
                matches.append(d)
    return matches


def sample_flipsight_starts(
    count: int, rng: np.random.Generator, seen_canon: set[tuple[int, int]]
) -> list[CandidatePosition]:
    """Sample ``count`` unique 52-empty FlipSight ``random12`` openings with >=2 legal moves."""
    out: list[CandidatePosition] = []
    while len(out) < count:
        me, opp = sample_flipsight_opening(rng)
        if legal_moves_mask(me, opp).bit_count() < 2:
            continue
        key = canonical_board(me, opp)
        if key in seen_canon:
            continue
        seen_canon.add(key)
        cls = classify_opening(me, opp)
        out.append(
            CandidatePosition(
                me=me,
                opp=opp,
                opening_me=me,
                opening_opp=opp,
                is_start=True,
                is_in_dist=cls.is_ggs_reachable,
                is_hard_ood=cls.is_hard_ood,
                empties=52,
                is_divergence=False,
                match_id=-1,
            )
        )
    return out


def sample_flipsight_games(
    count: int,
    divergence_share: float,
    sources: Sequence[Path],
    min_rating: float,
    rng: np.random.Generator,
    seen_canon: set[tuple[int, int]],
) -> list[CandidatePosition]:
    """Sample balanced real FlipSight bot-game positions across the 4 game empty bands."""
    if count <= 0:
        return []

    matches = _iter_flipsight_matches(sources, min_rating=min_rating)
    reg_by_band: dict[tuple[int, int], list[CandidatePosition]] = {
        b: [] for b in EMPTY_BANDS
    }
    div_by_band: dict[tuple[int, int], list[CandidatePosition]] = {
        b: [] for b in EMPTY_BANDS
    }

    for d in matches:
        sqs_open = d.get("opening_squares")
        if not sqs_open:
            continue
        try:
            op_me, op_opp = replay_flipsight_opening(sqs_open)
        except ValueError:
            continue
        fin_legs = [
            leg for leg in (d.get("legs") or []) if leg.get("status") == "finished"
        ]
        if not fin_legs:
            continue

        cls = classify_opening(op_me, op_opp)
        mid = int(d.get("id", -1))

        div_key: tuple[int, int] | None = None
        if len(fin_legs) >= 2:
            div_board = _find_divergence_board(
                op_me,
                op_opp,
                fin_legs[0].get("squares") or [],
                fin_legs[1].get("squares") or [],
            )
            if div_board is not None:
                d_me, d_opp = div_board
                d_emp = 64 - (d_me | d_opp).bit_count()
                if legal_moves_mask(d_me, d_opp).bit_count() >= 2:
                    div_key = canonical_board(d_me, d_opp)
                    for band in EMPTY_BANDS:
                        if band[0] <= d_emp <= band[1]:
                            div_by_band[band].append(
                                CandidatePosition(
                                    me=d_me,
                                    opp=d_opp,
                                    opening_me=op_me,
                                    opening_opp=op_opp,
                                    is_start=False,
                                    is_in_dist=cls.is_ggs_reachable,
                                    is_hard_ood=cls.is_hard_ood,
                                    empties=d_emp,
                                    is_divergence=True,
                                    match_id=mid,
                                )
                            )
                            break

        # Collect uniformly random pick per band per finished leg (avoids biasing
        # toward the first empty count in each band).
        for leg in fin_legs:
            positions = _extract_leg_positions(op_me, op_opp, leg.get("squares") or [])
            if not positions:
                continue
            band_hits: dict[tuple[int, int], list[tuple[int, int, int]]] = {
                b: [] for b in EMPTY_BANDS
            }
            for me, opp, empties in positions:
                for band in EMPTY_BANDS:
                    if band[0] <= empties <= band[1]:
                        band_hits[band].append((me, opp, empties))
                        break
            for band, hits in band_hits.items():
                if not hits:
                    continue
                me, opp, empties = hits[int(rng.integers(len(hits)))]
                is_div = div_key is not None and canonical_board(me, opp) == div_key
                reg_by_band[band].append(
                    CandidatePosition(
                        me=me,
                        opp=opp,
                        opening_me=op_me,
                        opening_opp=op_opp,
                        is_start=False,
                        is_in_dist=cls.is_ggs_reachable,
                        is_hard_ood=cls.is_hard_ood,
                        empties=empties,
                        is_divergence=is_div,
                        match_id=mid,
                    )
                )

    # Evenly allocate target counts across the 4 game empty bands.
    base, rem = divmod(count, len(EMPTY_BANDS))
    band_targets = {
        band: base + (1 if idx < rem else 0) for idx, band in enumerate(EMPTY_BANDS)
    }

    total_div_target = max(0, min(count, round(count * divergence_share)))
    chosen_by_band: dict[tuple[int, int], list[CandidatePosition]] = {
        b: [] for b in EMPTY_BANDS
    }
    used_matches: set[int] = set()

    # Step 1: Pick divergence positions proportionally to band availability, capped at
    # each band's total target.
    if total_div_target > 0:
        div_pools: dict[tuple[int, int], list[CandidatePosition]] = {}
        for band in EMPTY_BANDS:
            cands = div_by_band[band]
            order = rng.permutation(len(cands))
            div_pools[band] = [cands[int(i)] for i in order]

        div_remaining = total_div_target
        # Round-robin across bands so divergence positions span all available bands.
        div_cursors = {b: 0 for b in EMPTY_BANDS}
        progressed = True
        while div_remaining > 0 and progressed:
            progressed = False
            for band in EMPTY_BANDS:
                if div_remaining <= 0:
                    break
                if len(chosen_by_band[band]) >= band_targets[band]:
                    continue
                pool = div_pools[band]
                cur = div_cursors[band]
                while cur < len(pool):
                    cand = pool[cur]
                    cur += 1
                    key = canonical_board(cand.me, cand.opp)
                    if key in seen_canon:
                        continue
                    seen_canon.add(key)
                    chosen_by_band[band].append(cand)
                    if cand.match_id >= 0:
                        used_matches.add(cand.match_id)
                    div_remaining -= 1
                    progressed = True
                    break
                div_cursors[band] = cur

    # Step 2: Fill remaining slots per band from regular game positions, preferring
    # unseen match_ids first for maximum game diversity.
    for band in EMPTY_BANDS:
        need = band_targets[band] - len(chosen_by_band[band])
        if need <= 0:
            continue
        cands = reg_by_band[band]
        order = rng.permutation(len(cands))
        shuffled = [cands[int(i)] for i in order]
        fresh = [
            c for c in shuffled if c.match_id < 0 or c.match_id not in used_matches
        ]
        reused = [c for c in shuffled if c.match_id >= 0 and c.match_id in used_matches]
        for cand in (*fresh, *reused):
            if need <= 0:
                break
            key = canonical_board(cand.me, cand.opp)
            if key in seen_canon:
                continue
            seen_canon.add(key)
            chosen_by_band[band].append(cand)
            if cand.match_id >= 0:
                used_matches.add(cand.match_id)
            need -= 1
        if need > 0:
            raise ValueError(
                f"Band {band[0]}-{band[1]}e: only found "
                f"{len(chosen_by_band[band])}/{band_targets[band]} unique positions "
                f"(try lowering --min-rating or adding more --sources)"
            )

    out: list[CandidatePosition] = []
    for band in EMPTY_BANDS:
        out.extend(chosen_by_band[band])
    return out


def sample_validation_positions(
    count: int,
    starts_share: float = 0.25,
    divergence_share: float = 0.15,
    sources: Sequence[Path] = DEFAULT_SOURCES,
    min_rating: float = 3500.0,
    seed: int = 202612,
) -> list[CandidatePosition]:
    """Sample a full FlipSight validation set (fresh 52e starts + real bot-game positions)."""
    if count <= 0:
        raise ValueError(f"count must be positive, got {count}")
    if not (0.0 <= starts_share <= 1.0):
        raise ValueError(f"starts_share must be in [0, 1], got {starts_share}")
    if not (0.0 <= divergence_share <= 1.0):
        raise ValueError(f"divergence_share must be in [0, 1], got {divergence_share}")

    rng = np.random.default_rng(seed)
    n_starts = round(count * starts_share)
    n_games = count - n_starts

    seen_canon: set[tuple[int, int]] = set()
    starts = sample_flipsight_starts(n_starts, rng, seen_canon)
    games = sample_flipsight_games(
        n_games,
        divergence_share=divergence_share,
        sources=sources,
        min_rating=min_rating,
        rng=rng,
        seen_canon=seen_canon,
    )
    return starts + games


def estimate_labeling_seconds(
    empties: Sequence[int] | np.ndarray,
    level: int = 22,
    threads: int = 16,
    end_depth: int | None = None,
) -> tuple[float, float]:
    """Estimate ``(total_core_seconds, wall_seconds)`` on razorback for Neural Reversi."""
    # Level scaling around L22: each +2 plies roughly ~1.8x midgame work.
    level_scale = 1.35 ** (level - 22)
    table = (
        _CORE_SEC_L22_END24
        if (end_depth is not None and end_depth <= 24)
        else _CORE_SEC_L22_DEFAULT
    )
    core_sec = 0.0
    for e in empties:
        ei = int(e)
        band = empty_band_name(ei)
        if band == "21-27e" and (end_depth is None or end_depth > 24):
            # Exact endgame solving dominates 21-27e regardless of midgame level
            core_sec += _CORE_SEC_EXACT_BY_EMPTIES.get(ei, table["21-27e"])
        else:
            core_sec += table.get(band, 1.5) * level_scale
    wall_sec = core_sec / max(1, threads)
    return core_sec, wall_sec


def _format_duration(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.1f}s"
    if seconds < 3600:
        m, s = divmod(seconds, 60)
        return f"{int(m)}m {int(s):02d}s"
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{int(h)}h {int(m):02d}m {int(s):02d}s"


def summarize_candidates(
    positions: Sequence[CandidatePosition],
    level: int,
    threads: int,
    end_depth: int | None = None,
) -> str:
    """Format a human-readable breakdown and labeling-time estimate."""
    n = len(positions)
    is_start = np.array([p.is_start for p in positions], dtype=bool)
    is_in_dist = np.array([p.is_in_dist for p in positions], dtype=bool)
    is_hard_ood = np.array([p.is_hard_ood for p in positions], dtype=bool)
    is_div = np.array([p.is_divergence for p in positions], dtype=bool)
    empties = np.array([p.empties for p in positions], dtype=np.uint8)

    def pct(c: int, denom: int) -> str:
        return f"{100.0 * c / denom:5.1f}%" if denom else "  0.0%"

    n_st = int(is_start.sum())
    n_gm = n - n_st
    n_id = int(is_in_dist.sum())
    n_soft = int((~is_in_dist & ~is_hard_ood).sum())
    n_hard = int(is_hard_ood.sum())

    lines = [
        f"FlipSight validation set breakdown (n={n}):",
        (
            f"  Starts (52e) : {n_st:5d} ({pct(n_st, n)}) | "
            f"In-Dist={int((is_start & is_in_dist).sum())}, "
            f"Soft-OOD={int((is_start & ~is_in_dist & ~is_hard_ood).sum())}, "
            f"Hard-OOD={int((is_start & is_hard_ood).sum())}"
        ),
        (
            f"  Games (21-51): {n_gm:5d} ({pct(n_gm, n)}) | "
            f"In-Dist={int((~is_start & is_in_dist).sum())}, "
            f"Soft-OOD={int((~is_start & ~is_in_dist & ~is_hard_ood).sum())}, "
            f"Hard-OOD={int((~is_start & is_hard_ood).sum())}"
        ),
        (
            f"  Overall split: In-Dist={n_id} ({pct(n_id, n)}), "
            f"OOD={n - n_id} ({pct(n - n_id, n)}) "
            f"[Soft-OOD={n_soft}, Hard-OOD={n_hard}]"
        ),
        f"  Divergences  : {int(is_div.sum()):5d} ({pct(int(is_div.sum()), n)})",
        "  Empty bands  : "
        + ", ".join(
            [
                f"52e={int((empties == 52).sum())}",
                *[
                    f"{lo}-{hi}e={int(((empties >= lo) & (empties <= hi)).sum())}"
                    for lo, hi in EMPTY_BANDS
                ],
            ]
        ),
    ]
    core_s, wall_s = estimate_labeling_seconds(
        empties, level=level, threads=threads, end_depth=end_depth
    )
    end_str = (
        f", end-depth={end_depth}" if end_depth is not None else " (default exact)"
    )
    lines.append(
        f"  Estimated NR L{level}{end_str} labeling: "
        f"{_format_duration(core_s)} core-time -> "
        f"~{_format_duration(wall_s)} wall at --threads {threads}"
    )
    return "\n".join(lines)


def label_positions_nr(
    positions: Sequence[CandidatePosition],
    level: int,
    threads: int,
    engine_factory: Callable[[], EngineProtocol],
) -> np.ndarray:
    """Label ``positions`` with Neural Reversi and return an ``(N, 64) int8`` score array."""
    n = len(positions)
    scores_arr = np.full((n, 64), ILLEGAL, dtype=np.int8)
    lock = threading.Lock()
    idx_iter = iter(range(n))
    done = 0
    step_print = max(1, min(20, n // 10 if n >= 10 else 1))
    print(f"0/{n}", flush=True)

    def worker() -> None:
        nonlocal done
        eng = engine_factory()
        try:
            while True:
                with lock:
                    idx = next(idx_iter, None)
                if idx is None:
                    return
                pos = positions[idx]
                res = eng.analyse(pos.me, pos.opp)
                expected = set(legal_moves(pos.me, pos.opp))
                got = set(res.scores.keys())
                if got != expected:
                    raise RuntimeError(
                        f"position {idx}: engine scored {sorted(got)}, "
                        f"expected legal moves {sorted(expected)}"
                    )
                for sq, sc in res.scores.items():
                    scores_arr[idx, sq] = np.int8(sc)
                with lock:
                    done += 1
                    if done % step_print == 0 or done == n:
                        print(f"{done}/{n}", flush=True)
        finally:
            eng.close()

    workers = max(1, min(threads, n))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(worker) for _ in range(workers)]
        for fut in futs:
            fut.result()
    return scores_arr


def write_val_set(
    out_prefix: Path,
    positions: Sequence[CandidatePosition],
    scores_arr: np.ndarray,
    level: int,
) -> tuple[Path, Path]:
    """Write ``<out_prefix>.bin`` and ``<out_prefix>.meta.npz``."""
    n = len(positions)
    if scores_arr.shape != (n, 64):
        raise ValueError(f"scores_arr shape {scores_arr.shape} != ({n}, 64)")

    bin_path = Path(f"{out_prefix}.bin")
    meta_path = Path(f"{out_prefix}.meta.npz")
    bin_path.parent.mkdir(parents=True, exist_ok=True)

    rec = np.empty(n, dtype=POSITION_DTYPE)
    rec["me"] = np.array([p.me for p in positions], dtype=np.uint64)
    rec["opp"] = np.array([p.opp for p in positions], dtype=np.uint64)
    rec["scores"] = scores_arr.astype(np.int8)
    rec.tofile(bin_path)

    best_margin = scores_arr.max(axis=1).astype(np.int8)
    closeness = closeness_buckets(best_margin)

    np.savez(
        meta_path,
        allow_pickle=False,
        is_start=np.array([p.is_start for p in positions], dtype=bool),
        is_in_dist=np.array([p.is_in_dist for p in positions], dtype=bool),
        is_hard_ood=np.array([p.is_hard_ood for p in positions], dtype=bool),
        empties=np.array([p.empties for p in positions], dtype=np.uint8),
        best_margin=best_margin,
        closeness=closeness,
        is_divergence=np.array([p.is_divergence for p in positions], dtype=bool),
        match_id=np.array([p.match_id for p in positions], dtype=np.int64),
        opening_me=np.array([p.opening_me for p in positions], dtype=np.uint64),
        opening_opp=np.array([p.opening_opp for p in positions], dtype=np.uint64),
        opening_mapped=np.ones(n, dtype=bool),
        level=np.int32(level),
        version=np.array(FORMAT_VERSION),
    )
    return bin_path, meta_path


def tag_existing_bin(
    bin_path: Path,
    out_prefix: Path,
    sources: Sequence[Path],
) -> Path:
    """Generate ``<out_prefix>.meta.npz`` for an existing 80-byte ``EngineScore`` ``.bin``."""
    entries = np.fromfile(bin_path, dtype=POSITION_DTYPE)
    n = len(entries)
    if n == 0:
        raise ValueError(f"{bin_path} contains no positions")

    me_arr = entries["me"]
    opp_arr = entries["opp"]
    scores = entries["scores"]
    empties = np.array(
        [64 - (int(m) | int(o)).bit_count() for m, o in zip(me_arr, opp_arr)],
        dtype=np.uint8,
    )
    is_start = empties == 52
    best_margin = scores.max(axis=1).astype(np.int8)
    closeness = closeness_buckets(best_margin)

    is_in_dist = np.zeros(n, dtype=bool)
    is_hard_ood = np.zeros(n, dtype=bool)
    is_divergence = np.zeros(n, dtype=bool)
    match_id = np.full(n, -1, dtype=np.int64)
    opening_me = np.zeros(n, dtype=np.uint64)
    opening_opp = np.zeros(n, dtype=np.uint64)
    opening_mapped = np.zeros(n, dtype=bool)

    wanted_exact: dict[tuple[int, int], list[int]] = {}
    wanted_canon: dict[tuple[int, int], list[int]] = {}

    for i in range(n):
        m, o = int(me_arr[i]), int(opp_arr[i])
        if is_start[i]:
            cls = classify_opening(m, o)
            is_in_dist[i] = cls.is_ggs_reachable
            is_hard_ood[i] = cls.is_hard_ood
            opening_me[i] = np.uint64(m)
            opening_opp[i] = np.uint64(o)
            opening_mapped[i] = True
        else:
            wanted_exact.setdefault((m, o), []).append(i)
            wanted_canon.setdefault(canonical_board(m, o), []).append(i)

    remaining_game = int((~is_start).sum())
    if remaining_game > 0:
        matches = _iter_flipsight_matches(sources, min_rating=0.0)
        for d in matches:
            if remaining_game == 0:
                break
            sqs_open = d.get("opening_squares")
            if not sqs_open:
                continue
            try:
                op_me, op_opp = replay_flipsight_opening(sqs_open)
            except ValueError:
                continue
            legs = d.get("legs") or []
            if not legs:
                continue
            mid = int(d.get("id", -1))

            div_canon: tuple[int, int] | None = None
            fin_legs = [lg for lg in legs if lg.get("status") == "finished"]
            if len(fin_legs) >= 2:
                div_b = _find_divergence_board(
                    op_me,
                    op_opp,
                    fin_legs[0].get("squares") or [],
                    fin_legs[1].get("squares") or [],
                )
                if div_b is not None:
                    div_canon = canonical_board(*div_b)

            cls_cache = None
            for leg in legs:
                sqs = leg.get("squares") or []
                positions = _extract_leg_positions(op_me, op_opp, sqs)
                for pm, po, _ in positions:
                    hits = wanted_exact.get((pm, po))
                    ckey: tuple[int, int] | None = None
                    if not hits:
                        ckey = canonical_board(pm, po)
                        hits = wanted_canon.get(ckey)
                    if not hits:
                        continue
                    unmapped_hits = [idx for idx in hits if not opening_mapped[idx]]
                    if not unmapped_hits:
                        continue
                    if cls_cache is None:
                        cls_cache = classify_opening(op_me, op_opp)
                    if ckey is None:
                        ckey = canonical_board(pm, po)
                    pos_is_div = div_canon is not None and ckey == div_canon
                    for idx in unmapped_hits:
                        is_in_dist[idx] = cls_cache.is_ggs_reachable
                        is_hard_ood[idx] = cls_cache.is_hard_ood
                        is_divergence[idx] = pos_is_div
                        match_id[idx] = np.int64(mid)
                        opening_me[idx] = np.uint64(op_me)
                        opening_opp[idx] = np.uint64(op_opp)
                        opening_mapped[idx] = True
                        remaining_game -= 1

    meta_path = Path(f"{out_prefix}.meta.npz")
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        meta_path,
        allow_pickle=False,
        is_start=is_start,
        is_in_dist=is_in_dist,
        is_hard_ood=is_hard_ood,
        empties=empties,
        best_margin=best_margin,
        closeness=closeness,
        is_divergence=is_divergence,
        match_id=match_id,
        opening_me=opening_me,
        opening_opp=opening_opp,
        opening_mapped=opening_mapped,
        level=np.int32(-1),
        version=np.array(FORMAT_VERSION),
    )
    mapped = int(opening_mapped.sum())
    print(
        f"Tagged {bin_path} -> {meta_path}: {n} positions "
        f"(mapped={mapped}/{n}, starts={int(is_start.sum())}, "
        f"in_dist={int((opening_mapped & is_in_dist).sum())}, "
        f"soft_ood={int((opening_mapped & ~is_in_dist & ~is_hard_ood).sum())}, "
        f"hard_ood={int((opening_mapped & is_hard_ood).sum())}, "
        f"divergence={int(is_divergence.sum())})",
        flush=True,
    )
    return meta_path


def _default_engine_factory(
    level: int, engine_dir: Path, end_depth: int | None, hash_mb: int
) -> Callable[[], EngineProtocol]:
    from neural_reversi import NeuralReversi

    def make() -> EngineProtocol:
        return NeuralReversi(
            level=level,
            engine_dir=engine_dir,
            end_depth=end_depth,
            hash_mb=hash_mb,
        )

    return make


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--count", type=int, default=5000, help="Total positions")
    parser.add_argument(
        "--starts-share",
        type=float,
        default=0.25,
        help="Fraction of fresh 52-empty random12 starts (default: 0.25)",
    )
    parser.add_argument(
        "--divergence-share",
        type=float,
        default=0.15,
        help="Target fraction of game positions drawn from synchro divergence points",
    )
    parser.add_argument(
        "--level",
        type=int,
        default=22,
        help="Neural Reversi search level (default: 22)",
    )
    parser.add_argument(
        "--end-depth",
        type=int,
        default=None,
        help="Optional Neural Reversi --end-depth cap for exact endgame solving",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=16,
        help="Number of single-thread Neural Reversi worker processes (default: 16)",
    )
    parser.add_argument(
        "--hash-mb",
        type=int,
        default=256,
        help="Hash table size in MB per Neural Reversi worker (default: 256)",
    )
    parser.add_argument(
        "--sources",
        type=Path,
        nargs="+",
        default=list(DEFAULT_SOURCES),
        help="FlipSight ndjson game log files",
    )
    parser.add_argument(
        "--min-rating",
        type=float,
        default=3500.0,
        help="Minimum rating_before for both players in source games (default: 3500)",
    )
    parser.add_argument("--seed", type=int, default=202612, help="Sampling RNG seed")
    parser.add_argument(
        "--out-prefix",
        type=Path,
        default=None,
        help="Output prefix (<prefix>.bin and <prefix>.meta.npz)",
    )
    parser.add_argument(
        "--engine-dir",
        type=Path,
        default=DEFAULT_ENGINE_DIR,
        help="Path to neural-reversi directory",
    )
    parser.add_argument(
        "--estimate-only",
        action="store_true",
        help="Print exact slice breakdown and estimated labeling time without running NR",
    )
    parser.add_argument(
        "--tag-existing",
        type=Path,
        default=None,
        help="Generate <out-prefix>.meta.npz for an already-labeled .bin file",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)

    if args.tag_existing is not None:
        out_prefix = (
            args.out_prefix
            if args.out_prefix is not None
            else args.tag_existing.with_suffix("")
        )
        tag_existing_bin(args.tag_existing, out_prefix, args.sources)
        return

    positions = sample_validation_positions(
        count=args.count,
        starts_share=args.starts_share,
        divergence_share=args.divergence_share,
        sources=args.sources,
        min_rating=args.min_rating,
        seed=args.seed,
    )
    print(
        summarize_candidates(
            positions,
            level=args.level,
            threads=args.threads,
            end_depth=args.end_depth,
        ),
        flush=True,
    )
    if args.estimate_only:
        return
    if args.out_prefix is None:
        raise SystemExit("--out-prefix is required unless --estimate-only is set")

    t0 = time.monotonic()
    scores = label_positions_nr(
        positions,
        level=args.level,
        threads=args.threads,
        engine_factory=_default_engine_factory(
            args.level, args.engine_dir, args.end_depth, args.hash_mb
        ),
    )
    bin_path, meta_path = write_val_set(
        args.out_prefix, positions, scores, level=args.level
    )
    dt = time.monotonic() - t0
    print(
        f"Wrote {bin_path} and {meta_path} ({len(positions)} positions in "
        f"{_format_duration(dt)})",
        flush=True,
    )


if __name__ == "__main__":
    main()
