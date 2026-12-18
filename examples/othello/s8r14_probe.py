"""Early-game s8r14 vs XOT generalization experiment (build, neutrality, stage1, stage2).

Measures whether our Othello network is genuinely weaker on early-game positions from GGS
`s8r14` openings than on XOT openings, separating:
1. XOT opening-tree memorization (`xot-seen` vs `legal-unseen-even`)
2. Geometric shift (`s8r14-rs1` 4x4 disc-drop vs `s8r14-rs2` Nicolet random vs unseen legal)
3. Early margin extremity (`|best| <= 2` vs `4..8` vs `>= 10`)
4. Raw-network gap vs searched gap (`donnager` SynchroMargin & WDL MCTS from 1 to 100k visits)

Subcommands:
    uv run examples/othello/s8r14_probe.py build --out-dir ~/.cache/turbozero/othello/s8r14-probe
    uv run examples/othello/label_positions.py cloud ...
    uv run examples/othello/label_positions.py assemble ...
    uv run examples/othello/s8r14_probe.py neutrality --set ... --out ...
    uv run examples/othello/s8r14_probe.py stage1 --set ... --meta ... --out ...
    uv run examples/othello/s8r14_probe.py stage2 --set ... --meta ... --out ...
"""

import argparse
import json
import math
import re
import sqlite3
import subprocess
import sys
import threading
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from engine_set import SYMMETRY_ACTIONS, EngineSet
from engines import (
    CACHE_DIR,
    Board,
    Edax,
    EdaxAnalyst,
    NeuralReversi,
    board_string,
)
from exact_labels import bitboards
from game import PASS, action
from ggs import Start
from label_positions import save_positions
from xot import XOT_PATH, load_xot

# All 16 squares of the central 4x4 box (c3..f6): random_setup(14) puts 100% of discs here,
# while random_setup_2(14) spills outside 99.7% of the time.
CENTRAL_BOX4 = sum(1 << (r * 8 + c) for r in range(2, 6) for c in range(2, 6))

# Empty-square strata for the 4 rollout arms (1,500 positions / arm = 6,000 total).
# Every band sits strictly above Neural Reversi level 26's exact-solve threshold (<=30).
BANDS: tuple[tuple[str, int, int, int], ...] = (
    ("e50", 50, 50, 400),
    ("e48_49", 48, 49, 300),
    ("e44_47", 44, 47, 300),
    ("e40_43", 40, 43, 300),
    ("e32_37", 32, 37, 200),
)

# Archive initial-eval buckets used to stratify s8r14 starts so the even slice has high precision
# while post-stratification weights recover natural GGS distributions.
EVAL_BUCKETS = ("even", "moderate", "lopsided")
EVAL_BUCKET_SHARES = {"even": 0.37, "moderate": 0.315, "lopsided": 0.315}

ARM_NAMES = ("xot-seen", "legal-unseen-even", "s8r14-rs2", "s8r14-rs1")
ARCHIVE_CHECK_ARM = "s8r14-archive-check"

GGS_ARCHIVE_DB = Path.home() / ".cache" / "obench" / "ggs-archive.sqlite"
DEFAULT_OUT_DIR = CACHE_DIR / "s8r14-probe"
DEFAULT_SET = CACHE_DIR / "engine-sets" / "nr26-s8r14-probe-6200.npz"
DEFAULT_META = CACHE_DIR / "engine-sets" / "nr26-s8r14-probe-6200.meta.json"
DEFAULT_DONNAGER = Path(
    "/home/jcbmrshll/.cache/obench/engines/"
    "donnager-local-auditfix-dag-s35-h256/b5120adda97cebd6/bin/donnager-v4"
)
DEFAULT_NATIVE_NET = CACHE_DIR / "quantized" / "wdlm9x64-r1574-e3777-avg8-native.npz"

SCAN9X64_NET = (
    "resnet:9x64,pool_every=1,heads=pooled,pool_channels=16,layout=pre,"
    "block=convnext,expand=2,scan=rays,parity=true,pool_film=true,"
    "orbit_bias=true,value_pool_norm=true,value_head=wdl,score_head=margin"
)

# Timestamp cutoff for modern GGS archive s8r14 games (2025-01-01 UTC).
ARCHIVE_SINCE_TS = 1735689600
ARCHIVE_MIN_RATING = 2600

# donnager's SynchroMargin q = tanh(root_margin / 6.5)
DONNAGER_DISC_SCALE = 6.5

_MOVE_INFO_RE = re.compile(r"^move-info (\{.*\})$")
_EVAL_LINE_RE = re.compile(r"eval ([+-]?\d+\.\d+),")


def eval_bucket(abs_score: float) -> str:
    """Bucket a position's absolute disc score into even (<=2), moderate (4..8), or lopsided (>=10)."""
    if abs_score <= 2.5:
        return "even"
    if abs_score <= 8.5:
        return "moderate"
    return "lopsided"


def is_in_central_box4(black: int, white: int) -> bool:
    """Whether all discs sit inside the central 4x4 box (c3..f6)."""
    return ((black | white) & ~CENTRAL_BOX4) == 0


def board_to_obs_legal(board: Board) -> tuple[np.ndarray, np.ndarray]:
    """Converts a Board to (obs (8, 8, 2) bool, legal (65,) bool), mover's discs first."""
    mover = 0 if board.black_to_move else 1
    me, opp = board.discs[mover], board.discs[1 - mover]
    obs = np.zeros((64, 2), bool)
    for i in range(64):
        obs[i, 0] = bool(me >> i & 1)
        obs[i, 1] = bool(opp >> i & 1)
    legal = np.zeros(65, bool)
    moves = board.legal()
    if moves:
        legal[moves] = True
    else:
        legal[PASS] = True
    return obs.reshape(8, 8, 2), legal


def canonical_key(me: int, opp: int) -> bytes:
    """Canonical D4-symmetry key for a (me, opp) bitboard pair."""
    bits = np.zeros((64, 2), dtype=np.uint8)
    for i in range(64):
        bits[i, 0] = (me >> i) & 1
        bits[i, 1] = (opp >> i) & 1
    best = None
    for s in range(8):
        img = bits[SYMMETRY_ACTIONS[s, :64]]
        raw = np.packbits(img).tobytes()
        if best is None or raw < best:
            best = raw
    assert best is not None
    return best


def xot_canonical_set() -> set[bytes]:
    """Canonical D4 keys of all 10,784 XOT 8-ply end positions."""
    openings = load_xot(XOT_PATH)
    keys: set[bytes] = set()
    for row in openings:
        b = Board()
        for mv in row:
            b.play(int(mv))
        mover = 0 if b.black_to_move else 1
        keys.add(canonical_key(b.discs[mover], b.discs[1 - mover]))
    return keys


def sample_xot_starts(count: int, rng: np.random.Generator) -> list[tuple[str, Start]]:
    """Samples `count` distinct XOT openings as Start objects at 52 empties."""
    openings = load_xot(XOT_PATH)
    picked = rng.choice(len(openings), size=count, replace=False)
    out = []
    for idx in picked:
        b = Board()
        for mv in openings[int(idx)]:
            b.play(int(mv))
        out.append(
            (f"xot:{int(idx)}", Start(b.discs[0], b.discs[1], b.color).playable())
        )
    return out


def sample_unseen_legal_starts(
    count: int,
    rng: np.random.Generator,
    filter_level: int = 12,
    max_abs_eval: int = 2,
    workers: int = 8,
) -> list[tuple[str, Start]]:
    """Generates `count` distinct 8-ply legal openings not in XOT (up to D4 symmetry),
    filtered to |Edax(filter_level)| <= max_abs_eval."""
    forbidden = xot_canonical_set()
    seen: set[bytes] = set()
    lock = threading.Lock()
    accepted: list[tuple[str, Start]] = []
    tried = [0]

    def worker(seed: int) -> None:
        local_rng = np.random.default_rng(seed)
        analyst = EdaxAnalyst(Edax.default_dir(), filter_level)
        try:
            while True:
                with lock:
                    if len(accepted) >= count:
                        return
                b = Board()
                ok = True
                for _ in range(8):
                    moves = b.legal()
                    if not moves:
                        ok = False
                        break
                    b.play(moves[int(local_rng.integers(len(moves)))])
                if not ok or 64 - (b.discs[0] | b.discs[1]).bit_count() != 52:
                    continue
                if not b.legal():
                    continue
                mover = 0 if b.black_to_move else 1
                ck = canonical_key(b.discs[mover], b.discs[1 - mover])
                with lock:
                    if ck in forbidden or ck in seen:
                        continue
                    seen.add(ck)
                    tried[0] += 1
                squares = np.array(
                    [
                        1 if b.discs[0] >> i & 1 else 2 if b.discs[1] >> i & 1 else 0
                        for i in range(64)
                    ]
                )
                analysis = analyst.analyse(squares, b.color)
                if not analysis:
                    continue
                best_score = analysis[0].score
                if abs(best_score) <= max_abs_eval:
                    st = Start(b.discs[0], b.discs[1], b.color).playable()
                    with lock:
                        if len(accepted) < count:
                            accepted.append(
                                (f"unseen:{len(accepted)}:e{best_score}", st)
                            )
        finally:
            analyst.close()

    seeds = [int(rng.integers(0, 2**31 - 1)) for _ in range(workers)]
    with ThreadPoolExecutor(workers) as pool:
        futs = [pool.submit(worker, s) for s in seeds]
        for f in futs:
            f.result()
    return accepted[:count]


def sample_ggs_archive_starts(
    db_path: Path,
    count_per_gen: int,
    rng: np.random.Generator,
    archive_check_count: int = 200,
) -> tuple[
    list[tuple[str, Start, str]],
    list[tuple[str, Start, str]],
    dict[str, dict[str, float]],
    list[tuple[int, str, Start, list[int], str]],
]:
    """Samples distinct >=2025, >=2600-Elo GGS s8r14 starts from ggs-archive.sqlite,
    split into rs1 (all in central 4x4) and rs2 (outside 4x4), stratified across initial
    |eval| buckets. Also returns natural bucket proportions and `archive_check_count`
    separate games (100 rs1 + 100 rs2) with their real GGS move lists."""
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    rows = con.execute(
        """
        SELECT id, start, moves, plies FROM games
        WHERE type = 's8r14' AND at >= ? AND black_rating >= ? AND white_rating >= ?
        ORDER BY id
        """,
        (ARCHIVE_SINCE_TS, ARCHIVE_MIN_RATING, ARCHIVE_MIN_RATING),
    ).fetchall()
    con.close()

    # Deduplicate by start board, keeping first-move eval and moves for the archive check.
    by_gen_bucket: dict[str, dict[str, list[tuple[int, Start, list[int], str]]]] = {
        "rs1": {b: [] for b in EVAL_BUCKETS},
        "rs2": {b: [] for b in EVAL_BUCKETS},
    }
    seen_starts: set[str] = set()
    for gid, start_str, moves_blob, plies in rows:
        if start_str in seen_starts or plies < 12:
            continue
        mv_raw = json.loads(zlib.decompress(moves_blob))
        if not mv_raw or mv_raw[0][1] is None:
            continue
        seen_starts.add(start_str)
        st = Start.parse(start_str).playable()
        if st.discs != 14 or not st.board().legal():
            continue
        gen = "rs1" if is_in_central_box4(st.black, st.white) else "rs2"
        bkt = eval_bucket(abs(float(mv_raw[0][1])))
        moves = [
            action(m[0]) for m in mv_raw if m[0].lower() not in ("pa", "ps", "pass")
        ]
        by_gen_bucket[gen][bkt].append((int(gid), st, moves, bkt))

    natural_props: dict[str, dict[str, float]] = {}
    for gen in ("rs1", "rs2"):
        tot = sum(len(by_gen_bucket[gen][b]) for b in EVAL_BUCKETS)
        natural_props[gen] = {b: len(by_gen_bucket[gen][b]) / tot for b in EVAL_BUCKETS}

    def pick_stratified(
        gen: str, n: int, used_ids: set[int]
    ) -> list[tuple[str, Start, str]]:
        out = []
        quotas = {b: round(n * EVAL_BUCKET_SHARES[b]) for b in EVAL_BUCKETS}
        quotas["lopsided"] += n - sum(quotas.values())
        for b in EVAL_BUCKETS:
            pool = [x for x in by_gen_bucket[gen][b] if x[0] not in used_ids]
            idx = rng.choice(len(pool), size=quotas[b], replace=False)
            for i in idx:
                gid, st, _, bkt = pool[int(i)]
                used_ids.add(gid)
                out.append((f"ggs:{gid}:{gen}:{bkt}", st, bkt))
        return out

    used_ids: set[int] = set()
    rs2_starts = pick_stratified("rs2", count_per_gen, used_ids)
    rs1_starts = pick_stratified("rs1", count_per_gen, used_ids)

    # Also sample independent games for real-archive continuation authenticity check
    archive_games: list[tuple[int, str, Start, list[int], str]] = []
    half = archive_check_count // 2
    for gen in ("rs1", "rs2"):
        pool = [
            x
            for b in EVAL_BUCKETS
            for x in by_gen_bucket[gen][b]
            if x[0] not in used_ids
        ]
        idx = rng.choice(len(pool), size=half, replace=False)
        for i in idx:
            gid, st, moves, bkt = pool[int(i)]
            used_ids.add(gid)
            archive_games.append((gid, gen, st, moves, bkt))

    return rs2_starts, rs1_starts, natural_props, archive_games


def rollout_games(
    starts: list[tuple[str, Start]],
    level: int = 16,
    stop_empties: int = 32,
    workers: int = 12,
) -> list[list[tuple[np.ndarray, np.ndarray, int]]]:
    """Plays each Start down to `stop_empties` using Edax(level) vs NeuralReversi(level),
    alternating colors across games. Returns per-game list of (obs, legal, empties)."""
    n = len(starts)
    results: list[list[tuple[np.ndarray, np.ndarray, int]]] = [[] for _ in range(n)]
    lock = threading.Lock()
    nxt = [0]
    done = [0]
    t0 = time.perf_counter()

    def worker() -> None:
        ed = Edax(Edax.default_dir(), level)
        nr = NeuralReversi(NeuralReversi.default_dir(), level)
        try:
            while True:
                with lock:
                    i = nxt[0]
                    nxt[0] += 1
                if i >= n:
                    return
                _, st = starts[i]
                edax_is_black = i % 2 == 0
                b = st.board()
                ed.set_position(st.black, st.white, st.color)
                nr.set_position(st.black, st.white, st.color)
                traj: list[tuple[np.ndarray, np.ndarray, int]] = []
                while True:
                    empties = 64 - (b.discs[0] | b.discs[1]).bit_count()
                    leg = b.legal()
                    if not leg or empties < stop_empties:
                        break
                    obs, legal_mask = board_to_obs_legal(b)
                    traj.append((obs, legal_mask, empties))
                    if empties == stop_empties:
                        break
                    c = b.color
                    use_edax = (c == "b") == edax_is_black
                    eng, oth = (ed, nr) if use_edax else (nr, ed)
                    mv = eng.genmove(c)
                    oth.play(c, mv)
                    b.play(mv)
                results[i] = traj
                with lock:
                    done[0] += 1
                    if done[0] % 100 == 0 or done[0] == n:
                        dt = time.perf_counter() - t0
                        print(
                            f"  rollouts: {done[0]}/{n} ({dt:.1f}s)",
                            flush=True,
                        )
        finally:
            ed.close()
            nr.close()

    with ThreadPoolExecutor(workers) as pool:
        futs = [pool.submit(worker) for _ in range(workers)]
        for f in futs:
            f.result()
    return results


def sample_band_positions(
    trajectories: list[list[tuple[np.ndarray, np.ndarray, int]]],
    game_ids: list[int],
    buckets: list[str] | None,
    rng: np.random.Generator,
    taken: set[bytes],
    bands: tuple[tuple[str, int, int, int], ...] = BANDS,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str], list[str]]:
    """Samples `quota` positions per band, at most 1 per game per band, deduplicated via `taken`.
    If `buckets` is given, stratifies each band's quota by EVAL_BUCKET_SHARES."""
    obs_list, legal_list, gid_list, band_list, bkt_list = [], [], [], [], []
    n_games = len(trajectories)

    for bname, lo, hi, quota in bands:
        if buckets is not None:
            bkt_quotas = {b: round(quota * EVAL_BUCKET_SHARES[b]) for b in EVAL_BUCKETS}
            bkt_quotas["lopsided"] += quota - sum(bkt_quotas.values())
        else:
            bkt_quotas = {"all": quota}

        for bkt_key, bkt_q in bkt_quotas.items():
            eligible = [
                i for i in range(n_games) if (buckets is None or buckets[i] == bkt_key)
            ]
            order = rng.permutation(eligible)
            picked = 0
            for idx in order:
                if picked >= bkt_q:
                    break
                i = int(idx)
                cands = [
                    (o, m, e)
                    for (o, m, e) in trajectories[i]
                    if lo <= e <= hi and int(m[:PASS].sum()) >= 2
                ]
                if not cands:
                    continue
                o, m, _ = cands[int(rng.integers(len(cands)))]
                key = np.packbits(o).tobytes()
                if key in taken:
                    continue
                taken.add(key)
                obs_list.append(o)
                legal_list.append(m)
                gid_list.append(game_ids[i])
                band_list.append(bname)
                bkt_list.append(bkt_key)
                picked += 1
            if picked < bkt_q:
                raise RuntimeError(
                    f"band {bname} bucket {bkt_key}: got {picked}/{bkt_q} positions"
                )

    return (
        np.stack(obs_list),
        np.stack(legal_list),
        np.array(gid_list, np.int64),
        band_list,
        bkt_list,
    )


def cmd_build(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    n_starts = args.starts_per_arm

    print(f"[1/5] Sampling {n_starts} starts per arm...", flush=True)
    xot_starts = sample_xot_starts(n_starts, rng)
    print(f"  xot-seen: {len(xot_starts)} starts", flush=True)
    unseen_starts = sample_unseen_legal_starts(
        n_starts, rng, filter_level=12, max_abs_eval=2, workers=args.workers
    )
    print(f"  legal-unseen-even: {len(unseen_starts)} starts", flush=True)
    rs2_raw, rs1_raw, natural_props, archive_games = sample_ggs_archive_starts(
        Path(args.ggs_db), n_starts, rng, archive_check_count=args.archive_check
    )
    print(
        f"  s8r14-rs2: {len(rs2_raw)}, s8r14-rs1: {len(rs1_raw)}, "
        f"archive-check: {len(archive_games)}",
        flush=True,
    )
    print(f"  natural GGS eval bucket shares: {json.dumps(natural_props)}", flush=True)

    arms_spec = [
        (
            "xot-seen",
            "XOT openings (seen in training), Edax L16 vs NR L16",
            xot_starts,
            None,
        ),
        (
            "legal-unseen-even",
            "Unseen balanced 8-ply legal openings (|Edax L12|<=2), Edax L16 vs NR L16",
            unseen_starts,
            None,
        ),
        (
            "s8r14-rs2",
            "GGS >=2025 >=2600 s8r14 Nicolet starts (outside 4x4), Edax L16 vs NR L16",
            [(lbl, st) for lbl, st, _ in rs2_raw],
            [bkt for _, _, bkt in rs2_raw],
        ),
        (
            "s8r14-rs1",
            "GGS >=2025 >=2600 s8r14 disc-drop starts (in 4x4), Edax L16 vs NR L16",
            [(lbl, st) for lbl, st, _ in rs1_raw],
            [bkt for _, _, bkt in rs1_raw],
        ),
    ]

    all_obs, all_legal, all_game, all_src = [], [], [], []
    all_bands, all_buckets, all_labels = [], [], []
    names, descriptions = [], []
    taken: set[bytes] = set()
    next_gid = 0

    for arm_idx, (name, desc, starts, buckets) in enumerate(arms_spec):
        print(
            f"[{arm_idx + 2}/5] Rolling out {name} ({len(starts)} games, L{args.rollout_level})...",
            flush=True,
        )
        trajs = rollout_games(
            starts, level=args.rollout_level, stop_empties=32, workers=args.workers
        )
        gids = list(range(next_gid, next_gid + len(starts)))
        next_gid += len(starts)
        o, m, g, bnames, bkts = sample_band_positions(
            trajs, gids, buckets, rng, taken, BANDS
        )
        all_obs.append(o)
        all_legal.append(m)
        all_game.append(g)
        all_src.append(np.full(len(o), arm_idx, np.int8))
        all_bands.extend(bnames)
        all_buckets.extend(bkts)
        all_labels.extend([starts[gid - (next_gid - len(starts))][0] for gid in g])
        names.append(name)
        descriptions.append(desc)
        print(f"  {name}: sampled {len(o)} positions", flush=True)

    # Real GGS archive continuations at e=44..49 (1 position per game)
    arch_obs, arch_legal, arch_game, arch_bands, arch_bkts, arch_lbls = (
        [],
        [],
        [],
        [],
        [],
        [],
    )
    for gid, gen, st, moves, bkt in archive_games:
        b = st.board()
        cands = []
        for mv in moves:
            empties = 64 - (b.discs[0] | b.discs[1]).bit_count()
            if 44 <= empties <= 49:
                o, m = board_to_obs_legal(b)
                if int(m[:PASS].sum()) >= 2:
                    cands.append((o, m, empties))
            if empties < 44:
                break
            if mv in b.legal():
                b.play(mv)
            else:
                break
        if not cands:
            continue
        o, m, e = cands[int(rng.integers(len(cands)))]
        key = np.packbits(o).tobytes()
        if key in taken:
            continue
        taken.add(key)
        arch_obs.append(o)
        arch_legal.append(m)
        arch_game.append(next_gid)
        next_gid += 1
        arch_bands.append("e48_49" if e >= 48 else "e44_47")
        arch_bkts.append(f"{gen}:{bkt}")
        arch_lbls.append(f"arch:{gid}:{gen}:{bkt}")

    if arch_obs:
        all_obs.append(np.stack(arch_obs))
        all_legal.append(np.stack(arch_legal))
        all_game.append(np.array(arch_game, np.int64))
        all_src.append(np.full(len(arch_obs), len(names), np.int8))
        all_bands.extend(arch_bands)
        all_buckets.extend(arch_bkts)
        all_labels.extend(arch_lbls)
        names.append(ARCHIVE_CHECK_ARM)
        descriptions.append("Live GGS >=2025 >=2600 s8r14 continuations (e=44..49)")
        print(f"  {ARCHIVE_CHECK_ARM}: sampled {len(arch_obs)} positions", flush=True)

    obs = np.concatenate(all_obs)
    legal = np.concatenate(all_legal)
    game = np.concatenate(all_game)
    source = np.concatenate(all_src)

    # Shuffle deterministically so cloud jobs get equal shares of every arm and band.
    order = rng.permutation(len(obs))
    pos_path = out_dir / "positions.npz"
    save_positions(
        pos_path,
        obs[order],
        legal[order],
        game[order],
        source[order],
        names,
        descriptions,
    )
    meta = {
        "seed": args.seed,
        "rollout_level": args.rollout_level,
        "total_positions": len(obs),
        "source_names": names,
        "natural_ggs_eval_buckets": natural_props,
        "bands": [all_bands[int(i)] for i in order],
        "archive_eval_buckets": [all_buckets[int(i)] for i in order],
        "start_labels": [all_labels[int(i)] for i in order],
    }
    meta_path = out_dir / "meta.json"
    meta_path.write_text(json.dumps(meta, indent=2))
    print(f"Wrote {pos_path} ({len(obs)} positions) and {meta_path}", flush=True)


def run_edax_analyst(
    obs: np.ndarray, level: int, workers: int = 12
) -> tuple[np.ndarray, np.ndarray]:
    """Scores every position in `obs` (N, 8, 8, 2) with EdaxAnalyst at `level`.
    Returns (best_move (N,) int32, best_score (N,) float32)."""
    me, opp = bitboards(obs)
    n = len(obs)
    best_move = np.full(n, -1, np.int32)
    best_score = np.zeros(n, np.float32)
    lock = threading.Lock()
    nxt = [0]

    def worker() -> None:
        analyst = EdaxAnalyst(Edax.default_dir(), level)
        try:
            while True:
                with lock:
                    i = nxt[0]
                    nxt[0] += 1
                if i >= n:
                    return
                m_bb, o_bb = int(me[i]), int(opp[i])
                squares = np.array(
                    [
                        1 if m_bb >> sq & 1 else 2 if o_bb >> sq & 1 else 0
                        for sq in range(64)
                    ]
                )
                analysis = analyst.analyse(squares, "b")
                best_move[i] = analysis[0].line[0]
                best_score[i] = float(analysis[0].score)
        finally:
            analyst.close()

    with ThreadPoolExecutor(workers) as pool:
        futs = [pool.submit(worker) for _ in range(workers)]
        for f in futs:
            f.result()
    return best_move, best_score


def run_donnager_batch(
    obs: np.ndarray,
    binary: Path,
    net_path: Path,
    visits: int,
    synchro_margin: bool,
    workers: int = 12,
    threads_per_worker: int = 1,
    prior_temperature: float = 2.0,
) -> dict[str, np.ndarray]:
    """Runs `donnager gtp` on every position in `obs` (N, 8, 8, 2) bool with mover as black.
    Returns dict of arrays: move (N,) int32, eval_discs (N,) float32, q (N,) float32,
    wdl_value (N,) float32, margin_median (N,) float32, visits_done (N,) int32."""
    me, opp = bitboards(obs)
    n = len(obs)
    moves = np.full(n, -1, np.int32)
    eval_discs = np.full(n, np.nan, np.float32)
    q_vals = np.full(n, np.nan, np.float32)
    wdl_vals = np.full(n, np.nan, np.float32)
    margin_med = np.full(n, np.nan, np.float32)
    visits_done = np.zeros(n, np.int32)

    lock = threading.Lock()
    nxt = [0]
    done = [0]
    t0 = time.perf_counter()

    def worker() -> None:
        cmd = [
            str(binary),
            "gtp",
            "--net",
            str(net_path),
            "--visits",
            str(visits),
            "--synchro-margin",
            "1" if synchro_margin else "0",
            "--threads",
            str(threads_per_worker),
            "--prior-temperature",
            str(prior_temperature),
            "--random-symmetry",
            "0",
            "--solve",
            "0",
            "--verbose",
        ]
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert proc.stdin is not None and proc.stdout is not None
        try:
            while True:
                with lock:
                    i = nxt[0]
                    nxt[0] += 1
                if i >= n:
                    break
                bstr = board_string(int(me[i]), int(opp[i]), "*", "O", "-")
                proc.stdin.write(f"setboard {bstr} b\ngenmove b\n")
                proc.stdin.flush()
                # Read setboard response ("=\n\n") then genmove verbose + "= <move>\n\n"
                responses = 0
                in_resp = False
                info_json = None
                parsed_eval = math.nan
                chosen = -1
                while responses < 2:
                    line = proc.stdout.readline()
                    if line == "":
                        raise RuntimeError(f"donnager exited early at pos {i}")
                    s = line.strip()
                    if not in_resp:
                        if s.startswith(("=", "?")):
                            in_resp = True
                            if s.startswith("?"):
                                raise RuntimeError(f"donnager error at pos {i}: {s}")
                            if responses == 1:
                                tok = s.lstrip("=").strip()
                                chosen = action(tok)
                        else:
                            m_info = _MOVE_INFO_RE.match(s)
                            if m_info:
                                info_json = json.loads(m_info.group(1))
                            else:
                                m_ev = _EVAL_LINE_RE.search(s)
                                if m_ev:
                                    parsed_eval = float(m_ev.group(1))
                    else:
                        if s == "":
                            in_resp = False
                            responses += 1
                moves[i] = chosen
                eval_discs[i] = parsed_eval
                if info_json is not None and "mcts" in info_json:
                    mc = info_json["mcts"]
                    q_vals[i] = float(mc.get("q", math.nan))
                    visits_done[i] = int(mc.get("visits", 0))
                    out = mc.get("outcome") or {}
                    if "p_win" in out and "p_loss" in out:
                        wdl_vals[i] = float(out["p_win"]) - float(out["p_loss"])
                    if "margin_median" in out:
                        margin_med[i] = float(out["margin_median"])
                with lock:
                    done[0] += 1
                    if n >= 200 and (done[0] % 200 == 0 or done[0] == n):
                        dt = time.perf_counter() - t0
                        print(
                            f"    donnager v={visits} sm={int(synchro_margin)}: "
                            f"{done[0]}/{n} ({dt:.1f}s)",
                            flush=True,
                        )
        finally:
            try:
                proc.stdin.write("quit\n")
                proc.stdin.flush()
            except OSError:
                pass
            proc.kill()
            proc.wait()

    with ThreadPoolExecutor(workers) as pool:
        futs = [pool.submit(worker) for _ in range(workers)]
        for f in futs:
            f.result()

    return {
        "move": moves,
        "eval_discs": eval_discs,
        "q": q_vals,
        "wdl_value": wdl_vals,
        "margin_median": margin_med,
        "visits_done": visits_done,
    }


def clustered_mean_se(
    values: np.ndarray, clusters: np.ndarray, weights: np.ndarray | None = None
) -> tuple[float, float]:
    """Weighted mean and cluster-robust standard error (resampling clusters together)."""
    values = np.asarray(values, np.float64)
    w = np.ones_like(values) if weights is None else np.asarray(weights, np.float64)
    total = w.sum()
    if total <= 0:
        return math.nan, math.nan
    mean = float((w * values).sum() / total)
    _, inv = np.unique(clusters, return_inverse=True)
    dev = w * (values - mean)
    sums = np.bincount(inv, weights=dev)
    se = float(math.sqrt(np.sum(sums**2)) / total)
    return mean, se


def linear_slope_intercept(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """OLS slope and intercept of y on x."""
    if len(x) < 2 or np.std(x) < 1e-9:
        return math.nan, math.nan
    xm, ym = float(np.mean(x)), float(np.mean(y))
    slope = float(np.sum((x - xm) * (y - ym)) / np.sum((x - xm) ** 2))
    return slope, ym - slope * xm


def post_strat_weights(
    buckets: list[str],
    mask: np.ndarray,
    natural_props: dict[str, float],
) -> np.ndarray:
    """Inverse-probability post-stratification weights so sample bucket proportions match
    `natural_props` over positions selected by `mask`."""
    idx = np.nonzero(mask)[0]
    bkts = [buckets[i] for i in idx]
    counts = {b: sum(1 for x in bkts if x == b) for b in natural_props}
    n = len(idx)
    w = np.ones(n, np.float64)
    for k, b in enumerate(bkts):
        if b in natural_props and counts[b] > 0:
            w[k] = (natural_props[b] * n) / counts[b]
    return w


def cmd_neutrality(args: argparse.Namespace) -> None:
    es = EngineSet.load(args.set).symmetrized()
    rng = np.random.default_rng(args.seed)
    indices = []
    for arm in ARM_NAMES:
        si = es.source_names.index(arm)
        pool = np.nonzero((es.source == si) & (es.empties == 50))[0]
        picked = rng.choice(pool, size=min(args.per_arm, len(pool)), replace=False)
        indices.append(picked)
    sel = np.concatenate(indices)
    print(f"Scoring {len(sel)} e=50 positions with Edax L{args.level}...", flush=True)
    ed_move, ed_score = run_edax_analyst(es.obs[sel], args.level, workers=args.workers)

    best_nr = (
        np.where(es.legal[sel], es.scores[sel], -999).max(axis=1).astype(np.float64)
    )
    ed_on_nr = np.array(
        [float(es.scores[sel[k], ed_move[k]]) for k in range(len(sel))], np.float64
    )
    ed_regret_vs_nr = best_nr - ed_on_nr
    score_diff = ed_score - best_nr

    report: dict[str, Any] = {"edax_level": args.level, "arms": {}}
    print("\n=== Labeller Neutrality (Edax L24 vs NR L26 at e=50) ===")
    print(
        f"{'arm':20s} {'n':>4s} {'mean(Ed-NR)':>12s} {'MAE(Ed,NR)':>11s} "
        f"{'best_agree':>11s} {'NR_reg(Ed)':>11s}"
    )
    for arm in ARM_NAMES:
        si = es.source_names.index(arm)
        m = es.source[sel] == si
        row = {
            "n": int(m.sum()),
            "mean_diff": float(score_diff[m].mean()),
            "mae": float(np.abs(score_diff[m]).mean()),
            "best_agree": float((ed_regret_vs_nr[m] == 0).mean()),
            "edax_regret_under_nr": float(ed_regret_vs_nr[m].mean()),
        }
        report["arms"][arm] = row
        print(
            f"{arm:20s} {row['n']:4d} {row['mean_diff']:+12.3f} {row['mae']:11.3f} "
            f"{row['best_agree']:11.3f} {row['edax_regret_under_nr']:11.3f}"
        )
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=2))
        print(f"Wrote {args.out}")


def score_fp32_checkpoint(
    obs: np.ndarray, ckpt_path: str, net_spec: str
) -> dict[str, np.ndarray]:
    """Forward pass of a JAX/Equinox checkpoint returning logits, value, and expected margin."""
    import equinox as eqx
    import jax
    import jax.numpy as jnp
    from game import MARGINS, load_checkpoint

    from core.networks.utils import apply_nn_with_outputs

    net, (nn_params, nn_state) = load_checkpoint(ckpt_path, net_spec, "float32")
    static = eqx.filter(net, eqx.is_inexact_array, inverse=True)
    model = eqx.nn.inference_mode(eqx.combine(nn_params, static))
    bins = jnp.asarray(MARGINS, jnp.float32)

    @jax.jit
    def fwd(x):
        (logits, value, outputs), _ = apply_nn_with_outputs(model, nn_state, x)
        probs = jax.nn.softmax(outputs["score"].astype(jnp.float32), axis=-1)
        em = jnp.sum(probs * bins, axis=-1)
        return logits.astype(jnp.float32), value.reshape(-1).astype(jnp.float32), em

    lg_l, v_l, m_l = [], [], []
    bs = 512
    for i in range(0, len(obs), bs):
        chunk = obs[i : i + bs]
        pad = bs - len(chunk)
        if pad:
            chunk = np.concatenate([chunk, np.repeat(chunk[:1], pad, axis=0)], axis=0)
        lg, v, em = fwd(jnp.asarray(chunk))
        lg_l.append(np.asarray(lg[: bs - pad]))
        v_l.append(np.asarray(v[: bs - pad]))
        m_l.append(np.asarray(em[: bs - pad]))
    return {
        "logits": np.concatenate(lg_l),
        "value": np.concatenate(v_l),
        "margin": np.concatenate(m_l),
    }


def summarize_fp32_slice(
    logits: np.ndarray,
    value: np.ndarray,
    margin: np.ndarray,
    legal: np.ndarray,
    scores: np.ndarray,
    clusters: np.ndarray,
    weights: np.ndarray | None = None,
    prior_temp: float = 2.0,
) -> dict[str, float]:
    """Computes full policy, WDL, and margin-head metrics with clustered SEs on a slice."""
    n = len(value)
    if n == 0:
        return {"n": 0}
    best = np.where(legal, scores, -np.inf).max(axis=1)
    loss = np.where(legal, best[:, None] - scores, 0.0)
    rand_reg = loss.sum(axis=1) / legal.sum(axis=1)

    masked_logits = np.where(legal, logits, -1e30)
    top_act = np.argmax(masked_logits, axis=1)
    regret = loss[np.arange(n), top_act]
    top1 = (regret == 0).astype(np.float64)

    # softmax at T=1 for exp_regret, T=prior_temp for result_change (matching validation.py)
    shifted1 = masked_logits - masked_logits.max(axis=1, keepdims=True)
    p1 = np.where(legal, np.exp(shifted1), 0.0)
    p1 /= np.maximum(p1.sum(axis=1, keepdims=True), 1e-12)
    exp_regret = (p1 * loss).sum(axis=1)

    shifted_t = (masked_logits / prior_temp) - (masked_logits / prior_temp).max(
        axis=1, keepdims=True
    )
    pt = np.where(legal, np.exp(shifted_t), 0.0)
    pt /= np.maximum(pt.sum(axis=1, keepdims=True), 1e-12)
    z = np.sign(best)
    worsens = legal & (np.sign(scores) < z[:, None])
    res_change = np.where(worsens, pt, 0.0).sum(axis=1)

    val_mse = (value - z) ** 2
    decided = z != 0
    val_sign_arr = (np.sign(value) == z).astype(np.float64)
    m_err = margin - best
    m_abs = np.abs(m_err)
    m_sq = m_err**2
    # Signed compression error: negative means under-predicting magnitude of lopsided position
    signed_mag_err = np.where(decided, np.sign(best) * (margin - best), 0.0)

    w = np.ones(n, np.float64) if weights is None else np.asarray(weights, np.float64)
    out: dict[str, float] = {"n": int(n)}
    for name, arr in [
        ("top1", top1),
        ("regret", regret),
        ("exp_regret", exp_regret),
        ("rand_regret", rand_reg),
        ("norm_exp_regret", exp_regret / np.maximum(rand_reg, 1e-6)),
        ("result_change", res_change),
        ("value_mse", val_mse),
        ("margin_mae", m_abs),
        ("margin_mse", m_sq),
        ("mean_abs_best", np.abs(best)),
    ]:
        mu, se = clustered_mean_se(arr, clusters, w)
        out[name] = mu
        out[f"{name}_se"] = se
    out["margin_rmse"] = math.sqrt(max(out["margin_mse"], 0.0))
    out["exp_regret_over_rand"] = out["exp_regret"] / max(out["rand_regret"], 1e-9)
    if decided.any():
        vs_mu, vs_se = clustered_mean_se(
            val_sign_arr[decided], clusters[decided], w[decided]
        )
        out["value_sign"] = vs_mu
        out["value_sign_se"] = vs_se
        sb_mu, sb_se = clustered_mean_se(
            signed_mag_err[decided], clusters[decided], w[decided]
        )
        out["signed_mag_bias"] = sb_mu
        out["signed_mag_bias_se"] = sb_se
    else:
        out["value_sign"] = math.nan
        out["value_sign_se"] = math.nan
        out["signed_mag_bias"] = math.nan
        out["signed_mag_bias_se"] = math.nan
    slope, intercept = linear_slope_intercept(best, margin)
    out["margin_slope"] = slope
    out["margin_intercept"] = intercept
    return out


def summarize_move_eval_slice(
    chosen_move: np.ndarray,
    pred_margin: np.ndarray,
    pred_wdl: np.ndarray | None,
    legal: np.ndarray,
    scores: np.ndarray,
    clusters: np.ndarray,
    weights: np.ndarray | None = None,
) -> dict[str, float]:
    """Summarizes an engine or INT8/searched donnager run (greedy move + margin + optional WDL)."""
    n = len(chosen_move)
    if n == 0:
        return {"n": 0}
    best = np.where(legal, scores, -np.inf).max(axis=1)
    loss = np.where(legal, best[:, None] - scores, 0.0)
    rand_reg = loss.sum(axis=1) / legal.sum(axis=1)
    regret = loss[np.arange(n), chosen_move]
    top1 = (regret == 0).astype(np.float64)
    z = np.sign(best)
    decided = z != 0
    m_abs = np.abs(pred_margin - best)
    m_sq = (pred_margin - best) ** 2
    w = np.ones(n, np.float64) if weights is None else np.asarray(weights, np.float64)

    out: dict[str, float] = {"n": int(n)}
    for name, arr in [
        ("top1", top1),
        ("regret", regret),
        ("rand_regret", rand_reg),
        ("margin_mae", m_abs),
        ("margin_mse", m_sq),
    ]:
        mu, se = clustered_mean_se(arr, clusters, w)
        out[name] = mu
        out[f"{name}_se"] = se
    out["margin_rmse"] = math.sqrt(max(out["margin_mse"], 0.0))
    out["regret_over_rand"] = out["regret"] / max(out["rand_regret"], 1e-9)
    slope, intercept = linear_slope_intercept(best, pred_margin)
    out["margin_slope"] = slope
    out["margin_intercept"] = intercept
    if decided.any():
        sb_mu, sb_se = clustered_mean_se(
            np.sign(best[decided]) * (pred_margin[decided] - best[decided]),
            clusters[decided],
            w[decided],
        )
        out["signed_mag_bias"] = sb_mu
        out["signed_mag_bias_se"] = sb_se
    if pred_wdl is not None:
        vm_mu, vm_se = clustered_mean_se((pred_wdl - z) ** 2, clusters, w)
        out["value_mse"] = vm_mu
        out["value_mse_se"] = vm_se
        if decided.any():
            vs_mu, vs_se = clustered_mean_se(
                (np.sign(pred_wdl[decided]) == z[decided]).astype(np.float64),
                clusters[decided],
                w[decided],
            )
            out["value_sign"] = vs_mu
            out["value_sign_se"] = vs_se
    return out


def cmd_stage1(args: argparse.Namespace) -> None:
    es = EngineSet.load(args.set).symmetrized()
    meta = json.loads(Path(args.meta).read_text())
    assert len(es) == len(meta["bands"]), "set and meta length mismatch"
    bands_arr = np.array(meta["bands"])
    arch_bkts = meta["archive_eval_buckets"]
    nat_props = meta["natural_ggs_eval_buckets"]

    scores_f = es.scores.astype(np.float64)
    best_all = np.where(es.legal, scores_f, -np.inf).max(axis=1)
    true_bkt_arr = np.array([eval_bucket(abs(float(x))) for x in best_all])

    # Default checkpoints to score
    ckpts: list[tuple[str, str, str]] = []
    for item in args.checkpoint:
        label, path = item.split("=", 1)
        ckpts.append((label, path, SCAN9X64_NET))
    if not ckpts:
        candidates = [
            ("r1574e3777", str(CACHE_DIR / "arm-runs/1574/avg8/3777.eqx")),
            ("r1472e3600", str(CACHE_DIR / "arm-runs/1472/avg8/3600.eqx")),
            ("margin_main_e499", str(CACHE_DIR / "arm-runs/1621/avg4/499.eqx")),
        ]
        # Add latest #1622 checkpoint if synced locally
        r1622_dir = CACHE_DIR / "arm-runs/1622/avg8"
        if r1622_dir.is_dir():
            eqxs = sorted(r1622_dir.glob("*.eqx"), key=lambda p: int(p.stem))
            if eqxs:
                candidates.append((f"margin_main_e{eqxs[-1].stem}", str(eqxs[-1])))
        for label, p in candidates:
            if Path(p).exists():
                ckpts.append((label, p, SCAN9X64_NET))

    results: dict[str, Any] = {
        "set": str(args.set),
        "positions": len(es),
        "fp32": {},
        "int8": {},
        "edax_l6": {},
    }

    # Define band slices (individual bands + pooled early 40-50 and 44-50)
    band_masks = {bname: (bands_arr == bname) for bname, _, _, _ in BANDS}
    band_masks["e44_50"] = (es.empties >= 44) & (es.empties <= 50)
    band_masks["e40_50"] = (es.empties >= 40) & (es.empties <= 50)

    def eval_fp32_table(preds: dict[str, np.ndarray]) -> dict[str, Any]:
        tbl: dict[str, Any] = {
            "by_arm_band": {},
            "by_arm_bucket_e50": {},
            "by_arm_bucket_e44_50": {},
            "s8r14_natural": {},
        }
        for arm in es.source_names:
            si = es.source_names.index(arm)
            am = es.source == si
            tbl["by_arm_band"][arm] = {}
            for bname, bm in band_masks.items():
                m = am & bm
                if not m.any():
                    continue
                w = None
                if arm in ("s8r14-rs1", "s8r14-rs2"):
                    gen = "rs1" if arm == "s8r14-rs1" else "rs2"
                    w = post_strat_weights(arch_bkts, m, nat_props[gen])
                tbl["by_arm_band"][arm][bname] = summarize_fp32_slice(
                    preds["logits"][m],
                    preds["value"][m],
                    preds["margin"][m],
                    es.legal[m],
                    scores_f[m],
                    es.game[m],
                    weights=w,
                )
            for tag, bm in [
                ("by_arm_bucket_e50", band_masks["e50"]),
                ("by_arm_bucket_e44_50", band_masks["e44_50"]),
            ]:
                tbl[tag][arm] = {}
                for bkt in EVAL_BUCKETS:
                    m = am & bm & (true_bkt_arr == bkt)
                    if m.any():
                        tbl[tag][arm][bkt] = summarize_fp32_slice(
                            preds["logits"][m],
                            preds["value"][m],
                            preds["margin"][m],
                            es.legal[m],
                            scores_f[m],
                            es.game[m],
                        )
        # Combined s8r14 (50% rs1 + 50% rs2, each post-stratified to natural GGS buckets)
        si_rs1, si_rs2 = (
            es.source_names.index("s8r14-rs1"),
            es.source_names.index("s8r14-rs2"),
        )
        for bname, bm in band_masks.items():
            m1 = (es.source == si_rs1) & bm
            m2 = (es.source == si_rs2) & bm
            m = m1 | m2
            if not m.any():
                continue
            w = np.zeros(m.sum(), np.float64)
            idx = np.nonzero(m)[0]
            w1 = post_strat_weights(arch_bkts, m1, nat_props["rs1"])
            w2 = post_strat_weights(arch_bkts, m2, nat_props["rs2"])
            w1 /= w1.sum()
            w2 /= w2.sum()
            w[es.source[idx] == si_rs1] = 0.5 * w1
            w[es.source[idx] == si_rs2] = 0.5 * w2
            tbl["s8r14_natural"][bname] = summarize_fp32_slice(
                preds["logits"][m],
                preds["value"][m],
                preds["margin"][m],
                es.legal[m],
                scores_f[m],
                es.game[m],
                weights=w,
            )
        return tbl

    for label, path, spec in ckpts:
        print(f"Scoring FP32 checkpoint {label} ({path})...", flush=True)
        preds = score_fp32_checkpoint(es.obs, path, spec)
        results["fp32"][label] = eval_fp32_table(preds)

    # INT8 raw forward pass via donnager --visits 1 --synchro-margin 1
    if Path(args.donnager).exists() and Path(args.native_net).exists():
        print(
            f"Scoring INT8 native net ({args.native_net}) via donnager --visits 1...",
            flush=True,
        )
        int8 = run_donnager_batch(
            es.obs,
            Path(args.donnager),
            Path(args.native_net),
            visits=1,
            synchro_margin=True,
            workers=args.workers,
            threads_per_worker=1,
        )
        # In SynchroMargin mode, eval_discs is exact backed-up/root expected disc margin.
        int8_tbl: dict[str, Any] = {
            "by_arm_band": {},
            "by_arm_bucket_e50": {},
            "s8r14_natural": {},
        }
        for arm in es.source_names:
            si = es.source_names.index(arm)
            am = es.source == si
            int8_tbl["by_arm_band"][arm] = {}
            for bname, bm in band_masks.items():
                m = am & bm
                if not m.any():
                    continue
                w = None
                if arm in ("s8r14-rs1", "s8r14-rs2"):
                    gen = "rs1" if arm == "s8r14-rs1" else "rs2"
                    w = post_strat_weights(arch_bkts, m, nat_props[gen])
                int8_tbl["by_arm_band"][arm][bname] = summarize_move_eval_slice(
                    int8["move"][m],
                    int8["eval_discs"][m],
                    int8["wdl_value"][m],
                    es.legal[m],
                    scores_f[m],
                    es.game[m],
                    weights=w,
                )
            int8_tbl["by_arm_bucket_e50"][arm] = {}
            for bkt in EVAL_BUCKETS:
                m = am & band_masks["e50"] & (true_bkt_arr == bkt)
                if m.any():
                    int8_tbl["by_arm_bucket_e50"][arm][bkt] = summarize_move_eval_slice(
                        int8["move"][m],
                        int8["eval_discs"][m],
                        int8["wdl_value"][m],
                        es.legal[m],
                        scores_f[m],
                        es.game[m],
                    )
        results["int8"]["r1574e3777"] = int8_tbl

    # External difficulty anchor: Edax level 6
    print(
        f"Scoring Edax L{args.edax_anchor_level} external anchor across {len(es)} positions...",
        flush=True,
    )
    ed_move, ed_score = run_edax_analyst(
        es.obs, args.edax_anchor_level, workers=args.workers
    )
    ed_tbl: dict[str, Any] = {
        "by_arm_band": {},
        "by_arm_bucket_e50": {},
        "s8r14_natural": {},
    }
    for arm in es.source_names:
        si = es.source_names.index(arm)
        am = es.source == si
        ed_tbl["by_arm_band"][arm] = {}
        for bname, bm in band_masks.items():
            m = am & bm
            if not m.any():
                continue
            w = None
            if arm in ("s8r14-rs1", "s8r14-rs2"):
                gen = "rs1" if arm == "s8r14-rs1" else "rs2"
                w = post_strat_weights(arch_bkts, m, nat_props[gen])
            ed_tbl["by_arm_band"][arm][bname] = summarize_move_eval_slice(
                ed_move[m],
                ed_score[m],
                None,
                es.legal[m],
                scores_f[m],
                es.game[m],
                weights=w,
            )
        ed_tbl["by_arm_bucket_e50"][arm] = {}
        for bkt in EVAL_BUCKETS:
            m = am & band_masks["e50"] & (true_bkt_arr == bkt)
            if m.any():
                ed_tbl["by_arm_bucket_e50"][arm][bkt] = summarize_move_eval_slice(
                    ed_move[m],
                    ed_score[m],
                    None,
                    es.legal[m],
                    scores_f[m],
                    es.game[m],
                )
    results["edax_l6"] = ed_tbl

    out_path = Path(args.out)
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\nWrote Stage 1 results to {out_path}", flush=True)

    # Print readable summary for r1574e3777
    if "r1574e3777" in results["fp32"]:
        r = results["fp32"]["r1574e3777"]
        print(
            "\n=== Stage 1 Summary: r1574e3777 (FP32, GGS-natural post-stratified for s8r14) ==="
        )
        for bname in ("e50", "e48_49", "e44_47", "e40_43", "e32_37", "e44_50"):
            print(f"\n--- Band {bname} ---")
            print(
                f"{'arm':20s} {'n':>4s} {'top1':>7s} {'regret':>8s} {'exp_reg':>8s} "
                f"{'exp/rnd':>8s} {'val_mse':>8s} {'m_mae':>7s} {'m_slope':>8s} {'Ed6_reg':>8s}"
            )
            for arm in [*ARM_NAMES, ARCHIVE_CHECK_ARM]:
                row = r["by_arm_band"].get(arm, {}).get(bname)
                if not row:
                    continue
                ed_row = results["edax_l6"]["by_arm_band"].get(arm, {}).get(bname, {})
                print(
                    f"{arm:20s} {row['n']:4d} {row['top1']:7.3f} {row['regret']:8.3f} "
                    f"{row['exp_regret']:8.3f} {row['exp_regret_over_rand']:8.3f} "
                    f"{row['value_mse']:8.3f} {row['margin_mae']:7.3f} "
                    f"{row['margin_slope']:8.3f} {ed_row.get('regret', math.nan):8.3f}"
                )


def cmd_stage2(args: argparse.Namespace) -> None:
    es = EngineSet.load(args.set).symmetrized()
    meta = json.loads(Path(args.meta).read_text())
    bands_arr = np.array(meta["bands"])
    arch_bkts = meta["archive_eval_buckets"]
    nat_props = meta["natural_ggs_eval_buckets"]
    scores_f = es.scores.astype(np.float64)
    best_all = np.where(es.legal, scores_f, -np.inf).max(axis=1)
    true_bkt_arr = np.array([eval_bucket(abs(float(x))) for x in best_all])

    # Stratified subsample: 250 per arm (100 at e50, 50 at e48_49, 50 at e44_47, 50 at e32_37) = 1,000 pos
    rng = np.random.default_rng(args.seed)
    sub_quotas = [
        ("e50", args.n_e50),
        ("e48_49", args.n_other),
        ("e44_47", args.n_other),
        ("e32_37", args.n_other),
    ]
    sel_list = []
    for arm in ARM_NAMES:
        si = es.source_names.index(arm)
        for bname, q in sub_quotas:
            if arm in ("s8r14-rs1", "s8r14-rs2"):
                # Keep balanced representation of archive eval buckets
                bqs = {b: round(q * EVAL_BUCKET_SHARES[b]) for b in EVAL_BUCKETS}
                bqs["lopsided"] += q - sum(bqs.values())
                for bkt, bq in bqs.items():
                    pool = np.nonzero(
                        (es.source == si)
                        & (bands_arr == bname)
                        & (np.array(arch_bkts) == bkt)
                    )[0]
                    sel_list.append(
                        rng.choice(pool, size=min(bq, len(pool)), replace=False)
                    )
            else:
                pool = np.nonzero((es.source == si) & (bands_arr == bname))[0]
                sel_list.append(rng.choice(pool, size=min(q, len(pool)), replace=False))
    sel = np.concatenate(sel_list)
    print(
        f"Stage 2 subsample: {len(sel)} positions across {len(ARM_NAMES)} arms",
        flush=True,
    )

    configs: list[tuple[str, int, bool]] = [
        ("sm_v1", 1, True),
        ("sm_v128", 128, True),
        ("sm_v1024", 1024, True),
        ("sm_v16384", 16384, True),
        ("sm_v100000", 100000, True),
        ("wdl_v1024", 1024, False),
        ("wdl_v16384", 16384, False),
    ]
    if args.max_visits is not None:
        configs = [c for c in configs if c[1] <= args.max_visits]

    out: dict[str, Any] = {
        "set": str(args.set),
        "net": str(args.native_net),
        "donnager": str(args.donnager),
        "subsample_n": len(sel),
        "configs": {},
    }

    sub_obs = es.obs[sel]
    sub_legal = es.legal[sel]
    sub_scores = scores_f[sel]
    sub_game = es.game[sel]
    sub_src = es.source[sel]
    sub_bands = bands_arr[sel]
    sub_arch_bkts = [arch_bkts[int(i)] for i in sel]
    sub_true_bkts = true_bkt_arr[sel]

    band_groups = {
        "e50": sub_bands == "e50",
        "e48_49": sub_bands == "e48_49",
        "e44_47": sub_bands == "e44_47",
        "e44_50": (sub_bands == "e50")
        | (sub_bands == "e48_49")
        | (sub_bands == "e44_47"),
        "e32_37": sub_bands == "e32_37",
    }

    for cname, visits, sm in configs:
        print(
            f"Running {cname} (visits={visits}, synchro_margin={int(sm)})...",
            flush=True,
        )
        res = run_donnager_batch(
            sub_obs,
            Path(args.donnager),
            Path(args.native_net),
            visits=visits,
            synchro_margin=sm,
            workers=args.workers,
            threads_per_worker=args.threads_per_worker,
        )
        cfg_tbl: dict[str, Any] = {
            "by_arm_band": {},
            "by_arm_bucket_e44_50": {},
            "s8r14_natural": {},
        }
        for arm in ARM_NAMES:
            si = es.source_names.index(arm)
            am = sub_src == si
            cfg_tbl["by_arm_band"][arm] = {}
            for bname, bm in band_groups.items():
                m = am & bm
                if not m.any():
                    continue
                w = None
                if arm in ("s8r14-rs1", "s8r14-rs2"):
                    gen = "rs1" if arm == "s8r14-rs1" else "rs2"
                    w = post_strat_weights(sub_arch_bkts, m, nat_props[gen])
                cfg_tbl["by_arm_band"][arm][bname] = summarize_move_eval_slice(
                    res["move"][m],
                    res["eval_discs"][m],
                    res["wdl_value"][m],
                    sub_legal[m],
                    sub_scores[m],
                    sub_game[m],
                    weights=w,
                )
            cfg_tbl["by_arm_bucket_e44_50"][arm] = {}
            for bkt in EVAL_BUCKETS:
                m = am & band_groups["e44_50"] & (sub_true_bkts == bkt)
                if m.any():
                    cfg_tbl["by_arm_bucket_e44_50"][arm][bkt] = (
                        summarize_move_eval_slice(
                            res["move"][m],
                            res["eval_discs"][m],
                            res["wdl_value"][m],
                            sub_legal[m],
                            sub_scores[m],
                            sub_game[m],
                        )
                    )
        # Combined s8r14 natural
        si_rs1, si_rs2 = (
            es.source_names.index("s8r14-rs1"),
            es.source_names.index("s8r14-rs2"),
        )
        for bname, bm in band_groups.items():
            m1 = (sub_src == si_rs1) & bm
            m2 = (sub_src == si_rs2) & bm
            m = m1 | m2
            if not m.any():
                continue
            w = np.zeros(m.sum(), np.float64)
            idx = np.nonzero(m)[0]
            w1 = post_strat_weights(sub_arch_bkts, m1, nat_props["rs1"])
            w2 = post_strat_weights(sub_arch_bkts, m2, nat_props["rs2"])
            w1 /= w1.sum()
            w2 /= w2.sum()
            w[sub_src[idx] == si_rs1] = 0.5 * w1
            w[sub_src[idx] == si_rs2] = 0.5 * w2
            cfg_tbl["s8r14_natural"][bname] = summarize_move_eval_slice(
                res["move"][m],
                res["eval_discs"][m],
                res["wdl_value"][m],
                sub_legal[m],
                sub_scores[m],
                sub_game[m],
                weights=w,
            )
        out["configs"][cname] = cfg_tbl

    out_path = Path(args.out)
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nWrote Stage 2 results to {out_path}", flush=True)

    print("\n=== Stage 2 Summary: Greedy Disc Regret (e44_50 pooled / e50) ===")
    print(
        f"{'config':12s} {'xot-seen':>10s} {'unseen':>10s} {'s8r14-rs2':>10s} "
        f"{'s8r14-rs1':>10s} {'s8r14_nat':>10s} {'nat-unseen':>11s} {'e32_37_gap':>11s}"
    )
    for cname, _, _ in configs:
        c = out["configs"][cname]
        xs = c["by_arm_band"]["xot-seen"]["e44_50"]["regret"]
        un = c["by_arm_band"]["legal-unseen-even"]["e44_50"]["regret"]
        r2 = c["by_arm_band"]["s8r14-rs2"]["e44_50"]["regret"]
        r1 = c["by_arm_band"]["s8r14-rs1"]["e44_50"]["regret"]
        sn = c["s8r14_natural"]["e44_50"]["regret"]
        mid_gap = (
            c["s8r14_natural"]["e32_37"]["regret"]
            - c["by_arm_band"]["legal-unseen-even"]["e32_37"]["regret"]
        )
        print(
            f"{cname:12s} {xs:10.3f} {un:10.3f} {r2:10.3f} {r1:10.3f} "
            f"{sn:10.3f} {sn - un:+11.3f} {mid_gap:+11.3f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Early-game s8r14 vs XOT generalization probe."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser(
        "build",
        help="Sample 4 arms, roll out with Edax L16 vs NR L16, save positions.npz",
    )
    p.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    p.add_argument("--ggs-db", default=str(GGS_ARCHIVE_DB))
    p.add_argument("--starts-per-arm", type=int, default=600)
    p.add_argument("--archive-check", type=int, default=200)
    p.add_argument("--rollout-level", type=int, default=16)
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--seed", type=int, default=0)

    p = sub.add_parser(
        "neutrality", help="Check Edax L24 vs NR L26 neutrality on e=50 subsample"
    )
    p.add_argument("--set", default=str(DEFAULT_SET))
    p.add_argument("--level", type=int, default=24)
    p.add_argument("--per-arm", type=int, default=50)
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=None)

    p = sub.add_parser("stage1", help="Raw FP32, INT8, and Edax L6 DiD probe")
    p.add_argument("--set", default=str(DEFAULT_SET))
    p.add_argument("--meta", default=str(DEFAULT_META))
    p.add_argument(
        "--checkpoint", action="append", default=[], help="LABEL=PATH (repeatable)"
    )
    p.add_argument("--donnager", default=str(DEFAULT_DONNAGER))
    p.add_argument("--native-net", default=str(DEFAULT_NATIVE_NET))
    p.add_argument("--edax-anchor-level", type=int, default=6)
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--out", required=True)

    p = sub.add_parser("stage2", help="donnager SynchroMargin & WDL search ladder")
    p.add_argument("--set", default=str(DEFAULT_SET))
    p.add_argument("--meta", default=str(DEFAULT_META))
    p.add_argument("--donnager", default=str(DEFAULT_DONNAGER))
    p.add_argument("--native-net", default=str(DEFAULT_NATIVE_NET))
    p.add_argument("--n-e50", type=int, default=100)
    p.add_argument("--n-other", type=int, default=50)
    p.add_argument("--max-visits", type=int, default=None)
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--threads-per-worker", type=int, default=1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)

    args = parser.parse_args()
    {
        "build": cmd_build,
        "neutrality": cmd_neutrality,
        "stage1": cmd_stage1,
        "stage2": cmd_stage2,
    }[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
