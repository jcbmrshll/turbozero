# FlipSight Evaluation Foundation (`games/othello/flipsight_eval/`)

Permanent FlipSight validation set builder, exact GGS `s8r12` reachability classifier,
and unified slice evaluator for Othello distillation and architecture experiments.

## Why this exists

Training on GGS `s8r12` openings covers only ~51–53% of FlipSight `random12` openings.
Evaluating only on `nr26-ggs-25k.bin` misses the ~47–49% OOD FlipSight distribution
(both **hard-OOD** openings with corner/C/X discs or `<= 3` discs per side, and
**soft-OOD** openings that avoid near-corners yet remain unreachable by `Othello::start()`).

This package standardizes:
1. **Exact opening classification** (`reachability.py`) — deterministic, zero-approximation
   reachability against `Othello::start()` (`scattered(12)` + backward depth-7 `played(5→12)`).
2. **Versioned validation sets** (`build_val_set.py`) — standard 80-byte `EngineScore` `.bin`
   files paired with `.meta.npz` slice sidecars (`is_start`, `is_in_dist`, `is_hard_ood`,
   `empties`, `best_margin`, `closeness`, `is_divergence`, `match_id`).
3. **Unified slice reporting** (`eval_slices.py`) — Markdown + JSON tables across all
   FlipSight slices for both MCTS `visits_curve` `.moves` files and static network scores.

## Modules

- `reachability.py`: Exact GGS `s8r12` reachability (`is_ggs_reachable`, `is_hard_ood`,
  `classify_opening`, `find_played_witness`) and FlipSight `random12` opening helpers.
- `build_val_set.py`: Builds `<prefix>.bin` + `<prefix>.meta.npz` from fresh `random12`
  starts and FlipSight bot-game logs (including synchro divergence points), supports
  `--estimate-only` and `--tag-existing` for retrofitting metadata onto existing `.bin` sets.
- `eval_slices.py`: Evaluates `--moves`, `--scores`, `--static-json`, and/or
  `--scorer-bin` + `--weights` across all canonical slices with paired 95% CIs and
  `>=4d` blunder counts at 8k visits.

## Usage

### 1. Estimate a permanent validation set before labeling

```bash
uv run games/othello/flipsight_eval/build_val_set.py \
    --count 5000 --level 22 --threads 16 --estimate-only
```

To label the permanent set on `razorback` (when the live bot is off):

```bash
arm progress -- uv run games/othello/flipsight_eval/build_val_set.py \
    --count 5000 --level 22 --threads 16 \
    --out-prefix ~/.cache/turbozero/othello/engine-sets/flipsight-nr22-5k
```

Adding `--end-depth 24` keeps exact solving up to 24 empty squares and caps 25–27e at
depth-22 midgame search, cutting labeling wall time by roughly 2.4×.

### 2. Retrofit metadata onto an existing `.bin`

```bash
uv run games/othello/flipsight_eval/build_val_set.py \
    --tag-existing flipsight_2000.bin --out-prefix flipsight_2000
```

### 3. Evaluate MCTS `.moves` curves and/or static predictions

```bash
# MCTS visits curves (paired 95% CIs vs first model + >=4d blunders at 8k)
uv run games/othello/flipsight_eval/eval_slices.py \
    --bin flipsight-nr22-5k.bin \
    --moves baseline=base.moves,cand=cand.moves \
    --out-json report.json

# Per-position static predictions (.npz with value, logits, optional after_values)
uv run games/othello/flipsight_eval/eval_slices.py \
    --bin flipsight-nr22-5k.bin \
    --scores baseline=base.npz,cand=cand.npz

# Compiled C++ scorer binary (e.g. score_12x128)
uv run games/othello/flipsight_eval/eval_slices.py \
    --bin flipsight-nr22-5k.bin \
    --scorer-bin ./score_12x128 --weights base=base.weights,cand=cand.weights
```

## Canonical slices

- **Overall:** `FlipSight ALL`
- **Opening distribution:** `In-Dist (all)`, `In-Dist Starts (52e)`, `In-Dist Games (21-51e)`,
  `OOD (all)`, `Soft-OOD (all)`, `Hard-OOD (all)`, `OOD Starts (52e)`, `OOD Games (21-51e)`
- **Closeness:** `Close (|m|<=8)`, `Mid (9-16)`, `Lopsided (>=17)`
- **Empty count:** `52e`, `44-51e`, `36-43e`, `28-35e`, `21-27e`
- **Synchro divergence:** `Divergence` (included when present in `.meta.npz`)
