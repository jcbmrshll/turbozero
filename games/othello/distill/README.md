# Othello Offline Distillation Harness (`games/othello/distill/`)

Fast C++/CUDA offline distillation and sweep harness that trains and evaluates Othello `RayNetwork` models directly from `.games` dataset shards (`games/othello/dataset.h` / `games/othello/dataset.py`), with built-in Track 4 controls and clean template extension hooks for Tracks 1–3.

## Build

```sh
./build.sh othello/distill             # builds build/distill (12x128 default)
./build.sh othello/distill/train.cu    # builds build/train
```

## Quick usage

```sh
# 50/50 FlipSight + GGS mix, dedup cap 2, cosine LR, policy WD 0.5, dual eval bins
build/distill \
  --data ~/.cache/turbozero/othello/datasets/r1792-flipsight-1024v:0.5,~/.cache/turbozero/othello/datasets/r1780-1024v:0.5 \
  --dir runs/distill-mix50 \
  --holdout-shards 4 \
  --dedup-cap 2 \
  --lr 5e-4 --lr-min 5e-5 --lr-schedule cosine --warmup-steps 128 \
  --weight-decay 0.25 --head-weight-decay 0.15 --policy-weight-decay 0.5 \
  --grad-clip 5.0 --average-epochs 8 \
  --eval-bins ggs=~/.cache/turbozero/othello/engine-sets/nr26-ggs-25k.bin
```

Fine-tuning from an existing checkpoint adds `--from path/to/init.weights`.
MCTS visits-curve evaluation uses the same binary: `build/distill curve <positions.bin> <moves.out> <weights> [visits] [prior_temperature]`.

## Components

- `reader.h` — POSIX `mmap`-backed `.games` shard reader (`GamesShard`) that validates headers and 64-byte column alignment, only faults in accessed columns, converts IEEE-754 `f2` columns on host, and reconstructs dense `[65]` legal-move arrays (handling pass moves `legal == 0` / `action == 64`).
- `dataset_loader.h` — `DatasetLoader` and zero-copy `RowView`, implementing:
  - Multi-dataset mixing (`--data dirA:0.5,dirB:0.5` or single dir / `.games` file)
  - Game-grouped train/holdout splits (`--holdout-games` or `--holdout-shards`, zero game leakage)
  - Deep-only vs all-positions (`--all-positions 0|1`) and optional exact `solve_line` replay (`--include-solve-lines 0|1`)
  - Canonical 8-fold symmetry deduplication cap (`--dedup-cap N`)
  - Sampling / weighting controls (`--sample-mode uniform|disagreement|close|combined`, `--weight-metric`, `--weight-scale`, `--close-weight`, `--close-margin`, `--sample-weight-mode sample|loss`)
  - On-the-fly random 8-fold dihedral symmetry augmentation (`Othello::turn` / `Othello::turn_action`)
- `trainer.cuh` — `DistillTrainer<Network, Heads, TargetBuilder, AuxHook>`:
  - AdamW with separate `--weight-decay`, `--head-weight-decay`, and optional `--policy-weight-decay` (applied to `square.w`, `pool_linear.w`, `pass.w` for INT8 parity)
  - `constant`, `cosine`, and `step` LR schedules with linear warmup, global L2 `--grad-clip`, and norm-preserving EMA checkpoint averaging (`--average-epochs`)
  - Periodic game-grouped holdout evaluation (`holdout_policy_loss`, `holdout_policy_kl`, `holdout_policy_top1`, `holdout_margin_loss`, `holdout_margin_mae`, `holdout_margin_mae_q`) and multi-bin `EngineScore` evaluation (`--eval-bins`)
  - Writes `config.json`, `metrics.jsonl`, `weights/best.weights`, `weights/final.weights` (and optional `weights/%06d.weights`)
- `train.cu` — CLI binary for `GameNetwork` (`12x128`) + `curve` subcommand.
- `sweep.py` — Sequential local-GPU sweep runner supporting Track 4 presets (`data-mix`, `dedup`, `positions`, `sampling`, `optim`), custom `--grid` / `--grid-json`, `--dry-run`, summary table + `sweep_summary.json`, and optional `--visits-curve-top K`.

## Extension hooks (Tracks 1–3)

`DistillTrainer<Network, Heads, TargetBuilder, AuxHook>` is templated so sibling tracks plug in without modifying `games/othello/distill/`:

1. **Track 1 (Architecture):** pass any `NetworkLike<Othello>` as `Network`.
2. **Track 2 (`AuxHook`):** implement the `NoAuxHeads` interface (`ENABLED = true`, `GRAPH_SAFE`, `init`, `pack_sample`, `upload_batch`, `forward`, `backward`, `step`, `metrics`). Auxiliary parameters stay inside `AuxHook` and are never written into `.weights`.
3. **Track 3 (`TargetBuilder`):** implement `DefaultTargetBuilder`'s interface (`using Sample`, `struct Params`, `params()`, `build(const RowView&, int sym, float weight, Sample&)`, and device-side `policy_loss`, `value_loss`, `value_error`, `policy_entropy`). `RowView` exposes all 39 `.games` columns plus game trajectory bounds (`game_start`, `game_end`, `ply`) on demand.
