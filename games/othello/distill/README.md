# Othello Offline Distillation Harness (`games/othello/distill/`)

Fast C++/CUDA offline distillation and sweep harness that trains and evaluates Othello `RayNetwork` and Track 1 `VariantRayNetwork` models directly from `.games` dataset shards (`games/othello/dataset.h` / `games/othello/dataset.py`), with Tracks 1–5 wired end-to-end.

## Build

```sh
./build.sh othello/distill             # builds build/distill (default 12x128 + 8 core C=128 variants)
./build.sh othello/distill/train.cu    # builds build/train
```

To compile all 15 Track 1 variants (including extra widths `16x96`, `8x160`, `12x192`), or a single custom variant rapidly, pass `-DDISTILL_ALL_ARCHS=1` or `-DDISTILL_ARCH=othello::variants::Net12x192` to `compile` in `toolchain.sh`.

## Quick usage

```sh
# Inspect available Track 1 architectures with param & MAC summaries
build/distill --list-archs

# 50/50 FlipSight + GGS mix, Track 3 KataGo-pruned + phase-decay + HL-Gauss, Track 2 aux heads
build/distill \
  --arch 12x128 \
  --data ~/.cache/turbozero/othello/datasets/r1792-flipsight-1024v:0.5,~/.cache/turbozero/othello/datasets/r1780-1024v:0.5 \
  --dir runs/distill-mix50 \
  --holdout-shards 4 \
  --dedup-cap 2 \
  --policy-target katago_pruned --value-target phase_decay --q-mix-alpha 0.5 \
  --margin-loss hl_gauss --hl-sigma 2.0 --close-loss-mode gaussian \
  --aux-soft-weight 0.5 --aux-reply-weight 0.25 --aux-ownership-weight 0.5 --aux-short-value-weight 0.5 \
  --lr 5e-4 --lr-min 5e-5 --lr-schedule cosine --warmup-steps 128 \
  --weight-decay 0.25 --head-weight-decay 0.15 --policy-weight-decay 0.5 \
  --grad-clip 5.0 --average-epochs 8 \
  --eval-bins ggs=~/.cache/turbozero/othello/engine-sets/nr26-ggs-25k.bin
```

Fine-tuning from an existing checkpoint adds `--from path/to/init.weights`.

The auxiliary heads are saved beside each `.weights` file, as `.aux`, and `../handoff_state.py` puts them in the state
that self-play starts from. For a network whose heads weren't kept, `--freeze-trunk 1 --from path/to/best.weights`
with the heads' `--aux-*-weight`s fits new ones, and leaves the network as it is. It starts them at random, so give it
`--lr 5e-3 --lr-min 1e-5`: one pass over 23.5M positions, about 3 minutes on a 5080, came within 0.3% of the losses that
the 12x128's own heads had after 40,000 steps beside it.

MCTS visits-curve evaluation uses the same binary (supporting `--arch NAME` or automatic `.weights` schema detection):
`build/distill curve [--arch NAME] <positions.bin> <moves.out> <weights> [visits] [prior_temperature]`.

## Components

- `reader.h` — POSIX `mmap`-backed `.games` shard reader (`GamesShard`) that validates headers and 64-byte column alignment, only faults in accessed columns, converts IEEE-754 `f2` columns on host, and reconstructs dense `[65]` legal-move arrays (handling pass moves `legal == 0` / `action == 64`).
- `dataset_loader.h` — `DatasetLoader` and zero-copy `RowView`, implementing:
  - Multi-dataset mixing (`--data dirA:0.5,dirB:0.5` or single dir / `.games` file)
  - Per-source opening filter: `--data flipsight:0.45:ood,ggs:0.55` uses only the FlipSight games whose first position GGS can't give, so no opening is in both. `all` (the default), `ood` (`soft_ood` and `hard_ood` together), `hard_ood`, `soft_ood` or `in_dist`, by the exact rule in `../opening_filter.h`. Holdout games and shards are counted before the filter
  - Game-grouped train/holdout splits (`--holdout-games` or `--holdout-shards`, zero game leakage)
  - Deep-only vs all-positions (`--all-positions 0|1`) and optional exact `solve_line` replay (`--include-solve-lines 0|1`)
  - Canonical 8-fold symmetry deduplication cap (`--dedup-cap N`)
  - Sampling / weighting controls (`--sample-mode uniform|disagreement|close|combined`, `--weight-metric`, `--weight-scale`, `--close-weight`, `--close-margin`, `--sample-weight-mode sample|loss`)
  - On-the-fly random 8-fold dihedral symmetry augmentation (`Othello::turn` / `Othello::turn_action`)
- `trainer.cuh` — `DistillTrainer<Network, Heads, TargetBuilder, AuxHook>` with wired Track 3 (`Track3TargetBuilder` from `distill_targets.cuh`) and Track 2 (`Track2AuxHook<Network>` wrapping `AuxHeadBank` from `distill_aux.cuh` via zero-overhead `set_aux_grads`):
  - Track 3 policy targets (`visits`, `katago_pruned`, `completed_q`/`gumbel`, `teacher_softmax`, optional `--use-early-visits 1` for 256v `early_*`), value targets (`outcome`, `search_q`, `fixed_mix`, `phase_decay`), 65-bin margin losses (`two_hot_ce`, `hl_gauss`, `expected_huber`, `hybrid_ce_huber`), and close-position loss weighting (`uniform`, `step`, `gaussian`)
  - Track 2 train-only auxiliary heads (`--aux-soft-weight`, `--aux-reply-weight`, `--aux-optimistic-weight`, `--aux-ownership-weight`, `--aux-short-value-weight`, `--aux-wdl-weight`, `--aux-teacher-policy-weight`, `--aux-teacher-margin-weight`), strictly excluded from `.weights` and zero overhead when disabled
  - AdamW with separate `--weight-decay`, `--head-weight-decay`, and optional `--policy-weight-decay` (applied to `square.w`, `pool_linear.w`, `pass.w` for INT8 parity), `constant`/`cosine`/`step` LR schedules, global L2 `--grad-clip`, EMA averaging, holdout eval, and multi-bin `EngineScore`
- `train.cu` — CLI binary dispatching Track 1 architectures (`--arch`, `--list-archs`, `curve --arch`) plus all Track 2–4 flags.
- `sweep.py` — Sequential local-GPU sweep runner with presets for all tracks (`arch`, `arch-widths`, `aux`, `targets`, `mix`/`data-mix`, `dedup`, `positions`, `sampling`, `optim`), custom `--grid` / `--grid-json`, `--dry-run`, summary table + `sweep_summary.json`, `--visits-curve-top K`, and optional Track 5 `--flipsight-eval-meta PATH` to run `flipsight_eval/eval_slices.py` on top checkpoints.
