# Rapid experiments: the scan 2x32 test bench

The test bench for training-recipe experiments that run end to end in under 20 minutes on the
RTX 5080. The recipe is the scan4x32 one from the chess-bias investigation, on a scan 2x32.

## Config

```
uv run --extra cuda examples/othello/train.py \
  --net resnet:2x32,pool_every=1,heads=pooled,pool_channels=8,layout=pre,block=convnext,expand=2,scan=rays,parity=true,pool_film=true,orbit_bias=true,value_pool_norm=true,value_pool_norm_eps=1e-3 \
  --envs 4096 --holdout-envs 128 --advance-every 33 --traversal-steps 8 --selfplay-cycles 4125 \
  --sims 128 --playout-cap 0.25:32 --tree-factor 4 \
  --sampling-moves 20 --dirichlet-alpha 0.3 --dirichlet-epsilon 0.25 --standard-starts 0 \
  --solve-empties 18 --solve-threads 20 --solve-stop-empties 12:6 --solve-balance-parity --solve-past-labels outcome \
  --train-batch 4096 --train-steps 128 --buffer 2250 --buffer-window 540 \
  --optimizer adamw --lr 1e-3 --weight-decay 0.5 --average-epochs 4 \
  --epochs 120 --log-dir RUN_DIR --ckpt-dir RUN_DIR
```

About 8.8 s an epoch (7.7 s self-play, 1.1 s training), so about 120 epochs fit in 20 minutes
after compiling; the compiled programs are kept (`--compile-cache`), so only an experiment's
first run of a configuration compiles.

## Why these settings

- **2x32.** Measured with `tune_selfplay.py` after the MCTS overhead fixes (PR #237), at
  128/32 PCR and 4096 envs. Seconds an epoch for self-play and training:

  | net  | s/epoch | epochs in ~17 min |
  |------|--------:|------------------:|
  | 1x16 |     5.7 |              ~175 |
  | 2x16 |     7.3 |              ~140 |
  | 2x32 |     8.9 |              ~115 |
  | 3x32 |    10.9 |               ~95 |
  | 4x32 |    13.4 |               ~75 |

  2x16 is only 1.2x faster than 2x32 at half the width, and 4x32 is 1.5x slower.
- **`pool_every=1,pool_film=true,orbit_bias=true,value_pool_norm=true`.** Against the bench's
  earlier net (`pool_every=2`, none of the three), paired by seed over two seeds, epochs 95-119:
  engine top1 +0.70 points, value MSE -0.014, value sign +1.3 points, expected regret -0.09,
  regret -0.08, at +0.34 s an epoch (40.5k parameters against 37.0k). Better on every engine
  metric in both seeds. Most of the top1 gain is FiLM and the orbit bias's, most of the value
  gain `value_pool_norm`'s, and the two add up. Compare new arms against this net.
- **`--solve-empties 18`.** The deepest the solver can go at no cost. Its solves run while the
  next epoch plays and trains. On 20 threads an epoch's solves take 3.6 s at 18 empties, but
  9.3 s at 19, more than 2x32's 8.8 s epoch. Re-tune it if the net, `--sims` or the thread count
  changes. Those times are for playing every game to its end with exact labels; with the
  12:6 stop and outcome labels used here an epoch solves about 13.4k positions instead of
  29.5k, so 18 has room to spare (19 not re-timed).
- **`--envs 4096 --advance-every 33 --traversal-steps 8`.** `tune_selfplay.py`'s pick for 2x32
  at `--solve-empties 18`: 33.1k moves/s over the run. 2048 and 8192 envs were about 10% slower.
  Traversal steps 4 and 16 were within 2%. `--selfplay-cycles 4125` is 125 advances of 33, the
  multiple of 33 nearest 32 full searches' 4128 cycles (train.py requires one).
- **The rest** (batch, buffer, LR and weight decay, averaging) is the scan4x32 recipe unchanged.
