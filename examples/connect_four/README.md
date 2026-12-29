# Connect Four

AlphaZero on Connect Four: training, and evaluating the result against the truth. The game is
solved, so [Pascal Pons's solver](https://github.com/PascalPons/connect4) scores every move of any
position exactly, and a network's mistakes can be counted rather than estimated.

| File | |
|---|---|
| `train.py` | Trains a network by self-play, scoring it against the solver's scores of fixed positions as it goes |
| `solver.py` | The solver, driven over its command line |
| `setup_solver.sh` | Builds the solver, and labels the set of positions |
| `solver_set.py`, `label_positions.py`, `score_solver_set.py` | The solver-labelled set: fixed positions with every legal move scored exactly, to build, and to score checkpoints on (train.py scores the network on it every epoch) |
| `game.py` | What the scripts share: the environment, the board's symmetry, network, evaluators |
| `openings.py`, `openings.txt`, `build_openings.py` | The opening list, and how it was built |

## Training

```
examples/connect_four/setup_solver.sh     # once
uv run examples/connect_four/train.py --log-dir runs/connect_four --ckpt-dir runs/connect_four
```

`--log-dir` is where the run writes its metrics, status and config. On a GPU, install with `./install.sh`, and use `uv run --extra cuda` in place of
`uv run`.

Self-play runs in 1024 games at once, searching 64 MCTS iterations a move, for 32 moves in each an
epoch, and the network takes 32 training steps of 4096 samples: 4 passes over each new position,
as in the Othello example. Replay memory stores each position once, and training maps each
position it samples through the board's mirror image or leaves it, at random. Games start from the
empty board, varied by sampling each move from the search's visits; `--standard-starts` sets
the fraction that do, the rest starting from the opening list. See `--help` for the network size,
search budget and number of epochs.

A run is tracked by the solver-labelled set: every `--validate-every` epochs (1 by default),
`train.py` scores the raw outputs of the weight average self-play plays with (`--average-epochs`,
1 by default: the network's own weights) on 5001 fixed positions (see
[below](#against-the-solvers-scores-of-fixed-positions)). It also logs `episode_draw`, the fraction
of self-play games drawn, which `game.py`'s `episode_metrics` reports through the Trainer's
`episode_metrics_fn`.

`--search weighted` searches with weighted MCTS
([core/evaluators/mcts/weighted_mcts.py](../../core/evaluators/mcts/weighted_mcts.py)) instead of
AlphaZero's PUCT MCTS in self-play: it backs up a softmax-weighted
sum of child Q-values, with its temperature set by `--q-temperature`, instead of a plain average.

```
uv run examples/connect_four/train.py --search weighted --log-dir runs/weighted
```

The rest of the flags are the Othello example's, and work the same: see [its
README](../othello/README.md) for `--traversal-steps`, `--buffer`, `--lr` (constant),
`--average-epochs`, `--inference-dtype`, `--remat`, `--grad-accum`, `--save-weights-every`, and for
`--save-state-at`, `--save-state-every`, `--resume` and `--init-from`, which continue a run and
fork others from it:

```
uv run examples/connect_four/train.py --epochs 100 --save-state-every 10 --ckpt-dir runs/long
uv run examples/connect_four/train.py --epochs 100 --save-state-every 10 --ckpt-dir runs/long --resume
uv run examples/connect_four/train.py --epochs 30 --init-from runs/long --ckpt-dir runs/long-fork
```

### The network

`--net` names the network as KIND:DEPTHxWIDTH, then any of its configuration's fields as
,FIELD=VALUE (see `core/networks/spec.py`). The default, `resnet:4x64` (`DEFAULT_NET` in
`game.py`), is the residual network from the AlphaZero paper with 4 blocks of 64 channels.
`pool_every=N` adds KataGo's global pooling. The Othello example's `heads=pooled` doesn't apply:
those heads output a logit per square, and here an action is a column.

## Evaluating a checkpoint

`train.py` saves the weight average's weights to `avg<H>/<epoch>.eqx` in its `--ckpt-dir`
(`avg1/99.eqx` is the last of a 100-epoch run at the default `--average-epochs`). Pass the run's
`--net` if it isn't the default.

```
uv run examples/connect_four/score_solver_set.py runs/connect_four/avg1/99.eqx
```

`--standard-starts` below 1 starts self-play from the **openings** of `openings.txt`: every 6-move
opening whose position scores within 2 (drawn, or won only with the board nearly full), 3407 of
them, mirror images and move orders reaching the same position counting once.

### Against the solver's scores of fixed positions

The solver-labelled set measures the network without search or games: 5001 fixed positions with
every legal move scored exactly. `label_positions.py` samples them, with no training run needed,
from games the solver plays with some of its moves at random: a third with 10% of them (positions a
strong player meets), a third with 30%, and a third wholly random (positions a young network
meets). Every position has a choice of move, and mirror images and move orders that reach the same
position count once. It takes about 15 seconds on 8 cores, and `setup_solver.sh` runs it.

A move's score from the solver is for the player making it: 0 for a draw, positive for a win, the
sooner the bigger (a win with the last disc of the board scores 1, with the player's fourth disc 18),
negative for a loss. `train.py` scores the weight average on the set in two ways, each logged
for all positions, for each game phase (`opening`, 29-42 empty squares; `midgame`, 15-28; `endgame`,
1-14) and for `critical` positions, those whose outcome depends on the move (about half):

- `engine_*`, by the solver's scores, the same metrics as the Othello example's against Edax, in
  which winning later than a move could gives some up
- `outcome_*`, by how each move's game ends alone (+1, 0, -1), which is what AlphaZero's value
  trains towards, with no reward for winning soon. `outcome_top1_critical`, how often the network's
  first choice keeps the game's result where the move matters, is the one to watch

Each has:

- `top1`: how often the network's most likely move is one of the best
- `regret`: how much score its most likely move gives up against the best
- `exp_regret`: the same, averaged over its policy: smoother, but it also measures how sharp the
  policy is, which the search and its policy target set, so compare it only between runs with the
  same search and target
- `value_mse`: its value's squared error against the game's true result (±1, 0 for a draw): this
  game's special value, an error against the truth rather than an engine's guess or a noisy game's
  outcome
- `value_sign`: how often its value calls the winner correctly, over positions that aren't draws

`--engine-set PATH` scores on another set, and `--validate-every N` sets the cadence.
Without a set at the default path, `~/.cache/turbozero/connect_four/solver-set.npz`, training warns
and goes on unscored; a missing `--engine-set` is an error. To score saved checkpoints:

```
uv run examples/connect_four/score_solver_set.py runs/connect_four/avg1/49.eqx runs/connect_four/avg1/99.eqx
```

## What to expect

The default 100-epoch run hasn't been done yet, so there are no measured numbers for its strength or
its time. A perfect player would score 1 on `outcome_top1`.

A 20-epoch smoke run of an earlier version of the command above (`--epochs 20`, on one RTX 5080, its
learning rate decaying over those 20 epochs) took about a minute. That shows the command works, not
how strong the network gets:

| | After 1 epoch | After 10 | After 20 |
|---|---|---|---|
| `loss` | 2.42 | 2.09 | 1.90 |
| `outcome_top1_critical` | 0.45 | 0.72 | 0.81 |
| `engine_value_mse` | 0.83 | 0.63 | 0.62 |

## Credits

The solver is Pascal Pons's ([connect4.gamesolver.org](http://connect4.gamesolver.org)), under the
AGPL; the setup script builds it and downloads its opening book from its repository, they aren't part
of turbozero.
