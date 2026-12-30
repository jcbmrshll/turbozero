# The core

Trains a network by self-play, for any two-player game. It knows no game and no network: nothing
in `core/` includes a file from `games/` or names one, and `test.sh` fails if it does.

## A game's folder

`games/<name>/<name>.cuh` includes the rest of the folder and defines three names:

| Name | What it is | Interface |
|---|---|---|
| `Game` | the rules, symmetries and labels | `game.h` |
| `GameNetwork` | the network: weights, forward, backward | `network.h` |
| `GameHeads` | the outputs and the loss of each, the policy first | `heads.cuh` |

`tests/toy/` is a complete one. A loss lives in the game's folder if it needs to know the game,
and in `heads.cuh` if it doesn't.

## Running

`games/<name>/train.cu` includes `run.cuh` and the game, and its `main` returns
`run<Game, GameNetwork, GameHeads>(argc, argv)`. It may also give the game's own default settings,
and a function that adds the game's own metrics after each epoch, from its new positions and its
network (`tests/toy/train.cu` does both).

```
./build.sh othello
build/othello --dir runs/a --epochs 400 --learning-rate 0.001 --value-weight 0.5
echo "learning_rate 0.0005" >> runs/a/live                    # from the next epoch
build/othello --dir runs/a                                    # goes on after a stop, with the same bits
build/othello --dir runs/a --epochs 600 --buffer 1000000      # or by other settings from there on
build/othello --dir runs/b --from runs/a --epochs 800         # another run, from a's save, by its settings
build/othello --dir runs/c --from runs/a/states/000400        # or from an earlier one, if a had --keep-every
build/othello --dir runs/d --from old.weights                 # a new run, from those weights
```

SIGTERM or Ctrl-C saves and exits; the same command again resumes. It ends the training step first,
or the searches under way: an epoch's self-play begins again when the run goes on. A change to
`live` during an epoch is for the next one, also if the run stops in between. After a crash the run
goes on from the last save, and what it logged since is dropped, as those epochs come again. Without
arguments the program lists its settings (`settings.cuh`). `files.h` describes the run's directory
and the published weights, where a normalization's statistics are named beside its scale and offset:
`stem.mean` and `stem.var`.

**Another run from a save.** `--from runs/a` takes the network, the optimizer, the replay buffer and the
settings, as they were at a's newest save, with what `live` had changed. The flags go on top. Not taken are
`--distributed` and the sizes that depend on the GPU, which are chosen anew. `--epochs` counts a's epochs too,
so it must be over those, and `--seed` stays a's unless given. The new run says what differs, and writes it to
`runs/b/from.json`, with the run it is from and how many epochs that had. A setting of a's that the program no
longer has is left out, with a warning, and is in `from.json` too. From a `.weights` file only the network is
taken: the run starts at epoch 0 with the program's defaults, no positions and no Adam moments.

**Other settings for a stopped run.** A flag that is new, or has another value than when it was last given,
holds from where the run goes on, and `changes.jsonl` has it. That goes for every setting but the seed, as the
run goes on with the random numbers it has. With another `--games` the unfinished games begin anew, and a smaller
`--buffer` keeps the newest positions. The same flags again change nothing.

**A flag or `live`: the later one wins.** A new flag wins over the lines that `live` had when the run was
saved. Lines for a setting that were changed or added since then win over the flag, from the next epoch on.

**Saves that stay.** Only the newest save is kept, but with `--keep-every 100` also those after 100, 200, ...
epochs, as `states/000100` and so on. The setting can change in `live`. A save is large when the replay buffer
is full: 711 MB for Othello's 12x128 with 2.2 million positions.

**The search trees of a save.** Games keep what was searched of them from one epoch to the next. The newest save
has it in a file of its own, `trees`, which a run needs to go on with the same bits: 0.9 MB a game for Othello at
1024 and 256 visits, so about 3.5 GB for 4096 games. Without that file the games go on with new trees. So they do
with `--distributed`, where nothing repeats to the bit anyway.

**Two weight decays.** `--weight-decay` is for weights that a normalization follows. It is often lowered with the
learning rate, as the two together set how long those weights get. Weights that no normalization follows would grow
then, so they have `--head-weight-decay`, 0.15 unless given, which stays as it is. A network says which of the two
each tensor takes (`Param::decay` in `network.h`). Of those here only Othello's 12x128 uses the second, for its
heads, its pooling and its pattern tables. Both can change in `live`.

### From a run of the JAX code

`games/othello/convert_state.py` turns the state that such a run of the 12x128 saved into one for `--from`: network,
optimizer, averaged weights and replay buffer. Its first lines have the command, and what can't come along.

```
uv run --with zstandard==0.26.0 games/othello/convert_state.py state-1106.npz avg16/1105.eqx runs/old
build/12x128 --dir runs/a --from runs/old --epochs 1200 --start-file starts.bin
```

The run then needs no flags for the old one's last settings, which are in that save. For run #1780 of the JAX code:

| | |
|---|---|
| training | `learning_rate` 0.00001, `weight_decay` 0.005, `head_weight_decay` 0.15, `momentum` 0.9, `batch` 4096, `margin_weight` 0.5 |
| averaging | `average_epochs` 16, `statistics_batches` 64 |
| an epoch | `positions` 65,536, `passes` 8, `buffer` 2,211,840 |
| search | `full_visits` 1024, `fast_visits` 256, `full_share` 0.25, `full_noise` 0.25, `full_noise_alpha` 0.3, `fast_noise` 0, both prior temperatures 1.5, both value scales 6 |
| moves | `temperature_start` 0.5, `temperature_end` 0.05, `temperature_halflife` 8 |
| solving | `solve_empties` 18, `solve_later` 0.5, `stop_low` 13, `stop_high` 14, `leaf_empties` 12 |
| start file | `start_file_share` 0.15 |

Two have to be given: `--epochs`, over the 1106 it has had, and `--start-file`, as the save has no path to one. Without
the file all games begin at the random positions. All others are the program's defaults. The converter prints the
settings too, and those that have no counterpart here.

### Sizes that depend on the GPU

`--play-batch` is how many positions self-play has the network evaluate at a time. On a GPU a batch that isn't
full is filled up to that size, or to a half of it, a quarter and so on: other sizes can be far slower, and a
position's answer then has the same bits whatever is beside it. A network can list more
such sizes (`Size` in `network.h`): `--tile` in those of `games/`, the positions whose maps stay in the GPU's
cache together, and `--back-boards` in Othello's. A new run times a few values of each that isn't on the
command line, prints the speeds, and leaves the default only for one that is clearly faster (`sizes.cuh`).
That takes 0.3 to 3 s. The run keeps what it chose, on another GPU too, while one started `--from` it chooses
its own. The CPU build doesn't time them: it takes the defaults.

They change the last bits of the results, so a seed repeats a run exactly only with the same sizes. To
have the same bits elsewhere, pass those in the run's `config.json`.

The loop, `Run::train` in `run.cuh`: self-play with the averaged weights makes `positions` new
positions, which go into the replay buffer; training steps draw from it until each new position is
paid for `passes` times; the average moves, and its weights are published.

## What a game may add

- **Search by another value**, such as the margin in points. The search uses the first head with a
  `value()`. Give that head `outcome(end, player)` too, what a finished game was worth in the same
  units, and `MOST`, the most that can be, and set `--full-value-scale` and `--fast-value-scale`: a move about one scale better than the
  position scores near the top. A win, draw or loss stays what `Game::result` says, in the metrics
  and for the `Value` head. `as_result(value)` says what a value in those units means for the result, from
  -1 to 1, for the metrics that compare the two. See `HasOutcome` in `heads.cuh`.
- **Positions that several orders of moves lead to.** With `position()`, `level()` and `may_follow()` the search
  knows such a position again, and all visits to it count together, however the game came there. Without them each
  way to it is searched by itself. See `HasPositions` in `game.h`; Othello and Connect Four have them.
- **A head's error in its own units**, such as how many points it is off by: `error(out, sample)`. Its
  mean over the positions trained on is the metric `<name>_error`. See `HasError` in `heads.cuh`.
- **Groups of positions**, such as the phases of a game: `GROUPS` and `in_group(input, group)`. What an
  epoch's new positions are like, the `data_*` metrics that `data_metrics.cuh` lists, then comes for each
  group too, as `data_target_entropy_opening`. See `HasGroups` in `game.h`.
- **How self-play's games begin**, if not all by `Game::start`: a struct `Starts` in the game, with settings of its own.
  See `starts.h`. Othello's has `--start-file`, positions of yours, and `--start-file-share`, the share of the games
  that begin at one of them, 0.15 at first, which can change while the run goes on. `games/othello/start_file.py` writes
  the file. An actor on another machine looks for it at the same path; `cloud.py` sees to that itself.
- **How self-play picks its moves.** `run<Game, GameNetwork, GameHeads, SampleThenBest>` draws the
  first `--sampled-moves` moves by their visits, then plays the most visited one, ties drawn evenly.
  The default, `ByTemperature`, fades from one to the other. A game can bring its own, a struct with a
  list of settings and `choose()`: see `move_choice.h`. `run`'s last argument gives its defaults.
- **Outcomes found before a game is over**, by a solver or a table of endgames. A struct from the game's
  folder is asked at each position, once it is searched and before its move: whether to find one there or after
  the move, for the positions before it, or whether the game ends there. It also says which leaves the search
  is to have solved. Its `Solver` answers with a game that is over,
  so results, labels and the search's values all follow from it: see `endgame.h`, `tests/toy/endgame.h` and
  Othello's, `run<Game, GameNetwork, GameHeads, ByTemperature, OthelloEndgame>`. Solves run on
  the search's threads, when it doesn't need them. An epoch waits for those of its ended games
  (`solve_wait_seconds`), and the search for its leaves (`leaf_wait_seconds`), so give a run enough CPUs that
  both stay near 0. A run has as many threads as it may use CPUs, and no more: a container with a limit on their
  time would stop them all, for tens of milliseconds, each time they used it up.
  Othello's solver is about 1.7 times as fast at 17 empty squares, and twice at 18, with the 11 MB that
  `./install.sh` fetches for it (`games/othello/fetch.sh`). Its answers are the same without.
- **A network that tends its own weights**: `between_epochs()`, called after each epoch's training
  steps and before the average moves. See `network.h`.
- **Derived weights for play**: `prepare(weights)`, called whenever new weights are put in place for
  `PLAY` (cast weights, pre-multiplied tables). See `network.h`.

## Full searches where the network is wrong

Self-play searches a `--full-share` of its moves in full, drawn by chance, and only those become positions to train on.
With `--pick-loss` or `--pick-shift` it also goes on with a fast search that disagrees with the network, up to the
visits of a full one, and stores that position too. Both are in the units of the search's value, 0 is off, and either
is enough:

- `pick_loss`: by how much the search's best move is better than the network's likeliest. It finds wrong policies.
- `pick_shift`: how far the search moved the position's value from the network's. It finds wrong values.

The noise of a full search begins only when a fast one goes on. Nothing is picked where the value is proven, nor once
an outcome was solved in the game. The cut-offs depend on the network and its visits. For the search to cost what it did,
lower `--full-share`: from 0.25 to 0.1667 if a tenth of the fast searches are picked. The metrics have `picked`,
`picked_by_loss` and `picked_by_shift`, out of `positions_made`, and the `data_*` ones come for the picked positions
(`_picked`) and the others (`_by_chance`) too.

## Without a GPU

```
./build.sh connect_four --cpu
taskset -c 0-5 build/connect_four-cpu --dir runs/c     # on 6 CPUs; without taskset, on all
```

This needs g++ and nothing else. The kernels are the same source: `cpu.h` stands in for CUDA, and
`LAUNCH` becomes a loop over blocks and threads. It computes in float32, and gives the same bits
whatever the number of CPUs, but not on another kind of CPU, as it is built for the machine's own.
The files of weights are the GPU build's.

A network runs on both if its kernels use no more of CUDA than `cpu.h` has: `LAUNCH`, `block_sum`
for a sum over a block's threads, and `Blas` (`gemm.h`) for products of matrices. One that calls
cuBLAS or `__syncthreads` itself is for the GPU only. A kernel that is slow as a loop can have a
second version for the CPU, as `k_around` in Connect Four does. A game that runs on both lists `cpu`
in its test, which compares the CPU's outputs and gradients with the GPU's.

Pick CPUs that share their last cache (`lscpu -e` lists it as L3): on a Ryzen 9900X3D, whose 12 cores
have two, 6 on one side train faster than 8 across both.

It is for small networks and small settings. On those 6, Connect Four's 4x64 network goes through
36,000 positions a second forward and trains on 11,900, or 25,000 and 8,000 without AVX-512. An epoch
at that game's defaults would take minutes. A small run, 12 epochs of 2,000 positions with 24 visits a
move, took under a minute and a half, and its first choice went from 34% to 50% right on the solved
positions.

## A GPU with too little to do

Self-play needs the CPU too, for the searches and to solve what the game can solve. With too few cores the GPU
waits, and is paid for all the same. So a run measures that, by the GPU's own clock, in every epoch:

| Metric | |
|---|---|
| `gpu_idle_share` | the share of the epoch in which the GPU had nothing to do, for whatever reason: searches, solving, files |
| `cores_needed` | what would keep it busy in self-play: the CPU time for each second that the GPU works, and two cores more, as two threads stay free for the searches |
| `cpu_seconds` | self-play's CPU time, all threads together |

Over 5% is a line with WARNING on stderr and in the run's file `warnings`: whose GPU it was, why, and what to
do. Over `max_gpu_idle`, 10%, in three epochs in a row the run saves and ends, with exit status 3 and the reason in
`status`. The same command goes on from there, on a machine with more cores or with another `max_gpu_idle` in
`live`. The first epoch after a start doesn't count. Epochs of a few milliseconds leave any GPU idle: a tiny game
needs `--max-gpu-idle 1`. Without a GPU none of this applies.

It holds for each actor's GPU as for the learner's. An actor with a `--max-gpu-idle` of its own isn't a reason to end
the run up to that, for whoever sees to it themselves, and none is while there is a file `play/awaited`, by
which whoever starts actors says that some are on their way.

## Playing on other machines

One machine trains, and any number of others play for it. They meet in the run's directory, here on a disk
they share:

```
build/12x128 --dir runs/a --distributed 1 --epochs 400      # the learner
build/12x128 --play runs/a                                  # an actor: the same program, on any machine
CUDA_VISIBLE_DEVICES=1 build/12x128 --play runs/a           # another, on this machine's second GPU
taskset -c 0-5 build/connect_four-cpu --play runs/b         # or without a GPU, where the network allows it
```

`cloud.py` does the same on Modal, where the machines share no disk (README.md, "Training on Modal").

Actors may come and go as they like, before the learner or while it is away. One that is killed loses its
unfinished games and nothing else. Each takes a new name when it starts, so the same command can run many times. One given with `--name` must be new each time, too.
An actor has all its settings from the run, those changed in `live` too, and takes them together with new weights,
without a restart. Its own are `--games`, `--play-batch`, `--seed`, `--max-gpu-idle` and `--name`. It ends when the run is over, or after an hour
without another network.

The learner never waits idly: when fewer positions have arrived than its epoch needs, it plays itself until
there are enough. So a run without actors goes on too, at about the speed of an ordinary one. An epoch is what it is on
one machine: at least `--positions` new ones, each trained on `--passes` times. If more come than it can train on,
the oldest are dropped: those over two epochs old while more than two epochs' worth are waiting, and any that are
older than the replay buffer reaches back. The metrics say so:

| Metric | |
|---|---|
| `learner_wait_seconds` | how long it had too few positions, and played |
| `positions_own` | those it played itself |
| `backlog_positions` | left for the next epochs |
| `dropped_positions`, `dropped_share`, `dropped_shards` | not used, their share of all, and the files they were in, damaged ones included |
| `weights_lag`, `weights_lag_max` | how many epochs old the weights were that searched the epoch's positions |
| `fleet_actors`, `fleet_evals_per_s`, `fleet_samples_per_s` | the actors heard from in the last minute, and what they do together. `play/actors` lists each |
| `fleet_gpu_idle_share`, `fleet_gpu_idle_share_max` | the share of the time in which an actor's GPU had nothing to do, on average and at worst |
| `fleet_cores_needed` | the cores that would keep an actor's GPU busy, on average, as `cores_needed` above. If games wait for their outcomes, the time to solve them is in it |
| `games_unsolved` | those that have ended and wait for their outcomes, an actor's on average. If they are more than it plays at once, it plays no further until some are solved |

Positions wait in an actor's unfinished games, so many games at once make them old: 13 GPUs with 4,096 games of
Othello each hold ten epochs. An actor therefore plays only two batches at once, or `--games`. Without a GPU a
batch is 8 positions a core, or `--play-batch`.

A learner that was stopped or lost goes on from its save with the same command. A file of positions is deleted
only once a save has it, so those since the save are used again, and none twice. The same seed doesn't give the
same run, as what arrives when depends on the machines.

### Actors of your own

Another program can play, such as an engine that is faster on CPUs. It reads `play/network` and writes files of
positions, whose format is in `exchange.h`. What a position holds depends on the game. For Othello, in Python:

```python
import numpy as np, os, zlib

LAYOUT = "input 0 16, policy 16 260, legal 276 9, moves_to_outcome 285 1, picked 286 1, result 288 4, search_value 292 4, labels 296 4, size 304"
SAMPLE = np.dtype(
    {
        "names": [
            "me",
            "opp",
            "policy",
            "legal",
            "moves_to_outcome",
            "picked",
            "result",
            "search_value",
            "margin",
        ],
        "formats": [
            "<u8",
            "<u8",
            ("<f4", 65),
            ("u1", 9),
            "u1",
            "u1",
            "<f4",
            "<f4",
            "<f4",
        ],
        "offsets": [0, 8, 16, 276, 285, 286, 288, 292, 296],
        "itemsize": 304,
    }
)


def write(folder, number, samples, searched, epoch, seconds, evaluations):
    """`searched` has the epoch of each sample's weights, `epoch` is that of the newest ones."""
    text = (
        f"layout {LAYOUT}\nepoch {epoch}\npositions {len(samples)}\nseconds {seconds}\n"
    )
    text += f"positions_evaluated {evaluations}\n\n"
    # astype, as np.concatenate drops the bytes between the fields
    rest = (
        text.encode()
        + samples.astype(SAMPLE).tobytes()
        + searched.astype("<i4").tobytes()
    )
    with open(f"{folder}/{number:06}.part", "wb") as f:
        f.write(b"%d %d\n" % (len(rest), zlib.crc32(rest)) + rest)
    os.rename(f"{folder}/{number:06}.part", f"{folder}/{number:06}")
```

`me` and `opp` are the discs of the player to move and the other's, square a1 in the lowest bit, then along the
row. `policy` is the shares of the visits, move 64 a pass. `legal` has a bit for each move. `picked` is 0. `result` and `margin`
are the final ones for the player to move, and `search_value` is the margin the search expected, or NaN. The learner refuses a file with a wrong layout, illegal moves in a policy
or labels the game can't have, and prints why.

## Tests

`./test.sh` builds and runs everything, `./test.sh core` or `./test.sh <game>` a part. Each
`tests/*_test.cu` is a program, rebuilt when a file it includes changes. The whole run should stay
under 5 seconds: a program that takes over 2 beside the others is run again alone, and fails if that
takes over one. On a Ryzen 9900X3D and an RTX 5080 it takes 3.2 to 3.8 seconds with nothing changed, 4.1
to 4.8 after an edit to the search, and 6.4 to 6.7 when everything is rebuilt, which compiling limits.
Much of a build is reading headers, `<chrono>` above all (half a second), so include few.
Tests need no reference from another framework. They need an NVIDIA GPU, but for `./test.sh --cpu`,
which builds the core's tests, and those of the games that run on both, with g++.

### A game's test

`checks.cuh` has the checks every game gets. `games/<name>/tests/<name>_test.cu` is all of this:

```cpp
// precision: float64 bf16 cpu
#include "../../../core/checks.cuh"
#include "../connect_four.cuh"
int main() { return check_game<Game, GameNetwork, GameHeads>("connect_four"); }
```

`test.sh` builds it in each precision and runs the programs in that order. The float64 one checks

- the rules, over random games;
- the symmetries, against the rules wherever a turned position is itself met in play. The last line
  says how many were: the game's own tests check the others;
- each head's gradient, then every tensor's, against the slope of the loss.

All check that the network's modes agree and that its files of weights name every number once, and the
later ones that outputs and gradients are near float64's. `random_samples` makes positions for other
tests. A tensor off by more than 1e-6 is a wrong gradient: don't raise the limit. A weight that none of
its 16 positions uses has no gradient there, and isn't checked.

None of this notices a network that never looks at part of its input, as its gradients are right. Only
the game can say which inputs must differ in their outputs: see `check_sight` in Connect Four's test.

## Rules

- The search's rules are donnager's, visit for visit, and `games/othello/tests/search_test.cu` holds them to it. A
  search that finds other visits there is another search: that has to be meant, and measured in games.
- Change an interface (`game.h`, `network.h`, `heads.cuh`, and the declarations in `trainer.cuh`,
  `replay.cuh`, `search.cuh`, `selfplay.cuh`, `move_choice.h`, `endgame.h`) only for a good reason: every game
  builds on it.
- Every gradient written by hand has a float64 check, and a new check is shown to fail on a
  mistake made on purpose.
- The same seed gives the same bits. No atomics on floating-point sums.
- A test takes a second at most.
- Less code. No option, layer or fallback without a user today, and no compatibility with old files.
