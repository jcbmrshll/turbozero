# *turbozero* 🏎️ 🏎️ 🏎️ 🏎️

📣 If you're looking for the old PyTorch version of turbozero, it's been moved here: [turbozero_torch](https://github.com/jcbmrshll/turbozero_torch) 📣

#### *`turbozero`* trains networks by self-play, as [AlphaZero](https://deepmind.google/discover/blog/alphazero-shedding-new-light-on-chess-shogi-and-go/) does, in C++ and CUDA

It contains:
* Monte Carlo tree search and self-play, which evaluate the positions of many games at once
* A replay buffer, the training loop, and the losses, gradients and optimizer it needs
* Rules and networks for [Othello](games/othello) and [Connect Four](games/connect_four)

Another game is a folder of its own: its rules, its network and its losses. [`core/README.md`](core/README.md) describes that, and everything a training run can do.

## Installation
`turbozero` uses [`uv`](https://docs.astral.sh/uv/) for dependency management. With `uv` installed, run:
```
./install.sh
```
This creates a `.venv`. If an NVIDIA GPU is present, nvcc and cuBLAS go into it (they require NVIDIA driver >= 580), and no other CUDA toolkit is needed. Re-run `./install.sh` rather than a bare `uv sync`, which would remove them. Building also takes g++.

## Training
```
./build.sh othello
build/othello --dir runs/a --epochs 400
```
The same command goes on with a run that was stopped. Without arguments the program lists its settings. `core/README.md` has the rest: changing a run while it goes on, starting from another's weights, training without a GPU.

After each epoch a network is scored on positions whose every move is scored already. Connect Four's, by a perfect solver, are `games/connect_four/solved.txt`, which `solved.py` beside it made. Othello's come from an engine, and `games/othello/label_positions.py` says how to make them. Without them an Othello run has no such score.

## Training on Modal
`cloud.py` runs the C++ and CUDA training of `core/README.md`, for any game in `games/`, on one of [Modal](https://modal.com)'s GPUs. It needs a Modal account, and no GPU or CUDA here:
```
./install.sh
uv run modal setup                      # once: logs in to your account

uv run cloud.py start runs/a othello/12x128 --gpu L40S --dollars 15 -- --epochs 400
uv run cloud.py sync runs/a             # its progress, metrics and newest weights, into runs/a
echo "learning_rate 0.0005" >> runs/a/live
uv run cloud.py change runs/a --dollars 20      # sends runs/a/live, and another limit
uv run cloud.py stop runs/a             # it saves and ends
uv run cloud.py start runs/a            # it goes on from there; --dollars sets another limit
uv run cloud.py start runs/a -- --epochs 600 --buffer 1000000       # or by other settings from there on
uv run cloud.py start runs/b othello/12x128 --gpu L40S --dollars 9 -- --from runs/a --epochs 500
uv run cloud.py sync runs/a --all       # every epoch's weights, and the save to go on from here
```
`start` prints the price per hour and returns once the run has begun, which needs nothing from this machine after that. What follows `--` goes to the game's program, `--from` with a file of weights or another run included. A file that one of these flags names, such as Othello's `--start-file starts.bin`, is sent along, and `start` says so.

**Settings and experiments.** A stopped run goes on by other settings if `start` gets new flags, for its players too, and `--from runs/a` begins another run by a's settings with the flags on top. `core/README.md`, "Running", says what is taken over, what can change, and which wins if `live` says something else. `--from` finds a run that is on Modal there, by its name, and nothing is uploaded. Of a run that is only here the save goes along, which is 711 MB for Othello's 12x128 with a full replay buffer: about a minute at 100 Mbit/s.

With `--keep-every 100` the saves after 100, 200, ... epochs stay on Modal, 711 MB each at that size. `--from runs/a/states/000400` begins at one of them. `sync` lists them and brings none, but for the one that `--state 400` asks for.

`--dollars` is for the whole run, all its starts together: it saves and ends before that is spent. The count is `cloud.py`'s own, from the prices at its top, for the GPU, 16 cores and 24 GiB of memory, or 8 and 16 GiB if others play for it (`--cores`, `--memory`). Building the program, on a CPU, and storage come on top. `change --dollars` sets another limit while the run goes on. It sends `live` too, whose settings hold from the next epoch, and so does `sync`.

`stop` waits until nothing of the run is left on Modal, and fails if something still is.

`sync --follow` does that every 30 seconds until the run has ended, so that anything which reads a run's directory as it is written (`core/files.h`) shows it as it goes. Interrupting it leaves the run alone. Its exit status says whether the run ended well.

A run that Modal moves to another machine goes on by itself. One that crashed, or whose container is gone, goes on with `start`, from its last save (`--save-every`). `sync` says which it is.

A run ends by itself if its GPU has too little to do: over 10% of the time in three epochs in a row (`core/README.md`, "A GPU with too little to do"). Most often it has too few cores. `sync` warns from 5% on, says why it ended and how many cores it needs, and `start runs/a --cores 24` goes on from the save.

### More machines that play
One machine trains, and any number of others play the games for it (`core/README.md`, "Playing on other machines"):
```
uv run cloud.py start runs/b othello/12x128 --gpu H100 --actors 9 --actor-gpu L40S --dollars 80
uv run cloud.py change runs/b --actors 5        # from now on 5 play; 0 leaves it all to the one that trains
uv run cloud.py sync runs/b             # how many run, and what all cost an hour, too
```
`--dollars` is one limit for all of them. An actor has the GPU of `--gpu` if `--actor-gpu` isn't given, the cores it needs, and the run's memory. `--cpu-actors N` adds machines without a GPU, of 16 cores each (`--cpu-actor-cores`), for a game whose network runs on the CPU too. `--actors auto` starts with 2 and finds the number that makes an epoch cheapest, from the run's own metrics and the prices: more of them while training waits for games, fewer when games would be dropped. It looks at every epoch, and changes the number once three in a row agree. The run's `log` says why, and the metric `fleet_actors_wanted` how many. It never takes less than one, and a number given with `change` wins.

How many cores an actor on a GPU needs depends on the network: they search, and solve what the game can solve, while the GPU evaluates. The first ones start with 16. Each measures its CPU time for every second that its GPU works, which gives the metric `fleet_cores_needed`. Once three epochs in a row agree, every new actor gets the next number up of 8, 12, 16, 24 and 32 (`fleet_cores_wanted`), and those that run keep theirs. But one whose GPU has too little to do for two epochs in a row is replaced by one with more. If it has the most there are, or `--actor-cores 12` set the number by hand, the run ends after the third such epoch.

It ends too if the machine that trains has too little to do. While games arrive too slowly it plays too, which takes cores of its own: 8, if `--cores` doesn't say otherwise. `sync` says whether it needs more of them, or more players. No epoch counts for any of this while a player that was asked for is on its way, for 15 minutes at most.

The numbers can change while the run goes on, and the kinds of machines when it is started again. Actors take the settings in `live` with the next network, without a restart.

Modal limits how many GPUs an account has at once. A run takes at most 10, the one that trains included (`--most-gpus`). It goes on with fewer: an actor that waits for a GPU costs nothing, and the training machine plays for itself as long as it has too few games. One that is lost or crashes is replaced, up to a number an hour. When the run ends, they end with it, and if the training machine is lost, after ten minutes.

A run has actors only if it began with `--actors` (0 will do) or `--cpu-actors`. The metrics' `dollars_spent`, `dollars_per_hour`, `fleet_actors` and `learner_wait_seconds` say what they cost and whether they are enough.

### Making a dataset
`cloud_dataset.py` has a network play itself on several GPUs at once and keeps all that its searches found, to train other networks from. `games/othello/12x128/generate.cu` plays as run #1780 did at its end. `COLUMNS` in `games/othello/dataset.py` says what a file has.

```bash
uv run cloud_dataset.py start data/a othello/12x128/generate.cu --weights r1780.weights --files 297 --machines 10 --dollars 28 -- --seed 1
uv run cloud_dataset.py sync data/a --follow       # brings the files as they are made
uv run cloud_dataset.py start data/a --files 495 --dollars 46      # makes what is missing, here 198 more
uv run cloud_dataset.py stop data/a
uv run games/othello/dataset.py data/a             # replays and checks every game, then says what is in them
```

Half of the games begin at a random position of 12 discs and half after 8 random moves from the usual one, as on FlipSight, unless `--opening-share` says otherwise. Run #1780's own dataset, `r1780-1024v`, has none of the latter: it was made by commit ab2b7858, which can also add to it.

`start` only says what it would do and cost, until it gets `--yes`. All machines together stop before `--dollars` is spent, and the files that are whole stay. The random numbers of a game follow from its number, and a batch always has the same size, so a file has the same bytes whichever machine makes it and whatever is played beside it. That holds for one kind of GPU, one `--play-batch` and one version of the program, so `start` refuses another GPU or version for a dataset that has begun.

A file has 4,096 games, each played to its end: none is left out for being long. With the settings of `generate.cu` about 40,000 of its positions are searched in full, for about 710 bytes each, which includes the three others between them.

**Holding out positions.** Random starts come again, turned or mirrored too, and strong play from them stays together for long: of 1.2 million games 85% share their start with another, up to symmetry. Of the positions of 5% of the games, 41% are in the other games too, and still 29% if all games of a start are held out together. So leave out of a test set what is also in the training set, compared up to symmetry.

Without Modal, `./build.sh othello/12x128/generate.cu` builds the program, and `build/generate --weights <file> --dir data/a --files "0 1 2"` makes files here.

### Where runs are kept
Runs are kept in a Modal Volume named `turbozero`, a folder each, named like the directory here. `uv run modal volume rm -r turbozero a` deletes one.

## Issues
If you use this project and encounter an issue, error, or undesired behavior, please submit a [GitHub Issue](https://github.com/jcbmrshll/turbozero/issues) and I will do my best to resolve it as soon as I can. You may also contact me directly via `hello@jacob.land`.

## Contributing 
Contributions, improvements, and fixes are more than welcome! For now I don't have a formal process for this, other than creating a [Pull Request](https://github.com/jcbmrshll/turbozero/pulls). For large changes, consider creating an [Issue](https://github.com/jcbmrshll/turbozero/issues) beforehand.

If you are interested in contributing but don't know what to work on, please reach out. I have plenty of things you could do.

Before opening a pull request, run the checks:
```
./test.sh            # the C++ and CUDA tests; --cpu for those that need no GPU
./check.sh           # ruff (lint and format), pyright and the Python tests
./check.sh --quick   # without the tests
```
Both report everything that fails, and `check.sh` lists what it did not run. To run one check by itself, use `uv run ruff check .`, `uv run ruff format --check .`, `uv run pyright` or `uv run pytest`.

To run ruff automatically on each commit, install the pre-commit hooks once:
```
uv run pre-commit install
```

## References
Papers/Repos I found helpful.

Repositories:
* [google-deepmind/open_spiel](https://github.com/google-deepmind/open_spiel): RL algorithms

Papers:
* [Mastering Chess and Shogi by Self-Play with a General Reinforcement Learning Algorithm](https://arxiv.org/abs/1712.01815)
* [Revisiting Fundamentals of Experience Replay](https://arxiv.org/abs/2007.06700)


## Cite This Work
If you found this work useful, please cite it with:
```
@software{turbozero,
  author = {Marshall, Jacob},
  title = {{turbozero: fast + parallel AlphaZero}},
  url = {https://github.com/jcbmrshll/turbozero}
}
```
