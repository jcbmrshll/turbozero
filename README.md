# *turbozero* 🏎️ 🏎️ 🏎️ 🏎️

📣 If you're looking for the old PyTorch version of turbozero, it's been moved here: [turbozero_torch](https://github.com/jcbmrshll/turbozero_torch) 📣

#### *`turbozero`* is a vectorized implementation of [AlphaZero](https://deepmind.google/discover/blog/alphazero-shedding-new-light-on-chess-shogi-and-go/) written in JAX

It contains:
* Monte Carlo Tree Search with subtree persistence
* Batched Replay Memory
* A complete, customizable training/evaluation loop

#### *`turbozero`* is *_fast_* and *_parallelized_*:
 * every consequential part of the training loop is JIT-compiled
 * self-play and evaluation episodes are batched/vmapped with hardware-acceleration in mind

#### *`turbozero`* is *_extendable_*:
 * change how the search picks moves, backs up values or makes its training targets by extending its parts in [`core/evaluators/mcts`](https://github.com/jcbmrshll/turbozero/tree/main/core/evaluators/mcts)

#### *`turbozero`* is *_flexible_*:
 * easy to integrate with you custom JAX environment or neural network architecture.
      * networks are [Equinox](https://github.com/patrick-kidger/equinox) modules, trained with [Optax](https://github.com/google-deepmind/optax); see [`apply_nn`](https://github.com/jcbmrshll/turbozero/blob/main/core/networks/utils.py) for the calling convention
 * Use the provided training and evaluation utilities, or pick and choose the components that you need.

To get started, check out the [Othello example](https://github.com/jcbmrshll/turbozero/tree/main/examples/othello), whose training script walks through each component

## Installation
`turbozero` uses [`uv`](https://docs.astral.sh/uv/) for dependency management. With `uv` installed, run:
```
./install.sh
```
This creates a `.venv` with all dependencies. If an NVIDIA GPU is present it installs the CUDA 13 build of JAX (requires NVIDIA driver >= 580), otherwise the CPU build. Re-run `./install.sh` rather than a bare `uv sync`, which would remove the GPU libraries. For other accelerators, see https://docs.jax.dev/en/latest/installation.html.

## Examples
Example training scripts live in `examples/`:
```
uv run examples/othello/train.py   # AlphaZero, scored every epoch against Edax's scores of fixed positions
uv run examples/connect_four/train.py   # AlphaZero, scored every epoch against a perfect solver's scores of fixed positions
```
Pass `--help` to see their options.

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
uv run cloud.py sync runs/a --all       # every epoch's weights, and the save to go on from here
```
`start` prints the price per hour and returns once the run has begun, which needs nothing from this machine after that. What follows `--` goes to the game's program, `--from` with a file of weights or another run included.

`--dollars` is for the whole run, all its starts together: it saves and ends before that is spent. The count is `cloud.py`'s own, from the prices at its top, for the GPU, 2 cores and 8 GiB of memory (`--cores`, `--memory`). Building the program, on a CPU, and storage come on top. `change --dollars` sets another limit while the run goes on. It sends `live` too, whose settings hold from the next epoch, and so does `sync`.

`stop` waits until nothing of the run is left on Modal, and fails if something still is.

`sync --follow` does that every 30 seconds until the run has ended, so that anything which reads a run's directory as it is written (`core/files.h`) shows it as it goes. Interrupting it leaves the run alone. Its exit status says whether the run ended well.

A run that Modal moves to another machine goes on by itself. One that crashed, or whose container is gone, goes on with `start`, from its last save (`--save-every`). `sync` says which it is.

### More machines that play
One machine trains, and any number of others play the games for it (`core/README.md`, "Playing on other machines"):
```
uv run cloud.py start runs/b othello/12x128 --gpu H100 --actors 9 --actor-gpu L40S --dollars 80
uv run cloud.py change runs/b --actors 5        # from now on 5 play; 0 leaves it all to the one that trains
uv run cloud.py sync runs/b             # how many run, and what all cost an hour, too
```
`--dollars` is one limit for all of them. An actor has the GPU of `--gpu` if `--actor-gpu` isn't given, 8 cores (`--actor-cores`) and the run's memory. `--cpu-actors N` adds machines without a GPU, of 16 cores each (`--cpu-actor-cores`), for a game whose network runs on the CPU too. `--actors auto` starts with 2 and finds the number that makes an epoch cheapest, from the run's own metrics and the prices: more of them while training waits for games, fewer when games would be dropped. It looks at every epoch, and changes the number once three in a row agree. The run's `log` says why, and the metric `fleet_actors_wanted` how many. It never takes less than one, and a number given with `change` wins.

The numbers can change while the run goes on, and the kinds of machines when it is started again. Actors take the settings in `live` with the next network, without a restart.

Modal limits how many GPUs an account has at once. A run takes at most 10, the one that trains included (`--most-gpus`). It goes on with fewer: an actor that waits for a GPU costs nothing, and the training machine plays for itself as long as it has too few games. One that is lost or crashes is replaced, up to a number an hour. When the run ends, they end with it, and if the training machine is lost, after ten minutes.

A run has actors only if it began with `--actors` (0 will do) or `--cpu-actors`. The metrics' `dollars_spent`, `dollars_per_hour`, `fleet_actors` and `learner_wait_seconds` say what they cost and whether they are enough.

### Where runs are kept
Runs are kept in a Modal Volume named `turbozero`, a folder each, named like the directory here. `uv run modal volume rm -r turbozero a` deletes one.

## Monitoring runs
`--log-dir DIR` writes a training run's metrics, status and config to files in `DIR`:
```
uv run examples/othello/train.py --log-dir runs/first-log
```
In your own scripts, pass `monitor=RunDirMonitor(DIR)` (from `core.monitoring`) to the `Trainer`, or any object with the methods of `core.monitoring.RunMonitor` to send them elsewhere.

## Issues
If you use this project and encounter an issue, error, or undesired behavior, please submit a [GitHub Issue](https://github.com/jcbmrshll/turbozero/issues) and I will do my best to resolve it as soon as I can. You may also contact me directly via `hello@jacob.land`.

## Contributing 
Contributions, improvements, and fixes are more than welcome! For now I don't have a formal process for this, other than creating a [Pull Request](https://github.com/jcbmrshll/turbozero/pulls). For large changes, consider creating an [Issue](https://github.com/jcbmrshll/turbozero/issues) beforehand.

If you are interested in contributing but don't know what to work on, please reach out. I have plenty of things you could do.

Before opening a pull request, run the checks CI runs:
```
./check.sh           # ruff (lint and format), pyright and the tests
./check.sh --quick   # without the tests
```
It reports every check that fails and lists what it did not run. The tests run on CPU, in up to 8 processes. They take a few minutes the first time and less after that, once JAX has cached the programs they compile (in `~/.cache/turbozero/jax-tests`). To run one check by itself, use `uv run ruff check .`, `uv run ruff format --check .`, `uv run pyright` or `uv run pytest`.

To run ruff automatically on each commit, install the pre-commit hooks once:
```
uv run pre-commit install
```

## References
Papers/Repos I found helpful.

Repositories:
* [google-deepmind/mctx](https://github.com/google-deepmind/mctx): Monte Carlo tree search in JAX
* [sotetsuk/pgx](https://github.com/sotetsuk/pgx): Vectorized RL game environments in JAX
* [instadeepai/flashbax](https://github.com/instadeepai/flashbax): Accelerated Replay Buffers in JAX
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
