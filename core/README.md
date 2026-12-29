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

## Tests

`./test.sh` builds and runs everything, `./test.sh core` or `./test.sh <game>` a part. Each
`tests/*_test.cu` is a program. Tests need an NVIDIA GPU, but no reference from another framework.
Gradients are checked against the slope of the loss in float64 (`// precision: float64`).

## Rules

- Change an interface (`game.h`, `network.h`, `heads.cuh`, and the declarations in `trainer.cuh`,
  `replay.cuh`, `search.cuh`, `selfplay.cuh`) only with the lead's agreement: others build on it.
- Every gradient written by hand has a float64 check, and a new check is shown to fail on a
  mistake made on purpose.
- The same seed gives the same bits. No atomics on floating-point sums.
- A test takes seconds. Time and test on the GPU briefly: it is shared.
- Less code. No option, layer or fallback without a user today, and no compatibility with old files.
