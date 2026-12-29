"""AlphaZero on Othello, tracked by how close a weight average of the network comes to a strong
engine's moves and values on fixed positions.

Self-play games are collected in parallel across a batch of environments, with Monte Carlo
Tree Search run on each of them, playing with a weight average of the network (see
--average-epochs); the network then trains on batches sampled from replay memory. Self-play
games start from XOT openings (see xot.py), which keeps them varied.

    uv run examples/othello/train.py
    uv run examples/othello/train.py --epochs 20 --monitor

Every epoch it scores the average on the engine-labelled set, if there is one (see
engine_set.py and --engine-set), logged as `engine_*`. Games measure strength:
`evaluate.py` plays checkpoints against engines and each other, and the Elo league rates them.

With --monitor the run logs to slick's seaglass server ($SEAGLASS_URL, set in a slick task;
--monitor URL for another, e.g. `uv run seaglass serve --dir runs` at http://localhost:8008).
With --log-dir DIR it writes its metrics, status and config as files in DIR instead.
The run's page shows the metrics.

The first epoch is slow: nearly all of the training loop is JIT-compiled the first time it
runs. The compiled programs are kept on disk (see --compile-cache), so a run's next start
with the same shapes and code loads them instead.

The average's weights go to --ckpt-dir/avg4/<epoch>.eqx every --save-weights-every epochs;
`evaluate.py` evaluates them (see README.md). With --save-state-at or --save-state-every, the
whole training state (network, optimizer, weight average, replay buffer, games in progress,
rng) is saved there too, to continue the run exactly with --resume, to continue it with other
settings with --branch-from (e.g. a lower --lr), or to fork new runs from with --init-from
(see README.md):

    uv run examples/othello/train.py --epochs 150 --save-state-at 150 --ckpt-dir runs/trunk
    uv run examples/othello/train.py --epochs 250 --lr 1e-4 --branch-from runs/trunk --ckpt-dir runs/trunk-1e-4
    uv run examples/othello/train.py --epochs 30 --init-from runs/trunk --ckpt-dir runs/fork
    uv run examples/othello/train.py --epochs 200 --save-state-every 10 --ckpt-dir runs/long --resume
"""

import argparse
import tempfile
import warnings
from collections.abc import Callable, Collection
from functools import partial
from pathlib import Path
from typing import Any, cast

import jax
import numpy as np
from engine_set import DEFAULT_PATH as DEFAULT_ENGINE_SET
from engine_set import MARGIN_BUCKETS, EngineSet
from exact_labels import (
    SOLVERS,
    default_threads,
    empty_squares,
    make_solve_fn,
    solve_slots,
)
from game import (
    DEFAULT_NET,
    MAX_DEPTH,
    PLAY_PRIOR_TEMPERATURE,
    SCORE_THRESHOLDS,
    SGD_WEIGHT_DECAY,
    SYMMETRY_TRANSFORM_FNS,
    TRAVERSAL_STEPS,
    WEIGHT_DECAY,
    env,
    episode_metrics,
    make_network,
    make_optimizer,
    make_position_groups,
    metadata,
    position_states,
    state_to_nn_input,
    step_fn,
)
from ggs_jax import make_ggs_init_fn
from xot import load_xot, make_xot_init_fn

from core.evaluators.alphazero import AlphaZero
from core.evaluators.evaluation_fns import make_nn_eval_fn
from core.evaluators.mcts.action_selection import FPU, LOSS_FPU, PUCTSelector
from core.evaluators.mcts.mcts import MCTS, PlayoutCap
from core.evaluators.mcts.policy_targets import PrunedVisitCounts, VisitCounts
from core.memory.replay_memory import EpisodeReplayBuffer
from core.monitoring import DEFAULT_URL, Monitor, RunDirMonitor, RunMonitor
from core.training.endgame_solve import PAST_LABELS, EndgameSolve
from core.training.exploration import Exploration, MoveTemperature
from core.training.loss_fns import az_default_loss_fn
from core.training.train import Trainer, Validator
from core.training.validation import (
    ScoredPositionsValidator,
    SearchTargetValidator,
)

# self-play moves' compute an epoch, in each environment (see --selfplay-cycles)
COLLECTION_STEPS = 128
# compiled programs, kept between runs (see --compile-cache)
DEFAULT_COMPILE_CACHE = Path.home() / ".cache" / "turbozero" / "jax-train"


def epoch_list(text: str) -> list[int]:
    """Parses --save-state-at: epochs separated by commas."""
    try:
        epochs = [int(epoch) for epoch in text.split(",")]
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"expected epochs separated by commas, e.g. 50,150, got {text!r}"
        ) from None
    if any(epoch < 1 for epoch in epochs):
        raise argparse.ArgumentTypeError(f"epochs must be positive, got {text!r}")
    return epochs


def solve_empties(text: str) -> int | None:
    """Parses --solve-empties: empty squares in [0, 60), or "off" (None)."""
    if text == "off":
        return None
    try:
        empties = int(text)
    except ValueError:
        empties = -1
    if not 0 <= empties < 60:
        raise argparse.ArgumentTypeError(
            f"empty squares in [0, 60) or off, got {text!r}"
        )
    return empties


def stop_empties(text: str) -> tuple[int, int]:
    """Parses --solve-stop-empties: HIGH:LOW empty squares with HIGH >= LOW >= 0, N (N:N), or
    "end" (0:0)."""
    try:
        high, sep, low = ("0" if text == "end" else text).partition(":")
        depths = (int(high), int(low if sep else high))
    except ValueError:
        depths = (-1, -1)
    if not 0 <= depths[1] <= depths[0] < 60:
        raise argparse.ArgumentTypeError(
            f"HIGH:LOW empty squares with 60 > HIGH >= LOW >= 0, N, or end, got {text!r}"
        )
    return depths


def fpu(text: str) -> FPU:
    """Parses --fpu and --root-fpu (see `FPU.parse`)."""
    try:
        return FPU.parse(text)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"{text!r}: expected a Q (e.g. -1, 0), parent, or parent-R (e.g. parent-0.2)"
        ) from None


def playout_cap(text: str) -> PlayoutCap:
    """Parses --playout-cap, FULL_PROBABILITY:FAST_SIMS, e.g. 0.25:43."""
    try:
        probability, fast = text.split(":")
        cap = PlayoutCap(float(probability), int(fast))
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"{text!r}: expected FULL_PROBABILITY:FAST_SIMS, e.g. 0.25:43"
        ) from None
    if not (0 < cap.full_probability <= 1 and cap.fast_iterations > 0):
        raise argparse.ArgumentTypeError(
            f"{text!r}: the probability is in (0, 1], the fast sims positive"
        )
    return cap


def move_temperature(text: str) -> MoveTemperature:
    """Parses --move-temperature, EARLY:LATE:HALFLIFE[:START], e.g. 1.0:0.15:8:8."""
    try:
        parts = text.split(":")
        if len(parts) not in (3, 4):
            raise ValueError
        start = int(parts[3]) if len(parts) == 4 else 0
        return MoveTemperature(float(parts[0]), float(parts[1]), float(parts[2]), start)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"{text!r}: expected EARLY:LATE:HALFLIFE[:START], 0 < LATE <= EARLY, a positive "
            "HALFLIFE, e.g. 1.0:0.15:8:8"
        ) from None


def load_engine_set(
    parser: argparse.ArgumentParser, args: argparse.Namespace
) -> EngineSet | None:
    """Loads the engine-labelled set to validate on, None if there's to be none. A missing
    default set is skipped with a warning (build one with label_positions.py); a missing
    --engine-set is an error."""
    if args.validate_every <= 0:
        return None
    if args.engine_set is not None:
        if not Path(args.engine_set).exists():
            parser.error(f"--engine-set {args.engine_set}: no such file")
        return EngineSet.load(args.engine_set)
    if not DEFAULT_ENGINE_SET.exists():
        warnings.warn(
            f"no engine-labelled set at {DEFAULT_ENGINE_SET}, so the network won't be scored "
            "against an engine: build one with label_positions.py, or pass --engine-set",
            stacklevel=2,
        )
        return None
    return EngineSet.load(DEFAULT_ENGINE_SET)


def add_selfplay_args(
    parser: argparse.ArgumentParser, *, micro_solve_default: int = 0
) -> None:
    """Adds the self-play settings to `parser`: the search, the moves played, the starts and the
    exact endgame labels. modal_learner.py's distributed learner takes the same ones and
    publishes them to its actors (see `modal_learner.search_config`), so one run's flags mean
    the same self-play on either (other than the GPU-only --tree-factor, --advance-every...).
    Checked by `check_selfplay_args`."""
    parser.add_argument(
        "--sims", type=int, default=128, help="MCTS iterations per self-play move"
    )
    parser.add_argument(
        "--playout-cap",
        type=playout_cap,
        default=None,
        metavar="P:FAST",
        help="playout cap randomization (KataGo): search each self-play move with --sims "
        "iterations with probability P, and otherwise with FAST, without the root's noise; "
        "only the --sims searches' positions are stored for training, e.g. 0.25:43. Size "
        "--buffer by the share stored, and see --selfplay-cycles and --advance-every",
    )
    parser.add_argument(
        "--fpu",
        type=fpu,
        default=LOSS_FPU,
        metavar="FPU",
        help="first-play urgency of self-play's search: the Q, on [-1, 1], PUCT gives a move "
        "it hasn't visited. A number is that Q: -1 (the default) a loss, as AlphaZero's "
        "pseudocode, 0 a draw. parent-R is the node's own Q less R x sqrt(prior mass of the "
        "moves visited), as Leela Zero, Lc0 and KataGo: parent-0.2 is 0.1 of a win "
        "probability below it at most (see core's FPU)",
    )
    parser.add_argument(
        "--root-fpu",
        type=fpu,
        default=None,
        metavar="FPU",
        help="the root's first-play urgency, if not --fpu's, e.g. parent (no reduction) as "
        "KataGo's and Leela Zero's self-play, whose root noise spreads the search already",
    )
    parser.add_argument(
        "--sampling-moves",
        type=int,
        default=None,
        metavar="N",
        help="self-play samples moves in proportion to visit counts for the first N "
        "moves of a game (default 20), then plays the most-visited move, as AlphaZero (30) "
        "and OLIVAW (20) did. N counts from the standard start, so it includes an XOT "
        "opening's 8 moves. 0 samples none; one past a game's length, every move. With "
        "--value-gap-temperature, the moves that rule samples before playing greedily "
        "(default: every move)",
    )
    parser.add_argument(
        "--move-temperature",
        type=move_temperature,
        default=None,
        metavar="EARLY:LATE:HALFLIFE[:START]",
        help="instead of --sampling-moves, KataGo's decaying move temperature: sample every "
        "self-play move from the policy target raised to 1/T, with T decaying from EARLY "
        "towards LATE, halving its distance every HALFLIFE moves from move START (default 0; "
        "moves count from the standard start, as --sampling-moves'). E.g. 1.0:0.15:8:8 or "
        "0.75:0.15:8:8",
    )
    parser.add_argument(
        "--value-gap-temperature",
        type=float,
        default=None,
        metavar="TAU",
        help="sample self-play moves in proportion to their policy target times "
        "exp(-gap / TAU) instead of the visits alone, where gap is how far the move's search "
        "value falls below the most-visited move's, in expected score (0 to 1). E.g. 0.03: a "
        "move 0.03 worse keeps about a third of its share. Every move, or the first N with "
        "--sampling-moves N",
    )
    parser.add_argument(
        "--forced-playouts",
        type=float,
        default=0.0,
        metavar="K",
        help="KataGo forced-playouts coefficient k at the root of full searches (default 0, "
        "off; KataGo uses 2.0): every already-visited root child gets at least "
        "floor(sqrt(k * P_noised(c) * sum N)) visits. Pair with --policy-target pruned-visits "
        "so failed forced tests are stripped from the stored policy target. Inactive on fast "
        "PCR searches",
    )
    parser.add_argument(
        "--policy-target",
        choices=["visits", "pruned-visits"],
        default="visits",
        help="what the policy head trains towards: raw root visit counts (visits, default) or "
        "KataGo's pruned visit counts (pruned-visits: subtracts up to n_forced visits from "
        "non-best moves while PUCT(c) < PUCT(c*) when --forced-playouts > 0, or uncapped "
        "against the clean prior when --forced-playouts == 0)",
    )
    parser.add_argument(
        "--dirichlet-alpha",
        type=float,
        default=0.3,
        help="concentration of the Dirichlet noise mixed into each self-play root's prior: "
        "lower puts it on fewer moves (AlphaZero: 0.3 chess, 0.15 shogi, 0.03 Go)",
    )
    parser.add_argument(
        "--dirichlet-epsilon",
        type=float,
        default=0.25,
        help="share of each self-play root's prior that is Dirichlet noise (0 for none)",
    )
    parser.add_argument(
        "--prior-temperature",
        type=float,
        default=1.0,
        metavar="T",
        help="softmax temperature of the policy prior at every node during self-play MCTS "
        "(default 1.0, the raw policy; > 1 flattens the prior so PUCT explores plausible "
        "alternatives deeper in the tree; play uses PLAY_PRIOR_TEMPERATURE=2.0)",
    )
    parser.add_argument(
        "--search-value",
        choices=["wdl", "margin"],
        default="wdl",
        help="what self-play MCTS backs up as node Q-values: wdl (default, the value head on "
        "[-1, 1] and terminal game results) or margin (expected final disc margin in [-64, 64] "
        "from score_head=margin and exact terminal margins, with parent-centered PUCT at "
        "--margin-tau, matching donnager's GGS SynchroMargin M-MCTS)",
    )
    parser.add_argument(
        "--margin-tau",
        type=float,
        default=8.0,
        metavar="DISCS",
        help="with --search-value margin, parent-centered PUCT logistic scale in discs: "
        "sigmoid(2 * (child_m - parent_m) / tau) (default 8.0, matching donnager's "
        "DEFAULT_MARGIN_TAU)",
    )
    parser.add_argument(
        "--standard-starts",
        type=float,
        default=0.0,
        help="fraction of self-play games from the standard start; the rest start from "
        "XOT openings (or s8r12 starts with --s8r12-starts)",
    )
    parser.add_argument(
        "--s8r12-starts",
        type=float,
        default=0.0,
        help="fraction of non-standard self-play starts drawn on the fly from GGS s8r12 "
        "random 12-disc starts (0.0 keeps pure XOT, 1.0 uses pure s8r12)",
    )
    parser.add_argument(
        "--openings-file",
        default=None,
        metavar="PATH",
        help="optional .npz bitboard opening pool (me: uint64, opp: uint64, ply: uint8) "
        "used in place of XOT for the (1 - --s8r12-starts) non-standard share in distributed "
        "self-play",
    )
    # exact endgame labels
    parser.add_argument(
        "--solve-empties",
        type=solve_empties,
        default=20,
        metavar="N",
        help="exact endgame labels: once a self-play game reaches N or fewer empty squares, "
        "an exact solver's result for that position is every earlier position's value "
        "target, and each position stored from there on is labelled as --solve-past-labels "
        "says (see exact_labels.py). A game cut in an epoch is solved during the next "
        "epoch's self-play and trained on from then. Default 20; off plays games to the end "
        "and labels them with the played result",
    )
    parser.add_argument(
        "--solve-stop-empties",
        type=stop_empties,
        default=(14, 12),
        metavar="HIGH:LOW",
        help="with --solve-empties, where games stop past N empty squares: each at a depth "
        "drawn uniformly from LOW + 1 to HIGH empty squares, so the share of games still "
        "playing falls linearly from all at HIGH to none at LOW (an even HIGH - LOW stops as "
        "many at even depths as at odd ones). A single number stops every game there: N or "
        "more at its solve point, end (0) at its end. Default 14:12",
    )
    parser.add_argument(
        "--solve-balance-parity",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="with --solve-empties, with probability 0.5 solve each game at the position after "
        "the one reaching N empty squares, so that the positions before it are as often an "
        "odd number of moves from the solved one as an even number, and Black and White are "
        "as often to move at it. Default on (--no-solve-balance-parity to disable)",
    )
    parser.add_argument(
        "--solve-past-labels",
        choices=PAST_LABELS,
        default="outcome",
        help="with --solve-empties, how positions stored from N empty squares on are labelled: "
        "exact, each with its own exact result; outcome, with the game's: its stop "
        "position's exact result (or its played result if it ends before its stop), two "
        "solves a game at most. Exact labels are minimax values of positions often reached "
        "by a mistake; outcome labels, like those before N, include the game's own mistakes. "
        "Default outcome",
    )
    parser.add_argument(
        "--solve-exact",
        action="store_true",
        help="with --solve-empties, solve for the exact final margin, not just the result: "
        "a score head's targets (score_head=margin in --net) for solved positions, unknown "
        "otherwise. Several times slower at 20 empties",
    )
    parser.add_argument(
        "--micro-solve-empties",
        type=int,
        default=micro_solve_default,
        metavar="N",
        help="in distributed native self-play MCTS, exact-solve non-root leaves at <= N empties "
        "with the bitboard solver instead of evaluating the network (0..12; default 12 in "
        "modal_learner.py, 0 in local GPU train.py)",
    )


def add_validation_args(parser: argparse.ArgumentParser) -> None:
    """Adds the settings of what's scored each epoch besides training's own metrics, all forward
    passes of the network: the engine-labelled set, the average probe and the self-play data's
    metrics. modal_learner.py's distributed learner takes the same ones. Checked by
    `check_training_args`."""
    parser.add_argument(
        "--noise-probe-every",
        type=int,
        default=5,
        metavar="N",
        help="epochs between scoring raw weights and --long-average-epochs against the weight "
        "average on the engine-labelled set: logs raw_gain_over_avg_* (SGD jitter) and "
        "long_gain_over_avg_* (residual noise vs lag). 0 for never",
    )
    parser.add_argument(
        "--engine-set",
        default=None,
        metavar="PATH",
        help="the engine-labelled set to validate the average on (see engine_set.py; default "
        f"{DEFAULT_ENGINE_SET}, skipped with a warning if it doesn't exist)",
    )
    parser.add_argument(
        "--validate-every",
        type=int,
        default=1,
        help="epochs between scoring the average on the engine-labelled set (0 for never). "
        "A forward pass over its positions: a fraction of a second",
    )
    parser.add_argument(
        "--data-positions",
        type=int,
        default=4096,
        metavar="N",
        help="every epoch, score N of the positions self-play stored, and N of the last two "
        "epochs' with outcomes, for what its data is like: data_* by phase and side to move "
        "(see Trainer.data_metrics). 0 for none",
    )


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="AlphaZero on Othello.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument(
        "--net",
        default=DEFAULT_NET,
        help="the network: KIND:DEPTHxWIDTH[,FIELD=VALUE...], e.g. resnet:10x128 for "
        "AlphaZero's ResNet with 10 blocks of 128 channels, resnet:10x128,pool_every=3,"
        "heads=pooled with KataGo's global pooling, or transformer:8x256 (see "
        "core.networks.spec.network_config)",
    )
    # self-play
    parser.add_argument(
        "--envs",
        type=int,
        default=1024,
        help="self-play environments: games played at once, each with --buffer positions of "
        "replay memory (tune_selfplay.py picks the fastest that fits). A saved state forks "
        "into another count only with --init-without-buffers",
    )
    # what self-play plays: the settings distributed actors take too (see add_selfplay_args)
    add_selfplay_args(parser)
    parser.add_argument(
        "--tree-factor",
        type=float,
        default=4.0,
        help="self-play search tree capacity, in nodes per MCTS iteration (the tree is "
        "kept between moves, so it needs room for the reused subtree too; at 2, reused "
        "trees fill and searches get clipped)",
    )
    parser.add_argument(
        "--traversal-steps",
        type=int,
        default=TRAVERSAL_STEPS,
        help="steps down the tree a self-play search's traversal takes between checks for "
        "having reached its leaf: the same search whatever the number, but on GPU each check "
        "waits on the host, and more steps a check compute more past the leaf",
    )
    parser.add_argument(
        "--advance-every",
        type=int,
        default=None,
        help="self-play cycles between plays of the moves whose searches are done (a search "
        "done in between goes on until then): by default a whole search's, or 5 with "
        "--playout-cap (tune_selfplay.py picks the fastest)",
    )
    parser.add_argument(
        "--selfplay-cycles",
        type=int,
        default=None,
        metavar="CYCLES",
        help="self-play's compute per epoch, in search cycles per environment (a cycle is a "
        f"network evaluation of the root or of an iteration's leaf): by default "
        f"{COLLECTION_STEPS} moves' searches, {COLLECTION_STEPS} x (--sims + 1), rounded down "
        "to a multiple of --advance-every. Holds self-play's compute fixed across settings, "
        "e.g. with --playout-cap, whose moves take fewer on average. A multiple of "
        "--advance-every, so that every epoch's searches stay in step",
    )
    parser.add_argument(
        "--inference-dtype",
        default="bfloat16",
        help="dtype the network computes in during self-play (bfloat16 is about twice as "
        "fast as float32, and plays as well)",
    )
    parser.add_argument(
        "--solver",
        choices=SOLVERS,
        default="native",
        help="with --solve-empties, the exact solver: native (endgame.py) or edax (needs "
        "setup_edax.sh, not on Modal)",
    )
    parser.add_argument(
        "--solve-threads",
        type=int,
        default=None,
        help="with --solve-empties, the solver's cores (default: every core this process "
        "may run on; it runs while self-play does, which mostly waits on the GPU)",
    )
    # replay buffer and training
    parser.add_argument(
        "--buffer",
        type=int,
        default=1125,
        help="replay memory: positions kept per environment (1125 is about 9 epochs of "
        "self-play). Training maps each position it samples through a random symmetry",
    )
    parser.add_argument(
        "--buffer-window",
        type=int,
        default=None,
        metavar="N",
        help="train on only each environment's newest N positions of the --buffer kept, as if "
        "the buffer held N: a branch (--branch-from) may widen it at once onto positions the "
        "run already has, e.g. --buffer 9000 --buffer-window 1125. Default all of --buffer",
    )
    parser.add_argument(
        "--train-batch",
        type=int,
        default=4096,
        help="samples per training step; if training runs out of memory with a big "
        "network, see --grad-accum and --remat, which keep the batch",
    )
    parser.add_argument(
        "--train-steps", type=int, default=256, help="training steps per epoch"
    )
    parser.add_argument(
        "--grad-accum",
        type=int,
        default=1,
        metavar="M",
        help="split each training batch into M micro-batches, one after another, and make "
        "one update with their mean gradient: activations take 1/M the memory. BatchNorm "
        "normalizes each micro-batch by its own statistics, so training differs a little "
        "from whole batches (see README.md). Must divide --train-batch",
    )
    parser.add_argument(
        "--remat",
        action="store_true",
        help="train with much less memory, for roughly a third more training compute: "
        "keep only each residual block's input for the backward pass, and compute its "
        "activations again (gradient checkpointing). --grad-accum is faster for the same "
        "memory",
    )
    parser.add_argument(
        "--train-dtype",
        default="bfloat16",
        help="dtype the network's convolutions compute in during training: bfloat16 is mixed "
        "precision, its parameters, BatchNorm and heads staying in float32",
    )
    parser.add_argument("--lr", type=float, default=1e-3, help="the learning rate")
    parser.add_argument(
        "--optimizer",
        choices=["adamw", "sgd"],
        default="adamw",
        help="AdamW, or SGD with --momentum, as AlphaZero and KataGo trained (they used L2 "
        "weight decay, a rate about 0.2-0.25 at batch 4096 and momentum 0.9). Under SGD a "
        "batch's size trades against the learning rate linearly",
    )
    parser.add_argument(
        "--momentum",
        type=float,
        default=0.9,
        help="with --optimizer sgd, the momentum",
    )
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=None,
        help="weight decay of the network's weights (not its biases or normalization layers): "
        f"AdamW's (default {WEIGHT_DECAY}), or with --optimizer sgd, w times this added to "
        f"the gradient, an L2 penalty of half this (default {SGD_WEIGHT_DECAY}; AlphaZero's "
        "penalty 1e-4 is 2e-4 here). A branch at a lower --lr holds the weight norm only if "
        "this rises by as much",
    )
    parser.add_argument(
        "--head-weight-decay",
        type=float,
        default=None,
        help="AdamW's weight decay of the weights no normalization follows (the output heads' "
        "linear maps and convolution, global pooling's maps), by default --weight-decay. Their "
        "norm settles near 1 / decay, not sqrt(lr / decay) as the normalized convolutions' "
        "does, so a --weight-decay scaled down with --lr grows them: a fixed one here holds "
        "them across learning rate drops",
    )
    parser.add_argument(
        "--norm-weight-decay",
        type=float,
        default=0.0,
        help="AdamW's weight decay of the normalization layers' per-channel scales, toward 0 "
        "(by default none)",
    )
    parser.add_argument(
        "--decoupled-decay",
        action="store_true",
        help="with --optimizer sgd, apply weight decay to the step after momentum, as AdamW "
        "does, instead of adding it to the gradient (L2)",
    )
    parser.add_argument(
        "--grad-clip",
        type=float,
        default=5.0,
        metavar="MAX_NORM",
        help="clip the global gradient L2 norm to MAX_NORM before the optimizer update (the "
        "unclipped norm is still logged as grad_norm); 0 to disable. Default 5.0",
    )
    parser.add_argument(
        "--revive-dead-every",
        type=int,
        default=5,
        metavar="N",
        help="with ConvNeXt blocks, every N epochs (not epoch 0) revive the hidden channels "
        "that died after training (their ReLU stopped firing and weight decay zeroed their "
        "weights): a fresh expand row and a zero project column, so the network's outputs "
        "don't change, and their optimizer moments reset. The ReLU stays exact, for the native "
        "net's sparse project. Default 5 (0 to disable); every epoch logs dead_expand_channels "
        "anyway",
    )
    parser.add_argument(
        "--value-weight",
        type=float,
        default=None,
        help="weight on MSE (v - z)^2 in total loss = policy_loss + value_weight * (v - z)^2 "
        "(default 0.0 when --net has value_head=none, otherwise 0.5 matching optax.l2_loss; "
        "1.0 matches AlphaZero). A value_head=wdl net weights its win/draw/loss cross-entropy "
        "2 * value_weight instead",
    )
    parser.add_argument(
        "--score-weight",
        type=float,
        default=None,
        help="with score_head=margin in --net, the weight of the final margin head's "
        "cross-entropy (default 0.50 when --net has value_head=none, otherwise 0.02)",
    )
    parser.add_argument(
        "--tail-weight",
        type=float,
        default=1.0,
        help="per-position loss weight for extreme-margin tails, ramping linearly from 1.0 "
        "at |pred_margin| <= 10 to W at |pred_margin| >= 20 via stop_gradient (state-only "
        "so p(y|x) stays unbiased, mean-normalized per batch to 1.0; default 1.0 disables "
        "weighting; requires score_head=margin)",
    )
    # the weight average
    parser.add_argument(
        "--average-epochs",
        type=float,
        default=4.0,
        metavar="H",
        help="self-play plays with, validation scores and checkpoints save an average of the "
        "network's weights over about H epochs (an exponential moving average whose horizon "
        "grows from 1 early in the run; training is unchanged); 1 for the network's own "
        "weights",
    )
    parser.add_argument(
        "--average-norm-batches",
        type=int,
        default=32,
        metavar="N",
        help="the weight average gets BatchNorm statistics of its own each epoch, the "
        "exact mean and variance over N training batches (--train-batch positions each, in "
        "--grad-accum micro-batches as training normalizes them) of the replay buffer through "
        "its weights (0: it uses the network's statistics, which fit only its own weights)",
    )
    parser.add_argument(
        "--long-average-epochs",
        type=float,
        default=None,
        metavar="H",
        help="horizon of a shadow longer weight average tracked alongside --average-epochs for "
        "the optimizer noise-floor probe (default: 4x --average-epochs, e.g. 16 at avg4; 0 for "
        "none)",
    )
    # memorization and validation
    parser.add_argument(
        "--holdout-envs",
        type=int,
        default=0,
        metavar="N",
        help="never train on the games of N of the self-play environments (e.g. 32 of 1024, "
        "about 3%% of the games), and every epoch score the network and its average on their "
        "positions and on the trained-on games' of the same ages: heldout_*, seen_*, and the "
        "difference memorized_*, what training fits in its replay buffer that doesn't carry "
        "over to new games. Default 0, none",
    )
    parser.add_argument(
        "--holdout-positions",
        type=int,
        default=32768,
        metavar="N",
        help="with --holdout-envs, the positions scored from each side every epoch, without "
        "replacement (all of a side's when it has fewer), rounded up to whole micro-batches: "
        "32768 adds about 5%% to training at the defaults",
    )
    add_validation_args(parser)
    # the search headroom probe, which the distributed learner leaves out
    parser.add_argument(
        "--headroom-every",
        type=int,
        default=10,
        metavar="N",
        help="every N epochs, search --headroom-positions of the engine-labelled set with "
        "self-play's search at each of --headroom-multiples of --sims (fresh trees, root "
        "noise, no playout cap) and score the targets against the engine: search_x<multiple>_*, "
        "the KL divergences search_kl_*, and search_sims, --sims itself (see "
        "SearchTargetValidator). 0 for never",
    )
    parser.add_argument(
        "--headroom-positions",
        type=int,
        default=4096,
        metavar="N",
        help="the engine-labelled positions --headroom-every searches, evenly spaced through "
        "the set",
    )
    parser.add_argument(
        "--headroom-multiples",
        type=float,
        nargs="+",
        default=[1, 2],
        metavar="M",
        help="the budgets --headroom-every compares, as multiples of --sims (rounded), the "
        "first the one the others are compared with. Metrics are named by multiple "
        "(search_x2_top1, search_x0p5_top1 for 0.5), so their series carry on when --sims "
        "changes",
    )
    # saves
    parser.add_argument(
        "--ckpt-dir",
        default=None,
        help="where to save the weights and states (default: a new temporary directory)",
    )
    parser.add_argument(
        "--save-weights-every",
        type=int,
        default=1,
        metavar="N",
        help="save the weight average (its weights and BatchNorm statistics, what a player "
        "loads) to --ckpt-dir/avg<H>/<epoch>.eqx after every N-th epoch's training, keeping "
        "them all",
    )
    parser.add_argument(
        "--save-raw-every",
        type=int,
        default=None,
        metavar="N",
        help="also save the network's own weights (its raw weights, which the average takes "
        "in) to --ckpt-dir/raw/<epoch>.eqx after every N-th epoch's training, all kept: "
        "avg<H>/<epoch>.eqx's raw counterpart",
    )
    parser.add_argument(
        "--save-state-at",
        type=epoch_list,
        default=[],
        metavar="EPOCHS",
        help="also save the whole training state (with the replay buffer, compressed: about "
        "0.5 GB for a 4x64 at --buffer 2250) to --ckpt-dir as state-<EPOCH>.npz once this many epochs are done, e.g. 150 or "
        "50,150, to branch or fork runs from",
    )
    parser.add_argument(
        "--save-state-every",
        type=int,
        default=None,
        metavar="N",
        help="also save the whole training state every N epochs, keeping the newest, to "
        "continue the run with --resume if it stops",
    )
    # how the run starts
    init = parser.add_mutually_exclusive_group()
    init.add_argument(
        "--init-from",
        default=None,
        metavar="PATH",
        help="fork a new run from a saved state (state-<EPOCH>.npz, or a --ckpt-dir to take "
        "the newest from): it starts at epoch 0, with its own games and seed, from the saved "
        "network, optimizer state, weight average and replay buffer. Needs the same --net and "
        "--envs; --buffer may differ (each environment's newest entries are kept)",
    )
    parser.add_argument(
        "--init-without-buffers",
        action="store_true",
        help="with --init-from, start with an empty replay buffer instead",
    )
    init.add_argument(
        "--resume",
        action="store_true",
        help="continue the run in --ckpt-dir from its newest saved state, exactly as if it "
        "hadn't stopped; pass the run's own arguments",
    )
    init.add_argument(
        "--branch-from",
        default=None,
        metavar="PATH",
        help="continue a run from a saved state (state-<EPOCH>.npz, or a directory to take the "
        "newest from) in a new --ckpt-dir with these arguments, e.g. a lower --lr or other "
        "--sims: the run goes on at its epoch, with its network, optimizer, weight average, "
        "buffer, games and rng; only the moves in progress are searched again if the search "
        "changed, and a different --buffer resizes the replay buffer. --epochs counts the "
        "run's epochs before the branch too",
    )
    # logging
    parser.add_argument("--name", default=None, help="the run's name on the server")
    parser.add_argument(
        "--notes",
        default=None,
        help="what the run is testing and why, shown on its seaglass page (else $SEAGLASS_NOTES)",
    )
    logs = parser.add_mutually_exclusive_group()
    logs.add_argument(
        "--monitor",
        nargs="?",
        const=DEFAULT_URL,
        default=None,
        metavar="URL",
        help=f"log to a seaglass server (default {DEFAULT_URL}: $SEAGLASS_URL, else slick's)",
    )
    logs.add_argument(
        "--log-dir",
        default=None,
        metavar="DIR",
        help="log the run as files in DIR: metrics.jsonl, status and config.json "
        "(see core/monitoring/run_dir.py)",
    )
    parser.add_argument(
        "--compile-cache",
        default=None,
        metavar="DIR",
        help="keep compiled XLA programs in DIR, so a run continued, branched or repeated "
        "skips most of its first epoch's compiling (default $JAX_COMPILATION_CACHE_DIR, else "
        f"{DEFAULT_COMPILE_CACHE}); '' or off for none",
    )
    return parser


def use_compile_cache(path: str | None) -> None:
    """Points JAX's persistent compilation cache at `path` (None: $JAX_COMPILATION_CACHE_DIR
    if set, else `DEFAULT_COMPILE_CACHE`; '' or "off": no cache). Before anything compiles: JAX
    reads the setting once, at its first compile."""
    if path is None:
        path = jax.config.jax_compilation_cache_dir or str(DEFAULT_COMPILE_CACHE)
    if path in ("", "off"):
        jax.config.update("jax_compilation_cache_dir", None)
        return
    jax.config.update("jax_compilation_cache_dir", path)
    # the self-play and training programs take seconds to tens of seconds; the many small
    # ones under half a second aren't worth the disk
    jax.config.update("jax_persistent_cache_min_compile_time_secs", 0.5)


def evaluator_settings(args: argparse.Namespace, network) -> dict:
    """Self-play's search settings with `network`, but its budget, tree size and playout cap,
    as `AlphaZero(MCTS)` takes them."""
    margin_mode = args.search_value == "margin"
    selector = PUCTSelector(
        fpu=args.fpu,
        root_fpu=args.root_fpu,
        forced_playouts_k=args.forced_playouts,
        margin_tau=args.margin_tau if margin_mode else None,
    )
    policy_target = (
        PrunedVisitCounts(selector, prior_temperature=args.prior_temperature)
        if args.policy_target == "pruned-visits"
        else VisitCounts()
    )
    return {
        "eval_fn": make_nn_eval_fn(
            network, state_to_nn_input, value="score" if margin_mode else "value"
        ),
        "branching_factor": env.num_actions,
        "action_selector": selector,
        "policy_target": policy_target,
        "temperature": 1.0,
        "prior_temperature": args.prior_temperature,
        "dirichlet_alpha": args.dirichlet_alpha,
        "dirichlet_epsilon": args.dirichlet_epsilon,
        "traversal_steps": args.traversal_steps,
        "max_depth": MAX_DEPTH,
        "terminal_value": "score" if margin_mode else "reward",
    }


def headroom_budgets(multiples: list[float], sims: int) -> dict[str, int]:
    """The headroom probe's budgets, `multiples` of `sims` rounded, by the names their metrics
    take: "x" and the multiple, its point a "p" (x1, x2, x0p5), which stay the same when `sims`
    changes."""
    return {f"x{m:g}".replace(".", "p"): round(m * sims) for m in multiples}


def headroom_batch(sims: int) -> int:
    """Sizes the headroom probe's batch at budget `sims`: positions searched at once, their trees
    about 2^20 nodes at most."""
    return max(64, min(1024, (1 << 20) // (sims + 1)))


def headroom_validator(
    engine_set: EngineSet, network, settings: dict, args: argparse.Namespace
) -> SearchTargetValidator:
    """--headroom-every's validator: self-play's search (`settings`, with `network` as it
    plays, e.g. in bfloat16) at each of --headroom-multiples of --sims, on
    --headroom-positions of the engine-labelled set, from fresh trees and without a playout
    cap: the full searches whose targets self-play stores. Its metrics are named by multiple
    (see `headroom_budgets`), so a run that changes --sims keeps its series; search_sims logs
    --sims beside them. Its standard errors resample the set's games whole."""
    scored = engine_set.scored_positions()
    count = min(args.headroom_positions, len(scored.legal))
    keep = np.linspace(0, len(scored.legal) - 1, count).round().astype(int)
    positions = scored.subset(keep)
    states = position_states(positions.observations, positions.legal)
    budgets = headroom_budgets(args.headroom_multiples, args.sims)
    evaluators = {
        name: AlphaZero(MCTS)(
            **settings,
            num_iterations=n,
            # a fresh tree: every simulation adds a node
            max_nodes=n + 1,
        )
        for name, n in budgets.items()
    }
    return SearchTargetValidator(
        positions,
        states,
        jax.vmap(metadata)(states),
        evaluators,
        step_fn,
        network,
        every=args.headroom_every,
        batch_size=headroom_batch(max(budgets.values())),
        name="search",
        config={"path": str(args.engine_set or DEFAULT_ENGINE_SET)},
        constants={"search_sims": args.sims},
    )


def make_evaluator(args: argparse.Namespace, network) -> MCTS:
    """Builds self-play's search, evaluating with `network`."""
    # AlphaZero takes an arbitrary search backend, here classic MCTS. Temperature 1.0 samples
    # moves in proportion to visit counts, for exploration during self-play
    return AlphaZero(MCTS)(
        **evaluator_settings(args, network),
        num_iterations=args.sims,
        max_nodes=int(args.tree_factor * args.sims),
        playout_cap=args.playout_cap,
    )


def check_selfplay_args(
    parser: argparse.ArgumentParser, args: argparse.Namespace
) -> None:
    """Checks `add_selfplay_args`' arguments."""
    if args.playout_cap is not None and args.playout_cap.fast_iterations >= args.sims:
        parser.error("--playout-cap's fast sims must be fewer than --sims")
    if args.dirichlet_alpha <= 0:
        parser.error("--dirichlet-alpha must be positive")
    if not 0 <= args.dirichlet_epsilon <= 1:
        parser.error("--dirichlet-epsilon must be between 0 and 1")
    if args.prior_temperature <= 0:
        parser.error("--prior-temperature must be positive")
    if args.forced_playouts < 0:
        parser.error("--forced-playouts must be non-negative")
    if args.move_temperature is not None and (
        args.sampling_moves is not None or args.value_gap_temperature is not None
    ):
        parser.error(
            "--move-temperature replaces --sampling-moves and --value-gap-temperature: pass one"
        )
    if args.value_gap_temperature is not None and args.value_gap_temperature <= 0:
        parser.error("--value-gap-temperature must be positive")
    if args.margin_tau <= 0:
        parser.error("--margin-tau must be positive")
    if not 0 <= args.s8r12_starts <= 1:
        parser.error("--s8r12-starts must be between 0 and 1")
    if not 0 <= args.micro_solve_empties <= 12:
        parser.error("--micro-solve-empties must be between 0 and 12")
    if (
        args.search_value == "margin"
        and args.solve_empties is not None
        and not args.solve_exact
    ):
        parser.error(
            "--search-value margin with --solve-empties needs --solve-exact so solved "
            "games label the margin head"
        )


def check_training_args(
    parser: argparse.ArgumentParser, args: argparse.Namespace
) -> None:
    """Checks the training, average, validation and save arguments train.py shares with
    modal_learner.py's distributed learner, filling in those whose defaults depend on others."""
    if args.optimizer != "sgd" and args.decoupled_decay:
        parser.error("--decoupled-decay goes with --optimizer sgd")
    if args.optimizer == "sgd" and (
        args.head_weight_decay is not None or args.norm_weight_decay
    ):
        parser.error("--head-weight-decay and --norm-weight-decay are AdamW's")
    if args.weight_decay is None:
        args.weight_decay = (
            SGD_WEIGHT_DECAY if args.optimizer == "sgd" else WEIGHT_DECAY
        )
    if args.grad_clip < 0:
        parser.error("--grad-clip can't be negative")
    if args.average_epochs < 1:
        parser.error("--average-epochs must be at least 1")
    if args.noise_probe_every < 0:
        parser.error("--noise-probe-every can't be negative")
    if args.long_average_epochs is None:
        args.long_average_epochs = (
            4.0 * args.average_epochs if args.noise_probe_every > 0 else None
        )
    elif args.long_average_epochs == 0:
        args.long_average_epochs = None
    elif args.long_average_epochs < 1:
        parser.error("--long-average-epochs must be 0 or at least 1")
    if args.save_weights_every < 1:
        parser.error("--save-weights-every must be positive")
    if args.data_positions < 0:
        parser.error("--data-positions can't be negative")
    if args.save_raw_every is not None and args.save_raw_every < 1:
        parser.error("--save-raw-every must be positive")
    score_only = "value_head=none" in args.net.split(",")
    if args.value_weight is None:
        args.value_weight = 0.0 if score_only else 0.5
    if args.score_weight is None:
        args.score_weight = 0.5 if score_only else 0.02
    if args.value_weight < 0:
        parser.error("--value-weight can't be negative")
    if args.value_weight == 0 and args.score_weight <= 0:
        parser.error("--value-weight 0 requires a positive --score-weight")
    if args.tail_weight <= 0:
        parser.error("--tail-weight must be positive")


def check_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    """Checks train.py's arguments, filling in those whose defaults depend on others."""
    check_selfplay_args(parser, args)
    check_training_args(parser, args)
    if args.resume and args.ckpt_dir is None:
        parser.error("--resume needs the run's --ckpt-dir")
    micro = args.train_batch // args.grad_accum
    if args.holdout_envs < 0 or args.holdout_positions <= 0:
        parser.error("--holdout-envs is at least 0, --holdout-positions positive")
    args.holdout_positions = -(-args.holdout_positions // micro) * micro
    if args.init_without_buffers and args.init_from is None:
        parser.error("--init-without-buffers needs --init-from")
    if args.advance_every is not None and args.advance_every < 1:
        parser.error("--advance-every must be positive")
    if args.advance_every is None and args.playout_cap is not None:
        # searches of varying lengths: see Trainer's advance_every
        args.advance_every = 5
    # whole chunks of cycles between advances: a remainder would end each epoch with a shorter
    # chunk, its searches played late, by the next epoch's first advance (see `Trainer`'s
    # collection_cycles_per_epoch)
    advance_every = args.advance_every or args.sims + 1
    if args.selfplay_cycles is None:
        args.selfplay_cycles = advance_every * max(
            COLLECTION_STEPS * (args.sims + 1) // advance_every, 1
        )
    elif args.selfplay_cycles < 1 or args.selfplay_cycles % advance_every:
        parser.error(
            f"--selfplay-cycles must be a positive multiple of the cycles between advances, "
            f"{advance_every} (--advance-every)"
        )
    if args.buffer_window is not None and not 0 < args.buffer_window <= args.buffer:
        parser.error("--buffer-window is 1 to --buffer positions")
    if args.headroom_every < 0 or args.headroom_positions < 1:
        parser.error("--headroom-every is at least 0, --headroom-positions positive")
    if min(args.headroom_multiples) <= 0:
        parser.error("--headroom-multiples must be positive")


def record_args(args: argparse.Namespace, skip: Collection[str] = ()) -> dict:
    """`args` but `skip` as a run's config records them, as JSON: a playout cap or move
    temperature as its config, an FPU as its text. `recorded_defaults` reads them back."""
    return {
        k: v.get_config()
        if isinstance(v, PlayoutCap | MoveTemperature)
        else str(v)
        if isinstance(v, FPU)
        else v
        for k, v in vars(args).items()
        if k not in skip
    }


def recorded_defaults(parser: argparse.ArgumentParser, recorded: dict) -> dict:
    """The arguments `record_args` recorded that `parser` takes, as `parser` would parse them:
    e.g. a run's to be another's defaults (`parser.set_defaults`)."""
    kinds = {"playout_cap": PlayoutCap, "move_temperature": MoveTemperature}
    actions = {a.dest: a for a in parser._actions}
    defaults = {}
    for name, value in recorded.items():
        action = actions.get(name)
        if action is None:
            continue
        if isinstance(value, dict):
            value = kinds[name](**value)
        elif isinstance(value, list) and action.nargs is None:
            # a tuple-typed argument, e.g. --solve-stop-empties
            value = tuple(value)
        elif isinstance(value, str) and action.type not in (None, str):
            value = cast(Callable[[str], Any], action.type)(value)
        defaults[name] = value
    return defaults


def make_trainer(
    args: argparse.Namespace,
    network,
    network_state,
    evaluator: MCTS,
    validators: list[Validator],
    monitor: RunMonitor | None = None,
) -> Trainer:
    """Builds the trainer of a run with `args` (as `check_args` left them): `network` trains,
    and self-play searches with `evaluator`."""
    openings = None if args.s8r12_starts >= 1.0 else load_xot()
    endgame_solve = None
    if args.solve_empties is not None:
        search = evaluator.search_cycles()
        cap = args.playout_cap
        # the standard start has 60 empty squares; XOT (8 moves) and s8r12 (12 discs) have 52
        opening_empties = 52 if openings is None else 60 - openings.shape[1]
        start_empties = 60 if args.standard_starts >= 1 else opening_empties
        endgame_solve = EndgameSolve(
            depth_fn=empty_squares,
            solve_depth=args.solve_empties,
            solve_fn=make_solve_fn(
                args.solver,
                args.solve_threads or default_threads(),
                exact=args.solve_exact,
            ),
            slots=solve_slots(
                args.selfplay_cycles,
                args.advance_every or search,
                # self-play's searches run their whole budgets (none counts reused visits)
                cheapest_move=search if cap is None else cap.fast_iterations + 1,
                stored_move=search,
                empties=args.solve_empties,
                start_empties=start_empties,
                stop_empties=args.solve_stop_empties,
                past_labels=args.solve_past_labels,
            ),
            stop_depths=args.solve_stop_empties,
            balance_parity=args.solve_balance_parity,
            past_labels=args.solve_past_labels,
        )

    if args.s8r12_starts > 0:
        env_init_fn = make_ggs_init_fn(
            12, args.s8r12_starts, args.standard_starts, openings
        )
    else:
        assert openings is not None
        env_init_fn = make_xot_init_fn(openings, args.standard_starts)

    ckpt_dir = args.ckpt_dir or tempfile.mkdtemp(prefix="turbozero-othello-")
    return Trainer(
        batch_size=args.envs,
        train_batch_size=args.train_batch,
        collection_cycles_per_epoch=args.selfplay_cycles,
        train_steps_per_epoch=args.train_steps,
        nn=network,
        nn_state=network_state,
        loss_fn=partial(
            az_default_loss_fn,
            value_weight=args.value_weight,
            score_weight=args.score_weight,
            tail_weight=args.tail_weight,
        ),
        optimizer=make_optimizer(
            args.lr,
            args.weight_decay,
            sgd=args.optimizer == "sgd",
            momentum=args.momentum,
            decoupled=args.decoupled_decay,
            head_weight_decay=args.head_weight_decay,
            norm_weight_decay=args.norm_weight_decay,
        ),
        evaluator=evaluator,
        # stores `capacity` positions for each of the `batch_size` environments
        memory_buffer=EpisodeReplayBuffer(
            capacity=args.buffer, window=args.buffer_window
        ),
        max_episode_steps=80,
        env_step_fn=step_fn,
        # self-play starts from XOT openings (xot.py) or on-the-fly GGS s8r12 starts (ggs_jax.py)
        env_init_fn=env_init_fn,
        state_to_nn_input_fn=state_to_nn_input,
        grad_accum_steps=args.grad_accum,
        grad_clip=args.grad_clip or None,
        average_epochs=args.average_epochs,
        average_norm_batches=args.average_norm_batches,
        long_average_epochs=args.long_average_epochs,
        average_probe_validator=next(
            (v for v in validators if isinstance(v, ScoredPositionsValidator)), None
        ),
        average_probe_every=args.noise_probe_every,
        revive_dead_every=args.revive_dead_every,
        holdout_envs=args.holdout_envs,
        holdout_positions=args.holdout_positions if args.holdout_envs else 0,
        validators=validators,
        validate_every=max(args.validate_every, 1),
        exploration=(
            Exploration(temperature=args.move_temperature)
            if args.move_temperature is not None
            else Exploration(
                value_gap_temperature=args.value_gap_temperature,
                num_sampling_moves=args.sampling_moves,
            )
            if args.value_gap_temperature is not None
            else Exploration(
                num_sampling_moves=20
                if args.sampling_moves is None
                else args.sampling_moves
            )
        ),
        endgame_solve=endgame_solve,
        # a score head trains on the games' final margins
        score_targets=getattr(network, "score_bins", None) is not None,
        score_thresholds=SCORE_THRESHOLDS,
        # how often self-play games are drawn
        episode_metrics_fn=episode_metrics,
        data_positions=args.data_positions,
        position_groups=make_position_groups(),
        # training maps each sample through one of the board's 8 symmetries, at random
        data_transform_fns=SYMMETRY_TRANSFORM_FNS,
        advance_every=args.advance_every,
        monitor=monitor,
        ckpt_dir=ckpt_dir,
        save_weights_every=args.save_weights_every,
        save_raw_every=args.save_raw_every,
        save_state_every=args.save_state_every,
        save_state_at=args.save_state_at,
        # every argument but how the run starts (a fork or branch records its parent) and
        # where compiled programs are kept
        extra_config={
            "args": record_args(
                args,
                skip=(
                    "resume",
                    "init_from",
                    "init_without_buffers",
                    "branch_from",
                    "notes",
                    "compile_cache",
                ),
            )
        },
    )


def main():
    parser = make_parser()
    args = parser.parse_args()
    use_compile_cache(args.compile_cache)
    check_args(parser, args)
    network, network_state = make_network(
        args.net,
        seed=args.seed,
        inference_dtype=args.inference_dtype,
        train_dtype=args.train_dtype,
        remat=args.remat,
    )
    if args.search_value == "margin" and getattr(network, "score_bins", None) is None:
        parser.error(
            "--search-value margin requires a network with score_head=margin in --net"
        )
    if args.value_weight == 0 and getattr(network, "score_bins", None) is None:
        parser.error(
            "--value-weight 0 requires a network with score_head=margin in --net"
        )
    if args.tail_weight != 1.0 and getattr(network, "score_bins", None) is None:
        parser.error("--tail-weight requires a network with score_head=margin in --net")
    if args.openings_file is not None:
        parser.error(
            "--openings-file is supported only by the distributed learner (modal_learner.py)"
        )
    if args.micro_solve_empties > 0:
        parser.error(
            "--micro-solve-empties is supported only by the distributed learner (modal_learner.py)"
        )
    if getattr(network, "value_head", None) == "none" and args.value_weight > 0:
        parser.error("value_head=none has no value head; pass --value-weight 0")
    evaluator = make_evaluator(args, network)

    # the average's raw moves and values against an engine's, on the engine-labelled set, in
    # float32: in bfloat16 a checkpoint's value MSE is off by up to 0.006, more than ten epochs
    # of a slow run's progress
    engine_set = load_engine_set(parser, args)
    validators: list[Validator] = []
    if engine_set is not None:
        val_net = make_network(args.net, inference_dtype="float32")[0]
        validators.append(
            ScoredPositionsValidator(
                engine_set.scored_positions(),
                val_net,
                name="engine",
                config={
                    "path": str(args.engine_set or DEFAULT_ENGINE_SET),
                    **engine_set.describe(),
                },
                prior_temperature=PLAY_PRIOR_TEMPERATURE,
                score_thresholds=SCORE_THRESHOLDS,
                child_positions=(
                    engine_set.child_positions()
                    if getattr(val_net, "score_bins", None) is not None
                    else None
                ),
                margin_buckets=MARGIN_BUCKETS,
            )
        )
    if engine_set is not None and args.headroom_every:
        validators.append(
            headroom_validator(
                engine_set, network, evaluator_settings(args, network), args
            )
        )
    trainer = make_trainer(
        args,
        network,
        network_state,
        evaluator,
        validators,
        RunDirMonitor(args.log_dir)
        if args.log_dir
        else Monitor(args.monitor, project="othello", name=args.name, notes=args.notes)
        if args.monitor
        else None,
    )
    initial_state = None
    if args.resume:
        initial_state = trainer.resume()
    elif args.branch_from is not None:
        try:
            initial_state = trainer.branch(args.branch_from)
        except ValueError as e:
            parser.error(f"--branch-from: {e}")
    trainer.train_loop(
        seed=args.seed,
        num_epochs=args.epochs,
        initial_state=initial_state,
        fork_from=args.init_from,
        fork_replay_buffer=not args.init_without_buffers,
    )


if __name__ == "__main__":
    main()
