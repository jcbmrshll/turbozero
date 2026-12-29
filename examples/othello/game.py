"""Othello pieces shared by the scripts in this directory: the environment and how
turbozero talks to it, board symmetries, the network and optimizer, evaluators for
test games, square names, and loading checkpoints."""

from dataclasses import replace
from typing import cast

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax
from gated_scan import DIRECTIONS, scan_mixer
from othello_env import Othello
from patterns import pattern_branch, pattern_mixer, pattern_stem

from core.evaluators.alphazero import AlphaZero
from core.evaluators.mcts.action_selection import FPU, LOSS_FPU, PUCTSelector
from core.evaluators.mcts.mcts import MCTS
from core.memory.replay_memory import BaseExperience
from core.networks.spec import make_network as build_network
from core.networks.spec import network_config
from core.training.train import adamw_by_role, sgdw, weight_decay_mask
from core.types import StepMetadata

# vectorized environments pair well with batched AlphaZero; pgx has many more:
# https://sotets.uk/pgx/othello/ (its Othello, with a move that runs in fewer GPU kernels, see
# othello_env.py)
env = Othello()

# actions 0-63 are the squares, row by row from a1 to h8 (a-h are columns, 1-8 rows);
# action 64 is a pass, legal only when there is no other move
PASS = 64


# turbozero interfaces with an environment through a step fn (state, action) and an
# init fn (key), each returning the new state along with the StepMetadata it needs:
# rewards for each player, a mask of legal actions, whether the episode has
# terminated, the id of the player to move, and the step number
def step_fn(state, action):
    state = env.step(state, action)
    return state, metadata(state)


def init_fn(key):
    state = env.init(key)
    return state, metadata(state)


def metadata(state) -> StepMetadata:
    return StepMetadata(
        rewards=state.rewards,
        action_mask=state.legal_action_mask,
        terminated=state.terminated,
        cur_player_id=state.current_player,
        step=state._step_count,
        scores=scores(state),
    )


def scores(state) -> jax.Array:
    """(2) each player's disc margin, the empty squares going to the one ahead (as the endgame
    solvers score a game): the final scores, once the game has ended."""
    discs = jnp.sum(state.observation, axis=(0, 1), dtype=jnp.int32)
    lead = discs[0] - discs[1]
    margin = lead + jnp.sign(lead) * (64 - discs.sum())
    mover = jnp.arange(2) == state.current_player
    return jnp.where(mover, margin, -margin).astype(jnp.float32)


def state_to_nn_input(state):
    """Converts an environment state to the network's input. pgx provides this as
    `state.observation`: the player to move's discs, then the opponent's."""
    return state.observation


def square(action: int) -> str:
    """The name of an action's square, e.g. 19 -> "d3", or "pass"."""
    return "pass" if action == PASS else "abcdefgh"[action % 8] + str(action // 8 + 1)


def action(name: str) -> int:
    """The action for a square's name, e.g. "d3" (or "D3") -> 19; "pass" (or "ps", "pa") -> 64."""
    name = name.strip().lower()
    if name in ("pass", "ps", "pa"):
        return PASS
    return (int(name[1]) - 1) * 8 + "abcdefgh".index(name[0])


def episode_metrics(rewards):
    """What train.py tracks about each finished self-play game (the Trainer's
    `episode_metrics_fn`): whether it was a draw, logged as its fraction `episode_draw`."""
    return {"draw": (rewards == 0).all()}


def position_states(observations: np.ndarray, legal: np.ndarray):
    """Environment states of positions given as the network's input, (n, 8, 8, 2) bool (the
    player to move's discs, then the opponent's), with their legal actions (n, 65), e.g. an
    engine-labelled set's, to search from. The move history isn't known: the step count is the
    discs played (60 - empties), passes aside, and the last move isn't a pass."""
    observations = np.asarray(observations, dtype=bool)
    n = len(observations)
    flat = observations.reshape(n, 64, 2)
    states = jax.vmap(env.init)(jax.random.split(jax.random.PRNGKey(0), n))
    board = flat[..., 0].astype(np.int32) - flat[..., 1].astype(np.int32)
    return states.replace(  # type: ignore[attr-defined]
        current_player=jnp.zeros(n, jnp.int32),
        observation=jnp.asarray(observations),
        legal_action_mask=jnp.asarray(legal, dtype=bool),
        _step_count=jnp.asarray(flat.any(-1).sum(-1) - 4, dtype=jnp.int32),
        _x=states._x._replace(  # type: ignore[attr-defined]
            turn=jnp.zeros(n, jnp.int32),
            board=jnp.asarray(board),
            passed=jnp.zeros(n, bool),
        ),
    )


# the groups of stored positions the training loop's self-play data metrics also report on
# (see `Trainer`'s `position_groups`), by empty squares: an XOT opening has 52 (a standard
# start 60), the exact solver labels positions with 20 or fewer; and by the parity of the empty
# squares, which is all the network sees of the side to move: even is Black's and odd White's,
# swapped after an odd number of passes (so "black" and "white" mislabel only positions after a
# pass, nearly all in the endgame)
DATA_PHASES = {
    "opening": (40, 60),
    "midgame": (30, 39),
    "late": (21, 29),
    "endgame": (0, 20),
}


def empties(experience: BaseExperience) -> jax.Array:
    """A stored position's empty squares."""
    return 64 - experience.observation_nn.astype(jnp.int32).sum()


def make_position_groups() -> dict:
    """Othello's `position_groups`: `DATA_PHASES`, then "black" and "white", the positions with
    an even and an odd number of empty squares: the side to move unless the game has had an odd
    number of passes."""

    def phase(low: int, high: int):
        return lambda e: (empties(e) >= low) & (empties(e) <= high)

    return {
        **{name: phase(low, high) for name, (low, high) in DATA_PHASES.items()},
        "black": lambda e: empties(e) % 2 == 0,
        "white": lambda e: empties(e) % 2 == 1,
    }


def symmetry_actions(quarter_turns: int, transpose: bool) -> np.ndarray:
    """(65,) the action each action of a symmetry's image comes from: under an optional
    transpose, then `quarter_turns` quarter turns, image[..., a] = original[..., result[a]]
    for a 65-action array, and for a board's 64 squares too. Pass maps to itself."""
    # idxs[r, c] is the square that ends up at (r, c)
    idxs = np.arange(64).reshape(8, 8)
    if transpose:
        idxs = idxs.T
    idxs = np.rot90(idxs, quarter_turns, axes=(0, 1))
    return np.append(idxs.flatten(), PASS)


def make_symmetry_transform_fn(quarter_turns: int, transpose: bool):
    """A DataTransformFn that maps a training sample through one of the board's symmetries
    (an optional transpose, then `quarter_turns` quarter turns). Othello's rules don't
    change under any of the board's 8 symmetries, so training draws one at random for each
    sample it takes from the replay buffer. The policy mask and weights are mapped to match
    the observation's board planes: only the first 64 actions are board squares, the 65th
    (pass) stays where it is."""
    action_ids = symmetry_actions(quarter_turns, transpose)

    def transform_fn(experience: BaseExperience) -> BaseExperience:
        obs = experience.observation_nn
        if transpose:
            obs = jnp.swapaxes(obs, -3, -2)
        return replace(
            experience,
            observation_nn=jnp.rot90(obs, quarter_turns, axes=(-3, -2)),
            policy_mask=experience.policy_mask[..., action_ids],
            policy_weights=experience.policy_weights[..., action_ids],
        )

    return transform_fn


# every symmetry but the identity, which training draws from along with it
SYMMETRY_TRANSFORM_FNS = [
    make_symmetry_transform_fn(quarter_turns, transpose)
    for transpose in (False, True)
    for quarter_turns in range(4)
    if quarter_turns or transpose
]


# AdamW's decay of a weight each step is learning rate * WEIGHT_DECAY * weight. An L2 penalty
# of 1e-4 in the loss, which training used before, came to about this under Adam on the
# convolutions (from 0.3 to 0.8, Adam's normalization making it uneven between weights)
WEIGHT_DECAY = 0.5
# SGD's L2 weight decay, added to the gradient as w times this: AlphaZero's penalty 1e-4 |w|^2
# would be 2e-4, KataGo's 3e-5 6e-5
SGD_WEIGHT_DECAY = 1e-4

# steps down the tree an MCTS traversal takes between checks for its leaf (see
# MCTS.traversal_steps): the fastest on GPU of 1, 2, 4, 8 and 16, with 1024 games of 64 to 256
# sims (1.2x to 1.25x faster self-play than 1; 16 was slower again)
TRAVERSAL_STEPS = 8

# the deepest an MCTS tree's node can be below its root (see MCTS.max_depth): a game has at most
# 60 moves and 62 passes (each but the last two followed by a move), so at most 122 plies from
# any position. Backpropagation works over paths this long rather than the tree's size: 5% faster
# self-play with 2x32 at 512 nodes, 1% with scan 9x64
MAX_DEPTH = 128

# the softmax temperature of the prior in every search that plays to win (test games,
# evaluation, contests; see MCTS.prior_temperature), not self-play's, which trains at 1. On a
# 4x64 against Edax, 2 beat 1 by about 57-101 Elo at 128 visits and 43 at 9,700, and was the
# best of 1-4 at both. Also eval_players' default
PLAY_PRIOR_TEMPERATURE = 2.0

# the network every script here defaults to: the 12x128 score-only gated-scan ConvNeXt
# with explicit base-3 board-pattern lookup tables in the stem (p32_lut), plain ReLU
# ConvNeXt MLPs (expand=2; ReLU-GLU was dropped after causing 120-sigma activation outliers,
# trunk gradient spikes, and +52-71% INT8 quantization error at 12x128), a 4-query
# attention-pooled 6-phase margin value head (value_head=none, score_head=margin), parity
# and symmetry-orbit stem biases, per-block pooling with FiLM, and normalized pooled value
# features with eps=1e-3 (scan_axis_gates=2 kept off for baseline CPU speed; see README.md)
DEFAULT_NET = (
    "resnet:12x128,pool_every=1,heads=pooled,pool_channels=16,layout=pre,"
    "block=convnext,expand=2,scan=rays,parity=true,pool_film=true,"
    "orbit_bias=true,value_pool_norm=true,value_pool_norm_eps=1e-3,"
    "value_head=none,score_head=margin,pat_stem=p32_lut,"
    "value_attn_queries=4,value_phase=6"
)

# Othello's lines: from a square, 7 squares each way along its row, its column and its two
# diagonals, the lines along which a move flips discs. With them as a depthwise filter's taps, every
# square sees its whole lines in one layer (57 taps where a 15 x 15 filter has 225). The set is
# the same under each of the board's 8 symmetries, though each filter's weights aren't tied.
RAY_TAPS = tuple(
    (k * dy, k * dx)
    for dy in (-1, 0, 1)
    for dx in (-1, 0, 1)
    for k in range(1 if dy or dx else 0, 8 if dy or dx else 1)
)

# the depthwise filters' taps a spec names, e.g. "resnet:7x64,block=convnext,dw_taps=rays" (see
# core.networks.azresnet.AZResnetConfig.dw_taps)
DW_TAPS = {"rays": RAY_TAPS}

# the final disc margins of the player to move, -64 to 64, the empty squares going to the one
# ahead: the discs and the empties add to 64, so a margin is even
MARGINS = tuple(float(m) for m in range(-64, 65, 2))

# the score heads a spec names, e.g. "resnet:7x64,value_head=wdl,score_head=margin" (see
# core.networks.azresnet.AZResnetConfig.score_bins): the final disc margin's
SCORE_HEADS = {"margin": MARGINS}

# the k of the margin head's P(margin >= k) calibration metrics (see
# core.training.calibration.score_cdf_calibration): at 2 its probability of a win, at 0 of a win
# or a draw, and a few disc windows either side
SCORE_THRESHOLDS = (-8.0, 0.0, 2.0, 8.0, 16.0)


def network_options(net: str) -> tuple[str, dict]:
    """`net` without its Othello settings, and those settings as configuration options: the
    depthwise filters' taps by name, dw_taps=rays (see DW_TAPS), and the gated scan along the rays
    in their place, scan=rays, with scan_length=STEPS (7), scan_gates=CHANNELS (8), and
    scan_axis_gates=1|2 (see `gated_scan.GatedScan`); explicit board pattern options
    (`pat_stem`, `pat_branch`, `pat_mixer`, see `patterns.py`); and a score head by name,
    score_head=margin (see SCORE_HEADS)."""
    kept, options, scan = [], {}, {}
    pat_stem_kind: str | None = None
    pat_stem_opts: dict[str, int] = {}
    pat_branch_kind: str | None = None
    pat_branch_opts: dict[str, int] = {}
    pat_mixer_kind: str | None = None
    pat_mixer_opts: dict[str, int] = {}
    for setting in net.split(","):
        name, _, value = setting.partition("=")
        if name == "score_head":
            if value not in SCORE_HEADS:
                raise ValueError(
                    f"score_head is one of {', '.join(SCORE_HEADS)}, not {value!r}"
                )
            options["score_bins"] = SCORE_HEADS[value]
        elif name == "dw_taps":
            if value not in DW_TAPS:
                raise ValueError(
                    f"dw_taps is one of {', '.join(DW_TAPS)}, not {value!r}"
                )
            options["dw_taps"] = DW_TAPS[value]
        elif name == "scan":
            if value != "rays":
                raise ValueError(f"scan is rays, not {value!r}")
            scan["steps"] = DIRECTIONS
        elif name in ("scan_length", "scan_gates"):
            scan[name.removeprefix("scan_")] = int(value)
        elif name == "scan_axis_gates":
            if value not in ("1", "2"):
                raise ValueError(f"scan_axis_gates is 1 or 2, not {value!r}")
            scan["axis_gates"] = int(value)
        elif name == "pat_stem":
            pat_stem_kind = value
        elif name == "pat_dim":
            pat_stem_opts["dim"] = int(value)
        elif name == "pat_slot_dim":
            pat_stem_opts["slot_dim"] = int(value)
        elif name == "pat_branch":
            pat_branch_kind = value
        elif name == "pat_branch_dim":
            pat_branch_opts["out_dim"] = int(value)
        elif name == "pat_mixer":
            pat_mixer_kind = value
        elif name == "pat_gates":
            pat_mixer_opts["gates"] = int(value)
        else:
            kept.append(setting)
    if scan and pat_mixer_kind is not None:
        raise ValueError("scan and pat_mixer both set the block mixer: pick one")
    if scan:
        if "steps" not in scan:
            raise ValueError(
                "scan_length, scan_gates and scan_axis_gates are scan=rays's options"
            )
        options["mixer"] = scan_mixer(**scan)
    if pat_mixer_kind is not None:
        options["mixer"] = pattern_mixer(pat_mixer_kind, **pat_mixer_opts)
    elif pat_mixer_opts:
        raise ValueError("pat_gates is pat_mixer's option")
    if pat_stem_kind is not None:
        stem_kwargs: dict[str, int] = {}
        if "dim" in pat_stem_opts:
            if pat_stem_kind.endswith("_lut"):
                stem_kwargs["embed_dim"] = pat_stem_opts["dim"]
            else:
                stem_kwargs["hidden_dim"] = pat_stem_opts["dim"]
        if "slot_dim" in pat_stem_opts:
            stem_kwargs["slot_dim"] = pat_stem_opts["slot_dim"]
        options["stem_extra"] = pattern_stem(pat_stem_kind, **stem_kwargs)
    elif pat_stem_opts:
        raise ValueError("pat_dim and pat_slot_dim are pat_stem's options")
    if pat_branch_kind is not None:
        options["global_branch"] = pattern_branch(pat_branch_kind, **pat_branch_opts)
    elif pat_branch_opts:
        raise ValueError("pat_branch_dim is pat_branch's option")
    return ",".join(kept), options


def make_network(
    net: str = DEFAULT_NET,
    seed: int = 0,
    inference_dtype: str = "float32",
    train_dtype: str = "float32",
    remat: bool = False,
):
    """The network a spec names (see core.networks.spec.network_config), e.g.
    DEFAULT_NET, or "resnet:10x128", the residual network from the AlphaZero paper with
    10 blocks of 128 channels; any equinox module works (see core.networks.utils.apply_nn).
    It's created along with its state (BatchNorm's, if it has any): returns (network,
    state). It computes in `inference_dtype` when it isn't training, e.g. in self-play,
    and in `train_dtype` in training (mixed precision, see AZResnetConfig). With `remat`,
    training computes each block's activations again in the backward pass instead of
    keeping them. Othello's own settings in the spec are `network_options`'."""
    net, options = network_options(net)
    config = network_config(
        net,
        env.num_actions,
        **options,
        inference_dtype=inference_dtype,
        train_dtype=train_dtype,
        remat=remat,
    )
    # pgx types observation_shape as Tuple[int, ...]; for board games it's (height, width, channels)
    shape = cast(tuple[int, int, int], env.observation_shape)
    return build_network(config, shape, jax.random.PRNGKey(seed))


def make_optimizer(
    lr: optax.ScalarOrSchedule = 1e-3,
    weight_decay: float = WEIGHT_DECAY,
    sgd: bool = False,
    momentum: float = 0.9,
    decoupled: bool = False,
    head_weight_decay: float | None = None,
    norm_weight_decay: float = 0.0,
) -> optax.GradientTransformation:
    """AdamW at learning rate `lr`, or with `sgd` SGD with `momentum` (see
    `core.training.train.sgdw`: its weight decay L2 or, with `decoupled`, AdamW's kind), with
    `weight_decay` on the network's weights, not its biases or BatchNorm scales and offsets (see
    `weight_decay_mask`). `lr` may be a schedule (distill.py's cosine); training's is constant.

    AdamW's decay may differ by the weights' role (see `core.training.train.adamw_by_role`):
    `head_weight_decay` on the weights no normalization follows (the heads, global pooling),
    by default `weight_decay`, and `norm_weight_decay` on the normalizations' scales. Its state
    is plain AdamW's whatever they are, so a saved state of either loads into the other.

    Its hyperparameters are injected, so the trainer records them, and a run branched or forked
    from a saved state trains at this optimizer's learning rate and weight decay rather than the
    state's (see `core.training.train.with_hyperparams`)."""
    if sgd:
        if head_weight_decay is not None or norm_weight_decay:
            raise ValueError("weight decay by role is AdamW's")
        return optax.inject_hyperparams(sgdw, static_args=("mask", "decoupled"))(
            learning_rate=lr,
            momentum=momentum,
            weight_decay=weight_decay,
            decoupled=decoupled,
            mask=weight_decay_mask,
        )
    return optax.inject_hyperparams(
        adamw_by_role, static_args=("head_weight_decay", "norm_weight_decay")
    )(
        learning_rate=lr,
        weight_decay=weight_decay,
        head_weight_decay=head_weight_decay,
        norm_weight_decay=norm_weight_decay,
    )


def load_checkpoint(path: str, net: str, inference_dtype: str = "float32"):
    """Loads the network saved in a training checkpoint (see `train.py`). `net` must name
    the network it was trained with, the run's --net.

    Raises:
        ValueError: if the checkpoint doesn't hold a `net` network

    Returns:
        (network, (params, network state)): the network, and the parameters and state
        to evaluate it with, as `core.evaluators.evaluation_fns.make_nn_eval_fn` takes them
    """
    network, network_state = make_network(net, inference_dtype=inference_dtype)
    params = eqx.filter(network, eqx.is_inexact_array)
    # a checkpoint is the network's parameters and state (see Trainer.save_weights); older
    # ones are a whole TrainState, which starts with the same arrays
    with open(path, "rb") as f:
        try:
            params, network_state = eqx.tree_deserialise_leaves(
                f, (params, network_state)
            )
        # a mismatch fails wherever the layouts first differ, as a shape error or worse
        except Exception as e:
            raise ValueError(
                f"{path} doesn't hold a {net} network: pass the --net its run trained "
                f"with (before {DEFAULT_NET} became the default, runs trained "
                "resnet:6x128,pool_every=2,heads=pooled,parity=true, and before that "
                "resnet:6x128)"
            ) from e
    return network, (params, network_state)


def make_test_evaluator(
    eval_fn,
    num_iterations: int = 64,
    noise: bool = True,
    tree_factor: int = 2,
    prior_temperature: float = PLAY_PRIOR_TEMPERATURE,
    c_init: float = 1.25,
    fpu: FPU = LOSS_FPU,
    root_fpu: FPU | None = None,
) -> MCTS:
    """Evaluator used in test games: temperature 0 to always play the most-visited
    action. Opponents share these settings, so that only the quality of their
    policy/value estimates and their search budget differ.

    With `noise`, AlphaZero's Dirichlet noise is mixed into the root policy, so that
    two deterministic players don't replay the same game; turn it off to measure an
    evaluator at full strength when the games get their variety elsewhere (e.g. from
    XOT openings, see `xot.py`). `prior_temperature` flattens (above 1) or sharpens the
    search's prior (see `MCTS`); play's is flatter than self-play's (`PLAY_PRIOR_TEMPERATURE`).
    `c_init` is PUCT's exploration constant, `fpu` and `root_fpu` its first-play urgency (see
    `PUCTSelector`)."""
    return AlphaZero(MCTS)(
        eval_fn=eval_fn,
        num_iterations=num_iterations,
        # the tree is kept between moves: room for the subtree a search reuses, and its own
        # iterations on top (as self-play's, see train.py's --tree-factor)
        max_nodes=tree_factor * num_iterations,
        branching_factor=env.num_actions,
        action_selector=PUCTSelector(c_init=c_init, fpu=fpu, root_fpu=root_fpu),
        temperature=0.0,
        dirichlet_epsilon=0.25 if noise else 0.0,
        traversal_steps=TRAVERSAL_STEPS,
        prior_temperature=prior_temperature,
        max_depth=MAX_DEPTH,
    )
