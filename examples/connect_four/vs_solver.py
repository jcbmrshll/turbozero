"""Plays a checkpoint from `train.py` against the solver at a series of levels.

    examples/connect_four/setup_solver.sh     # once: builds the solver
    uv run examples/connect_four/vs_solver.py CHECKPOINT --levels 0 2 4 8 42 --sims 256

At level L the solver looks L moves ahead, as a minimax search without an evaluation would, and
otherwise plays at random (`solver.choose_move`): level 0 is a random player, and level 42
sees every game to its end, playing perfectly. Games start from the openings of `openings.py`,
each played twice with the colors swapped, so that a deterministic player gets varied games, and
the same `--seed` always draws the same openings. Our agent runs `--sims` MCTS iterations a move
at temperature 0, keeping its search tree between moves, without the root noise used in
self-play, its network computing in `--dtype` (bfloat16, as in self-play, unless told otherwise).

Each opening's two games have a known result under perfect play: one side's win and the other's
loss, or two draws. So a perfect player scores exactly 0.5 against level 42, whatever the openings,
and anything less is the games our agent let slip.

All the games of a level move in step: the solver moves in all of them, then our agent's moves
are searched together on the accelerator. The solver's processes run on the cores this process may
use (e.g. with `taskset`).

Under armada ($ARM_RUN_DIR), each level's result is a row of the run's metrics
(core/monitoring/armlog.py), `solver_level{L}_sims{S}` (the score, and `_se`, `_win`, `_draw` and
`_loss`), at the checkpoint's epoch when it's named after one (as train.py's N.eqx), else 0.
"""

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from game import (
    DEFAULT_NET,
    env,
    load_checkpoint,
    make_test_evaluator,
    metadata,
    state_to_nn_input,
    step_fn,
)
from openings import OPENINGS_PATH, load_openings
from solver import PERFECT_LEVEL, Solver, choose_move, sequence, wins_now

from core.evaluators.evaluation_fns import make_nn_eval_fn
from core.evaluators.mcts.mcts import MCTS
from core.monitoring import armlog


def select(which, on_true, on_false):
    """Game by game, `on_true` where `which` is set, else `on_false`."""
    which = jnp.asarray(which)
    return jax.tree.map(
        lambda t, f: jnp.where(which.reshape((-1,) + (1,) * (t.ndim - 1)), t, f),
        on_true,
        on_false,
    )


def play_games(
    solver,
    level,
    openings,
    we_first,
    search,
    advance,
    evaluator,
    keys,
    rngs,
) -> tuple[np.ndarray, list[str]]:
    """Plays one game per row of `openings` against the solver at `level`, with our agent moving
    first in the games marked `we_first`. Each game has
    its own key, of `keys`, and generator, of `rngs`, so that its moves don't depend on the other
    games.

    Returns:
        our result in each game (+1 win, 0 draw, -1 loss), and each game's moves as the solver
        writes positions
    """
    num_games = len(openings)
    states = jax.vmap(env.init)(keys)
    trees = jax.vmap(lambda s: evaluator.init(template_embedding=s))(states)
    # pgx picks which player id moves first at random
    first_id = np.asarray(states.current_player)
    our_id = np.where(we_first, first_id, 1 - first_id)

    positions = [""] * num_games
    # play the openings
    for ply in range(openings.shape[1]):
        moves = openings[:, ply]
        assert np.asarray(states.legal_action_mask)[np.arange(num_games), moves].all()
        trees, states = advance(trees, states, jnp.asarray(moves))
        positions = [p + sequence([m]) for p, m in zip(positions, moves)]

    # the games step in turn: wherever it's the solver's move, the solver moves, and only once it
    # has moved in every game is our agent's move searched, in all of them at once
    while not np.asarray(states.terminated).all():
        done = np.asarray(states.terminated)
        mask = np.asarray(states.legal_action_mask)
        to_move = np.asarray(states.current_player)
        theirs = (to_move != our_id) & ~done
        moves = np.zeros(num_games, dtype=np.int32)
        if theirs.any():
            movers = theirs
            games = np.flatnonzero(theirs)
            scores = solver.analyse([positions[g] for g in games])
            for g, row in zip(games, scores):
                moves[g] = choose_move(row, len(positions[g]), level, rngs[g])
            # the solver's idea of the moves that end the game has to be the environment's
            won = [
                wins_now(int(r[moves[g]]), len(positions[g]))
                for g, r in zip(games, scores)
            ]
        else:
            # our moves, every game in one batch
            movers = ~done
            won = None
            games = np.flatnonzero(movers)
            # a key for each game and ply
            out = search(
                jax.vmap(jax.random.fold_in)(keys, states._step_count), trees, states
            )
            moves[movers] = np.asarray(out.action)[movers]
            trees = select(movers, out.eval_state, trees)
        assert mask[movers, moves[movers]].all(), "an illegal move"
        # step the games that moved; the others stay as they are
        new_trees, new_states = advance(trees, states, jnp.asarray(moves))
        trees = select(movers, new_trees, trees)
        states = select(movers, new_states, states)
        for g in games:
            positions[g] += sequence([moves[g]])
        if won is not None:
            ended = np.asarray(states.terminated)[games]
            full = np.array([len(positions[g]) == PERFECT_LEVEL for g in games])
            assert (ended == (np.array(won) | full)).all(), (
                "the solver and the environment disagree on how a game ended"
            )

    return np.asarray(states.rewards)[np.arange(num_games), our_id], positions


def score(results) -> tuple[float, float]:
    """Mean score (a draw counts half) and its standard error."""
    points = (1 + np.sign(results)) / 2
    return points.mean(), points.std() / np.sqrt(len(points))


@dataclass(frozen=True)
class LevelResult:
    """Our agent's games against the solver at one level.

    Attributes:
        level: the solver's level
        results: our result in each game: +1 win, 0 draw, -1 loss
        we_first: which games we moved first in
        seconds: how long the games took
    """

    level: int
    results: np.ndarray
    we_first: np.ndarray
    seconds: float

    def metrics(self, name: str) -> dict[str, float]:
        """The metrics it's logged as, under `name` (`SolverMatch.name`): the score, its
        standard error, and the fractions of games won, drawn and lost."""
        mean, se = score(self.results)
        return {
            name: float(mean),
            f"{name}_se": float(se),
            f"{name}_win": float((self.results > 0).mean()),
            f"{name}_draw": float((self.results == 0).mean()),
            f"{name}_loss": float((self.results < 0).mean()),
        }

    def record(self, **extra: Any) -> dict[str, Any]:
        """The result as a line of a results file: `extra` (e.g. which checkpoint played),
        then the games' score, standard error, outcomes and duration."""
        mean, se = score(self.results)
        return {
            **extra,
            "level": self.level,
            "games": len(self.results),
            "score": float(mean),
            "se": float(se),
            "win": float((self.results > 0).mean()),
            "draw": float((self.results == 0).mean()),
            "loss": float((self.results < 0).mean()),
            "seconds": round(self.seconds, 1),
        }

    def summary(self) -> str:
        """A line for the console."""
        mean, se = score(self.results)
        first = score(self.results[self.we_first])[0]
        second = score(self.results[~self.we_first])[0]
        return (
            f"level {self.level:2d}: score {mean:.3f} ± {se:.3f}  "
            f"(win {(self.results > 0).mean():.3f}, draw {(self.results == 0).mean():.3f}, "
            f"loss {(self.results < 0).mean():.3f}; moving first {first:.2f}, "
            f"second {second:.2f})  {self.seconds:.0f}s"
        )


class SolverMatch:
    """Our agent, `network` searching `sims` MCTS iterations a move, against the solver at each
    of `levels`: 2 * `openings` games a level, from openings each played with both colors. The
    openings are drawn level by level from `seed`, so every network it plays plays them all, and
    so does every match with the same levels and seed.

    The search is compiled once, for whatever parameters it's given: checkpoint after
    checkpoint play without compiling again.
    """

    def __init__(
        self,
        network,
        solver: Solver,
        levels: list[int],
        sims: int,
        openings: int,
        seed: int = 0,
        openings_path: str | Path = OPENINGS_PATH,
        search_backend: type[MCTS] = MCTS,
        **search_kwargs,
    ):
        """
        Args:
            network: the network (see game.make_network), computing in the dtype to play in
            solver: the solver
            levels: the levels to play at
            sims: our MCTS iterations a move
            openings: openings a level, each played with both colors
            seed: draws the openings, and seeds the games
            openings_path: the opening list
            search_backend: our agent's search, with its own settings in `search_kwargs`
        """
        self.solver = solver
        self.levels = list(levels)
        self.sims = sims
        self.num_openings = openings
        self.num_games = 2 * openings
        self.seed = seed
        self.evaluator = make_test_evaluator(
            make_nn_eval_fn(network, state_to_nn_input),
            sims,
            noise=False,
            search=search_backend,
            **search_kwargs,
        )
        evaluator = self.evaluator
        self.search = jax.jit(
            jax.vmap(
                lambda k, tree, state, params: evaluator.evaluate(
                    key=k,
                    eval_state=tree,
                    env_state=state,
                    root_metadata=metadata(state),
                    params=params,
                    env_step_fn=step_fn,
                ),
                in_axes=(0, 0, 0, None),
            )
        )
        self.advance = jax.jit(
            jax.vmap(
                lambda tree, state, a: (evaluator.step(tree, a), env.step(state, a))
            )
        )
        opening_list = load_openings(openings_path)
        rng = np.random.default_rng(seed)
        # game 2i plays opening i with us first, game 2i+1 with us second
        self.openings = {
            level: np.repeat(
                opening_list[
                    rng.choice(len(opening_list), size=openings, replace=False)
                ],
                2,
                axis=0,
            )
            for level in self.levels
        }

    def name(self, level: int) -> str:
        """What a level's result is logged as: `solver_level42_sims256` and so on."""
        return f"{self.solver.name}_level{level}_sims{self.sims}"

    def play(self, params: Any, level: int) -> LevelResult:
        """Plays the games at `level`, our agent's network with `params` (as
        `make_nn_eval_fn` takes them)."""
        start = time.perf_counter()
        we_first = np.arange(self.num_games) % 2 == 0
        keys = jax.random.split(
            jax.random.PRNGKey(self.seed * 100_000 + level * 1000), self.num_games
        )
        rngs = [
            np.random.default_rng([self.seed, level, g]) for g in range(self.num_games)
        ]

        def search(k, trees, states):
            return self.search(k, trees, states, params)

        results, _ = play_games(
            self.solver,
            level,
            self.openings[level],
            we_first,
            search,
            self.advance,
            self.evaluator,
            keys,
            rngs,
        )
        return LevelResult(level, results, we_first, time.perf_counter() - start)

    def describe(self) -> dict[str, Any]:
        """The match's settings, for a run's configuration."""
        return {
            "engine": self.solver.name,
            "levels": self.levels,
            "sims": self.sims,
            "openings": self.num_openings,
            "seed": self.seed,
        }


def main():
    parser = argparse.ArgumentParser(
        description="Plays a train.py checkpoint against the Connect Four solver at fixed levels."
    )
    parser.add_argument("checkpoint", help="a checkpoint saved by train.py")
    parser.add_argument(
        "--net",
        default=DEFAULT_NET,
        help="the checkpoint's network, as train.py's --net names it",
    )
    parser.add_argument(
        "--dtype",
        default="bfloat16",
        help="dtype the network computes in (self-play computes in bfloat16 too, see "
        "train.py's --inference-dtype)",
    )
    parser.add_argument(
        "--levels",
        type=int,
        nargs="+",
        default=[0, 2, 4, 6, 8, PERFECT_LEVEL],
        help=f"the solver's levels: moves it looks ahead, 0 for a random player, "
        f"{PERFECT_LEVEL} for a perfect one",
    )
    parser.add_argument(
        "--sims", type=int, default=256, help="our MCTS iterations a move"
    )
    parser.add_argument(
        "--openings",
        type=int,
        default=256,
        help="openings per level, each played with both colors",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="solver processes (default: one a core this process may use, up to 8)",
    )
    parser.add_argument(
        "--solver-dir", type=Path, default=None, help="where the solver is installed"
    )
    parser.add_argument(
        "--openings-path", default=OPENINGS_PATH, help="the opening list"
    )
    parser.add_argument(
        "--results",
        type=Path,
        default=None,
        help="also append each level's result to this file, as a line of JSON",
    )
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    stem = Path(args.checkpoint).stem
    epoch = int(stem) if stem.isdigit() else 0

    network, params = load_checkpoint(args.checkpoint, args.net, args.dtype)
    try:
        solver = Solver(args.solver_dir, args.workers)
    except ValueError as e:
        parser.error(str(e))
    match = SolverMatch(
        network,
        solver,
        args.levels,
        args.sims,
        args.openings,
        seed=args.seed,
        openings_path=args.openings_path,
    )
    armlog.config({"args": vars(args), "match": match.describe()})
    print(
        f"{args.checkpoint}: {args.sims} MCTS iterations a move in {args.dtype}, against the "
        f"solver at levels {args.levels}; {args.openings} openings x both colors per level",
        flush=True,
    )
    for level in args.levels:
        armlog.status(f"level {level} of {args.levels}")
        result = match.play(params, level)
        if args.results is not None:
            with open(args.results, "a") as f:
                record = result.record(
                    checkpoint=args.checkpoint,
                    engine=solver.name,
                    sims=args.sims,
                    dtype=args.dtype,
                )
                f.write(json.dumps(record) + "\n")
        armlog.log(epoch, **result.metrics(match.name(level)))
        print(f"  solver {result.summary()}", flush=True)
    solver.close()


if __name__ == "__main__":
    main()
