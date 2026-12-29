"""The games of an evaluation match (`evaluate.py`), wherever they're played: each written as a
`core.evals.store.GameRecord` as it ends.

A match is two players (`eval_players.PlayerSpec`), at least one a network, and its games' setup:
`openings` XOT openings drawn by `seed` from `starts` (by default those no engine-labelled set
takes positions from whose starts are valued even), each played with both colors; with `solve_at`,
each game stopped at its first position with that many empties or fewer and solved for the
result, the same for both players (for a win, a draw or a loss, or with `solve_exact` the margin).
Start `i`'s games are numbers 2i, a black, and 2i + 1.

Games are played in batches on the GPU (`play_batched`): many games moving in step, only the side
to move searching, against an engine at a level (a process a game) or another network. Each
network has its own parameters, search trees and random keys; no cache or state passes between
the two. Moves aren't timed alone: a batch's timing is the match's. A game to be solved is played
out and cut where it would have stopped, which at fixed budgets is the same game.
"""

import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from engines import ENGINES, Board, ExactSolver, GTPEngine, available_cpus
from eval_players import CACHE_DIR, PlayerSpec
from game import (
    PASS,
    env,
    load_checkpoint,
    make_test_evaluator,
    metadata,
    state_to_nn_input,
    step_fn,
)
from ggs import disc_result
from xot import XOT_PATH, balanced_openings, held_out_openings, load_xot

from core.evals import hardware
from core.evals.store import GameRecord, digest
from core.evaluators.evaluation_fns import make_nn_eval_fn

# (the mover's discs, the opponent's) -> the final margin for the mover
Solve = Callable[[int, int], int]
# XOT starts: `xot` draws from every opening, `xot-heldout` from those no engine-labelled set
# takes positions from (see xot.SET_OPENINGS_PATH), `xot-balanced` (the default) from those of
# them whose starts are valued even (see xot.VALUES_PATH): on today's games a start valued even
# split six nets' results 3x as often as one valued 3+ discs from it
XOT_STARTS = ("xot", "xot-heldout", "xot-balanced")


@dataclass(frozen=True)
class Opening:
    """Where a pair of games starts: an XOT opening's index, and its moves."""

    index: int
    moves: tuple[int, ...]


@dataclass
class Game:
    """How a game went.

    Attributes:
        moves: every move, the opening's first, as squares (bit 0 is a1); passes aren't moves
        margin: black's discs less white's at the end, or the solved margin
        result: black's result: the same, with the empty squares the winner's
        solved_at: the empties of the position solved for the result, if the game was stopped
    """

    moves: list[int] = field(default_factory=list)
    margin: int = 0
    result: int = 0
    solved_at: int | None = None


@dataclass(frozen=True)
class MatchSpec:
    """A match: its players and its games' setup (see the module's docstring). `tag` sets apart
    matches otherwise the same, to play them again rather than continue them."""

    a: PlayerSpec
    b: PlayerSpec
    openings: int
    starts: str = "xot-balanced"
    seed: int = 0
    solve_at: int | None = None
    solve_exact: bool = False
    tag: str = ""

    def __post_init__(self) -> None:
        players = (self.a, self.b)
        dtypes = {
            p.config["search"]["dtype"] for p in players if p.config["kind"] == "net"
        }
        if not dtypes:
            raise ValueError("a match needs a network")
        if len(dtypes) > 1:
            raise ValueError("a match's networks compute in one dtype")
        for p in players:
            if p.config["kind"] == "engine" and p.config["threads"] != 1:
                raise ValueError(f"{p.label}: an engine plays a game a thread")
        if self.starts not in XOT_STARTS:
            raise ValueError(f"unknown starts {self.starts!r}")
        if self.solve_at is not None and not 0 < self.solve_at < 60:
            raise ValueError(f"solve_at={self.solve_at}: empties, 1 to 59")

    @property
    def games(self) -> int:
        return 2 * self.openings

    def config(self) -> dict[str, Any]:
        """The match's setup, its players by id: what it is, apart from where it's played."""
        return {
            "a": self.a.id,
            "b": self.b.id,
            "openings": self.openings,
            "starts": self.starts,
            "seed": self.seed,
            "solve_at": self.solve_at,
            "solve_exact": self.solve_exact if self.solve_at is not None else None,
            "tag": self.tag,
        }

    def id(self, placement: str) -> str:
        """The match's id: the same setup played in the same place is the same match, which a
        run again continues."""
        return "m-" + digest({"config": self.config(), "placement": placement}, 12)

    def to_dict(self) -> dict[str, Any]:
        return {
            **{k: v for k, v in asdict(self).items() if k not in ("a", "b")},
            "a": asdict(self.a),
            "b": asdict(self.b),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MatchSpec":
        data = dict(data)
        a, b = (
            PlayerSpec(**{**p, "files": tuple(p["files"])})
            for p in (data.pop("a"), data.pop("b"))
        )
        return cls(a, b, **data)

    def choose_openings(self) -> list[Opening]:
        """The match's starts, drawn by its seed: the same every time."""
        rng = np.random.default_rng(self.seed)
        pool = load_xot(XOT_PATH)
        if self.starts == "xot":
            among: Any = len(pool)
        elif self.starts == "xot-balanced":
            among = balanced_openings()
        else:
            among = held_out_openings()
        picked = rng.choice(among, size=self.openings, replace=False)
        return [Opening(int(i), tuple(int(m) for m in pool[i])) for i in picked]


def numbers_of(openings: int, slice_: tuple[int, int] = (0, 1)) -> list[int]:
    """The games a job plays: start `i`'s two where `i` is `k` of every `n`, for `slice_` (k, n)."""
    k, n = slice_
    return [2 * i + side for i in range(k, openings, n) for side in (0, 1)]


def record_of(
    match_id: str,
    number: int,
    spec: MatchSpec,
    opening: Opening,
    game: Game,
    host: dict[str, Any],
) -> GameRecord:
    """A finished game, number `number`, as the store keeps it."""
    a_black = number % 2 == 0
    solved = game.solved_at is not None
    return GameRecord(
        match=match_id,
        number=number,
        black=(spec.a if a_black else spec.b).id,
        white=(spec.b if a_black else spec.a).id,
        start=f"xot:{opening.index}",
        moves=game.moves,
        opening_moves=len(opening.moves),
        move_seconds=[None] * (len(game.moves) - len(opening.moves)),
        ending="solved" if solved else "end",
        margin=game.margin,
        result=game.result,
        solved_at=game.solved_at,
        solve_exact=spec.solve_exact if solved else None,
        host=host,
        load=round(hardware.load(), 2),
        finished=time.time(),
    )


Emit = Callable[[GameRecord], None]


def endgame_solve(solve_at: int) -> ExactSolver:
    """What a match's games stopped at `solve_at` empties are scored by: Neural Reversi's exact
    solver (`engines.ExactSolver`, the fastest public one) on all the cores we may run on, for a
    position's final margin with perfect play. One process for the match: close it after.

    Its hash table is cleared before each solve, which for 1 GB costs about 20 ms, as much as a
    solve from 20 empties; up to 24 empties 64 MB solves as fast, from 28 a solve takes seconds."""
    return ExactSolver(available_cpus(), hash_mb=64 if solve_at <= 24 else 1024)


def replay(
    moves: Sequence[int],
    opening_moves: int,
    solve_at: int | None,
    solve: Solve | None,
) -> Game:
    """A game from its moves (passes left out), stopped at its first position after the opening
    with `solve_at` empties or fewer, and solved."""
    board = Board()
    game = Game()
    for ply, move in enumerate(moves):
        empties = 64 - (board.discs[0] | board.discs[1]).bit_count()
        if solve_at is not None and ply >= opening_moves and empties <= solve_at:
            assert solve is not None
            side = not board.black_to_move
            margin = solve(board.discs[side], board.discs[not side])
            game.margin = game.result = margin if board.black_to_move else -margin
            game.solved_at = empties
            return game
        board.play(move)
        game.moves.append(move)
    game.margin = board.margin()
    game.result = disc_result(board)
    return game


def select(which: np.ndarray, on_true: Any, on_false: Any) -> Any:
    """Game by game, `on_true` where `which` is set, else `on_false`."""
    chosen = jnp.asarray(which)
    return jax.tree.map(
        lambda t, f: jnp.where(chosen.reshape((-1,) + (1,) * (t.ndim - 1)), t, f),
        on_true,
        on_false,
    )


env_init = jax.jit(jax.vmap(env.init))
env_step = jax.jit(jax.vmap(env.step))


class Search:
    """A network's search at a budget, compiled for a batch of games; its parameters are an
    argument, so networks of one spec share it."""

    def __init__(self, network: Any, visits: int, settings: dict[str, Any]):
        evaluator = make_test_evaluator(
            make_nn_eval_fn(network, state_to_nn_input), visits, noise=False, **settings
        )
        self.init = jax.jit(
            jax.vmap(lambda state: evaluator.init(template_embedding=state))
        )
        self.evaluate = jax.jit(
            jax.vmap(
                lambda key, tree, state, params: evaluator.evaluate(
                    key=key,
                    eval_state=tree,
                    env_state=state,
                    root_metadata=metadata(state),
                    params=params,
                    env_step_fn=step_fn,
                ),
                in_axes=(0, 0, 0, None),
            )
        )
        self.advance = jax.jit(jax.vmap(evaluator.step))


class NetworkSide:
    """A network's side of a batch's games: its parameters, and its own tree of each game, kept
    between its moves."""

    def __init__(self, search: Search, params: Any, key: jax.Array, states: Any):
        self.search = search
        self.params = params
        self.keys = jax.random.split(key, len(states.current_player))
        self.trees = search.init(states)

    def move(self, states: Any, movers: np.ndarray) -> np.ndarray:
        keys = jax.vmap(jax.random.fold_in)(self.keys, states._step_count)
        out = self.search.evaluate(keys, self.trees, states, self.params)
        moved = self.search.advance(out.eval_state, out.action)
        self.trees = select(movers, moved, self.trees)
        return np.asarray(out.action)

    def told(self, actions: np.ndarray, movers: np.ndarray, color: str) -> None:
        """Hears the moves `color` made in the games marked `movers`."""
        moved = self.search.advance(self.trees, jnp.asarray(actions))
        self.trees = select(movers, moved, self.trees)

    def close(self, results: np.ndarray | None) -> None:
        self.trees = None


class EngineSide:
    """An engine's side of a batch, as `color`: a process a game, on the cores this process may
    use."""

    def __init__(self, start: Callable[[], GTPEngine], games: int, color: str):
        self.color = color
        self.pool = ThreadPoolExecutor(max_workers=available_cpus())
        self.processes = list(self.pool.map(lambda _: start(), range(games)))

    def move(self, states: Any, movers: np.ndarray) -> np.ndarray:
        mask = np.asarray(states.legal_action_mask)
        moves = np.full(len(movers), PASS, dtype=np.int32)
        # a side with no move passes without asking
        asking = [g for g in np.flatnonzero(movers) if not mask[g, PASS]]
        replies = self.pool.map(lambda g: self.processes[g].genmove(self.color), asking)
        for g, move in zip(asking, replies):
            moves[g] = move
        return moves

    def told(self, actions: np.ndarray, movers: np.ndarray, color: str) -> None:
        """Hears the moves `color` made in the games marked `movers`."""
        games = np.flatnonzero(movers)
        list(
            self.pool.map(
                lambda g: self.processes[g].play(color, int(actions[g])), games
            )
        )

    def close(self, results: np.ndarray | None) -> None:
        """Ends the processes, after checking black's `results` (1, 0, -1), if the games were
        played out, against each one's own board."""
        try:
            if results is not None:
                discs = list(self.pool.map(lambda e: e.discs(), self.processes))
                for game, (black, white) in enumerate(discs):
                    if np.sign(black - white) != results[game]:
                        raise RuntimeError(
                            f"game {game}: the engine disagrees on the result"
                        )
        finally:
            for process in self.processes:
                process.close()
            self.pool.shutdown()


Side = NetworkSide | EngineSide
# a side's start, from the batch's first states, its random key and its color
MakeSide = Callable[[Any, jax.Array, str], Side]


def play_games(
    make_black: MakeSide, make_white: MakeSide, openings: np.ndarray, key: jax.Array
) -> tuple[list[list[int]], dict[str, tuple[float, int]]]:
    """Plays a game per row of `openings`, each (plies) moves played first. Each game's moves
    from the start, passes among them; and by color, how long it took to choose its moves, and
    how many. Games move together, so that's throughput rather than the time of one search."""
    env_key, black_key, white_key = jax.random.split(key, 3)
    states = env_init(jax.random.split(env_key, len(openings)))
    black_id = np.asarray(states.current_player)
    sides: dict[str, Side] = {}
    moves: list[list[int]] = [[] for _ in openings]
    clocks = {"b": (0.0, 0), "w": (0.0, 0)}
    results = None

    def play(actions: np.ndarray, movers: np.ndarray) -> None:
        nonlocal states
        mask = np.asarray(states.legal_action_mask)
        if not mask[movers, actions[movers]].all():
            raise RuntimeError("an illegal move")
        states = select(movers, env_step(states, jnp.asarray(actions)), states)
        for g in np.flatnonzero(movers):
            moves[g].append(int(actions[g]))

    try:
        sides["b"] = make_black(states, black_key, "b")
        sides["w"] = make_white(states, white_key, "w")
        everyone = np.ones(len(openings), dtype=bool)
        for ply, actions in enumerate(openings.T.astype(np.int32)):
            for side in sides.values():
                side.told(actions, everyone, "bw"[ply % 2])
            play(actions, everyone)
        while not (done := np.asarray(states.terminated)).all():
            black_to_move = np.asarray(states.current_player) == black_id
            for color, other, movers in (
                ("b", "w", black_to_move & ~done),
                ("w", "b", ~black_to_move & ~done),
            ):
                if movers.any():
                    start = time.perf_counter()
                    actions = sides[color].move(states, movers)
                    seconds, count = clocks[color]
                    seconds += time.perf_counter() - start
                    clocks[color] = seconds, count + int(movers.sum())
                    play(actions, movers)
                    sides[other].told(actions, movers, color)
        rewards = np.asarray(states.rewards)
        results = np.sign(rewards[np.arange(len(openings)), black_id]).astype(int)
    finally:
        for side in sides.values():
            side.close(results)
    return moves, clocks


def side_makers(players: Sequence[PlayerSpec]) -> list[MakeSide]:
    """What starts each player's side of a batch, networks of one spec and search sharing a
    compiled search."""
    searches: dict[str, Search] = {}

    def network_side(player: PlayerSpec) -> MakeSide:
        found, settings = player.runtime["network"], dict(player.config["search"])
        path = str(CACHE_DIR / found["checkpoint"])
        network, params = load_checkpoint(path, found["net"], settings.pop("dtype"))
        visits = player.config["budget"]["visits"]
        kind = repr((found["net"], visits, sorted(settings.items())))
        if kind not in searches:
            searches[kind] = Search(network, visits, settings)
        return lambda states, key, _color: NetworkSide(
            searches[kind], params, key, states
        )

    def engine_side(player: PlayerSpec) -> MakeSide:
        engine = ENGINES[player.config["engine"]]
        root, level = (
            CACHE_DIR / player.runtime["dir"],
            player.config["budget"]["level"],
        )
        return lambda states, _key, color: EngineSide(
            lambda: engine(root, level, args=player.config["args"]),
            len(states.current_player),
            color,
        )

    return [
        network_side(p) if p.config["kind"] == "net" else engine_side(p)
        for p in players
    ]


def play_batched(
    spec: MatchSpec,
    match_id: str,
    numbers: Sequence[int],
    emit: Emit,
    record_run: Callable[[dict[str, Any], dict[str, Any]], None] = lambda _i, _h: None,
    games_at_once: int = 64,
    solve: Solve | None = None,
) -> None:
    """Plays the games `numbers` in batches of `games_at_once` starts (each start's two games:
    one batch half with a black, the other b), emitting each batch's games as it ends; games
    stopped at a depth are scored by `solve`. `record_run` gets each batch's timing and the
    host."""
    openings = spec.choose_openings()
    host = hardware.describe(with_gpu=True)
    make_a, make_b = side_makers((spec.a, spec.b))
    wanted = set(numbers)
    # a start wanted only in part is played whole, its other game dropped
    starts = [i for i in range(len(openings)) if {2 * i, 2 * i + 1} & wanted]
    for at in range(0, len(starts), games_at_once):
        chunk = starts[at : at + games_at_once]
        rows = np.array([openings[i].moves for i in chunk])
        batch_key = jax.random.PRNGKey(spec.seed + at)
        begun = time.perf_counter()
        # by whether a is black: the half's games, and its clocks
        halves = [
            play_games(black, white, rows, jax.random.fold_in(batch_key, half))
            for half, (black, white) in enumerate(((make_a, make_b), (make_b, make_a)))
        ]
        seconds = time.perf_counter() - begun
        for i, both in zip(chunk, zip(*(moves for moves, _ in halves))):
            for number, moves in zip((2 * i, 2 * i + 1), both):
                if number in wanted:
                    squares = [m for m in moves if m != PASS]
                    game = replay(squares, len(openings[i].moves), spec.solve_at, solve)
                    emit(record_of(match_id, number, spec, openings[i], game, host))
        (_, first), (_, second) = halves
        spent = {
            "a": [x + y for x, y in zip(first["b"], second["w"])],
            "b": [x + y for x, y in zip(first["w"], second["b"])],
        }
        record_run(
            {
                "batch_starts": len(chunk),
                "seconds": round(seconds, 3),
                "a_seconds": round(spent["a"][0], 3),
                "a_moves": spent["a"][1],
                "b_seconds": round(spent["b"][0], 3),
                "b_moves": spent["b"][1],
                "device": jax.devices()[0].device_kind,
            },
            host,
        )


def play(
    spec: MatchSpec,
    match_id: str,
    numbers: Sequence[int],
    emit: Emit,
    record_run: Callable[[dict[str, Any], dict[str, Any]], None] = lambda _i, _h: None,
    batch_starts: int = 64,
) -> None:
    """The games `numbers`, `batch_starts` starts at a time, games stopped at a depth scored by
    one solver (`endgame_solve`) for them all."""
    if not numbers:
        return
    solver = endgame_solve(spec.solve_at) if spec.solve_at is not None else None
    try:
        play_batched(spec, match_id, numbers, emit, record_run, batch_starts, solver)
    finally:
        if solver is not None:
            solver.close()
