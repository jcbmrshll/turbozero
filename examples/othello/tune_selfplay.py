"""Picks --envs, --advance-every and --traversal-steps for the fastest training run of a train.py
configuration, from timings of the search cycles and advances self-play is made of, of
training's step and of the exact solver.

    uv run --extra cuda examples/othello/tune_selfplay.py --net NET --sims 128 \\
        --playout-cap 0.25:32 --ckpt CKPT.eqx

Takes train.py's arguments; those that don't change self-play's speed or memory are ignored, and
so are --envs, --advance-every and --traversal-steps, which it picks.

Self-play (`Trainer.collect_cycles`) is chunks of `advance_every` search cycles
(`Trainer.search_chunk`), each followed by an advance (`Trainer.advance`) that plays the moves
whose searches are done. So at E environments, with c the time of a cycle, p0 the fixed time of
an advance and t that of each `moves_at_once` moves it plays (a trip of its loop):

    moves/s = moves per advance / (A * c + p0 + t * trips per advance)

A search starts only at an advance, so a search of L cycles takes ceil(L / A) * A, and a move
E[ceil(L / A) * A] cycles on average over the search lengths (with --playout-cap, full and fast
searches). c, p0 and t are fitted at each candidate count to timings of a few calls of self-play's
loop, chunk by chunk, at several advance_every, on trees warmed up by a few moves of the same:
one program at each count, whose advance_every is an argument rather than compiled in, so the
loop is timed in self-play's structure (a cycle timed in a program of its own ran up to 5%
faster than in self-play, from XLA scheduling it differently). A is then the best for each count,
and the count the fastest whose memory fits.

Traversal steps (`MCTS.traversal_steps`, compiled in) are a program each: on GPU each check of a
traversal's loop waits on the host, and the batch's traversals go on until its deepest is done,
so the best number moves with the network, the trees' depth and the count. The search is the same
whatever the number, so a count's programs share one state, warmed up once, and take turns
call by call, so drift over the timings doesn't favour one.

Self-play is only part of an epoch, so counts are compared by the run's moves a second: an
epoch of the run's positions (other counts hold it, see `held_epoch`) takes self-play's time and
training's (its steps, timed), or with --solve-empties the solver's, if longer: it solves an
epoch's games while the next epoch plays and trains, and self-play waits for it. The solver is
timed on games like self-play's (see `solve_mix`) from the engine-labelled set's positions, on
--solve-threads; on the 5080's host it came within 5% of a run's logged solve times. An
epoch's validation, probes and saves aren't counted (2-3 s of a scan 9x64 run's 30 s).

Memory is estimated from shapes, not runs: the collection state (trees, replay buffer, games)
and training state, then the largest of self-play's, training's and the headroom probe's
temporaries, from their compiled programs.

A trained network's trees are deeper than a new one's, which changes a cycle's time: pass the
run's --ckpt. Every program compiles (in threads) before any timing, since compiles beside it
slowed self-play's loop by up to 40%; the persistent compilation cache (--compile-cache, here
~/.cache/turbozero/jax-tune by default, apart from runs') makes later calls faster. On an RTX
5080 with scan 9x64 at 512 sims (playout cap 0.25:128), timing traversal steps 4, 8 and 16 at
1024-4096 environments, a call took 67 s with the cache warm and 89 s cold. Timing one traversal
steps count at 64 and 128 sims, its predictions came within 3% of `bench_selfplay.py`'s
measurements at 1024-4096 environments and two advance_every each. Counts within 2% of the best
are listed beside it: repeated calls differed by about 1%.
"""

import argparse
import math
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from engine_set import DEFAULT_PATH as DEFAULT_ENGINE_SET
from engine_set import EngineSet
from exact_labels import bitboards, default_threads
from game import load_checkpoint, make_network
from train import (
    check_args,
    headroom_batch,
    headroom_budgets,
    make_evaluator,
    make_parser,
    make_trainer,
    use_compile_cache,
)

from core.evaluators.mcts.mcts import MCTS
from core.training.train import CollectionState, Trainer

GIB = 2**30


@dataclass(frozen=True)
class Costs:
    """Self-play's parts at a number of environments and traversal steps, in seconds (see the
    module's docstring)."""

    envs: int
    traversal_steps: int
    cycle: float
    advance: float
    trip: float


def search_lengths(evaluator: MCTS) -> list[tuple[int, float]]:
    """Lists the cycles a move's search can take, each with how often it does: a full search's,
    and with a playout cap a fast one's."""
    full = evaluator.search_cycles()
    cap = evaluator.playout_cap
    if cap is None:
        return [(full, 1.0)]
    return [
        (full, cap.full_probability),
        (cap.fast_iterations + 1, 1 - cap.full_probability),
    ]


def cycles_per_move(lengths: list[tuple[int, float]], advance_every: int) -> float:
    """Averages the cycles a move takes: its search's, rounded up to the next advance."""
    return sum(
        p * math.ceil(cycles / advance_every) * advance_every for cycles, p in lengths
    )


def moves_per_second(
    costs: Costs,
    lengths: list[tuple[int, float]],
    advance_every: int,
    moves_at_once: int,
) -> float:
    """Predicts self-play's moves a second at `costs`, advancing every `advance_every` cycles."""
    moves = costs.envs * advance_every / cycles_per_move(lengths, advance_every)
    trips = math.ceil(moves / moves_at_once)
    return moves / (advance_every * costs.cycle + costs.advance + trips * costs.trip)


def best_advance(
    costs: Costs, lengths: list[tuple[int, float]], moves_at_once: int
) -> tuple[int, float]:
    """Finds the fastest advance_every at `costs`, returned with its moves a second."""
    speeds = {
        a: moves_per_second(costs, lengths, a, moves_at_once)
        for a in range(1, max(cycles for cycles, _ in lengths) + 1)
    }
    best = max(speeds, key=lambda a: speeds[a])
    return best, speeds[best]


def tree_bytes(tree: Any) -> int:
    """Counts the bytes of a pytree's arrays (or of their shapes)."""
    return sum(
        math.prod(x.shape) * np.dtype(x.dtype).itemsize for x in jax.tree.leaves(tree)
    )


def run_chunks(
    trainer: Trainer,
    key: jax.Array,
    state: CollectionState,
    params: Any,
    chunks: jax.Array,
    advance_every: jax.Array,
    forced: jax.Array,
) -> tuple[CollectionState, jax.Array]:
    """Runs `chunks` of self-play's loop (see `Trainer.collect_cycles`), each `advance_every`
    search cycles in every environment (`Trainer.search_chunk`), then an advance
    (`Trainer.advance`). Before each advance, a `forced` share of the environments, drawn at
    random, have their searches done whether or not they are. The counts are arguments, not
    constants, so one program times every advance_every. Returns the state and the trips the
    advances' loops took (one per `moves_at_once` moves played)."""
    evaluator = trainer.evaluator
    envs = state.search_cycles.shape[0]

    def chunk(i: jax.Array, carry: tuple[CollectionState, jax.Array]):
        state, trips = carry
        search_key, force_key = jax.random.split(jax.random.fold_in(key, i))
        state, _ = trainer.search_chunk(
            jax.random.split(search_key, envs),
            state,
            jnp.zeros(envs, dtype=jnp.int32),
            params,
            advance_every,
        )
        force = jax.random.uniform(force_key, (envs,)) < forced
        state = replace(
            state,
            search_cycles=jnp.where(
                force, evaluator.search_cycles(), state.search_cycles
            ),
        )
        done = jax.vmap(evaluator.search_done)(state.eval_state, state.search_cycles)
        trips += (jnp.sum(done) + trainer.moves_at_once - 1) // trainer.moves_at_once
        return trainer.advance(state, params), trips

    return jax.lax.fori_loop(0, chunks, chunk, (state, jnp.array(0)))


def lower_chunks(trainer: Trainer, state_shape: Any, params: Any) -> Any:
    """Lowers `run_chunks` at `trainer`'s number of environments, for compiling."""
    i32 = jax.ShapeDtypeStruct((), jnp.int32)
    return jax.jit(lambda *a: run_chunks(trainer, *a), donate_argnums=1).lower(
        jax.ShapeDtypeStruct((2,), jnp.uint32),
        state_shape,
        params,
        i32,
        i32,
        jax.ShapeDtypeStruct((), jnp.float32),
    )


def compiled_temp(*compiled: Any) -> int:
    """Finds the most temporary memory any of the compiled programs needs."""
    temps = [
        c.memory_analysis().temp_size_in_bytes
        for c in compiled
        if c.memory_analysis() is not None
    ]
    return max(temps, default=0)


def nonnegative_fit(design: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Fits least squares with no coefficient negative: columns whose coefficient comes out negative
    are dropped (theirs 0) and the rest fitted again."""
    keep = np.ones(design.shape[1], dtype=bool)
    while True:
        coefficients = np.zeros(design.shape[1])
        coefficients[keep] = np.linalg.lstsq(design[:, keep], target, rcond=None)[0]
        if (coefficients >= 0).all():
            return coefficients
        keep &= coefficients > 0


def time_chunks(
    programs: dict[int, Any],
    state: CollectionState,
    params: Any,
    lengths: list[tuple[int, float]],
    warmup_moves: float,
    repeats: int,
    envs: int,
    warmup_seconds: float = 0.0,
) -> dict[int, Costs]:
    """Times self-play's loop at `envs` environments in each of `programs` (the compiled
    `run_chunks` by traversal steps) and fits a cycle's time and an advance's to each one's
    timings. First, untimed, about `warmup_moves` full searches of self-play, for trees like a
    run's, and more for at least `warmup_seconds` (a GPU left idle, e.g. through compiles, runs
    slow for a second or two), then a call of each program (its first run sets it up); then
    `repeats` calls each advancing every 4 cycles (32 of them) and every full search; then
    advances with half and all of the environments forced to play, which reset many trees, so
    last. The programs take turns on the one state, call by call."""
    key = jax.random.PRNGKey(1)
    full = max(c for c, _ in lengths)
    calls = 0

    def call(chunks: Any, state: CollectionState, num: int, every: int, forced: float):
        nonlocal calls
        calls += 1
        t = time.perf_counter()
        state, trips = chunks(
            jax.random.fold_in(key, calls),
            state,
            params,
            jnp.int32(num),
            jnp.int32(every),
            jnp.float32(forced),
        )
        trips = int(trips)
        return state, (num * every, num, trips, time.perf_counter() - t)

    first = next(iter(programs.values()))
    # one call: the host waits only at its end
    state, (_, _, _, seconds) = call(
        first, state, math.ceil(warmup_moves * full / 8), 8, 0.0
    )
    while seconds < warmup_seconds:
        state, (_, _, _, more) = call(first, state, 4, 8, 0.0)
        seconds += more
    for chunks in programs.values():
        state, _ = call(chunks, state, 1, 8, 0.0)
    samples: dict[int, list] = {steps: [] for steps in programs}
    for _ in range(repeats):
        # cycles and advances in two proportions: an advance every 4 cycles, and every search
        for every in (4, full):
            for steps, chunks in programs.items():
                state, sample = call(chunks, state, math.ceil(32 / every), every, 0.0)
                samples[steps].append(sample)
    for _ in range(repeats):
        for forced in (0.5, 1.0):
            for steps, chunks in programs.items():
                state, sample = call(chunks, state, 4, 1, forced)
                samples[steps].append(sample)
    del state
    costs = {}
    for steps, timed in samples.items():
        # a call's time = an overhead + cycles * c + advances * p0 + trips * t, none negative
        design = np.array(
            [[1.0, cycles, advances, trips] for cycles, advances, trips, _ in timed]
        )
        seconds = np.array([sample[-1] for sample in timed])
        _, cycle, advance, trip = nonnegative_fit(design, seconds)
        costs[steps] = Costs(
            envs=envs,
            traversal_steps=steps,
            cycle=float(cycle),
            advance=float(advance),
            trip=float(trip),
        )
    return costs


FULL = np.uint64(0xFFFFFFFFFFFFFFFF)
NOT_A = np.uint64(0xFEFEFEFEFEFEFEFE)  # every square but the a-file's (bit 0 is a1)
NOT_H = np.uint64(0x7F7F7F7F7F7F7F7F)
# (shift, mask of the squares a shift may land on without wrapping round from the other edge)
SHIFTS = ((1, NOT_A), (-1, NOT_H), (8, FULL), (-8, FULL))
SHIFTS += ((9, NOT_A), (-9, NOT_H), (7, NOT_H), (-7, NOT_A))


def shifted(x: np.ndarray, shift: int, mask: np.uint64) -> np.ndarray:
    """Moves every disc of bitboards `x` one square in a direction (see `SHIFTS`)."""
    moved = x << np.uint64(shift) if shift > 0 else x >> np.uint64(-shift)
    return moved & mask


def legal_moves(me: np.ndarray, opp: np.ndarray) -> np.ndarray:
    """Finds the legal moves of the player to move (`me`'s discs) in each position, as
    bitboards."""
    empty = ~(me | opp)
    moves = np.zeros_like(me)
    for shift, mask in SHIFTS:
        run = shifted(me, shift, mask) & opp
        for _ in range(5):
            run |= shifted(run, shift, mask) & opp
        moves |= shifted(run, shift, mask) & empty
    return moves


def play(me: np.ndarray, opp: np.ndarray, move: np.ndarray) -> tuple:
    """Plays each position's `move` (a one-square bitboard, legal) and returns the position for
    the next player: (their discs, the mover's)."""
    turned = np.zeros_like(me)
    for shift, mask in SHIFTS:
        run = shifted(move, shift, mask) & opp
        for _ in range(5):
            run |= shifted(run, shift, mask) & opp
        bounded = (shifted(run, shift, mask) & me) != 0
        turned |= np.where(bounded, run, np.uint64(0))
    return opp & ~turned, me | turned | move


def random_moves(rng: np.random.Generator, moves: np.ndarray) -> np.ndarray:
    """Draws one of each position's legal `moves` (none where there's none)."""
    bits = (moves[:, None] >> np.arange(64, dtype=np.uint64)) & np.uint64(1)
    pick = np.argmax(rng.random((len(moves), 64)) * bits, axis=1)
    return np.where(moves != 0, np.uint64(1) << pick.astype(np.uint64), np.uint64(0))


def solve_mix(
    rng: np.random.Generator,
    me: np.ndarray,
    opp: np.ndarray,
    empties: int,
    stored: float,
    stop_empties: tuple[int, int],
    past_labels: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Makes the positions self-play's games have solved, from positions with at least
    `empties` empty squares: each game plays random moves to its solve point at `empties`
    (solved), then on to a stop drawn as `EndgameSolve.stop_depths` draws it, each position it
    reaches from there solved with probability `stored` (a full search's) with exact labels,
    its stop solved with outcome labels. Returns their discs and games (numbered from 0, those
    that reached a solve point)."""

    def step(me, opp, playing):
        moves = legal_moves(me, opp)
        # a player without a move passes; the game is over if neither has one
        over = (moves == 0) & (legal_moves(opp, me) == 0)
        move = random_moves(rng, moves)
        new_me, new_opp = play(me, opp, move)
        go = playing & ~over
        return np.where(go, new_me, me), np.where(go, new_opp, opp), go

    playing = np.ones(len(me), dtype=bool)
    while True:
        left = 64 - np.bitwise_count(me | opp)
        going = playing & (left > empties)
        if not going.any():
            break
        me, opp, moved = step(me, opp, going)
        playing &= moved | ~going
    reached = playing & (64 - np.bitwise_count(me | opp) == empties)
    me, opp = me[reached], opp[reached]
    game = np.arange(len(me))
    solved = [(me, opp, game)]
    high, low = stop_empties
    stop = high - rng.integers(0, max(high - low, 1), len(me))
    # a game stopping at its solve point plays no further
    playing = stop < empties
    while playing.any():
        me, opp, playing = step(me, opp, playing)
        # a finished game's last position isn't searched
        moves = legal_moves(me, opp) | legal_moves(opp, me)
        playing &= moves != 0
        stops = playing & (64 - np.bitwise_count(me | opp) <= stop)
        if past_labels == "exact":
            keep = playing & (rng.random(len(me)) < stored)
        else:
            keep = stops
        solved.append((me[keep], opp[keep], game[keep]))
        playing &= ~stops
    solved_me, solved_opp, games = (np.concatenate(x) for x in zip(*solved))
    # a game's positions together, as self-play's solves take them
    order = np.argsort(games, kind="stable")
    return solved_me[order], solved_opp[order], games[order]


def time_solver(
    me: np.ndarray,
    opp: np.ndarray,
    game: np.ndarray,
    threads: int,
    seconds: float,
    exact: bool = False,
) -> float:
    """Times the native exact solver (`endgame.solve_batch`, as self-play's labels use it) on
    `threads` threads on games' positions (see `solve_mix`) and returns games solved a second:
    win/draw/loss solves, or with `exact` exact margins (train.py's --solve-exact).
    A batch waits for its slowest solve, and solves' times have a long tail, so a few small
    batches would understate it (by 4x seen): a batch of a few games a thread, then one sized
    for about `seconds` in all, as self-play hands it an epoch's solves at once."""
    import endgame

    starts = np.searchsorted(game, np.arange(game[-1] + 2))
    # loads the solver's library first
    endgame.solve_batch(me[:1], opp[:1], threads=1, exact=False)

    def solve(first: int, games: int) -> float:
        lo, hi = starts[first], starts[min(first + games, len(starts) - 1)]
        t = time.perf_counter()
        endgame.solve_batch(me[lo:hi], opp[lo:hi], threads=threads, exact=exact)
        return time.perf_counter() - t

    pilot = min(4 * threads, len(starts) - 1)
    took = solve(0, pilot)
    more = min(round(pilot * (seconds - took) / took), len(starts) - 1 - pilot)
    if more <= pilot:
        return pilot / took
    return more / solve(pilot, more)


@dataclass(frozen=True)
class SolverSpeed:
    """How fast the exact solver labels self-play's games (see `time_epoch_solver`)."""

    games_per_second: float
    moves_per_game: float
    threads: int


def time_epoch_solver(
    args: argparse.Namespace, evaluator: MCTS, seconds: float = 2.0
) -> SolverSpeed | None:
    """Times the solver of --solve-empties (exact margins with --solve-exact) on games like
    self-play's (see `solve_mix`), from the engine-labelled set's positions; None without
    --solve-empties, or without a set or the native solver to time (with a warning)."""
    if args.solve_empties is None:
        return None
    path = Path(args.engine_set or DEFAULT_ENGINE_SET)
    if args.solver != "native" or not path.exists():
        warnings.warn(
            f"the {args.solver} solver isn't timed (it needs the native solver and an "
            f"engine-labelled set, {path}): the epochs leave it out",
            stacklevel=2,
        )
        return None
    positions = EngineSet.load(path)
    # the positions nearest the solve point (at least 512), played on from there: random moves
    # to it make harder solves than self-play's (one move: 200 games a second on 12 threads,
    # as a run's 192; two to four: 110), so as few as there can be
    candidates = np.flatnonzero(positions.empties >= args.solve_empties)
    if not len(candidates):
        warnings.warn(
            f"{path} has no position with {args.solve_empties} or more empty squares: the "
            "epochs leave the solver out",
            stacklevel=2,
        )
        return None
    candidates = candidates[np.argsort(positions.empties[candidates], kind="stable")]
    levels = positions.empties[candidates]
    nearest = candidates[levels <= levels[min(511, len(levels) - 1)]]
    me, opp = bitboards(positions.obs[nearest])
    cap = evaluator.playout_cap
    me, opp, game = solve_mix(
        np.random.default_rng(0),
        me,
        opp,
        args.solve_empties,
        cap.full_probability if cap else 1.0,
        args.solve_stop_empties,
        args.solve_past_labels,
    )
    threads = args.solve_threads or default_threads()
    start = 60 if args.standard_starts >= 1 else 52
    high, low = args.solve_stop_empties
    mean_stop = (high + low + 1) / 2 if high > low else high
    past = args.solve_empties - min(mean_stop, args.solve_empties)
    return SolverSpeed(
        games_per_second=time_solver(
            me, opp, game, threads, seconds, exact=args.solve_exact
        ),
        moves_per_game=start - args.solve_empties + past,
        threads=threads,
    )


def held_epoch(args: argparse.Namespace, envs: int, advance_every: int) -> str:
    """Spells out the options that keep the run's epoch at `envs` environments, advancing every
    `advance_every` cycles: as many positions (--selfplay-cycles scaled down as the count goes
    up), replay buffer positions (--buffer, see --hold-buffer) and held-out share, so training's
    steps, its reuse and the weight average's horizon in steps stay the same. Games then take
    more epochs each. --selfplay-cycles rounds to the nearest multiple of `advance_every`, as
    train.py requires, so it's spelled out at the run's own count too if the run's isn't one."""
    text = ""
    if envs != args.envs:
        text += f" --buffer {buffer_at(args, envs)}"
    cycles = args.selfplay_cycles * args.envs / envs
    aligned = advance_every * max(round(cycles / advance_every), 1)
    if aligned != args.selfplay_cycles:
        text += f" --selfplay-cycles {aligned}"
    if args.holdout_envs and envs != args.envs:
        text += f" --holdout-envs {round(args.holdout_envs * envs / args.envs)}"
    return text


TUNE_COMPILE_CACHE = Path.home() / ".cache" / "turbozero" / "jax-tune"


def add_tuner_args(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("tuning")
    group.add_argument(
        "--ckpt",
        default=None,
        help="the network to self-play with (a trained network's trees are deeper than a new "
        "one's, and its cycles slower); by default a new --net",
    )
    group.add_argument(
        "--env-counts",
        type=int,
        nargs="+",
        default=None,
        metavar="N",
        help="the environment counts to time, those that fit in memory (default: 1024, 2048 "
        "and 4096); each adds about 2 s of tracing and its timings",
    )
    group.add_argument(
        "--traversal-step-counts",
        type=int,
        nargs="+",
        default=[4, 8, 16],
        metavar="K",
        help="the --traversal-steps to time at each environment count; each adds a compile and "
        "its timings at every count",
    )
    group.add_argument(
        "--hold-buffer",
        choices=["total", "per-env"],
        default="total",
        help="what other counts keep of the given --envs and --buffer: the replay buffer's "
        "total positions, --buffer x --envs (so --buffer scales against the count), or each "
        "environment's --buffer",
    )
    group.add_argument(
        "--memory-margin",
        type=float,
        default=0.9,
        help="the share of the device's memory the estimated peak may take",
    )
    group.add_argument(
        "--warmup-moves",
        type=float,
        default=2.0,
        help="full searches' worth of self-play before timing, for trees like a run's",
    )
    group.add_argument(
        "--repeats", type=int, default=2, help="timed calls of each kind at each count"
    )
    # train.py's --compile-cache, kept apart from runs' cache by default
    parser.set_defaults(compile_cache=str(TUNE_COMPILE_CACHE))


def buffer_at(args: argparse.Namespace, envs: int) -> int:
    """Sizes --buffer for `envs` environments (see --hold-buffer)."""
    if args.hold_buffer == "per-env":
        return args.buffer
    return max(1, round(args.buffer * args.envs / envs))


def main():
    t_start = time.perf_counter()
    parser = make_parser()
    add_tuner_args(parser)
    args = parser.parse_args()
    use_compile_cache(args.compile_cache)
    # the tuner picks --advance-every; any value works for the shapes, the solve slots aside.
    # The run's --selfplay-cycles needn't be a multiple of the --advance-every it replaces:
    # `held_epoch` rounds it to one of the pick
    args.advance_every = None
    selfplay_cycles, args.selfplay_cycles = args.selfplay_cycles, None
    check_args(parser, args)
    if selfplay_cycles is not None:
        if selfplay_cycles < 1:
            parser.error("--selfplay-cycles must be positive")
        args.selfplay_cycles = selfplay_cycles

    # the run's network (its training dtype and remat set training's memory); --ckpt's weights
    # only to play with
    network, network_state = make_network(
        args.net,
        seed=args.seed,
        inference_dtype=args.inference_dtype,
        train_dtype=args.train_dtype,
        remat=args.remat,
    )
    params = (eqx.filter(network, eqx.is_inexact_array), network_state)
    if args.ckpt:
        # into this network's structure (its training dtype is part of it)
        params = jax.tree.unflatten(
            jax.tree.structure(params),
            jax.tree.leaves(load_checkpoint(args.ckpt, args.net)[1]),
        )
    evaluator = make_evaluator(args, network)
    lengths = search_lengths(evaluator)
    step_counts = sorted(set(args.traversal_step_counts))
    evaluators = {
        steps: make_evaluator(
            argparse.Namespace(**(vars(args) | {"traversal_steps": steps})), network
        )
        for steps in step_counts
    }

    def trainer_at(envs: int, steps: int) -> Trainer:
        run = argparse.Namespace(**vars(args))
        run.envs = envs
        run.buffer = buffer_at(args, envs)
        run.buffer_window = None
        run.holdout_envs = 0
        return make_trainer(run, network, network_state, evaluators[steps], [])

    device = jax.devices()[0]
    limit = (device.memory_stats() or {}).get("bytes_limit")
    counts = sorted(set(args.env_counts or [1024, 2048, 4096]))
    # training's step first: its compile, for its memory, is the longest
    reference = trainer_at(counts[0], step_counts[0])
    train_state = jax.eval_shape(reference.init_train_state)
    # the training state, the weight average and the network self-play plays with
    fixed_bytes = tree_bytes(train_state) + 2 * tree_bytes(params[0])
    batch = jax.eval_shape(
        lambda s: jax.tree.map(
            lambda x: jnp.zeros((reference.train_batch_size, *x.shape[2:]), x.dtype),
            s.buffer_state.buffer,
        ),
        jax.eval_shape(reference.init_collection_state, jax.random.PRNGKey(0)),
    )
    # a thread a compile, but no more than half the host's cores (it's often shared)
    pool = ThreadPoolExecutor(
        max_workers=min((len(step_counts) + 1) * len(counts) + 1, 12)
    )
    train_compiled = pool.submit(
        jax.jit(reference.train_step).lower(train_state, batch).compile
    )
    t_setup = time.perf_counter()
    trainers = {
        (envs, steps): trainer_at(envs, steps)
        for envs in counts
        for steps in step_counts
        if (envs, steps) != (counts[0], step_counts[0])
    } | {(counts[0], step_counts[0]): reference}
    # the headroom probe's largest trees (the probe itself runs between epochs)
    headroom_bytes = 0
    if args.headroom_every:
        biggest = max(headroom_budgets(args.headroom_multiples, args.sims).values())
        # a tree's arrays are by node: scaled from self-play's
        tree = jax.eval_shape(
            lambda: evaluator.init(template_embedding=reference.template_env_state)
        )
        nodes = (biggest + 1) / evaluator.max_nodes
        headroom_bytes = round(headroom_batch(biggest) * tree_bytes(tree) * nodes)

    # traversal steps don't change the collection state, so one init a count
    shapes, compiling, initing = {}, {}, {}
    for (envs, steps), trainer in trainers.items():
        if envs not in shapes:
            shapes[envs] = jax.eval_shape(
                trainer.init_collection_state, jax.random.PRNGKey(0)
            )
            # in one program rather than op by op
            initing[envs] = pool.submit(
                jax.jit(trainer.init_collection_state)
                .lower(jax.random.PRNGKey(0))
                .compile
            )
        compiling[envs, steps] = pool.submit(
            lower_chunks(trainer, shapes[envs], params).compile
        )

    t_lowered = time.perf_counter()
    train_temp = compiled_temp(train_compiled.result()) + tree_bytes(batch)
    # every compile done before any timing: self-play's loop waits on the host, so compiles
    # beside it slow it (cycles timed 40% slow beside them)
    compiled = {program: future.result() for program, future in compiling.items()}
    inits = {envs: future.result() for envs, future in initing.items()}
    pool.shutdown()
    t_compiled = time.perf_counter()

    def peak(envs: int, selfplay_temp: int) -> int:
        return (
            tree_bytes(shapes[envs])
            + fixed_bytes
            + max(selfplay_temp, train_temp, headroom_bytes)
        )

    rows = []
    for envs in counts:
        programs = {}
        for steps in step_counts:
            temp = compiled_temp(compiled[envs, steps])
            estimate = peak(envs, temp)
            fits = limit is None or estimate <= args.memory_margin * limit
            rows.append({"envs": envs, "steps": steps, "peak": estimate, "temp": temp})
            if fits:
                programs[steps] = compiled[envs, steps]
        if not programs:
            continue
        state = inits[envs](jax.random.PRNGKey(0))
        costs = time_chunks(
            programs,
            state,
            params,
            lengths,
            args.warmup_moves,
            args.repeats,
            envs,
            # the GPU has been idle through the compiles
            warmup_seconds=2.0 if envs == counts[0] else 0.0,
        )
        del state
        moves_at_once = trainers[envs, step_counts[0]].moves_at_once
        for row in rows:
            if row["envs"] != envs or row["steps"] not in costs:
                continue
            advance_every, speed = best_advance(
                costs[row["steps"]], lengths, moves_at_once
            )
            default = moves_per_second(
                costs[row["steps"]],
                lengths,
                5 if evaluator.playout_cap else evaluator.search_cycles(),
                moves_at_once,
            )
            row.update(
                costs=costs[row["steps"]],
                advance_every=advance_every,
                speed=speed,
                default=default,
            )

    # the epoch beside self-play: training's steps (the compiled step, on a batch of zeros),
    # and with exact labels the solver, which solves an epoch's games during the next epoch
    step = train_compiled.result()
    train_state = reference.init_train_state()
    zeros = jax.tree.map(lambda x: jnp.zeros(x.shape, x.dtype), batch)
    jax.block_until_ready(step(train_state, zeros))
    t = time.perf_counter()
    for _ in range(3):
        jax.block_until_ready(step(train_state, zeros))
    train_seconds = args.train_steps * (time.perf_counter() - t) / 3
    del train_state, zeros
    solver = time_epoch_solver(args, evaluator)
    t_timed = time.perf_counter()

    # an epoch's positions as the given run plays them, whatever the count (see `held_epoch`)
    cycles = args.selfplay_cycles * args.envs
    for row in rows:
        if "speed" not in row:
            continue
        moves = cycles / cycles_per_move(lengths, row["advance_every"])
        row["selfplay_s"] = moves / row["speed"]
        row["solve_s"] = (
            moves / solver.moves_per_game / solver.games_per_second if solver else 0.0
        )
        row["epoch_s"] = max(row["selfplay_s"] + train_seconds, row["solve_s"])
        row["run"] = moves / row["epoch_s"]

    print(
        f"{args.net}, {args.sims} sims"
        + (
            f", playout cap {evaluator.playout_cap.full_probability:g}:"
            f"{evaluator.playout_cap.fast_iterations}"
            if evaluator.playout_cap
            else ""
        )
        + f", {args.inference_dtype}, tree factor {args.tree_factor:g}, on {device.device_kind}"
        + (f" ({limit / GIB:.1f} GiB for JAX)" if limit else "")
    )
    print(
        f"memory beside the collection state: {fixed_bytes / GIB:.2f} GiB of weights and "
        f"optimizer state, then the largest of training's temporaries "
        f"({train_temp / GIB:.2f} GiB), the headroom probe's trees "
        f"({headroom_bytes / GIB:.2f} GiB) and self-play's (the selfplay column)"
    )
    print(
        f"{'envs':>6} {'steps':>6} {'buffer':>7} {'state GiB':>10} {'selfplay GiB':>13} "
        f"{'peak GiB':>9} {'cycle ms':>9} {'advance ms':>11} {'trip us':>8} {'best A':>7} "
        f"{'moves/s':>9} {'default A':>10}"
    )
    for row in rows:
        envs = row["envs"]
        line = (
            f"{envs:>6} {row['steps']:>6} {buffer_at(args, envs):>7}"
            f" {tree_bytes(shapes[envs]) / GIB:>10.2f}"
            f" {row['temp'] / GIB:>13.2f} {row['peak'] / GIB:>9.2f}"
        )
        if "costs" not in row:
            print(line + "  doesn't fit")
            continue
        c = row["costs"]
        print(
            line
            + f" {1e3 * c.cycle:>9.3f} {1e3 * c.advance:>11.3f} {1e6 * c.trip:>8.1f}"
            f" {row['advance_every']:>7} {row['speed']:>9,.0f} {row['default']:>10,.0f}"
        )
    timed = [row for row in rows if "speed" in row]
    if not timed:
        print("no count fits in memory")
        return
    print(
        f"\nan epoch of the run's {cycles / evaluator.search_cycles():,.0f} moves' searches, "
        f"training {args.train_steps} steps in {train_seconds:.1f} s"
        + (
            f"; the solver ({solver.threads} threads) solves {solver.games_per_second:,.0f} "
            f"games a second, about {solver.moves_per_game:.0f} moves each, while the next "
            "epoch plays and trains"
            if solver
            else ""
        )
        + ":"
    )
    print(
        f"{'envs':>6} {'steps':>6} {'self-play s':>12} {'+ training s':>13} {'solve s':>8} "
        f"{'epoch s':>8} {'moves/s':>9}"
    )
    for row in timed:
        print(
            f"{row['envs']:>6} {row['steps']:>6} {row['selfplay_s']:>12.1f} "
            f"{train_seconds:>13.1f} "
            f"{row['solve_s']:>8.1f} {row['epoch_s']:>8.1f} {row['run']:>9,.0f}"
            + (
                "  (the solver's)"
                if row["solve_s"] > row["selfplay_s"] + train_seconds
                else ""
            )
        )

    best = max(timed, key=lambda row: row["run"])
    envs = best["envs"]
    print(
        f"\nbest: --envs {envs} --advance-every {best['advance_every']} "
        f"--traversal-steps {best['steps']}"
        + held_epoch(args, envs, best["advance_every"])
        + f": {best['run']:,.0f} moves/s over the run, self-play {best['speed']:,.0f} "
        f"({time.perf_counter() - t_start:.0f} s to tune: {t_setup - t_start:.0f} s to set "
        f"up, {t_lowered - t_setup:.0f} s to build and trace the rest, "
        f"{t_compiled - t_lowered:.0f} more to compile, {t_timed - t_compiled:.0f} s of "
        "timings)"
    )
    close = [
        f"--envs {row['envs']} --advance-every {row['advance_every']} "
        f"--traversal-steps {row['steps']}"
        + held_epoch(args, row["envs"], row["advance_every"])
        + f" ({row['run'] / best['run'] - 1:+.1%})"
        for row in timed
        if row is not best and row["run"] >= 0.98 * best["run"]
    ]
    if close:
        # repeated calls differ by about 1%
        print(f"within 2% (as good, within the timings' noise): {', '.join(close)}")
    given = [
        row
        for row in timed
        if row["envs"] == envs and row["steps"] == args.traversal_steps
    ]
    if given and given[0] is not best:
        print(
            f"at --envs {envs} the given --traversal-steps {args.traversal_steps} (best "
            f"--advance-every {given[0]['advance_every']}) is "
            f"{given[0]['run'] / best['run'] - 1:+.1%}"
        )
    if solver and best["solve_s"] > best["selfplay_s"] + train_seconds:
        print(
            "the solver holds the epoch up: self-play waits for it, so more --solve-threads "
            "(or a later --solve-empties) would help more than self-play's speed"
        )


if __name__ == "__main__":
    main()
