"""Picks --envs and --advance-every for the fastest self-play of a train.py configuration, in
under a minute, from timings of the search cycles and advances self-play is made of.

    uv run --extra cuda examples/othello/tune_selfplay.py --net NET --sims 128 \\
        --playout-cap 0.25:32 --ckpt CKPT.eqx

Takes train.py's arguments; those that don't change self-play's speed or memory are ignored, and
so are --envs and --advance-every, which it picks.

Self-play (`Trainer.collect_steps`) is chunks of `advance_every` search cycles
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

Memory is estimated from shapes, not runs: the collection state (trees, replay buffer, games)
and training state, then the largest of self-play's, training's and the headroom probe's
temporaries, from their compiled programs.

A trained network's trees are deeper than a new one's, which changes a cycle's time: pass the
run's --ckpt. Every program compiles (in threads) before any timing, since compiles beside it
slowed self-play's loop by up to 40%; the persistent compilation cache (--compile-cache) makes
later calls faster. On an RTX 5080 with scan 9x64 at 64 and 128 sims, a call took about 20 s with
the cache warm and 35-50 s cold, and its predictions came within 3% of `bench_selfplay.py`'s
measurements at 1024-4096 environments and two advance_every each. Counts within 2% of the best
are listed beside it: repeated calls differed by about 1%.
"""

import argparse
import math
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from game import load_checkpoint, make_network
from train import (
    check_args,
    headroom_batch,
    headroom_budgets,
    make_evaluator,
    make_parser,
    make_trainer,
)

from core.evaluators.mcts.mcts import MCTS
from core.training.train import CollectionState, Trainer

GIB = 2**30


@dataclass(frozen=True)
class Costs:
    """Self-play's parts at a number of environments, in seconds (see the module's docstring)."""

    envs: int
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
    """Runs `chunks` of self-play's loop (see `Trainer.collect_steps`), each `advance_every`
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
            jax.random.split(search_key, envs)[:, None],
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
    chunks: Any,
    state: CollectionState,
    params: Any,
    lengths: list[tuple[int, float]],
    warmup_moves: float,
    repeats: int,
    envs: int,
    warmup_seconds: float = 0.0,
) -> Costs:
    """Times self-play's loop at `envs` environments (`chunks`, the compiled `run_chunks`) and
    fits a cycle's time and an advance's to the timings. First, untimed, about `warmup_moves`
    full searches of self-play, for trees like a run's, and more for at least `warmup_seconds`
    (a GPU left idle, e.g. through compiles, runs slow for a second or two); then `repeats`
    calls each advancing every 4 cycles (32 of them) and every full search; then advances with
    half and all of the environments forced to play, which reset many trees, so last."""
    key = jax.random.PRNGKey(1)
    full = max(c for c, _ in lengths)
    calls = 0

    def call(state: CollectionState, num: int, every: int, forced: float):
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

    # one call: the host waits only at its end
    state, (_, _, _, seconds) = call(state, math.ceil(warmup_moves * full / 8), 8, 0.0)
    while seconds < warmup_seconds:
        state, (_, _, _, more) = call(state, 4, 8, 0.0)
        seconds += more
    samples = []
    for _ in range(repeats):
        # cycles and advances in two proportions: an advance every 4 cycles, and every search
        for every in (4, full):
            state, sample = call(state, math.ceil(32 / every), every, 0.0)
            samples.append(sample)
    for _ in range(repeats):
        for forced in (0.5, 1.0):
            state, sample = call(state, 4, 1, forced)
            samples.append(sample)
    del state
    # a call's time = an overhead + cycles * c + advances * p0 + trips * t, none negative
    design = np.array(
        [[1.0, cycles, advances, trips] for cycles, advances, trips, _ in samples]
    )
    seconds = np.array([s[-1] for s in samples])
    _, cycle, advance, trip = nonnegative_fit(design, seconds)
    return Costs(
        envs=envs, cycle=float(cycle), advance=float(advance), trip=float(trip)
    )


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
    group.add_argument(
        "--compile-cache",
        default=str(Path.home() / ".cache" / "turbozero" / "jax-tune"),
        help="persistent compilation cache directory ('' for none)",
    )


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
    if args.compile_cache:
        jax.config.update("jax_compilation_cache_dir", args.compile_cache)
        jax.config.update("jax_persistent_cache_min_compile_time_secs", 0.5)
    # the tuner picks --advance-every; any value works for the shapes, the solve slots aside
    args.advance_every = None
    collection_steps = check_args(parser, args)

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

    def trainer_at(envs: int) -> Trainer:
        run = argparse.Namespace(**vars(args))
        run.envs = envs
        run.buffer = buffer_at(args, envs)
        run.buffer_window = None
        run.holdout_envs = 0
        return make_trainer(
            run, collection_steps, network, network_state, evaluator, []
        )

    device = jax.devices()[0]
    limit = (device.memory_stats() or {}).get("bytes_limit")
    counts = sorted(set(args.env_counts or [1024, 2048, 4096]))
    # training's step first: its compile, for its memory, is the longest
    reference = trainer_at(counts[0])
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
    pool = ThreadPoolExecutor(max_workers=2 * len(counts) + 1)
    train_compiled = pool.submit(
        jax.jit(reference.train_step).lower(train_state, batch).compile
    )
    t_setup = time.perf_counter()
    trainers = {counts[0]: reference} | {envs: trainer_at(envs) for envs in counts[1:]}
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

    shapes, compiling, initing = {}, {}, {}
    for envs, trainer in trainers.items():
        shapes[envs] = jax.eval_shape(
            trainer.init_collection_state, jax.random.PRNGKey(0)
        )
        compiling[envs] = pool.submit(
            lower_chunks(trainer, shapes[envs], params).compile
        )
        # the state's init too, in one program rather than op by op
        initing[envs] = pool.submit(
            jax.jit(trainer.init_collection_state).lower(jax.random.PRNGKey(0)).compile
        )

    t_lowered = time.perf_counter()
    train_temp = compiled_temp(train_compiled.result()) + tree_bytes(batch)
    # every compile done before any timing: self-play's loop waits on the host, so compiles
    # beside it slow it (cycles timed 40% slow beside them)
    compiled = {envs: future.result() for envs, future in compiling.items()}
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
    for envs in sorted(compiled):
        chunks = compiled[envs]
        temp = compiled_temp(chunks)
        estimate = peak(envs, temp)
        fits = limit is None or estimate <= args.memory_margin * limit
        row = {"envs": envs, "peak": estimate, "fits": fits, "temp": temp}
        if fits:
            state = inits[envs](jax.random.PRNGKey(0))
            costs = time_chunks(
                chunks,
                state,
                params,
                lengths,
                args.warmup_moves,
                args.repeats,
                envs,
                # the GPU has been idle through the compiles
                warmup_seconds=2.0 if envs == min(compiled) else 0.0,
            )
            del state
            advance_every, speed = best_advance(
                costs, lengths, trainers[envs].moves_at_once
            )
            default = moves_per_second(
                costs,
                lengths,
                5 if evaluator.playout_cap else evaluator.search_cycles(),
                trainers[envs].moves_at_once,
            )
            row.update(
                costs=costs, advance_every=advance_every, speed=speed, default=default
            )
        rows.append(row)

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
        f"{'envs':>6} {'buffer':>7} {'state GiB':>10} {'selfplay GiB':>13} {'peak GiB':>9} "
        f"{'cycle ms':>9} {'advance ms':>11} {'trip us':>8} {'best A':>7} {'moves/s':>9} "
        f"{'default A':>10}"
    )
    for row in rows:
        envs = row["envs"]
        line = (
            f"{envs:>6} {buffer_at(args, envs):>7} {tree_bytes(shapes[envs]) / GIB:>10.2f}"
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
    t_timed = time.perf_counter()
    if not timed:
        print("no count fits in memory")
        return
    best = max(timed, key=lambda row: row["speed"])
    envs = best["envs"]
    print(
        f"\nbest: --envs {envs} --advance-every {best['advance_every']} --buffer "
        f"{buffer_at(args, envs)}: {best['speed']:,.0f} moves/s predicted "
        f"({time.perf_counter() - t_start:.0f} s to tune: {t_setup - t_start:.0f} s to set "
        f"up, {t_lowered - t_setup:.0f} s to build and trace the rest, "
        f"{t_compiled - t_lowered:.0f} more to compile, {t_timed - t_compiled:.0f} s of "
        "timings)"
    )
    close = [
        f"--envs {row['envs']} --advance-every {row['advance_every']} "
        f"({row['speed'] / best['speed'] - 1:+.1%})"
        for row in timed
        if row is not best and row["speed"] >= 0.98 * best["speed"]
    ]
    if close:
        # repeated calls differ by about 1%
        print(f"within 2% (as good, within the timings' noise): {', '.join(close)}")
    if envs != args.envs:
        print(
            f"{envs} environments play {envs / args.envs:g}x the positions an epoch of "
            f"--envs {args.envs}: for the same reuse, --train-steps "
            f"{round(args.train_steps * envs / args.envs)}"
        )


if __name__ == "__main__":
    main()
