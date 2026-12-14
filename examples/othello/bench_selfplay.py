"""Times self-play: the trainer's `collect_steps` with the settings of `train.py`, so
changes to search or the network can be measured on their own.

    uv run examples/othello/bench_selfplay.py
    uv run examples/othello/bench_selfplay.py --envs 2048 --ckpt CKPT.eqx
    uv run examples/othello/bench_selfplay.py --trace /tmp/selfplay-trace

Starts from fresh environments with fixed keys, so with --save/--compare it also
checks that a change leaves self-play's results (every move's visit distribution, and
the positions it led to) the same. --trace writes a profile of one timed call; see
`profile_summary.py` to read it. With --log-dir DIR the timings are also a row of
DIR/metrics.jsonl, at step 0 (see core/monitoring/run_dir.py).
"""

import argparse
import time
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from game import (
    DEFAULT_NET,
    MAX_DEPTH,
    SYMMETRY_TRANSFORM_FNS,
    TRAVERSAL_STEPS,
    env,
    load_checkpoint,
    make_network,
    make_optimizer,
    state_to_nn_input,
    step_fn,
)
from xot import load_xot, make_xot_init_fn

from core.evaluators.alphazero import AlphaZero
from core.evaluators.evaluation_fns import make_nn_eval_fn
from core.evaluators.mcts.action_selection import FPU, LOSS_FPU, PUCTSelector
from core.evaluators.mcts.mcts import MCTS, PlayoutCap
from core.memory.replay_memory import EpisodeReplayBuffer
from core.monitoring import RunDirMonitor
from core.training.loss_fns import az_default_loss_fn
from core.training.train import Trainer


def make_trainer(args) -> tuple[Trainer, tuple]:
    """A trainer set up like train.py's, and the parameters to self-play with."""
    if args.ckpt:
        resnet, params = load_checkpoint(args.ckpt, args.net, args.dtype)
    else:
        resnet, resnet_state = make_network(
            args.net, seed=args.seed, inference_dtype=args.dtype
        )
        params = (eqx.filter(resnet, eqx.is_inexact_array), resnet_state)
    evaluator = AlphaZero(MCTS)(
        eval_fn=make_nn_eval_fn(resnet, state_to_nn_input),
        num_iterations=args.sims,
        max_nodes=int(args.tree_factor * args.sims),
        branching_factor=env.num_actions,
        action_selector=PUCTSelector(fpu=args.fpu, root_fpu=args.root_fpu),
        temperature=1.0,
        traversal_steps=args.traversal_steps,
        max_depth=MAX_DEPTH,
        playout_cap=PlayoutCap(*args.playout_cap) if args.playout_cap else None,
    )
    trainer = Trainer(
        batch_size=args.envs,
        train_batch_size=4096,
        collection_steps_per_epoch=args.steps,
        train_steps_per_epoch=0,
        nn=resnet,
        nn_state=params[1],
        loss_fn=az_default_loss_fn,
        optimizer=make_optimizer(),
        evaluator=evaluator,
        # by default room for every step's position, and no more
        memory_buffer=EpisodeReplayBuffer(
            capacity=args.buffer or args.warmup + args.steps
        ),
        max_episode_steps=80,
        env_step_fn=step_fn,
        env_init_fn=make_xot_init_fn(load_xot(), 0.0),
        state_to_nn_input_fn=state_to_nn_input,
        data_transform_fns=SYMMETRY_TRANSFORM_FNS,
        advance_every=args.advance_every,
        **({"moves_at_once": args.moves_at_once} if args.moves_at_once else {}),
        ckpt_dir="/tmp/turbozero-bench-selfplay",
    )
    return trainer, params


def main():
    parser = argparse.ArgumentParser(description="Time Othello self-play.")
    parser.add_argument("--envs", type=int, default=1024, help="parallel games")
    parser.add_argument("--sims", type=int, default=64, help="MCTS iterations a move")
    parser.add_argument(
        "--net",
        default=DEFAULT_NET,
        help="as train.py's --net; with --ckpt, the checkpoint's"
        " (resnet:6x128 for a run trained with the old default)",
    )
    parser.add_argument(
        "--advance-every",
        type=int,
        default=None,
        help="as train.py's: cycles between plays of the moves whose searches are done, by "
        "default a whole search's, or 5 with --playout-cap",
    )
    parser.add_argument(
        "--traversal-steps",
        type=int,
        default=TRAVERSAL_STEPS,
        help="as train.py's: steps a traversal takes between checks for its leaf",
    )
    parser.add_argument(
        "--playout-cap",
        type=lambda text: (float(text.split(":")[0]), int(text.split(":")[1])),
        default=None,
        metavar="P:FAST",
        help="as train.py's: --sims with probability P, else FAST iterations",
    )
    parser.add_argument(
        "--tree-factor",
        type=float,
        default=4.0,
        help="as train.py's: search tree capacity, in nodes per MCTS iteration",
    )
    parser.add_argument(
        "--buffer",
        type=int,
        default=None,
        help="replay buffer positions per environment, as train.py's --buffer; by default "
        "room for the steps played (--warmup + --steps)",
    )
    parser.add_argument(
        "--moves-at-once",
        type=int,
        default=None,
        help="the trainer's moves_at_once: search trees moved on at a time when moves are "
        "played (by default the trainer's)",
    )
    parser.add_argument(
        "--fpu",
        type=FPU.parse,
        default=LOSS_FPU,
        help="first-play urgency (train.py's)",
    )
    parser.add_argument(
        "--root-fpu", type=FPU.parse, default=None, help="the root's, if not --fpu's"
    )
    parser.add_argument("--ckpt", default=None, help="checkpoint to play with")
    parser.add_argument(
        "--dtype", default="float32", help="the network's dtype in self-play"
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--warmup", type=int, default=8, help="steps played before timing (untimed)"
    )
    parser.add_argument("--steps", type=int, default=16, help="steps per timed call")
    parser.add_argument("--repeats", type=int, default=3, help="timed calls")
    parser.add_argument("--trace", default=None, help="profile one more call to DIR")
    parser.add_argument(
        "--log-dir",
        default=None,
        metavar="DIR",
        help="also log the timings, the flags and what it is doing as files in DIR",
    )
    parser.add_argument(
        "--save", default=None, help="save the results of the warmup steps (.npz)"
    )
    parser.add_argument(
        "--compare", default=None, help="compare the warmup steps' results to a --save"
    )
    args = parser.parse_args()
    if args.advance_every is None and args.playout_cap:
        args.advance_every = 5

    monitor = RunDirMonitor(args.log_dir) if args.log_dir else None
    if monitor is not None:
        monitor.start(config=vars(args))
        monitor.activity("compiling and warming up")
    trainer, params = make_trainer(args)
    collect = trainer.collect_steps
    key = jax.random.PRNGKey(args.seed)
    init_key, key = jax.random.split(key)
    state = trainer.init_collection_state(init_key)

    def keys(k):
        return jax.random.split(k, args.envs)

    # warmup: compiles, and plays the first moves (searches on an empty board are short)
    t = time.perf_counter()
    state = collect(keys(jax.random.fold_in(key, 0)), state, params, args.warmup)
    jax.block_until_ready(state)
    print(
        f"warmup ({args.warmup} steps, with compilation): {time.perf_counter() - t:.1f}s"
    )
    results: dict[str, Any] = {
        "policy_weights": np.asarray(state.buffer_state.buffer.policy_weights),
        "observation": np.asarray(state.buffer_state.buffer.observation_nn),
        "position": np.asarray(state.env_state.observation),
    }
    if args.save:
        np.savez_compressed(args.save, **results)
    if args.compare:
        compare(results, dict(np.load(args.compare)))

    # compile the timed call
    t = time.perf_counter()
    # `collect` donates the state it's given
    state = collect(keys(key), state, params, args.steps)
    jax.block_until_ready(state)
    print(f"compile + first call ({args.steps} steps): {time.perf_counter() - t:.1f}s")

    if monitor is not None:
        monitor.activity(f"timing {args.repeats} calls of {args.steps} steps")
    times, moves = [], 0
    for i in range(args.repeats):
        k = jax.random.fold_in(key, i + 1)
        before = int(state.moves.sum())
        t = time.perf_counter()
        state = collect(keys(k), state, params, args.steps)
        jax.block_until_ready(state)
        times.append(time.perf_counter() - t)
        moves += int(state.moves.sum()) - before
    # a call runs the cycles of `steps` moves' searches; searches done between plays of the
    # moves (see --advance-every) go on until the next, so fewer moves may be played
    cycles = args.steps * trainer.evaluator.search_cycles()
    per_step = np.array(times) / args.steps
    timings = {
        "ms_per_step": 1e3 * float(np.median(per_step)),
        "ms_per_step_min": 1e3 * float(per_step.min()),
        "us_per_cycle": 1e6 * float(np.median(times)) / cycles,
        "moves_per_s": moves / sum(times),
        "cycles_per_move": cycles * args.repeats * args.envs / max(moves, 1),
    }
    print(
        f"{args.envs} envs, {args.sims} sims, {args.net}, advance every "
        f"{args.advance_every}: {timings['ms_per_step']:.1f} ms/step "
        f"(min {timings['ms_per_step_min']:.1f}), "
        f"{timings['us_per_cycle']:.0f} us/cycle, "
        f"{timings['moves_per_s']:,.0f} moves/s, "
        f"{timings['cycles_per_move']:.1f} cycles/move"
    )
    stats = jax.devices()[0].memory_stats() or {}
    if "peak_bytes_in_use" in stats:
        timings["peak_device_gib"] = stats["peak_bytes_in_use"] / 2**30
        print(f"peak device memory: {timings['peak_device_gib']:.2f} GiB")
    if monitor is not None:
        monitor.log(0, timings)

    if args.trace:
        if monitor is not None:
            monitor.activity("tracing one more call")
        k = jax.random.fold_in(key, args.repeats + 1)
        with jax.profiler.trace(args.trace, create_perfetto_trace=True):
            state = collect(keys(k), state, params, args.steps)
            jax.block_until_ready(state)
        print(f"trace of {args.steps} steps written to {args.trace}")
    if monitor is not None:
        monitor.finish()


def compare(new: dict, old: dict) -> None:
    """Prints how far the warmup steps' results are from a saved run's."""
    for name, saved in old.items():
        a, b = jnp.asarray(new[name]), jnp.asarray(saved)
        if a.shape != b.shape:
            print(f"  {name}: shapes differ, {a.shape} vs {b.shape}")
            continue
        a, b = a.astype(jnp.float32), b.astype(jnp.float32)
        different = (a != b).reshape(a.shape[0], -1).any(-1)
        print(
            f"  {name}: {int(different.sum())}/{different.size} games differ, "
            f"max abs diff {float(jnp.abs(a - b).max()):.3g}"
        )


if __name__ == "__main__":
    main()
