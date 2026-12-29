"""The distributed Othello learner (core.distributed.learner) on a Modal GPU, or locally.

CPU actors write self-play shards to one Modal Volume (v2), and this learner trains on them and
publishes quantized weights for them to another (see core/distributed/CONTRACT.md).
`modal_dist.py up` runs it on Modal (`container_main`, a container built from a turbozero commit
on GitHub with `uv sync --frozen --extra cuda`) and looks after the run. Modal restarts a
preempted container, and the learner resumes from its newest saved state on the weights volume.

`--branch-from STATE` continues a train.py run from its saved state: the learner starts from its
network, optimizer, weight averages, epoch and replay buffer (see
`core.distributed.learner.Learner.branch`). The run's recorded arguments are the learner's
defaults (--net, --lr, --sims...; its --envs x --buffer is --buffer-positions), and flags given
override them (see `parent_defaults`). Once the learner has saved a state of its own, it resumes
from that instead.

The learner takes train.py's flags but self-play on the GPU's and the search headroom probe's
(tests/test_modal_learner.py lists those, and fails on a flag added to one parser and not the
other), with train.py's defaults, and logs train.py's metrics: training's, the network's
validation (--engine-set, --noise-probe-every; forward passes only, no searches), and those of
what it takes in (--data-positions, moves, episodes, solve_positions, buffer_distinct_*). Its
self-play flags (`train.add_selfplay_args`: --sims, --playout-cap, --sampling-moves,
--prior-temperature, --solve-empties...) are published to the actors as the `SearchConfig` they
mean (`search_config`): a train.py run's self-play flags give the same self-play on the native
actors. --log-dir DIR logs the run as train.py's does, as files.

`learn` runs the learner itself. Without --weights-volume it works on local directories
(--weights-root, --shards-root), e.g. against a local actor:

    uv run examples/othello/modal_learner.py learn --run-id dev --weights-root /tmp/al/weights \\
        --shards-root /tmp/al/shards --net resnet:2x32,... --monitor

The weights it publishes are those `--exporter` makes: `jax` (default, JIT-compiled GPU
quantization via `export_native.NativeExporter`, ~0.16 s) or MODULE:FUNCTION taking (network,
network state, (n, 8, 8, 2) calibration observations) and returning a `-native.npz`'s bytes (see
`core.distributed.learner.ExportWeightsFn`).
"""

from __future__ import annotations

import argparse
import importlib
import os
import shutil
import subprocess
import sys
from functools import partial
from pathlib import Path

REPO_URL = "https://github.com/jcbmrshll/turbozero"
WEIGHTS_VOLUME = "tz-al-weights"
SHARDS_VOLUME = "tz-al-shards"
WEIGHTS_MOUNT = "/vol/weights"
SHARDS_MOUNT = "/vol/shards"
# each container attempt's limit, as modal_jobs'
MAX_ATTEMPT_HOURS = 24
# where a train.py state to branch from goes in the run's directory on the weights volume
PARENT_DIR = "parent"


def branch_relpath(local_path: str | Path) -> str:
    """Where `launch --branch-from` puts a state, in the run's directory on the weights volume."""
    return f"{PARENT_DIR}/{Path(local_path).name}"


def branch_mount_path(run_id: str, local_path: str | Path) -> str:
    """That state's path in the learner's container."""
    return f"{WEIGHTS_MOUNT}/{run_id}/{branch_relpath(local_path)}"


# the learner


def make_jax_exporter(network_template, search_every: int = 10):
    """JIT-compiled JAX quantization (`export_native.NativeExporter`), ~0.16 s on GPU."""
    import equinox as eqx
    from export_native import NativeExporter

    exporter = NativeExporter(network_template, search_every=search_every)

    def export(network, nn_state, observations) -> bytes:
        params = eqx.filter(network, eqx.is_inexact_array)
        return exporter.export_bytes(params, nn_state, observations)

    return export


def load_exporter(spec: str, network=None):
    """--exporter: "jax" (default) or MODULE:FUNCTION."""
    if spec == "jax":
        if network is None:
            raise ValueError("jax exporter requires network template")
        return make_jax_exporter(network)
    module, _, name = spec.partition(":")
    if not name:
        raise ValueError(f"--exporter is jax or MODULE:FUNCTION, got {spec!r}")
    return getattr(importlib.import_module(module), name)


def random_positions(n: int, seed: int = 0, max_plies: int = 48):
    """(n, 8, 8, 2) observations of games from XOT openings played on by random legal moves,
    0 to `max_plies` of them: the first export's calibration, before any self-play."""
    import jax
    import jax.numpy as jnp
    import numpy as np
    from game import state_to_nn_input, step_fn
    from xot import load_xot, make_xot_init_fn

    init = make_xot_init_fn(load_xot(), 0.0)
    key, init_key = jax.random.split(jax.random.PRNGKey(seed))
    states, meta = jax.vmap(init)(jax.random.split(init_key, n))
    plies = jnp.asarray(np.random.default_rng(seed).integers(0, max_plies + 1, n))

    @jax.jit
    def play(states, meta, key, live):
        logits = jnp.where(meta.action_mask, 0.0, -1e9)
        new_states, new_meta = jax.vmap(step_fn)(
            states, jax.random.categorical(key, logits)
        )
        keep = live & ~meta.terminated

        def pick(new, old):
            return jnp.where(keep.reshape(-1, *[1] * (new.ndim - 1)), new, old)

        return jax.tree.map(pick, new_states, states), jax.tree.map(
            pick, new_meta, meta
        )

    for ply in range(max_plies):
        key, step_key = jax.random.split(key)
        states, meta = play(states, meta, step_key, ply < plies)
    return np.asarray(jax.vmap(state_to_nn_input)(states))


def learn_parser() -> argparse.ArgumentParser:
    """`learn`'s parser: train.py's flags (its own self-play, training, validation and logging
    ones, with its defaults) but those of self-play on the GPU, and the learner's own."""
    from train import DEFAULT_NET, add_selfplay_args, add_validation_args, epoch_list

    from core.monitoring import DEFAULT_URL

    parser = argparse.ArgumentParser(
        prog="modal_learner.py learn", description="Run the distributed learner."
    )
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--branch-from",
        default=None,
        metavar="PATH",
        help="a train.py saved state (state-<EPOCH>.npz, or a directory to take the newest "
        "from) to continue, unless the run has a learner state of its own to resume: its "
        "network, optimizer, weight averages, epoch and replay buffer (see Learner.branch). "
        "Its run's arguments are this one's defaults (see parent_defaults)",
    )
    where = parser.add_argument_group("volumes")
    where.add_argument(
        "--weights-volume",
        default=None,
        help=f"the Modal volume mounted at --weights-root (e.g. {WEIGHTS_VOLUME}); "
        "without, plain local directories",
    )
    where.add_argument("--shards-volume", default=None)
    where.add_argument("--weights-root", default=WEIGHTS_MOUNT)
    where.add_argument("--shards-root", default=SHARDS_MOUNT)
    net = parser.add_argument_group("network and training (train.py's)")
    net.add_argument("--net", default=DEFAULT_NET)
    net.add_argument(
        "--buffer-positions",
        type=int,
        default=1125 * 1024,
        help="the replay buffer's positions, a train.py run's --envs x --buffer (a branch's "
        "default: its parent's)",
    )
    net.add_argument(
        "--buffer-window",
        type=int,
        default=None,
        help="train on only the newest N of --buffer-positions (a branch's default: its "
        "parent's --buffer-window x --envs)",
    )
    net.add_argument("--train-batch", type=int, default=4096)
    net.add_argument("--train-steps", type=int, default=256)
    net.add_argument("--grad-accum", type=int, default=1)
    net.add_argument("--remat", action="store_true")
    net.add_argument("--train-dtype", default="bfloat16")
    net.add_argument("--lr", type=float, default=1e-3)
    net.add_argument("--optimizer", choices=["adamw", "sgd"], default="adamw")
    net.add_argument("--momentum", type=float, default=0.9)
    net.add_argument("--weight-decay", type=float, default=None)
    net.add_argument("--head-weight-decay", type=float, default=None)
    net.add_argument("--norm-weight-decay", type=float, default=0.0)
    net.add_argument("--decoupled-decay", action="store_true")
    net.add_argument("--grad-clip", type=float, default=5.0, metavar="MAX_NORM")
    net.add_argument("--revive-dead-every", type=int, default=5, metavar="N")
    net.add_argument("--value-weight", type=float, default=None)
    net.add_argument("--score-weight", type=float, default=None)
    net.add_argument("--tail-weight", type=float, default=1.0)
    net.add_argument("--average-epochs", type=float, default=4.0)
    net.add_argument("--average-norm-batches", type=int, default=32)
    net.add_argument(
        "--long-average-epochs",
        type=float,
        default=None,
        help="horizon of the shadow longer weight average (default: 4x --average-epochs "
        "with --noise-probe-every, as train.py; 0 for none); a branch carries the state's "
        "only with it",
    )
    ratio = parser.add_argument_group("ratio and schedule")
    ratio.add_argument("--passes-per-position", type=float, default=8.0)
    ratio.add_argument(
        "--max-backlog-positions",
        type=int,
        default=None,
        help="optional backlog cap to pause actors (default None: never pause actors)",
    )
    ratio.add_argument("--min-buffer-positions", type=int, default=None)
    ratio.add_argument("--ingest-poll-seconds", type=float, default=3.0)
    ratio.add_argument(
        "--bad-shard-after-s",
        type=float,
        default=120.0,
        metavar="S",
        help="give up on (and delete) a shard still unreadable S seconds after it was first "
        "listed; logged as dropped_shards",
    )
    ratio.add_argument("--publish-early-epochs", type=int, default=20)
    ratio.add_argument("--publish-every-epochs", type=int, default=1)
    ratio.add_argument("--publish-interval-s", type=float, default=None)
    ratio.add_argument("--calibration-positions", type=int, default=4096)
    ratio.add_argument("--idle-timeout-s", type=float, default=1800.0)
    ratio.add_argument("--exporter", default="jax")
    ratio.add_argument(
        "--sim-schedule",
        default="",
        metavar="EPOCH:SIMS[:FAST|:PROB:FAST],...",
        help="in-run self-play simulation schedule, e.g. 1780:4096:1024,1830:8192:2048 "
        "(actors hot-swap engines without container restarts; EPOCH:SIMS scales PCR fast "
        "sims proportionally if --playout-cap is active; EPOCH:SIMS:0 disables PCR)",
    )
    saves = parser.add_argument_group("saves (train.py's)")
    saves.add_argument("--save-weights-every", type=int, default=1)
    saves.add_argument("--save-raw-every", type=int, default=None)
    saves.add_argument(
        "--save-state-every",
        type=int,
        default=10,
        metavar="N",
        help="save the whole state every N epochs, the newest 2 kept, then delete the shards "
        "it covers: what a restarted learner resumes from (train.py's default is none)",
    )
    saves.add_argument(
        "--save-state-at",
        type=epoch_list,
        default=[],
        metavar="EPOCHS",
        help="also save it once these many epochs are done, kept, e.g. 150 or 50,150",
    )
    # self-play's settings, published to actors in control.json: train.py's own flags
    # (native CPU actors default to exact micro-solving at <= 12 empties, matching FlipSight)
    add_selfplay_args(parser, micro_solve_default=12)
    add_validation_args(parser)
    logs = parser.add_argument_group("logging (train.py's)")
    logs.add_argument("--name", default=None, help="the run's name (default --run-id)")
    logs.add_argument("--notes", default=None)
    where_logs = logs.add_mutually_exclusive_group()
    where_logs.add_argument(
        "--monitor", nargs="?", const=DEFAULT_URL, default=None, metavar="URL"
    )
    where_logs.add_argument(
        "--log-dir",
        default=None,
        metavar="DIR",
        help="log the run as files in DIR: metrics.jsonl, status and config.json (see "
        "core/monitoring/run_dir.py); a resumed learner appends to them",
    )
    logs.add_argument("--compile-cache", default=None)
    return parser


# donnager's exact solver's limit (its `MAX_EMPTIES`)
NATIVE_MAX_SOLVE_EMPTIES = 32
# a parent's arguments a branch doesn't take: its length, where it logged and kept its files,
# and its saves at its own epochs. A learner always saves states (see --save-state-every)
NOT_INHERITED = (
    "run_id",
    "epochs",
    "engine_set",
    "log_dir",
    "monitor",
    "name",
    "notes",
    "compile_cache",
    "branch_from",
    "save_state_at",
    "save_state_every",
    "sim_schedule",
    "openings_file",
    "weights_volume",
    "shards_volume",
    "weights_root",
    "shards_root",
)


def parent_defaults(parser: argparse.ArgumentParser, state: str) -> dict:
    """A parent state's run's arguments as `learn`'s defaults (see `NOT_INHERITED`). For a
    `train.py` state, translates its `--envs x --buffer` replay buffer into `--buffer-positions`
    (and `--buffer-window` likewise); a distributed learner state already records those."""
    from train import recorded_defaults

    from core.training.train import latest_state_path, read_state_meta

    recorded = read_state_meta(latest_state_path(state))["config"].get("args")
    if recorded is None:
        parser.error(f"--branch-from {state}: its state records no run arguments")
    recorded = {k: v for k, v in recorded.items() if k not in NOT_INHERITED}
    if recorded.get("long_average_epochs") is None:
        # recorded once resolved: none, which 0 asks for
        recorded["long_average_epochs"] = 0.0
    defaults = recorded_defaults(parser, recorded)
    if "envs" in recorded:
        envs = recorded["envs"]
        defaults["buffer_positions"] = envs * recorded["buffer"]
        if recorded.get("buffer_window") is not None:
            defaults["buffer_window"] = envs * recorded["buffer_window"]
    return defaults


def parse_learn_args(
    argv: list[str], branch_state: str | None = None
) -> argparse.Namespace:
    """`learn`'s arguments, checked: those train.py shares as train.py checks them, and that the
    native actors can play the self-play ones. With --branch-from, the parent run's arguments
    are the defaults (see `parent_defaults`), read from `branch_state` if given (e.g. the
    state's local path, where argv names its path in the learner's container)."""
    from train import check_selfplay_args, check_training_args

    parser = learn_parser()
    args = parser.parse_args(argv)
    state = branch_state if branch_state is not None else args.branch_from
    if state is not None:
        defaults = parent_defaults(parser, state)
        if args.move_temperature is not None:
            defaults.pop("sampling_moves", None)
            defaults.pop("value_gap_temperature", None)
        elif args.sampling_moves is not None or args.value_gap_temperature is not None:
            defaults.pop("move_temperature", None)
        parser.set_defaults(**defaults)
        args = parser.parse_args(argv)
    check_selfplay_args(parser, args)
    check_training_args(parser, args)
    if args.value_gap_temperature is not None:
        parser.error("--value-gap-temperature: native actors don't implement it")
    if args.solve_empties is not None and args.solve_empties > NATIVE_MAX_SOLVE_EMPTIES:
        parser.error(
            f"--solve-empties: actors solve at {NATIVE_MAX_SOLVE_EMPTIES} empty squares at most"
        )
    if args.buffer_window is not None and not (
        0 < args.buffer_window <= args.buffer_positions
    ):
        parser.error("--buffer-window is 1 to --buffer-positions positions")
    if args.save_state_every < 1:
        parser.error("--save-state-every must be positive")
    if args.sim_schedule:
        from core.distributed.contract import parse_sim_schedule, resolve_sim_schedule

        try:
            resolve_sim_schedule(
                search_config(args), parse_sim_schedule(args.sim_schedule)
            )
        except ValueError as err:
            parser.error(f"--sim-schedule: {err}")
    return args


def search_config(args: argparse.Namespace):
    """train.py's self-play arguments (`add_selfplay_args`) as the `SearchConfig` actors play."""
    from core.distributed.contract import SearchConfig

    cap, temperature = args.playout_cap, args.move_temperature
    return SearchConfig(
        sims=args.sims,
        pcr_prob=1.0 if cap is None else cap.full_probability,
        pcr_fast_sims=0 if cap is None else cap.fast_iterations,
        dirichlet_alpha=args.dirichlet_alpha,
        dirichlet_epsilon=args.dirichlet_epsilon,
        sampling_moves=20 if args.sampling_moves is None else args.sampling_moves,
        move_temperature=None
        if temperature is None
        else f"{temperature.early}:{temperature.late}:{temperature.halflife}:"
        f"{temperature.start}",
        forced_playouts=args.forced_playouts,
        policy_target=args.policy_target,
        prior_temperature=args.prior_temperature,
        fpu=str(args.fpu),
        root_fpu=None if args.root_fpu is None else str(args.root_fpu),
        standard_starts=args.standard_starts,
        s8r12_starts=args.s8r12_starts,
        openings_file=args.openings_file,
        solve_empties=0 if args.solve_empties is None else args.solve_empties,
        solve_stop_high=args.solve_stop_empties[0],
        solve_stop_low=args.solve_stop_empties[1],
        solve_balance_parity=args.solve_balance_parity,
        solve_past_labels=args.solve_past_labels,
        solve_exact=args.solve_exact,
        micro_solve_empties=args.micro_solve_empties,
        search_value=args.search_value,
        margin_tau=args.margin_tau,
    )


def make_transport(args: argparse.Namespace):
    from core.distributed.transport import LocalDirTransport, ModalVolumeTransport

    if args.weights_volume is None:
        return LocalDirTransport(args.run_id, args.weights_root, args.shards_root)
    import modal

    return ModalVolumeTransport(
        args.run_id,
        args.weights_root,
        args.shards_root,
        modal.Volume.from_name(args.weights_volume, version=2),
        modal.Volume.from_name(args.shards_volume or SHARDS_VOLUME, version=2),
    )


def learn(argv: list[str]) -> None:
    args = parse_learn_args(argv)
    from engine_set import DEFAULT_PATH as DEFAULT_ENGINE_SET
    from engine_set import MARGIN_BUCKETS
    from game import (
        PLAY_PRIOR_TEMPERATURE,
        SCORE_THRESHOLDS,
        SYMMETRY_TRANSFORM_FNS,
        episode_metrics,
        make_network,
        make_optimizer,
        make_position_groups,
    )
    from train import load_engine_set, record_args, use_compile_cache

    from core.distributed.learner import Learner, LearnerSettings, learner_trainer
    from core.monitoring import Monitor, RunDirMonitor
    from core.training.loss_fns import az_default_loss_fn
    from core.training.train import Validator
    from core.training.validation import ScoredPositionsValidator

    use_compile_cache(args.compile_cache)
    transport = make_transport(args)
    network, network_state = make_network(
        args.net, seed=args.seed, train_dtype=args.train_dtype, remat=args.remat
    )
    if args.search_value == "margin" and getattr(network, "score_bins", None) is None:
        learn_parser().error(
            "--search-value margin requires a network with score_head=margin in --net"
        )
    if args.value_weight == 0 and getattr(network, "score_bins", None) is None:
        learn_parser().error(
            "--value-weight 0 requires a network with score_head=margin in --net"
        )
    if args.tail_weight != 1.0 and getattr(network, "score_bins", None) is None:
        learn_parser().error(
            "--tail-weight requires a network with score_head=margin in --net"
        )
    if getattr(network, "value_head", None) == "none" and args.value_weight > 0:
        learn_parser().error("value_head=none has no value head; pass --value-weight 0")
    engine_set = load_engine_set(learn_parser(), args)
    # the network's own outputs only: searches (train.py's headroom probe) would hold up
    # training while every actor plays on
    validators: list[Validator] = []
    engine_validator = None
    if engine_set is not None:
        val_net = make_network(args.net, inference_dtype="float32")[0]
        engine_validator = ScoredPositionsValidator(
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
        validators.append(engine_validator)
    monitor = (
        RunDirMonitor(args.log_dir)
        if args.log_dir
        else Monitor(
            args.monitor,
            project="othello",
            name=args.name or args.run_id,
            notes=args.notes,
        )
        if args.monitor
        else None
    )
    trainer = learner_trainer(
        network,
        network_state,
        partial(
            az_default_loss_fn,
            value_weight=args.value_weight,
            score_weight=args.score_weight,
            tail_weight=args.tail_weight,
        ),
        make_optimizer(
            args.lr,
            args.weight_decay,
            sgd=args.optimizer == "sgd",
            momentum=args.momentum,
            decoupled=args.decoupled_decay,
            head_weight_decay=args.head_weight_decay,
            norm_weight_decay=args.norm_weight_decay,
        ),
        train_batch_size=args.train_batch,
        train_steps_per_epoch=args.train_steps,
        buffer_positions=args.buffer_positions,
        buffer_window=args.buffer_window,
        score_targets=getattr(network, "score_bins", None) is not None,
        data_transform_fns=SYMMETRY_TRANSFORM_FNS,
        validators=validators,
        ckpt_dir=str(transport.weights_local_path("checkpoints")),
        monitor=monitor,
        grad_accum_steps=args.grad_accum,
        grad_clip=args.grad_clip or None,
        average_epochs=args.average_epochs,
        average_norm_batches=args.average_norm_batches,
        long_average_epochs=args.long_average_epochs,
        average_probe_validator=engine_validator,
        average_probe_every=args.noise_probe_every,
        revive_dead_every=args.revive_dead_every,
        validate_every=max(args.validate_every, 1),
        score_thresholds=SCORE_THRESHOLDS,
        episode_metrics_fn=episode_metrics,
        data_positions=args.data_positions,
        position_groups=make_position_groups(),
        extra_config={"args": record_args(args)},
    )
    settings = LearnerSettings(
        num_epochs=args.epochs,
        passes_per_position=args.passes_per_position,
        max_backlog_positions=args.max_backlog_positions,
        min_buffer_positions=args.min_buffer_positions,
        ingest_poll_seconds=args.ingest_poll_seconds,
        publish_early_epochs=args.publish_early_epochs,
        publish_every_epochs=args.publish_every_epochs,
        publish_interval_s=args.publish_interval_s,
        calibration_positions=args.calibration_positions,
        save_weights_every=args.save_weights_every,
        save_raw_every=args.save_raw_every,
        save_state_every=args.save_state_every,
        save_state_at=frozenset(args.save_state_at),
        idle_timeout_s=args.idle_timeout_s,
        bad_shard_after_s=args.bad_shard_after_s,
        seed=args.seed,
    )
    from core.distributed.contract import parse_sim_schedule, resolve_sim_schedule

    search = search_config(args)
    schedule = resolve_sim_schedule(search, parse_sim_schedule(args.sim_schedule))
    Learner(
        trainer,
        transport,
        load_exporter(args.exporter, network=network),
        settings,
        search=search,
        search_schedule=schedule,
        initial_calibration=random_positions(args.calibration_positions, args.seed),
        branch_from=args.branch_from,
    ).run()


# Modal


def container_main(argv: list[str]) -> None:
    """The learner's container's entry point (in the image's own Python, which has only modal
    and uv): `learn` in the repo's environment, with JAX on the CPU in a container without a
    GPU. Only the standard library and subprocesses here: this function is shipped by
    value."""
    env = dict(os.environ)
    if shutil.which("nvidia-smi") is None:
        env["JAX_PLATFORMS"] = "cpu"
    subprocess.run(
        ["/src/.venv/bin/python", "examples/othello/modal_learner.py", "learn", *argv],
        cwd="/src",
        env=env,
        check=True,
    )


def main() -> None:
    commands = {"learn": learn}
    if len(sys.argv) < 2 or sys.argv[1] not in commands:
        sys.exit(f"usage: {sys.argv[0]} {{{','.join(commands)}}} ...")
    commands[sys.argv[1]](sys.argv[2:])


if __name__ == "__main__":
    main()
