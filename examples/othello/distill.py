"""Trains a network on another run's games, with no self-play: supervised on the search policies
in a saved training state's replay buffer (see `Trainer.save_state`), and on a value target of the
game's outcome, the search's value stored with each position, the value a teacher network gives it
(see the `values` command), or a mix of the outcome and one of those.

    uv run examples/othello/distill.py values --teacher 37.eqx --teacher-net NET \\
        --data state-188.npz state-3.npz --out teacher-values
    uv run examples/othello/distill.py train --data state-188.npz --heldout state-3.npz \\
        --net resnet:4x64,pool_every=2,heads=pooled,pool_channels=16 \\
        --value-source teacher --value-target-q 1 --teacher-values teacher-values \\
        --ckpt-dir runs/student --monitor --notes "does a student learn from its teacher?"

--data and --heldout also take a dataset's directory (see teacher_dataset.py): --data trains on
its training games, --heldout measures on its held-out ones, full searches' positions only unless
--all-positions, and --min-empties/--max-empties narrow both.

    uv run examples/othello/distill.py train --data DATASET --heldout DATASET \\
        --net resnet:4x64,pool_every=2,heads=pooled,pool_channels=16 --ckpt-dir runs/student

Its checkpoints load with `game.load_checkpoint`, like train.py's.

How much a network can still learn from a run's games: --init-from starts from the run's
checkpoint, and --heldout-envs holds out some of --data's own games (its last environments')
in place of --heldout. Where the held-out loss stops falling while the trained-on probe's
keeps falling, more passes over these games only memorize them:

    uv run examples/othello/distill.py train --data state-1800.npz --heldout-envs 64 \\
        --init-from avg4/1740.eqx --net NET --lr 2.5e-5 --lr-final 2.5e-5 \\
        --weight-decay 0.0125 --passes 20 --eval-every 1
"""

import argparse
import dataclasses
import json
import os
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax
from game import (
    SYMMETRY_TRANSFORM_FNS,
    WEIGHT_DECAY,
    load_checkpoint,
    make_network,
    make_optimizer,
)
from teacher_dataset import column, load_rows, select

from core.memory.replay_memory import BaseExperience, transform_randomly
from core.monitoring import DEFAULT_URL, Monitor
from core.networks.utils import apply_nn
from core.training.loss_fns import az_default_loss_fn

# positions evaluated at once when measuring a network, not training it
EVAL_BATCH = 4096
# a dataset's positions the `values` command loads at once
VALUES_CHUNK = 1 << 20


def load_positions(path: str, environments: np.ndarray | None = None) -> BaseExperience:
    """The positions of a saved training state's replay buffer that can be sampled, in a fixed
    order, as host arrays with one leading dimension; with `environments` (bool, one per
    self-play environment), only those environments' games'."""
    with np.load(path) as saved:
        meta = json.loads(str(saved["meta"]))
        index = {
            leaf[0]: i for i, leaf in enumerate(meta["leaves"]["collection_state"])
        }

        def leaf(name: str) -> np.ndarray:
            return saved[f"collection_state.{index['.buffer_state' + name]}"]

        valid = leaf(".populated") & leaf(".has_reward")
        if environments is not None:
            valid &= environments[:, None]
        # the optional fields (e.g. `score`) only from a buffer that stores them
        fields: dict[str, Any] = {
            field.name: leaf(f".buffer.{field.name}")[valid]
            for field in dataclasses.fields(BaseExperience)
            if f".buffer_state.buffer.{field.name}" in index
        }
        return BaseExperience(**fields)


def state_environments(path: str) -> int:
    """How many self-play environments a saved training state's replay buffer has."""
    with np.load(path) as saved:
        meta = json.loads(str(saved["meta"]))
        index = [leaf[0] for leaf in meta["leaves"]["collection_state"]].index(
            ".buffer_state.populated"
        )
        return len(saved[f"collection_state.{index}"])


def load_data(
    path: str, heldout: bool, args
) -> tuple[BaseExperience, np.ndarray | None]:
    """The positions of --data or --heldout: a saved state's (see `load_positions`), or of a
    dataset's directory, its training games' (or held-out games') rows with the filters of
    `args`, and which rows (None for a state)."""
    if not os.path.isdir(path):
        return load_positions(path), None
    rows = select(
        path,
        heldout,
        full_only=not args.all_positions,
        min_empties=args.min_empties,
        max_empties=args.max_empties,
    )
    print(
        f"{path}: {len(rows)} {'held-out' if heldout else 'training'} positions",
        flush=True,
    )
    return load_rows(path, rows), rows


def outcomes(positions: BaseExperience) -> np.ndarray:
    """Each position's game outcome for the player to move, z."""
    return np.asarray(positions.reward)[
        np.arange(len(positions.reward)), positions.cur_player_id
    ]


@eqx.filter_jit
def _evaluate(net, nn_state, batch: BaseExperience) -> tuple[jax.Array, jax.Array]:
    """Each position's policy KL, scored as in `az_default_loss_fn`, and value."""
    (logits, value), _ = apply_nn(net, nn_state, batch.observation_nn)
    logits = jnp.where(batch.policy_mask, logits, jnp.finfo(jnp.float32).min)
    targets = batch.policy_weights
    entropy = -jnp.where(targets > 0, targets * jnp.log(targets), 0.0).sum(-1)
    return optax.softmax_cross_entropy(logits, targets) - entropy, value.reshape(-1)


def measure(
    network, params, positions: BaseExperience, teacher_values: np.ndarray | None = None
) -> tuple[dict[str, float], np.ndarray]:
    """How a network does on positions, in inference mode: the KL divergence from their search
    policies to its policy, and its value's MSE against the outcome and (if given) the teacher's
    values.

    Returns:
        (metrics, the network's value of each position)
    """
    nn_params, nn_state = params
    net = eqx.nn.inference_mode(eqx.combine(nn_params, network))
    kls, values = [], []
    for start in range(0, len(positions.reward), EVAL_BATCH):
        indices = np.arange(start, min(start + EVAL_BATCH, len(positions.reward)))
        kl, value = _evaluate(
            net,
            nn_state,
            jax.tree.map(lambda x, i=indices: jnp.asarray(x[i]), positions),
        )
        kls.append(np.asarray(kl))
        values.append(np.asarray(value))
    value = np.concatenate(values)
    metrics = {
        "policy_kl": float(np.concatenate(kls).mean()),
        "value_mse_z": float(((value - outcomes(positions)) ** 2).mean()),
    }
    if teacher_values is not None:
        metrics["value_mse_teacher"] = float(((value - teacher_values) ** 2).mean())
    return metrics, value


def with_value_source(
    positions: BaseExperience, source: str, teacher_values: np.ndarray | None
) -> BaseExperience:
    """`positions` with the value `az_default_loss_fn` mixes into its target (`search_value`) taken
    from `source`: "root", the value stored with the position, or "teacher"."""
    if source == "root":
        return positions
    if teacher_values is None:
        raise ValueError("the teacher value source needs teacher values")
    return replace(positions, search_value=teacher_values)


def with_value_target(batch: BaseExperience, value_target_q: float) -> BaseExperience:
    """`batch` with each position's outcome for the player to move, z, replaced by its mix with
    the position's stored value q, (1 - value_target_q) * z + value_target_q * q: the value
    target `az_default_loss_fn` trains on."""
    if not value_target_q:
        return batch
    rows = jnp.arange(batch.reward.shape[0])
    z = batch.reward[rows, batch.cur_player_id]
    mixed = (1 - value_target_q) * z + value_target_q * batch.search_value
    return replace(
        batch,
        reward=batch.reward.at[rows, batch.cur_player_id].set(
            mixed.astype(batch.reward.dtype)
        ),
    )


def make_train_step(optimizer, value_target_q: float):
    """One supervised step on a batch, under a random symmetry for each position; the loss is
    self-play training's (see `az_default_loss_fn`) on a value target of z mixed with q (see
    `with_value_target`), so the steps differ only in their data."""

    @eqx.filter_jit
    def step(params, static, nn_state, opt_state, positions, indices, key):
        batch = jax.tree.map(lambda x: x[indices], positions)
        batch = transform_randomly(key, batch, SYMMETRY_TRANSFORM_FNS)
        batch = with_value_target(batch, value_target_q)
        grad_fn = eqx.filter_value_and_grad(az_default_loss_fn, has_aux=True)
        (_, (metrics, nn_state)), grads = grad_fn(
            eqx.combine(params, static), nn_state, batch
        )
        updates, opt_state = optimizer.update(grads, opt_state, params)
        return optax.apply_updates(params, updates), nn_state, opt_state, metrics

    return step


def train(
    network,
    nn_state,
    positions: BaseExperience,
    heldout: BaseExperience,
    heldout_teacher: np.ndarray | None,
    *,
    passes: int,
    batch_size: int,
    lr: float,
    lr_final: float,
    weight_decay: float,
    value_target_q: float,
    seed: int,
    warmup_steps: int = 0,
    eval_every: int,
    train_probe_size: int,
    ckpt_dir: Path | None,
    log=print,
):
    """Trains `network` for `passes` passes over `positions`, with self-play training's optimizer,
    its learning rate decaying from `lr` to `lr_final` along a cosine.
    Each `eval_every` passes, and after the last, it measures the network on `heldout` and on a
    probe of `train_probe_size` of the positions it trains on, whose gap to `heldout` shows
    memorisation, and saves a checkpoint to `ckpt_dir`.

    Returns:
        (params, nn_state): the trained parameters and network state
    """
    steps_per_pass = len(positions.reward) // batch_size
    if steps_per_pass < 1:
        raise ValueError(
            f"{len(positions.reward)} positions are too few for batches of {batch_size}"
        )
    total_steps = passes * steps_per_pass
    schedule = (
        lr
        if lr_final == lr
        else optax.cosine_decay_schedule(
            lr, decay_steps=max(total_steps, 1), alpha=lr_final / lr
        )
    )
    optimizer = make_optimizer(schedule, weight_decay)
    if warmup_steps:
        # a fresh Adam's first steps move every weight by about lr, whatever its gradient:
        # from a trained network, ramp the updates up instead
        optimizer = optax.chain(
            optimizer,
            optax.scale_by_schedule(optax.linear_schedule(0.0, 1.0, warmup_steps)),
        )
    params, static = eqx.partition(network, eqx.is_inexact_array)
    opt_state = optimizer.init(params)
    step = make_train_step(optimizer, value_target_q)
    on_device = jax.tree.map(jnp.asarray, positions)
    rng = np.random.default_rng(seed)
    key = jax.random.PRNGKey(seed)
    probe_size = min(train_probe_size, len(positions.reward))
    probe_indices = rng.choice(len(positions.reward), probe_size, replace=False)
    probe = jax.tree.map(lambda x: x[probe_indices], positions)
    if ckpt_dir is not None:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    train_metrics: dict[str, jax.Array] = {}

    def measured() -> dict[str, float]:
        model = (params, nn_state)
        return {
            f"heldout_{name}": value
            for name, value in measure(network, model, heldout, heldout_teacher)[
                0
            ].items()
        } | {
            f"probe_{name}": value
            for name, value in measure(network, model, probe)[0].items()
        }

    # where it starts: from a checkpoint (--init-from), what more passes change
    log(0, measured() | {"minutes": 0.0})
    for done in range(passes):
        order = rng.permutation(len(positions.reward))
        for i in range(steps_per_pass):
            key, step_key = jax.random.split(key)
            indices = jnp.asarray(order[i * batch_size : (i + 1) * batch_size])
            params, nn_state, opt_state, train_metrics = step(
                params, static, nn_state, opt_state, on_device, indices, step_key
            )
        finished = done + 1
        if finished % eval_every and finished != passes:
            continue
        model = (params, nn_state)
        metrics = measured()
        metrics |= {
            f"train_{name}": float(value) for name, value in train_metrics.items()
        }
        metrics["minutes"] = (time.time() - started) / 60
        log(finished, metrics)
        if ckpt_dir is not None:
            eqx.tree_serialise_leaves(ckpt_dir / f"{finished}.eqx", model)
    return params, nn_state


def values_command(args) -> None:
    """Computes a teacher's value of each state's positions, into `args.out`."""
    network, params = load_checkpoint(args.teacher, args.teacher_net)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for path in args.data:
        if os.path.isdir(path):
            # a dataset's every row, in chunks
            count = len(column(path, "game"))
            parts = [
                measure(
                    network,
                    params,
                    load_rows(path, np.arange(start, min(start + VALUES_CHUNK, count))),
                )
                for start in range(0, count, VALUES_CHUNK)
            ]
            values = np.concatenate([part[1] for part in parts])
            np.save(teacher_values_path(out, path), values)
            print(json.dumps({"dataset": path, "positions": count}), flush=True)
            continue
        positions = load_positions(path)
        metrics, values = measure(network, params, positions)
        np.save(teacher_values_path(out, path), values)
        z = outcomes(positions)
        print(
            json.dumps(
                {
                    "state": path,
                    "positions": len(z),
                    **{f"teacher_{name}": value for name, value in metrics.items()},
                    "root_value_mse_z": float(
                        ((positions.search_value - z) ** 2).mean()
                    ),
                    "teacher_mse_root": float(
                        ((values - positions.search_value) ** 2).mean()
                    ),
                }
            ),
            flush=True,
        )


def teacher_values_path(directory: Path, state: str) -> Path:
    """Where the `values` command keeps a teacher's values of a state's positions: named by the
    state's run directory and file, so that one directory can hold several runs' states."""
    state_path = Path(state.rstrip("/"))
    return directory / f"{state_path.parent.name}-{state_path.stem}.npy"


def train_command(args) -> None:
    if args.heldout_envs:
        if args.heldout is not None or os.path.isdir(args.data) or args.teacher_values:
            raise SystemExit(
                "--heldout-envs holds out games of a saved state's --data, in place of "
                "--heldout, without --teacher-values"
            )
        envs = np.arange(state_environments(args.data))
        held = envs >= len(envs) - args.heldout_envs
        positions, data_rows = load_positions(args.data, ~held), None
        heldout, heldout_rows = load_positions(args.data, held), None
    elif args.heldout is None:
        raise SystemExit("train needs --heldout or --heldout-envs")
    else:
        positions, data_rows = load_data(args.data, False, args)
        heldout, heldout_rows = load_data(args.heldout, True, args)
    if args.heldout_size < len(heldout.reward):
        chosen = np.random.default_rng(0).choice(
            len(heldout.reward), args.heldout_size, replace=False
        )
        heldout = jax.tree.map(lambda x: x[chosen], heldout)
    else:
        chosen = np.arange(len(heldout.reward))
    teacher_values = heldout_teacher = None
    if args.teacher_values is not None:
        directory = Path(args.teacher_values)
        teacher_values = np.load(teacher_values_path(directory, args.data))
        if data_rows is not None:
            teacher_values = teacher_values[data_rows]
        assert args.heldout is not None
        heldout_teacher = np.load(teacher_values_path(directory, args.heldout))
        if heldout_rows is not None:
            heldout_teacher = heldout_teacher[heldout_rows]
        heldout_teacher = heldout_teacher[chosen]
    positions = with_value_source(positions, args.value_source, teacher_values)
    network, nn_state = make_network(
        args.net,
        seed=args.seed,
        inference_dtype="float32",
        train_dtype=args.train_dtype,
    )
    if args.init_from is not None:
        params, static = eqx.partition(network, eqx.is_inexact_array)
        with open(args.init_from, "rb") as f:
            params, nn_state = eqx.tree_deserialise_leaves(f, (params, nn_state))
        network = eqx.combine(params, static)
    monitor = (
        Monitor(args.monitor, project="othello", name=args.name, notes=args.notes)
        if args.monitor
        else None
    )
    if monitor is not None:
        monitor.start(config={"args": vars(args)}, total=args.passes)

    def log(finished: int, metrics: dict[str, float]) -> None:
        print(f"pass {finished}: {json.dumps(metrics)}", flush=True)
        if monitor is not None:
            monitor.log(finished, metrics)

    try:
        train(
            network,
            nn_state,
            positions,
            heldout,
            heldout_teacher,
            passes=args.passes,
            batch_size=args.batch,
            lr=args.lr,
            lr_final=args.lr_final,
            weight_decay=args.weight_decay,
            warmup_steps=args.warmup_steps,
            value_target_q=args.value_target_q,
            seed=args.seed,
            eval_every=args.eval_every,
            train_probe_size=args.heldout_size,
            ckpt_dir=Path(args.ckpt_dir) if args.ckpt_dir else None,
            log=log,
        )
    except BaseException as e:
        if monitor is not None:
            monitor.finish("stopped" if isinstance(e, KeyboardInterrupt) else "crashed")
        raise
    if monitor is not None:
        monitor.finish()


def main():
    parser = argparse.ArgumentParser(
        description="Trains a network on the games in a saved training state."
    )
    commands = parser.add_subparsers(dest="command", required=True)

    values = commands.add_parser(
        "values", help="compute a teacher's value of positions"
    )
    values.add_argument("--teacher", required=True, help="the teacher's checkpoint")
    values.add_argument("--teacher-net", required=True, help="the teacher's --net")
    values.add_argument(
        "--data",
        nargs="+",
        required=True,
        help="saved training states, or datasets' directories (every row of each)",
    )
    values.add_argument("--out", required=True, help="directory to write the values to")
    values.set_defaults(run=values_command)

    fit = commands.add_parser("train", help="train a network on a state's positions")
    fit.add_argument(
        "--data",
        required=True,
        help="the saved training state to learn from, or a dataset's directory (its training "
        "games)",
    )
    fit.add_argument(
        "--heldout",
        default=None,
        help="a saved training state of games the network and teacher never trained on, or "
        "a dataset's directory (its held-out games)",
    )
    fit.add_argument(
        "--heldout-envs",
        type=int,
        default=0,
        metavar="N",
        help="instead of --heldout, hold out the games of --data's last N self-play "
        "environments (a saved state's): whole games, so none of their outcomes is trained on",
    )
    fit.add_argument(
        "--init-from",
        default=None,
        metavar="CKPT",
        help="start from this checkpoint of a --net network (e.g. train.py's), rather than "
        "from scratch",
    )
    fit.add_argument(
        "--all-positions",
        action="store_true",
        help="of a dataset, fast searches' positions too, not only full ones'",
    )
    fit.add_argument(
        "--min-empties",
        type=int,
        default=0,
        help="of a dataset, positions with at least these",
    )
    fit.add_argument(
        "--max-empties",
        type=int,
        default=64,
        help="of a dataset, positions with at most these",
    )
    fit.add_argument("--heldout-size", type=int, default=100_000)
    fit.add_argument("--net", required=True, help="the network, as train.py's --net")
    fit.add_argument(
        "--value-target-q",
        type=float,
        default=0.0,
        help="weight of --value-source in the value target, the rest being the game's outcome",
    )
    fit.add_argument("--value-source", choices=("root", "teacher"), default="root")
    fit.add_argument(
        "--teacher-values",
        default=None,
        help="the `values` command's directory: needed with --value-source teacher, else "
        "just reported against",
    )
    fit.add_argument("--passes", type=int, default=32, help="passes over the positions")
    fit.add_argument("--batch", type=int, default=4096, help="samples per step")
    fit.add_argument("--lr", type=float, default=1e-3)
    fit.add_argument("--lr-final", type=float, default=1e-4)
    fit.add_argument("--weight-decay", type=float, default=WEIGHT_DECAY)
    fit.add_argument(
        "--warmup-steps",
        type=int,
        default=0,
        help="ramp the updates up from 0 over this many steps (from a trained --init-from)",
    )
    fit.add_argument("--train-dtype", default="bfloat16")
    fit.add_argument("--seed", type=int, default=0)
    fit.add_argument("--eval-every", type=int, default=2, help="in passes")
    fit.add_argument("--ckpt-dir", default=None)
    fit.add_argument("--name", default=None, help="the run's name on the server")
    fit.add_argument("--notes", default=None, help="what the run tests and why")
    fit.add_argument(
        "--monitor",
        nargs="?",
        const=DEFAULT_URL,
        default=None,
        metavar="URL",
        help=f"log to a seaglass server (default {DEFAULT_URL})",
    )
    fit.set_defaults(run=train_command)

    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
