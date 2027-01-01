"""Turns the state a run of the JAX code saved into one that a run here can start from, with its network,
optimizer and replay buffer:

    uv run --with zstandard==0.26.0 games/othello/convert_state.py state-1106.npz avg16/1105.eqx runs/old
    build/12x128 --dir runs/a --from runs/old --epochs 1200 --start-file starts.bin

It writes runs/old/state, as core/run.cuh does (Run::keep). The second file is the averaged network after
the state's last epoch, as the state has no statistics of its normalizations. It takes about 2 GB of memory.

What comes along exactly: the weights, AdamW's averages and its count of steps, the running statistics, the
averaged weights with theirs, how many epochs there were, and each position with its policy, legal moves,
result and margin, the oldest first. The run goes on by the last settings, where there is one here for
them; what there isn't is printed.

What doesn't:

- What the search thought a position was worth. It is tanh(margin / 6.5) there and the margin here, so it is
  turned back, which rounds it. Where it was rounded to 1 or -1 it is unknown now, NaN. Training doesn't
  use it.
- The games that were being played, the random numbers, and the second average, over more epochs, if there
  was one.
- The limit on a gradient's length, and dead channels started afresh. Neither did anything in the 1,106
  epochs this was written for: the longest gradient was 2.4, with a limit of 5, and no channel died.
"""

import io
import json
import sys
import zipfile
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import IO, Any

import numpy as np
from convert_checkpoint import MOMENTUM, PATTERNS, convert, read_arrays

VALUE_SCALE = 6.5  # discs
PIECE = 1 << 16  # positions, as core/replay.cuh saves them
AUX_LOSSES = 10  # of the auxiliary heads, their total among them (NUM_LOSS_SLOTS + 1, distill_aux.cuh)
# as core/README.md says, "Actors of your own"
SAMPLE = np.dtype(
    {
        "names": ["me", "opp", "policy", "legal", "result", "search_value", "margin"],
        "formats": ["<u8", "<u8", ("<f4", 65), ("u1", 9), "<f4", "<f4", "<f4"],
        "offsets": [0, 8, 16, 276, 288, 292, 296],
        "itemsize": 304,
    }
)
Tensors = dict[str, np.ndarray]
Order = tuple[list[str], list[str]]  # names of the weights, and of the normalizations


def in_order(tensors: Tensors) -> Order:
    """The names of the weights as the program keeps them, one after another, and those of the
    normalizations (12x128/layout.h). It compares the first with its own when it reads the state."""
    blocks = [f"b{i}" for i in range(sum(name.endswith(".rays.w") for name in tensors))]
    patterns = [f"patterns.{name}" for _, names in PATTERNS for name in names]
    parts = ("gates", "rays", "rays.pooled", "expand", "project")
    norms = ["stem", *(f"{b}.{part}" for b in blocks for part in parts), "final"]
    norms += ["policy", "pool", "value", "features", "patterns", "patterns.grid"]
    names = [f"{b}.{part}.w" for b in blocks for part in ("gates", "expand", "project")]
    names += ["policy.w", "pool.w", "value.w", "patterns.w"]
    parts = ("rays", "pool_add", "pool_scale")
    names += [f"{b}.{part}.w" for b in blocks for part in parts]
    names += ["stem.w", "parity", "orbits", "pool_linear.w", "square.w", "pass.b"]
    names += ["pass.w", "hidden.w", "hidden.b", "margin.w", "margin.b", "queries"]
    names += ["query_scales", "phase_add.w", "phase_scale.w"]
    names += [f"{p}.{part}" for part in ("w", "table") for p in patterns]
    names += [f"{norm}.{part}" for part in ("a", "b") for norm in norms]
    left = tensors.keys() - names - {f"{n}.{s}" for n in norms for s in ("mean", "var")}
    if left or names[0] not in tensors:
        raise ValueError(
            f"only a 12x128 with all its parts can go on, not one with {left}"
        )
    return names, norms


def flat(tensors: Tensors, names: list[str]) -> bytes:
    return b"".join(tensors[name].astype("<f4").tobytes() for name in names)


def tensor_list(tensors: Tensors, order: Order) -> str:
    """As Run writes it: a line for each, with where it is in the weights, means and variances."""
    names, norms = order
    size = sum(tensors[name].size for name in names)
    channels = sum(tensors[f"{norm}.mean"].size for norm in norms)
    rows, at = [], 0
    for name in names:
        rows.append((name, at))
        at += tensors[name].size
    at = size
    for norm in norms:
        rows += [(f"{norm}.mean", at), (f"{norm}.var", at + channels)]
        at += tensors[f"{norm}.mean"].size
    return "".join(
        " ".join(map(str, (name, at, *tensors[name].shape))) + "\n" for name, at in rows
    )


def settings_of(meta: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """The run's last settings by their names here, and what has none."""
    config, search = meta["config"], meta["search"]
    args, optimizer = config["args"], config["optimizer"]
    if search["search_value"] != "margin" or search["policy_target"] != "visits":
        raise ValueError("its search went by another value, or taught another policy")
    settings = {
        "epochs": meta["num_epochs"],
        "positions": round(config["distributed"]["epoch_positions"]),
        "passes": meta["passes_per_position"],
        "buffer": config["distributed"]["buffer_positions"],
        "buffer_half": 0,
        "batch": config["train_batch_size"],
        "learning_rate": optimizer["learning_rate"],
        "weight_decay": optimizer["weight_decay"],
        # it followed the other one, if it wasn't given
        "head_weight_decay": args["head_weight_decay"]
        if args["head_weight_decay"] is not None
        else optimizer["weight_decay"],
        "momentum": MOMENTUM,
        "average_epochs": meta["average_epochs"],
        "statistics_batches": config["average_norm_batches"],
        "full_share": search["pcr_prob"],
        "margin_weight": config["loss_fn"]["score_weight"],
        "start_file_share": round(1 - search["s8r12_starts"], 6),
        "solve_empties": search["solve_empties"],
        "solve_later": 0.5 if search["solve_balance_parity"] else 0,
        # it drew the number from above the low one
        "stop_low": min(search["solve_stop_low"] + 1, search["solve_stop_high"]),
        "stop_high": search["solve_stop_high"],
        "leaf_empties": search["micro_solve_empties"],
        "full_visits": search["sims"],
        "full_noise": search["dirichlet_epsilon"],
        "full_noise_alpha": search["dirichlet_alpha"],
        "fast_visits": search["pcr_fast_sims"],
        "fast_noise": 0,
    }
    for kind in ("full", "fast"):
        settings[f"{kind}_prior_temperature"] = search["prior_temperature"]
        settings[f"{kind}_value_scale"] = search["margin_tau"]
    # early:late:halflife:start. It counted moves from the standard position, where a start of 12 discs is
    # 8 moves in: from `start` 8 on the temperature is the same with as many discs on the board. Only a
    # start with white to move was a move further, 9
    first, last, halflife, start = 0.0, 0.0, 8.0, 8
    if search["move_temperature"]:
        first, last, halflife, start = map(float, search["move_temperature"].split(":"))
    if start != 8 or search["sampling_moves"]:
        raise ValueError("its moves were drawn in a way that isn't there here")
    settings |= {
        "temperature_start": first,
        "temperature_end": last,
        "temperature_halflife": halflife,
    }

    missing = []
    if search["openings_file"]:
        name = Path(search["openings_file"]).name
        missing.append(f"start_file: give it, {name} by start_file.py")
    if norms := args["norm_weight_decay"]:
        missing.append(f"norm_weight_decay {norms}: scales have no decay here")
    if clip := config["grad_clip"]:
        missing.append(f"grad_clip {clip}: a longer gradient isn't shortened here")
    if config["revive_dead_every"]:
        missing.append("revive_dead_every: dead channels aren't started afresh here")
    if meta.get("long_average_epochs"):
        missing.append(
            f"long_average_epochs {meta['long_average_epochs']}: one average here"
        )
    return settings, missing


def positions(get: Callable[[str], np.ndarray]) -> np.ndarray:
    """The replay buffer's, the oldest first, as the program keeps them."""

    def column(number: int) -> np.ndarray:
        return get(f"buffer_state.{number}")[0]

    there = column(9) & column(10)  # populated, and of a game that ended
    oldest = int(get("buffer_state.0")[0])  # where the next one would go
    order = np.roll(np.arange(len(there)), -oldest)
    order = order[there[order]]
    out = np.zeros(len(order), SAMPLE)

    player = column(6)[order]
    rows = np.arange(len(order))
    out["result"] = column(2)[order][rows, player]  # each player's
    out["margin"] = column(8)[order][rows, player]
    value = column(7)[order].astype(np.float64)
    known = np.abs(value) < 1
    out["search_value"] = np.where(
        known, VALUE_SCALE * np.arctanh(np.where(known, value, 0)), np.nan
    )
    discs = np.packbits(
        column(5)[order].reshape(-1, 64, 2), axis=1, bitorder="little"
    ).transpose(0, 2, 1)
    discs = np.ascontiguousarray(discs).view("<u8")[:, :, 0]
    out["me"], out["opp"] = discs[:, 0], discs[:, 1]
    legal = column(4)[order]
    out["legal"] = np.packbits(legal, axis=1, bitorder="little")
    out["policy"] = column(3)[order]
    check_samples(out)
    return out


def check_samples(samples: np.ndarray) -> None:
    """Raises ValueError if a position can't be trained on."""
    margin, policy = samples["margin"], samples["policy"]
    legal = np.unpackbits(samples["legal"], axis=1, count=65, bitorder="little") > 0
    for what, wrong in {
        "a margin that isn't known, odd or over 64": ~(np.abs(margin) <= 64)
        | (margin % 2 != 0),
        "a result that isn't its margin's": np.sign(margin) != samples["result"],
        "two discs on a square": samples["me"] & samples["opp"] != 0,
        "a policy that isn't one": np.abs(policy.sum(1) - 1) > 1e-3,
        "a policy for an illegal move": ((policy != 0) & ~legal).any(1),
    }.items():
        if wrong.any():
            raise ValueError(f"{wrong.sum()} positions have {what}")


class State:
    """Writes what core/files.h's StateFile reads: each array after its name and size."""

    def __init__(self, file: IO[bytes]):
        self.file = file

    def add(self, name: str, data: bytes) -> None:
        self.file.write(f"{name}, {len(data)} bytes".encode().ljust(64, b"\0") + data)

    def number(self, name: str, kind: str, *values: float) -> None:
        self.add(name, np.array(values, kind).tobytes())

    def text(self, name: str, text: str) -> None:
        self.number("size of a text", "<u8", len(text.encode()))
        self.add(name, text.encode())


def write_state(
    file: IO[bytes],
    settings: dict[str, Any],
    epoch: int,
    steps: int,
    trained: Tensors,
    moments: tuple[Tensors, Tensors],
    average: Tensors,
    samples: np.ndarray,
    order: Order | None = None,
    auxiliary: Tensors | None = None,
) -> None:
    """As Run::keep, up to where one that starts from it stops reading. Without an `order` the network is a 12x128.

    `auxiliary` is a .aux file of distill/: what the auxiliary heads have learned.
    """
    names, norms = order = order or in_order(trained)
    means, variances = ([f"{norm}.{s}" for norm in norms] for s in ("mean", "var"))
    state = State(file)
    text = "".join(
        f"{name} {np.format_float_positional(value, trim='-') if isinstance(value, float) else value}\n"
        for name, value in settings.items()
    )
    state.text("the flags it was given", "")
    state.text("the settings", text)
    state.text("`live` as last read", "")
    state.text("the epoch's metrics so far", "")
    state.text("the network's tensors", tensor_list(trained, order))
    state.number("sizes of the logs", "<u8", 0, 0)
    state.number("epoch", "<i4", epoch)
    state.number("whether it has begun", "u1", 0)
    state.number("owed", "<f8", 0)
    state.number("random", "<u8", 0)
    state.number("the epoch's new positions", "<u8", 0)
    state.add("them", b"")
    state.number("numbers its steps reported", "<u8", 0)
    state.add("those", b"")
    state.number("trainer's steps", "<i8", steps)
    state.add("weights", flat(trained, names))
    state.add("mean gradients", flat(moments[0], names))
    state.add("mean squares", flat(moments[1], names))
    # zeros at first, which the program divides out by the steps
    share = 1 - MOMENTUM**steps
    running = {name: trained[name] * share for name in means + variances}
    state.add("running means", flat(running, means))
    state.add("running variances", flat(running, variances))
    state.add("average", flat(average, names))
    state.add("average's means", flat(average, means))
    state.add("average's variances", flat(average, variances))
    state.number("positions", "<i4", len(samples))
    for i in range(0, len(samples), PIECE):
        state.add("some of them", samples[i : i + PIECE].tobytes())
    if auxiliary is None:
        return
    # As AuxHeadBank::keep (distill_aux.cuh), and then what Auxiliary::keep (12x128/auxiliary.cuh) has of an epoch's steps
    heads = [name for name in auxiliary if not name.endswith((".mean_gradient", ".mean_square"))][1:]  # fmt: skip
    state.number("auxiliary heads' steps", "<i8", *map(int, auxiliary["aux.steps"]))
    for what, kind in {
        "weights": "",
        "mean gradients": ".mean_gradient",
        "mean squares": ".mean_square",
    }.items():
        names = [name + kind for name in heads]
        state.add(f"auxiliary {what}", flat(auxiliary, names))
    state.number("steps of this epoch", "<i4", 0)
    state.number("their losses' sums", "<f8", *[0] * AUX_LOSSES)


def convert_state(
    get: Callable[[str], np.ndarray], averaged: list[np.ndarray], file: IO[bytes]
) -> Iterator[str]:
    """Writes the state whose arrays `get` gives to `file`. Yields what there is to say."""
    meta = json.loads(str(get("meta")))
    leaves = {part: [row[0] for row in rows] for part, rows in meta["leaves"].items()}

    def arrays(start: str) -> list[np.ndarray]:
        return [
            get(f"train_state.{i}")
            for i, name in enumerate(leaves["train_state"])
            if name.startswith(start)
        ]

    statistics = arrays(".nn_state")
    # a gradient's averages lie as the weights do
    trained, mean, square = (
        convert(arrays(start) + statistics)[1]
        for start in (
            ".params.",
            ".opt_state.inner_state[0].mu.",
            ".opt_state.inner_state[0].nu.",
        )
    )
    counts = {
        int(n) for n in arrays(".step") + arrays(".opt_state.inner_state[0].count")
    }
    counts |= {int(n) for n in statistics[::3]}
    steps = counts.pop()
    if counts:
        raise ValueError(
            f"the optimizer and the normalizations count other steps: {steps}, {counts}"
        )
    for i, name in enumerate(leaves["average"]):
        if not np.array_equal(get(f"average.{i}"), averaged[i]):
            raise ValueError(f"the averaged network isn't the state's: {name} differs")
    settings, missing = settings_of(meta)
    samples = positions(get)
    write_state(
        file,
        settings,
        meta["epoch"],
        steps,
        trained,
        (mean, square),
        convert(averaged)[1],
        samples,
    )
    unknown = int(np.isnan(samples["search_value"]).sum())
    yield (
        f"{meta['epoch']} epochs, {steps} steps and {len(samples)} positions, the search's value"
        f" of {unknown} of them unknown"
    )
    yield "its last settings: " + ", ".join(f"{k} {v:g}" for k, v in settings.items())
    yield from (f"not here: {line}" for line in missing)


def reader(path: str) -> Callable[[str], np.ndarray]:
    """Gives the state's arrays, each an .npy that is compressed on its own."""
    # not a dependency of the project, as only this needs it
    import zstandard  # pyright: ignore[reportMissingImports]

    archive = zipfile.ZipFile(path)

    def get(name: str) -> np.ndarray:
        with archive.open(f"{name}.npy.zst") as packed:
            data = zstandard.ZstdDecompressor().stream_reader(packed).read()
        return np.load(io.BytesIO(data), allow_pickle=False)

    return get


def main() -> None:
    if len(sys.argv) != 4:
        sys.exit(f"usage: {sys.argv[0]} STATE.npz AVERAGE.eqx OUT_DIRECTORY")
    source, average, out = sys.argv[1], sys.argv[2], Path(sys.argv[3])
    out.mkdir(parents=True, exist_ok=True)
    aside = out / "state.part"
    try:
        with open(aside, "wb") as file:
            for line in convert_state(reader(source), read_arrays(average), file):
                print(line)
        aside.replace(out / "state")
    except ValueError as error:
        sys.exit(f"{source}: {error}")
    finally:
        aside.unlink(missing_ok=True)
    print(f"{out / 'state'}: {(out / 'state').stat().st_size / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
