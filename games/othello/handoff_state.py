"""Makes a state that self-play can start from out of a network trained offline (distill/) and positions of datasets:

    uv run games/othello/handoff_state.py --weights runs/d/weights/final.weights \\
        --data flipsight:0.45:ood,ggs:0.55 --out runs/handoff
    build/12x128 --dir runs/a --from runs/handoff --epochs 180

It writes `state` in --out, as core/run.cuh does (Run::keep). In it are:

- The network, as both the trained weights and their average, with its normalizations' statistics. Any network
  will do, as the order of its tensors is that of the file. The program that starts from it must be of the same.
- No gradients' averages, and no steps of the optimizer. With steps counted AdamW would take the zeros for real
  averages, and its first updates would be three times too long.
- The auxiliary heads that distill trained beside the network, if --weights has such a file, final.aux, beside it, or
  from --aux. They go on by their own gradients' averages, where a run of the 12x128 has their weights over 0 (--aux-...).
- The epoch, 100 by default. The averaged weights look back over no more than 1 + epoch / 10 epochs, so a run from
  epoch 0 begins without an average. --epochs counts these too.
- Deep positions of the datasets, each at most once, in random order: the oldest leave the replay buffer first, so
  the share of each dataset stays the same while self-play's positions take over.
- The settings of SETTINGS, which the run starts with unless its own flags say otherwise.

--data is as distill's: folders or files, each with a share and with which games are used, by the position they start
at (opening_filter.h). Every game of the last --holdout-shards files of a folder stays out, as in distill.
"""

import argparse
import math
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np
from convert_state import SAMPLE, Order, Tensors, check_samples, write_state
from dataset import Games
from flipsight_eval.reachability import classify_opening, is_flipsight_opening

BUFFER = 2_211_840  # positions, the 12x128 runs'
FILTERS: dict[str, Callable[[str], bool]] = {
    "all": lambda _: True,
    "ood": lambda category: category != "in_dist",
    "hard_ood": lambda category: category == "hard_ood",
    "soft_ood": lambda category: category == "soft_ood",
    "in_dist": lambda category: category == "in_dist",
    "non_flipsight": lambda _: True,
}
# Run #1791's, where they aren't the program's defaults
SETTINGS: dict[str, int | float] = {
    "buffer_half": 0,
    "learning_rate": 5e-5,
    "weight_decay": 0.025,
    "head_weight_decay": 0.15,
    "average_epochs": 8.0,
    "full_visits": 1024,
    "fast_visits": 256,
    "opening_share": 0.5,
    "temperature_start": 0.5,
    "temperature_end": 0.05,
}


def read_tensors(path: Path) -> Tensors:
    head, found, data = path.read_bytes().partition(b"\n\n")
    if not found:
        raise ValueError(f"{path} isn't a file of weights")
    tensors: Tensors = {}
    at = 0
    for name, *dims in map(str.split, head.decode().splitlines()):
        shape = [int(d) for d in dims]
        size = 4 * math.prod(shape)
        if at + size > len(data):
            raise ValueError(f"{path} is cut short")
        tensors[name] = np.frombuffer(data, "<f4", size // 4, at).reshape(shape)
        at += size
    if at != len(data):
        raise ValueError(f"{path} is longer than its tensors")
    for name, values in tensors.items():
        if not np.isfinite(values).all():
            raise ValueError(f"{path}: {name} has a number that isn't finite")
    return tensors


def read_weights(path: Path) -> tuple[Tensors, Order]:
    """A .weights file's tensors, and their order, which must be the one that programs write."""
    tensors = read_tensors(path)

    # Where a tensor is among the weights follows from this order, the network's own (file_tensors)
    names = [name for name in tensors if not name.endswith((".mean", ".var"))]
    norms = [name[:-2] for name in names if name.endswith(".a")]
    statistics = [f"{norm}.{kind}" for norm in norms for kind in ("mean", "var")]
    if [*tensors] != names + statistics:
        raise ValueError(
            f"{path} has its tensors in another order than training programs write them in"
        )
    for name in statistics:
        if tensors[name].shape != tensors[f"{name.rpartition('.')[0]}.a"].shape:
            raise ValueError(f"{path}: {name} isn't of the size of its scale")
    return tensors, (names, norms)


def read_aux(path: Path) -> Tensors:
    """A .aux file's tensors: the heads' steps, their weights, and both averages of the gradients of those."""
    tensors = read_tensors(path)
    steps, *others = tensors or [""]
    third = len(others) // 3
    names = others[:third]
    kinds = ("", ".mean_gradient", ".mean_square")
    if steps != "aux.steps" or others != [name + kind for kind in kinds for name in names]:  # fmt: skip
        raise ValueError(f"{path} isn't a file of auxiliary heads")
    return tensors


@dataclass
class Source:
    path: Path
    share: float
    filter: str = "all"


def number(text: str) -> float | None:
    try:
        value = float(text)
    except ValueError:
        return None
    return value if math.isfinite(value) else None


def parse_data(spec: str) -> list[Source]:
    """As distill/dataset_loader.h's parse_data_specs. The shares add up to 1."""
    sources = []
    for item in filter(None, spec.split(",")):
        rest, share, kind = item, 1.0, "all"
        before, colon, last = item.rpartition(":")
        if colon and last in FILTERS:
            rest, kind = before, last
        elif colon and number(last) is None:
            ratio = before.rpartition(":")[2] if ":" in before else ""
            if number(ratio) is not None and not Path(item).expanduser().exists():
                raise ValueError(
                    f'unknown opening filter "{last}" in --data {item}: it is one of {", ".join(FILTERS)}'
                )
        before, colon, last = rest.rpartition(":")
        ratio = number(last) if colon else None
        if ratio is not None:
            rest, share = before, ratio
        if share <= 0:
            raise ValueError(f"the share of {item} must be over 0")
        sources.append(Source(Path(rest).expanduser(), share, kind))
    if not sources:
        raise ValueError("--data names no dataset")
    total = sum(source.share for source in sources)
    for source in sources:
        source.share /= total
    return sources


def shards(path: Path, holdout: int) -> list[Path]:
    """Its files but for the last `holdout`, which stay out of training."""
    files = sorted(path.glob("*.games")) if path.is_dir() else [path]
    if not files or not files[0].is_file():
        raise ValueError(f"there are no .games files in {path}")
    if holdout >= len(files):
        raise ValueError(
            f"{path} has {len(files)} files, and {holdout} are to stay out"
        )
    return files[: len(files) - holdout]


@cache
def category(me: int, opp: int) -> str:
    return classify_opening(me, opp).category


def candidates(file: Games, kind: str) -> np.ndarray:
    """The deep positions of the games that the filter keeps."""
    if kind == "all":
        return file.deep
    starts = np.stack([file["me"][file.first], file["opp"][file.first]], 1).tolist()
    if kind == "non_flipsight":
        kept = np.array([not is_flipsight_opening(*start) for start in starts], bool)
    else:
        kept = np.array([FILTERS[kind](category(*start)) for start in starts], bool)
    return file.deep[kept[file.game[file.deep]]]


def samples_of(file: Games, rows: np.ndarray) -> np.ndarray:
    """Positions as self-play keeps them: Sample in core/game.h."""
    out = np.zeros(len(rows), SAMPLE)
    for name in ("me", "opp", "margin", "search_value"):
        out[name] = file[name][rows]
    out["result"] = np.sign(out["margin"])
    visits = file.dense("visits", rows).astype("f8")
    out["policy"] = visits / visits.sum(1, keepdims=True)
    legal = np.asarray(file["legal"][rows], "<u8")
    out["legal"][:, :8] = legal.view("u1").reshape(-1, 8)
    out["legal"][:, 8] = legal == 0  # the pass
    check_samples(out)
    return out


def draw(
    sources: list[Source], count: int, holdout: int, rng: np.random.Generator
) -> np.ndarray:
    """`count` different positions in random order, of each source as many as its share."""
    ends = np.cumsum([source.share for source in sources])
    quotas = np.diff(np.rint(ends / ends[-1] * count).astype(int), prepend=0)
    out = np.zeros(count, SAMPLE)
    places = np.split(rng.permutation(count), np.cumsum(quotas)[:-1])
    for source, quota, place in zip(sources, quotas.tolist(), places):
        files = shards(source.path, holdout)
        sizes = [len(candidates(Games(path), source.filter)) for path in files]
        if quota > sum(sizes):
            raise ValueError(
                f"{source.path} ({source.filter}) has {sum(sizes)} deep positions, and its share is {quota}"
            )
        picks = np.sort(rng.choice(sum(sizes), quota, replace=False))
        begins = np.cumsum([0, *sizes])
        cuts = np.searchsorted(picks, begins)
        for i, path in enumerate(files):
            own = picks[cuts[i] : cuts[i + 1]] - begins[i]
            if len(own):
                file = Games(path)
                rows = candidates(file, source.filter)[own]
                out[place[cuts[i] : cuts[i + 1]]] = samples_of(file, rows)
        print(
            f"{source.path} ({source.filter}): {quota} of {sum(sizes)} deep positions, from {len(files)} files;"
            f" {holdout} left out",
            flush=True,
        )
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Makes a state that self-play can start from, for --from"
    )
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--aux", type=Path, help="else the .aux beside --weights, if any")  # fmt: skip
    parser.add_argument("--data", help="dirA:0.45:ood,dirB:0.55")
    parser.add_argument("--out", type=Path, required=True, help="a folder")
    parser.add_argument("--buffer", type=int, default=BUFFER, help="positions, or 0")
    parser.add_argument("--holdout-shards", type=int, default=4, help="of each source")
    parser.add_argument("--epoch", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    for name, value in SETTINGS.items():
        flag = "--" + name.replace("_", "-")
        parser.add_argument(flag, type=type(value), default=value)
    args = parser.parse_args(argv)
    if min(args.buffer, args.holdout_shards, args.epoch, args.seed) < 0:
        parser.error("--buffer, --holdout-shards, --epoch and --seed can't be below 0")
    if args.buffer and not args.data:
        parser.error("--data is needed to fill the buffer")

    try:
        tensors, order = read_weights(args.weights)
        beside = args.weights.with_suffix(".aux")
        aux = args.aux or (beside if beside.exists() else None)
        auxiliary = read_aux(aux) if aux else None
        samples = np.zeros(0, SAMPLE)
        if args.buffer:
            rng = np.random.default_rng(args.seed)
            sources = parse_data(args.data)
            samples = draw(sources, args.buffer, args.holdout_shards, rng)
    except (OSError, ValueError) as error:
        raise SystemExit(str(error)) from error
    settings = {
        "epochs": args.epoch,  # so a run must say how many more
        "buffer": max(args.buffer, BUFFER),
        **{name: getattr(args, name) for name in SETTINGS},
    }
    zeros = {name: np.zeros_like(tensors[name]) for name in order[0]}
    args.out.mkdir(parents=True, exist_ok=True)
    state, aside = args.out / "state", args.out / "state.part"
    try:
        with open(aside, "wb") as file:
            write_state(
                file, settings, args.epoch, 0, tensors, (zeros, zeros), tensors,
                samples, order, auxiliary,
            )  # fmt: skip
        aside.replace(state)
    finally:
        aside.unlink(missing_ok=True)
    print(f"auxiliary heads: {aux or 'none'}")
    print(f"{state}: {state.stat().st_size / 1e6:.0f} MB, {len(samples)} positions")
    print(f"a run from it is at epoch {args.epoch}: --epochs counts those too")


if __name__ == "__main__":
    main()
