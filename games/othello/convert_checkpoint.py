"""Turns a checkpoint of the JAX code, <epoch>.eqx, into a file of weights (core/files.h):

    python3 games/othello/convert_checkpoint.py runs/a/avg4/199.eqx a.weights

It holds the network of games/othello or of games/othello/12x128, of any size, with or without the
latter's gated layers, pattern tables and margin head with attention. Which one it is follows from the
arrays' shapes, and a network that isn't one of these is refused. A run's avg<n>/ has the averaged
weights, which play, and its raw/ the trained ones.

A checkpoint is numpy arrays one after another, without names: the network's, in the order of
`network_arrays`, then for each normalization the batches it has seen and its running mean and
variance.
"""

import math
import os
import sys
from collections.abc import Iterator
from itertools import pairwise

import numpy as np

HEAD, POOLED, TAPS, HIDDEN = 32, 64, 57, 256  # shared.cuh and the layouts
GATES, MIXED, ORBITS, MARGINS, QUERIES, PHASES = 8, 16, 10, 65, 4, 6
WIDE = 16
PATTERNS = [  # by length, as JAX keeps them in one array: patterns.cuh's names
    (7, ["diagonal7"]),
    (8, ["inner2x4", "diagonal8", "centre2x4", "edge8", "edge2x4"]),
    (9, ["corner3x3", "inner3x3"]),
]
# what the arrays don't say, so that another choice would go unnoticed
MOMENTUM = 0.9
ASSUMED = f"bn_momentum={MOMENTUM}"
ASSUMED_RAYS = ", value_pool_norm_eps=1e-3, scan_axis_gates=1"
ASSUMED_PHASES = ", phases from 4 to 54 discs"

Row = tuple[str, tuple[int, ...], str | list[str]]


def norm(jax: str, channels: int, ours: str) -> list[Row]:
    return [
        (f"{jax}.weight", (channels,), f"{ours}.a"),
        (f"{jax}.bias", (channels,), f"{ours}.b"),
    ]


def network_arrays(
    blocks: int, c: int, rays: bool, gated: bool, patterned: bool, attentive: bool
) -> Iterator[Row]:
    """A checkpoint's arrays in order: JAX's name, the shape, and the name here. Several names
    share an array's rows evenly. `rays` is the network of 12x128/, the others are its parts."""
    yield "stem_conv.weight", (c, 2, 3, 3), "stem.w"
    yield from norm("stem_norm", c, "stem")
    if patterned:
        for i, (n, names) in enumerate(PATTERNS):
            tables = [f"patterns.{name}.table" for name in names]
            yield f"stem_extra.tables[{i}]", (len(names) * 3**n, WIDE), tables
        for i, (n, names) in enumerate(PATTERNS):  # transposed: see `convert`
            matrices = [f"patterns.{name}.w" for name in names]
            yield f"stem_extra.proj[{i}]", (len(names), WIDE, n * WIDE), matrices
        yield from norm("stem_extra.grid_norm", WIDE, "patterns.grid")
        yield "stem_extra.out_conv.weight", (c, WIDE, 1, 1), "patterns.w"
        yield from norm("stem_extra.out_norm", c, "patterns")
    if rays:
        yield "parity_bias", (c,), "parity"
        yield "orbit_bias", (ORBITS * c,), "orbits"
    hidden = c if gated else 2 * c  # what a block's second layer takes
    for i in range(blocks):
        jax, ours = f"blocks[{i}]", f"b{i}"
        yield (
            f"{jax}.dw.weight",
            (c, TAPS),
            f"{ours}.rays.w" if rays else f"{ours}.dw.w",
        )
        if rays:
            yield f"{jax}.dw.gate_conv.weight", (GATES, c, 1, 1), f"{ours}.gates.w"
            yield from norm(f"{jax}.dw.gate_norm", GATES, f"{ours}.gates")
        yield from norm(f"{jax}.norm", c, f"{ours}.rays" if rays else f"{ours}.dw")
        yield f"{jax}.expand.weight", (2 * c, c, 1, 1), f"{ours}.expand.w"
        yield from norm(f"{jax}.expand_norm", 2 * c, f"{ours}.expand")
        if rays:
            shape = (hidden, 2 * MIXED)
            yield f"{jax}.pool_linear.weight", shape, f"{ours}.pool_add.w"
            yield f"{jax}.pool_gamma.weight", shape, f"{ours}.pool_scale.w"
        yield f"{jax}.project.weight", (c, hidden, 1, 1), f"{ours}.project.w"
        yield from norm(f"{jax}.project_norm", c, f"{ours}.project")
    yield from norm("final_norm", c, "final")
    yield "heads.policy_conv.weight", (HEAD, c, 1, 1), "policy.w"
    yield from norm("heads.policy_norm", HEAD, "policy")
    yield "heads.policy_pool_conv.weight", (HEAD, c, 1, 1), "pool.w"
    yield from norm("heads.policy_pool_norm", HEAD, "pool")
    yield "heads.policy_pool_linear.weight", (HEAD, POOLED), "pool_linear.w"
    yield "heads.policy_square_conv.weight", (1, HEAD, 1, 1), "square.w"
    yield "heads.pass_linear.weight", (1, POOLED), "pass.w"
    yield "heads.pass_linear.bias", (1,), "pass.b"
    yield "heads.value_conv.weight", (HEAD, c, 1, 1), "value.w"
    yield from norm("heads.value_norm", HEAD, "value")
    features = POOLED
    if attentive:
        features += QUERIES * HEAD
        yield "heads.value_attn_q", (QUERIES, HEAD), "queries"
        yield "heads.value_attn_log_scale", (QUERIES,), "query_scales"
    if rays:
        yield from norm("heads.value_pool_norm", features, "features")
    yield "heads.value_hidden.weight", (HIDDEN, features), "hidden.w"
    yield "heads.value_hidden.bias", (HIDDEN,), "hidden.b"
    if attentive:
        yield "heads.value_phase_gamma", (HIDDEN, PHASES), "phase_scale.w"
        yield "heads.value_phase_bias", (HIDDEN, PHASES), "phase_add.w"
    if rays:
        yield "heads.score_linear.weight", (MARGINS, HIDDEN), "margin.w"
        yield "heads.score_linear.bias", (MARGINS,), "margin.b"
    else:
        yield "heads.value_linear.weight", (1, HIDDEN), "value_out.w"
        yield "heads.value_linear.bias", (1,), "value_out.b"


def read_arrays(path: str) -> list[np.ndarray]:
    arrays = []
    with open(path, "rb") as file:
        size = os.fstat(file.fileno()).st_size
        while file.tell() < size:
            if file.read(6) != b"\x93NUMPY":
                raise ValueError("this isn't a checkpoint, which is <epoch>.eqx")
            file.seek(-6, os.SEEK_CUR)
            arrays.append(np.load(file, allow_pickle=False))
    return arrays


def convert(arrays: list[np.ndarray]) -> tuple[str, dict[str, np.ndarray]]:
    """What the network is, and its tensors by the names here."""
    shapes = [a.shape for a in arrays]
    if len(shapes) < 4 or shapes[0][1:] != (2, 3, 3):
        raise ValueError("this isn't a checkpoint of an Othello network")
    c = shapes[0][0]
    # up to the first normalization's count of batches
    end = shapes.index(()) if () in shapes else len(shapes)
    found = shapes[:end]
    if ((HEAD, POOLED), (HEAD,)) in pairwise(found):  # policy_pool_linear's own offset
        raise ValueError(
            "the network was saved before December 2026, with offsets that later ones don't have. "
            "None of those fits the networks here"
        )
    if (3, HIDDEN) in found:
        raise ValueError(
            "the network has a head for win, draw and loss, value_head=wdl, which those here don't"
        )
    rays, patterned = (GATES, c, 1, 1) in found, found[3] == (3**7, WIDE)
    if patterned and found[9:10] != [(WIDE,)]:  # after 3 tables and 3 matrices
        raise ValueError(
            "the network has pattern tables without a normalization before their last matrix, "
            "grid_norm. Those here have it, as without it the tables' signal can fade in a long run"
        )
    gated, attentive = (c, 2 * MIXED) in found, (QUERIES, HEAD) in found
    blocks = found.count((c, TAPS))
    rows = list(network_arrays(blocks, c, rays, gated, patterned, attentive))
    for i in range(max(len(rows), end)):
        name, wanted, _ = rows[i] if i < len(rows) else ("nothing", None, "")
        if i >= end or found[i] != wanted:
            raise ValueError(
                f"array {i} is {found[i] if i < end else 'missing'}, where the network here that is "
                f"nearest has {name}{'' if wanted is None else f', {wanted}'}"
            )

    tensors: dict[str, np.ndarray] = {}
    for (jax, _, ours), array in zip(rows, arrays):
        if array.dtype != np.float32:
            raise ValueError(f"{jax} is {array.dtype}, not float32")
        if jax.startswith("stem_extra.proj"):
            array = array.transpose(0, 2, 1)
        if jax == "orbit_bias":
            array = array.reshape(ORBITS, c)
        if array.shape[2:] == (1, 1):  # a 1x1 convolution
            array = array[:, :, 0, 0]
        if isinstance(ours, str):
            tensors[ours] = array
        else:
            parts = array if array.ndim == 3 else np.split(array, len(ours))
            tensors.update(zip(ours, parts))

    # the running statistics start at 0, so they fall short by momentum^batches
    norms = [name.removesuffix(".a") for name in tensors if name.endswith(".a")]
    statistics = {}
    if len(arrays) != end + 3 * len(norms):
        raise ValueError(
            f"{len(arrays) - end} arrays follow the weights, where {len(norms)} normalizations "
            "have 3 each"
        )
    for i, name in enumerate(norms):
        batches, *running = arrays[end + 3 * i : end + 3 * i + 3]
        shape = tensors[f"{name}.a"].shape
        if batches.shape or batches < 1 or any(a.shape != shape for a in running):
            raise ValueError(
                f"the running statistics of {name} aren't what was expected"
            )
        statistics[name] = np.array(running) / (1 - MOMENTUM ** int(batches))
    if patterned:  # last here
        for name in ("patterns", "patterns.grid"):
            statistics[name] = statistics.pop(name)
    mean, var = np.concatenate(list(statistics.values()), axis=1)

    if rays:  # the pooled channels' offsets are trained, the others' are 0
        for i in range(blocks):
            for s in "ab":
                both = tensors.pop(f"b{i}.rays.{s}")
                tensors[f"b{i}.rays.{s}"] = both[:-MIXED]
                tensors[f"b{i}.rays.pooled.{s}"] = both[-MIXED:]
    tensors |= {"statistics.mean": mean, "statistics.var": var}
    for name, values in tensors.items():
        if not np.isfinite(values).all():
            raise ValueError(f"{name} has numbers that aren't finite")
    parts = ["gated layers"] * gated + ["pattern tables"] * patterned
    parts += ["attention and phases"] * attentive
    what = f"{blocks}x{c} of games/othello{'/12x128' if rays else ''}"
    if parts:
        what += f", with {', '.join(parts)}"
    what += f"\nnot in the file, taken to be {ASSUMED}{ASSUMED_RAYS * rays}{ASSUMED_PHASES * attentive}"
    return what, tensors


def write_weights(path: str, tensors: dict[str, np.ndarray]) -> None:
    head = "".join(
        " ".join([name, *map(str, values.shape)]) + "\n"
        for name, values in tensors.items()
    )
    with open(path + ".part", "wb") as file:
        file.write(head.encode() + b"\n")
        file.writelines(values.astype("<f4").tobytes() for values in tensors.values())
    os.replace(path + ".part", path)


def main() -> None:
    if len(sys.argv) != 3:
        sys.exit(f"usage: {sys.argv[0]} CHECKPOINT.eqx OUT.weights")
    source, out = sys.argv[1:]
    try:
        what, tensors = convert(read_arrays(source))
    except ValueError as error:
        sys.exit(f"{source}: {error}")
    write_weights(out, tensors)
    count = sum(math.prod(t.shape) for t in tensors.values())
    print(f"{out}: {what}\n{len(tensors)} tensors, {count} numbers")


if __name__ == "__main__":
    main()
