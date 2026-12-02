"""Converts a ConvNeXt network's checkpoint or saved state from the layout before the offsets'
cleanup to the one since, computing the same function:

- a ConvNeXt block's pooling bias, under its expand norm, and the pooled policy head's pooling bias
  lost their own offsets, which only doubled the learning rate of their sum with the norm's: each
  is added into that norm's (`expand_norm`, `policy_norm`)
- a gated scan's gate offset went the same way, into its gate norm's
- offsets that a BatchNorm after them cancels are frozen (see `azresnet.frozen_offset`): a
  block's norm's, but for its pooled channels', when its expand norm is a BatchNorm, and the last
  block's project norm's under a BatchNorm final norm. Those that drifted in training are zeroed
  here, and the running means of the BatchNorms that cancel them moved to match, which inference
  uses. Their optimizer moments are zeroed too.

    uv run examples/othello/convert_bias_layout.py OLD/avg4/799.eqx NEW/avg4/799.eqx --net SPEC
    uv run examples/othello/convert_bias_layout.py OLD/state-800.npz NEW/state-800.npz

A saved state names its network; a checkpoint needs --net. A saved state's weight averages have
no BatchNorm statistics of their own to move: training computes theirs again from the replay
buffer (see --average-norm-batches), which takes out the zeroed offsets exactly.
"""

import os

# a CPU script: JAX would otherwise take the GPU's memory
if __name__ == "__main__":
    os.environ.setdefault("JAX_PLATFORMS", "cpu")

import argparse
import json
import shutil
import zipfile
from typing import Any

import equinox as eqx
import jax
import numpy as np
import zstandard
from game import make_network
from gated_scan import GatedScan

from core.networks.azresnet import AZResnet, PooledHeads, PreActConvNeXt
from core.training.train import STATE_ZSTD_LEVEL, STATE_ZSTD_THREADS, SavedState

# the parts of a saved state that hold networks: the train state's parameters (with their
# BatchNorm statistics) and optimizer moments, and the weight averages
NETWORK_PARTS = ("train_state", "average", "long_average")


def removed_offsets(network: AZResnet) -> list[tuple[str, str, str]]:
    """Lists the offsets the old layout had that `network`'s lacks: each one's path below the
    network (as `jax.tree_util.keystr` writes them), the path of the offset it's added into, and
    the path of the array it followed in the old layout's order of leaves."""
    removed = []
    for i, block in enumerate(network.blocks):
        if not isinstance(block, PreActConvNeXt):
            continue
        b = f".blocks[{i}]"
        if isinstance(block.dw, GatedScan):
            removed.append(
                (
                    f"{b}.dw.gate_offset",
                    f"{b}.dw.gate_norm.bias",
                    f"{b}.dw.gate_norm.bias",
                )
            )
        if block.pool_linear is not None and block.pool_linear.bias is None:
            removed.append(
                (
                    f"{b}.pool_linear.bias",
                    f"{b}.expand_norm.bias",
                    f"{b}.pool_linear.weight",
                )
            )
    heads = network.heads
    if isinstance(heads, PooledHeads) and heads.policy_pool_linear.bias is None:
        removed.append(
            (
                ".heads.policy_pool_linear.bias",
                ".heads.policy_norm.bias",
                ".heads.policy_pool_linear.weight",
            )
        )
    return removed


def frozen_offsets(network: AZResnet) -> list[tuple[str, int]]:
    """Lists the offsets `network` freezes (see the module's docstring): each one's path below the
    network, and how many of its first channels are frozen."""
    frozen = []
    for i, block in enumerate(network.blocks):
        if isinstance(block, PreActConvNeXt) and isinstance(
            block.expand_norm, eqx.nn.BatchNorm
        ):
            channels = block.expand.in_channels
            assert isinstance(channels, int)
            frozen.append((f".blocks[{i}].norm.bias", channels - block.pool_channels))
    last = network.blocks[-1] if network.blocks else None
    if (
        isinstance(network.final_norm, eqx.nn.BatchNorm)
        and isinstance(last, PreActConvNeXt)
        and last.project_norm is not None
    ):
        channels = last.project.out_channels
        assert isinstance(channels, int)
        frozen.append(
            (f".blocks[{len(network.blocks) - 1}].project_norm.bias", channels)
        )
    return frozen


def paths(tree: Any, prefix: str = "") -> list[str]:
    """The paths of `tree`'s leaves, in order, each after `prefix`."""
    return [
        prefix + jax.tree_util.keystr(path)
        for path, _ in jax.tree_util.tree_flatten_with_path(tree)[0]
    ]


def moved_means(static: AZResnet, params: Any, state: eqx.nn.State) -> eqx.nn.State:
    """Moves the running mean of each BatchNorm that cancels a frozen offset of `params` (see
    `frozen_offsets`) by what that offset adds to its input, so that with the offset zeroed it
    normalizes as before, in inference too. The running means start at 0 and are debiased (see
    `azresnet.inference_affine`), so the move is scaled as they are."""
    net = eqx.combine(params, static)

    def moved(state, bn: eqx.nn.BatchNorm, shift: np.ndarray) -> eqx.nn.State:
        assert bn.batch_counter is not None and bn.batch_state_index is not None
        steps = int(state.get(bn.batch_counter))
        mean, var = state.get(bn.batch_state_index)
        debias = 1 - bn.momentum**steps if steps else 1.0
        mean = np.asarray(mean, np.float64) - shift * debias
        return state.set(bn.batch_state_index, (mean.astype(np.float32), var))

    for block in net.blocks:
        if isinstance(block, PreActConvNeXt) and isinstance(
            block.expand_norm, eqx.nn.BatchNorm
        ):
            kept = block.expand.in_channels - block.pool_channels
            weight = np.asarray(block.expand.weight, np.float64)[:, :kept, 0, 0]
            bias = np.asarray(block.norm.bias, np.float64)[:kept]
            state = moved(state, block.expand_norm, weight @ bias)
    last = net.blocks[-1] if net.blocks else None
    if (
        isinstance(net.final_norm, eqx.nn.BatchNorm)
        and isinstance(last, PreActConvNeXt)
        and last.project_norm is not None
    ):
        shift = np.asarray(last.project_norm.bias, np.float64)
        state = moved(state, net.final_norm, shift)
    return state


def convert_leaves(
    leaves: dict[str, np.ndarray],
    network: AZResnet,
    network_state: eqx.nn.State,
    params: tuple[str, ...],
    states: dict[str, str],
) -> dict[str, np.ndarray]:
    """Converts a tree's leaves, by path, from the old layout to `network`'s. Below each prefix of
    `params` lies a copy of the network's parameters: the removed offsets are added into theirs
    there, and dropped elsewhere (an optimizer's moments, which were equal in each pair: so were
    their gradients). `states` maps some of those prefixes to the prefix of their BatchNorm
    statistics, laid out as `network_state`, whose running means are moved (see `moved_means`).
    Then the frozen offsets are zeroed in every copy."""
    out = dict(leaves)
    for gone, into, _ in removed_offsets(network):
        for path in [p for p in leaves if p.endswith(gone)]:
            prefix = path[: -len(gone)]
            value = out.pop(path)
            if prefix in params:
                out[prefix + into] = out[prefix + into] + value
    template = eqx.filter(network, eqx.is_inexact_array)
    static = eqx.filter(network, eqx.is_inexact_array, inverse=True)
    for prefix, state_prefix in states.items():
        values = [out[p] for p in paths(template, prefix)]
        tree = jax.tree.unflatten(jax.tree.structure(template), values)
        state_paths = paths(network_state, state_prefix)
        state = jax.tree.unflatten(
            jax.tree.structure(network_state), [out[p] for p in state_paths]
        )
        state = moved_means(static, tree, state)
        moved = map(np.asarray, jax.tree.leaves(state))
        out.update(zip(state_paths, moved, strict=True))
    for suffix, channels in frozen_offsets(network):
        for path in [p for p in out if p.endswith(suffix)]:
            out[path] = np.asarray(out[path]).copy()
            out[path][:channels] = 0
    return out


def load_network(net: str) -> tuple[AZResnet, eqx.nn.State]:
    """Makes the network `net` names, and its state, as templates of the new layout."""
    network, state = make_network(net)
    assert isinstance(network, AZResnet)
    return network, state


def read_leaves(path: str) -> list[np.ndarray]:
    """Reads every array of a checkpoint, in order (see `eqx.tree_serialise_leaves`)."""
    leaves = []
    with open(path, "rb") as f:
        size = os.fstat(f.fileno()).st_size
        while f.tell() < size:
            leaves.append(np.load(f))
    return leaves


def convert_checkpoint(src: str, dst: str, net: str) -> None:
    """Converts a checkpoint, (parameters, network state) (see `Trainer.save_weights`), of the
    network `net` names."""
    network, state = load_network(net)
    template = (eqx.filter(network, eqx.is_inexact_array), state)
    new = list(zip(paths(template), jax.tree.leaves(template), strict=True))
    old: list[tuple[str, tuple[int, ...]]] = []
    removed = removed_offsets(network)
    for path, leaf in new:
        old.append((path, leaf.shape))
        for gone, into, after in removed:
            if path == "[0]" + after:
                old.append(("[0]" + gone, dict(new)["[0]" + into].shape))
    arrays = read_leaves(src)
    if [a.shape for a in arrays] != [shape for _, shape in old]:
        raise ValueError(
            f"{src} doesn't hold this network in the old layout: {len(arrays)} arrays, "
            f"{len(old)} expected"
        )
    leaves = convert_leaves(
        {path: a for (path, _), a in zip(old, arrays, strict=True)},
        network,
        state,
        params=("[0]",),
        states={"[0]": "[1]"},
    )
    if list(leaves) != [path for path, _ in new]:
        raise AssertionError("the converted arrays don't make this network's layout")
    with open(dst + ".tmp", "wb") as f:
        eqx.tree_serialise_leaves(
            f, jax.tree.unflatten(jax.tree.structure(template), list(leaves.values()))
        )
    os.replace(dst + ".tmp", dst)


def convert_state(src: str, dst: str, net: str | None) -> None:
    """Converts a saved state (see `Trainer.save_state`): its networks' arrays, and their
    descriptions in its metadata. The other arrays, the replay buffer's and the games', are
    copied as they are, still compressed."""
    compressor = zstandard.ZstdCompressor(
        level=STATE_ZSTD_LEVEL, threads=STATE_ZSTD_THREADS
    )
    with (
        SavedState(src) as saved,
        zipfile.ZipFile(dst + ".tmp", "w", allowZip64=True) as out,
    ):
        meta = json.loads(str(saved["meta"]))
        network, state = load_network(net or meta["config"]["args"]["net"])

        def write(name: str, x: np.ndarray) -> None:
            with (
                out.open(f"{name}.npy.zst", "w", force_zip64=True) as entry,
                compressor.stream_writer(entry, closefd=False) as stream,
            ):
                np.lib.format.write_array(stream, np.asarray(x), allow_pickle=False)

        template = paths(eqx.filter(network, eqx.is_inexact_array))
        for part in NETWORK_PARTS:
            if part not in meta["leaves"]:
                continue
            trained = part == "train_state"
            prefix = ".params" if trained else ""
            described = meta["leaves"][part]
            leaves = convert_leaves(
                {p: saved[f"{part}.{i}"] for i, (p, _, _) in enumerate(described)},
                network,
                state,
                params=(prefix,),
                states={prefix: ".nn_state"} if trained else {},
            )
            kept = [p for p in leaves if not trained or p.startswith(".params")]
            if kept != [prefix + p for p in template]:
                raise AssertionError(
                    f"the converted {part} isn't this network's layout"
                )
            meta["leaves"][part] = [
                [p, list(np.shape(x)), str(np.asarray(x).dtype)]
                for p, x in leaves.items()
            ]
            for i, x in enumerate(leaves.values()):
                write(f"{part}.{i}", x)
        # written compressed whatever the source's entries were (format 3's are plain .npy)
        rewritten = ["meta", *(p for p in NETWORK_PARTS if p in meta["leaves"])]
        for info in saved.zip.infolist():
            if info.filename.split(".")[0] in rewritten:
                continue
            with (
                saved.zip.open(info) as entry,
                out.open(info.filename, "w", force_zip64=True) as copy,
            ):
                shutil.copyfileobj(entry, copy, 1 << 20)
        write("meta", np.array(json.dumps(meta, default=str)))
    os.replace(dst + ".tmp", dst)


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("src", help="a checkpoint (.eqx) or saved state (.npz)")
    parser.add_argument("dst")
    parser.add_argument(
        "--net", help="the network's spec (a saved state names its own)"
    )
    args = parser.parse_args()
    if os.path.abspath(args.src) == os.path.abspath(args.dst):
        parser.error("write the converted copy elsewhere")
    if args.src.endswith(".npz"):
        convert_state(args.src, args.dst, args.net)
    elif args.net is None:
        parser.error("a checkpoint needs its --net")
    else:
        convert_checkpoint(args.src, args.dst, args.net)
    print(args.dst, flush=True)


if __name__ == "__main__":
    main()
