"""Exports a checkpoint's network to ONNX, for CPU inference (`bench_cpu_backends.py`, `quantize.py`).

    uv run examples/othello/export_onnx.py CHECKPOINT --net NET OUT.onnx

The graph is written by hand from the network's layers: its input is a float32 batch of
channels-first observations, (batch, 2, 8, 8), its outputs the policy logits, (batch, 65), and the
value, (batch, 1). BatchNorm, and the norm-free networks' fixed scales, are folded into the
convolutions, as in the network's inference mode (see `core.networks.azresnet.conv_norm`); the other
normalizations (LayerNorm, GroupNorm, RMSNorm) follow them, but the pooled value features'
BatchNorm (`value_pool_norm`) folds into the hidden layer after it. ConvNeXt blocks export with a
depthwise filter or a gated scan, and FiLM pooling (`pool_film`), without their other options.
"""

import argparse
import os
from pathlib import Path

# a CPU script: JAX would otherwise take the GPU's memory, and the league would give way
if __name__ == "__main__":
    os.environ.setdefault("JAX_PLATFORMS", "cpu")

import equinox as eqx
import jax
import numpy as np
import onnx
from game import load_checkpoint
from gated_scan import GatedScan
from onnx import TensorProto, helper, numpy_helper

from core.networks.azresnet import (
    AZResnet,
    Depthwise,
    FixedScale,
    GroupNorm,
    Norm,
    PooledHeads,
    PreActBlock,
    PreActConvNeXt,
    ResidualBlock,
    inference_affine,
)

OPSET = 17
IR_VERSION = 8
SIDE = 8  # the board's squares a side
# starts the names of a gated scan's nodes, so that `quantize.py` can keep them in float
SCAN_SCOPE = "scan_"


class Graph:
    """The nodes and weights of an ONNX graph as they're added."""

    def __init__(self) -> None:
        self.nodes: list[onnx.NodeProto] = []
        self.weights: list[onnx.TensorProto] = []
        self.count = 0
        self.scope = ""  # starts the names given

    def name(self, stem: str) -> str:
        self.count += 1
        return f"{self.scope}{stem}_{self.count}"

    def weight(self, array, stem: str = "w") -> str:
        name = self.name(stem)
        self.weights.append(numpy_helper.from_array(np.asarray(array), name))
        return name

    def node(self, op: str, *inputs: str, **attrs) -> str:
        out = self.name(op.lower())
        self.nodes.append(helper.make_node(op, list(inputs), [out], **attrs))
        return out

    def relu(self, x: str) -> str:
        return self.node("Relu", x)

    def add(self, x: str, y: str) -> str:
        return self.node("Add", x, y)

    def parity_bias(self, x: str, inputs: str, bias: jax.Array) -> str:
        """Adds +-`bias` to (batch, channels, 8, 8) `x`, +1 if `inputs` has an odd number of
        non-zero entries, -1 if even."""
        zero = self.weight(np.array(0, np.float32), "zero")
        nz = self.node("Not", self.node("Equal", inputs, zero))
        bits = self.node("Cast", nz, to=TensorProto.INT64)
        axes = self.weight(np.array([1, 2, 3], np.int64), "axes")
        count = self.node("ReduceSum", bits, axes, keepdims=1)
        odd = self.node("Mod", count, self.weight(np.array(2, np.int64), "two"))
        odd_f = self.node("Cast", odd, to=TensorProto.FLOAT)
        sign = self.node(
            "Sub",
            self.node("Mul", odd_f, self.weight(np.array(2, np.float32), "two")),
            self.weight(np.array(1, np.float32), "one"),
        )
        b = self.weight(
            np.asarray(bias, np.float32).reshape(1, -1, 1, 1), "parity_bias"
        )
        return self.add(x, self.node("Mul", sign, b))

    def conv(self, layer: eqx.nn.Conv2d, x: str, weight=None, bias=None) -> str:
        """`layer`, a convolution with no bias, with `weight` and `bias` if given in its place."""
        weight = np.asarray(layer.weight if weight is None else weight, np.float32)
        kernel = weight.shape[-1]
        inputs = [x, self.weight(weight)]
        if bias is not None:
            inputs.append(self.weight(np.asarray(bias, np.float32)))
        return self.node(
            "Conv",
            *inputs,
            kernel_shape=[kernel, kernel],
            pads=[kernel // 2] * 4,
        )

    def conv_norm(
        self, layer: eqx.nn.Conv2d, norm: Norm, state: eqx.nn.State, x: str
    ) -> str:
        """A convolution and its normalization: BatchNorm or a fixed scale folded into it, or
        followed by the others."""
        if isinstance(norm, eqx.nn.BatchNorm):
            scale, offset = inference_affine(norm, state)
            weight = layer.weight * scale.reshape(-1, 1, 1, 1)
            return self.conv(layer, x, weight, offset)
        if isinstance(norm, FixedScale):
            return self.conv(layer, x, norm.conv_weight(layer.weight), norm.bias)
        return self.group_norm(norm, self.conv(layer, x))

    def group_norm(self, norm: GroupNorm, x: str) -> str:
        """`norm` of (batch, channels, height, width) features, in plain ops, in the pattern
        OpenVINO fuses into one normalization: over each group of channels and the board (as
        (batch, groups, rest)), or over each square's channels."""
        if norm.over_board:
            grouped = self.node(
                "Reshape", x, self.weight(np.array([0, norm.groups, -1]), "shape")
            )
            axis = 2
        else:
            grouped, axis = x, 1
        if norm.center:
            mean = self.node("ReduceMean", grouped, axes=[axis], keepdims=1)
            grouped = self.node("Sub", grouped, mean)
        two = self.weight(np.array(2, np.float32), "two")
        square = self.node(
            "ReduceMean", self.node("Pow", grouped, two), axes=[axis], keepdims=1
        )
        eps = self.weight(np.array(norm.eps, np.float32), "eps")
        normalized = self.node("Div", grouped, self.node("Sqrt", self.add(square, eps)))
        if norm.over_board:
            normalized = self.node("Reshape", normalized, self.node("Shape", x))
        channelwise = np.asarray(norm.weight, np.float32).reshape(-1, 1, 1)
        scaled = self.node("Mul", normalized, self.weight(channelwise, "scale"))
        offset = np.asarray(norm.bias, np.float32).reshape(-1, 1, 1)
        return self.add(scaled, self.weight(offset, "offset"))

    def norm_relu(self, norm: Norm | None, state: eqx.nn.State, x: str) -> str:
        """A normalization of features and a ReLU, before a convolution (the pre-activation
        layout's, see `core.networks.azresnet.norm_act`)."""
        if isinstance(norm, eqx.nn.BatchNorm):
            scale, offset = inference_affine(norm, state)
            scaled = self.node(
                "Mul", x, self.weight(np.asarray(scale, np.float32).reshape(-1, 1, 1))
            )
            offset = np.asarray(offset, np.float32).reshape(-1, 1, 1)
            return self.relu(self.add(scaled, self.weight(offset, "offset")))
        if not isinstance(norm, GroupNorm):
            raise TypeError(f"no normalization before a convolution: {norm!r}")
        return self.relu(self.group_norm(norm, x))

    def linear(self, layer: eqx.nn.Linear, x: str, weight=None, bias=None) -> str:
        """`layer`, with `weight` and `bias` if given in place of its own."""
        weight = layer.weight if weight is None else weight
        bias = layer.bias if bias is None else bias
        inputs = [x, self.weight(np.asarray(weight, np.float32))]
        if bias is not None:
            inputs.append(self.weight(np.asarray(bias, np.float32)))
        return self.node("Gemm", *inputs, transB=1)

    def board_pool(self, x: str) -> str:
        """Each channel's mean and maximum over the board (see `azresnet.board_pool`)."""
        mean = self.node("ReduceMean", x, axes=[2, 3], keepdims=0)
        maximum = self.node("ReduceMax", x, axes=[2, 3], keepdims=0)
        return self.node("Concat", mean, maximum, axis=1)

    def board_bias(self, bias: str) -> str:
        """(batch, channels) to add to (batch, channels, 8, 8) features."""
        return self.node("Unsqueeze", bias, self.weight(np.array([2, 3]), "axes"))

    def slice_channels(self, x: str, start: int, end: int) -> str:
        return self.node(
            "Slice",
            x,
            self.weight(np.array([start]), "start"),
            self.weight(np.array([end]), "end"),
            self.weight(np.array([1]), "axis"),
        )

    def block(self, block: ResidualBlock, state: eqx.nn.State, x: str) -> str:
        y = self.conv_norm(block.conv1, block.norm1, state, x)
        if block.pool_linear is not None:
            channels = block.conv1.out_channels
            assert isinstance(channels, int)
            kept = channels - block.pool_channels
            pooled = self.slice_channels(y, kept, channels)
            y = self.slice_channels(y, 0, kept)
            pooled = self.board_pool(self.relu(pooled))
            bias = self.linear(block.pool_linear, pooled)
            y = self.add(y, self.board_bias(bias))
        y = self.relu(y)
        y = self.conv_norm(block.conv2, block.norm2, state, y)
        return self.relu(self.add(x, y))

    def pre_block(self, block: PreActBlock, state: eqx.nn.State, x: str) -> str:
        y = self.conv(block.conv1, self.norm_relu(block.norm1, state, x))
        y = self.norm_relu(block.norm2, state, y)
        if block.pool_linear is not None:
            channels = block.conv1.out_channels
            assert isinstance(channels, int)
            kept = channels - block.pool_channels
            pooled = self.board_pool(self.slice_channels(y, kept, channels))
            y = self.slice_channels(y, 0, kept)
            y = self.add(y, self.board_bias(self.linear(block.pool_linear, pooled)))
        return self.add(x, self.conv(block.conv2, y))

    def depthwise(
        self,
        dw: Depthwise,
        x: str,
        scale: np.ndarray | None,
        bias: np.ndarray | None,
    ) -> str:
        """A depthwise filter, its outputs times `scale` plus `bias`, as a grouped convolution, its
        kernel the smallest square holding its taps, zero off them."""
        kernel = np.asarray(dw.dense(), np.float32)
        channels, size = kernel.shape[0], kernel.shape[-1]
        if scale is not None:
            kernel = kernel * scale.reshape(-1, 1, 1, 1)
        inputs = [x, self.weight(kernel)]
        if bias is not None:
            inputs.append(self.weight(bias))
        return self.node(
            "Conv",
            *inputs,
            kernel_shape=[size, size],
            pads=[size // 2] * 4,
            group=channels,
        )

    def gated_scan(
        self,
        scan: GatedScan,
        state: eqx.nn.State,
        x: str,
        scale: np.ndarray | None,
        bias: np.ndarray | None,
    ) -> str:
        """A gated scan (see `gated_scan.GatedScan`), its outputs times `scale` plus `bias`, by
        Horner's scheme from each line's far end: s = w_k x_k + g_k s, down to a step from the
        square filtered. Only lines on the board are computed, as rows of channels, (batch, lines,
        channels), longest first: those still running at a step are the first rows, so a step
        pads the sums of the step before."""
        weight = np.asarray(scan.weight, np.float32)
        if scale is not None:
            weight = weight * scale[:, None]
        channels, length = weight.shape[0], scan.length
        reaches = {}  # each line's steps on the board, by (square filtered, direction)
        for p in range(SIDE * SIDE):
            for d, (dy, dx) in enumerate(scan.steps):
                row, col, reach = p // SIDE, p % SIDE, 0
                while reach < length:
                    row, col = row + dy, col + dx
                    if not (0 <= row < SIDE and 0 <= col < SIDE):
                        break
                    reach += 1
                if reach:
                    reaches[p, d] = reach
        lines = sorted(reaches, key=lambda line: -reaches[line])
        flat = self.weight(np.array([0, channels, -1]), "shape")
        squares = self.node("Transpose", self.node("Reshape", x, flat), perm=[0, 2, 1])
        y = self.node("Mul", squares, self.weight(weight[:, 0], "own"))
        longest = max(reaches.values(), default=0)
        gates = None
        if longest > 1:
            logits = self.conv_norm(scan.gate_conv, scan.gate_norm, state, x)
            gates = self.node("Sigmoid", logits)
            count = scan.gate_conv.out_channels
            assert isinstance(count, int)
            if count < channels:  # each gate spread over its group of channels
                group = np.arange(channels) // (channels // count)
                gates = self.node("Gather", gates, self.weight(group, "group"), axis=1)
            gates = self.node(
                "Transpose", self.node("Reshape", gates, flat), perm=[0, 2, 1]
            )
        total, running = None, 0
        for k in range(longest, 0, -1):
            here = [line for line in lines if reaches[line] >= k]
            reached, taps = [], []
            for p, d in here:
                dy, dx = scan.steps[d]
                reached.append(p + k * (dy * SIDE + dx))
                taps.append(1 + d * length + k - 1)
            at = self.weight(np.array(reached), "reached")
            term = self.node(
                "Mul",
                self.node("Gather", squares, at, axis=1),
                self.weight(weight[:, taps].T, "taps"),
            )
            if total is not None:
                assert gates is not None
                through = self.weight(np.array(reached[:running]), "through")
                gate = self.node("Gather", gates, through, axis=1)
                carried = self.node("Mul", gate, total)
                if running < len(here):
                    carried = self.pad_rows(carried, len(here) - running)
                term = self.add(term, carried)
            total, running = term, len(here)
        if total is not None:
            # each square's lines, by their rows, the row past the last one zeros
            ends = [
                [r for r, (p, _) in enumerate(lines) if p == square]
                for square in range(SIDE * SIDE)
            ]
            most = max(map(len, ends))
            rows = np.array([r + [len(lines)] * (most - len(r)) for r in ends])
            ending = self.node(
                "Gather", self.pad_rows(total, 1), self.weight(rows, "ends"), axis=1
            )
            axis = self.weight(np.array([2]), "axes")
            y = self.add(y, self.node("ReduceSum", ending, axis, keepdims=0))
        if bias is not None:
            y = self.add(y, self.weight(bias, "bias"))
        board = self.weight(np.array([0, channels, SIDE, SIDE]), "shape")
        return self.node("Reshape", self.node("Transpose", y, perm=[0, 2, 1]), board)

    def pad_rows(self, x: str, count: int) -> str:
        """`count` rows of zeros after (batch, rows, channels) `x`'s."""
        pads = self.weight(np.array([0, 0, 0, 0, count, 0]), "pads")
        return self.node("Pad", x, pads)

    def convnext_block(self, block: PreActConvNeXt, state: eqx.nn.State, x: str) -> str:
        """ConvNeXt's block, of a depthwise filter (see `depthwise`) or a gated scan (see
        `gated_scan`), with BatchNorm folded into it (or another normalization after it)."""
        if not isinstance(block.dw, Depthwise | GatedScan):
            raise TypeError(
                f"no export of ConvNeXt blocks with a {type(block.dw).__name__}: only with a "
                "depthwise filter or a gated scan"
            )
        scale = bias = None
        if isinstance(block.norm, eqx.nn.BatchNorm):
            scale, offset = inference_affine(block.norm, state)
            scale = np.asarray(scale, np.float32)
            bias = np.asarray(offset, np.float32)
        if isinstance(block.dw, GatedScan):
            self.scope = SCAN_SCOPE
            y = self.gated_scan(block.dw, state, x, scale, bias)
            self.scope = ""
        else:
            assert isinstance(block.dw, Depthwise)
            y = self.depthwise(block.dw, x, scale, bias)
        channels = block.expand.in_channels
        assert isinstance(channels, int)
        if bias is None:
            if not isinstance(block.norm, GroupNorm):
                raise TypeError(
                    f"no normalization after a depthwise filter: {block.norm!r}"
                )
            y = self.group_norm(block.norm, y)
        if block.expand_norm is None:
            h = self.conv(block.expand, y)
        else:
            h = self.conv_norm(block.expand, block.expand_norm, state, y)
        if block.pool_linear is not None:
            pooled = self.board_pool(
                self.slice_channels(y, channels - block.pool_channels, channels)
            )
            if block.pool_gamma is not None:
                # FiLM: h * (1 + tanh(pool_gamma(pooled)))
                gamma = self.node("Tanh", self.linear(block.pool_gamma, pooled))
                film = self.add(gamma, self.weight(np.array(1, np.float32), "one"))
                h = self.node("Mul", h, self.board_bias(film))
            h = self.add(h, self.board_bias(self.linear(block.pool_linear, pooled)))
        h = self.relu(h)
        if block.project_norm is None:
            return self.add(x, self.conv(block.project, h))
        return self.add(x, self.conv_norm(block.project, block.project_norm, state, h))

    def heads(
        self, heads: PooledHeads, state: eqx.nn.State, x: str, draw_value: float = 0.0
    ) -> tuple[str, str, dict[str, str]]:
        """The policy logits, the value, and by name the outcome heads' logits: a win/draw/loss
        value head's ("wdl", from which the value is p_win - p_loss + draw_value * p_draw) and a
        score head's ("score")."""
        policy = self.conv_norm(heads.policy_conv, heads.policy_norm, state, x)
        pooled = self.conv_norm(
            heads.policy_pool_conv, heads.policy_pool_norm, state, x
        )
        pooled = self.board_pool(self.relu(pooled))
        bias = self.linear(heads.policy_pool_linear, pooled)
        policy = self.relu(self.add(policy, self.board_bias(bias)))
        squares = self.conv(heads.policy_square_conv, policy)
        squares = self.node("Flatten", squares, axis=1)
        policy = self.node(
            "Concat", squares, self.linear(heads.pass_linear, pooled), axis=1
        )
        value = self.conv_norm(heads.value_conv, heads.value_norm, state, x)
        value = self.board_pool(self.relu(value))
        weight = bias = None
        if heads.value_pool_norm is not None:
            # an affine map of the pooled features, folded into the hidden layer
            if not isinstance(heads.value_pool_norm, eqx.nn.BatchNorm):
                raise TypeError(
                    f"no export of value_pool_norm's {heads.value_pool_norm!r}"
                )
            scale, offset = inference_affine(heads.value_pool_norm, state)
            w = np.asarray(heads.value_hidden.weight, np.float64)
            weight = w * np.asarray(scale, np.float64)[None, :]
            bias = np.asarray(heads.value_hidden.bias, np.float64) + w @ np.asarray(
                offset, np.float64
            )
        hidden = self.relu(self.linear(heads.value_hidden, value, weight, bias))
        out = self.linear(heads.value_linear, hidden)
        outputs = {}
        if heads.value_linear.out_features == 3:
            outputs["wdl"] = out
            worth = np.array([[1.0], [draw_value], [-1.0]], np.float32)
            value = self.node(
                "MatMul", self.node("Softmax", out, axis=1), self.weight(worth)
            )
        else:
            value = self.node("Tanh", out)
        if heads.score_linear is not None:
            outputs["score"] = self.linear(heads.score_linear, hidden)
        return policy, value, outputs


def to_onnx(network: AZResnet, state: eqx.nn.State) -> onnx.ModelProto:
    """The ONNX graph of `network`, of basic or ConvNeXt blocks and pooled heads, with its `state` (BatchNorm's,
    if it has any): outputs "policy" and "value", and with outcome heads their logits, "wdl"
    (batch, 3) of a win, a draw and a loss and "score" (batch, bins) of the final margins (see
    `AZResnetConfig.value_head` and `score_bins`)."""
    if not isinstance(network.heads, PooledHeads):
        raise TypeError("only pooled heads export")
    graph = Graph()
    x = "input"
    if network.stem_norm is None:
        x = graph.conv(network.stem_conv, x)
    else:
        x = graph.conv_norm(network.stem_conv, network.stem_norm, state, x)
    if network.parity_bias is not None:
        x = graph.parity_bias(x, "input", network.parity_bias)
    if network.orbit_bias is not None:
        orbit = np.asarray(network.orbit_map(SIDE, SIDE), np.float32)
        x = graph.add(x, graph.weight(orbit[None], "orbit_bias"))
    if network.stem_norm is not None and network.final_norm is None:
        # the pre-activation trunk starts from the normalized stem as it is
        x = graph.relu(x)
    for block in network.blocks:
        if isinstance(block, ResidualBlock):
            x = graph.block(block, state, x)
        elif isinstance(block, PreActBlock):
            x = graph.pre_block(block, state, x)
        elif isinstance(block, PreActConvNeXt):
            x = graph.convnext_block(block, state, x)
        else:
            raise TypeError(f"no export of {type(block).__name__}")
    if network.final_norm is not None:
        x = graph.norm_relu(network.final_norm, state, x)
    policy, value, outputs = graph.heads(network.heads, state, x, network.draw_value)
    graph.nodes.append(helper.make_node("Identity", [policy], ["policy"]))
    graph.nodes.append(helper.make_node("Identity", [value], ["value"]))
    for name, output in outputs.items():
        graph.nodes.append(helper.make_node("Identity", [output], [name]))
    widths = {"wdl": 3, "score": len(network.score_bins or ())}
    model = helper.make_model(
        helper.make_graph(
            graph.nodes,
            "othello",
            [
                helper.make_tensor_value_info(
                    "input", TensorProto.FLOAT, ["batch", 2, 8, 8]
                )
            ],
            [
                helper.make_tensor_value_info(
                    "policy", TensorProto.FLOAT, ["batch", 65]
                ),
                helper.make_tensor_value_info("value", TensorProto.FLOAT, ["batch", 1]),
                *(
                    helper.make_tensor_value_info(
                        name, TensorProto.FLOAT, ["batch", widths[name]]
                    )
                    for name in outputs
                ),
            ],
            graph.weights,
        ),
        opset_imports=[helper.make_opsetid("", OPSET)],
    )
    # the version of the file format, which runtimes lag behind onnx's own default for
    model.ir_version = IR_VERSION
    onnx.checker.check_model(model)
    return model


def export_checkpoint(path: str, net: str) -> onnx.ModelProto:
    """The ONNX graph of the `net` network in the checkpoint at `path`."""
    network, (params, state) = load_checkpoint(path, net)
    static = eqx.filter(network, eqx.is_inexact_array, inverse=True)
    return to_onnx(eqx.nn.inference_mode(eqx.combine(params, static)), state)


def save_onnx(path: str, net: str, out: Path) -> None:
    """Writes the ONNX graph of the checkpoint at `path` to `out`, whole or not at all, on the
    CPU, so that it can't get in the way of anything on the GPU."""
    with jax.default_device(jax.devices("cpu")[0]):
        model = export_checkpoint(path, net)
    partial = out.with_name(f"{out.name}.partial")
    onnx.save(model, partial)
    os.chmod(partial, 0o444)
    partial.rename(out)


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("checkpoint")
    parser.add_argument("--net", required=True, help="the checkpoint's train.py --net")
    parser.add_argument("out", help="the .onnx file to write")
    args = parser.parse_args()
    save_onnx(args.checkpoint, args.net, Path(args.out))


if __name__ == "__main__":
    main()
