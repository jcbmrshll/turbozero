"""The CUDA learner's network for `export_native.py`, which takes only donnager's architecture.

The network (`NET`) is donnager's with its gates open and its extras absent: a depthwise filter
along the rays is a gated scan whose gates are all 1. `embed` copies its weights into that
network (`DONNAGER_NET`), whose other parts are set to add nothing: the gates' convolution to 0
with an offset whose sigmoid is 1 in float32, the global pooling, its scales, and the stem's
parity and orbit biases to 0. `make_exporter` is `modal_learner.py`'s `--exporter`:

    modal_learner.py learn --exporter cuda_learner.native_adapter:export ...
"""

from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from export_native import NativeExporter
from game import make_network

from core.networks.azresnet import AZResnet

NET = "resnet:4x64,block=convnext,layout=pre,expand=2,dw_taps=rays,heads=pooled"
DONNAGER_NET = (
    "resnet:4x64,block=convnext,layout=pre,expand=2,scan=rays,heads=pooled,"
    "pool_every=1,pool_channels=16,pool_film=true,parity=true,orbit_bias=true"
)
# a gate's logit: 1 / (1 + exp(-40)) is 1 in float32
OPEN = 40.0
# the filters' taps in the gated scan's order, the centre first: game.RAY_TAPS has it 29th
CENTRE_FIRST = np.array([28, *range(28), *range(29, 57)])


def _norms(net: Any) -> list[eqx.nn.BatchNorm]:
    """The normalizations a `NET` and a `DONNAGER_NET` share, in order."""
    blocks = [n for b in net.blocks for n in (b.norm, b.expand_norm, b.project_norm)]
    heads = [net.heads.policy_norm, net.heads.policy_pool_norm, net.heads.value_norm]
    return [net.stem_norm, *blocks, net.final_norm, *heads]


def _weights(net: Any) -> list[jax.Array]:
    """Their shared weights but for the normalizations' and the filters', in order."""
    heads = net.heads
    blocks = [w for b in net.blocks for w in (b.expand.weight, b.project.weight)]
    return [
        net.stem_conv.weight,
        *blocks,
        heads.policy_conv.weight,
        heads.policy_pool_conv.weight,
        heads.policy_pool_linear.weight,
        heads.policy_square_conv.weight,
        heads.pass_linear.weight,
        heads.pass_linear.bias,
        heads.value_conv.weight,
        heads.value_hidden.weight,
        heads.value_hidden.bias,
        heads.value_linear.weight,
        heads.value_linear.bias,
    ]


def _added(net: Any) -> list[jax.Array]:
    """What only a `DONNAGER_NET` has, to be 0."""
    blocks = [
        w
        for b in net.blocks
        for w in (
            b.dw.gate_conv.weight,
            b.dw.gate_norm.weight,
            b.pool_linear.weight,
            b.pool_gamma.weight,
        )
    ]
    return [net.parity_bias, net.orbit_bias, *blocks]


def embed(
    template: AZResnet, template_state: eqx.nn.State, net: Any, state: eqx.nn.State
) -> tuple[AZResnet, eqx.nn.State]:
    """`net` (a `NET`, with its state) as the `DONNAGER_NET` that computes the same."""
    out = eqx.tree_at(_weights, template, _weights(net))
    out = eqx.tree_at(_added, out, [jnp.zeros_like(x) for x in _added(out)])
    out = eqx.tree_at(
        lambda n: [b.dw.weight for b in n.blocks],
        out,
        [b.dw.weight[:, CENTRE_FIRST] for b in net.blocks],
    )
    out = eqx.tree_at(
        lambda n: [b.dw.gate_norm.bias for b in n.blocks],
        out,
        [jnp.full_like(b.dw.gate_norm.bias, OPEN) for b in out.blocks],
    )
    for name in ("weight", "bias"):
        out = eqx.tree_at(
            lambda n, name=name: [getattr(x, name) for x in _norms(n)],
            out,
            [getattr(x, name) for x in _norms(net)],
        )
    for to, of in zip(_norms(out), _norms(net), strict=True):
        assert to.batch_counter is not None and to.batch_state_index is not None
        assert of.batch_counter is not None and of.batch_state_index is not None
        template_state = template_state.set(
            to.batch_counter, state.get(of.batch_counter)
        )
        template_state = template_state.set(
            to.batch_state_index, state.get(of.batch_state_index)
        )
    return out, template_state


class AdaptedExporter:
    """`NativeExporter` for a `NET`, embedded within the one compiled function."""

    def __init__(self, search_every: int = 10):
        template, template_state = make_network(DONNAGER_NET)
        assert isinstance(template, AZResnet)
        self.exporter = NativeExporter(template, search_every)
        self._embed = eqx.filter_jit(
            lambda net, state: embed(template, template_state, net, state)
        )

    def __call__(self, net: Any, state: Any, observations: np.ndarray) -> bytes:
        whole, whole_state = self._embed(net, state)
        params = eqx.filter(whole, eqx.is_inexact_array)
        return self.exporter.export_bytes(params, whole_state, observations)


_exporter: AdaptedExporter | None = None


def export(net: Any, state: Any, observations: np.ndarray) -> bytes:
    """A `core.distributed.learner.ExportWeightsFn`, compiled at its first call."""
    global _exporter
    if _exporter is None:
        _exporter = AdaptedExporter()
    return _exporter(net, state, observations)
