"""Networks named by a short spec, e.g. on the command line (see `network_config`)."""

import typing
from typing import Any, Literal

import equinox as eqx
import jax

from turbozero.networks.azresnet import AZResnet, AZResnetConfig


def network_config(
    spec: str, policy_head_out_size: int, **options: Any
) -> AZResnetConfig:
    """Parses a spec: "resnet:DEPTHxWIDTH" (`num_blocks` x `num_channels`),
    then any of `AZResnetConfig`'s fields as ",FIELD=VALUE", e.g.
    "resnet:6x128,pool_every=2,heads=pooled". `options` sets fields too, e.g.
    the dtypes from flags of their own, and the spec overrides them.

    Raises:
        ValueError: if the spec doesn't parse, or names a field or value the
            config doesn't have
    """
    kind, _, rest = spec.partition(":")
    if kind != "resnet":
        raise ValueError(f"networks are one of resnet, not {kind!r} ({spec})")
    size, *settings = rest.split(",")
    try:
        num_blocks, num_channels = (int(n) for n in size.split("x"))
    except ValueError:
        raise ValueError(f"{spec}: the size is DEPTHxWIDTH, e.g. 10x128") from None
    types = typing.get_type_hints(AZResnetConfig)
    del types["policy_head_out_size"], types["num_blocks"], types["num_channels"]
    for setting in settings:
        name, _, text = setting.partition("=")
        if name not in types:
            raise ValueError(
                f"{spec}: resnet networks have no {name!r}, but {', '.join(types)}"
            )
        annotation = types[name]
        if typing.get_origin(annotation) is Literal:
            choices = typing.get_args(annotation)
            if text not in choices:
                raise ValueError(f"{name} is one of {', '.join(choices)}, not {text!r}")
            options[name] = text
        elif annotation is bool:
            if text not in ("true", "false"):
                raise ValueError(f"{name} is true or false, not {text!r}")
            options[name] = text == "true"
        else:
            options[name] = annotation(text)
    return AZResnetConfig(policy_head_out_size, num_blocks, num_channels, **options)


def make_network(
    config: AZResnetConfig, input_shape: tuple[int, int, int], key: jax.Array
) -> tuple[AZResnet, eqx.nn.State]:
    """Makes the network `config` describes, with its state (see
    `turbozero.networks.nn_utils.apply_nn`), for inputs of `input_shape`,
    (height, width, channels)."""
    return eqx.nn.make_with_state(AZResnet)(config, input_shape, key=key)
