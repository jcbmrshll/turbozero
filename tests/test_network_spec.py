import equinox as eqx
import jax
import pytest

from turbozero.networks.azresnet import AZResnet, AZResnetConfig
from turbozero.networks.spec import make_network, network_config


def test_a_spec_names_a_network_its_size_and_its_fields():
    config = network_config("resnet:12x96,pool_every=2,heads=pooled", 65)

    assert config == AZResnetConfig(
        policy_head_out_size=65,
        num_blocks=12,
        num_channels=96,
        pool_every=2,
        heads="pooled",
    )


def test_the_spec_overrides_the_options_it_names():
    config = network_config(
        "resnet:4x64,train_dtype=float32",
        65,
        inference_dtype="bfloat16",
        train_dtype="bfloat16",
    )

    assert config == AZResnetConfig(
        policy_head_out_size=65,
        num_blocks=4,
        num_channels=64,
        inference_dtype="bfloat16",
        train_dtype="float32",
    )


@pytest.mark.parametrize(
    "spec, error",
    [
        ("mlp:2x8", "networks are one of resnet"),
        ("resnet:10", "the size is DEPTHxWIDTH"),
        ("resnet:10x128,depth=3", "resnet networks have no 'depth'"),
        ("resnet:10x128,heads=katago", "heads is one of alphazero, pooled"),
        ("resnet:10x128,pool_every=x", "invalid literal for int"),
    ],
)
def test_specs_that_name_no_network_are_refused(spec, error):
    with pytest.raises(ValueError, match=error):
        network_config(spec, 65)


def test_make_network_builds_the_configured_module():
    network, _ = make_network(
        network_config("resnet:1x4", 10), (3, 3, 2), jax.random.PRNGKey(0)
    )

    assert isinstance(network, AZResnet)


def test_bn_momentum_reaches_every_batch_norm():
    config = network_config("resnet:2x8,heads=pooled,bn_momentum=0.95", 65)
    network, _ = make_network(config, (8, 8, 2), jax.random.PRNGKey(0))
    norms = [
        leaf
        for leaf in jax.tree.leaves(
            network, is_leaf=lambda x: isinstance(x, eqx.nn.BatchNorm)
        )
        if isinstance(leaf, eqx.nn.BatchNorm)
    ]
    assert len(norms) == 8
    assert {bn.momentum for bn in norms} == {0.95}


@pytest.mark.parametrize("text, parity", [("", False), (",parity=true", True)])
def test_a_spec_enables_the_parity_bias(text, parity):
    config = network_config(f"resnet:2x8,heads=pooled{text}", 65)
    network, _ = make_network(config, (8, 8, 2), jax.random.PRNGKey(0))

    assert config.parity == parity
    assert (network.parity_bias is not None) == parity


def test_booleans_in_a_spec_are_true_or_false():
    with pytest.raises(ValueError, match="parity is true or false"):
        network_config("resnet:2x8,parity=1", 65)
