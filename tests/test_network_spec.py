import equinox as eqx
import jax
import pytest

from turbozero.networks.azresnet import AZResnet, AZResnetConfig
from turbozero.networks.spec import make_network, network_config
from turbozero.networks.transformer import BoardTransformer, BoardTransformerConfig


def test_a_spec_names_a_network_its_size_and_its_fields():
    config = network_config(
        "resnet:12x96,block=bottleneck,bottleneck_inner=2,heads=pooled", 65
    )

    assert config == AZResnetConfig(
        policy_head_out_size=65,
        num_blocks=12,
        num_channels=96,
        block="bottleneck",
        bottleneck_inner=2,
        heads="pooled",
    )


def test_the_spec_overrides_the_options_it_names():
    config = network_config(
        "transformer:4x64,attention_bias=false,train_dtype=float32",
        65,
        inference_dtype="bfloat16",
        train_dtype="bfloat16",
    )

    assert config == BoardTransformerConfig(
        policy_head_out_size=65,
        num_layers=4,
        dim=64,
        attention_bias=False,
        inference_dtype="bfloat16",
        train_dtype="float32",
    )


@pytest.mark.parametrize(
    "spec, error",
    [
        ("mlp:2x8", "networks are one of resnet, transformer"),
        ("resnet:10", "the size is DEPTHxWIDTH"),
        ("resnet:10x128,depth=3", "resnet networks have no 'depth'"),
        ("resnet:10x128,heads=katago", "heads is one of alphazero, pooled"),
        ("transformer:2x8,attention_bias=1", "attention_bias is true or false"),
        ("resnet:10x128,pool_every=x", "invalid literal for int"),
    ],
)
def test_specs_that_name_no_network_are_refused(spec, error):
    with pytest.raises(ValueError, match=error):
        network_config(spec, 65)


@pytest.mark.parametrize(
    "spec, module",
    [("resnet:1x4", AZResnet), ("transformer:1x4,num_heads=2", BoardTransformer)],
)
def test_make_network_builds_the_configured_module(spec, module):
    network, _ = make_network(
        network_config(spec, 10), (3, 3, 2), jax.random.PRNGKey(0)
    )

    assert isinstance(network, module)


def test_bn_momentum_reaches_every_batch_norm():
    config = network_config("resnet:2x8,heads=pooled,bn_momentum=0.9", 65)
    network, _ = make_network(config, (8, 8, 2), jax.random.PRNGKey(0))
    norms = [
        leaf
        for leaf in jax.tree.leaves(
            network, is_leaf=lambda x: isinstance(x, eqx.nn.BatchNorm)
        )
        if isinstance(leaf, eqx.nn.BatchNorm)
    ]
    assert len(norms) == 8
    assert {bn.momentum for bn in norms} == {0.9}


@pytest.mark.parametrize("norm", ["layer", "group", "rms", "channel", "fixed", "ws"])
def test_a_spec_names_a_batch_independent_norm_with_no_state(norm):
    config = network_config(f"resnet:2x8,heads=pooled,norm={norm},norm_groups=4", 65)
    network, state = make_network(config, (8, 8, 2), jax.random.PRNGKey(0))

    assert isinstance(config, AZResnetConfig)
    assert config.norm == norm and config.norm_groups == 4
    assert not any(
        isinstance(leaf, eqx.nn.BatchNorm)
        for leaf in jax.tree.leaves(
            network, is_leaf=lambda x: isinstance(x, eqx.nn.BatchNorm)
        )
    )
    assert jax.tree.leaves(state) == []


def test_a_spec_names_the_pre_activation_layout():
    config = network_config("resnet:2x8,heads=pooled,norm=channel,layout=pre", 65)
    network, state = make_network(config, (8, 8, 2), jax.random.PRNGKey(0))

    assert isinstance(network, AZResnet) and network.final_norm is not None
    assert network.stem_norm is None
    assert jax.tree.leaves(state) == []


def test_fields_without_a_text_form_cannot_be_set_in_a_spec():
    with pytest.raises(ValueError, match="dw_taps"):
        network_config("resnet:2x8,block=convnext,layout=pre,dw_taps=1", 65)


def test_a_spec_enables_the_parity_bias():
    plain_cfg = network_config("resnet:2x8,heads=pooled", 65)
    assert isinstance(plain_cfg, AZResnetConfig) and not plain_cfg.parity
    plain, _ = make_network(plain_cfg, (8, 8, 2), jax.random.PRNGKey(0))
    assert isinstance(plain, AZResnet) and plain.parity_bias is None

    parity_cfg = network_config("resnet:2x8,heads=pooled,parity=true", 65)
    assert isinstance(parity_cfg, AZResnetConfig) and parity_cfg.parity
    net, _ = make_network(parity_cfg, (8, 8, 2), jax.random.PRNGKey(0))
    assert isinstance(net, AZResnet) and net.parity_bias is not None
    assert net.parity_bias.shape == (8,)
    assert float(net.parity_bias.sum()) == 0.0
