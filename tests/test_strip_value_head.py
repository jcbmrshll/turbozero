"""Tests for value_head=none (no WDL/tanh value_linear) and strip_value_head converter."""

from __future__ import annotations

import sys
from functools import partial
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from core.evaluators.alphazero import AlphaZero
from core.evaluators.evaluation_fns import make_nn_eval_fn
from core.evaluators.mcts.action_selection import PUCTSelector
from core.evaluators.mcts.mcts import MCTS
from core.memory.replay_memory import EpisodeReplayBuffer
from core.networks.azresnet import AZResnet, AZResnetConfig
from core.networks.spec import network_config
from core.training.loss_fns import az_default_loss_fn
from core.training.train import Trainer
from core.training.validation import ScoredPositions, ScoredPositionsValidator

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples" / "othello"))
import train as othello_train
from game import MARGINS, SCORE_THRESHOLDS, make_network
from strip_value_head import strip_value_head


def _make_tiny_net(value_head: str) -> tuple[AZResnet, eqx.nn.State]:
    spec = (
        f"resnet:1x8,pool_every=1,heads=pooled,pool_channels=4,layout=pre,"
        f"value_pool_norm=true,value_head={value_head},score_head=margin"
    )
    net, state = make_network(spec, seed=0)
    assert isinstance(net, AZResnet)
    return net, state


def test_value_head_none_has_no_value_linear_and_no_wdl_outputs():
    net, state = _make_tiny_net("none")
    assert net.value_head == "none"
    assert net.heads.value_linear is None
    assert net.heads.score_linear is not None

    obs = jnp.zeros((8, 8, 2), dtype=jnp.float32)
    (policy, value, outputs), _ = eqx.nn.inference_mode(net)(
        obs, state, train_outputs=True
    )
    assert policy.shape == (65,)
    assert value.shape == (1,)
    assert "wdl" not in outputs
    assert "score" in outputs
    assert outputs["score"].shape == (len(MARGINS),)

    with pytest.raises(ValueError, match="score_bins"):
        cfg = network_config("resnet:1x8,heads=pooled,value_head=none", 65)
        assert isinstance(cfg, AZResnetConfig)
        eqx.nn.make_with_state(AZResnet)(cfg, (8, 8, 2), key=jax.random.PRNGKey(0))


def test_scored_positions_validator_omits_value_head_metrics_for_value_head_none():
    net, state = _make_tiny_net("none")
    params = eqx.filter(net, eqx.is_inexact_array)
    n = 8
    obs = np.zeros((n, 8, 8, 2), dtype=np.float32)
    legal = np.zeros((n, 65), dtype=bool)
    legal[:, :4] = True
    scores = np.zeros((n, 65), dtype=np.float32)
    scores[:, 0] = 4.0
    scores[:, 1] = -2.0
    exact = np.ones(n, dtype=bool)

    positions = ScoredPositions(
        observations=obs,
        legal=legal,
        scores=scores,
        groups={"even": np.ones(n, dtype=bool)},
        exact=exact,
    )
    validator = ScoredPositionsValidator(
        positions, net, batch_size=4, score_thresholds=SCORE_THRESHOLDS
    )
    metrics = validator((params, state))

    # Policy, margin, and exact score CDF metrics remain
    assert "engine_top1" in metrics
    assert "engine_regret" in metrics
    assert "engine_margin_mae" in metrics
    assert "engine_margin_mae_even" in metrics
    assert "engine_margin_value_mse" in metrics
    assert "engine_margin_value_sign" in metrics
    assert "engine_exact_score_cdf_ece" in metrics

    # All WDL / value_linear metrics are gone
    forbidden = [
        k
        for k in metrics
        if "exact_wdl" in k or k.startswith(("engine_value_mse", "engine_value_sign"))
    ]
    assert forbidden == []


def test_strip_value_head_branches_cleanly_into_value_head_none(tmp_path: Path):
    def make_trainer(value_head: str, ckpt_dir: Path, value_weight: float) -> Trainer:
        net, state = _make_tiny_net(value_head)
        evaluator = AlphaZero(MCTS)(
            eval_fn=make_nn_eval_fn(
                net, othello_train.state_to_nn_input, value="score"
            ),
            action_selector=PUCTSelector(margin_tau=6.0),
            branching_factor=65,
            max_nodes=32,
            num_iterations=8,
            terminal_value="score",
        )
        return Trainer(
            batch_size=2,
            train_batch_size=4,
            collection_cycles_per_epoch=12,
            train_steps_per_epoch=1,
            nn=net,
            nn_state=state,
            loss_fn=partial(
                az_default_loss_fn,
                value_weight=value_weight,
                score_weight=0.5,
            ),
            optimizer=othello_train.make_optimizer(
                1e-3, 0.025, head_weight_decay=0.15, norm_weight_decay=0.0
            ),
            evaluator=evaluator,
            memory_buffer=EpisodeReplayBuffer(capacity=16),
            score_targets=True,
            max_episode_steps=80,
            env_step_fn=othello_train.step_fn,
            env_init_fn=othello_train.make_ggs_init_fn(12, 1.0, 0.0, None),
            state_to_nn_input_fn=othello_train.state_to_nn_input,
            validators=[],
            ckpt_dir=str(ckpt_dir),
            average_epochs=2,
            long_average_epochs=4,
            save_state_at=(1,),
        )

    src_dir = tmp_path / "src"
    t_wdl = make_trainer("wdl", src_dir, value_weight=0.25)
    out1 = t_wdl.train_loop(seed=0, num_epochs=1)
    src_state = src_dir / "state-1.npz"
    assert src_state.exists()

    dst_state = tmp_path / "state-1-novalue.npz"
    removed = strip_value_head(src_state, dst_state)
    assert removed["train_state"] == 6
    assert removed["average"] == 2
    assert removed["long_average"] == 2

    dst_dir = tmp_path / "dst"
    t_none = make_trainer("none", dst_dir, value_weight=0.0)
    branched = t_none.branch(str(dst_state))

    # Weights on remaining layers (e.g. score_linear, value_hidden) match exactly
    np.testing.assert_array_equal(
        np.asarray(branched.train_state.params.heads.score_linear.weight),
        np.asarray(out1.train_state.params.heads.score_linear.weight),
    )
    np.testing.assert_array_equal(
        np.asarray(branched.train_state.params.heads.value_hidden.weight),
        np.asarray(out1.train_state.params.heads.value_hidden.weight),
    )
    assert branched.train_state.params.heads.value_linear is None

    # Can continue training seamlessly for another epoch
    out2 = t_none.train_loop(seed=0, num_epochs=2, initial_state=branched)
    assert out2.cur_epoch == 2
