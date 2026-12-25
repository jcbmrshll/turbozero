from dataclasses import replace

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from core.memory.replay_memory import BaseExperience
from core.networks.utils import wdl_value
from core.training.loss_fns import az_default_loss_fn, score_target, wdl_target


class OutputAsParams(eqx.Module):
    """Network whose params are its output (policy logits, value) for each example in the batch,
    so gradients flow straight to the outputs. Its input is the example's index in the batch."""

    logits: jax.Array
    value: jax.Array

    def __init__(self, policy_logits, value):
        self.logits = jnp.asarray(policy_logits, dtype=jnp.float32)
        self.value = jnp.asarray(value, dtype=jnp.float32)

    def __call__(self, x):
        return self.logits[x], self.value[x]


class CountingCalls(eqx.Module):
    """Stateful `OutputAsParams`: its state counts the batches it has been applied to."""

    outputs: OutputAsParams
    calls: eqx.nn.StateIndex

    def __init__(self, policy_logits, value):
        self.outputs = OutputAsParams(policy_logits, value)
        self.calls = eqx.nn.StateIndex(jnp.array(0))

    def __call__(self, x, state):
        return self.outputs(x), state.set(self.calls, state.get(self.calls) + 1)


def experience(
    rewards,
    cur_player_id,
    policy_weights,
    policy_mask,
    observation=None,
    search_value=None,
):
    batch = len(cur_player_id)
    return BaseExperience(
        reward=jnp.asarray(rewards, dtype=jnp.float32),
        policy_weights=jnp.asarray(policy_weights, dtype=jnp.float32),
        policy_mask=jnp.asarray(policy_mask),
        observation_nn=jnp.arange(batch) if observation is None else observation,
        cur_player_id=jnp.asarray(cur_player_id, dtype=jnp.int32),
        search_value=jnp.zeros((batch,))
        if search_value is None
        else jnp.asarray(search_value, dtype=jnp.float32),
    )


def test_masked_policy_loss_is_finite_and_ignores_illegal_logits():
    mask = jnp.array([[True, False, True], [False, True, True]])
    batch = experience(
        rewards=[[1, -1], [1, -1]],
        cur_player_id=[0, 1],
        policy_weights=[[0.25, 0.0, 0.75], [0.0, 0.5, 0.5]],
        policy_mask=mask,
    )
    logits = jnp.array([[1.0, 50.0, -1.0], [-50.0, 0.5, 0.0]])

    net = OutputAsParams(logits, jnp.zeros((2, 1)))
    (loss, (metrics, _)), grads = eqx.filter_jit(
        eqx.filter_value_and_grad(az_default_loss_fn, has_aux=True)
    )(net, None, batch)

    assert jnp.isfinite(loss)
    # cross entropy against the softmax over legal actions only
    log_probs = jax.nn.log_softmax(jnp.where(mask, logits, -jnp.inf))
    expected = -jnp.where(mask, batch.policy_weights * log_probs, 0.0).sum(-1).mean()
    np.testing.assert_allclose(metrics["policy_loss"], expected, rtol=1e-6)
    # the loss splits into the targets' entropy and the KL divergence from them (zero targets
    # count for nothing in the entropy)
    w = np.asarray(batch.policy_weights, dtype=np.float64)
    entropy = -np.where(w > 0, w * np.log(np.where(w > 0, w, 1)), 0).sum(-1).mean()
    np.testing.assert_allclose(metrics["policy_target_entropy"], entropy, rtol=1e-6)
    np.testing.assert_allclose(
        metrics["policy_kl"], float(expected) - entropy, rtol=1e-5, atol=1e-6
    )
    assert metrics["policy_kl"] > 0
    assert all(jnp.isfinite(g).all() for g in jax.tree.leaves(grads))
    np.testing.assert_array_equal(grads.logits[~mask], 0.0)


def test_value_target_is_outcome_for_player_to_move():
    # the same game seen from each player: player 0 won
    batch = experience(
        rewards=[[1, -1], [1, -1]],
        cur_player_id=[0, 1],
        policy_weights=[[0.5, 0.5]] * 2,
        policy_mask=[[True, True]] * 2,
    )
    logits = jnp.zeros((2, 2))

    def value_loss(predicted):
        net = OutputAsParams(logits, jnp.array(predicted)[:, None])
        _, (metrics, _) = az_default_loss_fn(net, None, batch)
        return float(metrics["value_loss"])

    assert value_loss([1.0, -1.0]) == 0.0
    # optax.l2_loss is 0.5 * squared error
    np.testing.assert_allclose(value_loss([-1.0, 1.0]), 0.5 * 4, rtol=1e-6)


def two_positions():
    """A batch of two positions, with a network's (made-up) outputs for them."""
    batch = experience(
        rewards=[[1, -1], [1, -1]],
        cur_player_id=[0, 1],
        policy_weights=[[0.25, 0.75], [1.0, 0.0]],
        policy_mask=[[True, True]] * 2,
    )
    return batch, jnp.array([[0.5, -1.0], [2.0, 0.0]]), jnp.array([[0.5], [-0.25]])


def test_the_loss_is_the_policy_loss_plus_the_value_loss():
    batch, logits, value = two_positions()

    loss, (metrics, _) = az_default_loss_fn(OutputAsParams(logits, value), None, batch)

    np.testing.assert_allclose(
        loss, metrics["policy_loss"] + metrics["value_loss"], rtol=1e-6
    )


def test_network_state_comes_back_updated():
    batch, logits, value = two_positions()
    net, nn_state = eqx.nn.make_with_state(CountingCalls)(logits, value)

    _, (_, nn_state) = az_default_loss_fn(net, nn_state, batch)

    assert nn_state is not None
    assert int(nn_state.get(net.calls)) == 1


def test_value_weight_scales_mse_term_without_rescaling_logged_value_loss():
    batch, logits, value = two_positions()
    net = OutputAsParams(logits, value)

    loss_half, (m_half, _) = az_default_loss_fn(net, None, batch, value_weight=0.5)
    loss_one, (m_one, _) = az_default_loss_fn(net, None, batch, value_weight=1.0)

    # Logged value_loss stays unweighted optax.l2_loss (0.5 * MSE)
    np.testing.assert_allclose(m_one["value_loss"], m_half["value_loss"], rtol=1e-6)
    # Total loss at value_weight=1.0 adds 1.0 * MSE = 2.0 * value_loss
    np.testing.assert_allclose(
        loss_one, m_one["policy_loss"] + 2.0 * m_one["value_loss"], rtol=1e-6
    )
    assert float(loss_one - loss_half) > 0


def test_a_batch_of_one_keeps_its_batch_axis():
    batch = experience(
        rewards=[[1, -1]],
        cur_player_id=[1],
        policy_weights=[[1.0, 0.0]],
        policy_mask=[[True, False]],
    )
    net = OutputAsParams(jnp.zeros((1, 2)), jnp.array([[0.5]]))

    (loss, (metrics, _)), grads = eqx.filter_value_and_grad(
        az_default_loss_fn, has_aux=True
    )(net, None, batch)

    # 0.5 * (0.5 - -1) ** 2
    np.testing.assert_allclose(metrics["value_loss"], 1.125, rtol=1e-6)
    assert float(metrics["policy_target_entropy"]) == 0.0
    assert jnp.isfinite(loss)
    assert all(jnp.isfinite(g).all() for g in jax.tree.leaves(grads))


class OutcomeOutputs(eqx.Module):
    """`OutputAsParams` with outcome heads (see `AZResnet.__call__`'s `train_outputs`): logits of
    a win, a draw and a loss, from which its value is p_win - p_loss, and a score head's logits
    over `score_bins`."""

    logits: jax.Array
    wdl: jax.Array
    score: jax.Array | None
    score_bins: tuple[float, ...] | None = eqx.field(static=True)

    def __init__(self, policy_logits, wdl, score=None, score_bins=None):
        self.logits = jnp.asarray(policy_logits, dtype=jnp.float32)
        self.wdl = jnp.asarray(wdl, dtype=jnp.float32)
        self.score = None if score is None else jnp.asarray(score, dtype=jnp.float32)
        self.score_bins = score_bins

    def __call__(self, x, train_outputs=False):
        value = wdl_value(self.wdl[x])[None]
        if not train_outputs:
            return self.logits[x], value
        outputs = {"wdl": self.wdl[x]}
        if self.score is not None:
            outputs["score"] = self.score[x]
        return self.logits[x], value, outputs


def with_scores(batch, scores):
    return replace(batch, score=jnp.asarray(scores, dtype=jnp.float32))


def test_the_wdl_target_is_the_result_for_the_player_to_move():
    np.testing.assert_array_equal(
        wdl_target(jnp.array([1.0, 0.0, -1.0, 0.5])),
        [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 0, 0]],
    )


def test_a_wdl_head_trains_its_logits_by_cross_entropy_on_the_result():
    batch = experience(
        rewards=[[1, -1], [0, 0], [1, -1]],
        cur_player_id=[0, 0, 1],
        policy_weights=[[1.0, 0.0]] * 3,
        policy_mask=[[True, True]] * 3,
    )
    wdl = jnp.array([[2.0, 0.0, -1.0], [0.0, 1.0, 0.0], [0.5, -0.5, 1.5]])
    net = OutcomeOutputs(jnp.zeros((3, 2)), wdl)

    loss, (metrics, _) = az_default_loss_fn(net, None, batch, value_weight=0.75)

    # a win for player 0, a draw, a loss for player 1 (to move)
    log_p = jax.nn.log_softmax(wdl)
    cross_entropy = -(log_p[0, 0] + log_p[1, 1] + log_p[2, 2]) / 3
    np.testing.assert_allclose(metrics["wdl_loss"], cross_entropy, rtol=1e-6)
    np.testing.assert_allclose(
        loss, metrics["policy_loss"] + 1.5 * cross_entropy, rtol=1e-6
    )
    # value_loss stays the l2 loss of its value, p_win - p_loss, comparable with a tanh head's
    p = jax.nn.softmax(wdl)
    v = p[:, 0] - p[:, 2]
    np.testing.assert_allclose(
        metrics["value_loss"],
        (0.5 * (v - jnp.array([1, 0, -1])) ** 2).mean(),
        rtol=1e-6,
    )


def test_at_an_even_value_a_wdl_head_pulls_the_value_as_hard_as_a_tanh_head():
    # without draws, v = p_win - p_loss = tanh(u / 2), u the logits' difference: dv/du = 1/2
    # at v = 0, as a tanh head's dv/da = 1. At the same value_weight, the loss's gradient in the
    # value is then the same
    batch = experience(
        rewards=[[1, -1]],
        cur_player_id=[0],
        policy_weights=[[1.0, 0.0]],
        policy_mask=[[True, True]],
    )
    grad_wdl = jax.grad(
        lambda wdl: az_default_loss_fn(
            OutcomeOutputs(jnp.zeros((1, 2)), wdl), None, batch
        )[0]
    )(jnp.array([[0.0, -30.0, 0.0]]))
    grad_tanh = jax.grad(
        lambda a: az_default_loss_fn(
            OutputAsParams(jnp.zeros((1, 2)), jnp.tanh(a)), None, batch
        )[0]
    )(jnp.array([[0.0]]))
    # dL/dv: (dL/du) / (1/2), with dL/du = (g_win - g_loss) / 2; and dL/da / 1
    np.testing.assert_allclose(
        grad_wdl[0, 0] - grad_wdl[0, 2], grad_tanh[0, 0], rtol=1e-4
    )


def test_a_score_target_shares_a_score_between_its_nearest_bins():
    bins = (-4.0, -2.0, 0.0, 2.0, 4.0)
    target = score_target(bins, jnp.array([2.0, 1.0, -3.5, 9.0, -9.0, jnp.nan]))
    np.testing.assert_allclose(
        target[:5],
        [
            [0, 0, 0, 1, 0],
            [0, 0, 0.5, 0.5, 0],
            [0.75, 0.25, 0, 0, 0],
            [0, 0, 0, 0, 1],
            [1, 0, 0, 0, 0],
        ],
    )
    assert np.isnan(target[5]).all()


def test_a_score_head_trains_on_the_known_final_scores_at_its_weight():
    bins = (-2.0, 0.0, 2.0)
    batch = with_scores(
        experience(
            rewards=[[1, -1], [1, -1], [0, 0]],
            cur_player_id=[0, 1, 0],
            policy_weights=[[1.0, 0.0]] * 3,
            policy_mask=[[True, True]] * 3,
        ),
        # the third's score is unknown (e.g. a win/draw/loss solve's)
        [[2, -2], [2, -2], [np.nan, np.nan]],
    )
    score = jnp.array([[0.0, 0.0, 1.0], [1.0, 0.5, 0.0], [5.0, -5.0, 5.0]])
    net = OutcomeOutputs(jnp.zeros((3, 2)), jnp.zeros((3, 3)), score, bins)

    loss, (metrics, _) = az_default_loss_fn(net, None, batch, score_weight=0.1)
    plain, (no_score, _) = az_default_loss_fn(
        OutcomeOutputs(jnp.zeros((3, 2)), jnp.zeros((3, 3))), None, batch
    )

    log_p = jax.nn.log_softmax(score)
    # the first's player to move scored +2, the second's -2; the third left out
    want = -(log_p[0, 2] + log_p[1, 0]) / 2
    np.testing.assert_allclose(metrics["score_loss"], want, rtol=1e-6)
    np.testing.assert_allclose(loss, plain + 0.1 * want, rtol=1e-6)
    np.testing.assert_allclose(metrics["score_known"], 2 / 3)
    expected = jax.nn.softmax(score) @ jnp.array(bins)
    np.testing.assert_allclose(
        metrics["score_error"],
        (abs(expected[0] - 2) + abs(expected[1] + 2)) / 2,
        rtol=1e-6,
    )
    assert "score_loss" not in no_score


def test_a_score_head_needs_experiences_with_scores():
    batch = experience(
        rewards=[[1, -1]],
        cur_player_id=[0],
        policy_weights=[[1.0, 0.0]],
        policy_mask=[[True, True]],
    )
    net = OutcomeOutputs(
        jnp.zeros((1, 2)), jnp.zeros((1, 3)), jnp.zeros((1, 3)), (-1, 0, 1)
    )
    with pytest.raises(ValueError, match="score"):
        az_default_loss_fn(net, None, batch)


def test_zero_value_weight_disables_wdl_gradient_while_keeping_score_and_metrics():
    bins = (-2.0, 0.0, 2.0)
    batch = with_scores(
        experience(
            rewards=[[1, -1], [-1, 1]],
            cur_player_id=[0, 0],
            policy_weights=[[1.0, 0.0]] * 2,
            policy_mask=[[True, True]] * 2,
        ),
        [[2, -2], [-2, 2]],
    )
    policy = jnp.zeros((2, 2))
    wdl = jnp.array([[1.0, 0.0, -1.0], [-0.5, 0.2, 0.8]])
    score = jnp.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])

    def total(wdl_logits, score_logits):
        net = OutcomeOutputs(policy, wdl_logits, score_logits, bins)
        return az_default_loss_fn(net, None, batch, value_weight=0.0, score_weight=0.5)[
            0
        ]

    loss, (metrics, _) = az_default_loss_fn(
        OutcomeOutputs(policy, wdl, score, bins),
        None,
        batch,
        value_weight=0.0,
        score_weight=0.5,
    )
    grad_wdl, grad_score = jax.grad(total, argnums=(0, 1))(wdl, score)

    np.testing.assert_allclose(
        loss, metrics["policy_loss"] + 0.5 * metrics["score_loss"], rtol=1e-6
    )
    assert "wdl_loss" in metrics
    np.testing.assert_array_equal(grad_wdl, jnp.zeros_like(wdl))
    assert float(jnp.linalg.norm(grad_score)) > 0.0


def test_tail_weight_upweights_extreme_predicted_margin_gradients_without_outcome_bias():
    bins = (-24.0, 0.0, 24.0)
    # pos 0 predicts ~0 (raw weight 1), pos 1 predicts ~+24 (raw weight 3)
    batch = with_scores(
        experience(
            rewards=[[0, 0], [1, -1]],
            cur_player_id=[0, 0],
            policy_weights=[[1.0, 0.0]] * 2,
            policy_mask=[[True, True]] * 2,
        ),
        [[0.0, 0.0], [0.0, 0.0]],
    )
    policy = jnp.zeros((2, 2))
    wdl = jnp.zeros((2, 3))
    score = jnp.array([[0.0, 20.0, 0.0], [0.0, 0.0, 20.0]])

    def total(pol_logits, score_logits, tw):
        net = OutcomeOutputs(pol_logits, wdl, score_logits, bins)
        return az_default_loss_fn(
            net, None, batch, value_weight=0.0, score_weight=0.5, tail_weight=tw
        )[0]

    _, (m_1, _) = az_default_loss_fn(
        OutcomeOutputs(policy, wdl, score, bins),
        None,
        batch,
        value_weight=0.0,
        score_weight=0.5,
        tail_weight=1.0,
    )
    _, (m_3, _) = az_default_loss_fn(
        OutcomeOutputs(policy, wdl, score, bins),
        None,
        batch,
        value_weight=0.0,
        score_weight=0.5,
        tail_weight=3.0,
    )
    # unweighted logged metrics stay identical
    np.testing.assert_allclose(m_3["policy_loss"], m_1["policy_loss"], rtol=1e-6)
    np.testing.assert_allclose(m_3["score_loss"], m_1["score_loss"], rtol=1e-6)

    g_pol_1, g_sc_1 = jax.grad(total, argnums=(0, 1))(policy, score, 1.0)
    g_pol_3, g_sc_3 = jax.grad(total, argnums=(0, 1))(policy, score, 3.0)
    # stop_gradient prevents gradients through weights; tail row gets 1.5x, even row 0.5x
    np.testing.assert_allclose(g_pol_3[0], 0.5 * g_pol_1[0], rtol=1e-5)
    np.testing.assert_allclose(g_pol_3[1], 1.5 * g_pol_1[1], rtol=1e-5)
    np.testing.assert_allclose(g_sc_3[0], 0.5 * g_sc_1[0], rtol=1e-5)
    np.testing.assert_allclose(g_sc_3[1], 1.5 * g_sc_1[1], rtol=1e-5)

    # unbiasedness: identical predicted state with symmetric noisy outcomes (+10 vs +20)
    # must have the exact same summed gradient as unweighted (no outward pull toward +20)
    noisy_batch = with_scores(
        experience(
            rewards=[[1, -1], [1, -1]],
            cur_player_id=[0, 0],
            policy_weights=[[1.0, 0.0]] * 2,
            policy_mask=[[True, True]] * 2,
        ),
        [[10.0, -10.0], [20.0, -20.0]],
    )
    same_score = jnp.array([[0.0, 0.5, 1.5], [0.0, 0.5, 1.5]])

    def noisy_total(score_logits, tw):
        net = OutcomeOutputs(policy, wdl, score_logits, bins)
        return az_default_loss_fn(
            net, None, noisy_batch, value_weight=0.0, score_weight=0.5, tail_weight=tw
        )[0]

    g_noisy_1 = jax.grad(noisy_total)(same_score, 1.0)
    g_noisy_3 = jax.grad(noisy_total)(same_score, 3.0)
    np.testing.assert_allclose(g_noisy_3, g_noisy_1, rtol=1e-6)
