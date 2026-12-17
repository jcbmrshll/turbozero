"""Self-play exploration: the move self-play plays, chosen from the evaluator's output,
while the evaluator's policy weights stay the training target."""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from core.common import step_env_and_evaluator
from core.evaluators.evaluator import EvalOutput
from core.training.exploration import Exploration, MoveTemperature
from core.types import StepMetadata

NUM_SAMPLES = 4000


def eval_output(action, policy_weights, action_values=None):
    return EvalOutput(
        eval_state=jnp.zeros(()),
        action=jnp.array(action),
        policy_weights=jnp.asarray(policy_weights, dtype=jnp.float32),
        action_values=None
        if action_values is None
        else jnp.asarray(action_values, dtype=jnp.float32),
    )


def step_metadata(action_mask, step=0):
    return StepMetadata(
        rewards=jnp.zeros((2,)),
        action_mask=jnp.asarray(action_mask, dtype=jnp.bool_),
        terminated=jnp.array(False),
        cur_player_id=jnp.array(0),
        step=jnp.array(step),
    )


def choose(exploration, output, metadata, num_samples=NUM_SAMPLES):
    """The actions `exploration` plays across `num_samples` keys."""
    keys = jax.random.split(jax.random.PRNGKey(0), num_samples)
    choose_action = jax.vmap(
        partial(exploration.choose_action, output=output, metadata=metadata)
    )
    return np.asarray(jax.jit(choose_action)(keys))


def test_default_plays_the_evaluators_move():
    output = eval_output(2, [0.1, 0.6, 0.3])

    actions = choose(Exploration(), output, step_metadata([1, 1, 1], step=50))

    assert (actions == 2).all()


def test_random_move_prob_one_plays_uniformly_random_legal_moves():
    mask = [True, False, True, False, False, True]
    output = eval_output(0, [1.0, 0, 0, 0, 0, 0])

    actions = choose(Exploration(random_move_prob=1.0), output, step_metadata(mask))

    counts = np.bincount(actions, minlength=len(mask))
    assert (counts[~np.array(mask)] == 0).all()
    np.testing.assert_allclose(counts[np.array(mask)] / NUM_SAMPLES, 1 / 3, atol=0.03)


def test_random_move_prob_replaces_that_fraction_of_moves():
    # 4 legal moves: a random move differs from the evaluator's 3/4 of the time
    output = eval_output(1, [0.0, 1.0, 0.0, 0.0])

    actions = choose(
        Exploration(random_move_prob=0.2), output, step_metadata([1, 1, 1, 1])
    )

    assert (actions != 1).mean() == pytest.approx(0.2 * 3 / 4, abs=0.03)


@pytest.mark.parametrize("step, expected", [(0, 0), (2, 0), (3, 1), (10, 1)])
def test_num_sampling_moves_plays_the_evaluators_move_then_the_best(step, expected):
    # the evaluator sampled move 0, but move 1 has the most weight
    output = eval_output(0, [0.2, 0.5, 0.3])

    actions = choose(
        Exploration(num_sampling_moves=3),
        output,
        step_metadata([1, 1, 1], step=step),
    )

    assert (actions == expected).all()


def test_greedy_moves_break_ties_at_random_among_legal_moves():
    # move 3 has the most weight but is illegal; moves 0 and 2 tie
    output = eval_output(1, [0.4, 0.1, 0.4, 0.9])

    actions = choose(
        Exploration(num_sampling_moves=0),
        output,
        step_metadata([1, 1, 1, 0], step=5),
    )

    assert set(actions.tolist()) == {0, 2}
    assert (actions == 0).mean() == pytest.approx(0.5, abs=0.05)


def test_step_plays_the_chosen_move_and_keeps_the_evaluators_policy(ttt, scripted):
    step = jax.jit(
        partial(
            step_env_and_evaluator,
            params=None,
            evaluator=scripted.first_legal,
            env_step_fn=ttt.step_fn,
            env_init_fn=ttt.init_fn,
            max_steps=9,
            choose_action=lambda key, output, metadata: jnp.array(4),
        )
    )
    env_state, meta = ttt.init_fn(jax.random.PRNGKey(0))

    output, env_state, *_ = step(
        jax.random.PRNGKey(1),
        env_state=env_state,
        env_state_metadata=meta,
        eval_state=scripted.first_legal.init(),
    )

    assert output.action == 4
    # the center square is taken, not the first legal one the evaluator played
    assert not env_state.legal_action_mask[4]
    assert env_state.legal_action_mask[0]
    np.testing.assert_array_equal(output.policy_weights, np.eye(9)[0])
    # and the evaluator follows the move played (e.g. to its subtree), not its own
    assert int(output.eval_state.last_step) == 4


def test_collect_stores_the_evaluators_policy_not_the_move_played(
    fixed_length_env, scripted, make_collector, tmp_path
):
    env = fixed_length_env(length=4, num_actions=3)
    collect = make_collector(
        env,
        scripted.first_legal,
        max_episode_steps=4,
        ckpt_dir=tmp_path,
        exploration=Exploration(random_move_prob=1.0),
    )

    buffer = collect(num_steps=4).buffer_state.buffer

    np.testing.assert_array_equal(buffer.policy_weights[0, :4], [[1, 0, 0]] * 4)


def test_move_temperature_decays_exponentially_from_start():
    temp = MoveTemperature(early=1.0, late=0.2, halflife=8.0, start=8)

    assert float(temp.at(jnp.array(0))) == pytest.approx(1.0)
    assert float(temp.at(jnp.array(8))) == pytest.approx(1.0)
    assert float(temp.at(jnp.array(16))) == pytest.approx(0.6)
    assert float(temp.at(jnp.array(24))) == pytest.approx(0.4)


def test_exploration_with_move_temperature_sharpens_and_respects_mask():
    temp = MoveTemperature(early=1.0, late=0.1, halflife=4.0, start=8)
    exploration = Exploration(temperature=temp)
    # move 0 is legal with weight 0.7, move 1 legal with 0.3, move 2 illegal with 0.9
    output = eval_output(1, [0.7, 0.3, 0.9])

    early = choose(exploration, output, step_metadata([1, 1, 0], step=8))
    late = choose(exploration, output, step_metadata([1, 1, 0], step=40))

    assert (early != 2).all() and (late != 2).all()
    assert (early == 0).mean() == pytest.approx(0.7, abs=0.03)
    # at T ~ 0.1, 0.7^10 / (0.7^10 + 0.3^10) > 0.999
    assert (late == 0).mean() > 0.99

    with pytest.raises(ValueError):
        Exploration(num_sampling_moves=20, temperature=temp)


def test_value_gap_temperature_weighs_moves_by_how_far_their_value_falls_below_the_favourite():
    exploration = Exploration(value_gap_temperature=0.03)
    # the favourite (most weight) is move 0. Move 1 is 0.03 worse in expected score (0.06 in
    # value), move 2 0.01 better; move 3 is unvisited and move 4 illegal
    output = eval_output(
        0, [0.5, 0.3, 0.2, 0.0, 0.9], action_values=[0.2, 0.14, 0.22, 0.9, 0.9]
    )

    actions = choose(exploration, output, step_metadata([1, 1, 1, 1, 0], step=50))

    expected = np.array([0.5, 0.3 * np.exp(-1), 0.2 * np.exp(1 / 3), 0.0, 0.0])
    np.testing.assert_allclose(
        np.bincount(actions, minlength=5) / len(actions),
        expected / expected.sum(),
        atol=0.03,
    )


def test_value_gap_temperature_needs_action_values_and_no_move_temperature():
    exploration = Exploration(value_gap_temperature=0.03)

    with pytest.raises(ValueError):
        choose(exploration, eval_output(0, [0.5, 0.5]), step_metadata([1, 1]))
    with pytest.raises(ValueError):
        Exploration(temperature=MoveTemperature(), value_gap_temperature=0.03)
    with pytest.raises(ValueError):
        Exploration(value_gap_temperature=0.0)


def test_value_gap_temperature_plays_a_move_the_search_visited(ttt, make_search):
    search = make_search()
    step = jax.jit(
        partial(
            step_env_and_evaluator,
            params=None,
            evaluator=search.evaluator,
            env_step_fn=ttt.step_fn,
            env_init_fn=ttt.init_fn,
            max_steps=9,
            choose_action=Exploration(value_gap_temperature=0.03).choose_action,
        )
    )
    env_state, meta = ttt.init_fn(jax.random.PRNGKey(0))

    output, *_ = step(
        jax.random.PRNGKey(1),
        env_state=env_state,
        env_state_metadata=meta,
        eval_state=search.init(),
    )

    assert output.policy_weights[output.action] > 0


@pytest.mark.parametrize("step, sampled", [(23, True), (24, False)])
def test_value_gap_temperature_with_num_sampling_moves_turns_greedy_after_them(
    step, sampled
):
    exploration = Exploration(value_gap_temperature=0.05, num_sampling_moves=24)
    # two equally valued moves: sampled about 60 / 40 by their weights, or always the first
    output = eval_output(1, [0.6, 0.4], action_values=[0.1, 0.1])

    actions = choose(exploration, output, step_metadata([1, 1], step=step))

    if sampled:
        assert (actions == 0).mean() == pytest.approx(0.6, abs=0.03)
    else:
        assert (actions == 0).all()
