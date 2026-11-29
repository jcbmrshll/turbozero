"""Self-play exploration: the move self-play plays, chosen from the evaluator's output,
while the evaluator's policy weights stay the training target."""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from turbozero.evaluators.evaluator import EvalOutput
from turbozero.training.exploration import Exploration
from turbozero.types import StepMetadata

NUM_SAMPLES = 4000


def eval_output(action, policy_weights):
    return EvalOutput(
        eval_state=jnp.zeros(()),
        action=jnp.array(action),
        policy_weights=jnp.asarray(policy_weights, dtype=jnp.float32),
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
