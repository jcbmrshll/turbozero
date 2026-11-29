from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from conftest import ScriptedEvaluator

from turbozero.evaluators.evaluator import EvalOutput
from turbozero.evaluators.random_evaluator import RandomEvaluator
from turbozero.validation import TwoPlayerValidator

MAX_STEPS = 10


@pytest.mark.parametrize(
    "rewards, win_rate, loss_rate",
    [
        # won by whoever moves first: with the agent first in exactly half the games, it wins half
        ((1.0, -1.0), 0.5, 0.5),
        # drawn
        ((0.0, 0.0), 0.0, 0.0),
    ],
)
def test_two_player_validator_reports_win_and_loss_rates(
    fixed_length_env, scripted, rewards, win_rate, loss_rate
):
    env = fixed_length_env(length=3, rewards=rewards)
    validator = TwoPlayerValidator(
        scripted.first_legal,
        scripted.first_legal,
        env.step_fn,
        env.init_fn,
        MAX_STEPS,
        num_episodes=8,
        name="baseline",
    )

    metrics = validator({"w": jnp.ones(3)})

    np.testing.assert_array_equal(metrics["baseline_win_rate"], win_rate)
    np.testing.assert_array_equal(metrics["baseline_loss_rate"], loss_rate)
    np.testing.assert_array_equal(
        metrics["baseline_avg_outcome"], (rewards[0] + rewards[1]) / 2
    )


def test_two_player_validator_plays_the_same_games_every_call(ttt):
    validator = TwoPlayerValidator(
        RandomEvaluator(),
        RandomEvaluator(),
        ttt.step_fn,
        lambda key: ttt.init_fn(0),
        9,
        num_episodes=64,
        name="random",
    )

    first, second = validator(None), validator(None)

    assert {k: float(v) for k, v in first.items()} == {
        k: float(v) for k, v in second.items()
    }


class PreferredAction(ScriptedEvaluator):
    """Plays the legal action `params` weighs most."""

    def evaluate(self, key, eval_state, env_state, root_metadata, params, env_step_fn):
        action = jnp.argmax(jnp.where(root_metadata.action_mask, params, -jnp.inf))
        return EvalOutput(
            eval_state=replace(eval_state, moves=eval_state.moves + 1),
            action=action,
            policy_weights=jax.nn.one_hot(action, 9),
        )


def test_two_player_validator_plays_the_agent_with_the_weights_it_is_given(
    ttt, scripted
):
    validator = TwoPlayerValidator(
        PreferredAction(),
        scripted.first_legal,
        ttt.step_fn,
        lambda key: ttt.init_fn(0),
        9,
        num_episodes=4,
        name="first",
    )
    # `beats_first_legal`'s order, then first_legal's own
    winning = (
        jnp.zeros(9).at[jnp.array([4, 2, 6, 0, 8, 1, 3, 5, 7])].set(-jnp.arange(9.0))
    )
    mirror = -jnp.arange(9.0)

    wins, mirrored = validator(winning), validator(mirror)

    assert float(wins["first_win_rate"]) == 1
    # first_legal against itself: whoever moves first wins
    assert float(mirrored["first_win_rate"]) == 0.5
    assert float(mirrored["first_loss_rate"]) == 0.5
