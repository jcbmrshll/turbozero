import jax.numpy as jnp
import numpy as np
import pytest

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
    from turbozero.evaluators.random_evaluator import RandomEvaluator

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


def test_two_player_validator_needs_an_even_number_of_episodes(ttt, scripted):
    with pytest.raises(ValueError, match="even"):
        TwoPlayerValidator(
            scripted.first_legal,
            scripted.first_legal,
            ttt.step_fn,
            lambda key: ttt.init_fn(0),
            MAX_STEPS,
            num_episodes=3,
            name="baseline",
        )
