from functools import partial
from typing import Any, Protocol

import jax
import jax.numpy as jnp

from turbozero.episodes import two_player_episode
from turbozero.evaluators.evaluator import Evaluator
from turbozero.types import EnvInitFn, EnvStepFn


class Validator(Protocol):
    """Measures a network's weights apart from its training data, e.g. by
    games against a fixed opponent: called with (parameters, network state),
    it returns metrics by name. `get_config` describes it for the run's config.
    """

    def __call__(self, params: Any) -> dict[str, jax.Array]: ...

    def get_config(self) -> dict: ...


class TwoPlayerValidator:
    """Plays `num_episodes` games of `evaluator`, with the weights it's called
    with, against `baseline_evaluator`. It returns `<name>_avg_outcome` (the
    mean final reward), `<name>_win_rate` and `<name>_loss_rate` (the rest are
    draws).

    The games' keys are drawn once from `seed`, so every call plays from the
    same starts with the same randomness, and calls differ only by the weights.
    `evaluator` moves first in exactly half of the games: with the turn order
    fixed across each half, each step runs only the evaluator to move.
    """

    def __init__(
        self,
        evaluator: Evaluator,
        baseline_evaluator: Evaluator,
        env_step_fn: EnvStepFn,
        env_init_fn: EnvInitFn,
        max_steps: int,
        num_episodes: int,
        name: str,
        seed: int = 0,
    ):
        """
        Args:
            evaluator: plays with the weights, e.g. a search evaluating leaves
                with the network; typically without root noise
                (`dirichlet_epsilon=0.0`), to measure play rather than
                exploration
            baseline_evaluator: its opponent, called without parameters
            env_init_fn: the games' starts
            max_steps: games still running after this many steps are scored as
                they stand (see `turbozero.episodes.two_player_episode`)
            num_episodes: games per call, an even number
            name: prefixes the metrics
            seed: draws the games' keys
        """
        assert num_episodes % 2 == 0
        self.name = name
        self.num_episodes = num_episodes
        self.evaluator = evaluator
        self.baseline_evaluator = baseline_evaluator
        self.seed = seed
        keys = jax.random.split(jax.random.PRNGKey(seed), num_episodes)
        half = num_episodes // 2
        game = partial(
            two_player_episode,
            evaluator_1=evaluator,
            evaluator_2=baseline_evaluator,
            params_2=None,
            env_step_fn=env_step_fn,
            env_init_fn=env_init_fn,
            max_steps=max_steps,
        )

        @jax.jit
        def play(params: Any) -> jax.Array:
            first = jax.vmap(lambda k: game(k, params_1=params, p1_first=True))
            second = jax.vmap(lambda k: game(k, params_1=params, p1_first=False))
            return jnp.concatenate([first(keys[:half]), second(keys[half:])])

        self._play = play

    def get_config(self) -> dict:
        return {
            "name": self.name,
            "num_episodes": self.num_episodes,
            "seed": self.seed,
            "evaluator": self.evaluator.__class__.__name__,
            "evaluator_config": self.evaluator.get_config(),
            "baseline_evaluator": self.baseline_evaluator.__class__.__name__,
            "baseline_evaluator_config": self.baseline_evaluator.get_config(),
        }

    def __call__(self, params: Any) -> dict[str, jax.Array]:
        """Plays the games with `params`, the agent's (parameters, network
        state).
        """
        results = self._play(params)
        return {
            f"{self.name}_avg_outcome": results[:, 0].mean(),
            f"{self.name}_win_rate": (results[:, 0] > results[:, 1]).mean(),
            f"{self.name}_loss_rate": (results[:, 0] < results[:, 1]).mean(),
        }
