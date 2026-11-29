from dataclasses import dataclass

import jax
import jax.numpy as jnp

from turbozero.evaluators.evaluator import EvalOutput
from turbozero.types import StepMetadata


@dataclass(frozen=True)
class Exploration:
    """Chooses the move self-play plays, given the evaluator's output.

    Only the move played changes: the evaluator's `policy_weights` (for MCTS,
    the root's visit distribution) stay the policy target, so these settings
    change which positions self-play reaches, not the targets it stores there.

    Attributes:
        num_sampling_moves: play the evaluator's move for the first
            `num_sampling_moves` moves of an episode, then the action with the
            highest policy weight (ties broken at random). With MCTS at
            temperature 1 this is AlphaZero's schedule (30 moves in its
            pseudocode): sample in proportion to visit counts early, play the
            most-visited move after. It explores less than sampling every
            move, trading variety late in episodes for value targets that
            reflect good play. None (the default) plays the evaluator's move
            throughout.
        random_move_prob: the probability of playing a uniformly random legal
            move instead, on every move: epsilon-greedy exploration, which
            AlphaZero doesn't use (its only other source of variety is root
            noise). It keeps self-play visiting positions a sharpened policy
            never reaches on its own, at the cost of value targets that partly
            reflect the random moves.
    """

    num_sampling_moves: int | None = None
    random_move_prob: float = 0.0

    def choose_action(
        self, key: jax.Array, output: EvalOutput, metadata: StepMetadata
    ) -> jax.Array:
        """Chooses the move to play from `output`, the evaluator's for the
        position `metadata` describes (its `step` counts the moves played so
        far this episode)."""
        greedy_key, random_key, explore_key = jax.random.split(key, 3)
        mask = metadata.action_mask
        action = output.action
        if self.num_sampling_moves is not None:
            weights = jnp.where(mask, output.policy_weights, -jnp.inf)
            best = mask & (weights == weights.max())
            greedy = jax.random.choice(greedy_key, mask.shape[-1], p=best / best.sum())
            action = jnp.where(metadata.step < self.num_sampling_moves, action, greedy)
        random_action = jax.random.choice(
            random_key, mask.shape[-1], p=mask / mask.sum()
        )
        explore = jax.random.uniform(explore_key) < self.random_move_prob
        return jnp.where(explore, random_action, action)
