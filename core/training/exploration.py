from dataclasses import dataclass

import jax
import jax.numpy as jnp

from core.evaluators.evaluator import EvalOutput
from core.types import StepMetadata


@dataclass(frozen=True)
class MoveTemperature:
    """A temperature for the move played that decays through the game, as KataGo's self-play
    (`chosenMoveTemperatureEarly` 0.75, `chosenMoveTemperature` 0.15 and
    `chosenMoveTemperatureHalflife` 19 moves on 19x19): `late + (early - late) * 0.5 ** (moves /
    halflife)`, where `moves` counts from `start`. It never reaches 0, so every move is sampled.

    Attributes:
        early: the temperature at `start`
        late: the temperature it decays towards
        halflife: moves over which its distance from `late` halves
        start: the move it starts decaying from (`early` before it); moves count as
            `StepMetadata.step` does, e.g. from the standard start including an opening's moves
    """

    early: float = 0.75
    late: float = 0.15
    halflife: float = 8.0
    start: int = 0

    def __post_init__(self):
        if not (0 < self.late <= self.early and self.halflife > 0 and self.start >= 0):
            raise ValueError(
                "MoveTemperature needs 0 < late <= early, a positive halflife and start "
                f"at least 0, got {self}"
            )

    def at(self, step: jax.Array) -> jax.Array:
        """The temperature at move `step`."""
        moves = jnp.maximum(step - self.start, 0)
        return self.late + (self.early - self.late) * 0.5 ** (moves / self.halflife)

    def get_config(self) -> dict:
        return {
            "early": self.early,
            "late": self.late,
            "halflife": self.halflife,
            "start": self.start,
        }


def sample_legal(key: jax.Array, logits: jax.Array, mask: jax.Array) -> jax.Array:
    """Samples an action from `logits`, or uniformly among the legal actions in `mask` if every
    logit is -inf (all-zero weights over the legal moves, e.g. a search of no visits)."""
    logits = jnp.where(
        jnp.isneginf(logits).all(), jnp.where(mask, 0.0, -jnp.inf), logits
    )
    return jax.random.categorical(key, logits)


@dataclass(frozen=True)
class Exploration:
    """Chooses the move data collection actually plays, given the evaluator's output.

    The evaluator's `policy_weights` (for MCTS, the root visit distribution) stay the
    policy training target either way: only the move played changes, so these settings
    change which positions collection reaches, not the targets it trains on there.

    Applied by the `Trainer` to data collection only; test games play the evaluator's own move.

    Attributes:
        num_sampling_moves: play the evaluator's move for the first `num_sampling_moves`
            moves of an episode, then the action with the highest policy weight (ties broken
            at random). With an MCTS evaluator at temperature 1 this is AlphaZero's schedule
            (`num_sampling_moves = 30` in its pseudocode): sample in proportion to visit counts
            early, play the most-visited move after.
            It explores *less* than sampling every move, trading late-game variety for value
            targets that reflect good play. None (the default) plays the evaluator's move
            throughout.
        random_move_prob: probability of playing a uniformly random legal move instead,
            on every move. Not part of AlphaZero, whose only other source of variety is root
            Dirichlet noise: this is epsilon-greedy exploration on top. Keeps collection visiting
            positions a sharpened policy never reaches on its own (e.g. after an opponent's
            blunder), at the cost of value targets that partly reflect the random moves.
        temperature: instead of `num_sampling_moves`' schedule, sample every move from the
            policy weights raised to 1 / `temperature.at(step)` (see `MoveTemperature`): KataGo's
            schedule, sharpening through the game without ever turning greedy. The policy weights
            are the evaluator's target (for MCTS by default the root's visits, or pruned visits
            when policy target pruning is enabled), whatever move it chose itself.
        value_gap_temperature: sample in proportion to each move's policy weight times
            `exp(-gap / value_gap_temperature)`, rather than the weight alone, where `gap` is how far its value
            falls below the value of the move with the highest weight, in expected score (half
            the difference of values running from -1, a loss, to 1, a win). A move the search
            rates nearly as good as its favourite keeps about its share of the weight, and one
            it rates clearly worse is almost never played; one rated
            better than the favourite gets more than its share. Moves with no weight (for MCTS,
            the unvisited ones) are never played. Needs an evaluator whose output carries
            `action_values`, such as MCTS. Leela Chess Zero's `--temp-value-cutoff` is the hard
            version: sample by visits among the moves within a fixed gap. With
            `num_sampling_moves`, it samples only the first `num_sampling_moves` moves and plays
            the highest-weight move after, so that later sampled moves don't add noise to the
            results earlier positions are labelled with; without, it samples every move.

    All are applied with traced arithmetic, so a schedule or adaptive controller can later
    pass them in as traced values. Changing the attributes of a `Trainer`'s instance between
    epochs has no effect: its data collection is compiled once, with these values baked in.
    """

    num_sampling_moves: int | None = None
    random_move_prob: float = 0.0
    temperature: MoveTemperature | None = None
    value_gap_temperature: float | None = None

    def __post_init__(self):
        if self.temperature is not None and (
            self.num_sampling_moves is not None
            or self.value_gap_temperature is not None
        ):
            raise ValueError(
                "temperature replaces num_sampling_moves and value_gap_temperature: pass one"
            )
        if self.value_gap_temperature is not None and self.value_gap_temperature <= 0:
            raise ValueError("value_gap_temperature must be positive")

    def choose_action(
        self, key: jax.Array, output: EvalOutput, metadata: StepMetadata
    ) -> jax.Array:
        """Chooses the move to play.

        Args:
            key: rng
            output: the evaluator's output for the current environment state
            metadata: metadata of the current environment state; `step` counts the moves
                played so far this episode, `action_mask` marks the legal actions

        Returns:
            jax.Array: the action to play
        """
        greedy_key, random_key, explore_key = jax.random.split(key, 3)
        mask = metadata.action_mask
        action = output.action
        if self.temperature is not None:
            temperature = self.temperature.at(metadata.step)
            # in logs, so that a sharp temperature doesn't underflow the small weights to 0
            logits = jnp.where(
                mask & (output.policy_weights > 0),
                jnp.log(jnp.maximum(output.policy_weights, 1e-30)) / temperature,
                -jnp.inf,
            )
            action = sample_legal(greedy_key, logits, mask)
        if self.value_gap_temperature is not None:
            if output.action_values is None:
                raise ValueError(
                    "value_gap_temperature needs an evaluator whose output has action_values"
                )
            weights = output.policy_weights
            favourite = jnp.argmax(jnp.where(mask, weights, -jnp.inf))
            gap = (output.action_values[favourite] - output.action_values) / 2
            logits = jnp.where(
                mask & (weights > 0),
                jnp.log(jnp.maximum(weights, 1e-30)) - gap / self.value_gap_temperature,
                -jnp.inf,
            )
            action = sample_legal(greedy_key, logits, mask)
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

    def get_config(self) -> dict:
        """Returns the configuration of the exploration settings. Used for logging."""
        config: dict = {
            "num_sampling_moves": self.num_sampling_moves,
            "random_move_prob": self.random_move_prob,
        }
        if self.temperature is not None:
            config["temperature"] = self.temperature.get_config()
        if self.value_gap_temperature is not None:
            config["value_gap_temperature"] = self.value_gap_temperature
        return config
