from collections.abc import Sequence
from functools import partial
from typing import Any

import jax
import jax.numpy as jnp

from turbozero.evaluators.evaluator import Evaluator
from turbozero.pytree_utils import where_tree
from turbozero.types import EnvInitFn, EnvStepFn


def play_episodes(
    key: jax.Array,
    agents: Sequence[tuple[Evaluator, Any]],
    env_init_fn: EnvInitFn,
    env_step_fn: EnvStepFn,
    num_episodes: int,
    max_steps: int,
    batch_size: int | None = None,
) -> jax.Array:
    """Plays `num_episodes` episodes between `agents` (each an evaluator and
    its network's params) and returns each agent's outcome (final reward) in
    each episode, shaped (num_episodes, agents).

    Agents are seated in turn order: `agents[0]` plays the player to move
    first in each episode, `agents[1]` the next player id after it (cyclically),
    and so on, whatever ids the environment gives its players; rotate `agents`
    for other seatings. Each move is made by the agent of the episode's
    `cur_player_id`. Each turn, every agent with an unfinished episode to move
    in runs its evaluator on the whole batch and keeps the moves of those
    episodes, so when the episodes move in lockstep only one agent's runs.
    Episodes run `batch_size` at a time (by default all at once), one batch
    after another, so a smaller batch fits more episodes in memory; each
    episode's outcome is the same whatever the batch size. An episode still
    going after `max_steps` steps is truncated: it's scored with the rewards of
    its last step (0 in environments that only reward their end).
    """
    batch_size = batch_size or num_episodes
    assert num_episodes % batch_size == 0, "batch_size must divide num_episodes"
    split = jax.vmap(jax.random.split, in_axes=(0, None))
    # leaf by leaf, each episode's from `new` where its `condition`, else `old`
    select = jax.vmap(where_tree)

    def move(i: int, waiting: jax.Array, episodes: tuple) -> tuple:
        """Has agent `i` choose and play a move in the episodes not `waiting`;
        every agent's evaluator then steps with it, e.g. to reuse its search
        tree."""
        keys, env_state, metadata, eval_states, outcomes, first, _ = episodes
        step_keys, keys = jnp.unstack(split(keys, 2), axis=1)
        _, evaluate_keys = jnp.unstack(split(step_keys, 2), axis=1)
        evaluator, params = agents[i]
        output = jax.vmap(
            lambda k, s, e, m: evaluator.evaluate(k, s, e, m, params, env_step_fn)
        )(evaluate_keys, eval_states[i], env_state, metadata)
        env_state, metadata = jax.vmap(env_step_fn)(env_state, output.action)
        eval_states = list(eval_states)
        eval_states[i] = output.eval_state
        eval_states = tuple(
            jax.vmap(agent.step)(eval_state, output.action)
            for (agent, _), eval_state in zip(agents, eval_states)
        )
        # `step` counts the steps taken so far
        ended = metadata.terminated | (metadata.step >= max_steps)
        outcomes = jnp.where(ended[:, None], metadata.rewards, outcomes)
        moved = (keys, env_state, metadata, eval_states, outcomes, first, ended)
        return select(waiting, episodes, moved)

    def turn(episodes: tuple, _: Any) -> tuple[tuple, None]:
        first, completed = episodes[-2], episodes[-1]
        # the agent to move: its seat after the episode's first player
        to_move = (episodes[2].cur_player_id - first) % len(agents)
        for i in range(len(agents)):
            # agent i moves where it's to move; completed episodes keep their
            # final state
            waiting = completed | (to_move != i)
            episodes = jax.lax.cond(
                waiting.all(), lambda e: e, partial(move, i, waiting), episodes
            )
        return episodes, None

    def play_batch(keys: jax.Array) -> jax.Array:
        env_keys, _, keys = jnp.unstack(split(keys, 3), axis=1)
        env_state, metadata = jax.vmap(env_init_fn)(env_keys)
        eval_states = tuple(
            jax.vmap(evaluator.init)(env_state) for evaluator, _ in agents
        )
        completed = jnp.zeros(batch_size, dtype=jnp.bool_)
        outcomes = jnp.zeros((batch_size, len(agents)), dtype=jnp.float32)
        first = metadata.cur_player_id
        episodes = (keys, env_state, metadata, eval_states, outcomes, first, completed)
        episodes, _ = jax.lax.scan(turn, episodes, None, length=max_steps)
        # each agent's reward: that of the player in its seat
        seats = (first[:, None] + jnp.arange(len(agents))) % len(agents)
        return jnp.take_along_axis(episodes[4], seats, axis=1)

    keys = jax.random.split(key, num_episodes)
    batches = keys.reshape(-1, batch_size, *keys.shape[1:])
    return jax.lax.map(play_batch, batches).reshape(num_episodes, len(agents))
