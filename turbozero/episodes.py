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

    Each episode starts from its own `env_init_fn` state with the agents in a
    random turn order: a random permutation of them takes the players in turn
    from the one to move first (by player id, cyclically). Episodes play in
    rounds in which each agent in turn runs its evaluator once on the batch
    and moves in the episodes where it's to move, while the others wait. So
    with two agents every episode moves in step with the rest after at most
    one wait; with more, turn orders that aren't a rotation of `agents` also
    wait within rounds.

    Episodes run `batch_size` at a time (by default all at once), one batch
    after another, so only one batch's states are in memory at once; each
    episode is the same whatever the batch size. An episode still going after
    `max_steps` steps is truncated: it's scored with the rewards of its last
    step (0 in environments that only reward their end).
    """
    batch_size = batch_size or num_episodes
    assert num_episodes % batch_size == 0, "batch_size must divide num_episodes"
    n = len(agents)
    split = jax.vmap(jax.random.split, in_axes=(0, None))
    # leaf by leaf, each episode's from `new` where its `condition`, else `old`
    select = jax.vmap(where_tree)

    def move(i: int, waiting: jax.Array, episodes: tuple) -> tuple:
        """Has agent `i` choose and play a move in the episodes not `waiting`;
        every agent's evaluator then steps with it, e.g. to reuse its search
        tree."""
        keys, env_state, metadata, eval_states, outcomes, _ = episodes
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
        moved = (keys, env_state, metadata, eval_states, outcomes, ended)
        return select(waiting, episodes, moved)

    def play_batch(keys: jax.Array) -> jax.Array:
        env_keys, order_keys, keys = jnp.unstack(split(keys, 3), axis=1)
        env_state, metadata = jax.vmap(env_init_fn)(env_keys)
        eval_states = tuple(
            jax.vmap(evaluator.init)(env_state) for evaluator, _ in agents
        )
        # order[e, k]: the agent of the k-th player from episode e's first
        order = jax.vmap(jax.random.permutation, in_axes=(0, None))(order_keys, n)
        first = metadata.cur_player_id

        def play_round(episodes: tuple, _: Any) -> tuple[tuple, None]:
            for i in range(n):
                turn = (episodes[2].cur_player_id - first) % n
                to_move = jnp.take_along_axis(order, turn[:, None], axis=1)[:, 0]
                # completed episodes keep their final state
                waiting = episodes[-1] | (to_move != i)
                episodes = jax.lax.cond(
                    waiting.all(), lambda e: e, partial(move, i, waiting), episodes
                )
            return episodes, None

        completed = jnp.zeros(batch_size, dtype=jnp.bool_)
        outcomes = jnp.zeros((batch_size, n), dtype=jnp.float32)
        episodes = (keys, env_state, metadata, eval_states, outcomes, completed)
        # every round moves each unfinished episode at least once
        episodes, _ = jax.lax.scan(play_round, episodes, None, length=max_steps)
        # agent j's reward: that of the player it took
        players = (first[:, None] + jnp.argsort(order, axis=1)) % n
        return jnp.take_along_axis(episodes[4], players, axis=1)

    keys = jax.random.split(key, num_episodes)
    batches = keys.reshape(-1, batch_size, *keys.shape[1:])
    return jax.lax.map(play_batch, batches).reshape(num_episodes, n)
