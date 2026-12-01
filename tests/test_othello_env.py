"""othello_env.py's move: the same as pgx's Othello in every field, for every legal move of
positions along random games."""

import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import pgx

sys.path.insert(0, str(Path(__file__).parent.parent / "examples" / "othello"))

from othello_env import Othello


def test_every_legal_move_matches_pgx_along_random_games():
    pgx_env, env = pgx.make("othello"), Othello()
    games = 16

    @jax.jit
    def differences(states):
        def every_action(state):
            actions = jnp.arange(65)
            theirs = jax.vmap(pgx_env.step, (None, 0))(state, actions)
            ours = jax.vmap(env.step, (None, 0))(state, actions)
            differ = jax.tree.map(
                lambda a, b: jnp.any((a != b).reshape(65, -1), -1), theirs, ours
            )
            return (
                jax.tree.reduce(jnp.logical_or, differ) & state.legal_action_mask
            ).sum()

        return jax.vmap(every_action)(states).sum()

    @jax.jit
    def random_move(key, states):
        move_key, init_key = jax.random.split(key)
        noise = jax.random.uniform(move_key, states.legal_action_mask.shape)
        actions = jnp.where(states.legal_action_mask, noise, -1).argmax(-1)
        states = jax.vmap(pgx_env.step)(states, actions)
        ended, passes = states.terminated.sum(), (actions == 64).sum()
        # finished games start again
        fresh = jax.vmap(pgx_env.init)(jax.random.split(init_key, games))
        return (
            ended,
            passes,
            jax.tree.map(
                lambda a, b: jnp.where(
                    states.terminated.reshape((-1,) + (1,) * (a.ndim - 1)), b, a
                ),
                states,
                fresh,
            ),
        )

    key = jax.random.PRNGKey(0)
    states = jax.vmap(pgx_env.init)(jax.random.split(key, games))
    ended = passes = 0
    for i in range(100):
        assert int(differences(states)) == 0
        e, p, states = random_move(jax.random.fold_in(key, i), states)
        ended, passes = ended + int(e), passes + int(p)
    # games were played to the end, passes included
    assert ended >= games and passes > 0
