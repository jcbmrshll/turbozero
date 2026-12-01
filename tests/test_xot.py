"""xot.py's init fn: a start looked up from its table is the opening played from the standard
start, for either player moving first."""

import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "examples" / "othello"))

from game import env
from xot import load_xot, make_xot_init_fn


def test_starts_are_the_openings_played():
    openings = load_xot()[:50]
    init_fn = jax.jit(make_xot_init_fn(openings, standard_start_fraction=0.0))
    first_players = set()
    for seed in range(40):
        key = jax.random.PRNGKey(seed)
        state, _ = init_fn(key)
        # the draws init_fn makes from its key
        init_key, pick_key, _ = jax.random.split(key, 3)
        played = env.init(init_key)
        first_players.add(int(played.current_player))
        opening = openings[int(jax.random.randint(pick_key, (), 0, len(openings)))]
        for move in opening:
            played = env.step(played, jnp.int32(move))
        for a, b in zip(jax.tree.leaves(state), jax.tree.leaves(played)):
            assert np.array_equal(a, b)
    assert first_players == {0, 1}


def test_standard_starts_are_the_initial_position():
    init_fn = jax.jit(make_xot_init_fn(load_xot()[:50], standard_start_fraction=1.0))
    key = jax.random.PRNGKey(3)
    state, _ = init_fn(key)
    for a, b in zip(
        jax.tree.leaves(state), jax.tree.leaves(env.init(jax.random.split(key, 3)[0]))
    ):
        assert np.array_equal(a, b)
