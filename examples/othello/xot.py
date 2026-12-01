"""XOT openings: 10,784 eight-move Othello openings, each ending in a position Edax
(searching 16 moves ahead) judges nearly even, within 2 discs.

Starting games from them instead of the initial position gives deterministic players
varied, balanced games: the usual way to test Othello programs against each other (e.g.
OLIVAW against Edax, https://arxiv.org/abs/2103.17228), each opening played twice with
the colors swapped.

The list, `xot-openings.txt`, is Matthias Berg's "large" XOT list
(https://berg.earthlingz.de/xot/), as used by Egaroucid, NBoard and others.
"""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from game import action, env, metadata

XOT_PATH = Path(__file__).parent / "xot-openings.txt"
# the openings engine-labelled sets take positions from, which evaluation matches leave out
# (`--starts xot-heldout`), so that a set's positions are never from the games that measure a
# network; never edited, since a match draws its openings again whenever it continues
SET_OPENINGS_PATH = Path(__file__).parent / "xot-set-openings.txt"
# each held-out opening's start valued by Neural Reversi at level 26, for the player to move
# (black), in discs: XOT's own check (Edax, 16 moves ahead) leaves many starts 2+ discs from
# even at that depth, and a game from those is mostly decided by its colour
VALUES_PATH = Path(__file__).parent / "xot-heldout-values.txt"
# the starts `xot-balanced` draws from: valued within this many discs of even
BALANCED_DISCS = 0


def load_xot(path: str | Path = XOT_PATH) -> np.ndarray:
    """The XOT openings as actions, one row of 8 per opening (black moves first).

    Args:
        path: (optional) an opening list, one opening a line in square names, e.g.
            "f5d6c4d3c2b3b4b5"
    """
    lines = Path(path).read_text().split()
    return np.array(
        [[action(line[i : i + 2]) for i in range(0, len(line), 2)] for line in lines],
        dtype=np.int32,
    )


def set_openings(path: str | Path = SET_OPENINGS_PATH) -> np.ndarray:
    """The XOT openings (indices into `load_xot`'s rows) engine-labelled sets may take
    positions from (see `SET_OPENINGS_PATH`)."""
    return np.loadtxt(path, dtype=np.int64, comments="#", ndmin=1)


def held_out_openings(path: str | Path = SET_OPENINGS_PATH) -> np.ndarray:
    """Every other XOT opening: those evaluation matches draw from with `xot-heldout`."""
    return np.setdiff1d(np.arange(len(load_xot())), set_openings(path))


def opening_values(path: str | Path = VALUES_PATH) -> tuple[np.ndarray, np.ndarray]:
    """The held-out openings (indices into `load_xot`'s rows) and their starts' values (see
    `VALUES_PATH`)."""
    table = np.loadtxt(path, dtype=np.int64, comments="#", ndmin=2)
    return table[:, 0], table[:, 1]


def balanced_openings(
    discs: int = BALANCED_DISCS, path: str | Path = VALUES_PATH
) -> np.ndarray:
    """The held-out openings whose starts are valued within `discs` of even: those evaluation
    matches draw from with `xot-balanced`, where a game is decided by play more than by colour."""
    index, value = opening_values(path)
    return index[np.abs(value) <= discs]


def make_xot_init_fn(openings: np.ndarray, standard_start_fraction: float):
    """An env init fn (see game.init_fn) that starts most episodes from a random one of
    `openings`, already played, and the rest (`standard_start_fraction` of them) from the
    standard start, so that the network still learns the first moves too.

    Each opening is played once here, from either player moving first, into a table of starts:
    a new game looks its start up rather than playing the opening's moves, which in self-play
    ran for every game at every advance (under vmap, whether or not a game had ended)."""
    moves = jnp.asarray(openings)
    standard = env.init(jax.random.PRNGKey(0))

    def played(first_player: jax.Array, opening: jax.Array):
        state = standard.replace(current_player=first_player)  # type: ignore[attr-defined]
        return jax.lax.fori_loop(
            0, moves.shape[1], lambda ply, s: env.step(s, opening[ply]), state
        )

    # (first player, opening, ...) starts
    starts = jax.tree.map(
        np.asarray,
        jax.jit(
            jax.vmap(jax.vmap(played, (None, 0)), (0, None)),
        )(jnp.arange(2, dtype=jnp.int32), moves),
    )

    def init_fn(key):
        init_key, pick_key, standard_key = jax.random.split(key, 3)
        state = env.init(init_key)
        opening = jax.random.randint(pick_key, (), 0, len(moves))
        from_opening = jax.random.uniform(standard_key) >= standard_start_fraction
        start = jax.tree.map(
            lambda x: jnp.asarray(x)[state.current_player, opening], starts
        )
        state = jax.tree.map(
            lambda new, old: jnp.where(from_opening, new, old), start, state
        )
        return state, metadata(state)

    return init_fn
