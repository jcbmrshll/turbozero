"""pgx's Othello with a faster move: the same states, rewards and legal moves, computed from a table
of the board's rays rather than pgx's loops over directions.

pgx finds a move's flips and the next player's legal moves by shifting the whole board along each
of the 8 directions in turn, in two `fori_loop`s whose shifts are traced values. On a GPU that is
over a hundred kernels a step, each doing next to nothing but taking a launch's time, and MCTS
steps the game once every search cycle: with a 2x16 network it was a quarter of self-play's GPU
time. Here a move's flips are read along the 8 rays from its square only, and the legal moves
along every square's rays at once, from a constant table: a few kernels a step."""

import jax
import jax.numpy as jnp
import numpy as np
from pgx.othello import FALSE, TRUE, GameState, _get_reward
from pgx.othello import Othello as PgxOthello

# the 8 directions, as (row, column) steps
DIRECTIONS = tuple((dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx)


def make_rays() -> np.ndarray:
    """(65, 8, 7): from each square, the squares 1 to 7 steps away in each direction, row by row
    as actions; 64 (no square) past the board's edge, and for the pass (action 64)."""
    rays = np.full((65, len(DIRECTIONS), 7), 64, np.int32)
    for square in range(64):
        row, col = divmod(square, 8)
        for d, (dy, dx) in enumerate(DIRECTIONS):
            for k in range(1, 8):
                r, c = row + k * dy, col + k * dx
                if 0 <= r < 8 and 0 <= c < 8:
                    rays[square, d, k - 1] = r * 8 + c
    return rays


RAYS = make_rays()


def bracketed(mover: jax.Array, other: jax.Array, rays: jax.Array) -> jax.Array:
    """How many of `other`'s discs each ray starts with, where `mover`'s next disc along it closes
    them (0 where it doesn't): the discs a move from the rays' square flips along each.

    Args:
        mover: (64,) bool, the discs of the player moving
        other: (64,) bool, the other player's
        rays: (..., 7) squares, 64 past the edge (see `make_rays`)

    Returns:
        (...,) int32 counts
    """
    mine = jnp.append(mover, False)[rays]
    theirs = jnp.append(other, False)[rays]
    count = jnp.cumprod(theirs, axis=-1, dtype=jnp.int32).sum(-1)
    # the square after the run; a run to the edge (7) has none
    closed = jnp.take_along_axis(mine, jnp.minimum(count, 6)[..., None], axis=-1)[
        ..., 0
    ] & (count < 7)
    return jnp.where(closed, count, 0)


def step(state, action: jax.Array):
    """pgx's `othello._step`, the same in every field of the state it returns."""
    board = state._x.board
    my = board > 0
    opp = board < 0
    rays = jnp.asarray(RAYS)

    # the action's flips: along each ray from its square, the run of opponent discs it brackets
    # (none for the pass, whose rays are all off the board)
    runs = bracketed(my, opp, rays[action])
    flipped = jnp.where(jnp.arange(1, 8) <= runs[:, None], rays[action], 64)
    rev = jnp.zeros(65, jnp.bool_).at[flipped.reshape(-1)].set(TRUE)[:64]
    my ^= (jnp.arange(64) == action) | rev
    opp ^= rev
    emp = ~(my | opp)
    # the next player's (opp's) moves: empty squares from which a ray of my discs is closed by
    # theirs
    legal_action = emp & (bracketed(opp, my, rays[:64]) > 0).any(-1)

    over = (
        (jnp.count_nonzero(my | opp) == 64)
        | ~opp.any()
        | (state._x.passed & (action == 64))
    )
    reward = jnp.where(
        over, _get_reward(my, opp, state.current_player), jnp.zeros(2, jnp.float32)
    )
    return state.replace(
        current_player=1 - state.current_player,
        _x=GameState(
            turn=1 - state._x.turn,
            board=-jnp.where(jnp.int32(opp), -1, jnp.int32(my)),
            passed=action == 64,
        ),
        legal_action_mask=state.legal_action_mask.at[:64]
        .set(legal_action)
        .at[64]
        .set(~legal_action.any()),
        rewards=reward,
        terminated=jnp.where(over, TRUE, FALSE),
    )


class Othello(PgxOthello):
    """pgx's Othello environment, with `step` as its move."""

    def _step(self, state, action, key):
        del key
        return step(state, action)
