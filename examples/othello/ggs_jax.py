"""On-the-fly JAX generator for GGS random start positions (`s8r12`, `s8r14`, etc.).

Implements `ggs.random_setup`, `ggs.random_setup_2` (Nicolet random) and `ggs.random_start`
using pure JAX array operations on `(64,) bool` boards and `othello_env.RAYS`, so local GPU
self-play (`train.py`) draws a fresh start from the full GGS opening space for every game
without a fixed opening table or host callbacks.
"""

import jax
import jax.numpy as jnp
import numpy as np
from game import env, metadata
from ggs import AVOID
from othello_env import RAYS, bracketed
from pgx.othello import GameState
from xot import make_xot_init_fn

# The 48 non-corner/non-X/non-C squares grouped into concentric rings from center out:
# ring 0 has 4 squares (d4..e5), ring 1 has 12 (c3..f6 minus center), rings 2 and 3 have 16 each.
_RINGS: tuple[np.ndarray, ...] = tuple(
    np.array(
        [
            s
            for s in range(64)
            if s not in AVOID
            and (max(abs(2 * (s % 8) - 7), abs(2 * (s // 8) - 7)) - 1) // 2 == ring
        ],
        dtype=np.int32,
    )
    for ring in range(4)
)
_NOT_AVOID = np.array([s not in AVOID for s in range(64)], dtype=bool)
_MAX_DISCS = sum(len(r) for r in _RINGS)


def _sample_squares(n: int, key: jax.Array) -> jax.Array:
    """`n` squares drawn ring-by-ring from center out, avoiding corners and their neighbours."""
    keys = jax.random.split(key, len(_RINGS))
    parts: list[jax.Array] = []
    remaining = n
    for ring, k in zip(_RINGS, keys, strict=True):
        if remaining <= 0:
            break
        if remaining >= len(ring):
            parts.append(jnp.asarray(ring))
            remaining -= len(ring)
        else:
            parts.append(jax.random.permutation(k, jnp.asarray(ring))[:remaining])
            remaining = 0
    return jnp.concatenate(parts)


def random_setup_jax(n: int, key: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
    """JAX equivalent of `ggs.random_setup(n)`: `(black, white, white_to_move)`."""
    n = min(max(n, 4), _MAX_DISCS)
    k_sq, k_odd, k_imb, k_col = jax.random.split(key, 4)
    squares = _sample_squares(n, k_sq)

    base_whites = n // 2
    if n % 2:
        whites = jnp.int32(base_whites) + jax.random.randint(
            k_odd, (), 0, 2, dtype=jnp.int32
        )
    else:
        whites = jnp.int32(base_whites)
    imbalance = whites // 3
    u = jax.random.uniform(k_imb, ())
    offset = jnp.floor(u * (2 * imbalance + 1)).astype(jnp.int32) - imbalance
    whites = whites + offset

    perm = jax.random.permutation(k_col, n)
    is_white = perm < whites
    white = jnp.zeros(64, jnp.bool_).at[squares].set(is_white)
    black = jnp.zeros(64, jnp.bool_).at[squares].set(~is_white)
    return black, white, jnp.bool_(n % 2 == 1)


def _rs2_attempt(
    n: int, key: jax.Array
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """One attempt of `ggs.random_setup_2(n)`: `(valid, black, white, white_to_move)`."""
    least = max(n // 4, 3)
    k_init, k_moves = jax.random.split(key)
    black, white, side = random_setup_jax(5, k_init)
    move_keys = jax.random.split(k_moves, n - 5)
    rays = jnp.asarray(RAYS)
    not_avoid = jnp.asarray(_NOT_AVOID)
    ar64 = jnp.arange(64)
    ar1_8 = jnp.arange(1, 8)

    def body(i, carry):
        b, w, s, ok = carry
        mine = jnp.where(s, w, b)
        theirs = jnp.where(s, b, w)
        emp = ~(mine | theirs)
        legal = emp & not_avoid & (bracketed(mine, theirs, rays[:64]) > 0).any(-1)
        has_move = legal.any()
        scores = jnp.where(legal, jax.random.uniform(move_keys[i], (64,)), -1.0)
        move = jnp.argmax(scores)
        runs = bracketed(mine, theirs, rays[move])
        flipped = jnp.where(ar1_8 <= runs[:, None], rays[move], 64)
        rev = jnp.zeros(65, jnp.bool_).at[flipped.reshape(-1)].set(True)[:64]
        new_mine = mine ^ ((ar64 == move) | rev)
        new_theirs = theirs ^ rev
        next_ok = ok & has_move
        new_b = jnp.where(s, new_theirs, new_mine)
        new_w = jnp.where(s, new_mine, new_theirs)
        return (
            jnp.where(next_ok, new_b, b),
            jnp.where(next_ok, new_w, w),
            jnp.where(next_ok, ~s, s),
            next_ok,
        )

    black, white, side, ok = jax.lax.fori_loop(
        0, n - 5, body, (black, white, side, jnp.bool_(True))
    )
    min_discs = jnp.minimum(black.sum(dtype=jnp.int32), white.sum(dtype=jnp.int32))
    valid = ok & (min_discs > least)
    return valid, black, white, side


def random_setup_2_jax(
    n: int, key: jax.Array, tries: int = 5
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """JAX equivalent of `ggs.random_setup_2(n)` (Nicolet random): `(black, white, white_to_move)`."""
    k_fb, k_tries = jax.random.split(key)
    fb_b, fb_w, fb_s = random_setup_jax(n, k_fb)
    try_keys = jax.random.split(k_tries, tries)

    def try_body(i, carry):
        found, b, w, s = carry
        valid, cand_b, cand_w, cand_s = _rs2_attempt(n, try_keys[i])
        take = (~found) & valid
        return (
            found | valid,
            jnp.where(take, cand_b, b),
            jnp.where(take, cand_w, w),
            jnp.where(take, cand_s, s),
        )

    _, black, white, side = jax.lax.fori_loop(
        0, tries, try_body, (jnp.bool_(False), fb_b, fb_w, fb_s)
    )
    return black, white, side


def random_start_jax(n: int, key: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
    """JAX equivalent of `ggs.random_start(n)`: `(black, white, white_to_move)`."""
    if n < 10:
        return random_setup_jax(n, key)
    k_coin, k1, k2 = jax.random.split(key, 3)
    use_rs1 = jax.random.bernoulli(k_coin)
    b1, w1, s1 = random_setup_jax(n, k1)
    b2, w2, s2 = random_setup_2_jax(n, k2)
    return (
        jnp.where(use_rs1, b1, b2),
        jnp.where(use_rs1, w1, w2),
        jnp.where(use_rs1, s1, s2),
    )


def ggs_start_state(n: int, key: jax.Array):
    """A playable `pgx` Othello `State` drawn on the fly from `ggs.random_start(n)`."""
    k_init, k_start, k_fb = jax.random.split(key, 3)
    state = env.init(k_init)
    black, white, white_to_move = random_start_jax(n, k_start)

    rays = jnp.asarray(RAYS)

    def to_playable(b, w, w_to_move):
        me = jnp.where(w_to_move, w, b)
        opp = jnp.where(w_to_move, b, w)
        emp = ~(me | opp)
        me_legal = emp & (bracketed(me, opp, rays[:64]) > 0).any(-1)
        opp_legal = emp & (bracketed(opp, me, rays[:64]) > 0).any(-1)
        has_any = me_legal.any() | opp_legal.any()
        must_pass = (~me_legal.any()) & opp_legal.any()
        final_me = jnp.where(must_pass, opp, me)
        final_opp = jnp.where(must_pass, me, opp)
        final_legal = jnp.where(must_pass, opp_legal, me_legal)
        final_turn = jnp.where(must_pass, ~w_to_move, w_to_move).astype(jnp.int32)
        step_count = jnp.int32(n - 4) + must_pass.astype(jnp.int32)
        return has_any, final_me, final_opp, final_legal, final_turn, step_count

    has_any, final_me, final_opp, final_legal, final_turn, step_count = to_playable(
        black, white, white_to_move
    )
    # Guard against the (vanishingly rare/impossible for n=12) case where neither side has a move
    fb_b, fb_w, fb_s = random_setup_jax(n, k_fb)
    _, fb_me, fb_opp, fb_legal, fb_turn, fb_step = to_playable(fb_b, fb_w, fb_s)
    final_me = jnp.where(has_any, final_me, fb_me)
    final_opp = jnp.where(has_any, final_opp, fb_opp)
    final_legal = jnp.where(has_any, final_legal, fb_legal)
    final_turn = jnp.where(has_any, final_turn, fb_turn)
    step_count = jnp.where(has_any, step_count, fb_step)

    board = jnp.where(final_me, 1, jnp.where(final_opp, -1, 0)).astype(jnp.int32)
    obs = jnp.stack([final_me.reshape(8, 8), final_opp.reshape(8, 8)], axis=-1)
    mask = (
        jnp.zeros(65, jnp.bool_).at[:64].set(final_legal).at[64].set(~final_legal.any())
    )
    return state.replace(  # type: ignore[attr-defined]
        observation=obs,
        legal_action_mask=mask,
        _step_count=step_count,
        _x=GameState(turn=final_turn, board=board, passed=jnp.bool_(False)),
    )


def make_ggs_init_fn(
    n: int,
    ggs_fraction: float,
    standard_start_fraction: float,
    xot_openings: np.ndarray | None = None,
):
    """An `env_init_fn` drawing `standard_start_fraction` games from the standard board, and of
    the remainder `ggs_fraction` on the fly from `ggs.random_start(n)` and the rest from XOT."""
    if ggs_fraction >= 1.0 and standard_start_fraction <= 0.0:

        def pure_ggs_init_fn(key):
            state = ggs_start_state(n, key)
            return state, metadata(state)

        return pure_ggs_init_fn

    xot_init_fn = (
        make_xot_init_fn(xot_openings, 0.0)
        if xot_openings is not None and ggs_fraction < 1.0
        else None
    )

    def mixed_init_fn(key):
        k_std, k_ggs, k_xot, k_u1, k_u2 = jax.random.split(key, 5)
        standard = env.init(k_std)
        ggs_state = ggs_start_state(n, k_ggs)
        if xot_init_fn is not None:
            xot_state, _ = xot_init_fn(k_xot)
            use_ggs = jax.random.uniform(k_u2) < ggs_fraction
            non_std = jax.tree.map(
                lambda g, x: jnp.where(use_ggs, g, x), ggs_state, xot_state
            )
        else:
            non_std = ggs_state
        use_std = jax.random.uniform(k_u1) < standard_start_fraction
        state = jax.tree.map(lambda s, o: jnp.where(use_std, s, o), standard, non_std)
        return state, metadata(state)

    return mixed_init_fn
