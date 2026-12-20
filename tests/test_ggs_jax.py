"""Tests for the pure-JAX on-the-fly GGS start generator (`examples/othello/ggs_jax.py`)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from example_modules import load_example

engines, game, ggs, ggs_jax, train, xot = load_example(
    "othello", "engines", "game", "ggs", "ggs_jax", "train", "xot"
)

CENTRAL_BOX4 = np.zeros(64, dtype=bool)
for _r in range(2, 6):
    for _c in range(2, 6):
        CENTRAL_BOX4[_r * 8 + _c] = True

CENTER4 = np.array([27, 28, 35, 36])
AVOID_MASK = np.array([s in ggs.AVOID for s in range(64)], dtype=bool)


def test_random_setup_jax_matches_ggs_random_setup_12():
    n = 10_000
    keys = jax.random.split(jax.random.PRNGKey(0), n)
    black, white, w_to_move = jax.jit(
        jax.vmap(lambda k: ggs_jax.random_setup_jax(12, k))
    )(keys)
    black = np.asarray(black)
    white = np.asarray(white)
    w_to_move = np.asarray(w_to_move)

    assert not (black & white).any()
    occupied = black | white
    assert (occupied.sum(axis=1) == 12).all()
    assert not occupied[:, AVOID_MASK].any()
    assert occupied[:, CENTER4].all()
    assert not occupied[:, ~CENTRAL_BOX4].any()
    assert not w_to_move.any()

    # White disc counts are uniform on {4, 5, 6, 7, 8}
    w_counts = white.sum(axis=1)
    assert set(np.unique(w_counts)).issubset({4, 5, 6, 7, 8})
    for k in range(4, 9):
        share = float((w_counts == k).mean())
        assert abs(share - 0.2) < 0.02, f"whites={k}: share={share}"


def test_random_setup_jax_5_matches_ggs_odd_imbalance():
    n = 12_000
    keys = jax.random.split(jax.random.PRNGKey(1), n)
    black, white, w_to_move = jax.jit(
        jax.vmap(lambda k: ggs_jax.random_setup_jax(5, k))
    )(keys)
    black = np.asarray(black)
    white = np.asarray(white)
    w_to_move = np.asarray(w_to_move)

    assert not (black & white).any()
    assert ((black | white).sum(axis=1) == 5).all()
    assert w_to_move.all()
    # n=5: 50% base=2 (imb=0 -> 2), 50% base=3 (imb=1 -> {2,3,4}) => P(2)=2/3, P(3)=1/6, P(4)=1/6
    w_counts = white.sum(axis=1)
    assert set(np.unique(w_counts)) == {2, 3, 4}
    assert abs(float((w_counts == 2).mean()) - 2 / 3) < 0.02
    assert abs(float((w_counts == 3).mean()) - 1 / 6) < 0.02
    assert abs(float((w_counts == 4).mean()) - 1 / 6) < 0.02


def test_random_setup_2_jax_matches_ggs_random_setup_2_12():
    n = 4_000
    keys = jax.random.split(jax.random.PRNGKey(2), n)
    black, white, w_to_move = jax.jit(
        jax.vmap(lambda k: ggs_jax.random_setup_2_jax(12, k))
    )(keys)
    black = np.asarray(black)
    white = np.asarray(white)
    w_to_move = np.asarray(w_to_move)

    assert not (black & white).any()
    occupied = black | white
    assert (occupied.sum(axis=1) == 12).all()
    assert not occupied[:, AVOID_MASK].any()
    assert (np.minimum(black.sum(axis=1), white.sum(axis=1)) >= 4).all()
    assert not w_to_move.any()

    # Compare central 4x4 share and |lead| mean against reference ggs.random_setup_2(12)
    ref_rng = np.random.default_rng(2)
    ref = [ggs.random_setup_2(12, ref_rng) for _ in range(n)]
    box4_int = int(sum(1 << s for s in range(64) if CENTRAL_BOX4[s]))
    ref_in_box = float(np.mean([((s.black | s.white) & ~box4_int) == 0 for s in ref]))
    jax_in_box = float((~occupied[:, ~CENTRAL_BOX4].any(axis=1)).mean())
    assert abs(jax_in_box - ref_in_box) < 0.02

    ref_abs_lead = float(
        np.mean([abs(s.black.bit_count() - s.white.bit_count()) for s in ref])
    )
    jax_abs_lead = float(np.abs(black.sum(axis=1) - white.sum(axis=1)).mean())
    assert abs(jax_abs_lead - ref_abs_lead) < 0.15


def test_ggs_start_state_is_playable_and_matches_board_legal_moves():
    n = 512
    init_fn = ggs_jax.make_ggs_init_fn(
        12, ggs_fraction=1.0, standard_start_fraction=0.0
    )
    keys = jax.random.split(jax.random.PRNGKey(3), n)
    states, metas = jax.jit(jax.vmap(init_fn))(keys)

    obs = np.asarray(states.observation)
    mask = np.asarray(states.legal_action_mask)
    board = np.asarray(states._x.board)
    steps = np.asarray(states._step_count)
    terminated = np.asarray(states.terminated)

    assert obs.shape == (n, 8, 8, 2)
    assert not (obs[..., 0] & obs[..., 1]).any()
    assert (obs.sum(axis=(1, 2, 3)) == 12).all()
    assert not terminated.any()
    np.testing.assert_array_equal(np.asarray(metas.action_mask), mask)
    assert not np.asarray(metas.terminated).any()
    assert mask[:, :64].any(axis=1).all()
    assert not mask[:, 64].any()
    assert set(np.unique(steps)).issubset({8, 9})
    # board (+1/-1) agrees with observation planes
    np.testing.assert_array_equal(board > 0, obs[..., 0].reshape(n, 64))
    np.testing.assert_array_equal(board < 0, obs[..., 1].reshape(n, 64))

    # Every board's legal_action_mask matches engines.Board.legal() exactly
    for i in range(n):
        me = sum(1 << s for s in range(64) if obs[i, s // 8, s % 8, 0])
        opp = sum(1 << s for s in range(64) if obs[i, s // 8, s % 8, 1])
        expected = np.zeros(65, dtype=bool)
        expected[engines.Board.at(me, opp, "b").legal()] = True
        np.testing.assert_array_equal(mask[i], expected)

    # Stepping one legal move from each start works cleanly
    first_legal = jnp.argmax(states.legal_action_mask, axis=1)
    next_states, next_metas = jax.jit(jax.vmap(game.step_fn))(states, first_legal)
    next_obs = np.asarray(next_states.observation)
    assert (next_obs.sum(axis=(1, 2, 3)) == 13).all()
    assert not np.asarray(next_metas.terminated).any()


def test_mixed_ggs_init_fn_mixes_standard_ggs_and_xot():
    n = 2_000
    openings = xot.load_xot()
    init_fn = ggs_jax.make_ggs_init_fn(
        12, ggs_fraction=0.5, standard_start_fraction=0.1, xot_openings=openings
    )
    keys = jax.random.split(jax.random.PRNGKey(4), n)
    states, _ = jax.jit(jax.vmap(init_fn))(keys)
    discs = np.asarray(states.observation).sum(axis=(1, 2, 3))
    std_share = float((discs == 4).mean())
    assert abs(std_share - 0.1) < 0.03
    assert ((discs == 4) | (discs == 12)).all()


def test_train_cli_accepts_s8r12_starts_and_rejects_invalid():
    parser = train.make_parser()
    args = parser.parse_args(["--s8r12-starts", "1.0"])
    train.check_args(parser, args)
    assert args.s8r12_starts == 1.0

    with pytest.raises(SystemExit):
        bad = parser.parse_args(["--s8r12-starts", "1.5"])
        train.check_args(parser, bad)
