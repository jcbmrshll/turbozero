"""tune_selfplay.py: its cost model (cycles a move takes, the advance_every it picks) and the
self-play-like games it times the exact solver on."""

import math

import numpy as np
import pytest
from example_modules import load_example

tune = load_example("othello", "tune_selfplay")[0]

# 64 sims with playout cap 0.25:16: full searches of 65 cycles, fast ones of 17
PCR = [(65, 0.25), (17, 0.75)]


@pytest.mark.parametrize(
    "advance_every, cycles",
    # bench_selfplay.py measured 29.9, 30.1, 31.3 and 31.7 cycles a move (scan 9x64, 1024 envs)
    [(17, 0.25 * 68 + 0.75 * 17), (6, 0.25 * 66 + 0.75 * 18), (5, 31.25), (18, 31.5)],
)
def test_a_move_waits_for_the_next_advance(advance_every, cycles):
    assert tune.cycles_per_move(PCR, advance_every) == pytest.approx(cycles)


def test_fixed_length_searches_advance_when_they_end():
    costs = tune.Costs(envs=1024, cycle=3e-3, advance=1e-3, trip=2e-5)
    assert tune.best_advance(costs, [(129, 1.0)], 32)[0] == 129


def test_advance_every_falls_as_advances_get_cheaper():
    picks = [
        tune.best_advance(tune.Costs(1024, 2.6e-3, advance, 0.0), PCR, 32)[0]
        for advance in (1e-2, 1e-3, 1e-5)
    ]
    assert picks[0] >= picks[1] >= picks[2]
    # with free advances, every move plays as soon as its search is done
    assert picks[2] == 1


def test_moves_match_engines_board():
    engines = load_example("othello", "engines")[0]
    rng = np.random.default_rng(0)
    me = np.array([0x0000000810000000], np.uint64)
    opp = np.array([0x0000001008000000], np.uint64)
    for _ in range(40):
        moves = int(tune.legal_moves(me, opp)[0])
        mine, theirs = int(me[0]), int(opp[0])
        taken = mine | theirs
        expected = [
            m
            for m in range(64)
            if not taken >> m & 1 and engines.flips(mine, theirs, m)
        ]
        assert [m for m in range(64) if moves >> m & 1] == expected
        if not expected:
            me, opp = opp, me
            continue
        move = int(rng.choice(expected))
        me, opp = tune.play(me, opp, np.array([1 << move], np.uint64))
        turned = engines.flips(mine, theirs, move)
        assert (int(opp[0]), int(me[0])) == (
            mine | turned | 1 << move,
            theirs & ~turned,
        )


def test_solve_mix_stops_at_the_solve_point():
    rng = np.random.default_rng(1)
    me = np.full(64, 0x0000000810000000, np.uint64)
    opp = np.full(64, 0x0000001008000000, np.uint64)
    solved_me, solved_opp, game = tune.solve_mix(rng, me, opp, 20, 0.0, math.inf)
    # one position a game, at its solve point, without stored positions past it
    assert len(solved_me) > 0 and (game == np.arange(len(game))).all()
    assert (64 - np.bitwise_count(solved_me | solved_opp) == 20).all()


def test_solve_mix_keeps_a_games_positions_together():
    rng = np.random.default_rng(2)
    me = np.full(32, 0x0000000810000000, np.uint64)
    opp = np.full(32, 0x0000001008000000, np.uint64)
    solved_me, solved_opp, game = tune.solve_mix(rng, me, opp, 20, 1.0, math.inf)
    assert (np.diff(game) >= 0).all()
    # each game's solve point first, then the positions past it, filling squares, but not
    # the finished board
    for g in np.unique(game):
        both = solved_me[game == g] | solved_opp[game == g]
        left = 64 - np.bitwise_count(both).astype(int)
        assert left[0] == 20 and (np.diff(left) <= 0).all() and left[-1] > 0
