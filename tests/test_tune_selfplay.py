"""tune_selfplay.py: its cost model (cycles a move takes, the advance_every it picks) and the
self-play-like games it times the exact solver on."""

import argparse
import sys
from types import SimpleNamespace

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
    costs = tune.Costs(
        envs=1024, traversal_steps=8, cycle=3e-3, advance=1e-3, trip=2e-5
    )
    assert tune.best_advance(costs, [(129, 1.0)], 32)[0] == 129


def test_advance_every_falls_as_advances_get_cheaper():
    picks = [
        tune.best_advance(tune.Costs(1024, 8, 2.6e-3, advance, 0.0), PCR, 32)[0]
        for advance in (1e-2, 1e-3, 1e-5)
    ]
    assert picks[0] >= picks[1] >= picks[2]
    # with free advances, every move plays as soon as its search is done
    assert picks[2] == 1


def held_epoch(envs, advance_every):
    """`held_epoch`'s options for a run of 128 full searches at 128 sims, 2048 environments."""
    run = argparse.Namespace(
        envs=2048,
        selfplay_cycles=128 * 129,
        buffer=2250,
        hold_buffer="total",
        holdout_envs=0,
    )
    return tune.held_epoch(run, envs, advance_every)


@pytest.mark.parametrize(
    "envs, advance_every, options",
    [
        # 2x and 4x the environments, 1/2 and 1/4 the cycles: 8256 and 4128, rounded to 250
        # and 125 chunks of 33
        (4096, 33, " --buffer 1125 --selfplay-cycles 8250"),
        (8192, 33, " --buffer 562 --selfplay-cycles 4125"),
        # at the run's own count, only cycles that aren't whole chunks of the pick are changed
        (2048, 33, " --selfplay-cycles 16500"),
        (2048, 129, ""),
    ],
)
def test_a_held_epoch_is_whole_chunks_of_the_picked_advance_every(
    envs, advance_every, options
):
    assert held_epoch(envs, advance_every) == options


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
    solved_me, solved_opp, game = tune.solve_mix(rng, me, opp, 20, 0.0, (0, 0), "exact")
    # one position a game, at its solve point, without stored positions past it
    assert len(solved_me) > 0 and (game == np.arange(len(game))).all()
    assert (64 - np.bitwise_count(solved_me | solved_opp) == 20).all()


def test_solve_mix_keeps_a_games_positions_together():
    rng = np.random.default_rng(2)
    me = np.full(32, 0x0000000810000000, np.uint64)
    opp = np.full(32, 0x0000001008000000, np.uint64)
    solved_me, solved_opp, game = tune.solve_mix(rng, me, opp, 20, 1.0, (0, 0), "exact")
    assert (np.diff(game) >= 0).all()
    # each game's solve point first, then the positions past it, filling squares, but not
    # the finished board
    for g in np.unique(game):
        both = solved_me[game == g] | solved_opp[game == g]
        left = 64 - np.bitwise_count(both).astype(int)
        assert left[0] == 20 and (np.diff(left) <= 0).all() and left[-1] > 0


@pytest.mark.parametrize("labels", ["exact", "outcome"])
def test_solve_mix_stops_games_at_their_stop_depths(labels):
    rng = np.random.default_rng(3)
    me = np.full(256, 0x0000000810000000, np.uint64)
    opp = np.full(256, 0x0000001008000000, np.uint64)
    solved_me, solved_opp, game = tune.solve_mix(rng, me, opp, 20, 1.0, (12, 6), labels)
    left = 64 - np.bitwise_count(solved_me | solved_opp).astype(int)
    # nothing past the deepest stop; with outcome labels, the solve point and the stop only
    assert left.min() >= 7
    if labels == "outcome":
        assert (np.bincount(game) <= 2).all()
        past = left < 20
        assert set(left[past]) <= set(range(7, 13))


def test_traversal_steps_programs_share_one_state_and_fit_apart(monkeypatch):
    # fake programs on a fake clock: a call takes its cycles at the program's cycle time, plus
    # an advance and its trips at times all programs share
    clock = [0.0]
    monkeypatch.setattr(tune.time, "perf_counter", lambda: clock[0])
    cycle = {4: 3e-3, 8: 2.5e-3, 16: 2.8e-3}
    order = []

    def program(steps):
        def run(key, state, params, num, every, forced):
            num, every = int(num), int(every)
            trips = num * (1 + round(4 * float(forced)))
            clock[0] += 1e-4 + num * every * cycle[steps] + num * 1e-3 + trips * 2e-5
            order.append(steps)
            return state + 1, trips

        return run

    costs = tune.time_chunks(
        {steps: program(steps) for steps in cycle}, 0, None, PCR, 2.0, 2, 1024
    )
    for steps, c in costs.items():
        assert (c.envs, c.traversal_steps) == (1024, steps)
        assert c.cycle == pytest.approx(cycle[steps])
        assert c.advance == pytest.approx(1e-3)
        assert c.trip == pytest.approx(2e-5)
    # after the warmup (the first program's) and a call of each, they take turns
    assert order[1:4] == [4, 8, 16]
    assert order[4:] == [4, 8, 16] * (len(order[4:]) // 3)


def test_the_tuners_flags_extend_trains_parser():
    parser = tune.make_parser()
    tune.add_tuner_args(parser)
    assert parser.parse_args([]).compile_cache == str(tune.TUNE_COMPILE_CACHE)
    for value in ("/tmp/cache", "", "off"):
        assert parser.parse_args(["--compile-cache", value]).compile_cache == value


@pytest.mark.parametrize("exact", [False, True])
def test_the_solver_is_timed_as_the_run_solves(monkeypatch, exact):
    calls = []

    def solve_batch(me, opp, threads=1, exact=True, **kwargs):
        calls.append(exact)
        return np.zeros(len(me), np.int8), np.zeros(len(me), np.int8)

    # the solver as time_solver imports it
    monkeypatch.setitem(
        sys.modules, "endgame", SimpleNamespace(solve_batch=solve_batch)
    )
    me = np.arange(1, 65, dtype=np.uint64)
    game = np.repeat(np.arange(16), 4)
    tune.time_solver(me, me << np.uint64(1), game, 2, 0.01, exact=exact)
    # the library's first load, then the timed batches, as --solve-exact solves
    assert calls[0] is False and set(calls[1:]) == {exact}
