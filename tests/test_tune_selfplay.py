"""tune_selfplay.py's cost model: cycles a move takes, and the advance_every it picks."""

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
