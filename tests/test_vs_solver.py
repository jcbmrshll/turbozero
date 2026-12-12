"""vs_solver.py's games against the solver: what a level's result logs, and one real match with
a tiny network."""

import equinox as eqx
import numpy as np
import pytest
from example_modules import load_example
from test_connect_four_solver import OneMoveSolver

game, vs_solver = load_example("connect_four", "game", "vs_solver")
SolverMatch = vs_solver.SolverMatch
LevelResult = vs_solver.LevelResult


def test_a_levels_metrics_are_its_score_and_outcome_fractions():
    results = np.array([1, 1, 0, -1])
    result = LevelResult(4, results, we_first=np.arange(4) % 2 == 0, seconds=1.0)
    metrics = result.metrics("solver_level4_sims8")
    assert metrics["solver_level4_sims8"] == pytest.approx(0.625)
    assert metrics["solver_level4_sims8_se"] == pytest.approx(
        np.std([1, 1, 0.5, 0]) / 2
    )
    assert (
        metrics["solver_level4_sims8_win"],
        metrics["solver_level4_sims8_draw"],
        metrics["solver_level4_sims8_loss"],
    ) == (0.5, 0.25, 0.25)


def test_a_real_match_with_a_tiny_network():
    network, state = game.make_network("resnet:1x4")
    params = (eqx.filter(network, eqx.is_inexact_array), state)
    solver = OneMoveSolver()
    match = SolverMatch(network, solver, [0, 1], sims=4, openings=2)
    result = match.play(params, 1)
    assert result.results.shape == (4,)
    assert result.we_first.tolist() == [True, False, True, False]
    # a level 1 opponent takes any win it can
    assert set(result.results.tolist()) <= {-1, 0, 1}
    # the same games again, for any network
    again = match.play(params, 1)
    np.testing.assert_array_equal(again.results, result.results)
    assert match.name(42) == "solver_level42_sims4"
