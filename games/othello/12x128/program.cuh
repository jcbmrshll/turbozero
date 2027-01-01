// The training program of a ray network, of any size: its main() calls this.
#pragma once
#include "../endgame.h"
#include "../engine_score.cuh"
#include "../visits_curve.cuh"
#include "auxiliary.cuh"
#include "margin.cuh"

template <class N>
int train_margin(int argc, char** argv) {
    if (argc > 1 && std::string(argv[1]) == "curve")
        return othello::visits_curve<N, GameHeads, OthelloEndgame>(argc - 1, argv + 1, {});
    RunSettings defaults;  // the core's, but for:
    defaults.buffer = 10'000'000;
    defaults.buffer_half = 10'000'000;  // W(N) = 10M * N / (10M + N)
    defaults.statistics_batches = 64;
    defaults.trainer.head_weights = {1, 0.5f};
    defaults.selfplay.full.noise = 0.25f;
    defaults.selfplay.fast.visits = 32;
    for (SearchOptions* search : {&defaults.selfplay.full, &defaults.selfplay.fast})
        search->prior_temperature = 1.5f, search->value_scale = 6;  // discs
    // The most visited move is played, as the random starts make games differ. A run can raise the temperatures
    return run<Game, N, GameHeads, ByTemperature, OthelloEndgame, SelfPlay<Game, N, GameHeads, ByTemperature, OthelloEndgame>,
               Speeds<Game, N, GameHeads>, othello::Auxiliary<N>>(
        argc, argv, defaults, othello::engine_score<N, GameHeads>(Margin::CLEAR_WIN), ByTemperature{0, 0});
}
