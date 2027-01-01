// Trains the 4x64 network on Othello: ./build.sh othello, then build/othello --dir runs/a
#include "endgame.h"
#include "engine_score.cuh"
#include "othello.cuh"

int main(int argc, char** argv) {
    RunSettings defaults;  // the core's, but for:
    defaults.buffer = 10'000'000;
    defaults.buffer_half = 10'000'000;  // W(N) = 10M * N / (10M + N)
    defaults.statistics_batches = 64;
    defaults.selfplay.full.noise = 0.25f;
    defaults.selfplay.fast.visits = 32;
    for (SearchOptions* search : {&defaults.selfplay.full, &defaults.selfplay.fast}) search->prior_temperature = 1.5f;
    // Solved later than the 12x128's: this network plays so fast that solves from 18 empties would hold it up
    return run<Game, GameNetwork, GameHeads, ByTemperature, OthelloEndgame>(
        argc, argv, defaults, othello::engine_score<GameNetwork, GameHeads>(), {}, {.solve_empties = 16});
}
