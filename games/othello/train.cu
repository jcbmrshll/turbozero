// Trains the 4x64 network on Othello: ./build.sh othello, then build/othello --dir runs/a
#include "endgame.h"
#include "engine_score.cuh"
#include "othello.cuh"

int main(int argc, char** argv) {
    RunSettings defaults;  // the core's, but for:
    defaults.buffer = 2'211'840;
    defaults.statistics_batches = 64;
    defaults.selfplay.full.noise = 0.25f;
    defaults.selfplay.fast.visits = 32;
    for (SearchOptions* search : {&defaults.selfplay.full, &defaults.selfplay.fast}) search->prior_temperature = 1.5f;
    // Solved later than the 12x128's: this network plays so fast that solves from 18 empties would hold it up
    static_assert(std::is_same_v<GameHeads, Heads<Policy<Othello>, Value<Othello>>>, "a head may need Exact::MARGIN");
    return run<Game, GameNetwork, GameHeads, ByTemperature, OthelloEndgame<Exact::WINNER>>(
        argc, argv, defaults, othello::engine_score<GameNetwork, GameHeads>(), {}, {.solve_empties = 16});
}
