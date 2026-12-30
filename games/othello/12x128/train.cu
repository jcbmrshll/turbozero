// Trains the 12x128 network on Othello: ./build.sh othello/12x128, then build/12x128 --dir runs/a
#include "../endgame.h"
#include "../engine_score.cuh"
#include "12x128.cuh"

int main(int argc, char** argv) {
    RunSettings defaults;  // the core's, but for:
    defaults.buffer = 2'211'840;
    defaults.statistics_batches = 64;
    defaults.trainer.head_weights = {1, 0.5f};
    defaults.selfplay.full.noise = 0.25f;
    defaults.selfplay.fast.visits = 32;
    for (SearchOptions* search : {&defaults.selfplay.full, &defaults.selfplay.fast})
        search->prior_temperature = 1.5f, search->value_scale = 6;  // discs
    // The most visited move is played, as the random starts make games differ. A run can raise the temperatures
    return run<Game, GameNetwork, GameHeads, ByTemperature, OthelloEndgame<>>(
        argc, argv, defaults, othello::engine_score<GameNetwork, GameHeads>(Margin::CLEAR_WIN), ByTemperature{0, 0});
}
