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
    // 6.5 is what the JAX runs' engine_margin_value_mse squashes the margin by. The most visited move is always
    // played: the random starts are what makes games differ
    return run<Game, GameNetwork, GameHeads, SampleThenBest, OthelloEndgame>(
        argc, argv, defaults, othello::engine_score<GameNetwork, GameHeads>(6.5f), SampleThenBest{0});
}
