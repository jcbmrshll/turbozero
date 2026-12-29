// Trains the toy network on random play: ./build.sh core/tests/toy, then build/toy --dir runs/toy
#include "../../run.cuh"
#include "random_play.cuh"

int main(int argc, char** argv) {
    RunSettings defaults;
    defaults.epochs = 40, defaults.positions = 2048, defaults.buffer = 20000, defaults.learning_rate = 0.01f;
    defaults.trainer.batch = 256, defaults.trainer.weight_decay = 0.01f;
    auto own = [](const std::vector<Sample<Game>>& made, Metrics& metrics) {
        for (const auto& s : made) metrics["moves_left"] += s.labels[0] / made.size();
    };
    return run<Game, GameNetwork, GameHeads, RandomPlay>(argc, argv, defaults, own);
}
