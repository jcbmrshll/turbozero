// Trains the toy network on random play: ./build.sh core/tests/toy, then build/toy --dir runs/toy
#include "../../run.cuh"
#include "random_play.cuh"

// how often the value says who wins, over all of Nim's positions
struct ValueRight {
    static constexpr int COUNT = 63;
    GameNetwork net{COUNT};
    Game::Input* inputs = device<Game::Input>(COUNT);
    real_t* outputs[GameHeads::COUNT];
    bool wins[COUNT];

    ValueRight() {
        Game::Input all[COUNT];
        for (int i = 0; i < COUNT; i++) {
            const uint8_t a = (i + 1) / 8, b = (i + 1) % 8;
            all[i] = {{a, b}}, wins[i] = Game::wins({{a, b}, 0, 0});
        }
        to_device(inputs, all, COUNT);
        for (int h = 0; h < GameHeads::COUNT; h++) outputs[h] = device<real_t>(COUNT * GameHeads::OUTPUTS[h]);
    }
    double operator()(const real_t* weights, Statistics statistics) {
        net.forward(Mode::PLAY, weights, statistics, inputs, COUNT, outputs);
        const std::vector<real_t> values = to_host(outputs[1], COUNT);
        double right = 0;
        for (int i = 0; i < COUNT; i++) right += (values[i] > 0) == wins[i];
        return right / COUNT;
    }
};

int main(int argc, char** argv) {
    RunSettings defaults;
    defaults.epochs = 40, defaults.positions = 2048, defaults.buffer = 20000, defaults.learning_rate = 0.01f;
    defaults.trainer.batch = 256, defaults.trainer.weight_decay = 0.01f;
    auto own = [](const EpochEnd<Game>& end, Metrics& metrics) {
        static ValueRight value_right;  // made once, after the first epoch
        metrics["value_right"] = value_right(end.weights, end.statistics);
        for (const auto& s : end.made) metrics["moves_left"] += s.labels[0] / end.made.size();
    };
    return run<Game, GameNetwork, GameHeads, RandomPlay>(argc, argv, defaults, own);
}
