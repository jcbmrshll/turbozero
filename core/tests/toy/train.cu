// Trains the toy network by self-play: ./build.sh core/tests/toy, then build/toy --dir runs/toy
#include "../../run.cuh"
#include "toy.cuh"

// Over all of Nim's positions, how often the value says who wins; and over those that can be won,
// how often the policy's first choice does it
struct Right {
    static constexpr int COUNT = 63;
    GameNetwork net{COUNT, Mode::PLAY};
    Game::Input* inputs = device<Game::Input>(COUNT);
    real_t* outputs[GameHeads::COUNT];
    Game::State states[COUNT];

    Right() {
        Game::Input all[COUNT];
        for (int i = 0; i < COUNT; i++) {
            const uint8_t a = (i + 1) / 8, b = (i + 1) % 8;
            states[i] = {{a, b}, 0, 0}, all[i] = Game::input(states[i]);
        }
        to_device(inputs, all, COUNT);
        for (int h = 0; h < GameHeads::COUNT; h++) outputs[h] = device<real_t>(COUNT * GameHeads::OUTPUTS[h]);
    }
    void measure(const real_t* weights, Statistics statistics, Metrics& metrics) {
        prepare(net, weights);
        net.forward(Mode::PLAY, weights, statistics, inputs, COUNT, outputs);
        const std::vector<real_t> logits = to_host(outputs[0], COUNT * Game::ACTIONS);
        const std::vector<real_t> values = to_host(outputs[1], COUNT);
        double value = 0, policy = 0, won = 0;
        for (int i = 0; i < COUNT; i++) {
            const bool wins = Game::wins(states[i]);
            value += (values[i] > 0) == wins;
            if (!wins) continue;
            const real_t* of = &logits[i * Game::ACTIONS];
            int best = -1;
            for (int a = 0; a < Game::ACTIONS; a++)
                if (Game::legal(states[i], a) && (best < 0 || of[a] > of[best])) best = a;
            Game::State after = states[i];
            Game::play(after, best);
            won++, policy += !Game::wins(after);
        }
        metrics["value_right"] = value / COUNT, metrics["policy_right"] = policy / won;
    }
};

int main(int argc, char** argv) {
#ifndef __CUDACC__
    // for tests: with TOY_IDLE=--dir a learner has a GPU that never works, with --play an actor
    if (const char* who = getenv("TOY_IDLE"); who && argc > 1 && std::string(who) == argv[1]) GpuWork::pretended = 0;
#endif
    RunSettings defaults;
    defaults.epochs = 40, defaults.positions = 2048, defaults.buffer = 20000, defaults.learning_rate = 0.01f;
    defaults.max_gpu_idle = 1;  // its epochs take milliseconds, too few to fill a GPU
    defaults.trainer.batch = 256, defaults.trainer.weight_decay = 0.01f;
    // so few visits that the search alone doesn't solve the game
    defaults.selfplay.games = 512;
    defaults.selfplay.full = {.visits = 16, .noise = 0.25f}, defaults.selfplay.fast = {.visits = 4};
    auto own = [](const EpochEnd<Game>& end, Metrics& metrics) {
        static Right right;  // made once, after the first epoch
        right.measure(end.weights, end.statistics, metrics);
        for (const auto& s : end.made) metrics["moves_left"] += s.labels[0] / end.made.size();
    };
    return run<Game, GameNetwork, GameHeads>(argc, argv, defaults, own);
}
