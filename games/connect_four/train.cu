// Trains Connect Four by self-play: ./build.sh connect_four, then build/connect_four --dir runs/a
#include "../../core/run.cuh"
#include "connect_four.cuh"
#include "solved.cuh"

int main(int argc, char** argv) {
    RunSettings defaults;
    defaults.epochs = 100, defaults.positions = 32768, defaults.passes = 4, defaults.buffer = 262144;
    defaults.average_epochs = 1;  // the network's own weights play
    defaults.selfplay.games = 1024, defaults.selfplay.play_batch = 512;
    defaults.selfplay.full = {.visits = 64, .noise = 0.25f, .noise_alpha = 1};
    defaults.selfplay.full_share = 1;

    auto own = [](const EpochEnd<Game>& end, Metrics& metrics) {
        static SolvedScore<GameNetwork> solved("games/connect_four/solved.txt");
        solved(end.weights, end.statistics, metrics);
    };
    // every move is drawn by its visits, which keeps games from the empty board varied
    return run<Game, GameNetwork, GameHeads>(argc, argv, defaults, own, ByTemperature{.start = 1, .end = 1});
}
