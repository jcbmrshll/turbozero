// Trains Connect Four by self-play: ./build.sh connect_four, then build/connect_four --dir runs/a
#include "../../core/run.cuh"
#include "connect_four.cuh"
#include "solved.cuh"

int main(int argc, char** argv) {
    RunSettings defaults;
    defaults.epochs = 100, defaults.positions = 32768, defaults.passes = 4, defaults.buffer = 262144;
    defaults.average_epochs = 1;  // the network's own weights play
    defaults.selfplay.games = 1024;
    defaults.selfplay.full = {.visits = 64, .noise = 0.25f, .noise_alpha = 1};
    defaults.selfplay.full_share = 1;
    // every move is drawn by its visits, which keeps games from the empty board varied
    defaults.selfplay.temperature_start = defaults.selfplay.temperature_end = 1;

    auto own = [](const EpochEnd<Game>& end, Metrics& metrics) {
        static SolvedScore<GameNetwork> solved("games/connect_four/solved.txt");
        solved(end.weights, end.statistics, metrics);
        double games = 0, draws = 0;
        for (const auto& s : end.made)
            if (!(s.input.me | s.input.opp)) games++, draws += s.result == 0;  // a game's first position
        metrics["episode_draw"] = draws / games;
    };
    return run<Game, GameNetwork, GameHeads>(argc, argv, defaults, own);
}
