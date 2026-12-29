// How fast self-play is on the toy game, and how much of its time is neither search nor network:
// 4096 games, 1 move in 4 with 128 visits and the rest with 32. The toy's network is so small that
// the search is nearly all of the time; a real one makes the rest a smaller share still.
//
//     . ./toolchain.sh && compile core/tests/selfplay_bench.cu build/selfplay_bench && build/selfplay_bench
#include "../selfplay.cuh"
#include "../trainer.cuh"
#include "toy/toy.cuh"

int main() {
    Random random{1};
    const std::vector<real_t> w = initial_weights(NimNetwork::params(), random), ones(NimNetwork::STATISTICS, 1);
    real_t* weights = device<real_t>(w.size());
    to_device(weights, w.data(), w.size());
    const Statistics statistics{device<real_t>(ones.size()), device<real_t>(ones.size())};
    to_device(statistics.var, ones.data(), ones.size());
    SelfPlaySettings settings;
    settings.full = {.visits = 128, .noise = 0.25f}, settings.fast = {.visits = 32};
    SelfPlay<Nim, NimNetwork, NimHeads> player(settings, 1, 1);
    player.set_network(weights, statistics);
    player.play(10000);  // until the games are out of step
    // the GPU and the machine are shared: the best of several
    double best = 1e9, positions = 0;
    Metrics metrics;
    for (int round = 0; round < 8; round++) {
        const auto start = std::chrono::steady_clock::now();
        const size_t made = player.play(10000).size();
        const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        if (seconds / made < best) best = seconds / made, positions = made, metrics = player.metrics;
    }
    const double seconds = best * positions, searched = metrics["search_seconds"], waited = metrics["gpu_wait_seconds"];
    printf("%.0f moves/s, %.0f positions/s, %.1f M evaluations/s\n", metrics["moves_played"] / seconds,
           positions / seconds, metrics["positions_evaluated"] / seconds / 1e6);
    printf("search %.1f%% of the time, waiting for the GPU %.1f%%, all else %.1f%%\n",
           100 * (searched - waited) / seconds, 100 * waited / seconds, 100 * (1 - searched / seconds));
}
