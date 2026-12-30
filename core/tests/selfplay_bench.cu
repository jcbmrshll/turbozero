// How fast the CPU's part of self-play is: 4096 games of the toy, 1 move in 4 with 128 visits and the
// rest with 32. The toy has so few positions that nearly every answer is known already.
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
    SelfPlay<Nim, NimNetwork, NimHeads> player(settings, {}, 1, 1);
    player.set_network(weights, statistics);
    player.play(10000);  // until the games are out of step
    // the GPU and the machine are shared: the best of several
    double best = 1e9, positions = 0;
    Metrics metrics;
    for (int round = 0; round < 8; round++) {
        const double start = seconds_now();
        const size_t made = player.play(10000).size();
        const double seconds = seconds_now() - start;
        if (seconds / made < best) best = seconds / made, positions = made, metrics = player.metrics;
    }
    const double seconds = best * positions;
    printf("%.0f moves/s, %.0f positions/s, %.1f M answers/s; waiting for the GPU %.1f%% of the time\n",
           metrics["moves_played"] / seconds, positions / seconds,
           (metrics["positions_evaluated"] + metrics["evaluations_reused"]) / seconds / 1e6,
           100 * metrics["gpu_wait_seconds"] / seconds);
}
