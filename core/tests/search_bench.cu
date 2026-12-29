// How long the search itself takes: 4096 games at 128 visits on the toy game, whose network is so
// small that nearly all of the time is the search's. Visits to finished games need no evaluation.
//
//     . ./toolchain.sh && compile core/tests/search_bench.cu build/search_bench && build/search_bench
#include <chrono>
#include <memory>

#include "../search.cuh"
#include "toy/toy.cuh"

double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

int main() {
    constexpr int GAMES = 4096;
    Random random{1};
    std::vector<real_t> w;
    for (const Param& p : NimNetwork::params())
        for (int i = 0; i < p.size(); i++) w.push_back(p.constant + p.uniform * (2 * random.uniform() - 1));
    real_t* weights = device<real_t>(w.size());
    to_device(weights, w.data(), w.size());
    const Statistics statistics{device<real_t>(NimNetwork::STATISTICS), device<real_t>(NimNetwork::STATISTICS)};
    const std::vector<real_t> ones(NimNetwork::STATISTICS, 1);
    to_device(statistics.var, ones.data(), ones.size());
    std::vector<int> games(GAMES);
    for (int i = 0; i < GAMES; i++) games[i] = i;
    const std::vector<SearchOptions> options(GAMES, {.visits = 128, .noise = 0.25f});
    std::vector<SearchResult<Nim>> results;
    // the GPU and the machine are shared: rounds of every thread count in turn, the best of each
    struct Timed {
        int threads;
        Search<Nim, NimNetwork, NimHeads> search;
        double seconds = 1e9, waited = 0;
        Timed(int threads) : threads(threads), search(GAMES, 1, 1, threads) {}
    };
    std::vector<std::unique_ptr<Timed>> all;
    for (int threads : {1, 2, 4, 8}) {
        all.push_back(std::make_unique<Timed>(threads));
        all.back()->search.set_network(weights, statistics);
    }
    for (int round = 0; round < 12; round++)
        for (auto& t : all) {
            for (int i = 0; i < GAMES; i++) t->search.start(i, {{7, 6}, 0, 0});
            t->search.waited = 0, t->search.evaluated = 0;
            const double start = now();
            t->search.run(games, options, results);
            const double seconds = now() - start;
            if (seconds < t->seconds) t->seconds = seconds, t->waited = t->search.waited;
        }
    for (auto& t : all)
        printf("%d threads: %5.1f ms, %4.1f of them waiting for the GPU; %.1f M positions/s\n", t->threads,
               t->seconds * 1e3, t->waited * 1e3, t->search.evaluated / t->seconds / 1e6);
}
