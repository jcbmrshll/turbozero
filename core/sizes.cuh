// Sizes whose best value depends on the GPU: those a network lists (Size, in network.h), and how many
// positions self-play has it evaluate at once. A new run times the values and keeps the best.
#pragma once
#include <set>

#include "clock.h"
#include "settings.cuh"

// How fast this GPU is with the sizes as they are now, in positions a ms: at training steps, or at
// self-play's evaluations if it is `play_batch` that is tried. It may stop early below `least`
#ifdef __CUDACC__
template <GameLike G, NetworkLike<G> N, class H>
class Speeds {
  public:
    double operator()(const std::string& name, const RunSettings& s, double least) {
        const bool play = name == "play_batch";
        const int count = play ? group_size(s.selfplay.games, s.selfplay.play_batch) : s.trainer.batch;
        Scope scope;
        auto* samples = device<Sample<G>>(count);
        to_device(samples, some_samples(count).data(), count);
        // the weights are zeros: others take 0 to 4% longer, whatever the size
        if (!play) {
            Trainer<G, N, H> trainer(s.trainer);
            return time(count, least, [&] { trainer.step(samples, 0); });
        }
        N net(count, Mode::PLAY);
        Graph graph;  // as the search does
        auto* inputs = device<typename G::Input>(count);
        LAUNCH(blocks_of(count, trainer::THREADS), trainer::THREADS, trainer::k_inputs<G>, samples, count, inputs);
        real_t *weights = device<real_t>(size_of(N::params())), *outputs[H::COUNT];
        for (int h = 0; h < H::COUNT; h++) outputs[h] = device<real_t>(size_t(count) * H::OUTPUTS[h]);
        const Statistics statistics{device<real_t>(N::STATISTICS), device<real_t>(N::STATISTICS)};
        prepare(net, weights);
        return time(count, least, [&] {
            graph.run(inputs, [&] { net.forward(Mode::PLAY, weights, statistics, inputs, count, outputs); });
        });
    }

  private:
    static constexpr double ROUND = 0.005;  // seconds at least
    static constexpr int ROUNDS = 2;

    template <class F>
    static double time(int count, double least, const F& launch) {
        auto seconds = [&](int times) {
            CHECK_CUDA(cudaStreamSynchronize(stream()));
            const double from = seconds_now();
            for (int i = 0; i < times; i++) launch();
            CHECK_CUDA(cudaStreamSynchronize(stream()));
            return (seconds_now() - from) / times;
        };
        seconds(1);  // records it
        double best = seconds(1);
        const int times = std::max(1, int(ROUND / best));
        for (int i = 0; i < ROUNDS && count / best / 1000 >= least; i++) best = std::min(best, seconds(times));
        return count / best / 1000;
    }

    // of random play: only the positions matter for the speed
    static std::vector<Sample<G>> some_samples(int count) {
        Random random{1};
        std::vector<Sample<G>> samples(count);
        for (Sample<G>& s : samples) {
            typename G::State state = G::start(random);
            for (int moves = random.below(G::MAX_MOVES); moves && !G::over(state); moves--) {
                int action = 0;
                do action = random.below(G::ACTIONS);
                while (!G::legal(state, action));
                G::play(state, action);
            }
            s.input = G::input(state), s.policy[0] = 1;
            for (uint8_t& legal : s.legal) legal = 0xff;
        }
        return samples;
    }
};
#else
// The CPU keeps the defaults: a step takes a third of a second there, and its timings vary by 10%
template <GameLike G, NetworkLike<G> N, class H>
using Speeds = void;
#endif

// Times each size's values, one size after another, but for the sizes named in `given`. The default
// stays unless another is clearly faster, so that a GPU nearly always gets the same: the bits of a
// run depend on them. The winner has to beat the default a second time. Returns how many positions the GPU
// evaluates a second at the play_batch taken, or 0 if that was given
template <class Speed>
double choose_sizes(RunSettings& s, const std::set<std::string>& given, Speed speed) {
    // Evaluations alone favour small batches: with Othello's 12x128 on an RTX 5080, 384 positions at once are
    // 1 to 8% faster than 1024 that way, from one start to another, but up to 5% slower in whole self-play
    constexpr double BETTER = 1.02, BETTER_PLAY = 1.1;
    constexpr double HOPELESS = 0.95;  // a first step is up to 3% slower than the next ones
    const double from = seconds_now();
    bool timed = false;
    double fastest = 0;  // of the last size chosen
    // `effect` is what comes of a value: another with the same isn't tried
    auto choose = [&](const std::string& name, int& value, std::vector<int> values, double better,
                      const char* of, auto effect) {
        if (given.count(name)) return;
        timed = true;
        const int usual = value;
        auto at = [&](int v, double least) {
            value = v, s.place_sizes();
            return speed(name, s, least);
        };
        std::map<int, double> tried;  // the speed, by the effect
        std::string rows[] = {name, of, "  positions a ms"};
        for (std::string& row : rows) row.resize(18, ' ');
        int chosen = usual;
        values.insert(values.begin(), usual);
        for (int v : values) {
            if (tried.count(effect(v))) continue;
            const double best = tried.empty() ? 0 : tried[effect(chosen)], now = at(v, HOPELESS * best);
            tried[effect(v)] = now;
            if (now > best) chosen = v;
            char cell[16];
            for (auto [row, number] : {std::pair{0, double(v)}, {1, double(effect(v))}, {2, now}})
                snprintf(cell, sizeof cell, "%7.0f", number), rows[row] += cell;
        }
        if (chosen != usual && (tried[effect(chosen)] < better * tried[effect(usual)] ||
                                at(chosen, 0) < better * at(usual, 0))) chosen = usual;
        value = chosen, fastest = tried[effect(chosen)], s.place_sizes();
        for (const std::string& row : rows)
            if (&row != &rows[1] || *of) printf("%s\n", row.c_str());
        printf("  %d is taken, the default is %d\n", chosen, usual);
    };
    for (Size& size : s.sizes) choose(size.name, size.value, size.values, BETTER, "", [](int v) { return v; });
    choose("play_batch", s.selfplay.play_batch, {256, 384, 512, 768, 1024, 1536, 2048, 4096}, BETTER_PLAY,
           "  in groups of", [&](int batch) { return group_size(s.selfplay.games, batch); });
    if (timed) printf("timing these sizes on this GPU took %.2f s\n", seconds_now() - from);
    return given.count("play_batch") ? 0 : 1000 * fastest;
}
