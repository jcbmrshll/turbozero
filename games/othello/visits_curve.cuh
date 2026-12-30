// The move that a network's search would play after 1, 2, 4 ... visits, on engine-labelled positions: what
// visits_curve.py runs and makes a curve of. A training program does it if its first argument is `curve`.
#pragma once
#include <bit>

#include "engine_score.cuh"

namespace othello {
struct CurveSettings {
    int visits = 131072;  // the most, a power of 2
    float prior_temperature = 1.5f, value_scale = 6;
    int threads = cpus();
};

// By position, then by 1, 2, 4 ... visits: the most visited move, the network's likelier one of two. The first is
// the network's own likeliest, as the root's evaluation is a visit. It is one search that goes on, so the last
// costs no less than all of them
template <class N, class H, class E>
std::vector<uint8_t> moves_by_visits(const real_t* weights, Statistics statistics, const std::vector<ScoredPosition>& positions,
                                     const CurveSettings& settings) {
    const int marks = std::bit_width(unsigned(settings.visits)), count = int(positions.size());
    std::vector<SearchOptions> steps;
    for (int k = 0; k < marks; k++)
        steps.push_back({.visits = (1 << k) / 2, .prior_temperature = settings.prior_temperature, .value_scale = settings.value_scale});
    std::vector<Othello::Input> inputs;
    for (const ScoredPosition& p : positions) inputs.push_back(p.input);
    const auto own = Answers<Othello, N, H>()(weights, statistics, inputs);
    std::vector<uint8_t> moves(size_t(count) * marks);
    // A visit takes about 350 bytes: no more than 12 GB at once, or as much as the first position needs
    const int together = std::clamp((1 << 25) / settings.visits, 1, count);
    for (int from = 0; from < count; from += together) {
        const int games = std::min(together, count - from);
        Search<Othello, N, H, E> search(games, games, value_head(H{}), 1, settings.threads);
        search.set_network(weights, statistics);
        for (int g = 0; g < games; g++) search.start(g, Othello::position(inputs[from + g].me, inputs[from + g].opp, 0));
        std::vector<int> done(games, -1);
        search.run([&](int g, const SearchResult<Othello>* found) -> const SearchOptions* {
            if (found) {
                const float* logits = own[from + g].logits;
                int best = -1;
                for (int a = 0; a < 64; a++) {
                    if (positions[from + g].scores[a] == ScoredPosition::ILLEGAL) continue;
                    const int more = best < 0 ? 1 : found->visits[a] - found->visits[best];
                    if (more > 0 || (more == 0 && logits[a] > logits[best])) best = a;
                }
                moves[size_t(from + g) * marks + done[g]] = best;
            }
            return ++done[g] < marks ? &steps[done[g]] : nullptr;
        });
        printf("%d/%d positions\n", from + games, count), fflush(stdout);
    }
    return moves;
}

// curve <positions, as engine_set.py writes them> <file for the moves> <weights> [visits] [prior temperature]
template <class N, class H, class E>
int visits_curve(int argc, char** argv, CurveSettings settings) {
    if (argc < 4) return fprintf(stderr, "curve <positions> <moves> <weights> [visits] [prior temperature]\n"), 2;
    if (argc > 4) settings.visits = atoi(argv[4]);
    if (argc > 5) settings.prior_temperature = atof(argv[5]);
    if (settings.visits < 1 || !std::has_single_bit(unsigned(settings.visits)) || !(settings.prior_temperature > 0))
        return fprintf(stderr, "the visits must be a power of 2, and the temperature over 0\n"), 2;
    const std::vector<ScoredPosition> positions = read_engine_set(argv[1]);
    if (positions.empty()) return fprintf(stderr, "no positions in %s\n", argv[1]), 1;
    const std::vector<real_t> all = from_tensors(read_weights(argv[3]), argv[3], file_tensors(N::params(), N::STATISTICS));
    const size_t size = all.size() - 2 * N::STATISTICS;
    real_t* weights = device<real_t>(size);
    const Statistics statistics{device<real_t>(N::STATISTICS), device<real_t>(N::STATISTICS)};
    to_device(weights, all.data(), size);
    to_device(statistics.mean, &all[size], N::STATISTICS), to_device(statistics.var, &all[size + N::STATISTICS], N::STATISTICS);
    const auto moves = moves_by_visits<N, H, E>(weights, statistics, positions, settings);
    replace_file(argv[2], {reinterpret_cast<const char*>(moves.data()), moves.size()});
    return 0;
}
}  // namespace othello
