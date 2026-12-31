// precision: bf16
// The moves of visits_curve.cuh: a search that goes on has, at each count, the move of one that stops there
#include "12x128_known.cuh"
#include "../endgame.h"
#include "../visits_curve.cuh"

using Small = RayNetwork<othello::Rays<2, 32, false, false>>;

int main() {
    Report report;
    Random random{3};
    std::vector<real_t> start;
    for (const Param& p : Small::params())
        for (int i = 0; i < p.size(); i++) start.push_back(p.constant + p.uniform * (2 * random.uniform() - 1));
    const std::vector<real_t> zeros(Small::STATISTICS), ones(Small::STATISTICS, 1);
    real_t* weights = device<real_t>(start.size());
    const Statistics statistics{device<real_t>(Small::STATISTICS), device<real_t>(Small::STATISTICS)};
    to_device(weights, start.data(), start.size());
    to_device(statistics.mean, zeros.data(), zeros.size()), to_device(statistics.var, ones.data(), ones.size());

    std::vector<othello::ScoredPosition> positions;  // of games of random moves
    std::vector<Othello::Input> inputs;
    while (positions.size() < 24) {
        Othello::State s = OPENING;
        for (int moves = 10 + int(random.below(30)); moves-- && !Othello::over(s);) {
            int a = int(random.below(65));
            while (!Othello::legal(s, a)) a = (a + 1) % 65;
            Othello::play(s, a);
        }
        if (Othello::over(s) || !s.moves) continue;
        othello::ScoredPosition p{Othello::input(s), {}};
        for (int a = 0; a < 64; a++) p.scores[a] = s.moves >> a & 1 ? 0 : othello::ScoredPosition::ILLEGAL;
        positions.push_back(p), inputs.push_back(p.input);
    }
    const int n = int(positions.size()), marks = 7;
    const auto moves = othello::moves_by_visits<Small, GameHeads, OthelloEndgame>(weights, statistics, positions, {.visits = 64});
    report("moves of all counts missing", int(moves.size()) != n * marks);
    const auto own = Answers<Othello, Small, GameHeads>()(weights, statistics, inputs);
    int wrong = 0, not_likeliest = 0, moved = 0;
    for (int k = 0; k < marks; k++) {
        Search<Othello, Small, GameHeads, OthelloEndgame> search(n, n, value_head(GameHeads{}), 1);
        search.set_network(weights, statistics);
        for (int g = 0; g < n; g++) search.start(g, Othello::position(inputs[g].me, inputs[g].opp, 0));
        const SearchOptions options{.visits = (1 << k) - 1, .prior_temperature = 1.5f, .value_scale = 6};
        search.run([&](int g, const SearchResult<Othello>* found) -> const SearchOptions* {
            if (!found) return &options;
            const int move = moves[g * marks + k];
            for (int a = 0; a < 64; a++) {
                if (!(Othello::position(inputs[g].me, inputs[g].opp, 0).moves >> a & 1)) continue;
                wrong += found->visits[a] > found->visits[move] ||
                         (found->visits[a] == found->visits[move] && own[g].logits[a] > own[g].logits[move]);
                not_likeliest += k == 0 && own[g].logits[a] > own[g].logits[move];
            }
            moved += move != moves[g * marks];
            return nullptr;
        });
    }
    report("moves that a search of as many visits wouldn't play", wrong);
    report("first moves that aren't the network's likeliest", not_likeliest);
    report("positions searched without any move changing", moved == 0);
    if (report.failures.empty()) puts("all checks passed");
    else printf("%zu checks FAILED\n", report.failures.size());
    return !report.failures.empty();
}
