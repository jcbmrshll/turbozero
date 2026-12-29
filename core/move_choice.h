// How self-play picks its moves from what the search found. A game's program names one of
// these, or a struct like them from the game's folder: run<Game, GameNetwork, GameHeads, SampleThenBest>.
#pragma once
#include <algorithm>
#include <cmath>
#include <concepts>
#include <vector>

#include "search_tree.h"
#include "setting.h"

// clang-format off
template <class C, class G>
concept MoveChoice = std::copyable<C> && requires(C& choice, const C& fixed, const SearchResult<G>& result, int moves,
                                                  const typename G::State& position, Random& random) {
    { choice.list() } -> std::same_as<std::vector<Setting>>;  // its own settings, may be none
    // the move to play in `position`, a legal one, after `moves` moves of self-play. All that is
    // random comes from `random`, the game's own: then the same seed gives the same games
    { fixed.choose(result, moves, position, random) } -> std::same_as<int>;
};
// clang-format on

// Draws a move by visits^(1 / temperature). At 0 the power is infinite: 1 for the most visited
// moves, as many as there are, and 0 for the others, so each of them is as likely
template <class G>
int draw_by_visits(const SearchResult<G>& result, double temperature, Random& random) {
    const int* visits = result.visits;
    const double most = *std::max_element(visits, visits + G::ACTIONS);
    double total = 0, up_to[G::ACTIONS];
    for (int a = 0; a < G::ACTIONS; a++) up_to[a] = total += pow(visits[a] / most, 1 / temperature);
    return int(std::upper_bound(up_to, up_to + G::ACTIONS, random.uniform() * total) - up_to);
}

// By the visits, at a temperature that fades from move to move
struct ByTemperature {
    float start = 1, end = 0, halflife = 8;  // the last in moves

    std::vector<Setting> list() {
        return {{"temperature_start", &start, 0, 100, true},
                {"temperature_end", &end, 0, 100, true},
                {"temperature_halflife", &halflife, 0.001, 1e9, true}};
    }
    template <class G>
    int choose(const SearchResult<G>& result, int moves, const typename G::State&, Random& random) const {
        return draw_by_visits(result, end + (start - end) * exp2(-moves / double(halflife)), random);
    }
};

// By the visits for the first moves of a game, then the most visited one
struct SampleThenBest {
    int sampled_moves = 30;

    std::vector<Setting> list() { return {{"sampled_moves", &sampled_moves, 0, 1e9, true}}; }
    template <class G>
    int choose(const SearchResult<G>& result, int moves, const typename G::State&, Random& random) const {
        return draw_by_visits(result, moves < sampled_moves, random);
    }
};
