// What a game gives the core: a struct of constants and static functions, in games/<name>/game.h.
// Two players take turns. core/tests/toy/game.h is a whole one in a page.
#pragma once
#include <concepts>
#include <cstdint>
#include <iterator>
#include <type_traits>

#include "random.h"
#include "real.h"

// clang-format off
template <class G>
concept GameLike = requires(const typename G::State& state, typename G::State& moving, Random& random,
                            const typename G::Input& input, const float* labels, float* out, int i) {
    // A game in progress; and what the network sees of a position, which the replay buffer
    // stores: from the side of the player to move, as compact as it can be. Both are copied as bytes,
    // and Input is compared as them: no padding in it (name the spare bytes), and no float
    requires std::is_trivially_copyable_v<typename G::State>;
    requires std::is_trivially_copyable_v<typename G::Input>;

    { G::ACTIONS } -> std::convertible_to<int>;     // moves are 0 to ACTIONS - 1; a pass is one of them
    { G::MAX_MOVES } -> std::convertible_to<int>;   // no game is longer
    { G::SYMMETRIES } -> std::convertible_to<int>;  // of the rules, the identity (number 0) among them
    { G::LABELS } -> std::convertible_to<int>;      // numbers `labels` gives a position, may be 0

    { G::start(random) } -> std::same_as<typename G::State>;
    { G::over(state) } -> std::same_as<bool>;
    { G::player(state) } -> std::same_as<int>;      // to move: 0 or 1, the other after every move
    { G::legal(state, i) } -> std::same_as<bool>;   // at least one is, until the game is over
    { G::play(moving, i) } -> std::same_as<void>;
    { G::result(state, i) } -> std::same_as<float>; // of a game that is over, for player i: 1, 0 or -1
    { G::input(state) } -> std::same_as<typename G::Input>;

    // labels(at, end, out): what the game's own heads learn of position `at`, once the game has
    // ended at `end`, for the player to move at `at`
    { G::labels(state, state, out) } -> std::same_as<void>;

    // a position, a move and labels as symmetry i shows them; these run on the GPU too
    { G::turn(input, i) } -> std::same_as<typename G::Input>;
    { G::turn_action(i, i) } -> std::same_as<int>;            // (action, symmetry)
    { G::turn_labels(labels, i, out) } -> std::same_as<void>;

    // It may have one more, static bool possible(const Sample<G>& s): whether such a position can come
    // from this game, as far as that is cheap to tell. Other programs may send positions (exchange.h)
    //
    // And a struct Starts, if self-play's games are to begin in other ways than start(), or by settings: starts.h
};
// A game may name groups of its positions, such as its phases, which can overlap:
//     static constexpr const char* GROUPS[] = {"opening", "endgame"};
//     static bool in_group(const Input& input, int group);
// The metrics of an epoch's new positions (data_metrics.cuh) then come for each of them too
template <class G>
concept HasGroups = requires(const typename G::Input& input, int group) {
    std::size(G::GROUPS);
    { G::in_group(input, group) } -> std::same_as<bool>;
};
// clang-format on

// A training position: what self-play makes, the replay buffer holds and the losses read.
template <class G>
struct Sample {
    typename G::Input input;
    float policy[G::ACTIONS];  // the search's share of visits to each move, 0 for illegal ones
    uint8_t legal[(G::ACTIONS + 7) / 8];
    float result;                                // of the game, for the player to move
    // What the search thought the position was worth to the player to move, in the search's units: from -1
    // to 1, or a head's own if it has outcome() (heads.cuh). NaN if whoever made it doesn't know. For the
    // metrics alone: no loss may read it
    float search_value;
    float labels[G::LABELS ? G::LABELS : 1];  // the game's own

    HD bool is_legal(int action) const { return legal[action / 8] >> (action % 8) & 1; }
};
