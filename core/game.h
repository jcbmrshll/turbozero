// What a game gives the core: a struct of constants and static functions, in games/<name>/game.h.
// Two players take turns. core/tests/toy/game.h is a whole one in a page.
#pragma once
#include <algorithm>
#include <concepts>
#include <cstdint>
#include <cstring>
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
// A game whose moves can lead to one position in several ways says so by these, and the search keeps such a
// position once, with all that it found by any of the ways:
template <class G>
concept HasPositions = requires(const typename G::State& state) {
    // all that the rest of the game and its outcome depend on, in a struct of numbers without padding
    { G::position(state) == G::position(state) } -> std::same_as<bool>;
    // how far on in the game it is: more after every move, and the same for the same position
    { G::level(state) } -> std::same_as<int>;
    // whether a game that is at the first state may still come to the second. If in doubt true: it is only
    // asked for what the search can forget
    { G::may_follow(state, state) } -> std::same_as<bool>;
};
// clang-format on

template <class Position>
uint64_t hash_of(const Position& position) {
    static_assert(std::has_unique_object_representations_v<Position>);
    Random mixed;
    for (size_t at = 0; at < sizeof position; at += 8) {
        uint64_t word = 0;
        memcpy(&word, reinterpret_cast<const char*>(&position) + at, std::min<size_t>(8, sizeof position - at));
        mixed.state = mixed.next() ^ word;
    }
    return mixed.next();
}

enum : uint8_t { PICKED_BY_LOSS = 1, PICKED_BY_SHIFT = 2 };
// A training position: what self-play makes, the replay buffer holds and the losses read.
template <class G>
struct Sample {
    typename G::Input input;
    float policy[G::ACTIONS];  // the search's share of visits to each move, 0 for illegal ones
    uint8_t legal[(G::ACTIONS + 7) / 8];
    // How many moves were played from here to where the outcome was known: solved, or the end. At most 255;
    // 0 also if whoever made it doesn't know
    uint8_t moves_to_outcome;
    // Why it was searched in full: 0 by chance, else as a fast search disagreed with the network, by the search's
    // loss, shift or both (SelfPlaySettings). For the metrics alone: no loss may read it
    uint8_t picked;
    float result;                                // of the game, for the player to move
    // What the search thought the position was worth to the player to move, in the search's units: from -1
    // to 1, or a head's own if it has outcome() (heads.cuh). NaN if whoever made it doesn't know. For the
    // metrics, and for a head that learns a share of it (SearchShare in heads.cuh)
    float search_value;
    float labels[G::LABELS ? G::LABELS : 1];  // the game's own

    HD bool is_legal(int action) const { return legal[action / 8] >> (action % 8) & 1; }
};
