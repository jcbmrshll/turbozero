// How self-play's games begin: by G::start, unless the game has a struct Starts of its own, like this one.
// Whatever plays for a run takes the settings it lists from there, on other machines too, so a file that
// one of them names must be at that path for each of them.
#pragma once
#include <concepts>

#include "game.h"
#include "setting.h"

template <GameLike G>
struct AllAlike {
    std::vector<Setting> list() { return {}; }  // its own settings
    // reads the files its settings name, before the first game and again when they may have changed
    void load() {}
    // where the next game begins. All that is random comes from `random`, the game's own
    typename G::State start(Random& random) const { return G::start(random); }
};

template <GameLike G>
struct StartsIn {
    using type = AllAlike<G>;
};
template <GameLike G>
    requires requires { typename G::Starts; }
struct StartsIn<G> {
    using type = typename G::Starts;
    static_assert(std::copyable<type> && requires(type& starts, const type& fixed, Random& random) {
        { starts.list() } -> std::same_as<std::vector<Setting>>;
        starts.load();
        { fixed.start(random) } -> std::same_as<typename G::State>;
    });
};
template <GameLike G>
using Starts = typename StartsIn<G>::type;
