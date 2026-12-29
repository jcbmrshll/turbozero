// Self-play: games the network plays against itself, as training positions.
#pragma once
#include "files.h"
#include "search.cuh"

struct SelfPlaySettings {
    int games = 4096;  // at once
    SearchOptions full, fast;
    float full_share = 0.25f;     // of moves searched in full; only those become positions
    float temperature_start = 1, temperature_end = 0;  // of the move played, by its visits
    float temperature_halflife = 8;                    // in moves
};

template <GameLike G, NetworkLike<G> N, class H>
class SelfPlay {
  public:
    SelfPlay(const SelfPlaySettings& settings, int value_head, uint64_t seed);

    SelfPlaySettings settings;  // may change between calls
    void set_network(const real_t* weights, Statistics statistics);
    // Plays on until at least `positions` more have come from games that ended, and returns them.
    // Games still going are kept for the next call, but not their search trees
    std::vector<Sample<G>> play(int positions);
    // Saves or loads all that the next play() depends on: the random state and the games still
    // going. A run stopped and resumed anywhere then has the bits of one that never stopped
    void keep(StateFile& file);
};
