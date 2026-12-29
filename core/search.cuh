// AlphaZero's search of many games at once, their positions evaluated together on the GPU.
#pragma once
#include <vector>

#include "heads.cuh"
#include "network.h"

struct SearchOptions {
    int visits = 128;             // more of them, on top of those kept from the last move
    float noise = 0;              // the share of Dirichlet noise in the root's priors
    float noise_alpha = 0.3f;
    float prior_temperature = 1;  // the policy's logits are divided by it
};

template <GameLike G>
struct SearchResult {
    int visits[G::ACTIONS];
    float value;  // the root's, for the player to move
};

template <GameLike G, NetworkLike<G> N, class H>
class Search {
  public:
    // the value comes from head `value_head`, which must have one (HasValue)
    Search(int games, int value_head, uint64_t seed);

    void set_network(const real_t* weights, Statistics statistics);  // on the GPU; used from now on
    void start(int game, const typename G::State& position);         // forgets the game's tree
    void advance(int game, int action);                              // keeps what is below the move
    // Searches games[i] by options[i]; results in the same order. The same seed, calls and network
    // give the same results
    void run(const std::vector<int>& games, const std::vector<SearchOptions>& options,
             std::vector<SearchResult<G>>& results);
};
