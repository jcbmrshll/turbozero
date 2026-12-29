// The newest positions of self-play, on the GPU, and batches drawn from them.
#pragma once
#include "game.h"
#include "gpu.h"

template <GameLike G>
class Replay {
  public:
    explicit Replay(int capacity);

    void add(const Sample<G>* samples, int count);  // from the host; the oldest go when it is full
    int size() const;
    // `count` different positions, each through a random one of the game's symmetries, to `out` on
    // the GPU. The draw depends on `random` alone
    void draw(Random& random, int count, Sample<G>* out);
};
