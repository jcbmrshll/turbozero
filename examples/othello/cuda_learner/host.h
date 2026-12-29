// The learner's arithmetic outside the GPU: random numbers, initial weights, the weight
// average, random games, and the budget of training steps the new positions allow.
#pragma once
#include <cstdint>
#include <vector>

#include "layout.h"

// splitmix64: its whole state is one number, which a saved state keeps
struct Random {
    uint64_t state;
    uint64_t next();
    uint64_t below(uint64_t n) { return uint64_t((unsigned __int128)next() * n >> 64); }
    float uniform() { return (next() >> 40) * 0x1p-24f; }  // from 0 to below 1
};

// as Equinox makes them: uniform within 1 / sqrt(inputs); normalizations' scales 1 but the
// last of each block's, 0
std::vector<float> initial_params(Random& random);

// `average` moved toward `params` as core.training.train's _move_average, after `averaged`
// epochs: by 1 / min(horizon, 1 + averaged / 10), each decayed tensor then at `params`'s norm
float average_share(int averaged, float horizon);
void move_average(std::vector<float>& average, const std::vector<float>& params, float share);

// n positions of random games, 0 to 48 plies from the standard start
void random_boards(Random& random, int n, std::vector<uint64_t>& me, std::vector<uint64_t>& opp);

// samples as the replay buffer holds them (contract.unpack_samples): the visits to legal
// moves as probabilities, and the result for the player to move
struct HostPositions {
    std::vector<uint64_t> me, opp, legal;
    std::vector<uint8_t> pass;
    std::vector<float> policy, value;
};
HostPositions unpack(const SelfplaySample* samples, int n);

// `count` different numbers below `size`, uniformly; `marks` is `size` zeros at first
struct Sampler {
    std::vector<uint32_t> marks;
    uint32_t mark = 0;
    void sample(Random& random, int size, int count, int* out);
};

// core.distributed.ratio's RatioController: positions taken in pay for training steps
struct Ratio {
    double passes, batch, most;  // passes per position; positions of credit kept after an epoch
    int64_t taken = 0, steps = 0;
    double credit = 0;
    double needed(int more) const { return more * batch / passes - credit; }
    void ingested(int64_t positions) { taken += positions, credit += positions; }
    void trained(int more);
};
