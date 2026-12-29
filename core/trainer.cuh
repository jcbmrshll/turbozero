// The training step for any game and network: heads' losses, AdamW, and the weights' average.
#pragma once
#include <vector>

#include "heads.cuh"
#include "network.h"

struct TrainerSettings {
    int batch = 4096;
    float weight_decay = 0.5f;
    float momentum = 0.9f;            // of the running statistics
    std::vector<float> head_weights;  // one a head
};

// What training moves, all of it: what a saved run keeps of the trainer. On the GPU
struct TrainerState {
    real_t *weights, *mu, *nu;  // the weights, and AdamW's averages of their gradients and squares
    Statistics running;         // zeros at first; divide by 1 - momentum^steps
    int64_t steps = 0;
};

template <GameLike G, NetworkLike<G> N, class H>
class Trainer {
  public:
    explicit Trainer(const TrainerSettings& settings);

    TrainerState state;
    TrainerSettings settings;  // head weights and weight decay may change between steps

    // One step on settings.batch samples, on the GPU. Doesn't wait for it
    void step(const Sample<G>* batch, float learning_rate);
    // Since the last call, the means over the steps: each head's loss, then the gradient's norm.
    // Waits for the steps
    std::vector<float> read_losses();

    // The statistics of `weights`, not the trainer's own, over batches: begin, add each, finish
    void statistics_begin(const real_t* weights);
    void statistics_add(const Sample<G>* batch);
    void statistics_finish(Statistics out);
};

// initial weights, as each Param says
std::vector<real_t> initial_weights(const std::vector<Param>& params, Random& random);
// `average` moved by `share` of the way to `weights`; each decayed tensor then has the norm it
// has in `weights`
void move_average(const std::vector<Param>& params, std::vector<real_t>& average, const std::vector<real_t>& weights,
                  float share);
