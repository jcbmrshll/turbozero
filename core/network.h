// What a network gives the core. It is one piece: how it computes, what it keeps between forward
// and backward, and which kernels it merges are its own. core/tests/toy/network.cuh is a small one.
#pragma once
#include <concepts>
#include <cstdint>
#include <string>
#include <vector>

#include "real.h"

// Which of a run's weight decays pulls at a tensor. Behind a normalization only a weight's direction counts, and
// its length settles by the learning rate and the decay together, so the two are often lowered together. Weights
// that no normalization follows grow when the decay falls: HEAD has a rate of its own for them
enum class Decay : uint8_t { NONE, WEIGHT, HEAD };  // weight_decay and head_weight_decay

// One tensor of the weights, which are a single flat array of real_t.
struct Param {
    std::string name;
    int offset;
    std::vector<int> shape;
    float uniform = 0, constant = 0;  // starts uniform within +-uniform, around constant
    Decay decay = Decay::WEIGHT;
    bool frozen = false;              // never trained
    // Of a normalization's scale, or its offset if it has no scale: its first channel in Statistics,
    // which has one for each of the tensor's numbers. Files name them after it: see file_tensors
    int statistics = -1;
    int size() const {
        int n = 1;
        for (int d : shape) n *= d;
        return n;
    }
};

// Batch normalization's statistics, on the GPU: STATISTICS means and as many variances.
struct Statistics {
    real_t *mean, *var;
};

// A size whose best value depends on the GPU, such as how many positions fit its cache together. It is
// a setting of the run, and a new run times `values` to choose it (sizes.cuh)
struct Size {
    std::string name;
    int* at;                  // where the network reads it when it is made; its default is there at first
    std::vector<int> values;  // worth trying: for small caches and large ones
    int value = *at;          // the run's
};

enum class Mode {
    // Normalize by the batch's own statistics. On entry `statistics` has the running averages (a
    // point near the means to sum around, which loses less to rounding); on return, the batch's.
    // The core moves the running averages. `outputs` may be null: only the statistics are wanted
    TRAIN,
    // normalize by `statistics`, which stay as they are
    PLAY,
};

// clang-format off
template <class N, class G>
concept NetworkLike =
    // N(batch, mode): room for that many positions. A PLAY one is only ever asked for PLAY, so it can do
    // without what backward needs; a TRAIN one is asked for both
    std::constructible_from<N, int, Mode> &&
    requires(N& net, Mode mode, const real_t* weights, Statistics statistics, const typename G::Input* inputs,
             int count, real_t* const* outputs, const real_t* const* output_grads, real_t* grads) {
    { N::params() } -> std::same_as<std::vector<Param>>;
    { N::STATISTICS } -> std::convertible_to<int>;  // normalized channels in all, may be 0

    // `count` positions; outputs[h] is (count, head h's OUTPUTS). Every array is on the GPU
    // The trainer calls the two once, to record what they launch, and replays that every step (Graph, in
    // gpu.h); the search does the same with forward in PLAY mode, for each size of its batches. So they only
    // launch kernels and products, on stream(), and for the same mode and count always the same ones with
    // the same arguments: nothing may follow from a number on the host that changes. They don't wait for
    // the GPU, nor copy to or from the host. Pass `outputs` to kernels by value, as the toy network does
    { net.forward(mode, weights, statistics, inputs, count, outputs) } -> std::same_as<void>;
    // of the last forward, a TRAIN one with the same weights and inputs: writes all of grads
    { net.backward(weights, inputs, count, output_grads, grads) } -> std::same_as<void>;

    // It may have one more function, to tend its own weights, such as to start dead channels afresh:
    //     void between_epochs(const TrainerState& state, int epoch, Random& random, Metrics& metrics)
    // The trainer calls it after an epoch's last step, before the average moves. It may write to all
    // the arrays in `state` (trainer.cuh), on the GPU, and add to the epoch's metrics. What it does
    // must follow from its arguments alone, so that a resumed run has the same bits. `random` is
    // another one for each seed and epoch
    //
    // And one that lists its sizes that depend on the GPU, if it has any: static std::vector<Size> sizes()
    //
    // And one to derive weights that PLAY reads, such as cast copies or a pre-multiplied table:
    //     void prepare(const real_t* weights)
    // Call prepare(net, weights) whenever new weights are put in place for PLAY; TRAIN prepares its own
    // inside forward(), as they change every step. It only launches on stream() and writes in place
};
// clang-format on

template <class N>
void prepare(N& net, const real_t* weights) {
    if constexpr (requires { net.prepare(weights); }) net.prepare(weights);
}

inline int size_of(const std::vector<Param>& params) {
    return params.empty() ? 0 : params.back().offset + params.back().size();
}

// The tensors of a file of weights: the network's, and for each `<name>.<any>` that has statistics,
// <name>.mean and <name>.var. Offsets are into the weights, all means and all variances, one after another
inline std::vector<Param> file_tensors(const std::vector<Param>& params, int statistics) {
    std::vector<Param> all = params;
    for (const Param& p : params) {
        if (p.statistics < 0) continue;
        const std::string name = p.name.substr(0, p.name.rfind('.'));
        const int mean = size_of(params) + p.statistics;
        all.push_back({name + ".mean", mean, p.shape});
        all.push_back({name + ".var", mean + statistics, p.shape});
    }
    return all;
}
