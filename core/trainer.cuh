// The training step for any game and network: heads' losses, AdamW, and the weights' average.
#pragma once
#include <cmath>
#include <vector>

#include "files.h"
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

namespace trainer {
constexpr int THREADS = 256;  // a block
constexpr float FROZEN = -1;  // in the place of a weight's share of the decay

template <class G>
__global__ void k_inputs(const Sample<G>* samples, int count, typename G::Input* inputs) {
    const int n = blockIdx.x * THREADS + threadIdx.x;
    if (n < count) inputs[n] = samples[n].input;
}

static __global__ void k_debias(Statistics running, int size, real_t debias, Statistics out) {
    const int i = blockIdx.x * THREADS + threadIdx.x;
    if (i < size) out.mean[i] = running.mean[i] / debias, out.var[i] = running.var[i] / debias;
}

static __global__ void k_running(Statistics batch, int size, real_t momentum, Statistics running) {
    const int i = blockIdx.x * THREADS + threadIdx.x;
    if (i >= size) return;
    running.mean[i] = running.mean[i] * momentum + batch.mean[i] * (1 - momentum);
    running.var[i] = running.var[i] * momentum + batch.var[i] * (1 - momentum);
}

// AdamW; and each block's sum of squared gradients, to squares[block]
static __global__ void k_adamw(real_t* __restrict__ w, real_t* __restrict__ mu, real_t* __restrict__ nu,
                               const real_t* __restrict__ grads, const float* __restrict__ decays, int size,
                               real_t learning_rate, real_t weight_decay, real_t debias1, real_t debias2,
                               real_t* squares) {
    constexpr real_t BETA1 = 0.9, BETA2 = 0.999, EPSILON = 1e-8;
    __shared__ real_t square[THREADS];
    const int t = threadIdx.x, i = blockIdx.x * THREADS + t;
    square[t] = 0;
    if (i < size && decays[i] != FROZEN) {
        const real_t g = grads[i];
        const real_t m = mu[i] = BETA1 * mu[i] + (1 - BETA1) * g;
        const real_t v = nu[i] = BETA2 * nu[i] + (1 - BETA2) * g * g;
        w[i] -= learning_rate * (m / debias1 / (sqrt(v / debias2) + EPSILON) + weight_decay * decays[i] * w[i]);
        square[t] = g * g;
    }
    __syncthreads();
    if (t) return;
    real_t sum = 0;
    for (int j = 0; j < THREADS; j++) sum += square[j];
    squares[blockIdx.x] = sum;
}

// A block a number: head b's mean loss is added to totals[b], the gradient's norm to the last
static __global__ void k_tally(const real_t* losses, int count, int heads, const real_t* squares, int parts,
                               double* totals) {
    __shared__ double sums[THREADS];
    const int b = blockIdx.x;
    double sum = 0;
    for (int i = threadIdx.x; i < (b < heads ? count : parts); i += THREADS)
        sum += b < heads ? losses[size_t(i) * heads + b] : squares[i];
    sums[threadIdx.x] = sum;
    __syncthreads();
    if (threadIdx.x) return;
    for (int j = 1; j < THREADS; j++) sum += sums[j];
    totals[b] += b < heads ? sum / count : sqrt(sum);
}

// Welford's update: `mean` of the n batches so far, `spread` the squared distances of their means
// from it, `var` the sum of their variances
static __global__ void k_pool(Statistics batch, int size, int n, Statistics pooled, real_t* spread) {
    const int i = blockIdx.x * THREADS + threadIdx.x;
    if (i >= size) return;
    const real_t off = batch.mean[i] - pooled.mean[i];
    pooled.mean[i] += off / n;
    spread[i] += off * (batch.mean[i] - pooled.mean[i]);
    pooled.var[i] += batch.var[i];
}
static __global__ void k_pooled(Statistics pooled, const real_t* spread, int size, int n, Statistics out) {
    const int i = blockIdx.x * THREADS + threadIdx.x;
    if (i < size) out.mean[i] = pooled.mean[i], out.var[i] = (pooled.var[i] + spread[i]) / n;
}
}  // namespace trainer

template <GameLike G, NetworkLike<G> N, class H>
class Trainer {
  public:
    explicit Trainer(const TrainerSettings& settings) : settings(settings), net(settings.batch, Mode::TRAIN) {
        std::vector<float> each(size);
        for (const Param& p : N::params())
            for (int i = 0; i < p.size(); i++) each[p.offset + i] = p.frozen ? trainer::FROZEN : p.decay;
        to_device(decays, each.data(), size);
        for (int h = 0; h < H::COUNT; h++) {
            outputs[h] = device<real_t>(size_t(settings.batch) * H::OUTPUTS[h]);
            output_grads[h] = device<real_t>(size_t(settings.batch) * H::OUTPUTS[h]);
        }
        to_device(gpu_outputs, outputs, H::COUNT), to_device(gpu_output_grads, output_grads, H::COUNT);
    }

    const int size = size_of(N::params());
    TrainerState state{device<real_t>(size), device<real_t>(size), device<real_t>(size), statistics()};
    TrainerSettings settings;  // head weights and weight decay may change between steps

    // One step on settings.batch samples, on the GPU. Doesn't wait for it
    void step(const Sample<G>* batch, float learning_rate) {
        const int count = settings.batch, parts = blocks_of(size, trainer::THREADS);
        if (head_weights != settings.head_weights) {  // the copy waits for the steps before
            head_weights = settings.head_weights;
            to_device(gpu_head_weights, std::vector<real_t>(head_weights.begin(), head_weights.end()).data(), H::COUNT);
        }
        forward(state.weights, batch, outputs);
        LAUNCH(blocks_of(count, trainer::THREADS), trainer::THREADS, k_head_losses, batch, count, H{}, gpu_outputs,
               gpu_head_weights, gpu_output_grads, losses);
        net.backward(state.weights, inputs, count, output_grads, grads);
        LAUNCH(BLOCKS, trainer::THREADS, trainer::k_running, normal, N::STATISTICS, settings.momentum, state.running);
        state.steps++;
        LAUNCH(parts, trainer::THREADS, trainer::k_adamw, state.weights, state.mu, state.nu, grads, decays, size,
               learning_rate, settings.weight_decay, 1 - pow(0.9, state.steps), 1 - pow(0.999, state.steps), squares);
        LAUNCH(H::COUNT + 1, trainer::THREADS, trainer::k_tally, losses, count, H::COUNT, squares, parts, totals);
        tallied++;
    }
    // Since the last call, the means over the steps: each head's loss, then the gradient's norm.
    // Waits for the steps
    std::vector<float> read_losses() {
        std::vector<float> means;
        for (double total : to_host(totals, H::COUNT + 1)) means.push_back(total / tallied);
        CHECK_CUDA(cudaMemset(totals, 0, (H::COUNT + 1) * sizeof(double)));
        tallied = 0;
        return means;
    }

    void between_epochs(int epoch, Random& random, Metrics& metrics) {  // the network's own, if it has it
        if constexpr (requires { &N::between_epochs; }) net.between_epochs(state, epoch, random, metrics);
    }

    // The statistics of `weights`, not the trainer's own, over batches: begin, add each, finish
    void statistics_begin(const real_t* weights) {
        pooled_weights = weights, pooled_batches = 0;
        for (real_t* a : {pooled.mean, pooled.var, spread}) CHECK_CUDA(cudaMemset(a, 0, N::STATISTICS * sizeof(real_t)));
    }
    void statistics_add(const Sample<G>* batch) {
        forward(pooled_weights, batch, nullptr);
        LAUNCH(BLOCKS, trainer::THREADS, trainer::k_pool, normal, N::STATISTICS, ++pooled_batches, pooled, spread);
    }
    void statistics_finish(Statistics out) {
        LAUNCH(BLOCKS, trainer::THREADS, trainer::k_pooled, pooled, spread, N::STATISTICS, pooled_batches, out);
    }

  private:
    static constexpr int BLOCKS = N::STATISTICS / trainer::THREADS + 1;  // of a kernel over the statistics
    static Statistics statistics() { return {device<real_t>(N::STATISTICS), device<real_t>(N::STATISTICS)}; }

    void forward(const real_t* weights, const Sample<G>* batch, real_t* const* to) {
        LAUNCH(blocks_of(settings.batch, trainer::THREADS), trainer::THREADS, trainer::k_inputs<G>, batch,
               settings.batch, inputs);
        // from the state alone, so that a copied one goes on with the same bits
        const double debias = state.steps ? 1 - pow(settings.momentum, state.steps) : 1;
        LAUNCH(BLOCKS, trainer::THREADS, trainer::k_debias, state.running, N::STATISTICS, debias, normal);
        net.forward(Mode::TRAIN, weights, normal, inputs, settings.batch, to);
    }

    N net;
    float* decays = device<float>(size);  // each weight's share of the decay, or FROZEN
    typename G::Input* inputs = device<typename G::Input>(settings.batch);
    Statistics normal = statistics();  // the batch's
    real_t *outputs[H::COUNT], *output_grads[H::COUNT];  // a head's each, on the GPU
    real_t **gpu_outputs = device<real_t*>(H::COUNT), **gpu_output_grads = device<real_t*>(H::COUNT);
    std::vector<float> head_weights;  // as last copied to the GPU
    real_t* gpu_head_weights = device<real_t>(H::COUNT);
    real_t* losses = device<real_t>(size_t(settings.batch) * H::COUNT);
    real_t *grads = device<real_t>(size), *squares = device<real_t>(blocks_of(size, trainer::THREADS));
    double* totals = device<double>(H::COUNT + 1);  // over the steps since read_losses
    int tallied = 0;
    const real_t* pooled_weights = nullptr;
    int pooled_batches = 0;
    Statistics pooled = statistics();
    real_t* spread = device<real_t>(N::STATISTICS);
};

// initial weights, as each Param says
inline std::vector<real_t> initial_weights(const std::vector<Param>& params, Random& random) {
    std::vector<real_t> weights(size_of(params));
    for (const Param& p : params)
        for (int i = 0; i < p.size(); i++)
            weights[p.offset + i] = p.constant + p.uniform * (2 * random.uniform() - 1);
    return weights;
}

// `average` moved by `share` of the way to `weights`; each decayed tensor then has the norm it
// has in `weights`
inline void move_average(const std::vector<Param>& params, std::vector<real_t>& average,
                         const std::vector<real_t>& weights, float share) {
    for (const Param& p : params) {
        double moved = 0, wanted = 0;
        for (int i = p.offset; i < p.offset + p.size(); i++) {
            average[i] = (1 - share) * average[i] + share * weights[i];
            moved += double(average[i]) * average[i], wanted += double(weights[i]) * weights[i];
        }
        if (p.decay > 0 && moved > 0)
            for (int i = p.offset; i < p.offset + p.size(); i++) average[i] *= real_t(sqrt(wanted / moved));
    }
}
