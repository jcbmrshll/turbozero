// The training step for any game and network: heads' losses, AdamW, and the weights' average.
#pragma once
#include <cmath>
#include <optional>
#include <utility>
#include <vector>

#include "files.h"
#include "heads.cuh"
#include "network.h"

struct TrainerSettings {
    int batch = 4096;
    float weight_decay = 0.5f, head_weight_decay = 0.15f;  // of a network's Decay::WEIGHT and HEAD
    float momentum = 0.9f;            // of the running statistics
    std::vector<float> head_weights;  // one a head
};

// What training moves, all of it: what a saved run keeps of the trainer. On the GPU
struct TrainerState {
    real_t *weights, *mu, *nu;  // the weights, and AdamW's averages of their gradients and squares
    Statistics running;         // zeros at first; divide by 1 - momentum^steps
    int64_t steps = 0;
};

// What a network may learn beside its heads' outputs, from its insides and in training alone: nothing of it is in
// the files of weights, and play takes no longer for it. A game's own class has what this one, which learns
// nothing, has; `run`'s last type names it
struct NoAuxiliary {
    struct Options {
        std::vector<Setting> list() { return {}; }
    } options;  // the trainer's caller may change them between steps

    explicit NoAuxiliary(int /*batch*/) {}
    // Before each step: makes what the options ask for. True if launch() has other launches or arguments than
    // the last time, as it is recorded with the step
    template <class N>
    bool prepare(N&) { return false; }
    // Between the network's forward and its backward, which it can give gradients to. As those two may (network.h)
    template <class N, class G>
    void launch(const N&, const Sample<G>*) {}
    void step(float /*learning_rate*/, float /*head_weight_decay*/) {}  // of its own weights
    void report(Metrics&) {}  // the steps' since the last call. Waits for them
    // A save has keep()'s arrays, the first of them KEPT, if learned(). One without them can be gone on from too:
    // what it learns then begins anew
    static constexpr const char* KEPT = "";
    bool learned() const { return false; }
    void keep(StateFile&) {}
};

namespace trainer {
constexpr int THREADS = 256;  // a block
constexpr Decay FROZEN{255};  // in the place of a weight's decay

// A step reports each head's mean loss, each one's mean error, the mean entropy of the policies it
// learns, and then the norms of the gradient, of the weights that decay and of how far it moves those
enum { GRAD_NORM, WEIGHT_NORM, UPDATE_NORM, NORMS };
struct Squares {  // sums over a block's weights
    real_t grad, weight, update;
    HD void operator+=(const Squares& s) { grad += s.grad, weight += s.weight, update += s.update; }
};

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

// AdamW; and each block's sums, to squares[block]
static __global__ void k_adamw(real_t* __restrict__ w, real_t* __restrict__ mu, real_t* __restrict__ nu,
                               const real_t* __restrict__ grads, const Decay* __restrict__ decays, int size,
                               real_t learning_rate, real_t weight_decay, real_t head_weight_decay, real_t debias1,
                               real_t debias2, Squares* squares) {
    constexpr real_t BETA1 = 0.9, BETA2 = 0.999, EPSILON = 1e-8;
    const int i = blockIdx.x * THREADS + threadIdx.x;
    Squares sums{};
    if (i < size && decays[i] != FROZEN) {
        const real_t g = grads[i];
        const real_t m = mu[i] = BETA1 * mu[i] + (1 - BETA1) * g;
        const real_t v = nu[i] = BETA2 * nu[i] + (1 - BETA2) * g * g;
        const real_t before = w[i];
        const real_t decay = decays[i] == Decay::WEIGHT ? weight_decay : decays[i] == Decay::HEAD ? head_weight_decay : 0;
        w[i] -= learning_rate * (m / debias1 / (sqrt(v / debias2) + EPSILON) + decay * w[i]);
        const real_t update = w[i] - before;
        sums.grad = g * g;
        if (decays[i] != Decay::NONE) sums.weight = before * before, sums.update = update * update;
    }
    if (block_sum<THREADS>(sums)) squares[blockIdx.x] = sums;
}

// Position n's error under each head, 0 if it has none, and the entropy of the policy it teaches, to
// measures[n]. A thread a position: 65 moves of each are too many for the few threads of k_report
template <class G, class... H>
__global__ void k_measure(const Sample<G>* samples, int count, Heads<H...>, const real_t* const* outputs,
                          real_t* measures) {
    const int n = blockIdx.x * THREADS + threadIdx.x;
    if (n >= count) return;
    measures += size_t(n) * (sizeof...(H) + 1);
    int h = 0;
    auto one = [&]<class Head>() {
        measures[h] = 0;
        if constexpr (HasError<Head, G>) measures[h] = Head::error(outputs[h] + size_t(n) * Head::OUTPUTS, samples[n]);
        h++;
    };
    (one.template operator()<H>(), ...);
    real_t entropy = 0;
    for (float p : samples[n].policy) entropy -= p > 0 ? p * log(p) : 0;
    measures[h] = entropy;
}

// A block a number, to report[block]: the means of the losses and measures, then the norms
static __global__ void k_report(const real_t* losses, const real_t* measures, int count, int heads,
                                const Squares* squares, int parts, double* report) {
    const int b = blockIdx.x, measure = b - heads, norm = measure - heads - 1;
    double sum = 0;
    for (int i = threadIdx.x; i < (norm < 0 ? count : parts); i += THREADS)
        sum += measure < 0         ? losses[size_t(i) * heads + b]
               : norm < 0          ? measures[size_t(i) * (heads + 1) + measure]
               : norm == GRAD_NORM ? squares[i].grad
               : norm == WEIGHT_NORM ? squares[i].weight
                                     : squares[i].update;
    if (block_sum<THREADS>(sum)) report[b] = norm < 0 ? sum / count : sqrt(sum);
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

template <GameLike G, NetworkLike<G> N, class H, class A = NoAuxiliary>
class Trainer {
  public:
    explicit Trainer(const TrainerSettings& settings)
        : settings(settings), auxiliary(settings.batch), net(settings.batch, Mode::TRAIN) {
        std::vector<Decay> each(size);
        for (const Param& p : N::params())
            for (int i = 0; i < p.size(); i++) each[p.offset + i] = p.frozen ? trainer::FROZEN : p.decay;
        to_device(decays, each.data(), size);
        for (int h = 0; h < H::COUNT; h++) {
            outputs[h] = device<real_t>(size_t(settings.batch) * H::OUTPUTS[h]);
            output_grads[h] = device<real_t>(size_t(settings.batch) * H::OUTPUTS[h]);
        }
        to_device(gpu_outputs, outputs, H::COUNT), to_device(gpu_output_grads, output_grads, H::COUNT);
    }

    static constexpr int NUMBERS = 2 * H::COUNT + 1 + trainer::NORMS;  // a step reports
    const int size = size_of(N::params());
    TrainerState state{device<real_t>(size), device<real_t>(size), device<real_t>(size), statistics()};
    TrainerSettings settings;  // head weights and weight decay may change between steps
    typename H::Options options;  // the heads' own, which may too
    A auxiliary;

    // One step on settings.batch samples, on the GPU. Doesn't wait for it
    void step(const Sample<G>* batch, float learning_rate) {
        const int count = settings.batch, parts = blocks_of(size, trainer::THREADS);
        const GpuWork work;
        if (head_weights != settings.head_weights) {  // the copy waits for the steps before
            head_weights = settings.head_weights;
            to_device(gpu_head_weights, std::vector<real_t>(head_weights.begin(), head_weights.end()).data(), H::COUNT);
        }
        if (used_options != options) used_options = options, to_device(gpu_options, &options, 1);
        if (auxiliary.prepare(net)) graph.record_again();
        debias();
        graph.run(batch, [&] {
            forward(state.weights, batch, outputs);
            LAUNCH(blocks_of(count, trainer::THREADS), trainer::THREADS, k_head_losses, batch, count, H{}, gpu_outputs,
                   gpu_head_weights, gpu_output_grads, losses, gpu_options);
            LAUNCH(blocks_of(count, trainer::THREADS), trainer::THREADS, trainer::k_measure, batch, count, H{},
                   gpu_outputs, measures);
            auxiliary.launch(net, batch);
            net.backward(state.weights, inputs, count, output_grads, grads);
        });
        LAUNCH(BLOCKS, trainer::THREADS, trainer::k_running, normal, N::STATISTICS, settings.momentum, state.running);
        state.steps++;
        LAUNCH(parts, trainer::THREADS, trainer::k_adamw, state.weights, state.mu, state.nu, grads, decays, size,
               learning_rate, settings.weight_decay, settings.head_weight_decay, 1 - pow(0.9, state.steps),
               1 - pow(0.999, state.steps), squares);
        auxiliary.step(learning_rate, settings.head_weight_decay);
        if (reported == REPORTS) fetch_reports();
        LAUNCH(NUMBERS, trainer::THREADS, trainer::k_report, losses, measures, count, H::COUNT, squares, parts,
               gpu_reports + reported * NUMBERS);
        reported++;
    }
    // What the steps since the last call report, NUMBERS each. Waits for them
    std::vector<double> read_reports() {
        fetch_reports();
        return std::exchange(reports, {});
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
        const GpuWork work;
        debias();
        forward(pooled_weights, batch, nullptr);
        LAUNCH(BLOCKS, trainer::THREADS, trainer::k_pool, normal, N::STATISTICS, ++pooled_batches, pooled, spread);
    }
    void statistics_finish(Statistics out) {
        LAUNCH(BLOCKS, trainer::THREADS, trainer::k_pooled, pooled, spread, N::STATISTICS, pooled_batches, out);
    }

  private:
    static constexpr int BLOCKS = N::STATISTICS / trainer::THREADS + 1;  // of a kernel over the statistics
    static Statistics statistics() { return {device<real_t>(N::STATISTICS), device<real_t>(N::STATISTICS)}; }

    void debias() {  // the running statistics, to `normal`: what forward starts from
        // from the state alone, so that a copied one goes on with the same bits
        const double debias = state.steps ? 1 - pow(settings.momentum, state.steps) : 1;
        LAUNCH(BLOCKS, trainer::THREADS, trainer::k_debias, state.running, N::STATISTICS, debias, normal);
    }
    void forward(const real_t* weights, const Sample<G>* batch, real_t* const* to) {
        LAUNCH(blocks_of(settings.batch, trainer::THREADS), trainer::THREADS, trainer::k_inputs<G>, batch,
               settings.batch, inputs);
        net.forward(Mode::TRAIN, weights, normal, inputs, settings.batch, to);
    }

    void fetch_reports() {
        const std::vector<double> more = to_host(gpu_reports, reported * NUMBERS);
        reports.insert(reports.end(), more.begin(), more.end());
        reported = 0;
    }

    N net;
    Graph graph;  // of a step, from the inputs to the gradients
    Decay* decays = device<Decay>(size);  // each weight's, or FROZEN
    typename G::Input* inputs = device<typename G::Input>(settings.batch);
    Statistics normal = statistics();  // the batch's
    real_t *outputs[H::COUNT], *output_grads[H::COUNT];  // a head's each, on the GPU
    real_t **gpu_outputs = device<real_t*>(H::COUNT), **gpu_output_grads = device<real_t*>(H::COUNT);
    std::vector<float> head_weights;  // as last copied to the GPU
    real_t* gpu_head_weights = device<real_t>(H::COUNT);
    std::optional<typename H::Options> used_options;  // the same
    typename H::Options* gpu_options = device<typename H::Options>(1);
    real_t* losses = device<real_t>(size_t(settings.batch) * H::COUNT);
    real_t* measures = device<real_t>(size_t(settings.batch) * (H::COUNT + 1));
    real_t* grads = device<real_t>(size);
    trainer::Squares* squares = device<trainer::Squares>(blocks_of(size, trainer::THREADS));
    static constexpr int REPORTS = 256;  // steps between two waits for the GPU, at most
    double* gpu_reports = device<double>(REPORTS * NUMBERS);
    int reported = 0;             // of those, since they were last fetched
    std::vector<double> reports;  // fetched before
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
        if (p.decay != Decay::NONE && moved > 0)
            for (int i = p.offset; i < p.offset + p.size(); i++) average[i] *= real_t(sqrt(wanted / moved));
    }
}
