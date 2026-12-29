// What the network's tests share: random positions and weights, and the arrays of a training step.
#pragma once
#include <cmath>
#include <cstdio>

#include "../othello.cuh"

inline int failed = 0;
inline void report(const std::string& what, double off, double most) {
    const bool ok = off <= most;  // false for a NaN
    failed += !ok;
    printf("%-50s %.2e, at most %.0e%s\n", what.c_str(), off, most, ok ? "" : "   FAILED");
}
// |got - want| / |want|, of the first n
template <class A, class B>
double relative(const A& got, const B& want, size_t n) {
    double off = 0, whole = 0;
    for (size_t i = 0; i < n; i++) off += pow(got[i] - want[i], 2), whole += pow(want[i], 2);
    return sqrt(off / whole);
}

// positions of random games, with random targets, and any moves legal: a pass never has another
// legal beside it, so its logit would have no gradient
inline std::vector<Sample<Othello>> random_samples(Random& random, int count) {
    std::vector<Sample<Othello>> samples;
    while (int(samples.size()) < count) {
        Othello::State s = Othello::start(random);
        for (int left = random.below(55); left && !Othello::over(s); left--) {
            int a = random.below(65);
            while (!Othello::legal(s, a)) a = random.below(65);
            Othello::play(s, a);
        }
        if (Othello::over(s)) continue;
        Sample<Othello> x{};
        x.input = Othello::input(s);
        float total = 0;
        for (int a = 0; a < 65; a++)
            if (a == Othello::PASS || random.below(2)) x.legal[a / 8] |= 1 << a % 8, total += x.policy[a] = random.uniform();
        for (float& p : x.policy) p /= total;
        x.result = int(random.below(3)) - 1;
        samples.push_back(x);
    }
    return samples;
}
// as at the start of training, but the normalizations' moved from there: the blocks' add something
inline std::vector<real_t> random_weights(Random& random) {
    std::vector<real_t> weights;
    for (const Param& p : GameNetwork::params())
        for (int i = 0; i < p.size(); i++)
            weights.push_back(p.constant + (p.uniform ? p.uniform : 0.5) * (2 * random.uniform() - 1));
    return weights;
}

struct Setup {
    static constexpr real_t HEAD_WEIGHTS[] = {1, 0.5};
    const std::vector<Sample<Othello>> samples;
    std::vector<Othello::Input> inputs;
    int count;  // the first ones, of all there is room for
    const int size = size_of(GameNetwork::params());
    GameNetwork net;
    Sample<Othello>* gpu_samples = device<Sample<Othello>>(count);
    Othello::Input* gpu_inputs = device<Othello::Input>(count);
    real_t *weights = device<real_t>(size), *grads = device<real_t>(size), *losses = device<real_t>(count * 2);
    Statistics statistics{device<real_t>(GameNetwork::STATISTICS), device<real_t>(GameNetwork::STATISTICS)};
    real_t *outputs[2] = {device<real_t>(count * 65), device<real_t>(count)};
    real_t *output_grads[2] = {device<real_t>(count * 65), device<real_t>(count)};
    real_t **gpu_outputs = device<real_t*>(2), **gpu_grads = device<real_t*>(2), *head_weights = device<real_t>(2);

    // room for `spare` positions more than there are
    Setup(const std::vector<Sample<Othello>>& s, const std::vector<real_t>& w, int spare = 0)
        : samples(s), count(s.size()), net(count + spare) {
        for (const auto& x : samples) inputs.push_back(x.input);
        to_device(gpu_samples, samples.data(), count), to_device(gpu_inputs, inputs.data(), count);
        to_device(gpu_outputs, outputs, 2), to_device(gpu_grads, output_grads, 2);
        to_device(head_weights, HEAD_WEIGHTS, 2), to_device(weights, w.data(), size);
    }
    void clear_statistics() {
        for (real_t* a : {statistics.mean, statistics.var})
            CHECK_CUDA(cudaMemset(a, 0, GameNetwork::STATISTICS * sizeof(real_t)));
    }
    void forward(Mode mode = Mode::TRAIN) { net.forward(mode, weights, statistics, gpu_inputs, count, outputs); }
    void find_losses(real_t* to) {
        LAUNCH(blocks_of(count, 64), 64, k_head_losses, gpu_samples, count, GameHeads{}, gpu_outputs, head_weights,
               gpu_grads, to);
    }
    void find_gradients() {
        clear_statistics(), forward(), find_losses(losses);
        net.backward(weights, gpu_inputs, count, output_grads, grads);
    }
    std::vector<real_t> gradients() { return find_gradients(), to_host(grads, size); }
};
