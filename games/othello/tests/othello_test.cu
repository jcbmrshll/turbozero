// precision: bf16
// The rules; and the network as it trains, in bfloat16: outputs and gradients are near double's, more
// boards than it takes at a time change nothing, and it doesn't wait for the GPU.
#include <atomic>
#include <chrono>

#include "plain.h"
#include "rules.cuh"

namespace {
// the same positions twice over have the same outputs and gradients
void check_tiles(Random& random) {
    std::vector<Sample<Othello>> samples = random_samples(random, 520);
    for (int i = 0; i < 520; i++) samples.push_back(samples[i]);
    Setup s(samples, random_weights(random));
    s.count = 520;
    const std::vector<real_t> want = s.gradients();
    std::vector<real_t> policy = to_host(s.outputs[0], 520 * 65);
    policy.insert(policy.end(), policy.begin(), policy.end());
    s.count = 1040;
    report("1040 positions' gradients, off by", relative(s.gradients(), want, want.size()), 3e-2);
    report("their policy", relative(to_host(s.outputs[0], 1040 * 65), policy, 1040 * 65), 1e-2);

    // Once more, the GPU standing still until all is launched, or 200 ms: too long, so that waits for it.
    // (The first time cuBLAS multiplies matrices of a size, it may wait to load a kernel)
    std::atomic<bool> launched = false, waited = false;
    std::pair both{&launched, &waited};
    auto stand = [](void* p) {
        auto [launched, waited] = *static_cast<decltype(both)*>(p);
        const auto end = std::chrono::steady_clock::now() + std::chrono::milliseconds(200);
        while (!*launched && !*waited) *waited = std::chrono::steady_clock::now() > end;
    };
    CHECK_CUDA(cudaLaunchHostFunc(nullptr, stand, &both));
    s.forward(), s.net.backward(s.weights, s.gpu_inputs, s.count, s.output_grads, s.grads);
    launched = true;
    CHECK_CUDA(cudaDeviceSynchronize());
    report("waits for the GPU", waited, 0);
}
}  // namespace

int main() {
    Random random{1};
    check_rules(random);
    check_tiles(random);

    const std::vector<real_t> weights = random_weights(random);
    Setup s(random_samples(random, 16), weights);
    const Plain plain(weights, s.inputs);
    s.forward();
    report("policy, off by", relative(to_host(s.outputs[0], 16 * 65), plain.policy, 16 * 65), 1e-2);
    report("value", relative(to_host(s.outputs[1], 16), plain.value, 16), 1e-2);
    report("means", relative(to_host(s.statistics.mean, plain.mean.size()), plain.mean, plain.mean.size()), 1e-2);
    report("variances", relative(to_host(s.statistics.var, plain.var.size()), plain.var, plain.var.size()), 1e-2);
    s.forward(Mode::PLAY);
    report("policy to play", relative(to_host(s.outputs[0], 16 * 65), plain.policy, 16 * 65), 1e-2);

    // the slope of the plain network's loss along each of two random ways through all the weights
    const std::vector<real_t> got = s.gradients(), again = s.gradients();
    report("gradients that differ a second time", got != again, 0);
    auto loss = [&](const std::vector<double>& w) {
        const Plain p(w, s.inputs);
        double sum = 0;
        for (int b = 0; b < s.count; b++) {
            const Sample<Othello>& x = s.samples[b];
            double total = 0;
            for (int a = 0; a < 65; a++)
                if (x.is_legal(a)) total += exp(p.policy[b * 65 + a]);
            for (int a = 0; a < 65; a++)
                if (x.is_legal(a)) sum -= Setup::HEAD_WEIGHTS[0] * x.policy[a] * (p.policy[b * 65 + a] - log(total));
            sum += Setup::HEAD_WEIGHTS[1] * pow(tanh(p.value[b]) - x.result, 2) / 2;
        }
        return sum / s.count;
    };
    double off = 0, whole = 0;
    for (real_t g : got) whole += g * g;
    for (int way = 0; way < 2; way++) {
        std::vector<double> up(weights.begin(), weights.end()), down = up;
        double want = 0;
        for (size_t i = 0; i < up.size(); i++) {
            const double by = random.below(2) ? 1 : -1;
            up[i] += by * 1e-6, down[i] -= by * 1e-6, want += got[i] * by;
        }
        off = fmax(off, fabs((loss(up) - loss(down)) / 2e-6 - want));
    }
    report("gradients along 2 ways", off / sqrt(whole), 5e-2);
    printf(failed ? "%d checks FAILED\n" : "all checks passed\n", failed);
    return failed != 0;
}
