// precision: float64
// The network, in float64: its outputs are those of the same network written plainly, and its
// gradients the slopes of the loss.
#include "plain.h"
#include "setup.cuh"

namespace {
using othello::Weights;

// out = the weights, those of one tensor moved along `way`
__global__ void k_move(const real_t* weights, const real_t* way, int from, int to, real_t by, real_t* out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < Weights::size) out[i] = weights[i] + (i >= from && i < to ? by * way[i] : 0);
}

// Each tensor's gradient along a random way through all its weights, against the slope of the loss
// that way: an error in any one weight shows. All is launched before the first loss is read
void check_gradients(Random& random) {
    constexpr int COUNT = 5;
    constexpr real_t NUDGE = 3e-7, ENDS[] = {-NUDGE, -NUDGE / 2, NUDGE / 2, NUDGE};
    const std::vector<real_t> weights = random_weights(random);
    Setup s(random_samples(random, COUNT), weights, 2);
    const std::vector<real_t> got = s.gradients();
    auto norm_of = [&](int from, int size) {
        double sum = 0;
        for (int i = from; i < from + size; i++) sum += got[i] * got[i];
        return sqrt(sum);
    };
    std::vector<Param> left;
    for (const Param& p : GameNetwork::params())
        if (!p.frozen) left.push_back(p);
        else report(p.name + ", which the next normalization cancels", norm_of(p.offset, p.size()) / norm_of(0, s.size), 1e-12);
    real_t *from = device<real_t>(s.size), *gpu_way = device<real_t>(s.size);
    real_t* losses = device<real_t>(left.size() * 4 * COUNT * 2);
    to_device(from, weights.data(), s.size);
    for (int round = 0; round < 5 && !left.empty(); round++) {
        std::vector<real_t> way(s.size);  // of sizes that differ, so that equal errors don't cancel
        for (real_t& v : way) v = (random.below(2) ? 1 : -1) * (0.5 + random.uniform() / 2);
        to_device(gpu_way, way.data(), s.size);
        real_t* to = losses;
        for (const Param& p : left)
            for (const real_t by : ENDS) {
                LAUNCH(blocks_of(s.size, 256), 256, k_move, from, gpu_way, p.offset, p.offset + p.size(), by, s.weights);
                s.forward(), s.find_losses(to);
                to += COUNT * 2;
            }
        const std::vector<real_t> all = to_host(losses, left.size() * 4 * COUNT * 2);
        std::vector<Param> again;
        for (size_t t = 0; t < left.size(); t++) {
            const Param& p = left[t];
            double loss[4] = {}, want = 0;
            for (int i = 0; i < 4 * COUNT * 2; i++)
                loss[i / (COUNT * 2)] += all[t * 4 * COUNT * 2 + i] * Setup::HEAD_WEIGHTS[i % 2] / COUNT;
            for (int i = p.offset; i < p.offset + p.size(); i++) want += got[i] * way[i];
            const double slope = (loss[2] - loss[1]) / NUDGE, norm = norm_of(p.offset, p.size());
            // If a ReLU or a maximum turned a corner within the nudge, the slope over all of it differs
            // from that over half of it, and neither is the gradient. Another way, then
            if (fabs((loss[3] - loss[0]) / (2 * NUDGE) - slope) > 1e-6 * norm) again.push_back(p);
            else report(p.name + "'s gradient, off by", fabs(slope - want) / norm, 1e-6);
        }
        left = again;
    }
    report("tensors whose every nudge turned a corner", left.size(), 0);
}

void check_outputs(Random& random) {
    const std::vector<real_t> weights = random_weights(random);
    Setup s(random_samples(random, 16), weights);
    const Plain plain(weights, s.inputs);
    s.forward();
    const auto policy = to_host(s.outputs[0], 16 * 65), value = to_host(s.outputs[1], 16);
    report("policy, off by", relative(policy, plain.policy, 16 * 65), 1e-10);
    report("value", relative(value, plain.value, 16), 1e-10);
    const auto mean = to_host(s.statistics.mean, plain.mean.size()), var = to_host(s.statistics.var, plain.var.size());
    report("means", relative(mean, plain.mean, plain.mean.size()), 1e-10);
    report("variances", relative(var, plain.var, plain.var.size()), 1e-10);

    // given those statistics, a few of the positions alone have the same outputs
    s.net.forward(Mode::PLAY, s.weights, s.statistics, s.gpu_inputs, 5, s.outputs);
    report("policy to play", relative(to_host(s.outputs[0], 5 * 65), policy, 5 * 65), 1e-10);
    report("value to play", relative(to_host(s.outputs[1], 5), value, 5), 1e-10);
    report("statistics it changed", to_host(s.statistics.mean, mean.size()) != mean || to_host(s.statistics.var, var.size()) != var, 0);

    // for the statistics alone, from another point near the means
    s.clear_statistics();
    s.net.forward(Mode::TRAIN, s.weights, s.statistics, s.gpu_inputs, 16, nullptr);
    report("means alone", relative(to_host(s.statistics.mean, mean.size()), mean, mean.size()), 1e-10);
    report("variances alone", relative(to_host(s.statistics.var, var.size()), var, var.size()), 1e-10);
}
}  // namespace

int main() {
    Random random{1};
    check_outputs(random);
    check_gradients(random);
    printf(failed ? "%d checks FAILED\n" : "all checks passed\n", failed);
    return failed != 0;
}
