// precision: float64
// The interfaces, by a whole small game: Nim's rules hold, and its network's gradients are the
// slopes of the loss, each weight nudged in turn.
#include <cmath>

#include "../replay.cuh"
#include "../selfplay.cuh"
#include "../trainer.cuh"
#include "toy/toy.cuh"

namespace {
int failed = 0;
void report(const char* what, double off, double most) {
    const bool ok = off <= most;  // false for a NaN
    failed += !ok;
    printf("%-40s %.2e, at most %.0e%s\n", what, off, most, ok ? "" : "   FAILED");
}

std::vector<Sample<Nim>> random_samples(Random& random, int count) {
    std::vector<Sample<Nim>> samples;
    while (int(samples.size()) < count) {
        std::vector<Nim::State> states{Nim::start(random)};
        while (!Nim::over(states.back())) {
            Nim::State s = states.back();
            int a = random.below(Nim::ACTIONS);
            while (!Nim::legal(s, a)) a = random.below(Nim::ACTIONS);
            Nim::play(s, a);
            states.push_back(s);
        }
        const Nim::State end = states.back();
        states.pop_back();
        for (const Nim::State& at : states) {
            Sample<Nim> s{};
            s.input = Nim::input(at);
            float total = 0;
            for (int a = 0; a < Nim::ACTIONS; a++)
                if (Nim::legal(at, a)) s.legal[a / 8] |= 1 << a % 8, total += s.policy[a] = 0.1f + random.uniform();
            for (float& p : s.policy) p /= total;
            s.result = Nim::result(end, Nim::player(at));
            Nim::labels(at, end, s.labels);
            samples.push_back(s);
        }
    }
    samples.resize(count);
    return samples;
}
}  // namespace

int main() {
    constexpr int COUNT = 64, HEADS = NimHeads::COUNT;
    Random random{1};
    const std::vector<Sample<Nim>> samples = random_samples(random, COUNT);
    std::vector<Nim::Input> inputs;
    for (const auto& s : samples) inputs.push_back(s.input);
    auto* gpu_samples = device<Sample<Nim>>(COUNT);
    auto* gpu_inputs = device<Nim::Input>(COUNT);
    to_device(gpu_samples, samples.data(), COUNT), to_device(gpu_inputs, inputs.data(), COUNT);

    const std::vector<Param> params = NimNetwork::params();
    std::vector<real_t> weights;
    for (const Param& p : params)
        for (int i = 0; i < p.size(); i++) weights.push_back(p.constant + p.uniform * (2 * random.uniform() - 1));
    const int size = size_of(params);
    real_t *w = device<real_t>(size), *grads = device<real_t>(size), *losses = device<real_t>(COUNT * HEADS);
    real_t *outputs[HEADS], *output_grads[HEADS];
    for (int h = 0; h < HEADS; h++)
        outputs[h] = device<real_t>(COUNT * NimHeads::OUTPUTS[h]), output_grads[h] = device<real_t>(COUNT * NimHeads::OUTPUTS[h]);
    real_t **gpu_outputs = device<real_t*>(HEADS), **gpu_grads = device<real_t*>(HEADS), *head_weights = device<real_t>(HEADS);
    to_device(gpu_outputs, outputs, HEADS), to_device(gpu_grads, output_grads, HEADS);
    const real_t each[HEADS] = {1, 0.5, 0.1};
    to_device(head_weights, each, HEADS);
    const Statistics statistics{device<real_t>(NimNetwork::STATISTICS), device<real_t>(NimNetwork::STATISTICS)};
    NimNetwork net(COUNT);

    auto loss = [&] {
        to_device(w, weights.data(), size);
        net.forward(Mode::TRAIN, w, statistics, gpu_inputs, COUNT, outputs);
        LAUNCH(1, COUNT, k_head_losses, gpu_samples, COUNT, NimHeads{}, gpu_outputs, head_weights, gpu_grads, losses);
        const std::vector<real_t> all = to_host(losses, COUNT * HEADS);
        double sum = 0;
        for (int i = 0; i < COUNT * HEADS; i++) sum += all[i] * each[i % HEADS] / COUNT;
        return sum;
    };
    loss();
    net.backward(w, gpu_inputs, COUNT, output_grads, grads);
    const std::vector<real_t> got = to_host(grads, size);
    for (const Param& p : params) {
        double off = 0, whole = 0;
        for (int i = p.offset; i < p.offset + p.size(); i++) {
            const real_t at = weights[i], nudge = 1e-6;
            weights[i] = at + nudge;
            const double up = loss();
            weights[i] = at - nudge;
            const double slope = (up - loss()) / (2 * nudge);
            weights[i] = at;
            off += pow(slope - got[i], 2), whole += slope * slope;
        }
        report((p.name + "'s gradient, off by").c_str(), sqrt(off / whole), 1e-6);
    }

    // turning a position turns its moves
    int wrong = 0;
    for (int i = 0; i < 1000; i++) {
        const Nim::State s = Nim::start(random);
        const Nim::Input x = Nim::turn(Nim::input(s), 1);
        const Nim::State turned{{x.piles[0], x.piles[1]}, s.player, s.moves};
        for (int a = 0; a < Nim::ACTIONS; a++) wrong += Nim::legal(s, a) != Nim::legal(turned, Nim::turn_action(a, 1));
    }
    report("moves that turn wrongly", wrong, 0);
    printf(failed ? "%d checks FAILED\n" : "all checks passed\n", failed);
    return failed != 0;
}
