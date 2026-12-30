// Times the network on made-up positions: bench [batch] [repeats]
#include <chrono>
#include <cstdio>

#include "othello.cuh"

int main(int argc, char** argv) {
    const int batch = argc > 1 ? atoi(argv[1]) : 4096, repeats = argc > 2 ? atoi(argv[2]) : 5, steps = 100;
    Random random{0};
    std::vector<Sample<Othello>> samples(batch);
    std::vector<Othello::Input> positions(batch);
    for (int i = 0; i < batch; i++) {
        const uint64_t full = random.next() | random.next(), me = random.next() & full;
        positions[i] = samples[i].input = {me, full & ~me};
        for (uint8_t& legal : samples[i].legal) legal = random.next() | 1;
        for (float& p : samples[i].policy) p = 1.f / Othello::ACTIONS;
        samples[i].result = int(random.below(3)) - 1;
    }
    auto* gpu_samples = device<Sample<Othello>>(batch);
    auto* inputs = device<Othello::Input>(batch);
    to_device(gpu_samples, samples.data(), batch), to_device(inputs, positions.data(), batch);

    std::vector<real_t> start;
    for (const Param& p : GameNetwork::params())
        for (int i = 0; i < p.size(); i++) start.push_back(p.constant + p.uniform * (2 * random.uniform() - 1));
    real_t *weights = device<real_t>(start.size()), *grads = device<real_t>(start.size());
    to_device(weights, start.data(), start.size());
    const Statistics statistics{device<real_t>(GameNetwork::STATISTICS), device<real_t>(GameNetwork::STATISTICS)};
    real_t *outputs[2], *output_grads[2];
    for (int h = 0; h < 2; h++)
        for (real_t** a : {&outputs[h], &output_grads[h]}) *a = device<real_t>(size_t(batch) * GameHeads::OUTPUTS[h]);
    real_t **gpu_outputs = device<real_t*>(2), **gpu_grads = device<real_t*>(2);
    real_t *head_weights = device<real_t>(2), *losses = device<real_t>(batch * 2);
    const real_t each[] = {1, 1};
    to_device(gpu_outputs, outputs, 2), to_device(gpu_grads, output_grads, 2), to_device(head_weights, each, 2);
    GameNetwork net(batch, Mode::TRAIN);

    auto forward = [&](Mode mode) { net.forward(mode, weights, statistics, inputs, batch, outputs); };
    auto time = [&](const char* what, auto step) {
        for (int k = 0; k <= repeats; k++) {
            const auto from = std::chrono::steady_clock::now();
            for (int i = 0; i < steps; i++) step();
            CHECK_CUDA(cudaDeviceSynchronize());
            const std::chrono::duration<double, std::milli> ms = std::chrono::steady_clock::now() - from;
            if (k) printf("%s: %.3f ms\n", what, ms.count() / steps);  // the first is a warm-up
        }
    };
    time("forward, losses, backward", [&] {
        forward(Mode::TRAIN);
        LAUNCH(blocks_of(batch, 64), 64, k_head_losses, gpu_samples, batch, GameHeads{}, gpu_outputs, head_weights, device<SearchShare>(1),
               gpu_grads, losses);
        net.backward(weights, inputs, batch, output_grads, grads);
    });
    time("forward to train", [&] { forward(Mode::TRAIN); });
    prepare(net, weights);
    time("forward to play", [&] { forward(Mode::PLAY); });
}
