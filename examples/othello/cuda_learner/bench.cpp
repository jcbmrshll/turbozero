// Times training steps on made-up positions: bench [batch] [steps] [repeats]
#include <chrono>
#include <cstdio>
#include <random>

#include "train.h"

int main(int argc, char** argv) {
    const int batch = argc > 1 ? atoi(argv[1]) : 4096, steps = argc > 2 ? atoi(argv[2]) : 256;
    const int repeats = argc > 3 ? atoi(argv[3]) : 5;
    Trainer::set_symmetries();
    Trainer t(batch, Type::bf16);
    std::mt19937_64 random(0);
    std::normal_distribution<float> normal(0, 0.1f);
    std::vector<float> weights(P::size);
    for (float& w : weights) w = normal(random);
    to_device(t.params, weights.data(), P::size);
    const int rows = 1 << 16;
    Positions buffer = Positions::allocate(rows);
    std::vector<uint64_t> me(rows), opp(rows), legal(rows);
    std::vector<float> policy(size_t(rows) * ACTIONS), value(rows);
    for (int i = 0; i < rows; i++) {
        const uint64_t full = random() | random();
        me[i] = random() & full, opp[i] = full & ~me[i], legal[i] = ~full | 1;
        const int n = __builtin_popcountll(legal[i]);
        for (int a = 0; a < 64; a++) policy[size_t(i) * ACTIONS + a] = (legal[i] >> a & 1) / float(n);
        value[i] = int(random() % 3) - 1;
    }
    to_device(buffer.me, me.data(), rows), to_device(buffer.opp, opp.data(), rows);
    to_device(buffer.legal, legal.data(), rows), to_device(buffer.value, value.data(), rows);
    to_device(buffer.policy, policy.data(), policy.size());
    std::vector<int> row(size_t(batch) * steps);
    std::vector<uint8_t> symmetry(row.size());
    for (size_t i = 0; i < row.size(); i++) row[i] = random() % rows, symmetry[i] = random() % 8;
    int* r = device<int>(row.size());
    uint8_t* s = device<uint8_t>(row.size());
    to_device(r, row.data(), row.size()), to_device(s, symmetry.data(), row.size());
    for (int k = 0; k <= repeats; k++) {
        const auto from = std::chrono::steady_clock::now();
        for (int i = 0; i < steps; i++) t.gather(buffer, r + size_t(i) * batch, s + size_t(i) * batch), t.step(i);
        const Losses last = t.read_losses(steps).back();
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - from).count();
        printf("%s%.3f ms a step, %.0f positions/s (loss %.3f)\n", k ? "" : "warm-up: ", ms / steps,
               batch * steps / ms * 1000, last.loss);
    }
    // one step's time by kernel
    profile_start();
    t.gather(buffer, r, s), t.step(0);
    profile_print();
}
