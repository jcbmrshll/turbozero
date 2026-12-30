// What the tests of the large network and of its other parts share.
#pragma once
#include "../../../core/checks.cuh"
#include "../12x128/12x128.cuh"

const Othello::State OPENING = Othello::position(1ull << 28 | 1ull << 35, 1ull << 27 | 1ull << 36, 0);  // the usual one

// The outputs for the positions of one game, as a sum that depends on where each is, from JAX's
// network of the same shape with the same weights: a mistake made both forward and back shows here
template <class N>
void check_known_answer(Report& report, double known) {
    Random random{1};
    std::vector<Othello::Input> positions;
    for (Othello::State s = OPENING; !Othello::over(s);
         Othello::play(s, checks::legal_moves<Othello>(s).back()))
        positions.push_back(Othello::input(s));
    const std::vector<real_t> weights = checks::wide_weights(N::params(), random);
    checks::NetworkBench<Othello, N, GameHeads> bench(positions.size(), random);
    to_device(bench.weights, weights.data(), weights.size());
    to_device(bench.inputs, positions.data(), positions.size());
    double sum = 0;
    const std::vector<real_t> outputs = bench.answer(bench.net, Mode::TRAIN, positions.size()).outputs;
    for (size_t i = 0; i < outputs.size(); i++) sum += outputs[i] * sin(double(i));
    report("the network's known answer, off by", fabs(sum / known - 1), 1e-9);
}
