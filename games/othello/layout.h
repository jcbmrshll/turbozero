// The 4x64 network's sizes, and where its weights and its normalizations' channels are.
#pragma once
#include "../../core/network.h"

namespace othello {
constexpr int BLOCKS = 4;
constexpr int C = 64;        // the trunk's channels
constexpr int H = 128;       // a block's hidden channels
constexpr int HEAD = 32;     // channels of each of the heads' three convolutions, which run as one:
constexpr int HEADS = 96;    // the policy's, those pooled for the policy, those pooled for the value
constexpr int POOLED = 64;   // features pooled over the board: 32 means, then 32 maxima
constexpr int HIDDEN = 256;  // the value's hidden layer
constexpr int TAPS = 57;     // a depthwise filter's weights: its centre and 7 along each ray

// Every normalization's channels, one after another: in the statistics, and in the weights' scales
// and offsets. added(i) is that of what the trunk before block i last added, from the stem or a block
struct Norms {
    static constexpr int added(int i) { return i * (C + H + C); }
    static constexpr int filter(int i) { return added(i) + C; }
    static constexpr int expand(int i) { return filter(i) + C; }
    static constexpr int last = BLOCKS * (C + H + C) + C, heads = last + C, size = heads + HEADS;
};

// Offsets into the weights. Matrices are (outputs, inputs), row by row
struct Weights {
    static constexpr int stem = 0;                             // (C, 2 planes, 3, 3)
    static constexpr int blocks = stem + C * 18;
    static constexpr int block_size = C * TAPS + H * C + C * H;
    static constexpr int filter(int i) { return blocks + i * block_size; }  // (C, TAPS)
    static constexpr int expand(int i) { return filter(i) + C * TAPS; }     // (H, C)
    static constexpr int project(int i) { return expand(i) + H * C; }       // (C, H)
    static constexpr int heads = blocks + BLOCKS * block_size;  // (HEADS, C)
    static constexpr int pool_linear = heads + HEADS * C;       // (HEAD, POOLED)
    static constexpr int square = pool_linear + HEAD * POOLED;  // (HEAD), then the pass's offset:
    static constexpr int pass_b = square + HEAD;                // their gradients are summed as one
    static constexpr int pass_w = pass_b + 1;                   // (POOLED)
    static constexpr int hidden_w = pass_w + POOLED;            // (HIDDEN, POOLED)
    static constexpr int hidden_b = hidden_w + HIDDEN * POOLED;
    static constexpr int value_w = hidden_b + HIDDEN;           // (HIDDEN)
    static constexpr int value_b = value_w + HIDDEN;
    static constexpr int norms = value_b + 1;                   // scales, then offsets: Norms::size each
    static constexpr int size = norms + 2 * Norms::size;
};

inline std::vector<Param> params() {
    using W = Weights;
    using N = Norms;
    std::vector<Param> all;
    // uniform within 1 / sqrt(inputs)
    auto linear = [&](const std::string& name, int offset, std::vector<int> shape, int inputs) {
        all.push_back({name, offset, shape, 1 / sqrtf(inputs), 0, shape.size() > 1 ? 1.f : 0.f});
    };
    linear("stem.w", W::stem, {C, 2, 3, 3}, 18);
    for (int i = 0; i < BLOCKS; i++) {
        const std::string block = "b" + std::to_string(i);
        linear(block + ".dw.w", W::filter(i), {C, TAPS}, TAPS);
        linear(block + ".expand.w", W::expand(i), {H, C}, C);
        linear(block + ".project.w", W::project(i), {C, H}, H);
    }
    const char* heads[] = {"policy", "pool", "value"};
    for (int h = 0; h < 3; h++) linear(heads[h] + std::string(".w"), W::heads + h * HEAD * C, {HEAD, C}, C);
    linear("pool_linear.w", W::pool_linear, {HEAD, POOLED}, POOLED);
    linear("square.w", W::square, {1, HEAD}, HEAD);
    linear("pass.b", W::pass_b, {1}, POOLED);
    linear("pass.w", W::pass_w, {1, POOLED}, POOLED);
    linear("hidden.w", W::hidden_w, {HIDDEN, POOLED}, POOLED);
    linear("hidden.b", W::hidden_b, {HIDDEN}, POOLED);
    linear("value_out.w", W::value_w, {1, HIDDEN}, HIDDEN);
    linear("value_out.b", W::value_b, {1}, HIDDEN);

    for (const bool offsets : {false, true}) {
        auto norm = [&](const std::string& name, int at, int channels, float scale = 1, bool frozen = false) {
            all.push_back({name + (offsets ? ".b" : ".a"), W::norms + offsets * N::size + at, {channels}, 0,
                           offsets ? 0 : scale, 0, offsets && frozen});
        };
        norm("stem", N::added(0), C);
        for (int i = 0; i < BLOCKS; i++) {
            const std::string block = "b" + std::to_string(i);
            // the next normalization cancels a filter's offset and the last block's, which stay 0;
            // a block starts by adding nothing
            norm(block + ".dw", N::filter(i), C, 1, true);
            norm(block + ".expand", N::expand(i), H);
            norm(block + ".project", N::added(i + 1), C, 0, i == BLOCKS - 1);
        }
        norm("final", N::last, C);
        for (int h = 0; h < 3; h++) norm(heads[h], N::heads + h * HEAD, HEAD);
    }
    return all;
}
}  // namespace othello
