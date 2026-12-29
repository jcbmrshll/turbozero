// The ray network's sizes, and where its weights and its normalizations' channels are.
#pragma once
#include "patterns.cuh"

namespace othello {
constexpr int GATES = 8;      // gate channels, each for C / GATES channels in a row
constexpr int MIXED = 16;     // a block's channels that are pooled over the board: the last ones
constexpr int ORBITS = 10;    // sets of squares that the symmetries map onto each other
constexpr int HIDDEN = 256;   // the margin's hidden layer
constexpr int MARGINS = 65;   // -64, -62 .. 64
constexpr int QUERIES = 4;    // of the margin's attention
constexpr int PHASES = 6;     // of the game, by the discs on the board

// GATED: a block's MLP multiplies relu(u) by v, two halves of its first layer's output, in place of
// the ReLU of the whole. PATTERNED: the stem adds the pattern tables. ATTENTIVE: the margin's features
// are also pooled by attention, and its hidden layer moves with the phase of the game (margin_head.cuh).
// The tests check a small network: BLOCKS and C are 12 and 128 in training
template <int BLOCKS_, int C_, bool GATED_, bool PATTERNED_, bool ATTENTIVE_ = false>
struct Rays {
    static constexpr int BLOCKS = BLOCKS_, C = C_;
    static constexpr bool GATED = GATED_, PATTERNED = PATTERNED_, ATTENTIVE = ATTENTIVE_;
    static constexpr int H = 2 * C;              // channels of a block's first layer
    static constexpr int U = GATED ? C : 2 * C;  // and those its second takes
    static constexpr int FEATURES = POOLED + (ATTENTIVE ? QUERIES * HEAD : 0);  // of a board, the margin's

    // Every normalization's channels, one after another: in the statistics, and in the weights'
    // scales and offsets. added(i) is that of what the trunk before block i last added
    struct Norms {
        static constexpr int added(int i) { return i * (C + GATES + C + H); }
        static constexpr int gates(int i) { return added(i) + C; }
        static constexpr int filter(int i) { return gates(i) + GATES; }
        static constexpr int expand(int i) { return filter(i) + C; }
        static constexpr int last = added(BLOCKS) + C, heads = last + C;
        static constexpr int features = heads + HEADS;  // the margin's, one a board
        static constexpr int patterns = features + FEATURES;  // what the tables add to the trunk
        static constexpr int grid = patterns + C;             // what they give each square, before the matrix
        static constexpr int size = patterns + (PATTERNED ? C + WIDE : 0);
    };

    // Offsets into the weights. Matrices are (outputs, inputs), row by row
    struct Weights {
        // those multiplied as compute_t
        static constexpr int block_size = GATES * C + H * C + C * U;
        static constexpr int gates(int i) { return i * block_size; }          // (GATES, C)
        static constexpr int expand(int i) { return gates(i) + GATES * C; }   // (H, C)
        static constexpr int project(int i) { return expand(i) + H * C; }     // (C, U)
        static constexpr int heads = BLOCKS * block_size;                     // (HEADS, C)
        static constexpr int patterns = heads + HEADS * C;                    // (C, WIDE)
        static constexpr int cast = patterns + (PATTERNED ? C * WIDE : 0);
        // the others
        static constexpr int filter(int i) { return cast + i * (C * TAPS + 2 * U * 2 * MIXED); }  // (C, TAPS)
        // (2 U, 2 MIXED): what a block's pooled channels add to its U, and what they scale them by
        static constexpr int film(int i) { return filter(i) + C * TAPS; }
        static constexpr int stem = filter(BLOCKS);            // (C, 2 planes, 3, 3)
        static constexpr int parity = stem + C * 18;           // (C)
        static constexpr int orbits = parity + C;              // (ORBITS, C)
        static constexpr int pool_linear = orbits + ORBITS * C;     // (HEAD, POOLED)
        static constexpr int square = pool_linear + HEAD * POOLED;  // (HEAD), then the pass's offset
        static constexpr int pass_b = square + HEAD;
        static constexpr int pass_w = pass_b + 1;              // (POOLED)
        static constexpr int hidden_w = pass_w + POOLED;       // (HIDDEN, FEATURES)
        static constexpr int hidden_b = hidden_w + HIDDEN * FEATURES;
        static constexpr int margin_w = hidden_b + HIDDEN;     // (MARGINS, HIDDEN)
        static constexpr int margin_b = margin_w + MARGINS * HIDDEN;
        static constexpr int queries = margin_b + MARGINS;     // (QUERIES, HEAD), then a scale's logarithm for each
        // (2 HIDDEN, PHASES): what a phase adds to the hidden layer, and what it scales it by
        static constexpr int phase = queries + (ATTENTIVE ? QUERIES * (HEAD + 1) : 0);
        static constexpr int matrices = phase + (ATTENTIVE ? 2 * HIDDEN * PHASES : 0);  // (SLOTS, WIDE, WIDE)
        static constexpr int tables = matrices + (PATTERNED ? SLOTS * WIDE * WIDE : 0);  // (PATTERN_ROWS, WIDE)
        static constexpr int scales = tables + (PATTERNED ? PATTERN_ROWS * WIDE : 0), offsets = scales + Norms::size;
        static constexpr int size = offsets + Norms::size;
    };

    static std::vector<Param> params() {
        using W = Weights;
        using N = Norms;
        constexpr float HEAD_DECAY = 0.3f;  // of weights that no normalization follows
        std::vector<Param> all;
        // uniform within 1 / sqrt(inputs)
        auto linear = [&](const std::string& name, int offset, std::vector<int> shape, int inputs, float decay = 1) {
            all.push_back({name, offset, shape, 1 / sqrtf(inputs), 0, decay});
        };
        auto constant = [&](const std::string& name, int offset, std::vector<int> shape, float value = 0,
                            float decay = 0, bool frozen = false) {
            all.push_back({name, offset, shape, 0, value, decay, frozen});
        };
        auto block = [](int i) { return "b" + std::to_string(i); };
        for (int i = 0; i < BLOCKS; i++) {
            linear(block(i) + ".gates.w", W::gates(i), {GATES, C}, C);
            linear(block(i) + ".expand.w", W::expand(i), {H, C}, C);
            linear(block(i) + ".project.w", W::project(i), {C, U}, U);
        }
        const char* heads[] = {"policy", "pool", "value"};
        for (int h = 0; h < 3; h++) linear(heads[h] + std::string(".w"), W::heads + h * HEAD * C, {HEAD, C}, C);
        if (PATTERNED) linear("patterns.w", W::patterns, {C, WIDE}, WIDE);
        for (int i = 0; i < BLOCKS; i++) {
            linear(block(i) + ".rays.w", W::filter(i), {C, TAPS}, TAPS);
            linear(block(i) + ".pool_add.w", W::film(i), {U, 2 * MIXED}, 2 * MIXED, HEAD_DECAY);
            constant(block(i) + ".pool_scale.w", W::film(i) + U * 2 * MIXED, {U, 2 * MIXED}, 0, HEAD_DECAY);
        }
        linear("stem.w", W::stem, {C, 2, 3, 3}, 18);
        constant("parity", W::parity, {C});
        constant("orbits", W::orbits, {ORBITS, C});
        linear("pool_linear.w", W::pool_linear, {HEAD, POOLED}, POOLED, HEAD_DECAY);
        linear("square.w", W::square, {1, HEAD}, HEAD, HEAD_DECAY);
        linear("pass.b", W::pass_b, {1}, POOLED, 0);
        linear("pass.w", W::pass_w, {1, POOLED}, POOLED, HEAD_DECAY);
        linear("hidden.w", W::hidden_w, {HIDDEN, FEATURES}, FEATURES, HEAD_DECAY);
        linear("hidden.b", W::hidden_b, {HIDDEN}, FEATURES, 0);
        linear("margin.w", W::margin_w, {MARGINS, HIDDEN}, HIDDEN, HEAD_DECAY);
        linear("margin.b", W::margin_b, {MARGINS}, HIDDEN, 0);
        if (ATTENTIVE) {
            all.push_back({"queries", W::queries, {QUERIES, HEAD}, sqrtf(3), 0, 0});  // a variance of 1
            constant("query_scales", W::queries + QUERIES * HEAD, {QUERIES}, logf(4));
            constant("phase_add.w", W::phase, {HIDDEN, PHASES}, 0, HEAD_DECAY);
            constant("phase_scale.w", W::phase + HIDDEN * PHASES, {HIDDEN, PHASES}, 0, HEAD_DECAY);
        }
        if (PATTERNED) {
            const Patterns& p = HOST_PATTERNS;
            for (int f = 0; f < FAMILIES; f++)
                linear(std::string("patterns.") + p.NAMES[f] + ".w", W::matrices + p.slots[f] * WIDE * WIDE,
                       {p.SIZES[f] * WIDE, WIDE}, WIDE);
            // A fifth of the run's decay, so 0.1 of 0.5. In a study with 2 million positions the tables raised
            // the share where an engine's best move is the network's first by 1.59 points with it, 1.02 without
            for (int f = 0; f < FAMILIES; f++)
                all.push_back({std::string("patterns.") + p.NAMES[f] + ".table", W::tables + p.rows[f] * WIDE,
                               {p.rows[f + 1] - p.rows[f], WIDE}, 0.087f, 0, 0.2f});
        }

        for (const bool offsets : {false, true}) {
            auto norm = [&](const std::string& name, int at, int channels, float start, bool frozen = false) {
                constant(name + (offsets ? ".b" : ".a"), (offsets ? W::offsets : W::scales) + at, {channels}, start, 0,
                         offsets && frozen);
                if (!offsets) all.back().statistics = at;
            };
            const float one = offsets ? 0 : 1;
            norm("stem", N::added(0), C, one);
            for (int i = 0; i < BLOCKS; i++) {
                // gates start open: sigmoid(2) is 0.88
                norm(block(i) + ".gates", N::gates(i), GATES, offsets ? 2 : 1);
                // the next normalization cancels a filter's offset, unless its channel is pooled, and
                // the last block's: those stay 0. A block starts by adding nothing
                norm(block(i) + ".rays", N::filter(i), C - MIXED, one, true);
                norm(block(i) + ".rays.pooled", N::filter(i) + C - MIXED, MIXED, one);
                norm(block(i) + ".expand", N::expand(i), H, one);
                norm(block(i) + ".project", N::added(i + 1), C, 0, i == BLOCKS - 1);
            }
            norm("final", N::last, C, one);
            for (int h = 0; h < 3; h++) norm(heads[h], N::heads + h * HEAD, HEAD, one);
            norm("features", N::features, FEATURES, one);
            if (PATTERNED) norm("patterns", N::patterns, C, 0), norm("patterns.grid", N::grid, WIDE, one, true);
        }
        return all;
    }
};
}  // namespace othello
