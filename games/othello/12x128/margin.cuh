// What Othello's ray networks of any size learn: the search's policy and the final disc margin.
#pragma once
#include "../../../core/heads.cuh"
#include "network.cuh"

// Cross-entropy of the final disc margin, which is even, with the game's; or for a share of it with the margin
// the search expected, as the two even ones around that
struct Margin {
    static constexpr const char* NAME = "margin";
    static constexpr int OUTPUTS = othello::MARGINS;
    // the margin expected, in discs
    HD static real_t value(const real_t* logits) {
        real_t most = logits[0], total = 0, sum = 0;
        for (int i = 1; i < OUTPUTS; i++) most = fmax(most, logits[i]);
        for (int i = 0; i < OUTPUTS; i++) {
            const real_t p = exp(logits[i] - most);
            total += p, sum += p * (2 * i - 64);
        }
        return sum / total;
    }
    static float outcome(const Othello::State& end, int player) { return Othello::margin(end, player); }
    static constexpr float MOST = 64;
    static constexpr float CLEAR_WIN = 6.5f;  // discs; what the JAX runs' metrics divide by
    static float as_result(float margin) { return std::tanh(margin / CLEAR_WIN); }
    __device__ static real_t error(const real_t* logits, const Sample<Othello>& s) {
        return fabs(value(logits) - s.labels[0]);
    }
    __device__ static real_t loss(const real_t* logits, const Sample<Othello>& s, real_t* grad, real_t share = 0) {
        const int margin = (int(s.labels[0]) + 64) / 2;
        const real_t searched = share ? fmin(fmax((real_t(s.search_value) + 64) / 2, real_t(0)), real_t(OUTPUTS - 1)) : 0;
        const int below = min(int(searched), OUTPUTS - 2);
        const real_t over = searched - below;
        real_t most = logits[0], total = 0;
        for (int i = 1; i < OUTPUTS; i++) most = fmax(most, logits[i]);
        for (int i = 0; i < OUTPUTS; i++) total += exp(logits[i] - most);
        for (int i = 0; i < OUTPUTS; i++) grad[i] = exp(logits[i] - most) / total - (i == margin) * (1 - share);
        if (!share) return log(total) - (logits[margin] - most);
        grad[below] -= share * (1 - over), grad[below + 1] -= share * over;
        return log(total) - (1 - share) * (logits[margin] - most) -
               share * ((1 - over) * (logits[below] - most) + over * (logits[below + 1] - most));
    }
};

using Game = Othello;
using GameHeads = Heads<Policy<Othello>, Margin>;
