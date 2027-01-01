// What Othello's ray networks of any size learn: the search's policy and the final disc margin.
#pragma once
#include "../../../core/heads.cuh"
#include "network.cuh"

// Cross-entropy with the final disc margin, which is even. Early in a game that depends on much that comes later, so
// its target can be moved towards what the search expected, by up to q_mix_alpha of the way: 1 - exp(-moves /
// q_mix_horizon) of that, with `moves` empty squares still to fill before self-play solves the game. A target between
// two margins is shared between them. It is the distillation's (ValueTargetMode::PHASE_DECAY, ../distill_targets.cuh)
struct Margin {
    static constexpr const char* NAME = "margin";
    static constexpr int OUTPUTS = othello::MARGINS;
    struct Options {
        float q_mix_alpha = 0, q_mix_horizon = 20;
        int solve_empties = 0;  // the endgame's
        bool operator==(const Options&) const = default;
        std::vector<Setting> list() {
            return {{"margin_q_mix_alpha", &q_mix_alpha, 0, 1, true}, {"margin_q_mix_horizon", &q_mix_horizon, 1, 1000, true}};
        }
        template <class E>
            requires requires(const E& endgame) { endgame.solve_empties; }
        void know(const E& endgame) { solve_empties = endgame.solve_empties; }
    };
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
    __device__ static real_t target(const Sample<Othello>& s, const Options& o) {
        constexpr int FARTHEST = 50;  // moves, as in the distillation
        const real_t outcome = s.labels[0];
        const int moves = 64 - __popcll(s.input.me | s.input.opp) - o.solve_empties;
        if (!(o.q_mix_alpha > 0) || moves <= 0 || !isfinite(s.search_value)) return outcome;
        const real_t alpha = real_t(o.q_mix_alpha) * (1 - exp(-min(moves, FARTHEST) / real_t(o.q_mix_horizon)));
        return fmin(fmax((1 - alpha) * outcome + alpha * s.search_value, real_t(-MOST)), real_t(MOST));
    }
    __device__ static real_t loss(const real_t* logits, const Sample<Othello>& s, real_t* grad) {
        return loss(logits, s, Options{}, grad);
    }
    // With a whole share for one margin, as without a mix, this is its cross-entropy to the bit
    __device__ static real_t loss(const real_t* logits, const Sample<Othello>& s, const Options& options, real_t* grad) {
        const real_t place = (target(s, options) + 64) / 2;
        const int below = min(int(place), OUTPUTS - 2);
        const real_t above = place - below;  // the share of the margin after it
        real_t most = logits[0], total = 0;
        for (int i = 1; i < OUTPUTS; i++) most = fmax(most, logits[i]);
        for (int i = 0; i < OUTPUTS; i++) total += exp(logits[i] - most);
        for (int i = 0; i < OUTPUTS; i++)
            grad[i] = exp(logits[i] - most) / total - (i == below ? 1 - above : i == below + 1 ? above : real_t(0));
        return log(total) - ((1 - above) * (logits[below] - most) + above * (logits[below + 1] - most));
    }
};

using Game = Othello;
using GameHeads = Heads<Policy<Othello>, Margin>;
