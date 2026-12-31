// Policy & value target builders and GPU loss/gradient kernels for Othello offline distillation.
//
// Self-contained module (namespace othello::distill):
// - PositionRow / MoveStats view works identically on 1024-visit (visits, q) and 256-visit
//   (early_visits, early_q) slices from .games datasets.
// - Policy target modes: VISITS, KATAGO_PRUNED (matched to core/search_tree.h PUCT),
//   COMPLETED_Q / GUMBEL (Gumbel MuZero mixed-value completion), TEACHER_SOFTMAX.
// - Value target modes: OUTCOME, SEARCH_Q, FIXED_MIX, PHASE_DECAY (LINEAR / EXP, PROVEN -> 0).
// - Per-sample weights: UNIFORM, CLOSE_FOCUS (STEP / GAUSSIAN / SIGMOID) normalized to mean 1.
// - GPU loss & gradient kernels in real_t (exact float64 finite-difference verifiable):
//   masked PolicyLoss and 65-bin MarginLoss (TWO_HOT_CE, HL_GAUSS, EXPECTED_HUBER, HYBRID_CE_HUBER).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#if defined(__CUDACC__) || __has_include(<cuda_fp16.h>)
#include <cuda_fp16.h>
#define OTHELLO_DISTILL_HAS_FP16 1
#endif

#include "../../core/gpu.h"
#include "../../core/real.h"
#include "game.h"

namespace othello::distill {

static constexpr int ACTIONS = Othello::ACTIONS;  // 65 (0..63 squares + 64 pass)
static constexpr int PASS = Othello::PASS;        // 64
static constexpr int MARGINS = 65;                // even margins {-64, -62, ..., +64}
static constexpr int LOSS_THREADS = 256;

// Matches games/othello/dataset.py and games/othello/generate.cuh
enum Flag : uint8_t {
    FLAG_FULL = 1,
    FLAG_NOISY = 2,
    FLAG_PROVEN = 4,
    FLAG_AFTER_SOLVE = 8,
    FLAG_PERFECT = 16,
    FLAG_NEXT_PERFECT = 32,
};

// Matches core/search_tree.h PUCT constants
static constexpr double PUCT_C_INIT = 1.25;
static constexpr double PUCT_C_BASE = 19652.0;

// ---------------------------------------------------------------------------
// 1. Input row view (MoveStats / PositionRow) + .games slice packing helpers
// ---------------------------------------------------------------------------

struct MoveStats {
    uint8_t action = 0;       // 0..63 square, 64 = PASS
    uint32_t visits = 0;      // search visit count (visits or early_visits)
    float q = NAN;            // move Q-value in discs (q or early_q; NaN if visits == 0)
    float logit = 0.f;        // teacher raw policy logit (before prior_temperature)
    float noisy_prior = 0.f;  // root prior used in search (<= 0 falls back to clean softmax prior)
};

struct PositionRow {
    uint64_t legal = 0;            // bitmask of legal squares (0 => sole legal move is PASS = 64)
    uint8_t flags = 0;             // FLAG_FULL | FLAG_NOISY | FLAG_PROVEN | ...
    float margin = 0.f;            // exact game/solve outcome margin in [-64, 64]
    uint8_t moves_to_outcome = 0;  // plies until solve or game end (0 at solve point)
    float raw_value = 0.f;         // teacher network's own margin prediction
    float search_value = 0.f;      // search root margin (search_value or early_search_value)
    const MoveStats* moves = nullptr;
    int num_moves = 0;
};

namespace detail {

inline float to_float(float x) { return x; }
inline float to_float(double x) { return float(x); }
#ifdef OTHELLO_DISTILL_HAS_FP16
inline float to_float(__half x) { return __half2float(x); }
#endif

inline double sigmoid_d(double x) {
    const double e = std::exp(-std::fabs(x));
    return x >= 0.0 ? 1.0 / (1.0 + e) : e / (1.0 + e);
}

HD inline bool legal_bit(uint64_t legal, int a) {
    return a == PASS ? (legal == 0ULL) : (((legal >> a) & 1ULL) != 0ULL);
}

HD inline bool legal_byte_bit(const uint8_t legal[9], int a) {
    return ((legal[a >> 3] >> (a & 7)) & 1u) != 0u;
}

inline void softmax_to_probs(const double* scores, int n, double* out) {
    double most = scores[0];
    for (int i = 1; i < n; i++) most = std::max(most, scores[i]);
    double total = 0.0;
    for (int i = 0; i < n; i++) {
        out[i] = std::exp(scores[i] - most);
        total += out[i];
    }
    if (total > 0.0 && std::isfinite(total)) {
        const double inv = 1.0 / total;
        for (int i = 0; i < n; i++) out[i] *= inv;
    } else {
        const double u = 1.0 / double(n);
        for (int i = 0; i < n; i++) out[i] = u;
    }
}

inline void normalize_positive_with_temp(const double* weights, int n, double temperature, double* out) {
    double max_w = 0.0;
    for (int i = 0; i < n; i++)
        if (weights[i] > max_w) max_w = weights[i];
    if (!(max_w > 0.0)) {
        const double u = 1.0 / double(n);
        for (int i = 0; i < n; i++) out[i] = u;
        return;
    }
    if (temperature <= 1e-4) {
        int ties = 0;
        for (int i = 0; i < n; i++) ties += (weights[i] >= max_w * (1.0 - 1e-12));
        const double share = 1.0 / double(std::max(1, ties));
        for (int i = 0; i < n; i++) out[i] = (weights[i] >= max_w * (1.0 - 1e-12)) ? share : 0.0;
        return;
    }
    const double inv_t = 1.0 / temperature;
    double sum = 0.0;
    for (int i = 0; i < n; i++) {
        out[i] = weights[i] > 0.0 ? std::pow(weights[i] / max_w, inv_t) : 0.0;
        sum += out[i];
    }
    if (sum > 0.0 && std::isfinite(sum)) {
        const double inv = 1.0 / sum;
        for (int i = 0; i < n; i++) out[i] *= inv;
    } else {
        const double u = 1.0 / double(n);
        for (int i = 0; i < n; i++) out[i] = u;
    }
}

}  // namespace detail

// Extracts legal actions in ascending square order from `legal` bitmask.
// When `legal == 0`, writes a single action PASS (64). Returns count in [1, 64].
inline int legal_actions_from_mask(uint64_t legal, uint8_t* out_actions) {
    if (legal == 0ULL) {
        out_actions[0] = uint8_t(PASS);
        return 1;
    }
    int count = 0;
    for (uint64_t m = legal; m; m &= m - 1) out_actions[count++] = uint8_t(__builtin_ctzll(m));
    return count;
}

// Converts a 64-bit legal square bitmask into the 9-byte legal array used by Sample<Othello>.
HD inline void legal_mask_to_bytes(uint64_t legal, uint8_t out[9]) {
    for (int i = 0; i < 8; i++) out[i] = uint8_t((legal >> (8 * i)) & 0xFFu);
    out[8] = uint8_t(legal == 0ULL ? 1u : 0u);
}

// Packs parallel per-legal-move slices into `out_moves` (capacity >= 64).
// Works seamlessly with both full (visits, q) and early (early_visits, early_q) slices,
// and with any integer visit type (uint16_t/uint32_t/int) and float type (__half/float/double).
// - `actions` may be nullptr, in which case actions are derived from `legal`.
// - `q`, `logit`, `noisy_prior` may individually be nullptr (defaults: q=NAN, logit=0, noisy_prior=0).
template <class VisitT, class QFloatT, class LogitFloatT = QFloatT, class PriorFloatT = QFloatT>
inline int pack_move_stats(uint64_t legal, const uint8_t* actions, const VisitT* visits, const QFloatT* q,
                           const LogitFloatT* logit, const PriorFloatT* noisy_prior, MoveStats* out_moves,
                           int num_moves = -1) {
    uint8_t derived[64];
    if (!actions) {
        const int n = legal_actions_from_mask(legal, derived);
        if (num_moves < 0) num_moves = n;
        actions = derived;
    } else if (num_moves < 0) {
        num_moves = legal == 0ULL ? 1 : __builtin_popcountll(legal);
    }
    for (int i = 0; i < num_moves; i++) {
        MoveStats m{};
        m.action = actions[i];
        m.visits = visits ? uint32_t(visits[i]) : 0u;
        m.q = q ? detail::to_float(q[i]) : NAN;
        m.logit = logit ? detail::to_float(logit[i]) : 0.f;
        m.noisy_prior = noisy_prior ? detail::to_float(noisy_prior[i]) : 0.f;
        out_moves[i] = m;
    }
    return num_moves;
}

// Convenience stack-allocated owner of a position's MoveStats (at most 64 legal moves in Othello).
struct PositionBuffer {
    PositionRow row{};
    MoveStats storage[64]{};

    template <class VisitT, class QFloatT, class LogitFloatT = QFloatT, class PriorFloatT = QFloatT>
    const PositionRow& fill(uint64_t legal, uint8_t flags, float margin, uint8_t moves_to_outcome, float raw_value,
                            float search_value, const uint8_t* actions, const VisitT* visits, const QFloatT* q,
                            const LogitFloatT* logit, const PriorFloatT* noisy_prior = nullptr, int num_moves = -1) {
        row.legal = legal;
        row.flags = flags;
        row.margin = margin;
        row.moves_to_outcome = moves_to_outcome;
        row.raw_value = raw_value;
        row.search_value = search_value;
        row.num_moves = pack_move_stats(legal, actions, visits, q, logit, noisy_prior, storage, num_moves);
        row.moves = storage;
        return row;
    }
};

// ---------------------------------------------------------------------------
// 2. Policy target builders (PolicyTargetMode)
// ---------------------------------------------------------------------------

enum class PolicyTargetMode : uint8_t {
    VISITS = 0,
    KATAGO_PRUNED = 1,
    COMPLETED_Q = 2,
    GUMBEL = COMPLETED_Q,
    TEACHER_SOFTMAX = 3,
};

struct PolicyTargetConfig {
    PolicyTargetMode mode = PolicyTargetMode::VISITS;

    // VISITS (and optional post-pruning sharpening for KATAGO_PRUNED)
    float visit_temperature = 1.0f;

    // Search PUCT constants (matching core/search_tree.h + generate.cuh defaults)
    float value_scale = 6.0f;
    float prior_temperature = 1.5f;
    float c_init = float(PUCT_C_INIT);
    float c_base = float(PUCT_C_BASE);

    // KATAGO_PRUNED options
    float prune_min_visits = 1.0f;         // zero moves with <= this many visits whose Q < Q(a*)
    bool prune_using_clean_prior = false;  // false: use noisy_prior (when present); true: use clean softmax(logit / T_p)

    // COMPLETED_Q / GUMBEL options:
    //   logits_out = logit / prior_temperature + sigma * q_norm
    //   sigma = q_scale > 0 ? q_scale : (c_visit + max_v) * c_scale
    float c_visit = 50.0f;
    float c_scale = 0.01f;
    float q_scale = 0.0f;     // if > 0, overrides (c_visit + max_v) * c_scale directly
    bool q_use_tanh = true;   // true: tanh((q - v_mix) / value_scale); false: (q - v_mix) / value_scale

    // TEACHER_SOFTMAX temperature
    float teacher_temperature = 1.0f;
};

inline void build_policy_teacher_softmax(const PositionRow& row, float temperature, float out_policy[ACTIONS]) {
    std::memset(out_policy, 0, sizeof(float) * ACTIONS);
    if (row.num_moves <= 0 || !row.moves) {
        uint8_t acts[64];
        const int n = legal_actions_from_mask(row.legal, acts);
        const float u = 1.f / float(n);
        for (int i = 0; i < n; i++) out_policy[acts[i]] = u;
        return;
    }
    if (row.num_moves == 1) {
        out_policy[row.moves[0].action] = 1.f;
        return;
    }
    const int n = row.num_moves;
    double scores[64], probs[64];
    if (temperature <= 1e-4f) {
        double max_l = double(row.moves[0].logit);
        for (int i = 1; i < n; i++) max_l = std::max(max_l, double(row.moves[i].logit));
        int ties = 0;
        for (int i = 0; i < n; i++) ties += (double(row.moves[i].logit) >= max_l - 1e-12);
        const float share = 1.f / float(std::max(1, ties));
        for (int i = 0; i < n; i++) out_policy[row.moves[i].action] = (double(row.moves[i].logit) >= max_l - 1e-12) ? share : 0.f;
        return;
    }
    const double inv_t = 1.0 / double(temperature);
    for (int i = 0; i < n; i++) scores[i] = double(row.moves[i].logit) * inv_t;
    detail::softmax_to_probs(scores, n, probs);
    for (int i = 0; i < n; i++) out_policy[row.moves[i].action] = float(probs[i]);
}

inline void build_policy_visits(const PositionRow& row, float visit_temperature, float fallback_temperature,
                                float out_policy[ACTIONS]) {
    std::memset(out_policy, 0, sizeof(float) * ACTIONS);
    if (row.num_moves <= 0 || !row.moves) {
        build_policy_teacher_softmax(row, fallback_temperature, out_policy);
        return;
    }
    if (row.num_moves == 1) {
        out_policy[row.moves[0].action] = 1.f;
        return;
    }
    const int n = row.num_moves;
    double w[64], probs[64];
    double sum_v = 0.0;
    for (int i = 0; i < n; i++) {
        w[i] = double(row.moves[i].visits);
        sum_v += w[i];
    }
    if (!(sum_v > 0.0)) {
        build_policy_teacher_softmax(row, fallback_temperature, out_policy);
        return;
    }
    detail::normalize_positive_with_temp(w, n, double(visit_temperature), probs);
    for (int i = 0; i < n; i++) out_policy[row.moves[i].action] = float(probs[i]);
}

inline void build_policy_katago_pruned(const PositionRow& row, const PolicyTargetConfig& cfg, float out_policy[ACTIONS]) {
    std::memset(out_policy, 0, sizeof(float) * ACTIONS);
    if (row.num_moves <= 1 || !row.moves) {
        build_policy_visits(row, cfg.visit_temperature, cfg.prior_temperature, out_policy);
        return;
    }
    const int n = row.num_moves;

    // Build prior vector: use noisy_prior if present and requested, else clean softmax(logit / prior_temperature)
    double priors[64];
    double noisy_sum = 0.0;
    if (!cfg.prune_using_clean_prior) {
        for (int i = 0; i < n; i++) {
            const double p = (std::isfinite(row.moves[i].noisy_prior) && row.moves[i].noisy_prior > 0.f)
                                 ? double(row.moves[i].noisy_prior)
                                 : 0.0;
            priors[i] = p;
            noisy_sum += p;
        }
    }
    if (noisy_sum > 0.0) {
        const double inv = 1.0 / noisy_sum;
        for (int i = 0; i < n; i++) priors[i] *= inv;
    } else {
        double scores[64];
        const double inv_t = 1.0 / std::max(1e-4, double(cfg.prior_temperature));
        for (int i = 0; i < n; i++) scores[i] = double(row.moves[i].logit) * inv_t;
        detail::softmax_to_probs(scores, n, priors);
    }

    // Find max-visited move a* (tie-break: higher finite Q, then higher prior)
    int best = -1;
    double sum_visits = 0.0;
    double weighted_q = 0.0;
    for (int i = 0; i < n; i++) {
        const uint32_t v = row.moves[i].visits;
        sum_visits += double(v);
        if (v > 0 && std::isfinite(row.moves[i].q)) weighted_q += double(v) * double(row.moves[i].q);
        if (v == 0) continue;
        if (best < 0 || v > row.moves[best].visits) {
            best = i;
        } else if (v == row.moves[best].visits) {
            const bool fin_i = std::isfinite(row.moves[i].q);
            const bool fin_b = std::isfinite(row.moves[best].q);
            if (fin_i && (!fin_b || row.moves[i].q > row.moves[best].q)) {
                best = i;
            } else if (fin_i == fin_b && (!fin_i || row.moves[i].q == row.moves[best].q) && priors[i] > priors[best]) {
                best = i;
            }
        }
    }
    if (best < 0 || !(sum_visits > 0.0) || !std::isfinite(row.moves[best].q)) {
        build_policy_visits(row, cfg.visit_temperature, cfg.prior_temperature, out_policy);
        return;
    }

    // Exact PUCT parameters from core/search_tree.h:
    //   N_root = 1 + sum_visits
    //   explore = (C_INIT + log((N_root + C_BASE + 1) / C_BASE)) * sqrt(N_root)
    //   worth(q) = sigmoid(2 * (q - v_root) / value_scale) = 0.5 * (1 + tanh((q - v_root) / value_scale))
    //   score(a, n) = worth(q_a) + explore * P_a / (n + 1)
    const double n_root = 1.0 + sum_visits;
    const double c_base = std::max(1.0, double(cfg.c_base));
    const double explore = (double(cfg.c_init) + std::log((n_root + c_base + 1.0) / c_base)) * std::sqrt(n_root);
    const double v_root = std::isfinite(row.search_value)
                              ? double(row.search_value)
                              : ((std::isfinite(row.raw_value) ? double(row.raw_value) : 0.0) + weighted_q) / n_root;

    auto worth = [&](double q_val) -> double {
        if (cfg.value_scale > 0.f) return detail::sigmoid_d(2.0 * (q_val - v_root) / double(cfg.value_scale));
        return 0.5 * (q_val + 1.0);
    };

    const double q_best = double(row.moves[best].q);
    const double n_best = double(row.moves[best].visits);
    const double u_best = worth(q_best) + explore * priors[best] / (n_best + 1.0);

    double pruned[64];
    double sum_pruned = 0.0;
    for (int i = 0; i < n; i++) {
        if (i == best) {
            pruned[i] = n_best;
        } else if (row.moves[i].visits == 0 || !std::isfinite(row.moves[i].q)) {
            pruned[i] = 0.0;
        } else {
            const double q_i = double(row.moves[i].q);
            const double v_i = double(row.moves[i].visits);
            const double gap = u_best - worth(q_i);
            double keep = v_i;
            if (gap > 1e-12) {
                // Minimum visits needed so that worth(q_i) + explore * P_i / (keep + 1) <= u_best
                const double n_needed = explore * priors[i] / gap - 1.0;
                keep = std::min(v_i, std::max(0.0, n_needed));
            }
            // Zero out moves with only <= prune_min_visits (e.g., 1 forced/noisy visit) whose Q is worse than a*
            if (keep <= double(cfg.prune_min_visits) && q_i < q_best) keep = 0.0;
            pruned[i] = keep;
        }
        sum_pruned += pruned[i];
    }

    if (!(sum_pruned > 0.0) || !std::isfinite(sum_pruned)) {
        build_policy_visits(row, cfg.visit_temperature, cfg.prior_temperature, out_policy);
        return;
    }

    double probs[64];
    detail::normalize_positive_with_temp(pruned, n, double(cfg.visit_temperature), probs);
    for (int i = 0; i < n; i++) out_policy[row.moves[i].action] = float(probs[i]);
}

inline void build_policy_completed_q(const PositionRow& row, const PolicyTargetConfig& cfg, float out_policy[ACTIONS]) {
    std::memset(out_policy, 0, sizeof(float) * ACTIONS);
    if (row.num_moves <= 0 || !row.moves) {
        build_policy_teacher_softmax(row, cfg.prior_temperature, out_policy);
        return;
    }
    if (row.num_moves == 1) {
        out_policy[row.moves[0].action] = 1.f;
        return;
    }
    const int n = row.num_moves;
    const double inv_tp = 1.0 / std::max(1e-4, double(cfg.prior_temperature));

    // Clean prior pi = softmax(logit / T_p)
    double scaled_logits[64], pi[64];
    for (int i = 0; i < n; i++) scaled_logits[i] = double(row.moves[i].logit) * inv_tp;
    detail::softmax_to_probs(scaled_logits, n, pi);

    // Gumbel MuZero mixed value (qtransform_completed_by_mix_value):
    //   v_mix = (raw_value + sum_visits * sum_{visited}(pi_a * q_a) / sum_{visited}(pi_a)) / (1 + sum_visits)
    double sum_visits = 0.0;
    uint32_t max_visits = 0;
    double visited_pi_sum = 0.0;
    double visited_pi_q = 0.0;
    for (int i = 0; i < n; i++) {
        const uint32_t v = row.moves[i].visits;
        sum_visits += double(v);
        if (v > max_visits) max_visits = v;
        if (v > 0 && std::isfinite(row.moves[i].q)) {
            visited_pi_sum += pi[i];
            visited_pi_q += pi[i] * double(row.moves[i].q);
        }
    }

    const double v_raw = std::isfinite(row.raw_value)
                             ? double(row.raw_value)
                             : (std::isfinite(row.search_value) ? double(row.search_value) : 0.0);
    double v_mix = v_raw;
    if (sum_visits > 0.0) {
        const double v_visited = (visited_pi_sum > 1e-12)
                                     ? (visited_pi_q / visited_pi_sum)
                                     : (std::isfinite(row.search_value) ? double(row.search_value) : v_raw);
        v_mix = (v_raw + sum_visits * v_visited) / (1.0 + sum_visits);
    }

    const double sigma = (cfg.q_scale > 0.f) ? double(cfg.q_scale)
                                             : (double(cfg.c_visit) + double(max_visits)) * double(cfg.c_scale);
    const double vs = std::max(1e-6, double(cfg.value_scale));

    double improved_logits[64], probs[64];
    for (int i = 0; i < n; i++) {
        const bool visited = (row.moves[i].visits > 0) && std::isfinite(row.moves[i].q);
        const double q_comp = visited ? double(row.moves[i].q) : v_mix;
        const double delta = (q_comp - v_mix) / vs;
        const double q_norm = cfg.q_use_tanh ? std::tanh(delta) : delta;
        improved_logits[i] = scaled_logits[i] + sigma * q_norm;
    }
    detail::softmax_to_probs(improved_logits, n, probs);
    for (int i = 0; i < n; i++) out_policy[row.moves[i].action] = float(probs[i]);
}

inline void build_policy_target(const PositionRow& row, const PolicyTargetConfig& cfg, float out_policy[ACTIONS]) {
    switch (cfg.mode) {
        case PolicyTargetMode::VISITS:
            build_policy_visits(row, cfg.visit_temperature, cfg.prior_temperature, out_policy);
            return;
        case PolicyTargetMode::KATAGO_PRUNED:
            build_policy_katago_pruned(row, cfg, out_policy);
            return;
        case PolicyTargetMode::COMPLETED_Q:
            build_policy_completed_q(row, cfg, out_policy);
            return;
        case PolicyTargetMode::TEACHER_SOFTMAX:
            build_policy_teacher_softmax(row, cfg.teacher_temperature, out_policy);
            return;
    }
    build_policy_visits(row, cfg.visit_temperature, cfg.prior_temperature, out_policy);
}

// ---------------------------------------------------------------------------
// 3. Value / margin target builders (ValueTargetMode)
// ---------------------------------------------------------------------------

enum class ValueTargetMode : uint8_t {
    OUTCOME = 0,
    SEARCH_Q = 1,
    FIXED_MIX = 2,
    PHASE_DECAY = 3,
};

enum class PhaseDecaySchedule : uint8_t {
    LINEAR = 0,  // f(d) = min(1, d_eff / horizon)
    EXP = 1,     // f(d) = 1 - exp(-d_eff / horizon)
};

struct ValueTargetConfig {
    ValueTargetMode mode = ValueTargetMode::OUTCOME;
    float alpha = 0.0f;           // FIXED_MIX search_value weight in [0, 1]
    float alpha_max = 0.5f;       // PHASE_DECAY maximum search_value weight in [0, 1]
    PhaseDecaySchedule decay = PhaseDecaySchedule::LINEAR;
    float horizon = 30.0f;        // PHASE_DECAY horizon in plies (> 0)
    int max_horizon = 50;         // PHASE_DECAY cap on moves_to_outcome (<= 0 disables cap)
    bool respect_proven = true;   // PROVEN flag forces alpha = 0 in FIXED_MIX & PHASE_DECAY
    float margin_clamp = 64.0f;   // clamp returned target to [-margin_clamp, +margin_clamp] (<= 0 uses 64)
    float lopsided_fade_lo = 0.f; // optional: if hi > lo > 0, fade alpha linearly to 0 as |search_value| goes lo -> hi
    float lopsided_fade_hi = 0.f;
};

inline float compute_value_alpha(const PositionRow& row, const ValueTargetConfig& cfg) {
    switch (cfg.mode) {
        case ValueTargetMode::OUTCOME:
            return 0.f;
        case ValueTargetMode::SEARCH_Q:
            return 1.f;
        case ValueTargetMode::FIXED_MIX: {
            if (cfg.respect_proven && (row.flags & FLAG_PROVEN)) return 0.f;
            double a = std::clamp(double(cfg.alpha), 0.0, 1.0);
            if (cfg.lopsided_fade_hi > cfg.lopsided_fade_lo && cfg.lopsided_fade_hi > 0.f) {
                const double av = std::fabs(double(row.search_value));
                const double fade = std::clamp((double(cfg.lopsided_fade_hi) - av) /
                                                   double(cfg.lopsided_fade_hi - cfg.lopsided_fade_lo),
                                               0.0, 1.0);
                a *= fade;
            }
            return float(a);
        }
        case ValueTargetMode::PHASE_DECAY: {
            if (cfg.respect_proven && (row.flags & FLAG_PROVEN)) return 0.f;
            if (row.moves_to_outcome == 0) return 0.f;
            double d = double(row.moves_to_outcome);
            if (cfg.max_horizon > 0) d = std::min(d, double(cfg.max_horizon));
            const double h = std::max(1e-6, double(cfg.horizon));
            const double f = (cfg.decay == PhaseDecaySchedule::LINEAR) ? std::min(1.0, d / h) : (1.0 - std::exp(-d / h));
            double a = std::clamp(double(cfg.alpha_max), 0.0, 1.0) * f;
            if (cfg.lopsided_fade_hi > cfg.lopsided_fade_lo && cfg.lopsided_fade_hi > 0.f) {
                const double av = std::fabs(double(row.search_value));
                const double fade = std::clamp((double(cfg.lopsided_fade_hi) - av) /
                                                   double(cfg.lopsided_fade_hi - cfg.lopsided_fade_lo),
                                               0.0, 1.0);
                a *= fade;
            }
            return float(a);
        }
    }
    return 0.f;
}

inline float build_value_target(const PositionRow& row, const ValueTargetConfig& cfg) {
    const double a = double(compute_value_alpha(row, cfg));
    const double outcome = double(row.margin);
    const double search = std::isfinite(row.search_value) ? double(row.search_value) : outcome;
    const double raw = (a <= 0.0) ? outcome : (a >= 1.0) ? search : ((1.0 - a) * outcome + a * search);
    const double lim = (cfg.margin_clamp > 0.f) ? std::min(64.0, double(cfg.margin_clamp)) : 64.0;
    return float(std::clamp(raw, -lim, lim));
}

// ---------------------------------------------------------------------------
// 4. Per-sample loss weighting (SampleWeightMode)
// ---------------------------------------------------------------------------

enum class SampleWeightMode : uint8_t {
    UNIFORM = 0,
    CLOSE_FOCUS = 1,
};

enum class CloseFocusShape : uint8_t {
    STEP = 0,      // |margin| <= close_thresh ? w_close : w_far
    GAUSSIAN = 1,  // w_min + (1 - w_min) * exp(-0.5 * (margin / sigma)^2)
    SIGMOID = 2,   // w_min + (1 - w_min) * sigmoid((close_thresh - |margin|) / sigma)
};

struct SampleWeightConfig {
    SampleWeightMode mode = SampleWeightMode::UNIFORM;
    CloseFocusShape shape = CloseFocusShape::GAUSSIAN;
    float close_thresh = 10.0f;     // discs (used by STEP and SIGMOID)
    float w_close = 2.0f;           // STEP weight when |margin| <= close_thresh
    float w_far = 1.0f;             // STEP weight when |margin| > close_thresh
    float w_min = 0.25f;            // GAUSSIAN / SIGMOID floor in [0, 1]
    float sigma = 10.0f;            // GAUSSIAN std / SIGMOID width (> 0)
    bool use_search_value = false;  // false: use |margin|; true: use |search_value|
};

inline float raw_sample_weight(float margin_value, const SampleWeightConfig& cfg) {
    if (cfg.mode == SampleWeightMode::UNIFORM) return 1.0f;
    const double am = std::fabs(double(margin_value));
    switch (cfg.shape) {
        case CloseFocusShape::STEP:
            return am <= double(cfg.close_thresh) ? std::max(0.f, cfg.w_close) : std::max(0.f, cfg.w_far);
        case CloseFocusShape::GAUSSIAN: {
            const double s = std::max(1e-6, double(cfg.sigma));
            const double wmin = std::clamp(double(cfg.w_min), 0.0, 1.0);
            const double z = am / s;
            return float(wmin + (1.0 - wmin) * std::exp(-0.5 * z * z));
        }
        case CloseFocusShape::SIGMOID: {
            const double s = std::max(1e-6, double(cfg.sigma));
            const double wmin = std::clamp(double(cfg.w_min), 0.0, 1.0);
            const double x = (double(cfg.close_thresh) - am) / s;
            return float(wmin + (1.0 - wmin) * detail::sigmoid_d(x));
        }
    }
    return 1.0f;
}

inline float raw_sample_weight(const PositionRow& row, const SampleWeightConfig& cfg) {
    const float m = (cfg.use_search_value && std::isfinite(row.search_value)) ? row.search_value : row.margin;
    return raw_sample_weight(m, cfg);
}

// Normalizes `weights[0..count-1]` in place so their arithmetic mean is 1.0.
inline void normalize_sample_weights(float* weights, size_t count) {
    if (count == 0) return;
    double sum = 0.0;
    for (size_t i = 0; i < count; i++) sum += double(weights[i]);
    if (sum > 0.0 && std::isfinite(sum)) {
        const double scale = double(count) / sum;
        for (size_t i = 0; i < count; i++) weights[i] = float(double(weights[i]) * scale);
    } else {
        for (size_t i = 0; i < count; i++) weights[i] = 1.0f;
    }
}

inline void build_sample_weights(const PositionRow* rows, size_t count, const SampleWeightConfig& cfg,
                                 float* out_weights, bool normalize = true) {
    for (size_t i = 0; i < count; i++) out_weights[i] = raw_sample_weight(rows[i], cfg);
    if (normalize) normalize_sample_weights(out_weights, count);
}

// ---------------------------------------------------------------------------
// 5. GPU loss & gradient functions and kernels (exact real_t math)
// ---------------------------------------------------------------------------

enum class MarginLossMode : uint8_t {
    TWO_HOT_CE = 0,
    HL_GAUSS = 1,
    EXPECTED_HUBER = 2,
    HYBRID_CE_HUBER = 3,
};

struct MarginLossConfig {
    MarginLossMode mode = MarginLossMode::TWO_HOT_CE;
    float hl_sigma = 2.0f;            // HL-Gauss std in discs (typical: 1.5 - 3.0)
    float huber_delta = 4.0f;         // Huber / smooth-L1 delta in discs
    float hybrid_ce_weight = 1.0f;    // weight of CE component in HYBRID_CE_HUBER
    float hybrid_huber_weight = 0.1f; // weight of EXPECTED_HUBER component in HYBRID_CE_HUBER
    bool hybrid_use_hl_gauss = false; // false: TWO_HOT_CE + Huber; true: HL_GAUSS + Huber
};

// Ready-to-upload per-sample target struct for GPU distillation kernels.
struct DistillTarget {
    uint64_t legal;           // legal square bitmask (0 => PASS = 64 is the sole legal move)
    float policy[ACTIONS];    // target policy distribution over 65 actions
    float margin_target;      // continuous margin target in [-64, 64]
    float outcome_margin;     // exact game/solve margin for MAE diagnostics
    float sample_weight;      // per-sample weight (normalized to mean 1.0)
    float policy_weight;      // per-sample policy loss multiplier
    float margin_weight;      // per-sample margin loss multiplier
};

// Apply one of Othello's 8 dihedral symmetries to a DistillTarget.
HD inline void turn_target(const DistillTarget& from, DistillTarget& to, int symmetry) {
    to.legal = Othello::turn(Othello::Input{from.legal, 0ULL}, symmetry).me;
    to.margin_target = from.margin_target;
    to.outcome_margin = from.outcome_margin;
    to.sample_weight = from.sample_weight;
    to.policy_weight = from.policy_weight;
    to.margin_weight = from.margin_weight;
    for (int a = 0; a < ACTIONS; a++) to.policy[Othello::turn_action(a, symmetry)] = from.policy[a];
}

// Host builder for a single DistillTarget (sample_weight is unnormalized until normalize_distill_weights).
inline DistillTarget build_distill_target(const PositionRow& row, const PolicyTargetConfig& pcfg,
                                          const ValueTargetConfig& vcfg, const SampleWeightConfig& wcfg = {},
                                          float policy_weight = 1.0f, float margin_weight = 1.0f) {
    DistillTarget t{};
    t.legal = row.legal;
    build_policy_target(row, pcfg, t.policy);
    t.margin_target = build_value_target(row, vcfg);
    t.outcome_margin = row.margin;
    t.sample_weight = raw_sample_weight(row, wcfg);
    t.policy_weight = policy_weight;
    t.margin_weight = margin_weight;
    return t;
}

inline void normalize_distill_weights(DistillTarget* targets, size_t count) {
    if (count == 0) return;
    double sum = 0.0;
    for (size_t i = 0; i < count; i++) sum += double(targets[i].sample_weight);
    if (sum > 0.0 && std::isfinite(sum)) {
        const double scale = double(count) / sum;
        for (size_t i = 0; i < count; i++) targets[i].sample_weight = float(double(targets[i].sample_weight) * scale);
    } else {
        for (size_t i = 0; i < count; i++) targets[i].sample_weight = 1.0f;
    }
}

inline std::vector<DistillTarget> build_distill_targets(const PositionRow* rows, size_t count,
                                                        const PolicyTargetConfig& pcfg, const ValueTargetConfig& vcfg,
                                                        const SampleWeightConfig& wcfg = {}, bool normalize = true) {
    std::vector<DistillTarget> out(count);
    for (size_t i = 0; i < count; i++) out[i] = build_distill_target(rows[i], pcfg, vcfg, wcfg);
    if (normalize) normalize_distill_weights(out.data(), out.size());
    return out;
}

// Expected margin E[m] = sum_k softmax(logits)_k * (2k - 64), matching Margin::value.
HD inline real_t expected_margin(const real_t* logits) {
    real_t most = logits[0];
    for (int k = 1; k < MARGINS; k++) most = fmax(most, logits[k]);
    real_t total = real_t(0), sum = real_t(0);
    for (int k = 0; k < MARGINS; k++) {
        const real_t p = exp(logits[k] - most);
        total += p;
        sum += p * real_t(2 * k - 64);
    }
    return sum / total;
}

// Two-hot linear interpolation probabilities on the 65 even bins {-64, -62, ..., +64}.
HD inline void two_hot_probs(real_t target_margin, real_t out_probs[MARGINS]) {
    for (int k = 0; k < MARGINS; k++) out_probs[k] = real_t(0);
    const real_t y = fmin(fmax(target_margin, real_t(-64)), real_t(64));
    const real_t pos = (y + real_t(64)) * real_t(0.5);
    int lo = int(pos);
    if (lo < 0) lo = 0;
    if (lo >= MARGINS - 1) lo = MARGINS - 2;
    const real_t frac = pos - real_t(lo);
    out_probs[lo] = real_t(1) - frac;
    out_probs[lo + 1] = frac;
}

// HL-Gauss truncated Gaussian CDF projection onto the 65 bins [2k - 65, 2k - 63] covering [-65, +65].
HD inline void hl_gauss_probs(real_t target_margin, real_t sigma, real_t out_probs[MARGINS]) {
    const real_t mu = fmin(fmax(target_margin, real_t(-64)), real_t(64));
    if (!(sigma > real_t(0))) {
        two_hot_probs(mu, out_probs);
        return;
    }
    // 1 / (sigma * sqrt(2))
    const real_t inv_s = real_t(0.70710678118654752440) / sigma;
    real_t sum = real_t(0);
    for (int k = 0; k < MARGINS; k++) {
        const real_t t0 = (real_t(2 * k - 65) - mu) * inv_s;
        const real_t t1 = (real_t(2 * k - 63) - mu) * inv_s;
        real_t r;
        if (t0 >= real_t(0)) r = real_t(0.5) * (erfc(t0) - erfc(t1));
        else if (t1 <= real_t(0)) r = real_t(0.5) * (erfc(-t1) - erfc(-t0));
        else r = real_t(0.5) * (erf(t1) - erf(t0));
        r = fmax(r, real_t(0));
        out_probs[k] = r;
        sum += r;
    }
    if (sum > real_t(0)) {
        const real_t inv = real_t(1) / sum;
        for (int k = 0; k < MARGINS; k++) out_probs[k] *= inv;
    } else {
        two_hot_probs(mu, out_probs);
    }
}

// Weighted masked policy cross-entropy over legal moves (64-bit legal mask: 0 => PASS).
// Exact gradient in real_t: w * (p_a * sum(q) - q_a) on legal moves, 0 on illegal moves.
HD inline real_t policy_loss(const real_t* logits, const float* target_policy, uint64_t legal, real_t weight,
                             real_t* grad) {
    real_t most = real_t(-INFINITY);
    for (int a = 0; a < ACTIONS; a++)
        if (detail::legal_bit(legal, a)) most = fmax(most, logits[a]);
    real_t total = real_t(0), sum_q = real_t(0);
    for (int a = 0; a < ACTIONS; a++) {
        if (!detail::legal_bit(legal, a)) continue;
        total += exp(logits[a] - most);
        sum_q += real_t(target_policy[a]);
    }
    const real_t log_total = log(total);
    real_t loss = real_t(0);
    for (int a = 0; a < ACTIONS; a++) {
        if (!detail::legal_bit(legal, a)) {
            if (grad) grad[a] = real_t(0);
            continue;
        }
        const real_t q = real_t(target_policy[a]);
        loss -= q * (logits[a] - most - log_total);
        if (grad) grad[a] = weight * (exp(logits[a] - most) / total * sum_q - q);
    }
    return weight * loss;
}

// Overload accepting the 9-byte legal array from Sample<Othello> / OfflineSample.
HD inline real_t policy_loss(const real_t* logits, const float* target_policy, const uint8_t legal[9], real_t weight,
                             real_t* grad) {
    uint64_t mask = 0ULL;
    for (int i = 0; i < 8; i++) mask |= uint64_t(legal[i]) << (8 * i);
    return policy_loss(logits, target_policy, mask, weight, grad);
}

// 65-bin margin loss & exact gradient in real_t supporting TWO_HOT_CE, HL_GAUSS,
// EXPECTED_HUBER, and HYBRID_CE_HUBER.
HD inline real_t margin_loss(const real_t* logits, real_t target_margin, const MarginLossConfig& cfg, real_t weight,
                             real_t* grad) {
    real_t most = logits[0];
    for (int k = 1; k < MARGINS; k++) most = fmax(most, logits[k]);
    real_t p[MARGINS];
    real_t total = real_t(0);
    for (int k = 0; k < MARGINS; k++) {
        p[k] = exp(logits[k] - most);
        total += p[k];
    }
    const real_t inv_total = real_t(1) / total;
    const real_t log_total = log(total);
    for (int k = 0; k < MARGINS; k++) p[k] *= inv_total;

    const real_t y = fmin(fmax(target_margin, real_t(-64)), real_t(64));

    const bool need_ce = (cfg.mode == MarginLossMode::TWO_HOT_CE) || (cfg.mode == MarginLossMode::HL_GAUSS) ||
                         (cfg.mode == MarginLossMode::HYBRID_CE_HUBER);
    const bool use_hl = (cfg.mode == MarginLossMode::HL_GAUSS) ||
                        (cfg.mode == MarginLossMode::HYBRID_CE_HUBER && cfg.hybrid_use_hl_gauss);
    const bool need_huber =
        (cfg.mode == MarginLossMode::EXPECTED_HUBER) || (cfg.mode == MarginLossMode::HYBRID_CE_HUBER);

    real_t ce_loss = real_t(0);
    real_t q[MARGINS];
    real_t sum_q = real_t(0);
    if (need_ce) {
        if (use_hl) hl_gauss_probs(y, real_t(cfg.hl_sigma), q);
        else two_hot_probs(y, q);
        for (int k = 0; k < MARGINS; k++) {
            sum_q += q[k];
            ce_loss -= q[k] * (logits[k] - most - log_total);
        }
    }

    real_t huber_loss = real_t(0);
    real_t ev = real_t(0);
    real_t dL_dev = real_t(0);
    if (need_huber) {
        for (int k = 0; k < MARGINS; k++) ev += p[k] * real_t(2 * k - 64);
        const real_t diff = ev - y;
        const real_t adiff = fabs(diff);
        const real_t delta = fmax(real_t(cfg.huber_delta), real_t(1e-12));
        if (adiff <= delta) {
            huber_loss = real_t(0.5) * diff * diff;
            dL_dev = diff;
        } else {
            huber_loss = delta * (adiff - real_t(0.5) * delta);
            dL_dev = diff > real_t(0) ? delta : -delta;
        }
    }

    const real_t ce_w = (cfg.mode == MarginLossMode::HYBRID_CE_HUBER) ? real_t(cfg.hybrid_ce_weight)
                                                                      : (need_ce ? real_t(1) : real_t(0));
    const real_t huber_w = (cfg.mode == MarginLossMode::HYBRID_CE_HUBER) ? real_t(cfg.hybrid_huber_weight)
                                                                         : (need_huber ? real_t(1) : real_t(0));

    if (grad) {
        for (int k = 0; k < MARGINS; k++) {
            real_t g = real_t(0);
            if (need_ce) g += ce_w * (p[k] * sum_q - q[k]);
            if (need_huber) g += huber_w * dL_dev * p[k] * (real_t(2 * k - 64) - ev);
            grad[k] = weight * g;
        }
    }
    return weight * (ce_w * ce_loss + huber_w * huber_loss);
}

#ifdef __CUDACC__

// Batched policy loss kernel: stores unweighted-by-batch-size per-sample loss in `losses[n]`
// and scales `policy_grad` by `policy_scale / count` (matching core/heads.cuh convention).
static __global__ void k_policy_loss(const DistillTarget* targets, int count, const real_t* policy_logits,
                                     real_t policy_scale, real_t* policy_grad, real_t* losses) {
    const int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= count) return;
    const DistillTarget& t = targets[n];
    const real_t* po = policy_logits + size_t(n) * ACTIONS;
    real_t* pg = policy_grad ? policy_grad + size_t(n) * ACTIONS : nullptr;
    const real_t w = real_t(t.sample_weight) * real_t(t.policy_weight);
    const real_t l = policy_loss(po, t.policy, t.legal, w, pg);
    if (pg) {
        const real_t scale = policy_scale / real_t(count);
        for (int a = 0; a < ACTIONS; a++) pg[a] *= scale;
    }
    if (losses) losses[n] = l;
}

// Batched margin loss kernel: stores per-sample loss in `losses[n]`, MAE vs outcome_margin in `margin_err[n]`,
// and scales `margin_grad` by `margin_scale / count`.
static __global__ void k_margin_loss(const DistillTarget* targets, int count, const real_t* margin_logits,
                                     MarginLossConfig cfg, real_t margin_scale, real_t* margin_grad, real_t* losses,
                                     real_t* margin_err = nullptr) {
    const int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= count) return;
    const DistillTarget& t = targets[n];
    const real_t* mo = margin_logits + size_t(n) * MARGINS;
    real_t* mg = margin_grad ? margin_grad + size_t(n) * MARGINS : nullptr;
    const real_t w = real_t(t.sample_weight) * real_t(t.margin_weight);
    const real_t l = margin_loss(mo, real_t(t.margin_target), cfg, w, mg);
    if (mg) {
        const real_t scale = margin_scale / real_t(count);
        for (int k = 0; k < MARGINS; k++) mg[k] *= scale;
    }
    if (losses) losses[n] = l;
    if (margin_err) margin_err[n] = fabs(expected_margin(mo) - real_t(t.outcome_margin));
}

// Combined policy + margin loss kernel for single-launch CUDA graph capture.
static __global__ void k_distill_losses(const DistillTarget* targets, int count, const real_t* policy_logits,
                                        const real_t* margin_logits, MarginLossConfig margin_cfg, real_t policy_scale,
                                        real_t margin_scale, real_t* policy_grad, real_t* margin_grad,
                                        real_t* policy_losses, real_t* margin_losses, real_t* margin_err = nullptr) {
    const int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= count) return;
    const DistillTarget& t = targets[n];
    const real_t* po = policy_logits + size_t(n) * ACTIONS;
    const real_t* mo = margin_logits + size_t(n) * MARGINS;
    real_t* pg = policy_grad ? policy_grad + size_t(n) * ACTIONS : nullptr;
    real_t* mg = margin_grad ? margin_grad + size_t(n) * MARGINS : nullptr;

    const real_t pw = real_t(t.sample_weight) * real_t(t.policy_weight);
    const real_t mw = real_t(t.sample_weight) * real_t(t.margin_weight);
    const real_t pl = policy_loss(po, t.policy, t.legal, pw, pg);
    const real_t ml = margin_loss(mo, real_t(t.margin_target), margin_cfg, mw, mg);

    const real_t inv_count = real_t(1) / real_t(count);
    if (pg) {
        const real_t s = policy_scale * inv_count;
        for (int a = 0; a < ACTIONS; a++) pg[a] *= s;
    }
    if (mg) {
        const real_t s = margin_scale * inv_count;
        for (int k = 0; k < MARGINS; k++) mg[k] *= s;
    }
    if (policy_losses) policy_losses[n] = pl;
    if (margin_losses) margin_losses[n] = ml;
    if (margin_err) margin_err[n] = fabs(expected_margin(mo) - real_t(t.outcome_margin));
}

#endif  // __CUDACC__

}  // namespace othello::distill
