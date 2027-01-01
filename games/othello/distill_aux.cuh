// Track 2: Zero-inference-cost train-only auxiliary heads for Othello distillation.
//
// All 6 auxiliary heads attach to trunk spatial features (B, 64, CHANNELS), pooled board features
// (B, POOLED), and/or the main policy & margin logits (B, 65) during training only. Their parameters
// and AdamW optimizer state live completely inside AuxHeadBank — decoupled from the main network's
// `.weights` file so exporting inference weights drops them with strictly zero play-time CPU cost.
//
// Heads (each toggled via its weight in AuxConfig; weight == 0 skips the head with zero overhead):
//   1. Soft policy head (KataGo):          (B, 64, C) + pass(B, P) -> 65 logits vs visits^(1/T)
//   2. Opponent's-reply policy head:       (B, 64, C) + pass(B, P) -> 65 logits vs next_action
//   3. Optimistic policy head (KataGo/Lc0):(B, 64, C) + pass(B, P) -> 65 logits vs visits, surprise-weighted
//   4. Ownership head:                     (B, 64, C) -> (B, 64, 3) mine/theirs/empty (or 2-class occupied)
//   5. Short-term value head (KataGo):     (B, P) -> MLP -> (search_value, early_search_value)
//   6. Auxiliary WDL + Soft teacher KL:    (B, P) -> 3 logits (loss/draw/win) + temperature-scaled KL
//                                          directly on main policy (masked) & 65-bin margin logits
#pragma once
#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "../../core/files.h"
#include "../../core/gemm.h"
#include "../../core/gpu.h"
#include "../../core/network.h"
#include "../../core/random.h"
#include "../../core/real.h"
#include "game.h"

namespace othello::distill {

constexpr int AUX_MARGINS = 65;  // -64, -62, ..., +64
constexpr int AUX_ACTIONS = Othello::ACTIONS;
constexpr int AUX_PASS = Othello::PASS;
constexpr uint8_t AUX_NO_ACTION = 255;

enum class OptimisticMode : uint8_t {
    RELU = 0,     // clamp(max(0, z - threshold), 0, max_weight)
    SIGMOID = 1,  // sigmoid(z - threshold)
    STEP = 2,     // (z > threshold) ? 1 : 0
};

struct AuxConfig {
    // Per-head loss weights (0.0f = completely disabled, zero GPU work)
    float w_soft_policy = 0.0f;
    float w_opp_reply = 0.0f;
    float w_optimistic_policy = 0.0f;
    float w_ownership = 0.0f;
    float w_short_value = 0.0f;
    float w_short_value_early = 0.0f;
    float w_wdl = 0.0f;
    float w_teacher_policy_kl = 0.0f;
    float w_teacher_margin_kl = 0.0f;

    // Head 1 (soft policy) options
    float soft_policy_temp = 4.0f;        // T for visits^(1/T) target
    bool soft_policy_share_main = false;  // false = separate train-only head (KataGo); true = main policy logits

    // Head 3 (optimistic policy) surprise weighting options
    OptimisticMode optimistic_mode = OptimisticMode::RELU;
    float optimistic_scale = 8.0f;            // disc scale for z = (outcome - raw_value) / scale
    float optimistic_threshold = 0.0f;        // threshold subtracted from z
    float optimistic_max_weight = 4.0f;       // upper clamp for RELU mode
    bool optimistic_use_search_value = false; // false = use margin - raw_value; true = search_value - raw_value

    // Head 4 (ownership) options
    bool ownership_mask_empty = false;  // false = 3-class over 64 squares; true = 2-class on occupied squares only

    // Head 5 (short-term value) options
    float short_value_scale = 10.0f;       // divides target discs so loss is O(1)
    float short_value_huber_delta = 1.0f;  // Huber/smooth-L1 delta in scaled units
    bool short_value_use_mse = false;      // false = Huber (smooth-L1); true = 0.5 * (pred - target/scale)^2

    // Head 6 (soft teacher distillation) temperatures
    float teacher_policy_temp = 2.0f;
    float teacher_margin_temp = 2.0f;

    // AdamW hyperparameters for train-only auxiliary head parameters
    float weight_decay = 0.15f;
    float beta1 = 0.9f;
    float beta2 = 0.999f;
    float eps = 1e-8f;

    // Heads (detail::HeadBit) that are still warming up: they learn, by warmup_lr, but give no gradients upstream
    uint8_t warming = 0;
    float warmup_lr = 1e-3f;
};

// Per-sample auxiliary targets populated from `.games` rows.
struct AuxTargets {
    uint64_t legal = 0;         // bitmask of legal squares 0..63 (0 on pass)
    uint64_t next_legal = 0;    // legal squares at next ply (0 if pass or unavailable)
    uint64_t end_me = 0;        // final board discs belonging to player-to-move
    uint64_t end_opp = 0;       // final board discs belonging to opponent

    float soft_policy[AUX_ACTIONS] = {};            // pre-normalized visits^(1/T) over legal moves
    float visits_policy[AUX_ACTIONS] = {};          // standard normalized visits over legal moves
    float teacher_logits[AUX_ACTIONS] = {};         // teacher policy logits on legal moves
    float teacher_margin_logits[AUX_MARGINS] = {};  // teacher 65-bin margin logits

    float optimistic_weight = 0.0f;   // surprise weight >= 0 (0 -> zero loss/grad)
    float short_value = 0.0f;         // search_value (in discs)
    float early_search_value = 0.0f;  // early_search_value (in discs, DEEP positions)

    int8_t margin = 0;                     // exact game/solve margin in [-64, 64] (for WDL)
    uint8_t next_action = AUX_NO_ACTION;   // 0..64, or 255 if game over / unavailable
    bool is_pass = false;                  // true iff legal == 0 (only pass is legal)
    bool has_next_legal = false;           // true if next_legal is populated (including next_legal==0 pass)
    bool has_early = false;                // true if early_search_value is valid
    bool has_teacher_policy = true;        // true if teacher_logits are valid on legal moves
    bool has_teacher_margin = false;       // true if teacher_margin_logits are valid

    HD bool is_legal(int a) const {
        return a == AUX_PASS ? is_pass : ((legal >> a) & 1ULL) != 0;
    }

    // If next_legal was passed (has_next_legal || next_legal != 0), masks to legal moves at next ply
    // (where next_legal == 0 means forced pass). Otherwise unmasked across all 65 actions.
    HD bool is_next_legal(int a) const {
        if (!has_next_legal && next_legal == 0) return true;
        if (a == AUX_PASS) return next_legal == 0;
        return ((next_legal >> a) & 1ULL) != 0;
    }
};

// Apply Othello D4 symmetry `k` (0..7) to an AuxTargets record (matches Othello::turn).
HD inline void turn_aux_targets(const AuxTargets& from, AuxTargets& to, int k) {
    to = from;
    to.legal = Othello::turn(Othello::Input{from.legal, 0}, k).me;
    to.next_legal = Othello::turn(Othello::Input{from.next_legal, 0}, k).me;
    const Othello::Input end_t = Othello::turn(Othello::Input{from.end_me, from.end_opp}, k);
    to.end_me = end_t.me;
    to.end_opp = end_t.opp;
    to.next_action = from.next_action < AUX_ACTIONS ? uint8_t(Othello::turn_action(from.next_action, k))
                                                    : from.next_action;
    for (int a = 0; a < AUX_ACTIONS; a++) {
        const int b = Othello::turn_action(a, k);
        to.soft_policy[b] = from.soft_policy[a];
        to.visits_policy[b] = from.visits_policy[a];
        to.teacher_logits[b] = from.teacher_logits[a];
    }
}

// Per-head mean losses (unweighted) plus total weighted auxiliary loss for logging.
struct AuxLosses {
    double soft_policy = 0;
    double opp_reply = 0;
    double optimistic_policy = 0;
    double ownership = 0;
    double short_value = 0;
    double short_value_early = 0;
    double wdl = 0;
    double teacher_policy_kl = 0;
    double teacher_margin_kl = 0;
    double total_weighted = 0;
};

// =================================================================================================
// Host helpers to construct AuxTargets from dense arrays or raw `.games` column slices
// =================================================================================================

inline float compute_optimistic_weight(int8_t margin, float raw_value, float search_value, const AuxConfig& cfg) {
    const float target = cfg.optimistic_use_search_value ? search_value : float(margin);
    if (!std::isfinite(raw_value) || !std::isfinite(target) || !(cfg.optimistic_scale > 0.0f)) return 0.0f;
    const float z = (target - raw_value) / cfg.optimistic_scale - cfg.optimistic_threshold;
    switch (cfg.optimistic_mode) {
        case OptimisticMode::RELU:
            if (z <= 0.0f) return 0.0f;
            return cfg.optimistic_max_weight > 0.0f ? std::min(z, cfg.optimistic_max_weight) : z;
        case OptimisticMode::SIGMOID:
            if (z >= 0.0f) {
                const float e = std::exp(-z);
                return 1.0f / (1.0f + e);
            } else {
                const float e = std::exp(z);
                return e / (1.0f + e);
            }
        case OptimisticMode::STEP:
            return z > 0.0f ? 1.0f : 0.0f;
    }
    return 0.0f;
}

template <class VisitsT>
inline AuxTargets make_aux_target(uint64_t legal, const VisitsT* dense_visits, uint8_t next_action,
                                  bool has_next_legal, uint64_t next_legal, uint64_t end_me, uint64_t end_opp,
                                  int8_t margin, float raw_value, float search_value, float early_search_value,
                                  const float* teacher_logits, const float* teacher_margin_logits,
                                  const AuxConfig& cfg) {
    AuxTargets t{};
    t.legal = legal;
    t.is_pass = (legal == 0);
    t.next_action = next_action < AUX_ACTIONS ? next_action : AUX_NO_ACTION;
    t.has_next_legal = has_next_legal;
    t.next_legal = has_next_legal ? next_legal : 0ULL;
    t.end_me = end_me;
    t.end_opp = end_opp;
    t.margin = margin;
    t.short_value = std::isfinite(search_value) ? search_value : NAN;
    t.has_early = std::isfinite(early_search_value);
    t.early_search_value = t.has_early ? early_search_value : 0.0f;
    t.optimistic_weight = compute_optimistic_weight(margin, raw_value, search_value, cfg);

    // Normalize visits -> visits_policy and visits^(1/T) -> soft_policy over legal moves
    const double inv_temp = cfg.soft_policy_temp > 0.0f ? 1.0 / double(cfg.soft_policy_temp) : 1.0;
    double sum_v = 0.0, sum_s = 0.0;
    int legal_count = 0;
    double tmp_v[AUX_ACTIONS] = {};
    double tmp_s[AUX_ACTIONS] = {};
    for (int a = 0; a < AUX_ACTIONS; a++) {
        if (!t.is_legal(a)) continue;
        legal_count++;
        const double v = dense_visits ? double(dense_visits[a]) : 0.0;
        if (std::isfinite(v) && v > 0.0) {
            tmp_v[a] = v;
            tmp_s[a] = std::pow(v, inv_temp);
            sum_v += tmp_v[a];
            sum_s += tmp_s[a];
        }
    }
    if (legal_count > 0) {
        if (sum_v > 0.0 && sum_s > 0.0) {
            for (int a = 0; a < AUX_ACTIONS; a++) {
                t.visits_policy[a] = float(tmp_v[a] / sum_v);
                t.soft_policy[a] = float(tmp_s[a] / sum_s);
            }
        } else {
            const float u = 1.0f / float(legal_count);
            for (int a = 0; a < AUX_ACTIONS; a++) {
                if (t.is_legal(a)) t.visits_policy[a] = t.soft_policy[a] = u;
            }
        }
    }

    // Teacher policy logits (valid iff pointer non-null and every legal move is finite)
    if (teacher_logits) {
        bool ok = legal_count > 0;
        for (int a = 0; a < AUX_ACTIONS; a++) {
            if (t.is_legal(a)) {
                const float v = teacher_logits[a];
                if (!std::isfinite(v)) ok = false;
                t.teacher_logits[a] = std::isfinite(v) ? v : 0.0f;
            }
        }
        t.has_teacher_policy = ok;
    } else {
        t.has_teacher_policy = false;
    }

    // Teacher 65-bin margin logits (valid iff pointer non-null and all 65 values are finite)
    if (teacher_margin_logits) {
        bool ok = true;
        for (int i = 0; i < AUX_MARGINS; i++) {
            const float v = teacher_margin_logits[i];
            if (!std::isfinite(v)) ok = false;
            t.teacher_margin_logits[i] = std::isfinite(v) ? v : 0.0f;
        }
        t.has_teacher_margin = ok;
    } else {
        t.has_teacher_margin = false;
    }

    return t;
}

// Raw column slice mirroring `games/othello/dataset.py`'s `.games` binary format.
struct GamesColumnSlice {
    size_t count = 0;
    const uint64_t* legal = nullptr;             // [count]
    const uint8_t* next_action = nullptr;        // [count], 255 if game over
    const uint64_t* next_legal = nullptr;        // [count], optional (nullptr -> full 65-action mask)
    const uint64_t* end_me = nullptr;            // [count]
    const uint64_t* end_opp = nullptr;           // [count]
    const int8_t* margin = nullptr;              // [count]
    const float* raw_value = nullptr;            // [count]
    const float* search_value = nullptr;         // [count]
    const uint8_t* flags = nullptr;              // [count], bit 0 (FULL=1) marks deep positions
    const uint16_t* visits = nullptr;            // [total_moves], sparse MOVE-indexed
    const __half* logit = nullptr;               // [total_moves], sparse MOVE-indexed (optional)
    const float* early_search_value = nullptr;   // [deep_count], sparse DEEP-indexed (optional)
    const __half* margin_logits = nullptr;       // [deep_count * 65], sparse DEEP-indexed (optional)
    const size_t* move_offsets = nullptr;        // [count], optional (computed from legal if nullptr)
    const int64_t* deep_index = nullptr;         // [count], optional (-1 if not deep; computed from flags if nullptr)
};

inline std::vector<AuxTargets> build_aux_targets_from_games(const GamesColumnSlice& s, const AuxConfig& cfg) {
    std::vector<AuxTargets> out(s.count);
    size_t cur_move = 0;
    int64_t cur_deep = 0;
    for (size_t i = 0; i < s.count; i++) {
        const uint64_t leg = s.legal[i];
        const size_t m_off = s.move_offsets ? s.move_offsets[i] : cur_move;
        int n_moves = 0;
        float dense_visits[AUX_ACTIONS] = {};
        float dense_logits[AUX_ACTIONS] = {};
        if (leg == 0) {
            n_moves = 1;
            if (s.visits) dense_visits[AUX_PASS] = float(s.visits[m_off]);
            if (s.logit) dense_logits[AUX_PASS] = __half2float(s.logit[m_off]);
        } else {
            uint64_t bits = leg;
            while (bits) {
                const int sq = __builtin_ctzll(bits);
                bits &= bits - 1;
                if (s.visits) dense_visits[sq] = float(s.visits[m_off + n_moves]);
                if (s.logit) dense_logits[sq] = __half2float(s.logit[m_off + n_moves]);
                n_moves++;
            }
        }
        cur_move += size_t(n_moves);

        int64_t d_idx = -1;
        if (s.deep_index) {
            d_idx = s.deep_index[i];
        } else if (s.flags && (s.flags[i] & 1u)) {
            d_idx = cur_deep++;
        }

        const float early_val = (d_idx >= 0 && s.early_search_value) ? s.early_search_value[d_idx] : NAN;
        float margin_buf[AUX_MARGINS];
        const float* margin_ptr = nullptr;
        if (d_idx >= 0 && s.margin_logits) {
            const __half* src = s.margin_logits + size_t(d_idx) * AUX_MARGINS;
            for (int k = 0; k < AUX_MARGINS; k++) margin_buf[k] = __half2float(src[k]);
            margin_ptr = margin_buf;
        }

        out[i] = make_aux_target(
            leg, s.visits ? dense_visits : nullptr, s.next_action ? s.next_action[i] : AUX_NO_ACTION,
            s.next_legal != nullptr, s.next_legal ? s.next_legal[i] : 0ULL, s.end_me ? s.end_me[i] : 0ULL,
            s.end_opp ? s.end_opp[i] : 0ULL, s.margin ? s.margin[i] : int8_t(0),
            s.raw_value ? s.raw_value[i] : NAN, s.search_value ? s.search_value[i] : NAN, early_val,
            s.logit ? dense_logits : nullptr, margin_ptr, cfg);
    }
    return out;
}

// =================================================================================================
// Pure device loss + gradient helpers (usable standalone or via AuxHeadBank)
// =================================================================================================

namespace loss {

// Head 1 pure helper: masked cross-entropy against soft_policy[65] (usable on separate or main policy logits).
__device__ inline real_t soft_policy(const real_t* logits, const AuxTargets& t, real_t* grad) {
    real_t most = -INFINITY;
    bool any = false;
    for (int a = 0; a < AUX_ACTIONS; a++) {
        if (t.is_legal(a)) {
            most = fmax(most, logits[a]);
            any = true;
        }
    }
    if (!any) {
        for (int a = 0; a < AUX_ACTIONS; a++) grad[a] = real_t(0);
        return real_t(0);
    }
    real_t total = 0, q_sum = 0;
    for (int a = 0; a < AUX_ACTIONS; a++) {
        if (t.is_legal(a)) {
            total += exp(logits[a] - most);
            q_sum += real_t(t.soft_policy[a]);
        }
    }
    const real_t log_total = log(total);
    real_t ce = 0;
    for (int a = 0; a < AUX_ACTIONS; a++) {
        if (!t.is_legal(a)) {
            grad[a] = real_t(0);
            continue;
        }
        const real_t q = real_t(t.soft_policy[a]);
        const real_t log_p = logits[a] - most - log_total;
        ce -= q * log_p;
        grad[a] = q_sum * (exp(logits[a] - most) / total) - q;
    }
    return ce;
}

// Head 2 pure helper: masked cross-entropy against opponent's reply next_action (0 if next_action == 255).
__device__ inline real_t opp_reply(const real_t* logits, const AuxTargets& t, real_t* grad) {
    if (t.next_action >= AUX_ACTIONS || !t.is_next_legal(t.next_action)) {
        for (int a = 0; a < AUX_ACTIONS; a++) grad[a] = real_t(0);
        return real_t(0);
    }
    real_t most = -INFINITY;
    for (int a = 0; a < AUX_ACTIONS; a++)
        if (t.is_next_legal(a)) most = fmax(most, logits[a]);
    real_t total = 0;
    for (int a = 0; a < AUX_ACTIONS; a++)
        if (t.is_next_legal(a)) total += exp(logits[a] - most);
    for (int a = 0; a < AUX_ACTIONS; a++) {
        if (!t.is_next_legal(a)) {
            grad[a] = real_t(0);
            continue;
        }
        grad[a] = exp(logits[a] - most) / total - real_t(a == int(t.next_action));
    }
    return log(total) - (logits[t.next_action] - most);
}

// Head 3 pure helper: surprise-weighted masked cross-entropy against visits_policy[65].
__device__ inline real_t optimistic_policy(const real_t* logits, const AuxTargets& t, real_t* grad) {
    const real_t ow = real_t(t.optimistic_weight);
    if (!(ow > real_t(0))) {
        for (int a = 0; a < AUX_ACTIONS; a++) grad[a] = real_t(0);
        return real_t(0);
    }
    real_t most = -INFINITY;
    bool any = false;
    for (int a = 0; a < AUX_ACTIONS; a++) {
        if (t.is_legal(a)) {
            most = fmax(most, logits[a]);
            any = true;
        }
    }
    if (!any) {
        for (int a = 0; a < AUX_ACTIONS; a++) grad[a] = real_t(0);
        return real_t(0);
    }
    real_t total = 0, q_sum = 0;
    for (int a = 0; a < AUX_ACTIONS; a++) {
        if (t.is_legal(a)) {
            total += exp(logits[a] - most);
            q_sum += real_t(t.visits_policy[a]);
        }
    }
    const real_t log_total = log(total);
    real_t ce = 0;
    for (int a = 0; a < AUX_ACTIONS; a++) {
        if (!t.is_legal(a)) {
            grad[a] = real_t(0);
            continue;
        }
        const real_t q = real_t(t.visits_policy[a]);
        ce -= q * (logits[a] - most - log_total);
        grad[a] = ow * (q_sum * (exp(logits[a] - most) / total) - q);
    }
    return ow * ce;
}

// Head 4 pure helper: per-square ownership cross-entropy (64 x 3 logits).
__device__ inline real_t ownership(const real_t* logits_64x3, const AuxTargets& t, bool mask_empty,
                                   real_t* grad_64x3) {
    if (!mask_empty) {
        real_t sum = 0;
        const real_t inv = real_t(1) / real_t(64);
        for (int sq = 0; sq < 64; sq++) {
            const real_t* l = logits_64x3 + sq * 3;
            real_t* g = grad_64x3 + sq * 3;
            const int cls = ((t.end_me >> sq) & 1ULL) ? 0 : (((t.end_opp >> sq) & 1ULL) ? 1 : 2);
            const real_t m = fmax(l[0], fmax(l[1], l[2]));
            const real_t e0 = exp(l[0] - m), e1 = exp(l[1] - m), e2 = exp(l[2] - m);
            const real_t z = e0 + e1 + e2;
            sum += log(z) - (l[cls] - m);
            g[0] = inv * (e0 / z - real_t(cls == 0));
            g[1] = inv * (e1 / z - real_t(cls == 1));
            g[2] = inv * (e2 / z - real_t(cls == 2));
        }
        return sum * inv;
    }
    // 2-class occupied-only mode: mask empty squares cleanly
    const uint64_t occ = t.end_me | t.end_opp;
    const int n_occ = __popcll(occ);
    if (n_occ == 0) {
        for (int i = 0; i < 64 * 3; i++) grad_64x3[i] = real_t(0);
        return real_t(0);
    }
    const real_t inv = real_t(1) / real_t(n_occ);
    real_t sum = 0;
    for (int sq = 0; sq < 64; sq++) {
        const real_t* l = logits_64x3 + sq * 3;
        real_t* g = grad_64x3 + sq * 3;
        if (!((occ >> sq) & 1ULL)) {
            g[0] = g[1] = g[2] = real_t(0);
            continue;
        }
        const int cls = ((t.end_me >> sq) & 1ULL) ? 0 : 1;
        const real_t m = fmax(l[0], l[1]);
        const real_t e0 = exp(l[0] - m), e1 = exp(l[1] - m);
        const real_t z = e0 + e1;
        sum += log(z) - (l[cls] - m);
        g[0] = inv * (e0 / z - real_t(cls == 0));
        g[1] = inv * (e1 / z - real_t(cls == 1));
        g[2] = real_t(0);
    }
    return sum * inv;
}

// Head 5 pure helper: Huber (smooth-L1) or MSE/2 loss for a scalar value target.
__device__ inline real_t short_value(real_t pred, real_t target, real_t scale, real_t huber_delta, bool use_mse,
                                     real_t& grad) {
    if (!isfinite(target)) {
        grad = real_t(0);
        return real_t(0);
    }
    const real_t d = pred - target / scale;
    if (use_mse) {
        grad = d;
        return real_t(0.5) * d * d;
    }
    const real_t ad = fabs(d);
    if (ad <= huber_delta) {
        grad = d;
        return real_t(0.5) * d * d;
    }
    grad = d > real_t(0) ? huber_delta : -huber_delta;
    return huber_delta * (ad - real_t(0.5) * huber_delta);
}

// Head 6a pure helper: 3-class WDL cross-entropy (0 = loss, 1 = draw, 2 = win).
__device__ inline real_t wdl(const real_t* logits_3, int8_t margin, real_t* grad_3) {
    const int cls = margin < 0 ? 0 : (margin == 0 ? 1 : 2);
    const real_t m = fmax(logits_3[0], fmax(logits_3[1], logits_3[2]));
    const real_t e0 = exp(logits_3[0] - m), e1 = exp(logits_3[1] - m), e2 = exp(logits_3[2] - m);
    const real_t z = e0 + e1 + e2;
    grad_3[0] = e0 / z - real_t(cls == 0);
    grad_3[1] = e1 / z - real_t(cls == 1);
    grad_3[2] = e2 / z - real_t(cls == 2);
    return log(z) - (logits_3[cls] - m);
}

// Head 6b pure helper: temperature-scaled masked KL(softmax(teacher/T) || softmax(student/T)) * T^2.
__device__ inline real_t teacher_policy_kl(const real_t* student_logits, const AuxTargets& t, real_t temp,
                                           real_t* grad) {
    if (!t.has_teacher_policy) {
        for (int a = 0; a < AUX_ACTIONS; a++) grad[a] = real_t(0);
        return real_t(0);
    }
    const real_t inv_t = real_t(1) / temp;
    real_t mt = -INFINITY, ms = -INFINITY;
    bool any = false;
    for (int a = 0; a < AUX_ACTIONS; a++) {
        if (t.is_legal(a)) {
            mt = fmax(mt, real_t(t.teacher_logits[a]) * inv_t);
            ms = fmax(ms, student_logits[a] * inv_t);
            any = true;
        }
    }
    if (!any) {
        for (int a = 0; a < AUX_ACTIONS; a++) grad[a] = real_t(0);
        return real_t(0);
    }
    real_t zt = 0, zs = 0;
    for (int a = 0; a < AUX_ACTIONS; a++) {
        if (t.is_legal(a)) {
            zt += exp(real_t(t.teacher_logits[a]) * inv_t - mt);
            zs += exp(student_logits[a] * inv_t - ms);
        }
    }
    const real_t log_zt = log(zt), log_zs = log(zs);
    real_t kl = 0;
    for (int a = 0; a < AUX_ACTIONS; a++) {
        if (!t.is_legal(a)) {
            grad[a] = real_t(0);
            continue;
        }
        const real_t lp = real_t(t.teacher_logits[a]) * inv_t - mt - log_zt;
        const real_t lq = student_logits[a] * inv_t - ms - log_zs;
        const real_t p = exp(real_t(t.teacher_logits[a]) * inv_t - mt) / zt;
        const real_t q = exp(student_logits[a] * inv_t - ms) / zs;
        kl += p * (lp - lq);
        grad[a] = temp * (q - p);
    }
    return temp * temp * kl;
}

// Head 6c pure helper: temperature-scaled 65-bin KL(softmax(teacher_margin/T) || softmax(student_margin/T)) * T^2.
__device__ inline real_t teacher_margin_kl(const real_t* student_logits, const AuxTargets& t, real_t temp,
                                           real_t* grad) {
    if (!t.has_teacher_margin) {
        for (int i = 0; i < AUX_MARGINS; i++) grad[i] = real_t(0);
        return real_t(0);
    }
    const real_t inv_t = real_t(1) / temp;
    real_t mt = real_t(t.teacher_margin_logits[0]) * inv_t;
    real_t ms = student_logits[0] * inv_t;
    for (int i = 1; i < AUX_MARGINS; i++) {
        mt = fmax(mt, real_t(t.teacher_margin_logits[i]) * inv_t);
        ms = fmax(ms, student_logits[i] * inv_t);
    }
    real_t zt = 0, zs = 0;
    for (int i = 0; i < AUX_MARGINS; i++) {
        zt += exp(real_t(t.teacher_margin_logits[i]) * inv_t - mt);
        zs += exp(student_logits[i] * inv_t - ms);
    }
    const real_t log_zt = log(zt), log_zs = log(zs);
    real_t kl = 0;
    for (int i = 0; i < AUX_MARGINS; i++) {
        const real_t lp = real_t(t.teacher_margin_logits[i]) * inv_t - mt - log_zt;
        const real_t lq = student_logits[i] * inv_t - ms - log_zs;
        const real_t p = exp(real_t(t.teacher_margin_logits[i]) * inv_t - mt) / zt;
        const real_t q = exp(student_logits[i] * inv_t - ms) / zs;
        kl += p * (lp - lq);
        grad[i] = temp * (q - p);
    }
    return temp * temp * kl;
}

}  // namespace loss

// =================================================================================================
// Internal CUDA kernels for AuxHeadBank
// =================================================================================================

namespace detail {

constexpr int THREADS = 256;

enum LossSlot : int {
    SLOT_SOFT_POLICY = 0,
    SLOT_OPP_REPLY = 1,
    SLOT_OPTIMISTIC = 2,
    SLOT_OWNERSHIP = 3,
    SLOT_SHORT_VALUE = 4,
    SLOT_SHORT_VALUE_EARLY = 5,
    SLOT_WDL = 6,
    SLOT_TEACHER_POLICY_KL = 7,
    SLOT_TEACHER_MARGIN_KL = 8,
    NUM_LOSS_SLOTS = 9,
};

enum HeadBit : uint8_t {
    BIT_SOFT_POLICY = 1u << 0,
    BIT_OPP_REPLY = 1u << 1,
    BIT_OPTIMISTIC = 1u << 2,
    BIT_OWNERSHIP = 1u << 3,
    BIT_SHORT_VALUE = 1u << 4,
    BIT_WDL = 1u << 5,
};

// Spatial policy loss kernel: mode 0 = soft policy, 1 = opp reply, 2 = optimistic policy.
static __global__ void k_spatial_policy_loss(int mode, const real_t* __restrict__ sq_logits,
                                             const real_t* __restrict__ pass_logits, const real_t* __restrict__ b_pass,
                                             const AuxTargets* __restrict__ targets, int count, real_t scale,
                                             real_t* __restrict__ d_sq, real_t* __restrict__ d_pass,
                                             real_t* __restrict__ losses) {
    const int n = blockIdx.x * THREADS + threadIdx.x;
    if (n >= count) return;
    real_t logits[AUX_ACTIONS], grad[AUX_ACTIONS];
    const real_t* sq = sq_logits + size_t(n) * 64;
    for (int a = 0; a < 64; a++) logits[a] = sq[a];
    logits[AUX_PASS] = (pass_logits ? pass_logits[n] : real_t(0)) + *b_pass;

    const AuxTargets& t = targets[n];
    real_t l = 0;
    if (mode == 0) l = loss::soft_policy(logits, t, grad);
    else if (mode == 1) l = loss::opp_reply(logits, t, grad);
    else l = loss::optimistic_policy(logits, t, grad);

    losses[n] = l;
    if (d_sq) {
        real_t* gsq = d_sq + size_t(n) * 64;
        for (int a = 0; a < 64; a++) gsq[a] = grad[a] * scale;
    }
    if (d_pass) d_pass[n] = grad[AUX_PASS] * scale;
}

// Shared-main soft policy loss: reads main_policy_logits and accumulates into grad_main_policy.
static __global__ void k_soft_policy_main(const real_t* __restrict__ main_logits,
                                          const AuxTargets* __restrict__ targets, int count, real_t scale,
                                          real_t* __restrict__ grad_main, real_t* __restrict__ losses) {
    const int n = blockIdx.x * THREADS + threadIdx.x;
    if (n >= count) return;
    real_t grad[AUX_ACTIONS];
    losses[n] = loss::soft_policy(main_logits + size_t(n) * AUX_ACTIONS, targets[n], grad);
    if (grad_main) {
        real_t* gm = grad_main + size_t(n) * AUX_ACTIONS;
        for (int a = 0; a < AUX_ACTIONS; a++) gm[a] += grad[a] * scale;
    }
}

// Ownership head loss: adds bias b_own[3], computes 3-class (or 2-class occupied) CE over 64 squares.
static __global__ void k_ownership_loss(const real_t* __restrict__ raw_logits, const real_t* __restrict__ bias,
                                        const AuxTargets* __restrict__ targets, int count, bool mask_empty,
                                        real_t scale, real_t* __restrict__ d_logits, real_t* __restrict__ losses) {
    const int n = blockIdx.x * THREADS + threadIdx.x;
    if (n >= count) return;
    real_t logits[64 * 3], grad[64 * 3];
    const real_t* src = raw_logits + size_t(n) * 64 * 3;
    const real_t b0 = bias[0], b1 = bias[1], b2 = bias[2];
    for (int sq = 0; sq < 64; sq++) {
        logits[sq * 3 + 0] = src[sq * 3 + 0] + b0;
        logits[sq * 3 + 1] = src[sq * 3 + 1] + b1;
        logits[sq * 3 + 2] = src[sq * 3 + 2] + b2;
    }
    losses[n] = loss::ownership(logits, targets[n], mask_empty, grad);
    if (d_logits) {
        real_t* dst = d_logits + size_t(n) * 64 * 3;
        for (int i = 0; i < 64 * 3; i++) dst[i] = grad[i] * scale;
    }
}

// SiLU activation forward: pre[i] += bias[i % H]; act[i] = silu(pre[i]).
static __global__ void k_add_bias_silu(real_t* __restrict__ pre, const real_t* __restrict__ bias,
                                       real_t* __restrict__ act, int count, int H) {
    const size_t i = size_t(blockIdx.x) * THREADS + threadIdx.x;
    if (i >= size_t(count) * H) return;
    const real_t z = pre[i] + bias[i % H];
    pre[i] = z;
    real_t s;
    if (z >= real_t(0)) {
        const real_t e = exp(-z);
        s = real_t(1) / (real_t(1) + e);
    } else {
        const real_t e = exp(z);
        s = e / (real_t(1) + e);
    }
    act[i] = z * s;
}

// SiLU activation backward: grad[i] *= silu'(pre[i]).
static __global__ void k_silu_back(const real_t* __restrict__ pre, real_t* __restrict__ grad, int count, int H) {
    const size_t i = size_t(blockIdx.x) * THREADS + threadIdx.x;
    if (i >= size_t(count) * H) return;
    const real_t z = pre[i];
    real_t s, one_minus_s;
    if (z >= real_t(0)) {
        const real_t e = exp(-z);
        s = real_t(1) / (real_t(1) + e);
        one_minus_s = e * s;
    } else {
        const real_t e = exp(z);
        const real_t inv = real_t(1) / (real_t(1) + e);
        s = e * inv;
        one_minus_s = inv;
    }
    grad[i] *= s * (real_t(1) + z * one_minus_s);
}

// Short-term value head loss (output 0 = search_value, output 1 = early_search_value).
static __global__ void k_short_value_loss(const real_t* __restrict__ raw_out, const real_t* __restrict__ bias,
                                          const AuxTargets* __restrict__ targets, int count, real_t scale_val,
                                          real_t huber_delta, bool use_mse, real_t grad_scale_main,
                                          real_t grad_scale_early, real_t* __restrict__ d_out,
                                          real_t* __restrict__ loss_main, real_t* __restrict__ loss_early) {
    const int n = blockIdx.x * THREADS + threadIdx.x;
    if (n >= count) return;
    const AuxTargets& t = targets[n];
    const real_t pred0 = raw_out[size_t(n) * 2 + 0] + bias[0];
    const real_t pred1 = raw_out[size_t(n) * 2 + 1] + bias[1];

    real_t g0 = 0, l0 = 0;
    if (grad_scale_main > real_t(0)) {
        l0 = loss::short_value(pred0, real_t(t.short_value), scale_val, huber_delta, use_mse, g0);
    }
    real_t g1 = 0, l1 = 0;
    if (grad_scale_early > real_t(0) && t.has_early) {
        l1 = loss::short_value(pred1, real_t(t.early_search_value), scale_val, huber_delta, use_mse, g1);
    }
    loss_main[n] = l0;
    loss_early[n] = l1;
    if (d_out) {
        d_out[size_t(n) * 2 + 0] = g0 * grad_scale_main;
        d_out[size_t(n) * 2 + 1] = g1 * grad_scale_early;
    }
}

// WDL head loss: adds bias[3], computes 3-class CE from margin (<0 / ==0 / >0).
static __global__ void k_wdl_loss(const real_t* __restrict__ raw_logits, const real_t* __restrict__ bias,
                                  const AuxTargets* __restrict__ targets, int count, real_t scale,
                                  real_t* __restrict__ d_logits, real_t* __restrict__ losses) {
    const int n = blockIdx.x * THREADS + threadIdx.x;
    if (n >= count) return;
    real_t l[3] = {raw_logits[size_t(n) * 3 + 0] + bias[0], raw_logits[size_t(n) * 3 + 1] + bias[1],
                   raw_logits[size_t(n) * 3 + 2] + bias[2]};
    real_t g[3];
    losses[n] = loss::wdl(l, targets[n].margin, g);
    if (d_logits) {
        d_logits[size_t(n) * 3 + 0] = g[0] * scale;
        d_logits[size_t(n) * 3 + 1] = g[1] * scale;
        d_logits[size_t(n) * 3 + 2] = g[2] * scale;
    }
}

// Head 6b: soft teacher policy KL directly on main_policy_logits (accumulates into grad_main_policy).
static __global__ void k_teacher_policy_kl(const real_t* __restrict__ main_policy_logits,
                                           const AuxTargets* __restrict__ targets, int count, real_t temp, real_t scale,
                                           real_t* __restrict__ grad_main_policy, real_t* __restrict__ losses) {
    const int n = blockIdx.x * THREADS + threadIdx.x;
    if (n >= count) return;
    real_t grad[AUX_ACTIONS];
    losses[n] = loss::teacher_policy_kl(main_policy_logits + size_t(n) * AUX_ACTIONS, targets[n], temp, grad);
    if (grad_main_policy) {
        real_t* gm = grad_main_policy + size_t(n) * AUX_ACTIONS;
        for (int a = 0; a < AUX_ACTIONS; a++) gm[a] += grad[a] * scale;
    }
}

// Head 6c: soft teacher 65-bin margin KL directly on main_margin_logits (accumulates into grad_main_margin).
static __global__ void k_teacher_margin_kl(const real_t* __restrict__ main_margin_logits,
                                           const AuxTargets* __restrict__ targets, int count, real_t temp, real_t scale,
                                           real_t* __restrict__ grad_main_margin, real_t* __restrict__ losses) {
    const int n = blockIdx.x * THREADS + threadIdx.x;
    if (n >= count) return;
    real_t grad[AUX_MARGINS];
    losses[n] = loss::teacher_margin_kl(main_margin_logits + size_t(n) * AUX_MARGINS, targets[n], temp, grad);
    if (grad_main_margin) {
        real_t* gm = grad_main_margin + size_t(n) * AUX_MARGINS;
        for (int i = 0; i < AUX_MARGINS; i++) gm[i] += grad[i] * scale;
    }
}

// Column sum reduction: out[col] = sum_{r=0..rows-1} x[r * cols + col]. Launch with `cols` blocks of THREADS.
static __global__ void k_reduce_cols(const real_t* __restrict__ x, int rows, int cols, real_t* __restrict__ out) {
    const int col = blockIdx.x;
    real_t sum = 0;
    for (int r = threadIdx.x; r < rows; r += THREADS) sum += x[size_t(r) * cols + col];
    if (block_sum<THREADS>(sum)) out[col] = sum;
}

// Per-slot batch mean of sample_losses[slot * stride + n] -> out[slot], and weighted total -> out[NUM_LOSS_SLOTS].
// Launch with NUM_LOSS_SLOTS blocks of THREADS, then a 1-block finalize.
static __global__ void k_mean_losses(const real_t* __restrict__ sample_losses, int stride, int count,
                                     uint16_t slot_mask, double* __restrict__ out) {
    const int slot = blockIdx.x;
    if (!((slot_mask >> slot) & 1u) || count <= 0) {
        if (threadIdx.x == 0) out[slot] = 0.0;
        return;
    }
    const real_t* row = sample_losses + size_t(slot) * stride;
    double sum = 0.0;
    for (int i = threadIdx.x; i < count; i += THREADS) sum += double(row[i]);
    if (block_sum<THREADS>(sum)) out[slot] = sum / double(count);
}

struct LossWeights {
    double w[NUM_LOSS_SLOTS];
};
static __global__ void k_total_loss(double* __restrict__ out, LossWeights lw) {
    if (threadIdx.x != 0) return;
    double total = 0.0;
    for (int s = 0; s < NUM_LOSS_SLOTS; s++) total += lw.w[s] * out[s];
    out[NUM_LOSS_SLOTS] = total;
}

constexpr int HEADS = 6;  // with parameters, a HeadBit each
struct HeadRates {  // the learning rate, and 1 - beta^steps by each head's own steps, as one may join the others later
    real_t lr[HEADS], debias1[HEADS], debias2[HEADS];
};

// AdamW update over auxiliary parameters; skips parameters belonging to disabled heads.
static __global__ void k_aux_adamw(real_t* __restrict__ w, real_t* __restrict__ mu, real_t* __restrict__ nu,
                                   const real_t* __restrict__ grads, const uint8_t* __restrict__ head_bits,
                                   const uint8_t* __restrict__ has_decay, uint8_t active_mask, int size,
                                   real_t weight_decay, real_t beta1, real_t beta2, real_t eps, HeadRates rates) {
    const int i = blockIdx.x * THREADS + threadIdx.x;
    if (i >= size) return;
    if ((head_bits[i] & active_mask) == 0) return;
    const real_t g = grads[i];
    const real_t m = mu[i] = beta1 * mu[i] + (real_t(1) - beta1) * g;
    const real_t v = nu[i] = beta2 * nu[i] + (real_t(1) - beta2) * g * g;
    const real_t wd = has_decay[i] ? weight_decay : real_t(0);
    const int head = __ffs(head_bits[i]) - 1;
    w[i] -= rates.lr[head] * (m / rates.debias1[head] / (sqrt(v / rates.debias2[head]) + eps) + wd * w[i]);
}

}  // namespace detail

// =================================================================================================
// AuxHeadBank<CHANNELS, POOLED, SHORT_HIDDEN>: self-contained GPU forward/backward + AdamW
// =================================================================================================

template <int CHANNELS, int POOLED, int SHORT_HIDDEN = 64>
class AuxHeadBank {
  public:
    static constexpr int C = CHANNELS;
    static constexpr int P = POOLED;
    static constexpr int H = SHORT_HIDDEN;

    // Contiguous parameter layout for all train-only heads
    struct Offsets {
        // Head 1: soft policy
        static constexpr int soft_w_sq = 0;                       // [C]
        static constexpr int soft_w_pass = soft_w_sq + C;         // [P]
        static constexpr int soft_b_pass = soft_w_pass + P;       // [1]
        // Head 2: opponent reply
        static constexpr int opp_w_sq = soft_b_pass + 1;          // [C]
        static constexpr int opp_w_pass = opp_w_sq + C;           // [P]
        static constexpr int opp_b_pass = opp_w_pass + P;         // [1]
        // Head 3: optimistic policy
        static constexpr int opt_w_sq = opp_b_pass + 1;           // [C]
        static constexpr int opt_w_pass = opt_w_sq + C;           // [P]
        static constexpr int opt_b_pass = opt_w_pass + P;         // [1]
        // Head 4: ownership
        static constexpr int own_w = opt_b_pass + 1;              // [3, C]
        static constexpr int own_b = own_w + 3 * C;               // [3]
        // Head 5: short-term value MLP (P -> H -> 2)
        static constexpr int sv_w1 = own_b + 3;                   // [H, P]
        static constexpr int sv_b1 = sv_w1 + H * P;               // [H]
        static constexpr int sv_w2 = sv_b1 + H;                   // [2, H]
        static constexpr int sv_b2 = sv_w2 + 2 * H;               // [2]
        // Head 6a: WDL (P -> 3)
        static constexpr int wdl_w = sv_b2 + 2;                   // [3, P]
        static constexpr int wdl_b = wdl_w + 3 * P;               // [3]
        static constexpr int TOTAL = wdl_b + 3;
    };

    static std::vector<Param> params() {
        using O = Offsets;
        std::vector<Param> all;
        auto linear = [&](const std::string& name, int offset, std::vector<int> shape, int fan_in) {
            all.push_back({name, offset, std::move(shape), 1.0f / std::sqrt(float(fan_in)), 0.0f, Decay::HEAD});
        };
        auto bias = [&](const std::string& name, int offset, std::vector<int> shape) {
            all.push_back({name, offset, std::move(shape), 0.0f, 0.0f, Decay::NONE});
        };
        linear("aux.soft_policy.w_sq", O::soft_w_sq, {1, C}, C);
        linear("aux.soft_policy.w_pass", O::soft_w_pass, {1, P}, P);
        bias("aux.soft_policy.b_pass", O::soft_b_pass, {1});

        linear("aux.opp_reply.w_sq", O::opp_w_sq, {1, C}, C);
        linear("aux.opp_reply.w_pass", O::opp_w_pass, {1, P}, P);
        bias("aux.opp_reply.b_pass", O::opp_b_pass, {1});

        linear("aux.opt_policy.w_sq", O::opt_w_sq, {1, C}, C);
        linear("aux.opt_policy.w_pass", O::opt_w_pass, {1, P}, P);
        bias("aux.opt_policy.b_pass", O::opt_b_pass, {1});

        linear("aux.ownership.w", O::own_w, {3, C}, C);
        bias("aux.ownership.b", O::own_b, {3});

        linear("aux.short_val.w1", O::sv_w1, {H, P}, P);
        bias("aux.short_val.b1", O::sv_b1, {H});
        linear("aux.short_val.w2", O::sv_w2, {2, H}, H);
        bias("aux.short_val.b2", O::sv_b2, {2});

        linear("aux.wdl.w", O::wdl_w, {3, P}, P);
        bias("aux.wdl.b", O::wdl_b, {3});
        return all;
    }

    AuxHeadBank(int max_batch, const AuxConfig& config, uint64_t seed = 0xA0B1C2D3ULL)
        : max_batch_(max_batch), cfg_(config) {
        if (max_batch_ <= 0) throw std::invalid_argument("AuxHeadBank: max_batch must be > 0");
        // Allocate parameters, optimizer state, and per-parameter metadata
        d_params_ = device<real_t>(Offsets::TOTAL);
        d_grads_ = device<real_t>(Offsets::TOTAL);
        d_mu_ = device<real_t>(Offsets::TOTAL);
        d_nu_ = device<real_t>(Offsets::TOTAL);
        d_head_bits_ = device<uint8_t>(Offsets::TOTAL);
        d_has_decay_ = device<uint8_t>(Offsets::TOTAL);

        // Initialize train-only parameters
        Random rng{seed};
        std::vector<real_t> init(Offsets::TOTAL);
        std::vector<uint8_t> bits(Offsets::TOTAL, 0);
        std::vector<uint8_t> decay(Offsets::TOTAL, 0);
        const auto descs = params();
        for (const Param& p : descs) {
            uint8_t hb = 0;
            if (p.offset < Offsets::opp_w_sq) hb = detail::BIT_SOFT_POLICY;
            else if (p.offset < Offsets::opt_w_sq) hb = detail::BIT_OPP_REPLY;
            else if (p.offset < Offsets::own_w) hb = detail::BIT_OPTIMISTIC;
            else if (p.offset < Offsets::sv_w1) hb = detail::BIT_OWNERSHIP;
            else if (p.offset < Offsets::wdl_w) hb = detail::BIT_SHORT_VALUE;
            else hb = detail::BIT_WDL;
            const uint8_t dec = p.decay != Decay::NONE ? 1 : 0;
            for (int i = 0; i < p.size(); i++) {
                init[p.offset + i] = real_t(p.constant + p.uniform * (2.0f * rng.uniform() - 1.0f));
                bits[p.offset + i] = hb;
                decay[p.offset + i] = dec;
            }
        }
        to_device(d_params_, init.data(), Offsets::TOTAL);
        to_device(d_head_bits_, bits.data(), Offsets::TOTAL);
        to_device(d_has_decay_, decay.data(), Offsets::TOTAL);

        // Workspace buffers (sized for max_batch_, reused across heads)
        const size_t B = size_t(max_batch_);
        buf_sq_ = device<real_t>(B * 64);
        buf_pass_ = device<real_t>(B);
        buf_dsq_ = device<real_t>(B * 64);
        buf_dpass_ = device<real_t>(B);
        buf_own_ = device<real_t>(B * 64 * 3);
        buf_down_ = device<real_t>(B * 64 * 3);
        buf_pre1_ = device<real_t>(B * H);
        buf_act1_ = device<real_t>(B * H);
        buf_dact1_ = device<real_t>(B * H);
        buf_sv_out_ = device<real_t>(B * 2);
        buf_dsv_out_ = device<real_t>(B * 2);
        buf_wdl_ = device<real_t>(B * 3);
        buf_dwdl_ = device<real_t>(B * 3);

        d_sample_losses_ = device<real_t>(size_t(detail::NUM_LOSS_SLOTS) * B);
        d_head_losses_ = device<double>(detail::NUM_LOSS_SLOTS + 1);
    }

    AuxHeadBank(const AuxHeadBank&) = delete;
    AuxHeadBank& operator=(const AuxHeadBank&) = delete;

    const AuxConfig& config() const { return cfg_; }
    void set_config(const AuxConfig& config) { cfg_ = config; }

    int max_batch() const { return max_batch_; }

    // What a run goes on from: the parameters and all that AdamW keeps. `name` is the first array's
    void keep(StateFile& file, const char* name) {
        file(name, steps_, detail::HEADS);
        file.on_gpu("auxiliary weights", d_params_, Offsets::TOTAL);
        file.on_gpu("auxiliary mean gradients", d_mu_, Offsets::TOTAL);
        file.on_gpu("auxiliary mean squares", d_nu_, Offsets::TOTAL);
    }
    // The same as the tensors of a file, each parameter's with its averages: what ../handoff_state.py makes the above of
    std::vector<Tensor> tensors() const {
        std::vector<Tensor> all{{"aux.steps", {detail::HEADS}, std::vector<float>(steps_, steps_ + detail::HEADS)}};
        for (const auto& [kind, values] : {std::pair{"", d_params_}, {".mean_gradient", d_mu_}, {".mean_square", d_nu_}}) {
            const std::vector<real_t> host = to_host(values, Offsets::TOTAL);
            for (const Param& p : params())
                all.push_back({p.name + kind, p.shape, {host.begin() + p.offset, host.begin() + p.offset + p.size()}});
        }
        return all;
    }
    // Of the heads with a weight in the loss (HeadBits), those that have had fewer steps than that
    uint8_t younger_than(int64_t steps) const {
        uint8_t young = 0;
        for (int h = 0; h < detail::HEADS; h++) young |= (steps_[h] < steps) << h;
        return young & active_param_mask();
    }

    // Direct access to train-only parameter & gradient buffers (useful for testing/inspection)
    real_t* param_data() { return d_params_; }
    const real_t* param_data() const { return d_params_; }
    const real_t* grad_data() const { return d_grads_; }
    const double* device_losses() const { return d_head_losses_; }

    // Forward only: computes enabled auxiliary losses without modifying parameter or upstream gradients.
    void forward(int batch, const real_t* spatial_trunk, const real_t* pooled_feats, const real_t* main_policy_logits,
                 const real_t* main_margin_logits, const AuxTargets* d_targets) {
        run_impl(batch, spatial_trunk, pooled_feats, main_policy_logits, main_margin_logits, d_targets, false, nullptr,
                 nullptr, nullptr, nullptr);
    }

    // Forward + backward: computes all enabled auxiliary losses, populates internal parameter gradients,
    // and ACCUMULATES upstream gradients directly into (grad_spatial, grad_pooled, grad_main_policy,
    // grad_main_margin). Any null upstream grad pointer is safely skipped.
    void forward_backward(int batch, const real_t* spatial_trunk, const real_t* pooled_feats,
                          const real_t* main_policy_logits, const real_t* main_margin_logits,
                          const AuxTargets* d_targets, real_t* grad_spatial, real_t* grad_pooled,
                          real_t* grad_main_policy, real_t* grad_main_margin) {
        run_impl(batch, spatial_trunk, pooled_feats, main_policy_logits, main_margin_logits, d_targets, true,
                 grad_spatial, grad_pooled, grad_main_policy, grad_main_margin);
    }

    // Update train-only auxiliary parameters with AdamW. Skips disabled heads completely.
    void step(float learning_rate) {
        const uint8_t mask = active_param_mask();
        if (mask == 0) return;
        const real_t b1 = real_t(cfg_.beta1), b2 = real_t(cfg_.beta2);
        detail::HeadRates rates{};
        for (int h = 0; h < detail::HEADS; h++) {
            if (!(mask >> h & 1)) continue;
            steps_[h]++;
            rates.lr[h] = real_t(cfg_.warming >> h & 1 ? cfg_.warmup_lr : learning_rate);
            rates.debias1[h] = real_t(1.0 - std::pow(double(cfg_.beta1), double(steps_[h])));
            rates.debias2[h] = real_t(1.0 - std::pow(double(cfg_.beta2), double(steps_[h])));
        }
        LAUNCH(blocks_of(Offsets::TOTAL, detail::THREADS), detail::THREADS, detail::k_aux_adamw, d_params_, d_mu_,
               d_nu_, d_grads_, d_head_bits_, d_has_decay_, mask, Offsets::TOTAL, real_t(cfg_.weight_decay),
               b1, b2, real_t(cfg_.eps), rates);
    }

    // Copy per-head loss scalars from GPU to host (synchronizes stream).
    AuxLosses read_losses() const {
        const std::vector<double> v = to_host(d_head_losses_, detail::NUM_LOSS_SLOTS + 1);
        AuxLosses out;
        out.soft_policy = v[detail::SLOT_SOFT_POLICY];
        out.opp_reply = v[detail::SLOT_OPP_REPLY];
        out.optimistic_policy = v[detail::SLOT_OPTIMISTIC];
        out.ownership = v[detail::SLOT_OWNERSHIP];
        out.short_value = v[detail::SLOT_SHORT_VALUE];
        out.short_value_early = v[detail::SLOT_SHORT_VALUE_EARLY];
        out.wdl = v[detail::SLOT_WDL];
        out.teacher_policy_kl = v[detail::SLOT_TEACHER_POLICY_KL];
        out.teacher_margin_kl = v[detail::SLOT_TEACHER_MARGIN_KL];
        out.total_weighted = v[detail::NUM_LOSS_SLOTS];
        return out;
    }

  private:
    uint8_t active_param_mask() const {
        uint8_t m = 0;
        if (cfg_.w_soft_policy > 0.0f && !cfg_.soft_policy_share_main) m |= detail::BIT_SOFT_POLICY;
        if (cfg_.w_opp_reply > 0.0f) m |= detail::BIT_OPP_REPLY;
        if (cfg_.w_optimistic_policy > 0.0f) m |= detail::BIT_OPTIMISTIC;
        if (cfg_.w_ownership > 0.0f) m |= detail::BIT_OWNERSHIP;
        if (cfg_.w_short_value > 0.0f || cfg_.w_short_value_early > 0.0f) m |= detail::BIT_SHORT_VALUE;
        if (cfg_.w_wdl > 0.0f) m |= detail::BIT_WDL;
        return m;
    }

    void run_spatial_policy_head(int mode, int w_sq_off, int w_pass_off, int b_pass_off, int loss_slot, float weight,
                                 int batch, const real_t* spatial_trunk, const real_t* pooled_feats,
                                 const AuxTargets* d_targets, bool do_backward, real_t* grad_spatial,
                                 real_t* grad_pooled) {
        const real_t* w_sq = d_params_ + w_sq_off;
        const real_t* w_pass = d_params_ + w_pass_off;
        const real_t* b_pass = d_params_ + b_pass_off;

        blas_.gemm('T', 'N', 1, batch * 64, C, w_sq, C, spatial_trunk, C, buf_sq_, real_t(0));
        if (pooled_feats) {
            blas_.gemm('T', 'N', 1, batch, P, w_pass, P, pooled_feats, P, buf_pass_, real_t(0));
        }

        const real_t scale = real_t(weight) / real_t(batch);
        real_t* slot_losses = d_sample_losses_ + size_t(loss_slot) * max_batch_;
        LAUNCH(blocks_of(batch, detail::THREADS), detail::THREADS, detail::k_spatial_policy_loss, mode, buf_sq_,
               pooled_feats ? buf_pass_ : nullptr, b_pass, d_targets, batch, scale, do_backward ? buf_dsq_ : nullptr,
               do_backward ? buf_dpass_ : nullptr, slot_losses);

        if (!do_backward) return;
        blas_.gemm('N', 'T', C, 1, batch * 64, spatial_trunk, C, buf_dsq_, 1, d_grads_ + w_sq_off, real_t(0));
        if (grad_spatial) {
            blas_.gemm('N', 'N', C, batch * 64, 1, w_sq, C, buf_dsq_, 1, grad_spatial, real_t(1));
        }
        if (pooled_feats) {
            blas_.gemm('N', 'T', P, 1, batch, pooled_feats, P, buf_dpass_, 1, d_grads_ + w_pass_off, real_t(0));
            if (grad_pooled) {
                blas_.gemm('N', 'N', P, batch, 1, w_pass, P, buf_dpass_, 1, grad_pooled, real_t(1));
            }
        }
        LAUNCH(1, detail::THREADS, detail::k_reduce_cols, buf_dpass_, batch, 1, d_grads_ + b_pass_off);
    }

    void run_impl(int batch, const real_t* spatial_trunk, const real_t* pooled_feats, const real_t* main_policy_logits,
                  const real_t* main_margin_logits, const AuxTargets* d_targets, bool do_backward, real_t* grad_spatial,
                  real_t* grad_pooled, real_t* grad_main_policy, real_t* grad_main_margin) {
        if (batch < 0 || batch > max_batch_) throw std::invalid_argument("AuxHeadBank: invalid batch size");
        if (do_backward) {
            CHECK_CUDA(cudaMemsetAsync(d_grads_, 0, size_t(Offsets::TOTAL) * sizeof(real_t), stream()));
        }
        if (batch == 0) {
            CHECK_CUDA(cudaMemsetAsync(d_head_losses_, 0, size_t(detail::NUM_LOSS_SLOTS + 1) * sizeof(double), stream()));
            return;
        }

        uint16_t slot_mask = 0;
        detail::LossWeights lw{};
        auto up = [&](uint8_t head, real_t* grad) { return cfg_.warming & head ? nullptr : grad; };

        // Head 1: Soft policy head (separate train-only head or shared main policy logits)
        if (cfg_.w_soft_policy > 0.0f) {
            slot_mask |= uint16_t(1u << detail::SLOT_SOFT_POLICY);
            lw.w[detail::SLOT_SOFT_POLICY] = double(cfg_.w_soft_policy);
            if (cfg_.soft_policy_share_main) {
                const real_t scale = real_t(cfg_.w_soft_policy) / real_t(batch);
                LAUNCH(blocks_of(batch, detail::THREADS), detail::THREADS, detail::k_soft_policy_main,
                       main_policy_logits, d_targets, batch, scale, do_backward ? grad_main_policy : nullptr,
                       d_sample_losses_ + size_t(detail::SLOT_SOFT_POLICY) * max_batch_);
            } else {
                run_spatial_policy_head(0, Offsets::soft_w_sq, Offsets::soft_w_pass, Offsets::soft_b_pass,
                                        detail::SLOT_SOFT_POLICY, cfg_.w_soft_policy, batch, spatial_trunk,
                                        pooled_feats, d_targets, do_backward, up(detail::BIT_SOFT_POLICY, grad_spatial),
                                        up(detail::BIT_SOFT_POLICY, grad_pooled));
            }
        }

        // Head 2: Opponent's-reply policy head
        if (cfg_.w_opp_reply > 0.0f) {
            slot_mask |= uint16_t(1u << detail::SLOT_OPP_REPLY);
            lw.w[detail::SLOT_OPP_REPLY] = double(cfg_.w_opp_reply);
            run_spatial_policy_head(1, Offsets::opp_w_sq, Offsets::opp_w_pass, Offsets::opp_b_pass,
                                    detail::SLOT_OPP_REPLY, cfg_.w_opp_reply, batch, spatial_trunk, pooled_feats,
                                    d_targets, do_backward, up(detail::BIT_OPP_REPLY, grad_spatial),
                                        up(detail::BIT_OPP_REPLY, grad_pooled));
        }

        // Head 3: Optimistic policy head
        if (cfg_.w_optimistic_policy > 0.0f) {
            slot_mask |= uint16_t(1u << detail::SLOT_OPTIMISTIC);
            lw.w[detail::SLOT_OPTIMISTIC] = double(cfg_.w_optimistic_policy);
            run_spatial_policy_head(2, Offsets::opt_w_sq, Offsets::opt_w_pass, Offsets::opt_b_pass,
                                    detail::SLOT_OPTIMISTIC, cfg_.w_optimistic_policy, batch, spatial_trunk,
                                    pooled_feats, d_targets, do_backward, up(detail::BIT_OPTIMISTIC, grad_spatial),
                                        up(detail::BIT_OPTIMISTIC, grad_pooled));
        }

        // Head 4: Ownership head (B, 64, C) -> (B, 64, 3)
        if (cfg_.w_ownership > 0.0f) {
            slot_mask |= uint16_t(1u << detail::SLOT_OWNERSHIP);
            lw.w[detail::SLOT_OWNERSHIP] = double(cfg_.w_ownership);
            const real_t* w_own = d_params_ + Offsets::own_w;
            const real_t* b_own = d_params_ + Offsets::own_b;
            blas_.gemm('T', 'N', 3, batch * 64, C, w_own, C, spatial_trunk, C, buf_own_, real_t(0));
            const real_t scale = real_t(cfg_.w_ownership) / real_t(batch);
            LAUNCH(blocks_of(batch, detail::THREADS), detail::THREADS, detail::k_ownership_loss, buf_own_, b_own,
                   d_targets, batch, cfg_.ownership_mask_empty, scale, do_backward ? buf_down_ : nullptr,
                   d_sample_losses_ + size_t(detail::SLOT_OWNERSHIP) * max_batch_);
            if (do_backward) {
                blas_.gemm('N', 'T', C, 3, batch * 64, spatial_trunk, C, buf_down_, 3, d_grads_ + Offsets::own_w,
                           real_t(0));
                if (up(detail::BIT_OWNERSHIP, grad_spatial)) {
                    blas_.gemm('N', 'N', C, batch * 64, 3, w_own, C, buf_down_, 3, grad_spatial, real_t(1));
                }
                LAUNCH(3, detail::THREADS, detail::k_reduce_cols, buf_down_, batch * 64, 3, d_grads_ + Offsets::own_b);
            }
        }

        // Head 5: Short-term value MLP (B, P) -> H (SiLU) -> 2 (search_value, early_search_value)
        if (cfg_.w_short_value > 0.0f || cfg_.w_short_value_early > 0.0f) {
            if (cfg_.w_short_value > 0.0f) {
                slot_mask |= uint16_t(1u << detail::SLOT_SHORT_VALUE);
                lw.w[detail::SLOT_SHORT_VALUE] = double(cfg_.w_short_value);
            }
            if (cfg_.w_short_value_early > 0.0f) {
                slot_mask |= uint16_t(1u << detail::SLOT_SHORT_VALUE_EARLY);
                lw.w[detail::SLOT_SHORT_VALUE_EARLY] = double(cfg_.w_short_value_early);
            }
            const real_t* w1 = d_params_ + Offsets::sv_w1;
            const real_t* b1 = d_params_ + Offsets::sv_b1;
            const real_t* w2 = d_params_ + Offsets::sv_w2;
            const real_t* b2 = d_params_ + Offsets::sv_b2;

            blas_.gemm('T', 'N', H, batch, P, w1, P, pooled_feats, P, buf_pre1_, real_t(0));
            LAUNCH(blocks_of(size_t(batch) * H, detail::THREADS), detail::THREADS, detail::k_add_bias_silu, buf_pre1_,
                   b1, buf_act1_, batch, H);
            blas_.gemm('T', 'N', 2, batch, H, w2, H, buf_act1_, H, buf_sv_out_, real_t(0));

            const real_t g_main = cfg_.w_short_value > 0.0f ? real_t(cfg_.w_short_value) / real_t(batch) : real_t(0);
            const real_t g_early =
                cfg_.w_short_value_early > 0.0f ? real_t(cfg_.w_short_value_early) / real_t(batch) : real_t(0);
            LAUNCH(blocks_of(batch, detail::THREADS), detail::THREADS, detail::k_short_value_loss, buf_sv_out_, b2,
                   d_targets, batch, real_t(cfg_.short_value_scale), real_t(cfg_.short_value_huber_delta),
                   cfg_.short_value_use_mse, g_main, g_early, do_backward ? buf_dsv_out_ : nullptr,
                   d_sample_losses_ + size_t(detail::SLOT_SHORT_VALUE) * max_batch_,
                   d_sample_losses_ + size_t(detail::SLOT_SHORT_VALUE_EARLY) * max_batch_);
            if (do_backward) {
                LAUNCH(2, detail::THREADS, detail::k_reduce_cols, buf_dsv_out_, batch, 2, d_grads_ + Offsets::sv_b2);
                blas_.gemm('N', 'T', H, 2, batch, buf_act1_, H, buf_dsv_out_, 2, d_grads_ + Offsets::sv_w2, real_t(0));
                blas_.gemm('N', 'N', H, batch, 2, w2, H, buf_dsv_out_, 2, buf_dact1_, real_t(0));
                LAUNCH(blocks_of(size_t(batch) * H, detail::THREADS), detail::THREADS, detail::k_silu_back, buf_pre1_,
                       buf_dact1_, batch, H);
                LAUNCH(H, detail::THREADS, detail::k_reduce_cols, buf_dact1_, batch, H, d_grads_ + Offsets::sv_b1);
                blas_.gemm('N', 'T', P, H, batch, pooled_feats, P, buf_dact1_, H, d_grads_ + Offsets::sv_w1, real_t(0));
                if (up(detail::BIT_SHORT_VALUE, grad_pooled)) {
                    blas_.gemm('N', 'N', P, batch, H, w1, P, buf_dact1_, H, grad_pooled, real_t(1));
                }
            }
        }

        // Head 6a: Auxiliary WDL head (B, P) -> (B, 3)
        if (cfg_.w_wdl > 0.0f) {
            slot_mask |= uint16_t(1u << detail::SLOT_WDL);
            lw.w[detail::SLOT_WDL] = double(cfg_.w_wdl);
            const real_t* w_wdl = d_params_ + Offsets::wdl_w;
            const real_t* b_wdl = d_params_ + Offsets::wdl_b;
            blas_.gemm('T', 'N', 3, batch, P, w_wdl, P, pooled_feats, P, buf_wdl_, real_t(0));
            const real_t scale = real_t(cfg_.w_wdl) / real_t(batch);
            LAUNCH(blocks_of(batch, detail::THREADS), detail::THREADS, detail::k_wdl_loss, buf_wdl_, b_wdl, d_targets,
                   batch, scale, do_backward ? buf_dwdl_ : nullptr,
                   d_sample_losses_ + size_t(detail::SLOT_WDL) * max_batch_);
            if (do_backward) {
                LAUNCH(3, detail::THREADS, detail::k_reduce_cols, buf_dwdl_, batch, 3, d_grads_ + Offsets::wdl_b);
                blas_.gemm('N', 'T', P, 3, batch, pooled_feats, P, buf_dwdl_, 3, d_grads_ + Offsets::wdl_w, real_t(0));
                if (up(detail::BIT_WDL, grad_pooled)) {
                    blas_.gemm('N', 'N', P, batch, 3, w_wdl, P, buf_dwdl_, 3, grad_pooled, real_t(1));
                }
            }
        }

        // Head 6b: Soft teacher policy KL distillation (zero extra params, directly on main_policy_logits)
        if (cfg_.w_teacher_policy_kl > 0.0f) {
            slot_mask |= uint16_t(1u << detail::SLOT_TEACHER_POLICY_KL);
            lw.w[detail::SLOT_TEACHER_POLICY_KL] = double(cfg_.w_teacher_policy_kl);
            const real_t scale = real_t(cfg_.w_teacher_policy_kl) / real_t(batch);
            LAUNCH(blocks_of(batch, detail::THREADS), detail::THREADS, detail::k_teacher_policy_kl, main_policy_logits,
                   d_targets, batch, real_t(cfg_.teacher_policy_temp), scale, do_backward ? grad_main_policy : nullptr,
                   d_sample_losses_ + size_t(detail::SLOT_TEACHER_POLICY_KL) * max_batch_);
        }

        // Head 6c: Soft teacher 65-bin margin KL distillation (zero extra params, directly on main_margin_logits)
        if (cfg_.w_teacher_margin_kl > 0.0f) {
            slot_mask |= uint16_t(1u << detail::SLOT_TEACHER_MARGIN_KL);
            lw.w[detail::SLOT_TEACHER_MARGIN_KL] = double(cfg_.w_teacher_margin_kl);
            const real_t scale = real_t(cfg_.w_teacher_margin_kl) / real_t(batch);
            LAUNCH(blocks_of(batch, detail::THREADS), detail::THREADS, detail::k_teacher_margin_kl, main_margin_logits,
                   d_targets, batch, real_t(cfg_.teacher_margin_temp), scale, do_backward ? grad_main_margin : nullptr,
                   d_sample_losses_ + size_t(detail::SLOT_TEACHER_MARGIN_KL) * max_batch_);
        }

        // Reduce per-head losses and total weighted loss on GPU (no host sync)
        LAUNCH(detail::NUM_LOSS_SLOTS, detail::THREADS, detail::k_mean_losses, d_sample_losses_, max_batch_, batch,
               slot_mask, d_head_losses_);
        LAUNCH(1, 1, detail::k_total_loss, d_head_losses_, lw);
    }

    const int max_batch_;
    AuxConfig cfg_;
    int64_t steps_[detail::HEADS] = {};  // of each HeadBit's head
    Blas blas_;

    real_t *d_params_, *d_grads_, *d_mu_, *d_nu_;
    uint8_t *d_head_bits_, *d_has_decay_;

    // Shared scratch buffers
    real_t *buf_sq_, *buf_pass_, *buf_dsq_, *buf_dpass_;
    real_t *buf_own_, *buf_down_;
    real_t *buf_pre1_, *buf_act1_, *buf_dact1_, *buf_sv_out_, *buf_dsv_out_;
    real_t *buf_wdl_, *buf_dwdl_;

    real_t* d_sample_losses_;
    double* d_head_losses_;
};

}  // namespace othello::distill
