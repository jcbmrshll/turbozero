// Fast GPU offline fine-tuner for Othello ray networks.
// Supports arbitrary value-target mixing (Q1), PCR vs no-PCR subsampling (Q2),
// and hard-subset or soft-weighted sampling with optional policy/value decoupling (Q3).
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <map>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include "../../../core/clock.h"
#include "../../../core/files.h"
#include "../../../core/replay.cuh"
#include "../../../core/trainer.cuh"
#include "../12x128/margin.cuh"
#include "../engine_score.cuh"
#include "record.h"

namespace othello::offline {

struct OfflineSample {
    Othello::Input input;
    float policy[Othello::ACTIONS];
    uint8_t legal[9];
    uint8_t mix_mode;       // 0 = distribution mix, 1 = scalar mix
    int8_t outcome_margin;  // exact even margin [-64, 64]
    uint8_t _pad;
    float alt_value;        // search / TD(lambda) / k-step / clamped target
    float alt_share;        // blend weight in [0, 1]
    float policy_weight;    // per-sample policy loss multiplier
    float margin_weight;    // per-sample margin loss multiplier

    HD bool is_legal(int a) const { return (legal[a / 8] >> (a % 8)) & 1; }
};

namespace detail {
constexpr int THREADS = 256;

__device__ inline real_t offline_policy_loss(const real_t* logits, const OfflineSample& s, real_t* grad) {
    real_t most = -INFINITY, total = 0, loss = 0;
    for (int a = 0; a < Othello::ACTIONS; a++)
        if (s.is_legal(a)) most = fmax(most, logits[a]);
    for (int a = 0; a < Othello::ACTIONS; a++)
        if (s.is_legal(a)) total += exp(logits[a] - most);
    const real_t w = real_t(s.policy_weight);
    for (int a = 0; a < Othello::ACTIONS; a++) {
        grad[a] = 0;
        if (!s.is_legal(a)) continue;
        loss -= s.policy[a] * (logits[a] - most - log(total));
        grad[a] = w * (exp(logits[a] - most) / total - s.policy[a]);
    }
    return w * loss;
}

__device__ inline real_t offline_margin_loss(const real_t* logits, const OfflineSample& s, real_t* grad) {
    constexpr int OUTPUTS = othello::MARGINS;
    real_t most = logits[0], total = 0;
    for (int i = 1; i < OUTPUTS; i++) most = fmax(most, logits[i]);
    for (int i = 0; i < OUTPUTS; i++) total += exp(logits[i] - most);
    const real_t w = real_t(s.margin_weight);
    const real_t share = real_t(s.alt_share);
    if (s.mix_mode == 1 && share > 0) {
        // Scalar mix: interpolate scalar margin first, then two-bin encode
        const real_t y = (1 - share) * real_t(s.outcome_margin) + share * real_t(s.alt_value);
        const real_t pos = fmin(fmax((y + 64) / 2, real_t(0)), real_t(OUTPUTS - 1));
        const int below = min(int(pos), OUTPUTS - 2);
        const real_t over = pos - below;
        for (int i = 0; i < OUTPUTS; i++) grad[i] = exp(logits[i] - most) / total;
        grad[below] -= (1 - over);
        grad[below + 1] -= over;
        for (int i = 0; i < OUTPUTS; i++) grad[i] *= w;
        return w * (log(total) - ((1 - over) * (logits[below] - most) + over * (logits[below + 1] - most)));
    }
    // Distribution mix: (1 - share) * one_hot(z) + share * two_bin(alt_value)
    const int margin = (int(s.outcome_margin) + 64) / 2;
    for (int i = 0; i < OUTPUTS; i++) grad[i] = exp(logits[i] - most) / total - (i == margin) * (1 - share);
    real_t loss = log(total) - (1 - share) * (logits[margin] - most);
    if (share > 0) {
        const real_t pos = fmin(fmax((real_t(s.alt_value) + 64) / 2, real_t(0)), real_t(OUTPUTS - 1));
        const int below = min(int(pos), OUTPUTS - 2);
        const real_t over = pos - below;
        grad[below] -= share * (1 - over);
        grad[below + 1] -= share * over;
        loss -= share * ((1 - over) * (logits[below] - most) + over * (logits[below + 1] - most));
    }
    for (int i = 0; i < OUTPUTS; i++) grad[i] *= w;
    return w * loss;
}

__global__ void k_offline_inputs(const OfflineSample* samples, int count, Othello::Input* inputs) {
    const int n = blockIdx.x * THREADS + threadIdx.x;
    if (n < count) inputs[n] = samples[n].input;
}

__global__ void k_offline_losses(const OfflineSample* samples, int count, const real_t* policy_out,
                                 const real_t* margin_out, real_t policy_w, real_t margin_w, real_t* policy_grad,
                                 real_t* margin_grad, real_t* losses, real_t* margin_err) {
    const int n = blockIdx.x * THREADS + threadIdx.x;
    if (n >= count) return;
    const OfflineSample& s = samples[n];
    real_t* pg = policy_grad + size_t(n) * Othello::ACTIONS;
    real_t* mg = margin_grad + size_t(n) * othello::MARGINS;
    const real_t* po = policy_out + size_t(n) * Othello::ACTIONS;
    const real_t* mo = margin_out + size_t(n) * othello::MARGINS;
    const real_t pl = offline_policy_loss(po, s, pg);
    const real_t ml = offline_margin_loss(mo, s, mg);
    for (int a = 0; a < Othello::ACTIONS; a++) pg[a] *= policy_w / count;
    for (int i = 0; i < othello::MARGINS; i++) mg[i] *= margin_w / count;
    losses[size_t(n) * 2] = pl;
    losses[size_t(n) * 2 + 1] = ml;
    margin_err[n] = fabs(Margin::value(mo) - real_t(s.outcome_margin));
}

__device__ inline void copy_turned(const OfflineSample& from, OfflineSample& to, int symmetry) {
    to.input = Othello::turn(from.input, symmetry);
    to.mix_mode = from.mix_mode;
    to.outcome_margin = from.outcome_margin;
    to._pad = 0;
    to.alt_value = from.alt_value;
    to.alt_share = from.alt_share;
    to.policy_weight = from.policy_weight;
    to.margin_weight = from.margin_weight;
    for (uint8_t& eight : to.legal) eight = 0;
    for (int a = 0; a < Othello::ACTIONS; a++) {
        const int turned = Othello::turn_action(a, symmetry);
        to.policy[turned] = from.policy[a];
        to.legal[turned / 8] |= from.is_legal(a) << (turned % 8);
    }
}

__global__ void k_draw_uniform(const OfflineSample* rows, uint32_t size, uint64_t key, int count, OfflineSample* out) {
    const int n = blockIdx.x * replay::THREADS + threadIdx.x;
    if (n >= count) return;
    const uint32_t idx = replay::shuffled(uint32_t(n), size, key);
    const int symmetry = int(replay::mix(key, 6, uint32_t(n)) % Othello::SYMMETRIES);
    copy_turned(rows[idx], out[n], symmetry);
}

__global__ void k_draw_weighted(const OfflineSample* rows, const double* cdf, uint32_t size, uint64_t key, int count,
                                OfflineSample* out) {
    const int n = blockIdx.x * replay::THREADS + threadIdx.x;
    if (n >= count) return;
    const uint64_t bits = replay::mix(key, 0, uint32_t(n));
    const double u = double(bits >> 11) * 0x1p-53;  // [0, 1)
    uint32_t lo = 0, hi = size - 1;
    while (lo < hi) {
        const uint32_t mid = lo + ((hi - lo) >> 1);
        if (cdf[mid] <= u) lo = mid + 1;
        else hi = mid;
    }
    const int symmetry = int(replay::mix(key, 6, uint32_t(n)) % Othello::SYMMETRIES);
    copy_turned(rows[lo], out[n], symmetry);
}

static __global__ void k_reduce_losses(const real_t* losses, const real_t* err, int count, double* out) {
    const int which = blockIdx.x;  // 0: policy_loss, 1: margin_loss, 2: margin_err
    double sum = 0;
    for (int i = threadIdx.x; i < count; i += THREADS)
        sum += which < 2 ? double(losses[size_t(i) * 2 + which]) : double(err[i]);
    if (block_sum<THREADS>(sum)) out[which] = sum / count;
}

}  // namespace detail

// Extended engine evaluator: all standard engine_* metrics plus slope-rescaled MAE, raw policy
// entropy, and hard-vs-ordinary slices defined by the frozen base checkpoint's errors.
template <class N>
class ExtendedEngineScore {
  public:
    explicit ExtendedEngineScore(const std::vector<ScoredPosition>& positions)
        : positions(positions), after(positions.size()), hard_val(positions.size()), hard_pol(positions.size()) {
        for (const ScoredPosition& p : positions) all.push_back(p.input);
        for (size_t i = 0, ahead = 0; i < positions.size() && ahead < LOOKED_AHEAD; i++) {
            const Othello::State from = Othello::position(positions[i].input.me, positions[i].input.opp, 0);
            if (__builtin_popcountll(from.moves) < 2) continue;
            after[i] = int(all.size()), ahead++;
            for (int a = 0; a < 64; a++) {
                Othello::State to = from;
                if (Othello::legal(from, a)) Othello::play(to, a), all.push_back(Othello::input(to));
            }
        }
    }

    // Call once on the base checkpoint to define the top-10% hard-value and hard-policy slices.
    void calibrate_hard_slices(const real_t* weights, Statistics stats, Metrics& metrics) {
        const auto host = answers(weights, stats, all);
        std::vector<double> val_errs(positions.size()), pol_regs(positions.size());
        std::vector<EngineRow> rows;
        rows.reserve(positions.size());
        for (size_t i = 0; i < positions.size(); i++) {
            rows.push_back(engine_row(positions[i], host[i], Margin::CLEAR_WIN, after[i] ? &host[after[i]] : nullptr));
            val_errs[i] = rows[i].metrics[MARGIN_MAE].sum;
            pol_regs[i] = rows[i].metrics[EXP_REGRET].sum;
        }
        auto top10_cutoff = [](std::vector<double> v) {
            const size_t k = v.size() * 9 / 10;
            std::nth_element(v.begin(), v.begin() + k, v.end());
            return v[k];
        };
        const double val_cut = top10_cutoff(val_errs), pol_cut = top10_cutoff(pol_regs);
        for (size_t i = 0; i < positions.size(); i++) {
            hard_val[i] = val_errs[i] >= val_cut;
            hard_pol[i] = pol_regs[i] >= pol_cut;
        }
        calibrated = true;
        score_from_host(host, rows, metrics);
    }

    void operator()(const real_t* weights, Statistics stats, Metrics& metrics) {
        const auto host = answers(weights, stats, all);
        std::vector<EngineRow> rows;
        rows.reserve(positions.size());
        for (size_t i = 0; i < positions.size(); i++)
            rows.push_back(engine_row(positions[i], host[i], Margin::CLEAR_WIN, after[i] ? &host[after[i]] : nullptr));
        score_from_host(host, rows, metrics);
    }

  private:
    void score_from_host(const std::vector<Evaluation<Othello>>& host, const std::vector<EngineRow>& rows,
                         Metrics& metrics) const {
        add_engine_metrics(rows, metrics);
        // Fit OLS best = a * margin + b to compute slope-rescaled MAE
        double n = 0, sx = 0, sy = 0, sxx = 0, sxy = 0, ent_sum = 0;
        for (size_t i = 0; i < rows.size(); i++) {
            n += 1.0, sx += rows[i].margin, sy += rows[i].best;
            sxx += rows[i].margin * rows[i].margin, sxy += rows[i].margin * rows[i].best;
            // Policy entropy on legal moves
            int top = -1;
            for (int a = 0; a < 64; a++)
                if (positions[i].scores[a] != ScoredPosition::ILLEGAL && (top < 0 || host[i].logits[a] > host[i].logits[top]))
                    top = a;
            double z = 0, ent = 0;
            for (int a = 0; a < 64; a++)
                if (positions[i].scores[a] != ScoredPosition::ILLEGAL) z += exp(double(host[i].logits[a]) - host[i].logits[top]);
            for (int a = 0; a < 64; a++)
                if (positions[i].scores[a] != ScoredPosition::ILLEGAL) {
                    const double p = exp(double(host[i].logits[a]) - host[i].logits[top]) / z;
                    if (p > 0) ent -= p * log(p);
                }
            ent_sum += ent;
        }
        const double mx = sx / n, my = sy / n, denom = sxx - n * mx * mx;
        const double a = denom > 0 ? (sxy - n * mx * my) / denom : 1.0;
        const double b = my - a * mx;
        double rescaled_all = 0;
        for (const EngineRow& r : rows) rescaled_all += fabs(a * r.margin + b - r.best);
        metrics["engine_margin_mae_rescaled"] = rescaled_all / n;
        metrics["engine_margin_ols_a"] = a;
        metrics["engine_policy_entropy"] = ent_sum / n;
        if (!calibrated) return;

        double hv_mae = 0, hv_res = 0, ov_mae = 0, ov_res = 0;
        int hv_n = 0, ov_n = 0;
        double hp_top1 = 0, hp_reg = 0, hp_ereg = 0, op_top1 = 0, op_reg = 0, op_ereg = 0;
        int hp_n = 0, op_n = 0;
        for (size_t i = 0; i < rows.size(); i++) {
            const double mae = rows[i].metrics[MARGIN_MAE].sum;
            const double res = fabs(a * rows[i].margin + b - rows[i].best);
            if (hard_val[i]) hv_mae += mae, hv_res += res, hv_n++;
            else ov_mae += mae, ov_res += res, ov_n++;
            if (hard_pol[i])
                hp_top1 += rows[i].metrics[TOP1].sum, hp_reg += rows[i].metrics[REGRET].sum,
                    hp_ereg += rows[i].metrics[EXP_REGRET].sum, hp_n++;
            else
                op_top1 += rows[i].metrics[TOP1].sum, op_reg += rows[i].metrics[REGRET].sum,
                    op_ereg += rows[i].metrics[EXP_REGRET].sum, op_n++;
        }
        if (hv_n) {
            metrics["engine_hard_val_mae"] = hv_mae / hv_n;
            metrics["engine_hard_val_mae_rescaled"] = hv_res / hv_n;
        }
        if (ov_n) {
            metrics["engine_ord_val_mae"] = ov_mae / ov_n;
            metrics["engine_ord_val_mae_rescaled"] = ov_res / ov_n;
        }
        if (hp_n) {
            metrics["engine_hard_pol_top1"] = hp_top1 / hp_n;
            metrics["engine_hard_pol_regret"] = hp_reg / hp_n;
            metrics["engine_hard_pol_exp_regret"] = hp_ereg / hp_n;
        }
        if (op_n) {
            metrics["engine_ord_pol_top1"] = op_top1 / op_n;
            metrics["engine_ord_pol_regret"] = op_reg / op_n;
            metrics["engine_ord_pol_exp_regret"] = op_ereg / op_n;
        }
    }

    const std::vector<ScoredPosition> positions;
    std::vector<Othello::Input> all;
    std::vector<int> after;
    std::vector<uint8_t> hard_val, hard_pol;
    bool calibrated = false;
    Answers<Othello, N, GameHeads> answers;
};

struct TrainConfig {
    std::string dataset_path;
    std::string weights_path;
    std::string out_dir;
    // Data split & pool (Q2)
    int val_games = 10000;
    std::string pool = "full";  // full | noisy | all | random:<frac>
    // Q3 selection / soft weighting
    float select_base = -1.f;   // >=0: enable hard-subset selection (base random frac + top frac)
    float select_top = 0.f;     // fraction of total moves picked by top metric (from non-base moves)
    std::string select_metric = "fast_shift";  // or fast_combo / search_combo
    bool select_before_solve = true;
    float picked_policy_weight = 1.f;
    float picked_margin_weight = 1.f;
    std::string weight_metric;  // non-empty: soft weighted sampling w = clamp(1 + scale * (m/mean)^power, 1, cap)
    float weight_scale = 0.f;
    float weight_power = 1.f;
    float weight_cap = 10.f;
    // Q1 value target mixing
    std::string q_mode = "self";       // self | td:<lam> | td_full:<lam> | kstep:<k> | clamp:<d> | raw
    std::string share_mode = "none";   // none | const:<a> | ramp:<m>:<lo>:<hi> | even:<m>:<lo>:<hi>:<q>
    std::string mix_mode = "dist";     // dist | scalar
    // Optimization
    int epochs = 60;
    int steps_per_epoch = 64;
    int batch = 4096;
    float lr = 5e-4f;
    float lr_min = 5e-5f;
    int warmup_steps = 128;
    std::string lr_schedule = "cosine";  // cosine | const
    float weight_decay = 0.25f;
    float head_weight_decay = 0.15f;
    float policy_weight = 1.f;
    float margin_weight = 0.5f;
    float average_epochs = 8.f;
    int statistics_batches = 64;
    int seed = 1;
    bool eval_every_epoch = true;
    int eval_every = 1;  // set >1 to speed up long runs
};

inline float lr_at_step(const TrainConfig& cfg, int64_t step, int64_t total_steps) {
    if (cfg.warmup_steps > 0 && step < cfg.warmup_steps)
        return cfg.lr * float(step + 1) / float(cfg.warmup_steps);
    if (cfg.lr_schedule == "const" || total_steps <= cfg.warmup_steps + 1) return cfg.lr;
    if (cfg.lr_schedule == "cosine") {
        const double t = std::clamp(double(step - cfg.warmup_steps) / double(total_steps - cfg.warmup_steps - 1), 0.0, 1.0);
        return float(cfg.lr_min + 0.5 * (cfg.lr - cfg.lr_min) * (1.0 + std::cos(3.14159265358979323846 * t)));
    }
    throw std::runtime_error("unknown lr_schedule: " + cfg.lr_schedule);
}

// Build training and validation sample lists from a loaded Dataset.
struct BuiltSplit {
    std::vector<OfflineSample> train;
    std::vector<double> train_cdf;  // empty if uniform
    std::vector<MoveRecord> val;
    size_t picked_count = 0;
    double mean_alt_share = 0.0;
};

inline BuiltSplit build_split(const Dataset& ds, const TrainConfig& cfg) {
    BuiltSplit out;
    const auto spans = game_spans(ds.moves);
    const uint64_t total_games = ds.header.games;
    const uint64_t train_game_limit = total_games > uint64_t(cfg.val_games) ? total_games - uint64_t(cfg.val_games) : total_games;

    // Split moves by game_id (always deterministic, independent of write order)
    std::vector<size_t> train_indices;
    std::vector<size_t> train_span_idx;
    std::vector<uint8_t> is_picked;
    Random rng{uint64_t(cfg.seed) * 0x9e3779b97f4a7c15ULL ^ 0x123456789abcdef0ULL};

    auto make_sample = [&](size_t span_i, size_t idx, bool picked) {
        const MoveRecord& r = ds.moves[idx];
        OfflineSample s{};
        s.input = r.input;
        memcpy(s.policy, r.policy, sizeof(s.policy));
        memcpy(s.legal, r.legal, sizeof(s.legal));
        s.mix_mode = (cfg.mix_mode == "scalar") ? 1 : 0;
        s.outcome_margin = r.outcome_margin;
        s.alt_share = compute_share(r, cfg.share_mode);
        s.alt_value = s.alt_share > 0.f ? compute_alt_value(ds.moves, spans[span_i].start, spans[span_i].end, idx, cfg.q_mode) : 0.f;
        s.policy_weight = picked ? cfg.picked_policy_weight : 1.f;
        s.margin_weight = picked ? cfg.picked_margin_weight : 1.f;
        return s;
    };

    // Collect validation moves (full or noisy moves from held-out games, up to 16384)
    for (const GameSpan& sp : spans) {
        if (sp.game_id < train_game_limit) continue;
        for (size_t i = sp.start; i < sp.end; i++) {
            const MoveRecord& r = ds.moves[i];
            const bool keep = (cfg.pool == "noisy") ? bool(r.flags & FLAG_NOISY) : bool(r.flags & FLAG_FULL);
            if (keep && out.val.size() < 16384) out.val.push_back(r);
        }
    }

    if (cfg.select_base >= 0.f) {
        // Hard-subset selection over eligible pool (typically --pool all on no-PCR):
        // 1) Each eligible move is chosen for the random base with probability `select_base`.
        // 2) From the remaining moves (optionally excluding post-solve moves), pick the top
        //    `round(select_top * total_eligible)` by `select_metric`.
        std::vector<std::pair<size_t, size_t>> eligible;  // (span_i, idx)
        for (size_t si = 0; si < spans.size(); si++) {
            if (spans[si].game_id >= train_game_limit) continue;
            for (size_t i = spans[si].start; i < spans[si].end; i++) {
                const MoveRecord& r = ds.moves[i];
                if (cfg.pool == "full" && !(r.flags & FLAG_FULL)) continue;
                if (cfg.pool == "noisy" && !(r.flags & FLAG_NOISY)) continue;
                eligible.push_back({si, i});
            }
        }
        std::vector<std::pair<size_t, size_t>> remainder;
        for (auto [si, idx] : eligible) {
            if (rng.uniform() < cfg.select_base) {
                train_span_idx.push_back(si);
                train_indices.push_back(idx);
                is_picked.push_back(0);
            } else {
                if (!cfg.select_before_solve || !(ds.moves[idx].flags & FLAG_AFTER_SOLVE))
                    remainder.push_back({si, idx});
            }
        }
        const size_t want_top = std::min(remainder.size(), size_t(std::llround(double(eligible.size()) * cfg.select_top)));
        if (want_top > 0) {
            if (cfg.select_metric == "fast_combo" || cfg.select_metric == "search_combo") {
                const bool fast = cfg.select_metric == "fast_combo";
                std::vector<float> losses(remainder.size()), shifts(remainder.size());
                for (size_t k = 0; k < remainder.size(); k++) {
                    const MoveRecord& r = ds.moves[remainder[k].second];
                    losses[k] = fast ? r.fast_loss : r.search_loss;
                    shifts[k] = fast ? r.fast_shift : r.search_shift;
                }
                // Find equal-quantile cutoff q so that union(loss >= cut_l || shift >= cut_s) has size want_top
                auto sorted_l = losses, sorted_s = shifts;
                std::sort(sorted_l.begin(), sorted_l.end());
                std::sort(sorted_s.begin(), sorted_s.end());
                double lo = 0.0, hi = 1.0;
                for (int iter = 0; iter < 30; iter++) {
                    const double mid = 0.5 * (lo + hi);
                    const size_t qi = std::min(remainder.size() - 1, size_t(mid * double(remainder.size())));
                    const float cl = sorted_l[qi], cs = sorted_s[qi];
                    size_t cnt = 0;
                    for (size_t k = 0; k < remainder.size(); k++) cnt += (losses[k] >= cl || shifts[k] >= cs);
                    if (cnt > want_top) lo = mid;
                    else hi = mid;
                }
                const size_t qi = std::min(remainder.size() - 1, size_t(hi * double(remainder.size())));
                const float cl = sorted_l[qi], cs = sorted_s[qi];
                for (size_t k = 0; k < remainder.size(); k++) {
                    if (losses[k] >= cl || shifts[k] >= cs) {
                        train_span_idx.push_back(remainder[k].first);
                        train_indices.push_back(remainder[k].second);
                        is_picked.push_back(1);
                        out.picked_count++;
                    }
                }
            } else {
                std::vector<std::pair<float, size_t>> scored;
                scored.reserve(remainder.size());
                for (size_t k = 0; k < remainder.size(); k++)
                    scored.push_back({selection_score(ds.moves[remainder[k].second], cfg.select_metric), k});
                std::nth_element(scored.begin(), scored.begin() + want_top, scored.end(),
                                 [](const auto& a, const auto& b) { return a.first > b.first; });
                for (size_t k = 0; k < want_top; k++) {
                    const auto [si, idx] = remainder[scored[k].second];
                    train_span_idx.push_back(si);
                    train_indices.push_back(idx);
                    is_picked.push_back(1);
                    out.picked_count++;
                }
            }
        }
    } else {
        float rand_frac = -1.f;
        if (cfg.pool.starts_with("random:")) rand_frac = std::stof(cfg.pool.substr(7));
        for (size_t si = 0; si < spans.size(); si++) {
            if (spans[si].game_id >= train_game_limit) continue;
            for (size_t i = spans[si].start; i < spans[si].end; i++) {
                const MoveRecord& r = ds.moves[i];
                bool take = false;
                if (cfg.pool == "full") take = bool(r.flags & FLAG_FULL);
                else if (cfg.pool == "noisy") take = bool(r.flags & FLAG_NOISY);
                else if (cfg.pool == "all") take = true;
                else if (rand_frac >= 0.f) take = rng.uniform() < rand_frac;
                else throw std::runtime_error("unknown pool: " + cfg.pool);
                if (take) {
                    train_span_idx.push_back(si);
                    train_indices.push_back(i);
                    is_picked.push_back(0);
                }
            }
        }
    }

    out.train.reserve(train_indices.size());
    double share_sum = 0.0;
    for (size_t k = 0; k < train_indices.size(); k++) {
        out.train.push_back(make_sample(train_span_idx[k], train_indices[k], is_picked[k] != 0));
        share_sum += out.train.back().alt_share;
    }
    out.mean_alt_share = out.train.empty() ? 0.0 : share_sum / double(out.train.size());

    if (!cfg.weight_metric.empty() && cfg.weight_scale > 0.f && !out.train.empty()) {
        std::vector<double> scores(train_indices.size());
        double mean_s = 0.0;
        for (size_t k = 0; k < train_indices.size(); k++) {
            scores[k] = std::max(0.f, selection_score(ds.moves[train_indices[k]], cfg.weight_metric));
            mean_s += scores[k];
        }
        mean_s /= double(scores.size());
        const double inv_mean = mean_s > 1e-9 ? 1.0 / mean_s : 1.0;
        out.train_cdf.resize(scores.size());
        double total_w = 0.0;
        for (size_t k = 0; k < scores.size(); k++) {
            const double w = std::min(double(cfg.weight_cap), 1.0 + double(cfg.weight_scale) * std::pow(scores[k] * inv_mean, double(cfg.weight_power)));
            total_w += w;
            out.train_cdf[k] = total_w;
        }
        for (double& c : out.train_cdf) c /= total_w;
        out.train_cdf.back() = 1.0;
    }
    return out;
}

template <class N>
void eval_selfplay_val(const real_t* weights, Statistics stats, const std::vector<MoveRecord>& val,
                       Answers<Othello, N, GameHeads>& answers, Metrics& metrics) {
    if (val.empty()) return;
    std::vector<Othello::Input> inputs;
    inputs.reserve(val.size());
    for (const MoveRecord& r : val) inputs.push_back(r.input);
    const auto preds = answers(weights, stats, inputs);
    double ploss = 0, pkl = 0, mmae_z = 0, mmae_q = 0;
    for (size_t i = 0; i < val.size(); i++) {
        const MoveRecord& r = val[i];
        const float* logits = preds[i].logits;
        double most = -1e30, z = 0, ent = 0, ce = 0;
        for (int a = 0; a < Othello::ACTIONS; a++)
            if (r.is_legal(a)) most = std::max(most, double(logits[a]));
        for (int a = 0; a < Othello::ACTIONS; a++)
            if (r.is_legal(a)) z += std::exp(double(logits[a]) - most);
        const double log_z = std::log(z);
        for (int a = 0; a < Othello::ACTIONS; a++) {
            const double p = r.policy[a];
            if (!(p > 0)) continue;
            ent -= p * std::log(p);
            ce -= p * (double(logits[a]) - most - log_z);
        }
        ploss += ce;
        pkl += ce - ent;
        mmae_z += std::fabs(double(preds[i].value) - double(r.outcome_margin));
        mmae_q += std::fabs(double(preds[i].value) - double(r.search_value));
    }
    const double inv = 1.0 / double(val.size());
    metrics["val_policy_loss"] = ploss * inv;
    metrics["val_policy_kl"] = pkl * inv;
    metrics["val_margin_mae_z"] = mmae_z * inv;
    metrics["val_margin_mae_q"] = mmae_q * inv;
}

template <class N>
int train_offline(const TrainConfig& cfg) {
    const double t0 = seconds_now();
    std::filesystem::create_directories(cfg.out_dir + "/weights");
    printf("loading dataset %s ...\n", cfg.dataset_path.c_str()), fflush(stdout);
    const Dataset ds = read_dataset(cfg.dataset_path);
    const BuiltSplit split = build_split(ds, cfg);
    if (int(split.train.size()) < cfg.batch)
        throw std::runtime_error("fewer training positions (" + std::to_string(split.train.size()) + ") than batch");
    printf("split ready: %zu train positions (%zu picked, mean_share=%.3f, weighted=%d), %zu val positions (%.1f s)\n",
           split.train.size(), split.picked_count, split.mean_alt_share, !split.train_cdf.empty(), split.val.size(),
           seconds_now() - t0);
    fflush(stdout);

    // Upload training buffer to GPU
    const uint32_t train_n = uint32_t(split.train.size());
    OfflineSample* gpu_train = device<OfflineSample>(train_n);
    to_device(gpu_train, split.train.data(), train_n);
    double* gpu_cdf = nullptr;
    if (!split.train_cdf.empty()) {
        gpu_cdf = device<double>(train_n);
        to_device(gpu_cdf, split.train_cdf.data(), train_n);
    }

    // Load starting weights
    const int size = size_of(N::params());
    const auto in_files = file_tensors(N::params(), N::STATISTICS);
    const std::vector<real_t> init_all = from_tensors(read_weights(cfg.weights_path), cfg.weights_path, in_files);
    std::vector<real_t> average(init_all.begin(), init_all.begin() + size);

    // Network & optimizer buffers (mirrors core/trainer.cuh)
    N net(cfg.batch, Mode::TRAIN);
    Graph graph;
    std::vector<Decay> host_decays(size);
    for (const Param& p : N::params())
        for (int i = 0; i < p.size(); i++) host_decays[p.offset + i] = p.frozen ? trainer::FROZEN : p.decay;
    Decay* gpu_decays = device<Decay>(size);
    to_device(gpu_decays, host_decays.data(), size);

    TrainerState state{device<real_t>(size), device<real_t>(size), device<real_t>(size),
                       {device<real_t>(N::STATISTICS), device<real_t>(N::STATISTICS)}, 0};
    to_device(state.weights, average.data(), size);

    real_t* gpu_average = device<real_t>(size);
    to_device(gpu_average, average.data(), size);
    Statistics avg_stats{device<real_t>(N::STATISTICS), device<real_t>(N::STATISTICS)};
    to_device(avg_stats.mean, init_all.data() + size, N::STATISTICS);
    to_device(avg_stats.var, init_all.data() + size + N::STATISTICS, N::STATISTICS);

    Statistics normal{device<real_t>(N::STATISTICS), device<real_t>(N::STATISTICS)};
    Statistics pooled{device<real_t>(N::STATISTICS), device<real_t>(N::STATISTICS)};
    real_t* spread = device<real_t>(N::STATISTICS);

    OfflineSample* gpu_batch = device<OfflineSample>(cfg.batch);
    Othello::Input* gpu_inputs = device<Othello::Input>(cfg.batch);
    real_t* outputs[2] = {device<real_t>(size_t(cfg.batch) * Othello::ACTIONS),
                          device<real_t>(size_t(cfg.batch) * othello::MARGINS)};
    real_t* output_grads[2] = {device<real_t>(size_t(cfg.batch) * Othello::ACTIONS),
                               device<real_t>(size_t(cfg.batch) * othello::MARGINS)};
    real_t* grads = device<real_t>(size);
    real_t* losses = device<real_t>(size_t(cfg.batch) * 2);
    real_t* margin_err = device<real_t>(cfg.batch);
    const int parts = blocks_of(size, trainer::THREADS);
    trainer::Squares* squares = device<trainer::Squares>(parts);
    double* gpu_step_report = device<double>(3);

    constexpr int STAT_BLOCKS = N::STATISTICS / trainer::THREADS + 1;
    Random rng{uint64_t(cfg.seed) + 1337};

    auto draw_batch = [&]() {
        if (gpu_cdf)
            LAUNCH(blocks_of(cfg.batch, replay::THREADS), replay::THREADS, detail::k_draw_weighted, gpu_train, gpu_cdf,
                   train_n, rng.next(), cfg.batch, gpu_batch);
        else
            LAUNCH(blocks_of(cfg.batch, replay::THREADS), replay::THREADS, detail::k_draw_uniform, gpu_train, train_n,
                   rng.next(), cfg.batch, gpu_batch);
    };

    // Engine & self-play evaluators
    const auto engine_positions = read_engine_set(engine_set_path());
    ExtendedEngineScore<N> engine_eval(engine_positions);
    Answers<Othello, N, GameHeads> val_answers;

    auto write_metrics_row = [&](int ep, const Metrics& m) {
        std::map<std::string, std::string> fields;
        for (const auto& [name, value] : m) fields[name] = std::isfinite(value) ? shortest(float(value)) : "null";
        append_row(cfg.out_dir + "/metrics.jsonl", ep, fields);
    };

    // Epoch 0: evaluate frozen base checkpoint & define hard/ordinary slices
    {
        Metrics m0;
        engine_eval.calibrate_hard_slices(gpu_average, avg_stats, m0);
        eval_selfplay_val(gpu_average, avg_stats, split.val, val_answers, m0);
        m0["train_positions"] = double(train_n);
        m0["picked_positions"] = double(split.picked_count);
        m0["mean_alt_share"] = split.mean_alt_share;
        write_metrics_row(0, m0);
        printf("epoch 0 (base): mae=%.4f rescaled=%.4f slope=%.4f top1=%.4f ereg=%.4f v1_top1=%.4f v1_dmae=%.4f "
               "hard_val=%.4f ord_val=%.4f ent=%.4f\n",
               m0["engine_margin_mae"], m0["engine_margin_mae_rescaled"], m0["engine_margin_slope"], m0["engine_top1"],
               m0["engine_exp_regret"], m0["engine_v1_top1"], m0["engine_v1_dmae"], m0["engine_hard_val_mae"],
               m0["engine_ord_val_mae"], m0["engine_policy_entropy"]);
        fflush(stdout);
    }

    const int64_t total_steps = int64_t(cfg.epochs) * int64_t(cfg.steps_per_epoch);
    for (int ep = 1; ep <= cfg.epochs; ep++) {
        const double ep_t0 = seconds_now();
        float cur_lr = cfg.lr;
        double pl_sum = 0, ml_sum = 0, me_sum = 0;

        for (int s = 0; s < cfg.steps_per_epoch; s++) {
            cur_lr = lr_at_step(cfg, state.steps, total_steps);
            draw_batch();
            const double debias = state.steps ? 1.0 - std::pow(0.9, double(state.steps)) : 1.0;
            LAUNCH(STAT_BLOCKS, trainer::THREADS, trainer::k_debias, state.running, N::STATISTICS, real_t(debias), normal);
            graph.run(gpu_batch, [&] {
                LAUNCH(blocks_of(cfg.batch, detail::THREADS), detail::THREADS, detail::k_offline_inputs, gpu_batch,
                       cfg.batch, gpu_inputs);
                net.forward(Mode::TRAIN, state.weights, normal, gpu_inputs, cfg.batch, outputs);
                LAUNCH(blocks_of(cfg.batch, detail::THREADS), detail::THREADS, detail::k_offline_losses, gpu_batch,
                       cfg.batch, outputs[0], outputs[1], real_t(cfg.policy_weight), real_t(cfg.margin_weight),
                       output_grads[0], output_grads[1], losses, margin_err);
                net.backward(state.weights, gpu_inputs, cfg.batch, output_grads, grads);
            });
            LAUNCH(STAT_BLOCKS, trainer::THREADS, trainer::k_running, normal, N::STATISTICS, real_t(0.9), state.running);
            state.steps++;
            LAUNCH(parts, trainer::THREADS, trainer::k_adamw, state.weights, state.mu, state.nu, grads, gpu_decays, size,
                   real_t(cur_lr), real_t(cfg.weight_decay), real_t(cfg.head_weight_decay),
                   real_t(1.0 - std::pow(0.9, double(state.steps))), real_t(1.0 - std::pow(0.999, double(state.steps))),
                   squares);
            LAUNCH(3, detail::THREADS, detail::k_reduce_losses, losses, margin_err, cfg.batch, gpu_step_report);
            const auto rep = to_host(gpu_step_report, 3);
            if (!std::isfinite(rep[0]) || !std::isfinite(rep[1]))
                throw std::runtime_error("non-finite loss at epoch " + std::to_string(ep));
            pl_sum += rep[0], ml_sum += rep[1], me_sum += rep[2];
        }

        // Update EMA weights & recompute normalization statistics on the dataset
        const float share = 1.f / std::min(cfg.average_epochs, float(ep));
        move_average(N::params(), average, to_host(state.weights, size), share);
        to_device(gpu_average, average.data(), size);

        const bool do_eval = (ep == cfg.epochs) || (cfg.eval_every_epoch && ep % std::max(1, cfg.eval_every) == 0);
        if (do_eval) {
            for (real_t* a : {pooled.mean, pooled.var, spread}) CHECK_CUDA(cudaMemset(a, 0, N::STATISTICS * sizeof(real_t)));
            for (int b = 1; b <= cfg.statistics_batches; b++) {
                draw_batch();
                const double debias = state.steps ? 1.0 - std::pow(0.9, double(state.steps)) : 1.0;
                LAUNCH(STAT_BLOCKS, trainer::THREADS, trainer::k_debias, state.running, N::STATISTICS, real_t(debias), normal);
                LAUNCH(blocks_of(cfg.batch, detail::THREADS), detail::THREADS, detail::k_offline_inputs, gpu_batch,
                       cfg.batch, gpu_inputs);
                net.forward(Mode::TRAIN, gpu_average, normal, gpu_inputs, cfg.batch, nullptr);
                LAUNCH(STAT_BLOCKS, trainer::THREADS, trainer::k_pool, normal, N::STATISTICS, b, pooled, spread);
            }
            LAUNCH(STAT_BLOCKS, trainer::THREADS, trainer::k_pooled, pooled, spread, N::STATISTICS, cfg.statistics_batches,
                   avg_stats);

            Metrics m;
            m["learning_rate"] = cur_lr;
            m["policy_loss"] = pl_sum / cfg.steps_per_epoch;
            m["margin_loss"] = ml_sum / cfg.steps_per_epoch;
            m["margin_error"] = me_sum / cfg.steps_per_epoch;
            m["passes"] = double(state.steps) * double(cfg.batch) / double(train_n);
            engine_eval(gpu_average, avg_stats, m);
            eval_selfplay_val(gpu_average, avg_stats, split.val, val_answers, m);
            m["epoch_seconds"] = seconds_now() - ep_t0;
            write_metrics_row(ep, m);
            if (ep == cfg.epochs || ep % 10 == 0 || ep == 1) {
                printf("epoch %2d/%d (%.1fx): mae=%.4f res=%.4f slope=%.4f top1=%.4f ereg=%.4f v1_t1=%.4f v1_d=%.4f "
                       "hval=%.4f oval=%.4f val_z=%.4f (%.2fs)\n",
                       ep, cfg.epochs, m["passes"], m["engine_margin_mae"], m["engine_margin_mae_rescaled"],
                       m["engine_margin_slope"], m["engine_top1"], m["engine_exp_regret"], m["engine_v1_top1"],
                       m["engine_v1_dmae"], m["engine_hard_val_mae"], m["engine_ord_val_mae"], m["val_margin_mae_z"],
                       m["epoch_seconds"]);
                fflush(stdout);
            }
        }
    }

    // Save final averaged weights + stats
    std::vector<real_t> pub = average;
    for (const real_t* ptr : {avg_stats.mean, avg_stats.var}) {
        const auto h = to_host(ptr, N::STATISTICS);
        pub.insert(pub.end(), h.begin(), h.end());
    }
    write_weights(cfg.out_dir + "/weights/final.weights", to_tensors(pub, in_files));
    printf("done in %.1f s -> %s\n", seconds_now() - t0, cfg.out_dir.c_str());
    return 0;
}

}  // namespace othello::offline
