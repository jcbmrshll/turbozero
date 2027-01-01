// Fast CUDA offline distillation trainer for Othello RayNetwork models.
//
// Templated on <Network, Heads, TargetBuilder, AuxHook> so Tracks 1-3 plug in cleanly:
//   - Track 1 (Architecture): pass any NetworkLike<Othello> (default: RayNetwork<Rays<12, 128, true, true>>).
//   - Track 2 (Aux heads):    pass a custom AuxHook (default: NoAuxHeads); aux weights stay outside .weights.
//   - Track 3 (Targets/loss): pass a custom TargetBuilder (default: DefaultTargetBuilder).
//   - Track 4 (Data & optim): built into LoaderConfig + DistillConfig (mix, dedup, sampling, AdamW + policy WD,
//                             schedules, grad clip, EMA averaging, holdout + multi-bin EngineScore eval).
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "../../../core/clock.h"
#include "../../../core/files.h"
#include "../../../core/trainer.cuh"
#include "../12x128/margin.cuh"
#include "../distill_aux.cuh"
#include "../distill_targets.cuh"
#include "../engine_score.cuh"
#include "dataset_loader.h"

namespace othello::distill {

// ---------------------------------------------------------------------------
// Extension interface 1: TargetBuilder (Track 3 supplies alternatives)
// ---------------------------------------------------------------------------
struct DefaultTargetSample {
    Othello::Input input;
    float policy[Othello::ACTIONS];
    uint8_t legal[9];
    float margin;         // target disc margin in [-64, 64]
    float sample_weight;  // per-sample loss weight (default 1.0)

    HD bool is_legal(int a) const { return (legal[a / 8] >> (a % 8)) & 1; }
};

struct DefaultTargetBuilder {
    using Sample = DefaultTargetSample;
    struct Params {};

    Params params() const { return {}; }

    // Extract (policy[65], margin, sample_weight) from a RowView and apply dihedral symmetry `sym` (0..7).
    void build(const RowView& row, int sym, float weight, Sample& out) const {
        float raw_policy[Othello::ACTIONS];
        const uint32_t total_visits = row.dense_visit_policy(raw_policy);
        if (total_visits == 0) {
            std::fill_n(raw_policy, Othello::ACTIONS, 0.0f);
            raw_policy[row.action()] = 1.0f;
        }
        uint8_t raw_legal[9];
        legal_mask_to_bytes(row.legal(), raw_legal);

        out.input = Othello::turn(row.input(), sym);
        out.margin = float(row.margin());
        out.sample_weight = weight;
        for (uint8_t& b : out.legal) b = 0;
        for (int a = 0; a < Othello::ACTIONS; a++) {
            const int ta = Othello::turn_action(a, sym);
            out.policy[ta] = raw_policy[a];
            if ((raw_legal[a / 8] >> (a % 8)) & 1) out.legal[ta / 8] |= uint8_t(1u << (ta % 8));
        }
    }

    __device__ static real_t policy_loss(const real_t* logits, const Sample& s, const Params&, real_t* grad) {
        real_t most = -INFINITY, total = 0, loss = 0;
        for (int a = 0; a < Othello::ACTIONS; a++)
            if (s.is_legal(a)) most = fmax(most, logits[a]);
        for (int a = 0; a < Othello::ACTIONS; a++)
            if (s.is_legal(a)) total += exp(logits[a] - most);
        const real_t log_total = log(total);
        const real_t w = real_t(s.sample_weight);
        for (int a = 0; a < Othello::ACTIONS; a++) {
            grad[a] = 0;
            if (!s.is_legal(a)) continue;
            const real_t lp = logits[a] - most - log_total;
            loss -= real_t(s.policy[a]) * lp;
            grad[a] = w * (exp(lp) - real_t(s.policy[a]));
        }
        return w * loss;
    }

    // Two-bin distributional cross-entropy on the 65 even margin bins (-64, -62, ..., +64).
    // Reduces identically to one-hot cross-entropy when s.margin is an even integer.
    __device__ static real_t value_loss(const real_t* logits, const Sample& s, const Params&, real_t* grad) {
        constexpr int OUTPUTS = othello::MARGINS;
        real_t most = logits[0], total = 0;
        for (int i = 1; i < OUTPUTS; i++) most = fmax(most, logits[i]);
        for (int i = 0; i < OUTPUTS; i++) total += exp(logits[i] - most);
        const real_t inv_total = real_t(1) / total;
        const real_t pos = fmin(fmax((real_t(s.margin) + 64) / 2, real_t(0)), real_t(OUTPUTS - 1));
        const int below = min(int(pos), OUTPUTS - 2);
        const real_t over = pos - below;
        const real_t w = real_t(s.sample_weight);
        for (int i = 0; i < OUTPUTS; i++) grad[i] = exp(logits[i] - most) * inv_total;
        grad[below] -= (real_t(1) - over);
        grad[below + 1] -= over;
        for (int i = 0; i < OUTPUTS; i++) grad[i] *= w;
        const real_t loss = log(total) - ((real_t(1) - over) * (logits[below] - most) + over * (logits[below + 1] - most));
        return w * loss;
    }

    __device__ static real_t value_error(const real_t* logits, const Sample& s) {
        return fabs(Margin::value(logits) - real_t(s.margin));
    }

    __device__ static real_t policy_entropy(const Sample& s) {
        real_t ent = 0;
        for (int a = 0; a < Othello::ACTIONS; a++) {
            const real_t p = real_t(s.policy[a]);
            if (p > 0) ent -= p * log(p);
        }
        return ent;
    }
};

// ---------------------------------------------------------------------------
// Track 3 TargetBuilder (distill_targets.cuh): default target builder for CLI
// ---------------------------------------------------------------------------
struct Track3Config {
    PolicyTargetConfig policy;
    ValueTargetConfig value;
    MarginLossConfig margin;
    SampleWeightConfig close_loss;
    bool use_early_visits = false;

    bool is_default_target() const {
        return policy.mode == PolicyTargetMode::VISITS && policy.visit_temperature == 1.0f && !use_early_visits &&
               value.mode == ValueTargetMode::OUTCOME && close_loss.mode == SampleWeightMode::UNIFORM;
    }

    std::vector<std::string> required_columns() const {
        std::vector<std::string> cols;
        auto need = [&](const char* name) {
            if (std::find(cols.begin(), cols.end(), name) == cols.end()) cols.emplace_back(name);
        };
        if (use_early_visits) {
            need("early_visits");
            if (policy.mode == PolicyTargetMode::KATAGO_PRUNED || policy.mode == PolicyTargetMode::COMPLETED_Q) {
                need("early_q");
                need("early_search_value");
            }
            if (value.mode != ValueTargetMode::OUTCOME) need("early_search_value");
        }
        if (policy.mode == PolicyTargetMode::KATAGO_PRUNED || policy.mode == PolicyTargetMode::COMPLETED_Q) {
            need("q");
            need("logit");
            need("raw_value");
            need("search_value");
        } else if (policy.mode == PolicyTargetMode::TEACHER_SOFTMAX) {
            need("logit");
        }
        if (value.mode == ValueTargetMode::SEARCH_Q || value.mode == ValueTargetMode::FIXED_MIX) {
            need("search_value");
        } else if (value.mode == ValueTargetMode::PHASE_DECAY) {
            need("search_value");
            need("moves_to_outcome");
        }
        if (close_loss.mode != SampleWeightMode::UNIFORM && close_loss.use_search_value) {
            need("search_value");
        }
        return cols;
    }
};

struct Track3Sample {
    Othello::Input input;
    DistillTarget target;
};

struct Track3TargetBuilder {
    using Sample = Track3Sample;
    using Params = MarginLossConfig;

    Track3Config cfg;

    Track3TargetBuilder() = default;
    explicit Track3TargetBuilder(const Track3Config& c) : cfg(c) {}

    Params params() const { return cfg.margin; }

    void build(const RowView& row, int sym, float weight, Sample& out) const {
        out.input = Othello::turn(row.input(), sym);

        if (row.is_solve_line()) {
            DistillTarget raw{};
            raw.legal = row.legal();
            raw.policy[row.action()] = 1.0f;
            raw.margin_target = float(row.margin());
            raw.outcome_margin = float(row.margin());
            raw.sample_weight = raw_sample_weight(raw.outcome_margin, cfg.close_loss) * weight;
            raw.policy_weight = 1.0f;
            raw.margin_weight = 1.0f;
            turn_target(raw, out.target, sym);
            return;
        }

        if (cfg.is_default_target()) {
            DistillTarget raw{};
            raw.legal = row.legal();
            const uint32_t total_visits = row.dense_visit_policy(raw.policy);
            if (total_visits == 0) {
                std::fill_n(raw.policy, Othello::ACTIONS, 0.0f);
                raw.policy[row.action()] = 1.0f;
            }
            raw.margin_target = float(row.margin());
            raw.outcome_margin = float(row.margin());
            raw.sample_weight = weight;
            raw.policy_weight = 1.0f;
            raw.margin_weight = 1.0f;
            turn_target(raw, out.target, sym);
            return;
        }

        const bool use_early = cfg.use_early_visits && row.is_deep() && row.has_column("early_visits");
        const uint64_t leg = row.legal();
        uint8_t actions[64];
        const int n_moves = legal_actions_from_mask(leg, actions);

        const uint16_t* vis_ptr = use_early ? row.sparse_early_visits() : row.sparse_visits();
        const bool need_q =
            (cfg.policy.mode == PolicyTargetMode::KATAGO_PRUNED || cfg.policy.mode == PolicyTargetMode::COMPLETED_Q);
        const bool need_logit = need_q || (cfg.policy.mode == PolicyTargetMode::TEACHER_SOFTMAX);
        const bool need_prior =
            (cfg.policy.mode == PolicyTargetMode::KATAGO_PRUNED && !cfg.policy.prune_using_clean_prior &&
             row.is_deep() && row.has_column("noisy_prior"));

        const uint16_t* q_f2 = nullptr;
        if (need_q) {
            if (use_early && row.has_column("early_q")) q_f2 = row.sparse_early_q_f2();
            else if (row.has_column("q")) q_f2 = row.sparse_q_f2();
        }
        const uint16_t* logit_f2 = (need_logit && row.has_column("logit")) ? row.sparse_logit_f2() : nullptr;
        const uint16_t* prior_f2 = need_prior ? row.sparse_noisy_prior_f2() : nullptr;

        MoveStats moves[64];
        uint32_t sum_v = 0;
        for (int i = 0; i < n_moves; i++) {
            MoveStats& m = moves[i];
            m.action = actions[i];
            m.visits = vis_ptr ? uint32_t(vis_ptr[i]) : 0u;
            sum_v += m.visits;
            m.q = q_f2 ? fp16_to_float(q_f2[i]) : NAN;
            m.logit = logit_f2 ? fp16_to_float(logit_f2[i]) : 0.0f;
            m.noisy_prior = prior_f2 ? fp16_to_float(prior_f2[i]) : 0.0f;
        }

        const bool need_raw_v = need_q && row.has_column("raw_value");
        const bool need_search_v =
            need_q || cfg.value.mode != ValueTargetMode::OUTCOME ||
            (cfg.close_loss.mode != SampleWeightMode::UNIFORM && cfg.close_loss.use_search_value);
        float search_v = float(row.margin());
        if (need_search_v) {
            if (use_early && row.has_column("early_search_value")) search_v = row.early_search_value();
            else if (row.has_column("search_value")) search_v = row.search_value();
        }

        PositionRow pr{};
        pr.legal = leg;
        pr.flags = row.flags();
        pr.margin = float(row.margin());
        pr.moves_to_outcome =
            (cfg.value.mode == ValueTargetMode::PHASE_DECAY && row.has_column("moves_to_outcome"))
                ? row.moves_to_outcome()
                : uint8_t(0);
        pr.raw_value = need_raw_v ? row.raw_value() : NAN;
        pr.search_value = search_v;
        pr.moves = moves;
        pr.num_moves = n_moves;

        DistillTarget raw = build_distill_target(pr, cfg.policy, cfg.value, cfg.close_loss, 1.0f, 1.0f);
        if (cfg.policy.mode == PolicyTargetMode::VISITS && sum_v == 0 && !logit_f2) {
            std::fill_n(raw.policy, Othello::ACTIONS, 0.0f);
            raw.policy[row.action()] = 1.0f;
        }
        raw.sample_weight *= weight;
        turn_target(raw, out.target, sym);
    }

    void finalize_batch(std::vector<Sample>& batch) const {
        if (cfg.close_loss.mode == SampleWeightMode::UNIFORM || batch.empty()) return;
        double sum = 0.0;
        for (const Sample& s : batch) sum += double(s.target.sample_weight);
        if (sum > 0.0 && std::isfinite(sum)) {
            const double scale = double(batch.size()) / sum;
            for (Sample& s : batch) s.target.sample_weight = float(double(s.target.sample_weight) * scale);
        } else {
            for (Sample& s : batch) s.target.sample_weight = 1.0f;
        }
    }

    __device__ static real_t policy_loss(const real_t* logits, const Sample& s, const Params&, real_t* grad) {
        return othello::distill::policy_loss(
            logits, s.target.policy, s.target.legal,
            real_t(s.target.sample_weight) * real_t(s.target.policy_weight), grad);
    }

    __device__ static real_t value_loss(const real_t* logits, const Sample& s, const Params& p, real_t* grad) {
        return othello::distill::margin_loss(
            logits, real_t(s.target.margin_target), p,
            real_t(s.target.sample_weight) * real_t(s.target.margin_weight), grad);
    }

    __device__ static real_t value_error(const real_t* logits, const Sample& s) {
        return fabs(othello::distill::expected_margin(logits) - real_t(s.target.outcome_margin));
    }

    __device__ static real_t policy_entropy(const Sample& s) {
        real_t ent = 0;
        for (int a = 0; a < Othello::ACTIONS; a++) {
            const real_t p = real_t(s.target.policy[a]);
            if (p > 0) ent -= p * log(p);
        }
        return ent;
    }
};

// ---------------------------------------------------------------------------
// Extension interface 2: AuxHook (Track 2 supplies train-only auxiliary heads)
// ---------------------------------------------------------------------------
struct AuxContext {
    int batch = 0;
    const Othello::Input* gpu_inputs = nullptr;
    const real_t* const* main_outputs = nullptr;  // [policy, margin]
    real_t* const* main_output_grads = nullptr;
    const real_t* main_weights = nullptr;
    real_t* main_grads = nullptr;
    const real_t* spatial_features = nullptr;     // [batch, 64, AUX_CHANNELS]
    const real_t* pooled_features = nullptr;      // [batch, AUX_POOLED]
};

struct NoAuxHeads {
    static constexpr bool ENABLED = false;
    static constexpr bool GRAPH_SAFE = true;

    void init(int /*batch*/, Random& /*rng*/) {}
    void pack_sample(int /*slot*/, const RowView& /*row*/, int /*sym*/, float /*weight*/) {}
    void upload_batch(int /*count*/) {}
    void forward(const AuxContext& /*ctx*/) {}
    void backward(const AuxContext& /*ctx*/) {}
    void step(float /*lr*/, float /*weight_decay*/, float /*grad_clip*/) {}
    void metrics(Metrics& /*out*/) {}
};

// Track 2 train-only auxiliary heads wired into DistillTrainer via AuxHeadBank.
// Strictly zero overhead when all aux weights are 0; aux parameters never enter `.weights`.
template <class Network>
class Track2AuxHook {
  public:
    static constexpr bool ENABLED = true;
    static constexpr bool GRAPH_SAFE = true;
    static constexpr int C = Network::AUX_CHANNELS;
    static constexpr int P = Network::AUX_POOLED;

    explicit Track2AuxHook(const AuxConfig& cfg = {}) : cfg_(cfg) {}

    bool active() const { return is_active(cfg_); }

    static bool is_active(const AuxConfig& cfg) {
        return cfg.w_soft_policy > 0.0f || cfg.w_opp_reply > 0.0f || cfg.w_optimistic_policy > 0.0f ||
               cfg.w_ownership > 0.0f || cfg.w_short_value > 0.0f || cfg.w_short_value_early > 0.0f ||
               cfg.w_wdl > 0.0f || cfg.w_teacher_policy_kl > 0.0f || cfg.w_teacher_margin_kl > 0.0f;
    }

    bool needs_spatial_grad() const {
        return (cfg_.w_soft_policy > 0.0f && !cfg_.soft_policy_share_main) || cfg_.w_opp_reply > 0.0f ||
               cfg_.w_optimistic_policy > 0.0f || cfg_.w_ownership > 0.0f;
    }

    bool needs_pooled_grad() const {
        return (cfg_.w_soft_policy > 0.0f && !cfg_.soft_policy_share_main) || cfg_.w_opp_reply > 0.0f ||
               cfg_.w_optimistic_policy > 0.0f || cfg_.w_short_value > 0.0f || cfg_.w_short_value_early > 0.0f ||
               cfg_.w_wdl > 0.0f;
    }

    static std::vector<std::string> required_columns(const AuxConfig& cfg) {
        std::vector<std::string> cols;
        auto need = [&](const char* name) {
            if (std::find(cols.begin(), cols.end(), name) == cols.end()) cols.emplace_back(name);
        };
        if (cfg.w_opp_reply > 0.0f) need("next_action");
        if (cfg.w_optimistic_policy > 0.0f) {
            need("raw_value");
            if (cfg.optimistic_use_search_value) need("search_value");
        }
        if (cfg.w_ownership > 0.0f) {
            need("end_me");
            need("end_opp");
        }
        if (cfg.w_short_value > 0.0f) need("search_value");
        if (cfg.w_short_value_early > 0.0f) need("early_search_value");
        if (cfg.w_teacher_policy_kl > 0.0f) need("logit");
        if (cfg.w_teacher_margin_kl > 0.0f) need("margin_logits");
        return cols;
    }

    void init(int batch, Random& rng) {
        if (!active()) return;
        batch_ = batch;
        bank_ = std::make_unique<AuxHeadBank<C, P>>(batch, cfg_, rng.next());
        host_targets_.resize(size_t(batch));
        d_targets_ = device<AuxTargets>(batch);
        if (needs_spatial_grad()) d_gspatial_ = device<real_t>(size_t(batch) * 64 * C);
        if (needs_pooled_grad()) d_gpooled_ = device<real_t>(size_t(batch) * P);
    }

    const real_t* spatial_grad_ptr() const { return d_gspatial_; }
    const real_t* pooled_grad_ptr() const { return d_gpooled_; }
    AuxHeadBank<C, P>* bank() { return bank_.get(); }
    const AuxHeadBank<C, P>* bank() const { return bank_.get(); }

    void pack_sample(int slot, const RowView& row, int sym, float /*weight*/) {
        if (!active()) return;
        const uint64_t leg = row.legal();
        const bool need_visits = (cfg_.w_soft_policy > 0.0f || cfg_.w_optimistic_policy > 0.0f);
        float visits_buf[AUX_ACTIONS];
        if (need_visits) row.dense_visits(visits_buf);

        uint8_t next_act = AUX_NO_ACTION;
        bool has_nl = false;
        uint64_t nl = 0ULL;
        if (cfg_.w_opp_reply > 0.0f) {
            next_act = (row.is_solve_line() || row.has_column("next_action")) ? row.next_action() : AUX_NO_ACTION;
            if (next_act < AUX_ACTIONS) {
                nl = row.next_legal(has_nl);
                if (has_nl) {
                    const bool ok = (next_act == AUX_PASS) ? (nl == 0ULL) : (((nl >> next_act) & 1ULL) != 0ULL);
                    if (!ok) has_nl = false;
                }
            }
        }

        uint64_t end_me = 0ULL, end_opp = 0ULL;
        if (cfg_.w_ownership > 0.0f &&
            (row.is_solve_line() || (row.has_column("end_me") && row.has_column("end_opp")))) {
            end_me = row.end_me();
            end_opp = row.end_opp();
        }

        const float raw_v =
            (cfg_.w_optimistic_policy > 0.0f && (row.is_solve_line() || row.has_column("raw_value")))
                ? row.raw_value()
                : NAN;
        const float search_v =
            ((cfg_.w_short_value > 0.0f || (cfg_.w_optimistic_policy > 0.0f && cfg_.optimistic_use_search_value)) &&
             (row.is_solve_line() || row.has_column("search_value")))
                ? row.search_value()
                : NAN;
        const float early_v =
            (cfg_.w_short_value_early > 0.0f && row.is_deep() && row.has_column("early_search_value"))
                ? row.early_search_value()
                : NAN;

        float tlogits[AUX_ACTIONS];
        const float* tlogits_ptr = nullptr;
        if (cfg_.w_teacher_policy_kl > 0.0f && !row.is_solve_line() && row.has_column("logit")) {
            row.dense_logit(tlogits, 0.0f);
            tlogits_ptr = tlogits;
        }

        float tmargin[AUX_MARGINS];
        const float* tmargin_ptr = nullptr;
        if (cfg_.w_teacher_margin_kl > 0.0f && row.is_deep() && row.has_column("margin_logits")) {
            row.margin_logits(tmargin);
            tmargin_ptr = tmargin;
        }

        const AuxTargets raw = make_aux_target(
            leg, need_visits ? visits_buf : nullptr, next_act, has_nl, nl, end_me, end_opp, row.margin(), raw_v,
            search_v, early_v, tlogits_ptr, tmargin_ptr, cfg_);
        turn_aux_targets(raw, host_targets_[size_t(slot)], sym);
    }

    void upload_batch(int count) {
        if (!active()) return;
        to_device(d_targets_, host_targets_.data(), size_t(count));
    }

    void forward(const AuxContext& ctx) {
        if (!active()) return;
        if (d_gspatial_)
            CHECK_CUDA(cudaMemsetAsync(d_gspatial_, 0, size_t(ctx.batch) * 64 * C * sizeof(real_t), stream()));
        if (d_gpooled_) CHECK_CUDA(cudaMemsetAsync(d_gpooled_, 0, size_t(ctx.batch) * P * sizeof(real_t), stream()));
        bank_->forward_backward(ctx.batch, ctx.spatial_features, ctx.pooled_features, ctx.main_outputs[0],
                                ctx.main_outputs[1], d_targets_, d_gspatial_, d_gpooled_, ctx.main_output_grads[0],
                                ctx.main_output_grads[1]);
    }

    void backward(const AuxContext& /*ctx*/) {}

    void step(float lr, float weight_decay, float /*grad_clip*/) {
        if (!active()) return;
        if (cfg_.weight_decay != weight_decay) {
            cfg_.weight_decay = weight_decay;
            bank_->set_config(cfg_);
        }
        bank_->step(lr);
        const AuxLosses l = bank_->read_losses();
        acc_.soft_policy += l.soft_policy;
        acc_.opp_reply += l.opp_reply;
        acc_.optimistic_policy += l.optimistic_policy;
        acc_.ownership += l.ownership;
        acc_.short_value += l.short_value;
        acc_.short_value_early += l.short_value_early;
        acc_.wdl += l.wdl;
        acc_.teacher_policy_kl += l.teacher_policy_kl;
        acc_.teacher_margin_kl += l.teacher_margin_kl;
        acc_.total_weighted += l.total_weighted;
        acc_steps_++;
    }

    void metrics(Metrics& out) {
        if (!active() || acc_steps_ == 0) return;
        const double inv = 1.0 / double(acc_steps_);
        out["aux_total_loss"] = acc_.total_weighted * inv;
        if (cfg_.w_soft_policy > 0.0f) out["aux_soft_policy_loss"] = acc_.soft_policy * inv;
        if (cfg_.w_opp_reply > 0.0f) out["aux_opp_reply_loss"] = acc_.opp_reply * inv;
        if (cfg_.w_optimistic_policy > 0.0f) out["aux_optimistic_policy_loss"] = acc_.optimistic_policy * inv;
        if (cfg_.w_ownership > 0.0f) out["aux_ownership_loss"] = acc_.ownership * inv;
        if (cfg_.w_short_value > 0.0f) out["aux_short_value_loss"] = acc_.short_value * inv;
        if (cfg_.w_short_value_early > 0.0f) out["aux_short_value_early_loss"] = acc_.short_value_early * inv;
        if (cfg_.w_wdl > 0.0f) out["aux_wdl_loss"] = acc_.wdl * inv;
        if (cfg_.w_teacher_policy_kl > 0.0f) out["aux_teacher_policy_kl_loss"] = acc_.teacher_policy_kl * inv;
        if (cfg_.w_teacher_margin_kl > 0.0f) out["aux_teacher_margin_kl_loss"] = acc_.teacher_margin_kl * inv;
        acc_ = {};
        acc_steps_ = 0;
    }

  private:
    AuxConfig cfg_;
    int batch_ = 0;
    std::unique_ptr<AuxHeadBank<C, P>> bank_;
    std::vector<AuxTargets> host_targets_;
    AuxTargets* d_targets_ = nullptr;
    real_t* d_gspatial_ = nullptr;
    real_t* d_gpooled_ = nullptr;
    AuxLosses acc_{};
    int acc_steps_ = 0;
};

// ---------------------------------------------------------------------------
// Configuration & LR schedules
// ---------------------------------------------------------------------------
struct EvalBinSpec {
    std::string name;
    std::string path;
    bool explicit_name = false;
};

inline std::vector<EvalBinSpec> parse_eval_bins(const std::string& raw) {
    std::vector<EvalBinSpec> out;
    if (raw.empty() || raw == "none") return out;
    size_t start = 0;
    while (start <= raw.size()) {
        size_t comma = raw.find(',', start);
        if (comma == std::string::npos) comma = raw.size();
        std::string item = raw.substr(start, comma - start);
        start = comma + 1;
        if (item.empty()) continue;
        EvalBinSpec sp;
        const size_t eq = item.find('=');
        if (eq != std::string::npos && eq > 0 && eq + 1 < item.size()) {
            sp.name = item.substr(0, eq);
            sp.path = expand_user(item.substr(eq + 1));
            sp.explicit_name = true;
        } else {
            sp.path = expand_user(item);
            sp.name = std::filesystem::path(sp.path).stem().string();
            for (char& c : sp.name) {
                if (!(std::isalnum(static_cast<unsigned char>(c)) || c == '_' || c == '-')) c = '_';
            }
        }
        out.push_back(std::move(sp));
    }
    return out;
}

struct DistillConfig {
    LoaderConfig loader;
    std::string out_dir;
    std::string from;                       // optional .weights path for fine-tuning (empty = from scratch)
    std::string eval_bins;                  // comma-separated .bin paths (empty = default engine set if present; "none" = disable)
    std::string arch = "12x128";            // Track 1 architecture selector
    int tile = 512;
    int back_boards = 4;
    // Training loop
    int epochs = 40;
    int steps_per_epoch = 0;                // 0 = auto (~1 pass per epoch, clamped >= 1)
    int batch = 4096;
    int seed = 1;
    // Optimizer & regularization (Track 4)
    float lr = 5e-4f;
    float lr_min = 5e-5f;
    int warmup_steps = 128;
    std::string lr_schedule = "cosine";     // constant | cosine | step
    float lr_step_gamma = 0.1f;
    std::string lr_step_at = "0.5,0.75";    // comma-separated fractions of post-warmup steps
    float weight_decay = 0.25f;
    float head_weight_decay = 0.15f;
    float policy_weight_decay = -1.0f;      // < 0 => use head_weight_decay; >= 0 => decay for square.w / pool_linear.w / pass.w
    float table_weight_decay = -1.0f;       // < 0 => use head_weight_decay; >= 0 => decay for patterns.*.table
    float grad_clip = 0.0f;                 // <= 0 => disabled; > 0 => global L2 norm clip
    float policy_weight = 1.0f;
    float margin_weight = 0.5f;
    float average_epochs = 8.0f;            // <= 1 => no EMA averaging
    int statistics_batches = 64;
    int eval_every = 1;
    int save_every = 0;                     // > 0 => also save weights/%06d.weights every N epochs
    bool quiet = false;
    bool freeze_trunk = false;              // only the auxiliary heads learn, on --from's network as it is for play
    // Track 3 (targets & losses) & Track 2 (train-only auxiliary heads)
    Track3Config targets;
    AuxConfig aux;
};

inline std::vector<double> parse_step_fractions(const std::string& raw) {
    std::vector<double> fracs;
    if (raw.empty()) return fracs;
    size_t start = 0;
    while (start <= raw.size()) {
        size_t comma = raw.find(',', start);
        if (comma == std::string::npos) comma = raw.size();
        const std::string tok = raw.substr(start, comma - start);
        start = comma + 1;
        if (tok.empty()) continue;
        const double v = std::stod(tok);
        if (!(v > 0.0 && v < 1.0)) throw std::runtime_error("lr_step_at milestone must be in (0, 1): " + tok);
        fracs.push_back(v);
    }
    std::sort(fracs.begin(), fracs.end());
    return fracs;
}

inline float lr_at_step(const DistillConfig& cfg, int64_t step, int64_t total_steps) {
    if (cfg.warmup_steps > 0 && step < cfg.warmup_steps) {
        return cfg.lr * float(step + 1) / float(cfg.warmup_steps);
    }
    if (cfg.lr_schedule == "constant" || cfg.lr_schedule == "const" || total_steps <= cfg.warmup_steps + 1) {
        return cfg.lr;
    }
    const double t =
        std::clamp(double(step - cfg.warmup_steps) / double(total_steps - cfg.warmup_steps - 1), 0.0, 1.0);
    if (cfg.lr_schedule == "cosine") {
        return float(cfg.lr_min + 0.5 * (cfg.lr - cfg.lr_min) * (1.0 + std::cos(3.14159265358979323846 * t)));
    }
    if (cfg.lr_schedule == "step") {
        double cur = cfg.lr;
        for (double m : parse_step_fractions(cfg.lr_step_at)) {
            if (t >= m) cur *= cfg.lr_step_gamma;
        }
        return float(std::max<double>(cfg.lr_min, cur));
    }
    throw std::runtime_error("unknown lr_schedule: " + cfg.lr_schedule + " (expected constant|cosine|step)");
}

namespace trainer_detail {
constexpr int THREADS = 256;

inline const char* policy_target_name(PolicyTargetMode m) {
    switch (m) {
        case PolicyTargetMode::VISITS: return "visits";
        case PolicyTargetMode::KATAGO_PRUNED: return "katago_pruned";
        case PolicyTargetMode::COMPLETED_Q: return "completed_q";
        case PolicyTargetMode::TEACHER_SOFTMAX: return "teacher_softmax";
    }
    return "visits";
}

inline const char* value_target_name(ValueTargetMode m) {
    switch (m) {
        case ValueTargetMode::OUTCOME: return "outcome";
        case ValueTargetMode::SEARCH_Q: return "search_q";
        case ValueTargetMode::FIXED_MIX: return "fixed_mix";
        case ValueTargetMode::PHASE_DECAY: return "phase_decay";
    }
    return "outcome";
}

inline const char* margin_loss_name(MarginLossMode m) {
    switch (m) {
        case MarginLossMode::TWO_HOT_CE: return "two_hot_ce";
        case MarginLossMode::HL_GAUSS: return "hl_gauss";
        case MarginLossMode::EXPECTED_HUBER: return "expected_huber";
        case MarginLossMode::HYBRID_CE_HUBER: return "hybrid_ce_huber";
    }
    return "two_hot_ce";
}

inline const char* close_loss_name(const SampleWeightConfig& w) {
    if (w.mode == SampleWeightMode::UNIFORM) return "uniform";
    switch (w.shape) {
        case CloseFocusShape::STEP: return "step";
        case CloseFocusShape::GAUSSIAN: return "gaussian";
        case CloseFocusShape::SIGMOID: return "sigmoid";
    }
    return "uniform";
}

enum class DistillDecay : uint8_t { NONE = 0, WEIGHT = 1, HEAD = 2, POLICY_HEAD = 3, PATTERN_TABLE = 4, FROZEN = 255 };

inline bool is_policy_head_param(const std::string& name) {
    return name == "square.w" || name == "pool_linear.w" || name == "pass.w";
}
inline bool is_pattern_table_param(const std::string& name) {
    return name.size() > 6 && name.compare(name.size() - 6, 6, ".table") == 0;
}

template <class Sample>
__global__ void k_extract_inputs(const Sample* samples, int count, Othello::Input* inputs) {
    const int n = blockIdx.x * THREADS + threadIdx.x;
    if (n < count) inputs[n] = samples[n].input;
}

template <class TargetBuilder, class Sample, class Params>
__device__ inline real_t call_policy_loss(const real_t* logits, const Sample& s, const Params& p, real_t* grad) {
    if constexpr (requires { TargetBuilder::policy_loss(logits, s, p, grad); }) {
        return TargetBuilder::policy_loss(logits, s, p, grad);
    } else {
        return TargetBuilder::policy_loss(logits, s, grad);
    }
}

template <class TargetBuilder, class Sample, class Params>
__device__ inline real_t call_value_loss(const real_t* logits, const Sample& s, const Params& p, real_t* grad) {
    if constexpr (requires { TargetBuilder::value_loss(logits, s, p, grad); }) {
        return TargetBuilder::value_loss(logits, s, p, grad);
    } else {
        return TargetBuilder::value_loss(logits, s, grad);
    }
}

template <class TargetBuilder, class Sample, class Params>
__global__ void k_distill_losses(const Sample* samples, int count, Params params, const real_t* policy_out,
                                 const real_t* margin_out, real_t policy_w, real_t margin_w, real_t* policy_grad,
                                 real_t* margin_grad, real_t* metrics_buf) {
    // metrics_buf[n * 4 + {0: policy_loss, 1: value_loss, 2: value_error, 3: policy_entropy}]
    const int n = blockIdx.x * THREADS + threadIdx.x;
    if (n >= count) return;
    const Sample& s = samples[n];
    real_t* pg = policy_grad + size_t(n) * Othello::ACTIONS;
    real_t* mg = margin_grad + size_t(n) * othello::MARGINS;
    const real_t* po = policy_out + size_t(n) * Othello::ACTIONS;
    const real_t* mo = margin_out + size_t(n) * othello::MARGINS;

    const real_t pl = call_policy_loss<TargetBuilder>(po, s, params, pg);
    const real_t vl = call_value_loss<TargetBuilder>(mo, s, params, mg);
    for (int a = 0; a < Othello::ACTIONS; a++) pg[a] *= policy_w / real_t(count);
    for (int i = 0; i < othello::MARGINS; i++) mg[i] *= margin_w / real_t(count);

    metrics_buf[size_t(n) * 4 + 0] = pl;
    metrics_buf[size_t(n) * 4 + 1] = vl;
    metrics_buf[size_t(n) * 4 + 2] = TargetBuilder::value_error(mo, s);
    metrics_buf[size_t(n) * 4 + 3] = TargetBuilder::policy_entropy(s);
}

static __global__ void k_grad_sq_norm(const real_t* __restrict__ grads, const DistillDecay* __restrict__ decays,
                                      int size, double* __restrict__ block_sq) {
    const int i = blockIdx.x * THREADS + threadIdx.x;
    double sq = 0.0;
    if (i < size && decays[i] != DistillDecay::FROZEN) {
        const double g = double(grads[i]);
        sq = g * g;
    }
    if (block_sum<THREADS>(sq)) block_sq[blockIdx.x] = sq;
}

static __global__ void k_grad_clip_scale(const double* __restrict__ block_sq, int parts, real_t max_norm,
                                         real_t* __restrict__ out_scale, double* __restrict__ out_norm) {
    double sum = 0.0;
    for (int i = threadIdx.x; i < parts; i += THREADS) sum += block_sq[i];
    if (block_sum<THREADS>(sum)) {
        const double norm = sqrt(sum);
        *out_norm = norm;
        if (max_norm > real_t(0) && norm > double(max_norm)) {
            *out_scale = real_t(double(max_norm) / norm);
        } else {
            *out_scale = real_t(1);
        }
    }
}

static __global__ void k_distill_adamw(real_t* __restrict__ w, real_t* __restrict__ mu, real_t* __restrict__ nu,
                                       const real_t* __restrict__ grads, const DistillDecay* __restrict__ decays,
                                       int size, real_t lr, real_t wd, real_t head_wd, real_t policy_wd,
                                       real_t table_wd, real_t debias1, real_t debias2,
                                       const real_t* __restrict__ grad_scale, trainer::Squares* __restrict__ squares) {
    constexpr real_t BETA1 = 0.9, BETA2 = 0.999, EPSILON = 1e-8;
    const int i = blockIdx.x * THREADS + threadIdx.x;
    trainer::Squares sums{};
    if (i < size && decays[i] != DistillDecay::FROZEN) {
        const real_t g = grads[i] * (*grad_scale);
        const real_t m = mu[i] = BETA1 * mu[i] + (real_t(1) - BETA1) * g;
        const real_t v = nu[i] = BETA2 * nu[i] + (real_t(1) - BETA2) * g * g;
        const real_t before = w[i];
        const DistillDecay d = decays[i];
        const real_t decay = d == DistillDecay::WEIGHT          ? wd
                             : d == DistillDecay::HEAD          ? head_wd
                             : d == DistillDecay::POLICY_HEAD   ? policy_wd
                             : d == DistillDecay::PATTERN_TABLE ? table_wd
                                                                : real_t(0);
        w[i] -= lr * (m / debias1 / (sqrt(v / debias2) + EPSILON) + decay * w[i]);
        const real_t update = w[i] - before;
        sums.grad = g * g;
        if (d != DistillDecay::NONE) sums.weight = before * before, sums.update = update * update;
    }
    if (block_sum<THREADS>(sums)) squares[blockIdx.x] = sums;
}

static __global__ void k_reduce_step(const real_t* __restrict__ metrics_buf, int count,
                                     const trainer::Squares* __restrict__ squares, int parts,
                                     const double* __restrict__ raw_grad_norm, double* __restrict__ out) {
    // 0: policy_loss, 1: value_loss, 2: value_error, 3: policy_entropy, 4: grad_norm, 5: weight_norm, 6: update_norm
    const int b = blockIdx.x;
    if (b == 4) {
        if (threadIdx.x == 0) out[4] = *raw_grad_norm;
        return;
    }
    double sum = 0.0;
    if (b < 4) {
        for (int i = threadIdx.x; i < count; i += THREADS) sum += double(metrics_buf[size_t(i) * 4 + b]);
        if (block_sum<THREADS>(sum)) out[b] = sum / double(count);
    } else {
        for (int i = threadIdx.x; i < parts; i += THREADS)
            sum += b == 5 ? double(squares[i].weight) : double(squares[i].update);
        if (block_sum<THREADS>(sum)) out[b] = sqrt(sum);
    }
}

inline void write_config_json(const std::string& path, const DistillConfig& cfg, const DatasetLoader& loader) {
    std::ostringstream os;
    os << "{\n"
       << "  \"data\": " << in_quotes(cfg.loader.data) << ",\n"
       << "  \"max_shards\": " << cfg.loader.max_shards << ",\n"
       << "  \"holdout_games\": " << cfg.loader.holdout_games << ",\n"
       << "  \"holdout_shards\": " << cfg.loader.holdout_shards << ",\n"
       << "  \"max_holdout\": " << cfg.loader.max_holdout << ",\n"
       << "  \"all_positions\": " << (cfg.loader.all_positions ? "true" : "false") << ",\n"
       << "  \"include_solve_lines\": " << (cfg.loader.include_solve_lines ? "true" : "false") << ",\n"
       << "  \"dedup_cap\": " << cfg.loader.dedup_cap << ",\n"
       << "  \"sample_mode\": " << in_quotes(cfg.loader.sample_mode) << ",\n"
       << "  \"weight_metric\": " << in_quotes(cfg.loader.weight_metric) << ",\n"
       << "  \"weight_scale\": " << shortest(cfg.loader.weight_scale) << ",\n"
       << "  \"weight_power\": " << shortest(cfg.loader.weight_power) << ",\n"
       << "  \"weight_cap\": " << shortest(cfg.loader.weight_cap) << ",\n"
       << "  \"close_weight\": " << shortest(cfg.loader.close_weight) << ",\n"
       << "  \"close_margin\": " << cfg.loader.close_margin << ",\n"
       << "  \"sample_weight_mode\": " << in_quotes(cfg.loader.sample_weight_mode) << ",\n"
       << "  \"augment_symmetry\": " << (cfg.loader.augment_symmetry ? "true" : "false") << ",\n"
       << "  \"arch\": " << in_quotes(cfg.arch) << ",\n"
       << "  \"tile\": " << cfg.tile << ",\n"
       << "  \"back_boards\": " << cfg.back_boards << ",\n"
       << "  \"from\": " << in_quotes(cfg.from) << ",\n"
       << "  \"freeze_trunk\": " << (cfg.freeze_trunk ? "true" : "false") << ",\n"
       << "  \"eval_bins\": " << in_quotes(cfg.eval_bins) << ",\n"
       << "  \"epochs\": " << cfg.epochs << ",\n"
       << "  \"steps_per_epoch\": " << cfg.steps_per_epoch << ",\n"
       << "  \"batch\": " << cfg.batch << ",\n"
       << "  \"seed\": " << cfg.seed << ",\n"
       << "  \"lr\": " << shortest(cfg.lr) << ",\n"
       << "  \"lr_min\": " << shortest(cfg.lr_min) << ",\n"
       << "  \"warmup_steps\": " << cfg.warmup_steps << ",\n"
       << "  \"lr_schedule\": " << in_quotes(cfg.lr_schedule) << ",\n"
       << "  \"lr_step_gamma\": " << shortest(cfg.lr_step_gamma) << ",\n"
       << "  \"lr_step_at\": " << in_quotes(cfg.lr_step_at) << ",\n"
       << "  \"weight_decay\": " << shortest(cfg.weight_decay) << ",\n"
       << "  \"head_weight_decay\": " << shortest(cfg.head_weight_decay) << ",\n"
       << "  \"policy_weight_decay\": " << shortest(cfg.policy_weight_decay) << ",\n"
       << "  \"table_weight_decay\": " << shortest(cfg.table_weight_decay) << ",\n"
       << "  \"grad_clip\": " << shortest(cfg.grad_clip) << ",\n"
       << "  \"policy_weight\": " << shortest(cfg.policy_weight) << ",\n"
       << "  \"margin_weight\": " << shortest(cfg.margin_weight) << ",\n"
       << "  \"average_epochs\": " << shortest(cfg.average_epochs) << ",\n"
       << "  \"statistics_batches\": " << cfg.statistics_batches << ",\n"
       << "  \"eval_every\": " << cfg.eval_every << ",\n"
       << "  \"save_every\": " << cfg.save_every << ",\n"
       << "  \"policy_target\": " << in_quotes(policy_target_name(cfg.targets.policy.mode)) << ",\n"
       << "  \"use_early_visits\": " << (cfg.targets.use_early_visits ? "true" : "false") << ",\n"
       << "  \"visit_temp\": " << shortest(cfg.targets.policy.visit_temperature) << ",\n"
       << "  \"c_puct\": " << shortest(cfg.targets.policy.c_init) << ",\n"
       << "  \"gumbel_c_visit\": " << shortest(cfg.targets.policy.c_visit) << ",\n"
       << "  \"gumbel_c_scale\": " << shortest(cfg.targets.policy.c_scale) << ",\n"
       << "  \"teacher_temp\": " << shortest(cfg.targets.policy.teacher_temperature) << ",\n"
       << "  \"value_target\": " << in_quotes(value_target_name(cfg.targets.value.mode)) << ",\n"
       << "  \"q_mix_alpha\": " << shortest(cfg.targets.value.mode == ValueTargetMode::PHASE_DECAY ? cfg.targets.value.alpha_max : cfg.targets.value.alpha) << ",\n"
       << "  \"q_mix_decay\": " << in_quotes(cfg.targets.value.decay == PhaseDecaySchedule::EXP ? "exp" : "linear") << ",\n"
       << "  \"q_mix_horizon\": " << shortest(cfg.targets.value.horizon) << ",\n"
       << "  \"q_mix_max_horizon\": " << cfg.targets.value.max_horizon << ",\n"
       << "  \"margin_loss\": " << in_quotes(margin_loss_name(cfg.targets.margin.mode)) << ",\n"
       << "  \"hl_sigma\": " << shortest(cfg.targets.margin.hl_sigma) << ",\n"
       << "  \"huber_delta\": " << shortest(cfg.targets.margin.huber_delta) << ",\n"
       << "  \"huber_weight\": " << shortest(cfg.targets.margin.hybrid_huber_weight) << ",\n"
       << "  \"close_loss_mode\": " << in_quotes(close_loss_name(cfg.targets.close_loss)) << ",\n"
       << "  \"close_loss_sigma\": " << shortest(cfg.targets.close_loss.sigma) << ",\n"
       << "  \"close_loss_min_weight\": " << shortest(cfg.targets.close_loss.w_min) << ",\n"
       << "  \"aux_soft_weight\": " << shortest(cfg.aux.w_soft_policy) << ",\n"
       << "  \"aux_soft_temp\": " << shortest(cfg.aux.soft_policy_temp) << ",\n"
       << "  \"aux_reply_weight\": " << shortest(cfg.aux.w_opp_reply) << ",\n"
       << "  \"aux_optimistic_weight\": " << shortest(cfg.aux.w_optimistic_policy) << ",\n"
       << "  \"aux_optimistic_scale\": " << shortest(cfg.aux.optimistic_scale) << ",\n"
       << "  \"aux_ownership_weight\": " << shortest(cfg.aux.w_ownership) << ",\n"
       << "  \"aux_short_value_weight\": " << shortest(cfg.aux.w_short_value) << ",\n"
       << "  \"aux_short_value_early_weight\": " << shortest(cfg.aux.w_short_value_early) << ",\n"
       << "  \"aux_wdl_weight\": " << shortest(cfg.aux.w_wdl) << ",\n"
       << "  \"aux_teacher_policy_weight\": " << shortest(cfg.aux.w_teacher_policy_kl) << ",\n"
       << "  \"aux_teacher_policy_temp\": " << shortest(cfg.aux.teacher_policy_temp) << ",\n"
       << "  \"aux_teacher_margin_weight\": " << shortest(cfg.aux.w_teacher_margin_kl) << ",\n"
       << "  \"aux_teacher_margin_temp\": " << shortest(cfg.aux.teacher_margin_temp) << ",\n"
       << "  \"train_positions\": " << loader.total_train_positions() << ",\n"
       << "  \"holdout_positions\": " << loader.total_holdout_positions() << "\n"
       << "}\n";
    replace_file(path, os.str());
}

}  // namespace trainer_detail

template <NetworkLike<Othello> Network, class Heads = GameHeads, class TargetBuilder = Track3TargetBuilder,
          class AuxHook = NoAuxHeads>
class DistillTrainer {
    using Sample = typename TargetBuilder::Sample;

  public:
    DistillTrainer(const DistillConfig& cfg, const DatasetLoader& loader, TargetBuilder target_builder = {},
                   AuxHook aux_hook = {})
        : cfg_(cfg), loader_(loader), target_builder_(std::move(target_builder)), aux_(std::move(aux_hook)),
          net_(cfg.batch, Mode::TRAIN), rng_{uint64_t(cfg.seed) * 0x9e3779b97f4a7c15ULL ^ 0x517cc1b727220a95ULL} {
        if (cfg_.out_dir.empty()) throw std::runtime_error("--dir is required");
        if (cfg_.batch <= 0) throw std::runtime_error("--batch must be positive");
        if (cfg_.freeze_trunk) {
            if (cfg_.from.empty()) throw std::runtime_error("--freeze-trunk needs --from: the network to fit heads to");
            if constexpr (requires { aux_.active(); })
                if (!aux_.active()) throw std::runtime_error("--freeze-trunk needs an auxiliary head with a weight over 0");
        }
        if (cfg_.epochs < 0) throw std::runtime_error("--epochs must be >= 0");
        if (loader_.total_train_positions() == 0) throw std::runtime_error("no training positions loaded");

        std::filesystem::create_directories(cfg_.out_dir + "/weights");
        params_ = Network::params();
        in_files_ = file_tensors(params_, Network::STATISTICS);
        size_ = size_of(params_);
        parts_ = blocks_of(size_, trainer_detail::THREADS);
        stat_blocks_ = Network::STATISTICS / trainer::THREADS + 1;

        // Per-weight decay tags (supporting separate --policy-weight-decay for square.w / pool_linear.w / pass.w).
        std::vector<trainer_detail::DistillDecay> host_decays(size_);
        for (const Param& p : params_) {
            trainer_detail::DistillDecay d = trainer_detail::DistillDecay::NONE;
            if (p.frozen) d = trainer_detail::DistillDecay::FROZEN;
            else if (p.decay == Decay::WEIGHT) d = trainer_detail::DistillDecay::WEIGHT;
            else if (p.decay == Decay::HEAD)
                d = trainer_detail::is_policy_head_param(p.name)    ? trainer_detail::DistillDecay::POLICY_HEAD
                    : trainer_detail::is_pattern_table_param(p.name) ? trainer_detail::DistillDecay::PATTERN_TABLE
                                                                     : trainer_detail::DistillDecay::HEAD;
            for (int i = 0; i < p.size(); i++) host_decays[p.offset + i] = d;
            if (p.name == "square.w") square_w_offset_ = p.offset, square_w_size_ = p.size();
        }
        gpu_decays_ = device<trainer_detail::DistillDecay>(size_);
        to_device(gpu_decays_, host_decays.data(), size_);

        // Allocate trainer & EMA buffers.
        state_ = {device<real_t>(size_), device<real_t>(size_), device<real_t>(size_),
                  {device<real_t>(Network::STATISTICS), device<real_t>(Network::STATISTICS)}, 0};
        gpu_average_ = device<real_t>(size_);
        avg_stats_ = {device<real_t>(Network::STATISTICS), device<real_t>(Network::STATISTICS)};
        normal_ = {device<real_t>(Network::STATISTICS), device<real_t>(Network::STATISTICS)};
        pooled_ = {device<real_t>(Network::STATISTICS), device<real_t>(Network::STATISTICS)};
        spread_ = device<real_t>(Network::STATISTICS);

        // Initialize from scratch or load --from checkpoint.
        if (!cfg_.from.empty()) {
            const std::vector<real_t> init_all = from_tensors(read_weights(cfg_.from), cfg_.from, in_files_);
            average_.assign(init_all.begin(), init_all.begin() + size_);
            to_device(state_.weights, average_.data(), size_);
            to_device(gpu_average_, average_.data(), size_);
            to_device(avg_stats_.mean, init_all.data() + size_, Network::STATISTICS);
            to_device(avg_stats_.var, init_all.data() + size_ + Network::STATISTICS, Network::STATISTICS);
            if (cfg_.freeze_trunk) prepare(net_, state_.weights);
        } else {
            average_ = initial_weights(params_, rng_);
            to_device(state_.weights, average_.data(), size_);
            to_device(gpu_average_, average_.data(), size_);
            const std::vector<real_t> ones(Network::STATISTICS, real_t(1));
            to_device(avg_stats_.var, ones.data(), Network::STATISTICS);
        }

        host_batch_.resize(size_t(cfg_.batch));
        gpu_batch_ = device<Sample>(cfg_.batch);
        gpu_inputs_ = device<Othello::Input>(cfg_.batch);
        outputs_[0] = device<real_t>(size_t(cfg_.batch) * Othello::ACTIONS);
        outputs_[1] = device<real_t>(size_t(cfg_.batch) * othello::MARGINS);
        output_grads_[0] = device<real_t>(size_t(cfg_.batch) * Othello::ACTIONS);
        output_grads_[1] = device<real_t>(size_t(cfg_.batch) * othello::MARGINS);
        grads_ = device<real_t>(size_);
        metrics_buf_ = device<real_t>(size_t(cfg_.batch) * 4);
        block_sq_ = device<double>(parts_);
        gpu_grad_scale_ = device<real_t>(1);
        gpu_grad_norm_ = device<double>(1);
        squares_ = device<trainer::Squares>(parts_);
        gpu_step_report_ = device<double>(7);

        if constexpr (AuxHook::ENABLED) {
            aux_.init(cfg_.batch, rng_);
            if constexpr (requires { net_.set_aux_grads(aux_.spatial_grad_ptr(), aux_.pooled_grad_ptr()); }) {
                net_.set_aux_grads(aux_.spatial_grad_ptr(), aux_.pooled_grad_ptr());
            }
        }

        setup_eval_bins();
        trainer_detail::write_config_json(cfg_.out_dir + "/config.json", cfg_, loader_);
    }

    int run() {
        if (cfg_.freeze_trunk) return fit_aux_heads();
        const double t0 = seconds_now();
        const int steps_per_epoch =
            cfg_.steps_per_epoch > 0 ? cfg_.steps_per_epoch
                                     : std::max(1, int(loader_.total_train_positions() / size_t(cfg_.batch)));
        const int64_t total_steps = int64_t(cfg_.epochs) * int64_t(steps_per_epoch);
        const float eff_policy_wd = cfg_.policy_weight_decay >= 0.0f ? cfg_.policy_weight_decay : cfg_.head_weight_decay;
        const float eff_table_wd = cfg_.table_weight_decay >= 0.0f ? cfg_.table_weight_decay : cfg_.head_weight_decay;

        // Epoch 0 baseline evaluation when fine-tuning or if epochs == 0.
        if (!cfg_.from.empty() || cfg_.epochs == 0) {
            Metrics m0;
            evaluate(m0);
            m0["train_positions"] = double(loader_.total_train_positions());
            m0["holdout_positions"] = double(loader_.total_holdout_positions());
            add_weight_health_metrics(m0);
            write_metrics_row(0, m0);
            print_epoch(0, m0, " (init)");
        }

        double best_score = 1e30;
        bool saved_best = false;

        for (int ep = 1; ep <= cfg_.epochs; ep++) {
            const double ep_t0 = seconds_now();
            float cur_lr = cfg_.lr;
            double pl_sum = 0, vl_sum = 0, ve_sum = 0, ent_sum = 0, gn_sum = 0, wn_sum = 0, un_sum = 0;

            for (int s = 0; s < steps_per_epoch; s++) {
                cur_lr = lr_at_step(cfg_, state_.steps, total_steps);
                prepare_batch();

                const double debias = state_.steps ? 1.0 - std::pow(0.9, double(state_.steps)) : 1.0;
                LAUNCH(stat_blocks_, trainer::THREADS, trainer::k_debias, state_.running, Network::STATISTICS,
                       real_t(debias), normal_);

                const auto params = target_builder_.params();
                auto make_aux_ctx = [&]() {
                    const real_t* sp = nullptr;
                    const real_t* pl = nullptr;
                    if constexpr (requires { net_.aux_spatial_features(); }) sp = net_.aux_spatial_features();
                    if constexpr (requires { net_.aux_pooled_features(); }) pl = net_.aux_pooled_features();
                    return AuxContext{cfg_.batch, gpu_inputs_, outputs_, output_grads_, state_.weights, grads_, sp, pl};
                };
                auto fwd_loss_bwd = [&] {
                    LAUNCH(blocks_of(cfg_.batch, trainer_detail::THREADS), trainer_detail::THREADS,
                           trainer_detail::k_extract_inputs<Sample>, gpu_batch_, cfg_.batch, gpu_inputs_);
                    net_.forward(Mode::TRAIN, state_.weights, normal_, gpu_inputs_, cfg_.batch, outputs_);
                    LAUNCH(blocks_of(cfg_.batch, trainer_detail::THREADS), trainer_detail::THREADS,
                           (trainer_detail::k_distill_losses<TargetBuilder, Sample, decltype(params)>), gpu_batch_,
                           cfg_.batch, params, outputs_[0], outputs_[1], real_t(cfg_.policy_weight),
                           real_t(cfg_.margin_weight), output_grads_[0], output_grads_[1], metrics_buf_);
                    if constexpr (AuxHook::ENABLED) {
                        aux_.forward(make_aux_ctx());
                    }
                    net_.backward(state_.weights, gpu_inputs_, cfg_.batch, output_grads_, grads_);
                    if constexpr (AuxHook::ENABLED) {
                        aux_.backward(make_aux_ctx());
                    }
                };

                if constexpr (!AuxHook::ENABLED || AuxHook::GRAPH_SAFE) {
                    graph_.run(gpu_batch_, fwd_loss_bwd);
                } else {
                    fwd_loss_bwd();
                }

                LAUNCH(stat_blocks_, trainer::THREADS, trainer::k_running, normal_, Network::STATISTICS, real_t(0.9),
                       state_.running);
                state_.steps++;

                LAUNCH(parts_, trainer_detail::THREADS, trainer_detail::k_grad_sq_norm, grads_, gpu_decays_, size_,
                       block_sq_);
                LAUNCH(1, trainer_detail::THREADS, trainer_detail::k_grad_clip_scale, block_sq_, parts_,
                       real_t(cfg_.grad_clip), gpu_grad_scale_, gpu_grad_norm_);
                LAUNCH(parts_, trainer_detail::THREADS, trainer_detail::k_distill_adamw, state_.weights, state_.mu,
                       state_.nu, grads_, gpu_decays_, size_, real_t(cur_lr), real_t(cfg_.weight_decay),
                       real_t(cfg_.head_weight_decay), real_t(eff_policy_wd), real_t(eff_table_wd),
                       real_t(1.0 - std::pow(0.9, double(state_.steps))),
                       real_t(1.0 - std::pow(0.999, double(state_.steps))), gpu_grad_scale_, squares_);

                if constexpr (AuxHook::ENABLED) aux_.step(cur_lr, cfg_.head_weight_decay, cfg_.grad_clip);

                LAUNCH(7, trainer_detail::THREADS, trainer_detail::k_reduce_step, metrics_buf_, cfg_.batch, squares_,
                       parts_, gpu_grad_norm_, gpu_step_report_);
                const auto rep = to_host(gpu_step_report_, 7);
                if (!std::isfinite(rep[0]) || !std::isfinite(rep[1]) || !std::isfinite(rep[4])) {
                    throw std::runtime_error("non-finite loss or gradient at epoch " + std::to_string(ep));
                }
                pl_sum += rep[0], vl_sum += rep[1], ve_sum += rep[2], ent_sum += rep[3];
                gn_sum += rep[4], wn_sum += rep[5], un_sum += rep[6];
            }

            if constexpr (requires { &Network::between_epochs; }) {
                Metrics net_m;
                net_.between_epochs(state_, ep, rng_, net_m);
            }

            // Update EMA weights (matching core/run.cuh norm-preserving move_average).
            const float share =
                cfg_.average_epochs <= 1.0f ? 1.0f : (1.0f / std::min(cfg_.average_epochs, float(ep)));
            move_average(params_, average_, to_host(state_.weights, size_), share);
            to_device(gpu_average_, average_.data(), size_);

            const bool do_eval = (ep == cfg_.epochs) || (cfg_.eval_every > 0 && ep % cfg_.eval_every == 0);
            const bool do_save = (cfg_.save_every > 0 && ep % cfg_.save_every == 0);
            if (do_eval || do_save) recompute_average_stats();

            if (do_save) {
                char fname[64];
                std::snprintf(fname, sizeof(fname), "/weights/%06d.weights", ep);
                save_weights(cfg_.out_dir + fname);
            }

            if (do_eval) {
                Metrics m;
                const double inv_s = 1.0 / double(steps_per_epoch);
                m["learning_rate"] = cur_lr;
                m["policy_loss"] = pl_sum * inv_s;
                m["policy_kl"] = (pl_sum - ent_sum) * inv_s;
                m["margin_loss"] = vl_sum * inv_s;
                m["margin_error"] = ve_sum * inv_s;
                m["grad_norm"] = gn_sum * inv_s;
                m["weight_norm"] = wn_sum * inv_s;
                m["update_ratio"] = (wn_sum > 0.0) ? (un_sum / wn_sum) : 0.0;
                m["passes"] = double(state_.steps) * double(cfg_.batch) / double(loader_.total_train_positions());
                m["steps"] = double(state_.steps);
                if constexpr (AuxHook::ENABLED) aux_.metrics(m);
                evaluate(m);
                add_weight_health_metrics(m);
                m["epoch_seconds"] = seconds_now() - ep_t0;
                write_metrics_row(ep, m);
                print_epoch(ep, m, "");

                const double score = pick_selection_score(m);
                if (std::isfinite(score) && score < best_score) {
                    best_score = score;
                    save_weights(cfg_.out_dir + "/weights/best.weights");
                    saved_best = true;
                }
            }
        }

        if (cfg_.epochs == 0) recompute_average_stats();
        save_weights(cfg_.out_dir + "/weights/final.weights");
        if (!saved_best) save_weights(cfg_.out_dir + "/weights/best.weights");
        if (!cfg_.quiet) printf("done in %.1f s -> %s\n", seconds_now() - t0, cfg_.out_dir.c_str());
        return 0;
    }

    const std::vector<real_t>& averaged_weights() const { return average_; }
    const TrainerState& state() const { return state_; }
    const AuxHook& aux() const { return aux_; }

  private:
    // Epochs of the auxiliary heads alone. The network's features are those it has for play, by --from's statistics, and
    // what is saved of it is what --from has
    int fit_aux_heads() {
        if constexpr (requires { aux_.active(); net_.aux_spatial_features(); }) {
            const double t0 = seconds_now();
            const size_t positions = loader_.total_train_positions();
            const int steps = cfg_.steps_per_epoch > 0 ? cfg_.steps_per_epoch : std::max(1, int(positions / size_t(cfg_.batch)));
            for (int ep = 1; ep <= cfg_.epochs; ep++) {
                const double from = seconds_now();
                float lr = cfg_.lr;
                for (int s = 0; s < steps; s++) {
                    lr = lr_at_step(cfg_, state_.steps++, int64_t(cfg_.epochs) * steps);
                    prepare_batch();
                    graph_.run(gpu_batch_, [&] {
                        LAUNCH(blocks_of(cfg_.batch, trainer_detail::THREADS), trainer_detail::THREADS,
                               trainer_detail::k_extract_inputs<Sample>, gpu_batch_, cfg_.batch, gpu_inputs_);
                        net_.forward(Mode::PLAY, state_.weights, avg_stats_, gpu_inputs_, cfg_.batch, outputs_);
                        aux_.forward({cfg_.batch, gpu_inputs_, outputs_, output_grads_, state_.weights, grads_,
                                      net_.aux_spatial_features(), net_.aux_pooled_features()});
                    });
                    aux_.step(lr, cfg_.head_weight_decay, cfg_.grad_clip);
                }
                Metrics m{{"learning_rate", lr}, {"steps", double(state_.steps)},
                          {"passes", double(state_.steps) * cfg_.batch / double(positions)}};
                aux_.metrics(m);
                if (!std::isfinite(m["aux_total_loss"])) throw std::runtime_error("an auxiliary loss isn't finite");
                m["epoch_seconds"] = seconds_now() - from;
                write_metrics_row(ep, m);
                if (cfg_.quiet) continue;
                printf("epoch %3d/%d:", ep, cfg_.epochs);
                for (const auto& [name, value] : m) printf(" %s=%.4g", name.c_str(), value);
                printf("\n"), fflush(stdout);
            }
            for (const char* name : {"final", "best"}) save_weights(cfg_.out_dir + "/weights/" + name + ".weights");
            if (!cfg_.quiet) printf("done in %.1f s -> %s\n", seconds_now() - t0, cfg_.out_dir.c_str());
            return 0;
        } else {
            throw std::runtime_error("--freeze-trunk: this network has no auxiliary heads");
        }
    }

    struct LoadedEvalBin {
        EvalBinSpec spec;
        std::unique_ptr<EngineScore<Network, Heads>> scorer;
    };

    void setup_eval_bins() {
        std::vector<EvalBinSpec> specs;
        if (cfg_.eval_bins.empty()) {
            const std::string def = engine_set_path();
            if (std::filesystem::exists(def)) specs.push_back({"default", def, false});
        } else {
            specs = parse_eval_bins(cfg_.eval_bins);
        }
        for (const EvalBinSpec& sp : specs) {
            if (!std::filesystem::exists(sp.path)) {
                throw std::runtime_error("eval bin file not found: " + sp.path);
            }
            const auto positions = read_engine_set(sp.path);
            if (positions.empty()) throw std::runtime_error("eval bin file is empty: " + sp.path);
            LoadedEvalBin b;
            b.spec = sp;
            b.scorer = std::make_unique<EngineScore<Network, Heads>>(positions, Margin::CLEAR_WIN);
            eval_bins_.push_back(std::move(b));
        }
    }

    void prepare_batch(bool for_stats = false) {
        loader_.draw_batch(cfg_.batch, rng_, [&](int slot, const RowView& row, int sym, float loss_w) {
            target_builder_.build(row, sym, loss_w, host_batch_[slot]);
            if constexpr (AuxHook::ENABLED) {
                if (!for_stats) aux_.pack_sample(slot, row, sym, loss_w);
            }
        });
        if constexpr (requires { target_builder_.finalize_batch(host_batch_); }) {
            target_builder_.finalize_batch(host_batch_);
        }
        to_device(gpu_batch_, host_batch_.data(), size_t(cfg_.batch));
        if constexpr (AuxHook::ENABLED) {
            if (!for_stats) aux_.upload_batch(cfg_.batch);
        }
    }

    void recompute_average_stats() {
        const int n_batches = std::max(1, cfg_.statistics_batches);
        for (real_t* a : {pooled_.mean, pooled_.var, spread_}) {
            CHECK_CUDA(cudaMemset(a, 0, Network::STATISTICS * sizeof(real_t)));
        }
        for (int b = 1; b <= n_batches; b++) {
            prepare_batch(/*for_stats=*/true);
            const double debias = state_.steps ? 1.0 - std::pow(0.9, double(state_.steps)) : 1.0;
            LAUNCH(stat_blocks_, trainer::THREADS, trainer::k_debias, state_.running, Network::STATISTICS,
                   real_t(debias), normal_);
            LAUNCH(blocks_of(cfg_.batch, trainer_detail::THREADS), trainer_detail::THREADS,
                   trainer_detail::k_extract_inputs<Sample>, gpu_batch_, cfg_.batch, gpu_inputs_);
            net_.forward(Mode::TRAIN, gpu_average_, normal_, gpu_inputs_, cfg_.batch, nullptr);
            LAUNCH(stat_blocks_, trainer::THREADS, trainer::k_pool, normal_, Network::STATISTICS, b, pooled_, spread_);
        }
        LAUNCH(stat_blocks_, trainer::THREADS, trainer::k_pooled, pooled_, spread_, Network::STATISTICS, n_batches,
               avg_stats_);
    }

    void eval_holdout(Metrics& metrics) {
        const size_t n = loader_.total_holdout_positions();
        if (n == 0) return;

        prepare(net_, gpu_average_);
        const size_t chunk_cap = size_t(std::min(cfg_.batch, 512));
        std::vector<Othello::Input> chunk_inputs;
        chunk_inputs.reserve(chunk_cap);

        double ploss_sum = 0, pkl_sum = 0, top1_sum = 0, mloss_sum = 0, mmae_z_sum = 0, mmae_q_sum = 0;

        for (size_t from = 0; from < n; from += chunk_cap) {
            const size_t cnt = std::min(chunk_cap, n - from);
            chunk_inputs.resize(cnt);
            for (size_t i = 0; i < cnt; i++) chunk_inputs[i] = loader_.holdout_row(from + i).input();

            to_device(gpu_inputs_, chunk_inputs.data(), cnt);
            net_.forward(Mode::PLAY, gpu_average_, avg_stats_, gpu_inputs_, int(cnt), outputs_);

            const auto pol_host = to_host(outputs_[0], cnt * Othello::ACTIONS);
            const auto mar_host = to_host(outputs_[1], cnt * othello::MARGINS);

            for (size_t i = 0; i < cnt; i++) {
                const RowView row = loader_.holdout_row(from + i);
                float target_p[Othello::ACTIONS];
                if (row.dense_visit_policy(target_p) == 0) {
                    std::fill_n(target_p, Othello::ACTIONS, 0.0f);
                    target_p[row.action()] = 1.0f;
                }
                uint8_t legal_bytes[9];
                legal_mask_to_bytes(row.legal(), legal_bytes);
                auto is_legal = [&](int a) { return ((legal_bytes[a / 8] >> (a % 8)) & 1) != 0; };

                // Policy cross-entropy, KL, and top-1 agreement.
                const real_t* pl = &pol_host[i * Othello::ACTIONS];
                double most = -1e30, z = 0.0, ce = 0.0, ent = 0.0;
                int pred_top = -1, targ_top = -1;
                for (int a = 0; a < Othello::ACTIONS; a++) {
                    if (!is_legal(a)) continue;
                    most = std::max(most, double(pl[a]));
                    if (pred_top < 0 || pl[a] > pl[pred_top]) pred_top = a;
                    if (targ_top < 0 || target_p[a] > target_p[targ_top]) targ_top = a;
                }
                for (int a = 0; a < Othello::ACTIONS; a++) {
                    if (is_legal(a)) z += std::exp(double(pl[a]) - most);
                }
                const double log_z = std::log(z);
                for (int a = 0; a < Othello::ACTIONS; a++) {
                    const double p = target_p[a];
                    if (!(p > 0.0)) continue;
                    ent -= p * std::log(p);
                    ce -= p * (double(pl[a]) - most - log_z);
                }
                ploss_sum += ce;
                pkl_sum += std::max(0.0, ce - ent);
                top1_sum += double(pred_top == targ_top);

                // Margin cross-entropy and MAE against both exact outcome margin and search_value.
                const real_t* ml = &mar_host[i * othello::MARGINS];
                double m_most = double(ml[0]), m_z = 0.0, m_val = 0.0;
                for (int b = 1; b < othello::MARGINS; b++) m_most = std::max(m_most, double(ml[b]));
                for (int b = 0; b < othello::MARGINS; b++) {
                    const double e = std::exp(double(ml[b]) - m_most);
                    m_z += e;
                    m_val += e * double(2 * b - 64);
                }
                m_val /= m_z;
                const int bin = std::clamp((int(row.margin()) + 64) / 2, 0, othello::MARGINS - 1);
                mloss_sum += std::log(m_z) - (double(ml[bin]) - m_most);
                mmae_z_sum += std::fabs(m_val - double(row.margin()));
                mmae_q_sum += std::fabs(m_val - double(row.search_value()));
            }
        }

        const double inv = 1.0 / double(n);
        metrics["holdout_policy_loss"] = ploss_sum * inv;
        metrics["holdout_policy_kl"] = pkl_sum * inv;
        metrics["holdout_policy_top1"] = top1_sum * inv;
        metrics["holdout_margin_loss"] = mloss_sum * inv;
        metrics["holdout_margin_mae"] = mmae_z_sum * inv;
        metrics["holdout_margin_mae_q"] = mmae_q_sum * inv;
    }

    void evaluate(Metrics& metrics) {
        eval_holdout(metrics);
        const bool multi = eval_bins_.size() > 1;
        for (size_t i = 0; i < eval_bins_.size(); i++) {
            Metrics em;
            (*eval_bins_[i].scorer)(gpu_average_, avg_stats_, em);
            if (i == 0) {
                for (const auto& [k, v] : em) metrics[k] = v;
            }
            if (multi || eval_bins_[i].spec.explicit_name) {
                const std::string prefix = "eval_" + eval_bins_[i].spec.name + "_";
                for (const auto& [k, v] : em) metrics[prefix + k] = v;
            }
        }
    }

    void add_weight_health_metrics(Metrics& metrics) const {
        if (square_w_offset_ >= 0 && square_w_size_ > 0) {
            double sq = 0.0, max_abs = 0.0;
            for (int i = 0; i < square_w_size_; i++) {
                const double v = double(average_[square_w_offset_ + i]);
                sq += v * v;
                max_abs = std::max(max_abs, std::fabs(v));
            }
            metrics["square_w_norm"] = std::sqrt(sq);
            metrics["square_w_max_abs"] = max_abs;
        }
    }

    double pick_selection_score(const Metrics& m) const {
        if (auto it = m.find("engine_margin_mae"); it != m.end()) return it->second;
        if (auto it = m.find("holdout_margin_mae"); it != m.end()) return it->second;
        if (auto it = m.find("margin_loss"); it != m.end()) {
            const auto pit = m.find("policy_loss");
            return (pit != m.end() ? pit->second : 0.0) + double(cfg_.margin_weight) * it->second;
        }
        return 1e30;
    }

    void save_weights(const std::string& path) const {
        std::vector<real_t> pub = average_;
        for (const real_t* ptr : {avg_stats_.mean, avg_stats_.var}) {
            const auto h = to_host(ptr, Network::STATISTICS);
            pub.insert(pub.end(), h.begin(), h.end());
        }
        write_weights(path, to_tensors(pub, in_files_));
        // and beside x.weights, which is for play alone, x.aux: the auxiliary heads, for more training
        if constexpr (requires { aux_.bank()->tensors(); })
            if (aux_.bank()) write_weights(std::filesystem::path(path).replace_extension(".aux"), aux_.bank()->tensors());
    }

    void write_metrics_row(int ep, const Metrics& m) const {
        std::map<std::string, std::string> fields;
        for (const auto& [name, value] : m) fields[name] = std::isfinite(value) ? shortest(float(value)) : "null";
        append_row(cfg_.out_dir + "/metrics.jsonl", ep, fields);
    }

    void print_epoch(int ep, const Metrics& m, const char* tag) const {
        if (cfg_.quiet) return;
        printf("epoch %3d/%d%s:", ep, cfg_.epochs, tag);
        auto show = [&](const char* key, const char* label) {
            if (auto it = m.find(key); it != m.end()) printf(" %s=%.4f", label, it->second);
        };
        show("policy_loss", "ploss");
        show("margin_loss", "mloss");
        show("aux_total_loss", "aux");
        show("holdout_policy_kl", "h_kl");
        show("holdout_margin_mae", "h_mae");
        show("engine_margin_mae", "e_mae");
        show("engine_top1", "e_top1");
        show("engine_v1_pair", "v1_pair");
        show("square_w_max_abs", "sq_max");
        if (auto it = m.find("epoch_seconds"); it != m.end()) printf(" (%.2fs)", it->second);
        printf("\n");
        fflush(stdout);
    }

    DistillConfig cfg_;
    const DatasetLoader& loader_;
    TargetBuilder target_builder_;
    AuxHook aux_;
    Network net_;
    Random rng_;

    std::vector<Param> params_;
    std::vector<Param> in_files_;
    int size_ = 0;
    int parts_ = 0;
    int stat_blocks_ = 0;
    int square_w_offset_ = -1;
    int square_w_size_ = 0;

    TrainerState state_{};
    trainer_detail::DistillDecay* gpu_decays_ = nullptr;
    std::vector<real_t> average_;
    real_t* gpu_average_ = nullptr;
    Statistics avg_stats_{};
    Statistics normal_{};
    Statistics pooled_{};
    real_t* spread_ = nullptr;

    std::vector<Sample> host_batch_;
    Sample* gpu_batch_ = nullptr;
    Othello::Input* gpu_inputs_ = nullptr;
    real_t* outputs_[2] = {nullptr, nullptr};
    real_t* output_grads_[2] = {nullptr, nullptr};
    real_t* grads_ = nullptr;
    real_t* metrics_buf_ = nullptr;
    double* block_sq_ = nullptr;
    real_t* gpu_grad_scale_ = nullptr;
    double* gpu_grad_norm_ = nullptr;
    trainer::Squares* squares_ = nullptr;
    double* gpu_step_report_ = nullptr;
    Graph graph_;

    std::vector<LoadedEvalBin> eval_bins_;
};

template <NetworkLike<Othello> Network, class Heads = GameHeads, class TargetBuilder, class AuxHook = NoAuxHeads>
int run_distill_with(const DistillConfig& cfg, TargetBuilder target_builder = {}, AuxHook aux_hook = {}) {
    const double t0 = seconds_now();
    if (!cfg.quiet) printf("loading datasets: %s\n", cfg.loader.data.c_str()), fflush(stdout);
    DatasetLoader loader(cfg.loader);
    if (!cfg.quiet) {
        for (const SourceStats& st : loader.source_stats()) {
            printf("  source %s (ratio=%.3f): %zu shards, %zu train games, %zu holdout games, "
                   "%zu train pos (%zu solve, %zu dedup dropped), %zu holdout pos\n",
                   st.path.c_str(), st.ratio, st.shards, st.train_games, st.holdout_games, st.kept_train_positions,
                   st.kept_solve_positions, st.dedup_dropped, st.holdout_positions);
            if (st.filter == OpeningFilter::ALL) continue;
            const size_t games = st.opening_games[0] + st.opening_games[1] + st.opening_games[2];
            printf("    openings %s: %zu games kept, %zu skipped (in_dist %.2f%%, soft_ood %.2f%%, hard_ood %.2f%%), "
                   "classified in %.2f s\n",
                   OPENING_FILTERS[size_t(st.filter)], st.kept_games, games - st.kept_games,
                   100.0 * st.opening_games[0] / games, 100.0 * st.opening_games[1] / games,
                   100.0 * st.opening_games[2] / games, st.classify_seconds);
        }
        printf("loaded %zu train + %zu holdout positions in %.2f s\n", loader.total_train_positions(),
               loader.total_holdout_positions(), seconds_now() - t0);
        fflush(stdout);
    }
    // For play a network takes a tile of boards at a time, each in the place of the one before: the heads need all
    if constexpr (requires { Network::tile; })
        if (cfg.freeze_trunk) Network::tile = std::max(Network::tile, cfg.batch);
    DistillTrainer<Network, Heads, TargetBuilder, AuxHook> trainer(cfg, loader, std::move(target_builder),
                                                                   std::move(aux_hook));
    return trainer.run();
}

// Default entry point: wires Track 3 (Track3TargetBuilder) + Track 2 (Track2AuxHook) directly from DistillConfig,
// automatically requesting only the additional `.games` columns needed for enabled non-default flags.
template <NetworkLike<Othello> Network, class Heads = GameHeads>
int run_distill(const DistillConfig& cfg) {
    DistillConfig eff = cfg;
    for (const std::string& col : cfg.targets.required_columns()) eff.loader.extra_columns.push_back(col);
    for (const std::string& col : Track2AuxHook<Network>::required_columns(cfg.aux))
        eff.loader.extra_columns.push_back(col);
    return run_distill_with<Network, Heads, Track3TargetBuilder, Track2AuxHook<Network>>(
        eff, Track3TargetBuilder(eff.targets), Track2AuxHook<Network>(eff.aux));
}

template <NetworkLike<Othello> Network, class Heads, class TargetBuilder, class AuxHook = NoAuxHeads>
int run_distill(const DistillConfig& cfg, TargetBuilder target_builder, AuxHook aux_hook = {}) {
    return run_distill_with<Network, Heads, TargetBuilder, AuxHook>(cfg, std::move(target_builder),
                                                                    std::move(aux_hook));
}

}  // namespace othello::distill
