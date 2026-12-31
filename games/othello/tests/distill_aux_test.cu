// precision: float64 bf16
// Tests for Track 2 train-only auxiliary heads (games/othello/distill_aux.cuh):
// 1. Float64 exact finite-difference gradient checks (< 1e-6) for every one of the 6 heads,
//    both individually and combined, w.r.t. BOTH all internal head parameters AND all upstream
//    inputs (spatial_trunk, pooled_feats, main_policy_logits, main_margin_logits).
// 2. Gradient accumulation check (verifying AuxHeadBank adds to existing upstream grads).
// 3. Edge cases: next_action == 255, pass moves (legal == 0), optimistic_weight == 0,
//    disabled heads (weight == 0, zero grad and untouched weights across AdamW step),
//    and host `.games` / `make_aux_target` / `turn_aux_targets` helpers.
// 4. Production-size (C=128, P=64, B=32) forward/backward + AdamW step smoke test in bf16 & float64.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "../../../core/checks.cuh"
#include "../distill_aux.cuh"

namespace {

using namespace othello::distill;

__global__ void k_set_elem(real_t* buf, int idx, real_t val) { buf[idx] = val; }

__global__ void k_nudge_dir(const real_t* orig, int n, uint64_t seed, double by, real_t* out) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n) return;
    const uint64_t z = (seed ^ uint64_t(i)) * 0xbf58476d1ce4e5b9ULL;
    const double s = (((z ^ (z >> 31)) * 0x94d049bb133111ebULL) >> 63) ? 1.0 : -1.0;
    out[i] = orig[i] + real_t(by * s / sqrt(double(n)));
}

__global__ void k_copy_scalar(const double* src, double* dst) { *dst = *src; }

double dir_dot(const std::vector<real_t>& grad, uint64_t seed) {
    const int n = int(grad.size());
    const double inv = 1.0 / std::sqrt(double(n));
    double dot = 0.0;
    for (int i = 0; i < n; i++) {
        const uint64_t z = (seed ^ uint64_t(i)) * 0xbf58476d1ce4e5b9ULL;
        const double s = (((z ^ (z >> 31)) * 0x94d049bb133111ebULL) >> 63) ? 1.0 : -1.0;
        dot += double(grad[i]) * s * inv;
    }
    return dot;
}

// Fill a vector with deterministic pseudo-random values in [-scale, scale]
std::vector<real_t> rand_vec(Random& rng, size_t n, double scale = 1.0) {
    std::vector<real_t> v(n);
    for (size_t i = 0; i < n; i++) v[i] = real_t(scale * (2.0 * double(rng.uniform()) - 1.0));
    return v;
}

// Build a diverse batch of AuxTargets covering normal moves, passes, game-over next_action==255,
// masked vs unmasked next_legal, optimistic weights (0 and >0), occupied+empty end boards,
// early_search_value present/absent, loss/draw/win margins, and teacher margin logits present/absent.
std::vector<AuxTargets> make_diverse_targets(int batch, Random& rng, bool allow_pass_with_squares,
                                             bool use_masked_next_legal) {
    AuxConfig cfg;
    cfg.soft_policy_temp = 4.0f;
    std::vector<AuxTargets> out(batch);
    for (int b = 0; b < batch; b++) {
        uint64_t legal = 0;
        float visits[AUX_ACTIONS] = {};
        float tlogits[AUX_ACTIONS] = {};
        float tmargin[AUX_MARGINS] = {};
        for (int i = 0; i < AUX_MARGINS; i++) tmargin[i] = 2.0f * rng.uniform() - 1.0f;

        if (b == batch - 1 && !allow_pass_with_squares) {
            // Pure pass position
            legal = 0;
            visits[AUX_PASS] = 16.0f;
            tlogits[AUX_PASS] = 0.5f;
        } else {
            for (int a = 0; a < 64; a++) {
                if (rng.below(5) == 0) {
                    legal |= (1ULL << a);
                    visits[a] = float(1 + rng.below(100));
                    tlogits[a] = 3.0f * rng.uniform() - 1.5f;
                }
            }
            if (legal == 0) {
                legal = 0x5ULL;
                visits[0] = 10.0f;
                visits[2] = 30.0f;
                tlogits[0] = 0.4f;
                tlogits[2] = -0.3f;
            }
            if (allow_pass_with_squares) {
                visits[AUX_PASS] = float(5 + rng.below(40));
                tlogits[AUX_PASS] = 2.0f * rng.uniform() - 1.0f;
            }
        }

        uint64_t next_legal = 0;
        uint8_t next_action = AUX_NO_ACTION;
        if (b != batch - 2) {
            if (use_masked_next_legal) {
                for (int a = 0; a < 64; a++)
                    if (rng.below(4) == 0) next_legal |= (1ULL << a);
                if (next_legal == 0) next_legal = (1ULL << 7) | (1ULL << 19);
                // Pick one of the legal next moves
                int chosen = __builtin_ctzll(next_legal);
                uint64_t tmp = next_legal;
                int cnt = __builtin_popcountll(tmp);
                int pick = int(rng.below(cnt));
                for (int k = 0; k < pick; k++) tmp &= tmp - 1;
                chosen = __builtin_ctzll(tmp);
                next_action = uint8_t(chosen);
            } else {
                next_action = uint8_t((b == 0) ? AUX_PASS : int(rng.below(64)));
            }
        }

        // End board with mine, theirs, and a few empty squares
        uint64_t end_me = 0, end_opp = 0;
        for (int sq = 0; sq < 64; sq++) {
            const uint64_t r = rng.below(10);
            if (r < 4) end_me |= (1ULL << sq);
            else if (r < 8) end_opp |= (1ULL << sq);
        }

        const int8_t margins[] = {-24, 0, 18, -6, 42, 0, -10, 8};
        const int8_t margin = margins[b % 8];
        const float raw_val = (b % 3 == 0) ? float(margin) + 12.0f : float(margin) - 10.0f;
        const float search_val = float(margin) + (2.0f * rng.uniform() - 1.0f) * 8.0f;
        const float early_val = (b % 2 == 0) ? (search_val + 4.0f * (2.0f * rng.uniform() - 1.0f)) : NAN;

        out[b] = make_aux_target(legal, visits, next_action, use_masked_next_legal, next_legal, end_me, end_opp,
                                 margin, raw_val, search_val, early_val, tlogits, (b % 2 == 0) ? tmargin : nullptr,
                                 cfg);

        if (allow_pass_with_squares) {
            // Mark pass legal alongside board squares (as in core/checks.cuh) so pass_w/pass_b have non-zero grads
            out[b].is_pass = true;
            double sv = 0, ss = 0;
            for (int a = 0; a < AUX_ACTIONS; a++) {
                if (out[b].is_legal(a)) {
                    sv += visits[a];
                    ss += std::pow(double(visits[a]), 1.0 / double(cfg.soft_policy_temp));
                }
            }
            for (int a = 0; a < AUX_ACTIONS; a++) {
                out[b].visits_policy[a] = out[b].is_legal(a) ? float(visits[a] / sv) : 0.0f;
                out[b].soft_policy[a] =
                    out[b].is_legal(a) ? float(std::pow(double(visits[a]), 1.0 / double(cfg.soft_policy_temp)) / ss)
                                       : 0.0f;
            }
        }
    }
    return out;
}

#if defined(PRECISION_FLOAT64)
// Measure worst max(abs_err, rel_err) of analytical gradient vs central finite differences.
// Checks all elements if n <= max_elem_checks, otherwise checks `n_dirs` random unit directions
// across the whole tensor plus `max_elem_checks` strided individual elements.
template <class EvalFn>
double fd_error(real_t* d_buf, const std::vector<real_t>& orig, const std::vector<real_t>& analytic, EvalFn eval_loss,
                Random& rng, int max_elem_checks = 200, int n_dirs = 8) {
    constexpr double EPS = 1e-6;
    const int n = int(orig.size());
    Scope scope;
    real_t* d_orig = device<real_t>(n);
    to_device(d_orig, orig.data(), n);

    std::vector<int> elem_idxs;
    if (n <= max_elem_checks) {
        elem_idxs.resize(n);
        for (int i = 0; i < n; i++) elem_idxs[i] = i;
    } else {
        for (int k = 0; k < max_elem_checks; k++) elem_idxs.push_back(int(size_t(k) * n / max_elem_checks));
    }

    std::vector<uint64_t> seeds;
    if (n > max_elem_checks) {
        for (int d = 0; d < n_dirs; d++) seeds.push_back(rng.next() | 1ULL);
    }

    const int total_probes = int(elem_idxs.size() + seeds.size());
    double* d_vals = device<double>(2 * total_probes);

    int slot = 0;
    for (int idx : elem_idxs) {
        LAUNCH(1, 1, k_set_elem, d_buf, idx, orig[idx] + real_t(EPS));
        eval_loss();
        LAUNCH(1, 1, k_copy_scalar, eval_loss.loss_ptr(), d_vals + 2 * slot);
        LAUNCH(1, 1, k_set_elem, d_buf, idx, orig[idx] - real_t(EPS));
        eval_loss();
        LAUNCH(1, 1, k_copy_scalar, eval_loss.loss_ptr(), d_vals + 2 * slot + 1);
        LAUNCH(1, 1, k_set_elem, d_buf, idx, orig[idx]);
        slot++;
    }
    for (uint64_t seed : seeds) {
        LAUNCH(blocks_of(n, 256), 256, k_nudge_dir, d_orig, n, seed, EPS, d_buf);
        eval_loss();
        LAUNCH(1, 1, k_copy_scalar, eval_loss.loss_ptr(), d_vals + 2 * slot);
        LAUNCH(blocks_of(n, 256), 256, k_nudge_dir, d_orig, n, seed, -EPS, d_buf);
        eval_loss();
        LAUNCH(1, 1, k_copy_scalar, eval_loss.loss_ptr(), d_vals + 2 * slot + 1);
        CHECK_CUDA(cudaMemcpyAsync(d_buf, d_orig, size_t(n) * sizeof(real_t), cudaMemcpyDeviceToDevice, stream()));
        slot++;
    }

    const std::vector<double> vals = to_host(d_vals, 2 * total_probes);
    double worst = 0.0;
    slot = 0;
    for (int idx : elem_idxs) {
        const double fd = (vals[2 * slot] - vals[2 * slot + 1]) / (2.0 * EPS);
        const double ag = double(analytic[idx]);
        const double denom = std::max({1.0, std::fabs(fd), std::fabs(ag)});
        worst = checks::worse(worst, std::fabs(fd - ag) / denom);
        slot++;
    }
    for (uint64_t seed : seeds) {
        const double fd = (vals[2 * slot] - vals[2 * slot + 1]) / (2.0 * EPS);
        const double ag = dir_dot(analytic, seed);
        const double denom = std::max({1.0, std::fabs(fd), std::fabs(ag)});
        worst = checks::worse(worst, std::fabs(fd - ag) / denom);
        slot++;
    }
    return worst;
}

void run_gradient_check_case(Report& report, AuxHeadBank<8, 6, 8>& bank, const std::string& label,
                             const AuxConfig& cfg, bool allow_pass_with_squares, bool use_masked_next_legal,
                             uint64_t seed, bool check_all_params = false, bool test_accumulation = false) {
    constexpr int B = 8, C = 8, P = 6, H = 8;
    Scope scope;
    Random rng{seed};

    bank.set_config(cfg);
    const std::vector<real_t> h_spatial = rand_vec(rng, B * 64 * C, 0.8);
    const std::vector<real_t> h_pooled = rand_vec(rng, B * P, 0.8);
    const std::vector<real_t> h_main_pol = rand_vec(rng, B * AUX_ACTIONS, 1.0);
    const std::vector<real_t> h_main_mar = rand_vec(rng, B * AUX_MARGINS, 1.0);
    const std::vector<AuxTargets> h_targets =
        make_diverse_targets(B, rng, allow_pass_with_squares, use_masked_next_legal);

    real_t* d_spatial = device<real_t>(h_spatial.size());
    real_t* d_pooled = device<real_t>(h_pooled.size());
    real_t* d_main_pol = device<real_t>(h_main_pol.size());
    real_t* d_main_mar = device<real_t>(h_main_mar.size());
    AuxTargets* d_targets = device<AuxTargets>(B);
    to_device(d_spatial, h_spatial.data(), h_spatial.size());
    to_device(d_pooled, h_pooled.data(), h_pooled.size());
    to_device(d_main_pol, h_main_pol.data(), h_main_pol.size());
    to_device(d_main_mar, h_main_mar.data(), h_main_mar.size());
    to_device(d_targets, h_targets.data(), B);

    real_t* d_gspatial = device<real_t>(h_spatial.size());
    real_t* d_gpooled = device<real_t>(h_pooled.size());
    real_t* d_gmain_pol = device<real_t>(h_main_pol.size());
    real_t* d_gmain_mar = device<real_t>(h_main_mar.size());

    std::vector<real_t> pre_spatial(h_spatial.size(), 0), pre_pooled(h_pooled.size(), 0),
        pre_pol(h_main_pol.size(), 0), pre_mar(h_main_mar.size(), 0);
    if (test_accumulation) {
        pre_spatial = rand_vec(rng, h_spatial.size(), 0.5);
        pre_pooled = rand_vec(rng, h_pooled.size(), 0.5);
        pre_pol = rand_vec(rng, h_main_pol.size(), 0.5);
        pre_mar = rand_vec(rng, h_main_mar.size(), 0.5);
        to_device(d_gspatial, pre_spatial.data(), pre_spatial.size());
        to_device(d_gpooled, pre_pooled.data(), pre_pooled.size());
        to_device(d_gmain_pol, pre_pol.data(), pre_pol.size());
        to_device(d_gmain_mar, pre_mar.data(), pre_mar.size());
    }

    bank.forward_backward(B, d_spatial, d_pooled, d_main_pol, d_main_mar, d_targets, d_gspatial, d_gpooled,
                          d_gmain_pol, d_gmain_mar);

    const auto orig_params = to_host(bank.param_data(), AuxHeadBank<C, P, H>::Offsets::TOTAL);
    const auto g_params = to_host(bank.grad_data(), AuxHeadBank<C, P, H>::Offsets::TOTAL);
    auto g_spatial = to_host(d_gspatial, h_spatial.size());
    auto g_pooled = to_host(d_gpooled, h_pooled.size());
    auto g_main_pol = to_host(d_gmain_pol, h_main_pol.size());
    auto g_main_mar = to_host(d_gmain_mar, h_main_mar.size());
    if (test_accumulation) {
        for (size_t i = 0; i < g_spatial.size(); i++) g_spatial[i] -= pre_spatial[i];
        for (size_t i = 0; i < g_pooled.size(); i++) g_pooled[i] -= pre_pooled[i];
        for (size_t i = 0; i < g_main_pol.size(); i++) g_main_pol[i] -= pre_pol[i];
        for (size_t i = 0; i < g_main_mar.size(); i++) g_main_mar[i] -= pre_mar[i];
    }

    struct Eval {
        AuxHeadBank<C, P, H>& bank;
        int B;
        const real_t *s, *p, *mp, *mm;
        const AuxTargets* t;
        void operator()() const { bank.forward(B, s, p, mp, mm, t); }
        const double* loss_ptr() const { return bank.device_losses() + detail::NUM_LOSS_SLOTS; }
    } eval{bank, B, d_spatial, d_pooled, d_main_pol, d_main_mar, d_targets};

    // Check every parameter individually in the combined case, and directional + strided probes per head
    const double err_params =
        fd_error(bank.param_data(), orig_params, g_params, eval, rng, check_all_params ? 200 : 12, 6);
    const double err_spatial = fd_error(d_spatial, h_spatial, g_spatial, eval, rng, 8, 6);
    const double err_pooled = fd_error(d_pooled, h_pooled, g_pooled, eval, rng, check_all_params ? 64 : 8, 6);
    const double err_mpol = fd_error(d_main_pol, h_main_pol, g_main_pol, eval, rng, 8, 6);
    const double err_mmar = fd_error(d_main_mar, h_main_mar, g_main_mar, eval, rng, 8, 6);

    const double worst =
        checks::worse(err_params, checks::worse(err_spatial, checks::worse(err_pooled, checks::worse(err_mpol, err_mmar))));
    report("fd grad [" + label + "]", worst, 1e-6);
}

void check_all_gradients(Report& report) {
    Scope scope;
    AuxHeadBank<8, 6, 8> bank(8, AuxConfig{}, 101);
    // Head 1a: Soft policy (separate train-only head)
    {
        AuxConfig cfg;
        cfg.w_soft_policy = 0.7f;
        run_gradient_check_case(report, bank, "head1 soft_policy (separate)", cfg, true, true, 11);
    }
    // Head 1b: Soft policy (shared main policy head)
    {
        AuxConfig cfg;
        cfg.w_soft_policy = 0.6f;
        cfg.soft_policy_share_main = true;
        run_gradient_check_case(report, bank, "head1 soft_policy (shared main)", cfg, false, true, 12);
    }
    // Head 2a: Opponent's-reply policy (masked next_legal)
    {
        AuxConfig cfg;
        cfg.w_opp_reply = 0.5f;
        run_gradient_check_case(report, bank, "head2 opp_reply (masked next_legal)", cfg, false, true, 21);
    }
    // Head 2b: Opponent's-reply policy (full 65-action mask, exercises pass_w & pass_b)
    {
        AuxConfig cfg;
        cfg.w_opp_reply = 0.5f;
        run_gradient_check_case(report, bank, "head2 opp_reply (full 65-action)", cfg, false, false, 22);
    }
    // Head 3: Optimistic policy
    {
        AuxConfig cfg;
        cfg.w_optimistic_policy = 0.8f;
        run_gradient_check_case(report, bank, "head3 optimistic_policy", cfg, true, true, 31);
    }
    // Head 4a: Ownership (3-class all 64 squares)
    {
        AuxConfig cfg;
        cfg.w_ownership = 0.4f;
        cfg.ownership_mask_empty = false;
        run_gradient_check_case(report, bank, "head4 ownership (3-class)", cfg, false, true, 41);
    }
    // Head 4b: Ownership (2-class occupied squares only)
    {
        AuxConfig cfg;
        cfg.w_ownership = 0.4f;
        cfg.ownership_mask_empty = true;
        run_gradient_check_case(report, bank, "head4 ownership (2-class occupied)", cfg, false, true, 42);
    }
    // Head 5a: Short-term value (Huber / smooth-L1, both search_value and early_search_value)
    {
        AuxConfig cfg;
        cfg.w_short_value = 0.9f;
        cfg.w_short_value_early = 0.45f;
        cfg.short_value_scale = 10.0f;
        cfg.short_value_huber_delta = 0.8f;
        cfg.short_value_use_mse = false;
        run_gradient_check_case(report, bank, "head5 short_value (Huber + early)", cfg, false, true, 51);
    }
    // Head 5b: Short-term value (MSE)
    {
        AuxConfig cfg;
        cfg.w_short_value = 0.9f;
        cfg.w_short_value_early = 0.45f;
        cfg.short_value_scale = 10.0f;
        cfg.short_value_use_mse = true;
        run_gradient_check_case(report, bank, "head5 short_value (MSE + early)", cfg, false, true, 52);
    }
    // Head 6a: WDL
    {
        AuxConfig cfg;
        cfg.w_wdl = 0.65f;
        run_gradient_check_case(report, bank, "head6a wdl", cfg, false, true, 61);
    }
    // Head 6b: Teacher policy KL
    {
        AuxConfig cfg;
        cfg.w_teacher_policy_kl = 0.75f;
        cfg.teacher_policy_temp = 2.5f;
        run_gradient_check_case(report, bank, "head6b teacher_policy_kl (T=2.5)", cfg, false, true, 62);
    }
    // Head 6c: Teacher 65-bin margin KL
    {
        AuxConfig cfg;
        cfg.w_teacher_margin_kl = 0.85f;
        cfg.teacher_margin_temp = 3.0f;
        run_gradient_check_case(report, bank, "head6c teacher_margin_kl (T=3.0)", cfg, false, true, 63);
    }
    // All 6 heads combined + every single parameter & pooled input checked individually + grad accumulation
    {
        AuxConfig cfg;
        cfg.w_soft_policy = 0.35f;
        cfg.w_opp_reply = 0.25f;
        cfg.w_optimistic_policy = 0.40f;
        cfg.w_ownership = 0.30f;
        cfg.w_short_value = 0.50f;
        cfg.w_short_value_early = 0.25f;
        cfg.w_wdl = 0.45f;
        cfg.w_teacher_policy_kl = 0.55f;
        cfg.w_teacher_margin_kl = 0.60f;
        cfg.teacher_policy_temp = 2.0f;
        cfg.teacher_margin_temp = 2.5f;
        run_gradient_check_case(report, bank, "all 6 heads combined + grad accumulation", cfg, true, false, 77, true,
                                true);
    }
}
#endif

double max_abs(const std::vector<real_t>& v) {
    double m = 0.0;
    for (real_t x : v) m = checks::worse(m, std::fabs(double(x)));
    return m;
}

void check_edge_cases(Report& report) {
    constexpr int B = 4, C = 8, P = 6, H = 8;
    Scope scope;
    Random rng{2026};

    const std::vector<real_t> h_spatial = rand_vec(rng, B * 64 * C, 0.7);
    const std::vector<real_t> h_pooled = rand_vec(rng, B * P, 0.7);
    const std::vector<real_t> h_main_pol = rand_vec(rng, B * AUX_ACTIONS, 1.0);
    const std::vector<real_t> h_main_mar = rand_vec(rng, B * AUX_MARGINS, 1.0);

    real_t* d_spatial = device<real_t>(h_spatial.size());
    real_t* d_pooled = device<real_t>(h_pooled.size());
    real_t* d_main_pol = device<real_t>(h_main_pol.size());
    real_t* d_main_mar = device<real_t>(h_main_mar.size());
    real_t* d_gspatial = device<real_t>(h_spatial.size());
    real_t* d_gpooled = device<real_t>(h_pooled.size());
    real_t* d_gmain_pol = device<real_t>(h_main_pol.size());
    real_t* d_gmain_mar = device<real_t>(h_main_mar.size());
    AuxTargets* d_targets = device<AuxTargets>(B);

    to_device(d_spatial, h_spatial.data(), h_spatial.size());
    to_device(d_pooled, h_pooled.data(), h_pooled.size());
    to_device(d_main_pol, h_main_pol.data(), h_main_pol.size());
    to_device(d_main_mar, h_main_mar.data(), h_main_mar.size());

    auto zero_grads = [&] {
        CHECK_CUDA(cudaMemset(d_gspatial, 0, h_spatial.size() * sizeof(real_t)));
        CHECK_CUDA(cudaMemset(d_gpooled, 0, h_pooled.size() * sizeof(real_t)));
        CHECK_CUDA(cudaMemset(d_gmain_pol, 0, h_main_pol.size() * sizeof(real_t)));
        CHECK_CUDA(cudaMemset(d_gmain_mar, 0, h_main_mar.size() * sizeof(real_t)));
    };

    AuxHeadBank<C, P, H> bank(B, AuxConfig{}, 1);

    // Edge case 1: next_action == 255 -> strictly zero loss and zero grad
    {
        AuxConfig cfg;
        cfg.w_opp_reply = 1.0f;
        bank.set_config(cfg);
        std::vector<AuxTargets> targets(B);
        for (int b = 0; b < B; b++) targets[b].next_action = AUX_NO_ACTION;
        to_device(d_targets, targets.data(), B);
        zero_grads();
        bank.forward_backward(B, d_spatial, d_pooled, d_main_pol, d_main_mar, d_targets, d_gspatial, d_gpooled,
                              d_gmain_pol, d_gmain_mar);
        const AuxLosses l = bank.read_losses();
        const double bad = checks::worse(
            std::fabs(l.opp_reply),
            checks::worse(max_abs(to_host(bank.grad_data(), AuxHeadBank<C, P, H>::Offsets::TOTAL)),
                          checks::worse(max_abs(to_host(d_gspatial, h_spatial.size())),
                                        max_abs(to_host(d_gpooled, h_pooled.size())))));
        report("edge: next_action == 255 gives zero loss & grad", bad, 0.0);
    }

    // Edge case 2: pass moves (legal == 0, is_pass == true) -> zero loss & grad (no NaN)
    {
        AuxConfig cfg;
        cfg.w_soft_policy = 1.0f;
        cfg.w_optimistic_policy = 1.0f;
        cfg.w_teacher_policy_kl = 1.0f;
        bank.set_config(cfg);
        std::vector<AuxTargets> targets(B);
        for (int b = 0; b < B; b++) {
            float visits[AUX_ACTIONS] = {};
            float tlogits[AUX_ACTIONS] = {};
            visits[AUX_PASS] = 32.0f;
            tlogits[AUX_PASS] = 1.25f;
            targets[b] = make_aux_target(0ULL, visits, AUX_NO_ACTION, false, 0ULL, ~0ULL, 0ULL, int8_t(10), 0.0f,
                                         10.0f, NAN, tlogits, nullptr, cfg);
        }
        to_device(d_targets, targets.data(), B);
        zero_grads();
        bank.forward_backward(B, d_spatial, d_pooled, d_main_pol, d_main_mar, d_targets, d_gspatial, d_gpooled,
                              d_gmain_pol, d_gmain_mar);
        const AuxLosses l = bank.read_losses();
        const double bad = checks::worse(
            std::fabs(l.total_weighted),
            checks::worse(max_abs(to_host(bank.grad_data(), AuxHeadBank<C, P, H>::Offsets::TOTAL)),
                          checks::worse(max_abs(to_host(d_gspatial, h_spatial.size())),
                                        checks::worse(max_abs(to_host(d_gpooled, h_pooled.size())),
                                                      max_abs(to_host(d_gmain_pol, h_main_pol.size()))))));
        report("edge: pass moves (legal == 0) give zero loss & grad", bad, 0.0);
    }

    // Edge case 3: optimistic_weight == 0 -> strictly zero loss & grad
    {
        AuxConfig cfg;
        cfg.w_optimistic_policy = 1.0f;
        bank.set_config(cfg);
        auto targets = make_diverse_targets(B, rng, false, true);
        for (auto& t : targets) t.optimistic_weight = 0.0f;
        to_device(d_targets, targets.data(), B);
        zero_grads();
        bank.forward_backward(B, d_spatial, d_pooled, d_main_pol, d_main_mar, d_targets, d_gspatial, d_gpooled,
                              d_gmain_pol, d_gmain_mar);
        const AuxLosses l = bank.read_losses();
        const double bad = checks::worse(
            std::fabs(l.optimistic_policy),
            checks::worse(max_abs(to_host(bank.grad_data(), AuxHeadBank<C, P, H>::Offsets::TOTAL)),
                          max_abs(to_host(d_gspatial, h_spatial.size()))));
        report("edge: optimistic_weight == 0 gives zero loss & grad", bad, 0.0);
    }

    // Edge case 4: disabled head (weight == 0) -> zero loss, zero grad, and untouched by AdamW step
    {
        AuxConfig cfg;
        cfg.w_wdl = 1.0f;  // only WDL enabled; all other 5 heads disabled
        bank.set_config(cfg);
        const auto before = to_host(bank.param_data(), AuxHeadBank<C, P, H>::Offsets::TOTAL);
        auto targets = make_diverse_targets(B, rng, false, true);
        to_device(d_targets, targets.data(), B);
        zero_grads();
        bank.forward_backward(B, d_spatial, d_pooled, d_main_pol, d_main_mar, d_targets, d_gspatial, d_gpooled,
                              d_gmain_pol, d_gmain_mar);
        const AuxLosses l = bank.read_losses();
        bank.step(1e-2f);
        const auto after = to_host(bank.param_data(), AuxHeadBank<C, P, H>::Offsets::TOTAL);
        const auto grads = to_host(bank.grad_data(), AuxHeadBank<C, P, H>::Offsets::TOTAL);

        double disabled_diff = 0.0;
        for (int i = 0; i < AuxHeadBank<C, P, H>::Offsets::wdl_w; i++) {
            disabled_diff = checks::worse(disabled_diff, std::fabs(double(after[i] - before[i])));
            disabled_diff = checks::worse(disabled_diff, std::fabs(double(grads[i])));
        }
        disabled_diff = checks::worse(disabled_diff, std::fabs(l.soft_policy) + std::fabs(l.opp_reply) +
                                                         std::fabs(l.optimistic_policy) + std::fabs(l.ownership) +
                                                         std::fabs(l.short_value) + std::fabs(l.teacher_policy_kl) +
                                                         std::fabs(l.teacher_margin_kl));
        disabled_diff = checks::worse(disabled_diff, max_abs(to_host(d_gspatial, h_spatial.size())));
        disabled_diff = checks::worse(disabled_diff, max_abs(to_host(d_gmain_pol, h_main_pol.size())));
        disabled_diff = checks::worse(disabled_diff, max_abs(to_host(d_gmain_mar, h_main_mar.size())));

        double wdl_moved = 0.0;
        for (int i = AuxHeadBank<C, P, H>::Offsets::wdl_w; i < AuxHeadBank<C, P, H>::Offsets::TOTAL; i++)
            wdl_moved = std::max(wdl_moved, std::fabs(double(after[i] - before[i])));
        report("edge: disabled heads (weight == 0) untouched", disabled_diff, 0.0);
        report("edge: enabled WDL head updated by step()", wdl_moved > 0.0 ? 0.0 : 1.0, 0.0);
    }

    // Edge case 5: Host helpers (.games sparse columns, NaN handling, temperature T, symmetry round-trip)
    {
        AuxConfig cfg;
        cfg.soft_policy_temp = 4.0f;
        cfg.optimistic_mode = OptimisticMode::RELU;
        cfg.optimistic_scale = 8.0f;

        // Row 0: 2 legal moves (sq 1 and sq 5), visits 16 and 1, DEEP (flags=1) with finite margin_logits
        // Row 1: pass (legal=0), next_action=255, NaN raw_value & search_value, not deep
        const uint64_t legal[2] = {(1ULL << 1) | (1ULL << 5), 0ULL};
        const uint8_t next_act[2] = {10, AUX_NO_ACTION};
        const uint64_t end_me[2] = {0x00000000FFFFFFFFULL, 0ULL};
        const uint64_t end_opp[2] = {0xFFFFFFFF00000000ULL, ~0ULL};
        const int8_t margin[2] = {16, -64};
        const float raw_val[2] = {0.0f, NAN};
        const float search_val[2] = {12.0f, NAN};
        const uint8_t flags[2] = {1, 0};
        const uint16_t visits[3] = {16, 1, 8};
        const __half logit[3] = {__float2half(1.5f), __float2half(-0.5f), __float2half(0.0f)};
        const float early_val[1] = {9.5f};
        std::vector<__half> mlogits(AUX_MARGINS);
        for (int i = 0; i < AUX_MARGINS; i++) mlogits[i] = __float2half(float(i - 32) * 0.1f);

        GamesColumnSlice slice;
        slice.count = 2;
        slice.legal = legal;
        slice.next_action = next_act;
        slice.end_me = end_me;
        slice.end_opp = end_opp;
        slice.margin = margin;
        slice.raw_value = raw_val;
        slice.search_value = search_val;
        slice.flags = flags;
        slice.visits = visits;
        slice.logit = logit;
        slice.early_search_value = early_val;
        slice.margin_logits = mlogits.data();

        const auto built = build_aux_targets_from_games(slice, cfg);
        // visits^(1/4): 16^(1/4) = 2, 1^(1/4) = 1 -> soft_policy = [2/3, 1/3]
        const double soft_err = std::max(std::fabs(built[0].soft_policy[1] - 2.0 / 3.0),
                                         std::fabs(built[0].soft_policy[5] - 1.0 / 3.0));
        const double vis_err = std::max(std::fabs(built[0].visits_policy[1] - 16.0 / 17.0),
                                        std::fabs(built[0].visits_policy[5] - 1.0 / 17.0));
        const double opt_err = std::fabs(built[0].optimistic_weight - 2.0);  // (16 - 0) / 8 = 2.0
        const bool ok_flags = built[0].has_early && built[0].has_teacher_margin && built[0].has_teacher_policy &&
                              !built[0].is_pass && built[1].is_pass && !built[1].has_early &&
                              !built[1].has_teacher_margin && built[1].optimistic_weight == 0.0f &&
                              built[1].soft_policy[AUX_PASS] == 1.0f && built[1].next_action == AUX_NO_ACTION;

        // Symmetry round-trip check: apply symmetry 1 (90 deg CCW) four times -> identity
        AuxTargets cur = built[0], tmp{};
        for (int r = 0; r < 4; r++) {
            turn_aux_targets(cur, tmp, 1);
            cur = tmp;
        }
        const bool ok_sym = (cur.legal == built[0].legal) && (cur.end_me == built[0].end_me) &&
                            (cur.end_opp == built[0].end_opp) && (cur.next_action == built[0].next_action) &&
                            (std::memcmp(cur.soft_policy, built[0].soft_policy, sizeof(cur.soft_policy)) == 0);

        report("host: .games slice builder (T=4 soft policy, NaN, pass)",
               std::max({soft_err, vis_err, opt_err, ok_flags ? 0.0 : 1.0}), 1e-6);
        report("host: turn_aux_targets 4x90deg symmetry round-trip", ok_sym ? 0.0 : 1.0, 0.0);
    }
}

void check_production_smoke(Report& report) {
    // Full 12x128 Othello dimensions: CHANNELS=128, POOLED=64, SHORT_HIDDEN=64, BATCH=32
    constexpr int B = 32, C = 128, P = 64, H = 64;
    Scope scope;
    Random rng{999};

    AuxConfig cfg;
    cfg.w_soft_policy = 0.5f;
    cfg.w_opp_reply = 0.25f;
    cfg.w_optimistic_policy = 0.25f;
    cfg.w_ownership = 0.5f;
    cfg.w_short_value = 0.5f;
    cfg.w_short_value_early = 0.25f;
    cfg.w_wdl = 0.5f;
    cfg.w_teacher_policy_kl = 0.5f;
    cfg.w_teacher_margin_kl = 0.5f;

    AuxHeadBank<C, P, H> bank(B, cfg, 42);
    const auto h_spatial = rand_vec(rng, B * 64 * C, 0.5);
    const auto h_pooled = rand_vec(rng, B * P, 0.5);
    const auto h_main_pol = rand_vec(rng, B * AUX_ACTIONS, 0.5);
    const auto h_main_mar = rand_vec(rng, B * AUX_MARGINS, 0.5);
    const auto h_targets = make_diverse_targets(B, rng, false, true);

    real_t* d_spatial = device<real_t>(h_spatial.size());
    real_t* d_pooled = device<real_t>(h_pooled.size());
    real_t* d_main_pol = device<real_t>(h_main_pol.size());
    real_t* d_main_mar = device<real_t>(h_main_mar.size());
    real_t* d_gspatial = device<real_t>(h_spatial.size());
    real_t* d_gpooled = device<real_t>(h_pooled.size());
    real_t* d_gmain_pol = device<real_t>(h_main_pol.size());
    real_t* d_gmain_mar = device<real_t>(h_main_mar.size());
    AuxTargets* d_targets = device<AuxTargets>(B);

    to_device(d_spatial, h_spatial.data(), h_spatial.size());
    to_device(d_pooled, h_pooled.data(), h_pooled.size());
    to_device(d_main_pol, h_main_pol.data(), h_main_pol.size());
    to_device(d_main_mar, h_main_mar.data(), h_main_mar.size());
    to_device(d_targets, h_targets.data(), B);

    double first_loss = 0.0, last_loss = 0.0;
    bool all_finite = true;
    for (int step = 0; step < 10; step++) {
        CHECK_CUDA(cudaMemsetAsync(d_gspatial, 0, h_spatial.size() * sizeof(real_t), stream()));
        CHECK_CUDA(cudaMemsetAsync(d_gpooled, 0, h_pooled.size() * sizeof(real_t), stream()));
        CHECK_CUDA(cudaMemsetAsync(d_gmain_pol, 0, h_main_pol.size() * sizeof(real_t), stream()));
        CHECK_CUDA(cudaMemsetAsync(d_gmain_mar, 0, h_main_mar.size() * sizeof(real_t), stream()));
        bank.forward_backward(B, d_spatial, d_pooled, d_main_pol, d_main_mar, d_targets, d_gspatial, d_gpooled,
                              d_gmain_pol, d_gmain_mar);
        const AuxLosses l = bank.read_losses();
        const double vals[] = {l.soft_policy,      l.opp_reply,          l.optimistic_policy,  l.ownership,
                               l.short_value,      l.short_value_early,  l.wdl,                l.teacher_policy_kl,
                               l.teacher_margin_kl, l.total_weighted};
        for (double v : vals)
            if (!std::isfinite(v) || v < -1e-9) all_finite = false;
        if (step == 0) first_loss = l.total_weighted;
        last_loss = l.total_weighted;
        bank.step(1e-2f);
    }

    report("smoke (128x64, B=32): all losses finite & non-negative", all_finite ? 0.0 : 1.0, 0.0);
    report("smoke (128x64, B=32): 10 AdamW steps decrease loss", last_loss < first_loss ? 0.0 : 1.0, 0.0);
}

}  // namespace

int main() {
    Report report;
#if defined(PRECISION_FLOAT64)
    check_all_gradients(report);
#endif
    check_edge_cases(report);
    check_production_smoke(report);
    if (report.failures.empty()) puts("all checks passed");
    else printf("%zu checks FAILED\n", report.failures.size());
    return !report.failures.empty();
}
