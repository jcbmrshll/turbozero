// precision: float64 bf16
// Tests games/othello/distill_targets.cuh:
// 1. All policy target builders (VISITS, KATAGO_PRUNED, COMPLETED_Q / GUMBEL, TEACHER_SOFTMAX)
//    on synthetic edge cases (pass, single move, NaN Q, zero visits, forced/noisy low-visit pruning)
//    and on real 1024-visit + 256-visit rows from tests/data/000000.games.
// 2. All value target builders (OUTCOME, SEARCH_Q, FIXED_MIX, PHASE_DECAY LINEAR/EXP, PROVEN -> 0,
//    moves_to_outcome == 0, max_horizon cap, margin_clamp, lopsided fade).
// 3. Per-sample weighting (UNIFORM, CLOSE_FOCUS STEP/GAUSSIAN/SIGMOID) and batch normalization.
// 4. Exact float64 finite-difference gradient checks (< 1e-6) for PolicyLoss and all MarginLossModes
//    (TWO_HOT_CE, HL_GAUSS, EXPECTED_HUBER quadratic & linear, HYBRID_CE_HUBER with both CE types,
//    non-unit sample_weight, and batched k_distill_losses / k_policy_loss / k_margin_loss).
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <map>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

#include "../../../core/checks.cuh"
#include "../../../core/files.h"
#include "../dataset.h"
#include "../distill_targets.cuh"

namespace {

using namespace othello::distill;

struct GamesFile {
    std::map<std::string, std::string> settings;
    std::map<std::string, std::pair<std::string, size_t>> columns;

    explicit GamesFile(const std::string& path) {
        const std::string bytes = read_file(path);
        std::istringstream text(bytes);
        std::string line, name, type;
        while (std::getline(text, line) && !line.empty()) {
            const size_t sp = line.find(' ');
            settings[line.substr(0, sp)] = line.substr(sp + 1);
        }
        std::vector<std::tuple<std::string, size_t, size_t>> all;
        for (size_t count, width; std::getline(text, line) && !line.empty();
             all.push_back({name, count, count * width * size_t(type[1] - '0')}))
            std::istringstream(line) >> name >> type >> count >> width;
        size_t at = othello::padded(size_t(text.tellg()));
        for (const auto& [col, count, size] : all) {
            columns[col] = {bytes.substr(at, size), count};
            at += othello::padded(size);
        }
    }
    template <class T>
    const T* get(const std::string& name) const {
        return reinterpret_cast<const T*>(columns.at(name).first.data());
    }
    size_t rows(const std::string& name) const { return columns.at(name).second; }
};

std::string find_test_games_path() {
    for (const char* candidate : {"tests/data/000000.games", "../../../tests/data/000000.games"})
        if (std::filesystem::exists(candidate)) return candidate;
    return "";
}

bool valid_distribution(const float p[ACTIONS], uint64_t legal, double tol = 1e-5) {
    double sum = 0.0;
    for (int a = 0; a < ACTIONS; a++) {
        if (!std::isfinite(p[a]) || p[a] < 0.f) return false;
        const bool is_leg = (a == PASS) ? (legal == 0ULL) : (((legal >> a) & 1ULL) != 0ULL);
        if (!is_leg && p[a] != 0.f) return false;
        sum += double(p[a]);
    }
    return std::fabs(sum - 1.0) <= tol;
}

// ---------------------------------------------------------------------------
// Host unit tests: synthetic edge cases
// ---------------------------------------------------------------------------

bool test_pass_and_single_move() {
    // 1) Pass position (legal == 0 => action 64)
    MoveStats pass_move{PASS, 256, -4.0f, 0.5f, 1.0f};
    PositionRow pass_row{};
    pass_row.legal = 0ULL;
    pass_row.flags = FLAG_FULL | FLAG_NOISY;
    pass_row.margin = -4.0f;
    pass_row.moves_to_outcome = 10;
    pass_row.raw_value = -3.5f;
    pass_row.search_value = -4.0f;
    pass_row.moves = &pass_move;
    pass_row.num_moves = 1;

    // 2) Single legal square (e.g. square 19) with unvisited NaN Q
    MoveStats single_move{19, 0, NAN, 1.2f, 0.f};
    PositionRow single_row{};
    single_row.legal = 1ULL << 19;
    single_row.margin = 6.0f;
    single_row.raw_value = 4.0f;
    single_row.search_value = 4.0f;
    single_row.moves = &single_move;
    single_row.num_moves = 1;

    const PolicyTargetMode modes[] = {PolicyTargetMode::VISITS, PolicyTargetMode::KATAGO_PRUNED,
                                      PolicyTargetMode::COMPLETED_Q, PolicyTargetMode::TEACHER_SOFTMAX};
    for (PolicyTargetMode mode : modes) {
        PolicyTargetConfig cfg{};
        cfg.mode = mode;
        float p[ACTIONS];
        build_policy_target(pass_row, cfg, p);
        if (!valid_distribution(p, pass_row.legal) || std::fabs(p[PASS] - 1.0f) > 1e-6f) return false;

        build_policy_target(single_row, cfg, p);
        if (!valid_distribution(p, single_row.legal) || std::fabs(p[19] - 1.0f) > 1e-6f) return false;
    }

    // Verify legal_actions_from_mask and legal_mask_to_bytes on pass
    uint8_t acts[64];
    if (legal_actions_from_mask(0ULL, acts) != 1 || acts[0] != PASS) return false;
    uint8_t bytes[9];
    legal_mask_to_bytes(0ULL, bytes);
    for (int i = 0; i < 8; i++)
        if (bytes[i] != 0) return false;
    if (bytes[8] != 1) return false;
    return true;
}

bool test_visits_and_teacher_softmax() {
    MoveStats moves[3] = {
        {2, 600, 3.0f, 1.5f, 0.5f},
        {10, 300, 2.0f, 0.5f, 0.3f},
        {27, 100, -1.0f, -0.5f, 0.2f},
    };
    PositionRow row{};
    row.legal = (1ULL << 2) | (1ULL << 10) | (1ULL << 27);
    row.moves = moves;
    row.num_moves = 3;

    float p1[ACTIONS], p_sharp[ACTIONS], p_flat[ACTIONS], p_arg[ACTIONS], p_t[ACTIONS];
    PolicyTargetConfig cfg{};
    cfg.mode = PolicyTargetMode::VISITS;
    cfg.visit_temperature = 1.0f;
    build_policy_target(row, cfg, p1);
    if (!valid_distribution(p1, row.legal)) return false;
    if (std::fabs(p1[2] - 0.6f) > 1e-6f || std::fabs(p1[10] - 0.3f) > 1e-6f || std::fabs(p1[27] - 0.1f) > 1e-6f)
        return false;

    cfg.visit_temperature = 0.5f;
    build_policy_target(row, cfg, p_sharp);
    cfg.visit_temperature = 2.0f;
    build_policy_target(row, cfg, p_flat);
    cfg.visit_temperature = 0.0f;
    build_policy_target(row, cfg, p_arg);
    if (!valid_distribution(p_sharp, row.legal) || !valid_distribution(p_flat, row.legal) ||
        !valid_distribution(p_arg, row.legal))
        return false;
    if (!(p_sharp[2] > p1[2] && p1[2] > p_flat[2])) return false;
    if (std::fabs(p_arg[2] - 1.0f) > 1e-6f) return false;

    // TEACHER_SOFTMAX exact check at T = 1.0
    cfg.mode = PolicyTargetMode::TEACHER_SOFTMAX;
    cfg.teacher_temperature = 1.0f;
    build_policy_target(row, cfg, p_t);
    const double e0 = std::exp(1.5), e1 = std::exp(0.5), e2 = std::exp(-0.5), z = e0 + e1 + e2;
    if (!valid_distribution(p_t, row.legal)) return false;
    if (std::fabs(p_t[2] - e0 / z) > 1e-6 || std::fabs(p_t[10] - e1 / z) > 1e-6 || std::fabs(p_t[27] - e2 / z) > 1e-6)
        return false;

    // Zero visits fallback -> TEACHER_SOFTMAX(prior_temperature)
    MoveStats zero_moves[3] = {{2, 0, NAN, 1.5f, 0.f}, {10, 0, NAN, 0.5f, 0.f}, {27, 0, NAN, -0.5f, 0.f}};
    PositionRow zrow = row;
    zrow.moves = zero_moves;
    cfg.mode = PolicyTargetMode::VISITS;
    cfg.prior_temperature = 1.0f;
    float pz[ACTIONS];
    build_policy_target(zrow, cfg, pz);
    if (!valid_distribution(pz, zrow.legal) || std::fabs(pz[2] - p_t[2]) > 1e-6f) return false;
    return true;
}

bool test_katago_pruned() {
    // 5 legal moves:
    //  a0: best move (800 visits, q=+4.0, noisy_prior=0.50)
    //  a1: strong runner-up (160 visits, q=+3.5, noisy_prior=0.25)
    //  a2: worse move with forced/stale visits (40 visits, q=-8.0, noisy_prior=0.05)
    //  a3: worse 1-visit noisy probe (1 visit, q=-10.0, noisy_prior=0.05)
    //  a4: unvisited move (0 visits, q=NaN, noisy_prior=0.15)
    MoveStats moves[5] = {
        {0, 800, 4.0f, 2.0f, 0.50f},
        {8, 160, 3.5f, 1.2f, 0.25f},
        {16, 40, -8.0f, -1.5f, 0.05f},
        {24, 1, -10.0f, -2.0f, 0.05f},
        {32, 0, NAN, -2.5f, 0.15f},
    };
    PositionRow row{};
    row.legal = (1ULL << 0) | (1ULL << 8) | (1ULL << 16) | (1ULL << 24) | (1ULL << 32);
    row.flags = FLAG_FULL | FLAG_NOISY;
    row.raw_value = 3.2f;
    row.search_value = 3.4f;
    row.moves = moves;
    row.num_moves = 5;

    float p_vis[ACTIONS], p_prune[ACTIONS], p_clean[ACTIONS];
    PolicyTargetConfig vcfg{};
    vcfg.mode = PolicyTargetMode::VISITS;
    build_policy_target(row, vcfg, p_vis);

    PolicyTargetConfig kcfg{};
    kcfg.mode = PolicyTargetMode::KATAGO_PRUNED;
    kcfg.value_scale = 6.0f;
    kcfg.prior_temperature = 1.5f;
    build_policy_target(row, kcfg, p_prune);

    if (!valid_distribution(p_prune, row.legal)) return false;
    // 1-visit worse move is zeroed out, unvisited NaN move stays 0
    if (p_prune[24] != 0.f || p_prune[32] != 0.f) return false;
    // Worse low-visit move has strictly reduced probability mass vs raw visits
    if (!(p_prune[16] < p_vis[16])) return false;
    // Best move gains mass from pruning bad moves
    if (!(p_prune[0] > p_vis[0])) return false;
    // Strong runner-up still retains significant mass
    if (!(p_prune[8] > 0.10f)) return false;

    // With prune_using_clean_prior = true, noisy bad move is pruned even more aggressively
    MoveStats spiked[3] = {
        {0, 800, 4.0f, 3.0f, 0.40f},
        {8, 180, 3.6f, 2.0f, 0.30f},
        {16, 20, -10.0f, -3.0f, 0.30f},  // big Dirichlet spike (0.30 vs clean ~0.008)
    };
    PositionRow srow = row;
    srow.legal = (1ULL << 0) | (1ULL << 8) | (1ULL << 16);
    srow.moves = spiked;
    srow.num_moves = 3;
    build_policy_target(srow, kcfg, p_prune);
    kcfg.prune_using_clean_prior = true;
    build_policy_target(srow, kcfg, p_clean);
    if (!valid_distribution(p_clean, srow.legal) || !(p_clean[16] < p_prune[16])) return false;

    // 1-visit move with BETTER Q than a* must NOT be zeroed
    MoveStats better1[2] = {{0, 100, 2.0f, 1.0f, 0.8f}, {8, 1, 5.0f, 0.0f, 0.2f}};
    PositionRow brow{};
    brow.legal = (1ULL << 0) | (1ULL << 8);
    brow.raw_value = 2.0f;
    brow.search_value = 2.0f;
    brow.moves = better1;
    brow.num_moves = 2;
    kcfg.prune_using_clean_prior = false;
    float p_keep[ACTIONS];
    build_policy_target(brow, kcfg, p_keep);
    if (!valid_distribution(p_keep, brow.legal) || !(p_keep[8] > 0.f)) return false;

    // Safe fallback when all visits == 0
    MoveStats empty[2] = {{0, 0, NAN, 1.0f, 0.5f}, {8, 0, NAN, 0.0f, 0.5f}};
    PositionRow erow{};
    erow.legal = (1ULL << 0) | (1ULL << 8);
    erow.moves = empty;
    erow.num_moves = 2;
    float p_fb[ACTIONS];
    build_policy_target(erow, kcfg, p_fb);
    if (!valid_distribution(p_fb, erow.legal) || !(p_fb[0] > p_fb[8])) return false;
    return true;
}

bool test_completed_q_gumbel() {
    static_assert(PolicyTargetMode::GUMBEL == PolicyTargetMode::COMPLETED_Q);

    // Equal teacher logits; visited move 0 has high Q, visited move 1 has low Q, move 2 is unvisited (NaN Q).
    MoveStats moves[3] = {
        {1, 100, +6.0f, 0.0f, 0.33f},
        {9, 100, -6.0f, 0.0f, 0.33f},
        {17, 0, NAN, 0.0f, 0.34f},
    };
    PositionRow row{};
    row.legal = (1ULL << 1) | (1ULL << 9) | (1ULL << 17);
    row.raw_value = 0.0f;
    row.search_value = 0.0f;
    row.moves = moves;
    row.num_moves = 3;

    PolicyTargetConfig cfg{};
    cfg.mode = PolicyTargetMode::GUMBEL;
    cfg.value_scale = 6.0f;
    cfg.prior_temperature = 1.5f;
    cfg.c_visit = 50.0f;
    cfg.c_scale = 0.01f;

    float p[ACTIONS];
    build_policy_target(row, cfg, p);
    if (!valid_distribution(p, row.legal)) return false;
    // Higher-Q move must beat unvisited (completed with v_mix=0), which must beat lower-Q move
    if (!(p[1] > p[17] && p[17] > p[9])) return false;

    // Direct q_scale knob: larger q_scale raises p[1] further
    cfg.q_scale = 5.0f;
    float p_hi[ACTIONS];
    build_policy_target(row, cfg, p_hi);
    cfg.q_scale = 0.5f;
    float p_lo[ACTIONS];
    build_policy_target(row, cfg, p_lo);
    if (!valid_distribution(p_hi, row.legal) || !valid_distribution(p_lo, row.legal)) return false;
    if (!(p_hi[1] > p_lo[1] && p_hi[9] < p_lo[9])) return false;

    // Linear Q mode (q_use_tanh = false)
    cfg.q_use_tanh = false;
    cfg.q_scale = 2.0f;
    float p_lin[ACTIONS];
    build_policy_target(row, cfg, p_lin);
    if (!valid_distribution(p_lin, row.legal) || !(p_lin[1] > p_lin[17] && p_lin[17] > p_lin[9])) return false;

    // Exact numerical check of v_mix completion with asymmetric visits & raw_value != 0
    MoveStats asym[3] = {
        {1, 200, 4.0f, 1.5f, 0.f},
        {9, 50, -2.0f, 0.0f, 0.f},
        {17, 0, NAN, -1.5f, 0.f},
    };
    PositionRow arow{};
    arow.legal = (1ULL << 1) | (1ULL << 9) | (1ULL << 17);
    arow.raw_value = -4.0f;
    arow.search_value = 2.5f;
    arow.moves = asym;
    arow.num_moves = 3;
    PolicyTargetConfig acfg{};
    acfg.mode = PolicyTargetMode::COMPLETED_Q;
    acfg.prior_temperature = 1.5f;
    acfg.value_scale = 6.0f;
    acfg.q_scale = 3.0f;
    acfg.q_use_tanh = true;
    float p_asym[ACTIONS];
    build_policy_target(arow, acfg, p_asym);
    {
        const double l0 = 1.0, l1 = 0.0, l2 = -1.0;
        const double e0 = std::exp(l0), e1 = std::exp(l1), e2 = std::exp(l2), z = e0 + e1 + e2;
        const double pi0 = e0 / z, pi1 = e1 / z;
        const double v_vis = (pi0 * 4.0 + pi1 * (-2.0)) / (pi0 + pi1);
        const double v_mix = (-4.0 + 250.0 * v_vis) / 251.0;
        const double s0 = l0 + 3.0 * std::tanh((4.0 - v_mix) / 6.0);
        const double s1 = l1 + 3.0 * std::tanh((-2.0 - v_mix) / 6.0);
        const double s2 = l2 + 3.0 * std::tanh(0.0);
        const double m = std::max({s0, s1, s2});
        const double w0 = std::exp(s0 - m), w1 = std::exp(s1 - m), w2 = std::exp(s2 - m), ws = w0 + w1 + w2;
        if (std::fabs(p_asym[1] - w0 / ws) > 1e-6 || std::fabs(p_asym[9] - w1 / ws) > 1e-6 ||
            std::fabs(p_asym[17] - w2 / ws) > 1e-6)
            return false;
    }

    // All unvisited => reduces exactly to softmax(logit / prior_temperature)
    MoveStats unvis[3] = {
        {1, 0, NAN, 1.5f, 0.f},
        {9, 0, NAN, 0.0f, 0.f},
        {17, 0, NAN, -1.5f, 0.f},
    };
    PositionRow urow = row;
    urow.moves = unvis;
    float p_gq[ACTIONS], p_soft[ACTIONS];
    build_policy_target(urow, cfg, p_gq);
    build_policy_teacher_softmax(urow, cfg.prior_temperature, p_soft);
    if (!valid_distribution(p_gq, urow.legal)) return false;
    for (int a : {1, 9, 17})
        if (std::fabs(p_gq[a] - p_soft[a]) > 1e-6f) return false;
    return true;
}

bool test_value_targets() {
    PositionRow row{};
    row.margin = 12.0f;
    row.search_value = 2.0f;
    row.moves_to_outcome = 15;
    row.flags = FLAG_FULL;

    // OUTCOME
    ValueTargetConfig cfg{};
    cfg.mode = ValueTargetMode::OUTCOME;
    if (std::fabs(build_value_target(row, cfg) - 12.0f) > 1e-6f) return false;

    // SEARCH_Q
    cfg.mode = ValueTargetMode::SEARCH_Q;
    if (std::fabs(build_value_target(row, cfg) - 2.0f) > 1e-6f) return false;

    // FIXED_MIX: alpha=0.4 -> 0.6*12 + 0.4*2 = 8.0
    cfg.mode = ValueTargetMode::FIXED_MIX;
    cfg.alpha = 0.4f;
    if (std::fabs(build_value_target(row, cfg) - 8.0f) > 1e-6f) return false;

    // PROVEN flag forces alpha = 0 in FIXED_MIX
    PositionRow proven_row = row;
    proven_row.flags = FLAG_FULL | FLAG_PROVEN;
    if (std::fabs(compute_value_alpha(proven_row, cfg)) > 1e-6f) return false;
    if (std::fabs(build_value_target(proven_row, cfg) - 12.0f) > 1e-6f) return false;

    // PHASE_DECAY LINEAR: d=15, horizon=30, alpha_max=0.6 -> alpha=0.3 -> 0.7*12 + 0.3*2 = 9.0
    cfg.mode = ValueTargetMode::PHASE_DECAY;
    cfg.decay = PhaseDecaySchedule::LINEAR;
    cfg.alpha_max = 0.6f;
    cfg.horizon = 30.0f;
    cfg.max_horizon = 50;
    if (std::fabs(compute_value_alpha(row, cfg) - 0.3f) > 1e-6f) return false;
    if (std::fabs(build_value_target(row, cfg) - 9.0f) > 1e-6f) return false;

    // PROVEN flag forces alpha = 0 in PHASE_DECAY
    if (std::fabs(compute_value_alpha(proven_row, cfg)) > 1e-6f) return false;
    if (std::fabs(build_value_target(proven_row, cfg) - 12.0f) > 1e-6f) return false;

    // moves_to_outcome == 0 gives exact outcome
    PositionRow d0 = row;
    d0.moves_to_outcome = 0;
    if (std::fabs(compute_value_alpha(d0, cfg)) > 1e-6f) return false;
    if (std::fabs(build_value_target(d0, cfg) - 12.0f) > 1e-6f) return false;

    // PHASE_DECAY EXP + max_horizon cap at 50
    cfg.decay = PhaseDecaySchedule::EXP;
    cfg.horizon = 20.0f;
    cfg.alpha_max = 0.5f;
    cfg.max_horizon = 50;
    PositionRow d20 = row, d50 = row, d60 = row;
    d20.moves_to_outcome = 20;
    d50.moves_to_outcome = 50;
    d60.moves_to_outcome = 60;
    const float a0 = compute_value_alpha(d0, cfg);
    const float a20 = compute_value_alpha(d20, cfg);
    const float a50 = compute_value_alpha(d50, cfg);
    const float a60 = compute_value_alpha(d60, cfg);
    const double want_a20 = 0.5 * (1.0 - std::exp(-1.0));
    if (a0 != 0.f || std::fabs(a20 - want_a20) > 1e-6 || !(a20 < a50) || std::fabs(a50 - a60) > 1e-6f) return false;

    // margin_clamp + lopsided fade
    PositionRow blowout = row;
    blowout.margin = 48.0f;
    blowout.search_value = 40.0f;
    cfg.margin_clamp = 32.0f;
    cfg.lopsided_fade_lo = 10.0f;
    cfg.lopsided_fade_hi = 20.0f;
    if (compute_value_alpha(blowout, cfg) != 0.f) return false;
    if (std::fabs(build_value_target(blowout, cfg) - 32.0f) > 1e-6f) return false;
    return true;
}

bool test_sample_weights() {
    std::vector<PositionRow> rows(6);
    const float margins[6] = {0.f, -4.f, 8.f, -14.f, 24.f, -40.f};
    for (int i = 0; i < 6; i++) rows[i].margin = margins[i];

    // UNIFORM
    SampleWeightConfig ucfg{};
    ucfg.mode = SampleWeightMode::UNIFORM;
    float w[6];
    build_sample_weights(rows.data(), rows.size(), ucfg, w, true);
    for (float v : w)
        if (std::fabs(v - 1.0f) > 1e-6f) return false;

    // CLOSE_FOCUS STEP
    SampleWeightConfig scfg{};
    scfg.mode = SampleWeightMode::CLOSE_FOCUS;
    scfg.shape = CloseFocusShape::STEP;
    scfg.close_thresh = 8.0f;
    scfg.w_close = 3.0f;
    scfg.w_far = 1.0f;
    build_sample_weights(rows.data(), rows.size(), scfg, w, true);
    double mean = 0.0;
    for (float v : w) mean += v;
    mean /= 6.0;
    if (std::fabs(mean - 1.0) > 1e-6) return false;
    // 3 close (w=3) + 3 far (w=1) -> raw mean = 2.0 -> normalized close = 1.5, far = 0.5
    if (std::fabs(w[0] - 1.5f) > 1e-5f || std::fabs(w[2] - 1.5f) > 1e-5f || std::fabs(w[3] - 0.5f) > 1e-5f)
        return false;

    // CLOSE_FOCUS GAUSSIAN & SIGMOID: strictly decreasing in |margin|, mean = 1.0
    for (CloseFocusShape shape : {CloseFocusShape::GAUSSIAN, CloseFocusShape::SIGMOID}) {
        SampleWeightConfig ccfg{};
        ccfg.mode = SampleWeightMode::CLOSE_FOCUS;
        ccfg.shape = shape;
        ccfg.close_thresh = 10.0f;
        ccfg.w_min = 0.25f;
        ccfg.sigma = 10.0f;
        build_sample_weights(rows.data(), rows.size(), ccfg, w, true);
        double m = 0.0;
        for (int i = 0; i < 6; i++) {
            m += w[i];
            if (i > 0 && !(w[i - 1] > w[i])) return false;
        }
        if (std::fabs(m / 6.0 - 1.0) > 1e-6) return false;
    }
    return true;
}

bool test_symmetry_turn() {
    DistillTarget orig{};
    orig.legal = (1ULL << 19) | (1ULL << 26) | (1ULL << 37) | (1ULL << 44);
    orig.policy[19] = 0.4f;
    orig.policy[26] = 0.3f;
    orig.policy[37] = 0.2f;
    orig.policy[44] = 0.1f;
    orig.margin_target = 5.5f;
    orig.outcome_margin = 6.0f;
    orig.sample_weight = 1.25f;
    orig.policy_weight = 1.0f;
    orig.margin_weight = 0.5f;

    DistillTarget cur = orig, next{};
    for (int t = 0; t < 4; t++) {
        turn_target(cur, next, 1);  // quarter turn counterclockwise
        if (!valid_distribution(next.policy, next.legal)) return false;
        if (__builtin_popcountll(next.legal) != 4) return false;
        cur = next;
    }
    if (cur.legal != orig.legal) return false;
    for (int a = 0; a < ACTIONS; a++)
        if (std::fabs(cur.policy[a] - orig.policy[a]) > 1e-6f) return false;
    return true;
}

// ---------------------------------------------------------------------------
// Real .games dataset tests (both 1024-visit full and 256-visit early slices)
// ---------------------------------------------------------------------------

bool test_real_games_dataset(std::vector<DistillTarget>& out_deep_targets) {
    const std::string path = find_test_games_path();
    if (path.empty()) return false;
    const GamesFile f(path);
    const size_t n_pos = f.rows("me");
    const size_t n_deep = f.rows("early_search_value");
    if (n_pos == 0 || n_deep == 0) return false;

    const auto* legal = f.get<uint64_t>("legal");
    const auto* flags = f.get<uint8_t>("flags");
    const auto* margin = f.get<int8_t>("margin");
    const auto* to_out = f.get<uint8_t>("moves_to_outcome");
    const auto* raw_val = f.get<float>("raw_value");
    const auto* search_val = f.get<float>("search_value");
    const auto* early_val = f.get<float>("early_search_value");
    const auto* visits = f.get<uint16_t>("visits");
    const auto* early_visits = f.get<uint16_t>("early_visits");
    const auto* q = f.get<__half>("q");
    const auto* early_q = f.get<__half>("early_q");
    const auto* logit = f.get<__half>("logit");
    const auto* noisy_prior = f.get<__half>("noisy_prior");

    const PolicyTargetMode pmodes[] = {PolicyTargetMode::VISITS, PolicyTargetMode::KATAGO_PRUNED,
                                       PolicyTargetMode::COMPLETED_Q, PolicyTargetMode::TEACHER_SOFTMAX};
    const ValueTargetMode vmodes[] = {ValueTargetMode::OUTCOME, ValueTargetMode::SEARCH_Q,
                                      ValueTargetMode::FIXED_MIX, ValueTargetMode::PHASE_DECAY};

    size_t move_at = 0, deep_pos = 0, deep_move_at = 0;
    int pruned_mass_drops = 0;
    int proven_checked = 0;

    std::vector<PositionBuffer> deep_bufs(n_deep);
    std::vector<PositionRow> deep_rows(n_deep);

    for (size_t p = 0; p < n_pos; p++) {
        const int nm = legal[p] == 0ULL ? 1 : __builtin_popcountll(legal[p]);
        const bool is_full = (flags[p] & FLAG_FULL) != 0;

        // 1) Full (1024-visit on deep, 256-visit on fast) slice
        PositionBuffer buf_full;
        const PositionRow& r_full = buf_full.fill(
            legal[p], flags[p], float(margin[p]), to_out[p], raw_val[p], search_val[p], nullptr,
            visits + move_at, q + move_at, logit + move_at, is_full ? (noisy_prior + deep_move_at) : nullptr, nm);

        float p_vis[ACTIONS], p_prune[ACTIONS];
        for (PolicyTargetMode pm : pmodes) {
            PolicyTargetConfig pcfg{};
            pcfg.mode = pm;
            float pol[ACTIONS];
            build_policy_target(r_full, pcfg, pol);
            if (!valid_distribution(pol, r_full.legal)) return false;
            if (pm == PolicyTargetMode::VISITS) std::memcpy(p_vis, pol, sizeof(pol));
            if (pm == PolicyTargetMode::KATAGO_PRUNED) std::memcpy(p_prune, pol, sizeof(pol));
        }

        // Check if KataGo pruning strictly reduced mass on worse low-visit moves on real data
        if (is_full && nm > 1) {
            int best = 0;
            for (int i = 1; i < nm; i++)
                if (r_full.moves[i].visits > r_full.moves[best].visits) best = i;
            for (int i = 0; i < nm; i++) {
                if (i == best || r_full.moves[i].visits == 0) continue;
                const int a = r_full.moves[i].action;
                if (r_full.moves[i].q < r_full.moves[best].q - 2.0f && p_prune[a] < p_vis[a] - 1e-6f) {
                    pruned_mass_drops++;
                    break;
                }
            }
        }

        for (ValueTargetMode vm : vmodes) {
            ValueTargetConfig vcfg{};
            vcfg.mode = vm;
            vcfg.alpha = 0.4f;
            vcfg.alpha_max = 0.5f;
            vcfg.decay = PhaseDecaySchedule::EXP;
            const float vt = build_value_target(r_full, vcfg);
            if (!std::isfinite(vt) || std::fabs(vt) > 64.0f) return false;
            if ((flags[p] & FLAG_PROVEN) && (vm == ValueTargetMode::FIXED_MIX || vm == ValueTargetMode::PHASE_DECAY)) {
                if (std::fabs(vt - float(margin[p])) > 1e-6f) return false;
                proven_checked++;
            }
        }

        // 2) Early (256-visit) slice on deep positions via the exact same PositionRow API!
        if (is_full) {
            const PositionRow& r_early = deep_bufs[deep_pos].fill(
                legal[p], flags[p], float(margin[p]), to_out[p], raw_val[p], early_val[deep_pos], nullptr,
                early_visits + deep_move_at, early_q + deep_move_at, logit + move_at, noisy_prior + deep_move_at, nm);
            deep_rows[deep_pos] = r_early;
            for (PolicyTargetMode pm : pmodes) {
                PolicyTargetConfig pcfg{};
                pcfg.mode = pm;
                float pol[ACTIONS];
                build_policy_target(r_early, pcfg, pol);
                if (!valid_distribution(pol, r_early.legal)) return false;
            }
            deep_pos++;
            deep_move_at += size_t(nm);
        }
        move_at += size_t(nm);
    }

    if (deep_pos != n_deep || pruned_mass_drops == 0) return false;

    // Build normalized DistillTargets batch from the 67 deep positions
    PolicyTargetConfig pcfg{};
    pcfg.mode = PolicyTargetMode::KATAGO_PRUNED;
    ValueTargetConfig vcfg{};
    vcfg.mode = ValueTargetMode::PHASE_DECAY;
    vcfg.decay = PhaseDecaySchedule::LINEAR;
    vcfg.alpha_max = 0.5f;
    SampleWeightConfig wcfg{};
    wcfg.mode = SampleWeightMode::CLOSE_FOCUS;
    wcfg.shape = CloseFocusShape::GAUSSIAN;
    wcfg.w_min = 0.25f;
    wcfg.sigma = 10.0f;

    out_deep_targets = build_distill_targets(deep_rows.data(), deep_rows.size(), pcfg, vcfg, wcfg, true);
    double w_sum = 0.0;
    for (const DistillTarget& t : out_deep_targets) {
        if (!valid_distribution(t.policy, t.legal)) return false;
        if (!std::isfinite(t.margin_target) || !std::isfinite(t.sample_weight)) return false;
        w_sum += double(t.sample_weight);
    }
    return std::fabs(w_sum / double(out_deep_targets.size()) - 1.0) <= 1e-5;
}

// ---------------------------------------------------------------------------
// GPU loss & gradient finite-difference tests
// ---------------------------------------------------------------------------

// Single-sample gradient check kernel across all 10 cases:
//  0: PolicyLoss multi-move (uint64_t legal, weight=2.35)
//  1: PolicyLoss multi-move (uint8_t[9] overload, weight=1.70) + pass move check
//  2: TWO_HOT_CE continuous target = 3.4, weight=1.85
//  3: TWO_HOT_CE boundary target = -64.0, weight=0.75 (plus exact one-hot CE match at +64.0)
//  4: HL_GAUSS interior target = -7.3, sigma=2.0, weight=1.60
//  5: HL_GAUSS boundary target = +64.0, sigma=1.5, weight=2.10 (plus -64.0 check)
//  6: EXPECTED_HUBER quadratic region (|E[m] - y| < delta=8.0), weight=1.40
//  7: EXPECTED_HUBER linear region (|E[m] - y| > delta=1.5), weight=0.90
//  8: HYBRID_CE_HUBER (TWO_HOT_CE + EXPECTED_HUBER), weight=1.90
//  9: HYBRID_CE_HUBER (HL_GAUSS + EXPECTED_HUBER), weight=1.30
// 10: TWO_HOT_CE upper boundary target = +64.0, weight=1.15
// 11: HL_GAUSS lower boundary target = -64.0, sigma=2.0, weight=0.85
static constexpr int NUM_FD_CASES = 12;

__global__ void k_check_single_losses(double* max_err, int* sanity_ok) {
    const int c = threadIdx.x;
    if (c >= NUM_FD_CASES) return;

    int ok = 1;
    double worst = 0.0;
#if defined(PRECISION_FLOAT64)
    const real_t eps = real_t(1e-6);
#endif

    if (c == 0 || c == 1) {
        const bool is_pass = (c == 1);
        const uint64_t legal = is_pass ? 0ULL : ((1ULL << 0) | (1ULL << 7) | (1ULL << 27) | (1ULL << 36) | (1ULL << 63));
        float target[ACTIONS];
        for (int a = 0; a < ACTIONS; a++) target[a] = 0.f;
        if (is_pass) {
            target[PASS] = 1.f;
        } else {
            target[0] = 0.35f;
            target[7] = 0.25f;
            target[27] = 0.20f;
            target[36] = 0.15f;
            target[63] = 0.05f;
        }
        uint8_t legal_bytes[9];
        legal_mask_to_bytes(legal, legal_bytes);

        real_t logits[ACTIONS], grad[ACTIONS];
        for (int a = 0; a < ACTIONS; a++) logits[a] = sin(real_t((a + 1) * (c + 1) * 0.37));
        const real_t w = is_pass ? real_t(1.70) : real_t(2.35);

        const real_t base_loss = is_pass ? policy_loss(logits, target, legal_bytes, w, grad)
                                         : policy_loss(logits, target, legal, w, grad);
        if (!isfinite(base_loss)) ok = 0;

        real_t grad_sum = real_t(0);
        for (int a = 0; a < ACTIONS; a++) {
            const bool is_leg = (a == PASS) ? (legal == 0ULL) : (((legal >> a) & 1ULL) != 0ULL);
            if (!is_leg && grad[a] != real_t(0)) ok = 0;
            if (!isfinite(grad[a])) ok = 0;
            grad_sum += grad[a];
        }
        if (fabs(double(grad_sum)) > 1e-5) ok = 0;

#if defined(PRECISION_FLOAT64)
        real_t dummy[ACTIONS];
        for (int a = 0; a < ACTIONS; a++) {
            const real_t orig = logits[a];
            logits[a] = orig + eps;
            const real_t hi = is_pass ? policy_loss(logits, target, legal_bytes, w, dummy)
                                      : policy_loss(logits, target, legal, w, dummy);
            logits[a] = orig - eps;
            const real_t lo = is_pass ? policy_loss(logits, target, legal_bytes, w, dummy)
                                      : policy_loss(logits, target, legal, w, dummy);
            logits[a] = orig;
            const double fd = double(hi - lo) / (2.0 * double(eps));
            worst = fmax(worst, fabs(double(grad[a]) - fd));
        }
#endif
    } else {
        MarginLossConfig cfg{};
        real_t target = real_t(0);
        real_t w = real_t(1);
        real_t logits[MARGINS], grad[MARGINS], dummy[MARGINS];
        for (int k = 0; k < MARGINS; k++) logits[k] = cos(real_t((k + 1) * (c + 1) * 0.29)) * real_t(1.2);

        if (c == 2) {
            cfg.mode = MarginLossMode::TWO_HOT_CE;
            target = real_t(3.4);
            w = real_t(1.85);
        } else if (c == 3) {
            cfg.mode = MarginLossMode::TWO_HOT_CE;
            target = real_t(-64.0);
            w = real_t(0.75);
        } else if (c == 4) {
            cfg.mode = MarginLossMode::HL_GAUSS;
            cfg.hl_sigma = 2.0f;
            target = real_t(-7.3);
            w = real_t(1.60);
        } else if (c == 5) {
            cfg.mode = MarginLossMode::HL_GAUSS;
            cfg.hl_sigma = 1.5f;
            target = real_t(64.0);
            w = real_t(2.10);
        } else if (c == 6) {
            // Quadratic region: choose target close to expected_margin(logits) so |diff| < delta
            cfg.mode = MarginLossMode::EXPECTED_HUBER;
            cfg.huber_delta = 8.0f;
            target = expected_margin(logits) + real_t(2.3);
            w = real_t(1.40);
        } else if (c == 7) {
            // Linear region: choose target far from expected_margin(logits) so |diff| > delta
            cfg.mode = MarginLossMode::EXPECTED_HUBER;
            cfg.huber_delta = 1.5f;
            target = expected_margin(logits) - real_t(9.7);
            w = real_t(0.90);
        } else if (c == 8) {
            cfg.mode = MarginLossMode::HYBRID_CE_HUBER;
            cfg.hybrid_use_hl_gauss = false;
            cfg.hybrid_ce_weight = 0.8f;
            cfg.hybrid_huber_weight = 0.25f;
            cfg.huber_delta = 3.0f;
            target = real_t(5.6);
            w = real_t(1.90);
        } else if (c == 9) {
            cfg.mode = MarginLossMode::HYBRID_CE_HUBER;
            cfg.hybrid_use_hl_gauss = true;
            cfg.hl_sigma = 2.5f;
            cfg.hybrid_ce_weight = 0.7f;
            cfg.hybrid_huber_weight = 0.3f;
            cfg.huber_delta = 2.0f;
            target = real_t(-11.2);
            w = real_t(1.30);
        } else if (c == 10) {
            cfg.mode = MarginLossMode::TWO_HOT_CE;
            target = real_t(64.0);
            w = real_t(1.15);
        } else if (c == 11) {
            cfg.mode = MarginLossMode::HL_GAUSS;
            cfg.hl_sigma = 2.0f;
            target = real_t(-64.0);
            w = real_t(0.85);
        }

        // Verify TWO_HOT_CE at exact even margins (-64, +64) matches exact one-hot CE
        if (c == 3 || c == 10) {
            const int bin = (c == 3) ? 0 : (MARGINS - 1);
            real_t m = logits[0], z = real_t(0);
            for (int k = 1; k < MARGINS; k++) m = fmax(m, logits[k]);
            for (int k = 0; k < MARGINS; k++) z += exp(logits[k] - m);
            const real_t want = w * (log(z) - (logits[bin] - m));
            const real_t got = margin_loss(logits, target, cfg, w, dummy);
            if (fabs(double(got - want)) > 1e-5) ok = 0;
        }

        // Extra sanity checks on HL-Gauss distribution properties
        if (cfg.mode == MarginLossMode::HL_GAUSS) {
            real_t hp[MARGINS];
            hl_gauss_probs(target, real_t(cfg.hl_sigma), hp);
            real_t hsum = real_t(0);
            int peak = 0;
            for (int k = 0; k < MARGINS; k++) {
                if (!isfinite(hp[k]) || hp[k] < real_t(0)) ok = 0;
                hsum += hp[k];
                if (hp[k] > hp[peak]) peak = k;
            }
            if (fabs(double(hsum) - 1.0) > 1e-5) ok = 0;
            // Peak bin center should be within 2 discs of target
            if (fabs(double(2 * peak - 64) - double(target)) > 2.0) ok = 0;
        }

        const real_t base_loss = margin_loss(logits, target, cfg, w, grad);
        if (!isfinite(base_loss)) ok = 0;

        real_t grad_sum = real_t(0);
        for (int k = 0; k < MARGINS; k++) {
            if (!isfinite(grad[k])) ok = 0;
            grad_sum += grad[k];
        }
        // Softmax shift invariance: sum_k dL/dz_k == 0
        if (fabs(double(grad_sum)) > 1e-4) ok = 0;

#if defined(PRECISION_FLOAT64)
        for (int k = 0; k < MARGINS; k++) {
            const real_t orig = logits[k];
            logits[k] = orig + eps;
            const real_t hi = margin_loss(logits, target, cfg, w, dummy);
            logits[k] = orig - eps;
            const real_t lo = margin_loss(logits, target, cfg, w, dummy);
            logits[k] = orig;
            const double fd = double(hi - lo) / (2.0 * double(eps));
            worst = fmax(worst, fabs(double(grad[k]) - fd));
        }
#endif
    }

    max_err[c] = worst;
    sanity_ok[c] = ok;
}

bool test_batched_gpu_kernels(const std::vector<DistillTarget>& targets, double& out_batch_fd_err) {
    out_batch_fd_err = 0.0;
    const int n = int(targets.size());
    if (n <= 0) return false;

    Scope scope;
    DistillTarget* gpu_targets = device<DistillTarget>(size_t(n));
    to_device(gpu_targets, targets.data(), size_t(n));

    std::vector<real_t> h_plogits(size_t(n) * ACTIONS), h_mlogits(size_t(n) * MARGINS);
    for (size_t i = 0; i < h_plogits.size(); i++) h_plogits[i] = real_t(std::sin(double(i) * 0.17 + 0.3));
    for (size_t i = 0; i < h_mlogits.size(); i++) h_mlogits[i] = real_t(std::cos(double(i) * 0.13 - 0.2));

    real_t* gpu_po = device<real_t>(h_plogits.size());
    real_t* gpu_mo = device<real_t>(h_mlogits.size());
    to_device(gpu_po, h_plogits.data(), h_plogits.size());
    to_device(gpu_mo, h_mlogits.data(), h_mlogits.size());

    real_t* gpu_pg1 = device<real_t>(h_plogits.size());
    real_t* gpu_mg1 = device<real_t>(h_mlogits.size());
    real_t* gpu_pl1 = device<real_t>(size_t(n));
    real_t* gpu_ml1 = device<real_t>(size_t(n));
    real_t* gpu_me1 = device<real_t>(size_t(n));

    real_t* gpu_pg2 = device<real_t>(h_plogits.size());
    real_t* gpu_mg2 = device<real_t>(h_mlogits.size());
    real_t* gpu_pl2 = device<real_t>(size_t(n));
    real_t* gpu_ml2 = device<real_t>(size_t(n));
    real_t* gpu_me2 = device<real_t>(size_t(n));

    MarginLossConfig mcfg{};
    mcfg.mode = MarginLossMode::HYBRID_CE_HUBER;
    mcfg.hybrid_use_hl_gauss = true;
    mcfg.hl_sigma = 2.0f;
    mcfg.huber_delta = 3.5f;
    mcfg.hybrid_ce_weight = 1.0f;
    mcfg.hybrid_huber_weight = 0.2f;

    const real_t p_scale = real_t(1.25), m_scale = real_t(0.65);
    const int blocks = blocks_of(size_t(n), LOSS_THREADS);
    LAUNCH(blocks, LOSS_THREADS, k_policy_loss, gpu_targets, n, gpu_po, p_scale, gpu_pg1, gpu_pl1);
    LAUNCH(blocks, LOSS_THREADS, k_margin_loss, gpu_targets, n, gpu_mo, mcfg, m_scale, gpu_mg1, gpu_ml1, gpu_me1);
    LAUNCH(blocks, LOSS_THREADS, k_distill_losses, gpu_targets, n, gpu_po, gpu_mo, mcfg, p_scale, m_scale, gpu_pg2,
           gpu_mg2, gpu_pl2, gpu_ml2, gpu_me2);

    const auto pg1 = to_host(gpu_pg1, h_plogits.size()), pg2 = to_host(gpu_pg2, h_plogits.size());
    const auto mg1 = to_host(gpu_mg1, h_mlogits.size()), mg2 = to_host(gpu_mg2, h_mlogits.size());
    const auto pl1 = to_host(gpu_pl1, size_t(n)), pl2 = to_host(gpu_pl2, size_t(n));
    const auto ml1 = to_host(gpu_ml1, size_t(n)), ml2 = to_host(gpu_ml2, size_t(n));
    const auto me1 = to_host(gpu_me1, size_t(n)), me2 = to_host(gpu_me2, size_t(n));

    for (int i = 0; i < n; i++) {
        if (!std::isfinite(double(pl1[i])) || !std::isfinite(double(ml1[i])) || !std::isfinite(double(me1[i])))
            return false;
        if (std::fabs(double(pl1[i] - pl2[i])) > 1e-6 || std::fabs(double(ml1[i] - ml2[i])) > 1e-6 ||
            std::fabs(double(me1[i] - me2[i])) > 1e-6)
            return false;
        if (double(me1[i]) < 0.0) return false;
    }
    for (size_t i = 0; i < pg1.size(); i++)
        if (!std::isfinite(double(pg1[i])) || std::fabs(double(pg1[i] - pg2[i])) > 1e-6) return false;
    for (size_t i = 0; i < mg1.size(); i++)
        if (!std::isfinite(double(mg1[i])) || std::fabs(double(mg1[i] - mg2[i])) > 1e-6) return false;

#if defined(PRECISION_FLOAT64)
    // Verify batch scaling (scale / count) via finite difference on sample 0's objective
    auto eval_batch_obj = [&]() -> double {
        to_device(gpu_po, h_plogits.data(), h_plogits.size());
        to_device(gpu_mo, h_mlogits.data(), h_mlogits.size());
        LAUNCH(blocks, LOSS_THREADS, k_distill_losses, gpu_targets, n, gpu_po, gpu_mo, mcfg, p_scale, m_scale, nullptr,
               nullptr, gpu_pl2, gpu_ml2, nullptr);
        const auto pl = to_host(gpu_pl2, size_t(n)), ml = to_host(gpu_ml2, size_t(n));
        double sum = 0.0;
        for (int i = 0; i < n; i++) sum += double(p_scale) * double(pl[i]) + double(m_scale) * double(ml[i]);
        return sum / double(n);
    };
    const double eps = 1e-6;
    for (int idx : {0, 17, 32, 64}) {
        const real_t orig_p = h_plogits[size_t(idx)];
        h_plogits[size_t(idx)] = orig_p + eps;
        const double hi_p = eval_batch_obj();
        h_plogits[size_t(idx)] = orig_p - eps;
        const double lo_p = eval_batch_obj();
        h_plogits[size_t(idx)] = orig_p;
        out_batch_fd_err = std::fmax(out_batch_fd_err, std::fabs(double(pg2[size_t(idx)]) - (hi_p - lo_p) / (2.0 * eps)));

        const real_t orig_m = h_mlogits[size_t(idx)];
        h_mlogits[size_t(idx)] = orig_m + eps;
        const double hi_m = eval_batch_obj();
        h_mlogits[size_t(idx)] = orig_m - eps;
        const double lo_m = eval_batch_obj();
        h_mlogits[size_t(idx)] = orig_m;
        out_batch_fd_err = std::fmax(out_batch_fd_err, std::fabs(double(mg2[size_t(idx)]) - (hi_m - lo_m) / (2.0 * eps)));
    }
#endif
    return true;
}

}  // namespace

int main() {
    Report report;

    report("pass & single-move policy targets", !test_pass_and_single_move());
    report("VISITS & TEACHER_SOFTMAX policy targets", !test_visits_and_teacher_softmax());
    report("KATAGO_PRUNED policy target & fallback", !test_katago_pruned());
    report("COMPLETED_Q / GUMBEL policy target & NaN completion", !test_completed_q_gumbel());
    report("value targets (OUTCOME, SEARCH_Q, FIXED_MIX, PHASE_DECAY)", !test_value_targets());
    report("sample weights (UNIFORM, CLOSE_FOCUS) & normalization", !test_sample_weights());
    report("DistillTarget symmetry turning", !test_symmetry_turn());

    std::vector<DistillTarget> deep_targets;
    report("real 000000.games (1024-visit + 256-visit slices)", !test_real_games_dataset(deep_targets));

    {
        Scope scope;
        double* gpu_err = device<double>(NUM_FD_CASES);
        int* gpu_ok = device<int>(NUM_FD_CASES);
        LAUNCH(1, NUM_FD_CASES, k_check_single_losses, gpu_err, gpu_ok);
        const auto errs = to_host(gpu_err, NUM_FD_CASES);
        const auto oks = to_host(gpu_ok, NUM_FD_CASES);
        int all_ok = 1;
        double worst = 0.0;
        for (int c = 0; c < NUM_FD_CASES; c++) {
            all_ok &= oks[c];
            worst = std::fmax(worst, errs[c]);
        }
        report("GPU single-sample loss sanity (all 12 cases)", !all_ok);
#if defined(PRECISION_FLOAT64)
        report("GPU loss finite-diff gradients (all 5 modes)", worst, 1e-6);
#endif
    }

    double batch_fd_err = 0.0;
    report("GPU batched kernels on real 000000.games batch", !test_batched_gpu_kernels(deep_targets, batch_fd_err));
#if defined(PRECISION_FLOAT64)
    report("GPU batched k_distill_losses finite-diff gradients", batch_fd_err, 1e-6);
#endif

    if (report.failures.empty()) puts("distill_targets: all checks passed");
    else printf("distill_targets: %zu checks FAILED\n", report.failures.size());
    return !report.failures.empty();
}
