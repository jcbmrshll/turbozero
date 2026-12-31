// precision: float64
// Checks the offline harness:
// 1. OfflinePolicy and OfflineMargin gradients (both dist and scalar mix modes, with per-sample weights)
//    against float64 finite differences.
// 2. keep_root_priors split search (32 + 96 visits with Dirichlet noise) is bit-exact with a single 128-visit search.
// 3. TD(lambda), k-step, clamp, and share schedules handle passes (player sign flips) and solve boundaries cleanly.
#include <cmath>
#include <cstdio>
#include <vector>

#include "../../../core/checks.cuh"
#include "../offline/trainer.cuh"

namespace {

__global__ void k_check_grads(double* max_off) {
    const int idx = threadIdx.x;  // 0: dist share=0, 1: dist share=0.4, 2: scalar share=0.4, 3: weighted
    othello::offline::OfflineSample s{};
    for (int a = 0; a < 10; a++) s.legal[a / 8] |= uint8_t(1u << (a % 8)), s.policy[a] = 0.1f;
    s.outcome_margin = int8_t(-12);
    s.alt_value = 7.3f;
    s.mix_mode = idx == 2 ? 1 : 0;
    s.alt_share = idx == 0 ? 0.f : 0.4f;
    s.policy_weight = idx == 3 ? 2.5f : 1.f;
    s.margin_weight = idx == 3 ? 0.35f : 1.f;

    real_t plogits[Othello::ACTIONS], pgrad[Othello::ACTIONS], dummy[Othello::ACTIONS];
    for (int a = 0; a < Othello::ACTIONS; a++) plogits[a] = sin(real_t(a * (idx + 1) + 0.3));
    othello::offline::detail::offline_policy_loss(plogits, s, pgrad);
    double worst = 0;
    const double eps = 1e-6;
    for (int a = 0; a < Othello::ACTIONS; a++) {
        const real_t orig = plogits[a];
        plogits[a] = orig + eps;
        const real_t hi = othello::offline::detail::offline_policy_loss(plogits, s, dummy);
        plogits[a] = orig - eps;
        const real_t lo = othello::offline::detail::offline_policy_loss(plogits, s, dummy);
        plogits[a] = orig;
        worst = fmax(worst, fabs(double(pgrad[a]) - double(hi - lo) / (2 * eps)));
    }

    real_t mlogits[othello::MARGINS], mgrad[othello::MARGINS], mdummy[othello::MARGINS];
    for (int i = 0; i < othello::MARGINS; i++) mlogits[i] = cos(real_t(i * (idx + 2) * 0.7));
    othello::offline::detail::offline_margin_loss(mlogits, s, mgrad);
    for (int i = 0; i < othello::MARGINS; i++) {
        const real_t orig = mlogits[i];
        mlogits[i] = orig + eps;
        const real_t hi = othello::offline::detail::offline_margin_loss(mlogits, s, mdummy);
        mlogits[i] = orig - eps;
        const real_t lo = othello::offline::detail::offline_margin_loss(mlogits, s, mdummy);
        mlogits[i] = orig;
        worst = fmax(worst, fabs(double(mgrad[i]) - double(hi - lo) / (2 * eps)));
    }
    max_off[idx] = worst;
}

float toy_eval(const Othello::Input& at, float* logits) {
    Random random{at.me ^ at.opp * 0x9e3779b97f4a7c15ULL};
    for (int a = 0; a < Othello::ACTIONS; a++) logits[a] = float(random.next() >> 44) * 0x1p-18f;
    return float(__builtin_popcountll(at.me) - __builtin_popcountll(at.opp)) * 0.5f;
}

bool check_split_search_bitexact() {
    Random start_rng{42};
    for (int g = 0; g < 16; g++) {
        const Othello::State st = Othello::start(start_rng);
        SearchTree<Othello> single, split;
        single.outcome = split.outcome = [](const Othello::State& e, int p) { return float(Othello::margin(e, p)); };
        single.most = split.most = 64;
        single.random.state = split.random.state = 999 + g;
        single.start(st), split.start(st);

        auto run_tree = [](SearchTree<Othello>& t, const SearchOptions& opt) {
            t.begin(opt);
            Othello::Input in;
            float logits[Othello::ACTIONS];
            while (t.next_leaf(in)) t.evaluated(toy_eval(in, logits), logits);
            return t.result();
        };

        const SearchOptions opt128{.visits = 128, .noise = 0.25f, .noise_alpha = 0.3f, .prior_temperature = 1.5f, .value_scale = 6};
        const SearchOptions opt32{.visits = 32, .noise = 0.25f, .noise_alpha = 0.3f, .prior_temperature = 1.5f, .value_scale = 6, .keep_root_priors = false};
        const SearchOptions opt96{.visits = 96, .noise = 0.25f, .noise_alpha = 0.3f, .prior_temperature = 1.5f, .value_scale = 6, .keep_root_priors = true};

        const auto r1 = run_tree(single, opt128);
        (void)run_tree(split, opt32);
        const auto r2 = run_tree(split, opt96);
        if (memcmp(&r1, &r2, sizeof(r1)) != 0 || single.random.state != split.random.state) return false;
    }
    return true;
}

bool check_td_and_targets() {
    using namespace othello::offline;
    // 4-move game: ply 0 (p0), ply 1 (p1), ply 2 (p1 — pass happened!), ply 3 (p0, solve point!)
    // outcome_margin at solve point (ply 3, p0) is +10 for p0, -10 for p1.
    std::vector<MoveRecord> moves(4);
    for (int i = 0; i < 4; i++) moves[i].game_id = 0, moves[i].ply = uint8_t(i), moves[i].flags = FLAG_FULL;
    moves[0].player = 0, moves[0].moves_to_outcome = 3, moves[0].outcome_margin = 10, moves[0].search_value = 2.f;
    moves[1].player = 1, moves[1].moves_to_outcome = 2, moves[1].outcome_margin = -10, moves[1].search_value = -4.f;  // +4 for p0
    moves[2].player = 1, moves[2].moves_to_outcome = 1, moves[2].outcome_margin = -10, moves[2].search_value = -6.f;  // +6 for p0
    moves[3].player = 0, moves[3].moves_to_outcome = 0, moves[3].outcome_margin = 10, moves[3].search_value = 10.f;

    // For ply 0 (d = 3), td:0.5 = 0.5*(+4) + 0.25*(+6) + 0.25*(+10) = 2 + 1.5 + 2.5 = 6.0
    const float td0 = compute_alt_value(moves, 0, 4, 0, "td:0.5");
    // For ply 1 (d = 2, player 1, ply 2 is ALSO player 1 -> sign = +1!), td:0.5 = 0.5*(-6) + 0.5*(-10) = -8.0
    const float td1 = compute_alt_value(moves, 0, 4, 1, "td:0.5");
    // For ply 2 (d = 1), next move IS solve point -> exact outcome -10
    const float td2 = compute_alt_value(moves, 0, 4, 2, "td:0.5");
    // kstep:1 at ply 0 -> +4; kstep:3 at ply 0 -> +10; clamp:5 at ply 0 -> clamp(10, -3, 7) = 7
    const float k1 = compute_alt_value(moves, 0, 4, 0, "kstep:1");
    const float k3 = compute_alt_value(moves, 0, 4, 0, "kstep:3");
    const float cl = compute_alt_value(moves, 0, 4, 0, "clamp:5");
    return fabs(td0 - 6.f) < 1e-5f && fabs(td1 - (-8.f)) < 1e-5f && fabs(td2 - (-10.f)) < 1e-5f &&
           fabs(k1 - 4.f) < 1e-5f && fabs(k3 - 10.f) < 1e-5f && fabs(cl - 7.f) < 1e-5f;
}

}  // namespace

int main() {
    Report report;
    double* gpu_off = device<double>(4);
    LAUNCH(1, 4, k_check_grads, gpu_off);
    double worst = 0;
    for (double v : to_host(gpu_off, 4)) worst = fmax(worst, v);
    report("offline policy & margin gradients vs finite diff", worst, 1e-7);
    report("split 32+96 search with keep_root_priors matches single 128 search", !check_split_search_bitexact());
    report("TD(lambda), k-step, pass sign flips, and clamp targets", !check_td_and_targets());
    if (report.failures.empty()) puts("all checks passed");
    else printf("%zu checks FAILED\n", report.failures.size());
    return !report.failures.empty();
}
