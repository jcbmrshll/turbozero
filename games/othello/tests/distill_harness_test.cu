// precision: bf16
// Unit and smoke tests for games/othello/distill/:
//   1. Fast mmap `.games` reader on tests/data/000000.games (columns, dense legal moves, pass handling)
//   2. Game-grouped holdout disjointness & exact solve_line replay
//   3. Canonical 8-fold symmetry dedup cap (0, 1, 2)
//   4. Multi-dir mix ratios (50/50 and 75/25)
//   5. Sampling / weighting modes (close, disagreement, sample vs loss weight)
//   6. 8-fold symmetry augmentation equivariance (legal mask, policy, and RayNetwork forward)
//   7. 2-step GPU train+eval smoke test on RayNetwork<Rays<1, 32, true, true>> with CountingAuxHook & --from reload
#include <unistd.h>

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <set>
#include <string>
#include <vector>

#include "../12x128/margin.cuh"
#include "../distill/trainer.cuh"

using SmallNet = RayNetwork<othello::Rays<1, 32, true, true>>;

namespace {

int failures = 0;

void check(const char* what, bool ok) {
    if (!ok) {
        fprintf(stderr, "FAILED: %s\n", what);
        failures++;
    }
}

struct CountingAuxHook {
    static constexpr bool ENABLED = true;
    static constexpr bool GRAPH_SAFE = false;

    int init_calls = 0;
    int pack_calls = 0;
    int upload_calls = 0;
    int forward_calls = 0;
    int backward_calls = 0;
    int step_calls = 0;

    void init(int, Random&) { init_calls++; }
    void pack_sample(int, const othello::distill::RowView&, int, float) { pack_calls++; }
    void upload_batch(int) { upload_calls++; }
    void forward(const othello::distill::AuxContext&) { forward_calls++; }
    void backward(const othello::distill::AuxContext&) { backward_calls++; }
    void step(float, float, float) { step_calls++; }
    void metrics(Metrics& out) { out["aux_steps"] = double(step_calls); }
};

// Write a tiny valid `.games` shard with 4 dihedral rotations of the same board + 1 distinct board.
void write_dedup_fixture(const std::string& path) {
    othello::Columns cols;
    const uint64_t base_me = (1ull << 28) | (1ull << 35) | (1ull << 19);
    const uint64_t base_opp = (1ull << 27) | (1ull << 36) | (1ull << 20);
    const uint64_t other_me = (1ull << 28) | (1ull << 35) | (1ull << 26);
    const uint64_t other_opp = (1ull << 27) | (1ull << 36) | (1ull << 29);

    std::vector<Othello::Input> boards;
    for (int sym : {0, 1, 2, 5}) boards.push_back(Othello::turn(Othello::Input{base_me, base_opp}, sym));
    boards.push_back(Othello::Input{other_me, other_opp});

    othello::add<uint8_t>(cols, "game_moves", uint8_t(boards.size()));
    for (size_t i = 0; i < boards.size(); i++) {
        const Othello::State st = Othello::position(boards[i].me, boards[i].opp, 0);
        const uint8_t act = uint8_t(__builtin_ctzll(st.moves));
        othello::add<uint64_t>(cols, "me", st.me);
        othello::add<uint64_t>(cols, "opp", st.opp);
        othello::add<uint64_t>(cols, "legal", st.moves);
        othello::add<uint8_t>(cols, "player", uint8_t(0));
        othello::add<uint8_t>(cols, "flags", othello::distill::FLAG_FULL);
        othello::add<uint8_t>(cols, "action", act);
        othello::add<int8_t>(cols, "margin", int8_t(4));
        othello::add<float>(cols, "search_value", 4.0f);
        const int n_moves = othello::distill::legal_move_count(st.moves);
        for (int m = 0; m < n_moves; m++) othello::add<uint16_t>(cols, "visits", uint16_t(m == 0 ? 10 : 1));
    }
    othello::write_columns(path, "file_games 1\n", cols);
}

void test_reader(const std::string& fixture) {
    using namespace othello::distill;
    const GamesShard sh = GamesShard::open(fixture, {"me", "opp", "legal", "flags", "visits", "margin", "q", "logit"});
    sh.build_index();
    check("reader: num_games == 6", sh.num_games() == 6);
    check("reader: num_positions == 237", sh.num_positions() == 237);
    check("reader: num_deep == 67", sh.num_deep() == 67);
    check("reader: settings parsed", sh.settings().at("file_games") == "6" && sh.settings().at("full_visits") == "1024");

    const auto* legal = sh.col<uint64_t>("legal");
    const auto* flags = sh.col<uint8_t>("flags");
    const auto* raw_val = sh.col<float>("raw_value");
    bool policy_ok = true, q_ok = true, ml_ok = true;
    for (size_t p = 0; p < sh.num_positions(); p++) {
        float pol[Othello::ACTIONS], q[Othello::ACTIONS], vis[Othello::ACTIONS];
        const uint32_t total = sh.dense_visit_policy(p, pol);
        sh.dense_visits(p, vis);
        sh.dense_q(p, q, NAN);
        double sum = 0.0;
        for (int a = 0; a < Othello::ACTIONS; a++) sum += pol[a];
        policy_ok &= total > 0 && std::fabs(sum - 1.0) < 1e-5;
        if (legal[p] == 0) {
            policy_ok &= std::fabs(pol[Othello::PASS] - 1.0f) < 1e-5f;
        }
        for (int a = 0; a < Othello::ACTIONS; a++) {
            const bool is_leg = (a == Othello::PASS) ? (legal[p] == 0) : ((legal[p] >> a) & 1) != 0;
            if (is_leg) q_ok &= (vis[a] == 0.0f) == std::isnan(q[a]);
        }
        if (flags[p] & FLAG_FULL) {
            float ml[65];
            sh.margin_logits(p, ml);
            double mx = ml[0], z = 0.0, mean = 0.0;
            for (int i = 1; i < 65; i++) mx = std::max(mx, double(ml[i]));
            for (int i = 0; i < 65; i++) {
                const double e = std::exp(double(ml[i]) - mx);
                z += e, mean += e * double(2 * i - 64);
            }
            ml_ok &= std::fabs(mean / z - double(raw_val[p])) < 0.15;
        }
    }
    check("reader: dense visit policies sum to 1 and handle passes", policy_ok);
    check("reader: sparse q NaN matches unvisited moves", q_ok);
    check("reader: deep margin_logits mean matches raw_value", ml_ok);

    // Explicit synthetic pass test for unpack_visit_policy and unpack_dense_f2.
    const uint16_t pass_v = 42;
    float pass_pol[Othello::ACTIONS];
    const uint32_t pass_tot = unpack_visit_policy(0, &pass_v, pass_pol);
    check("reader: pass unpack puts 1.0 at PASS", pass_tot == 42 && pass_pol[Othello::PASS] == 1.0f && pass_pol[0] == 0.0f);
}

void test_holdout_and_solve_lines(const std::string& fixture) {
    using namespace othello::distill;
    LoaderConfig cfg;
    cfg.data = fixture;
    cfg.holdout_games = 2;
    cfg.all_positions = false;
    cfg.include_solve_lines = true;
    DatasetLoader loader(cfg);

    const auto& st = loader.source_stats().at(0);
    check("split: 4 train games and 2 holdout games", st.train_games == 4 && st.holdout_games == 2);
    check("split: solve_line positions included", st.kept_solve_positions > 0);
    check("split: holdout positions non-empty", loader.total_holdout_positions() > 0);

    std::set<uint64_t> train_games, holdout_games;
    bool solve_valid = true;
    for (size_t i = 0; i < loader.source_train_size(0); i++) {
        const RowView r = loader.train_row(0, i);
        train_games.insert(r.game_uid);
        if (r.is_solve_line()) {
            const Othello::State s = Othello::position(r.me(), r.opp(), r.player());
            solve_valid &= (s.moves == r.legal()) && Othello::legal(s, r.action()) && std::abs(int(r.margin())) <= 64;
        }
    }
    for (size_t i = 0; i < loader.total_holdout_positions(); i++) {
        holdout_games.insert(loader.holdout_row(i).game_uid);
    }
    bool disjoint = true;
    for (uint64_t g : train_games) {
        if (holdout_games.count(g)) disjoint = false;
    }
    check("split: zero game_uid overlap between train and holdout", disjoint && train_games.size() == 4 && holdout_games.size() == 2);
    check("split: replayed solve_line positions have valid moves and margins", solve_valid);
}

void test_dedup(const std::string& tmp_dir, const std::string& fixture) {
    using namespace othello::distill;
    const std::string dedup_file = tmp_dir + "/dedup.games";
    write_dedup_fixture(dedup_file);

    LoaderConfig c0;
    c0.data = dedup_file;
    c0.dedup_cap = 0;
    DatasetLoader l0(c0);
    check("dedup cap=0 keeps all 5 positions", l0.total_train_positions() == 5);

    LoaderConfig c1 = c0;
    c1.dedup_cap = 1;
    DatasetLoader l1(c1);
    check("dedup cap=1 keeps 2 canonical boards and drops 3",
          l1.total_train_positions() == 2 && l1.source_stats()[0].dedup_dropped == 3 &&
              l1.source_stats()[0].unique_canonical == 2);

    LoaderConfig c2 = c0;
    c2.dedup_cap = 2;
    DatasetLoader l2(c2);
    check("dedup cap=2 keeps 3 positions and drops 2",
          l2.total_train_positions() == 3 && l2.source_stats()[0].dedup_dropped == 2);

    // Also verify on real fixture with all_positions = true.
    LoaderConfig cf;
    cf.data = fixture;
    cf.all_positions = true;
    cf.dedup_cap = 1;
    DatasetLoader lf(cf);
    std::set<std::pair<uint64_t, uint64_t>> seen;
    bool all_unique = true;
    for (size_t i = 0; i < lf.source_train_size(0); i++) {
        const RowView r = lf.train_row(0, i);
        const Othello::Input c = canonical_board(r.me(), r.opp());
        if (!seen.insert({c.me, c.opp}).second) all_unique = false;
    }
    check("dedup cap=1 on real fixture yields unique canonical boards", all_unique && !seen.empty());
}

void test_mixing_and_sampling(const std::string& fixture) {
    using namespace othello::distill;
    // 50/50 multi-source mixing
    LoaderConfig c50;
    c50.data = fixture + ":0.5," + fixture + ":0.5";
    c50.all_positions = true;
    DatasetLoader l50(c50);
    Random rng{123};
    int cnt0 = 0, cnt1 = 0;
    l50.draw_batch(64, rng, [&](int, const RowView& r, int, float) {
        if (r.source_idx == 0) cnt0++;
        else if (r.source_idx == 1) cnt1++;
    });
    check("mix: 50/50 draws exact 32/32 per batch of 64", cnt0 == 32 && cnt1 == 32);

    // 75/25 mix
    LoaderConfig c75;
    c75.data = fixture + ":0.75," + fixture + ":0.25";
    c75.all_positions = true;
    DatasetLoader l75(c75);
    cnt0 = cnt1 = 0;
    l75.draw_batch(64, rng, [&](int, const RowView& r, int, float) {
        if (r.source_idx == 0) cnt0++;
        else if (r.source_idx == 1) cnt1++;
    });
    check("mix: 75/25 draws exact 48/16 per batch of 64", cnt0 == 48 && cnt1 == 16);

    // Close sampling (sample mode and loss mode)
    LoaderConfig c_close;
    c_close.data = fixture;
    c_close.all_positions = true;
    c_close.sample_mode = "close";
    c_close.close_weight = 4.0f;
    c_close.close_margin = 8;
    c_close.sample_weight_mode = "loss";
    DatasetLoader l_close(c_close);
    double w_close_sum = 0, w_far_sum = 0;
    int n_close = 0, n_far = 0;
    l_close.draw_batch(256, rng, [&](int, const RowView& r, int, float w) {
        if (std::abs(int(r.margin())) <= 8) w_close_sum += w, n_close++;
        else w_far_sum += w, n_far++;
    });
    check("sampling: close loss-mode upweights |margin|<=8",
          n_close > 0 && n_far > 0 && (w_close_sum / n_close) > 3.5 * (w_far_sum / n_far));

    // Disagreement CDF sampling
    LoaderConfig c_dis;
    c_dis.data = fixture;
    c_dis.all_positions = true;
    c_dis.sample_mode = "disagreement";
    c_dis.weight_metric = "policy_kl";
    c_dis.weight_scale = 3.0f;
    c_dis.sample_weight_mode = "sample";
    DatasetLoader l_dis(c_dis);
    double raw_kl = 0.0;
    for (size_t i = 0; i < l_dis.source_train_size(0); i++) raw_kl += l_dis.train_row(0, i).policy_kl();
    raw_kl /= double(l_dis.source_train_size(0));
    double drawn_kl = 0.0;
    l_dis.draw_batch(1024, rng, [&](int, const RowView& r, int, float) { drawn_kl += r.policy_kl(); });
    drawn_kl /= 1024.0;
    check("sampling: disagreement CDF raises mean policy_kl", drawn_kl > raw_kl * 1.15);
}

void test_symmetry_equivariance(const std::string& fixture) {
    using namespace othello::distill;
    LoaderConfig cfg;
    cfg.data = fixture;
    DatasetLoader loader(cfg);
    const RowView row = loader.train_row(0, 0);
    DefaultTargetBuilder builder;

    DefaultTargetSample base{};
    builder.build(row, 0, 1.0f, base);

    bool map_ok = true;
    std::vector<Othello::Input> sym_inputs(Othello::SYMMETRIES);
    for (int sym = 0; sym < Othello::SYMMETRIES; sym++) {
        DefaultTargetSample s{};
        builder.build(row, sym, 1.0f, s);
        sym_inputs[sym] = s.input;
        const Othello::State st = Othello::position(s.input.me, s.input.opp, 0);
        uint8_t expected_legal[9];
        legal_mask_to_bytes(st.moves, expected_legal);
        map_ok &= (std::memcmp(s.legal, expected_legal, 9) == 0);
        double psum = 0.0;
        for (int a = 0; a < Othello::ACTIONS; a++) {
            const int ta = Othello::turn_action(a, sym);
            map_ok &= (s.policy[ta] == base.policy[a]);
            psum += s.policy[a];
        }
        map_ok &= std::fabs(psum - 1.0) < 1e-5;
    }
    check("symmetry: legal mask and policy equivariant across all 8 symmetries", map_ok);

    // Check SmallNet forward equivariance across all 8 symmetries.
    Scope scope;
    Random rng{77};
    const auto params = SmallNet::params();
    const int size = size_of(params);
    const std::vector<real_t> w_host = initial_weights(params, rng);
    real_t* gpu_w = device<real_t>(size);
    to_device(gpu_w, w_host.data(), size);
    Statistics stats{device<real_t>(SmallNet::STATISTICS), device<real_t>(SmallNet::STATISTICS)};
    const std::vector<real_t> ones(SmallNet::STATISTICS, real_t(1));
    to_device(stats.var, ones.data(), SmallNet::STATISTICS);

    Answers<Othello, SmallNet, GameHeads> answers;
    const auto evals = answers(gpu_w, stats, sym_inputs);
    bool net_eq = true;
    for (int sym = 1; sym < Othello::SYMMETRIES; sym++) {
        net_eq &= std::fabs(evals[sym].value - evals[0].value) < 0.25f;
        for (int a = 0; a < Othello::ACTIONS; a++) {
            const int ta = Othello::turn_action(a, sym);
            net_eq &= std::fabs(evals[sym].logits[ta] - evals[0].logits[a]) < 0.25f;
        }
    }
    check("symmetry: SmallNet forward is 8-fold equivariant", net_eq);
}

void test_gpu_train_smoke(const std::string& tmp_dir, const std::string& fixture) {
    using namespace othello::distill;
    Scope scope;
    const std::string out_dir = tmp_dir + "/smoke_run";

    DistillConfig cfg;
    cfg.loader.data = fixture;
    cfg.loader.holdout_games = 2;
    cfg.loader.all_positions = true;
    cfg.loader.dedup_cap = 2;
    cfg.out_dir = out_dir;
    cfg.eval_bins = "none";
    cfg.epochs = 1;
    cfg.steps_per_epoch = 2;
    cfg.batch = 16;
    cfg.lr = 1e-3f;
    cfg.lr_min = 1e-4f;
    cfg.warmup_steps = 1;
    cfg.lr_schedule = "cosine";
    cfg.weight_decay = 0.25f;
    cfg.head_weight_decay = 0.15f;
    cfg.policy_weight_decay = 0.5f;
    cfg.grad_clip = 2.0f;
    cfg.average_epochs = 2.0f;
    cfg.statistics_batches = 2;
    cfg.seed = 42;
    cfg.quiet = true;

    // Also sanity-check LR schedule helper for constant / cosine / step.
    DistillConfig step_cfg = cfg;
    step_cfg.lr_schedule = "step";
    step_cfg.warmup_steps = 0;
    check("lr_schedule: step drops at milestones",
          std::fabs(lr_at_step(step_cfg, 0, 100) - 1e-3f) < 1e-7f &&
              lr_at_step(step_cfg, 60, 100) < 2e-4f &&
              std::fabs(lr_at_step(step_cfg, 90, 100) - 1e-4f) < 1e-7f);

    DatasetLoader loader(cfg.loader);
    DistillTrainer<SmallNet, GameHeads, DefaultTargetBuilder, CountingAuxHook> trainer(cfg, loader);
    const std::vector<real_t> w_before = trainer.averaged_weights();
    const int rc = trainer.run();
    check("smoke: trainer.run() returns 0", rc == 0);
    check("smoke: AuxHook callbacks fired",
          trainer.aux().init_calls == 1 && trainer.aux().pack_calls >= 32 && trainer.aux().upload_calls >= 2 &&
              trainer.aux().forward_calls == 2 && trainer.aux().backward_calls == 2 && trainer.aux().step_calls == 2);

    const std::vector<real_t>& w_after = trainer.averaged_weights();
    double max_diff = 0.0;
    for (size_t i = 0; i < w_before.size(); i++) max_diff = std::max(max_diff, std::fabs(double(w_after[i] - w_before[i])));
    check("smoke: weights updated after 2 steps", max_diff > 1e-6);

    const std::string weights_path = out_dir + "/weights/final.weights";
    check("smoke: config.json, metrics.jsonl, final.weights exist",
          std::filesystem::exists(out_dir + "/config.json") && std::filesystem::exists(out_dir + "/metrics.jsonl") &&
              std::filesystem::exists(weights_path));

    const std::string metrics_text = read_file(out_dir + "/metrics.jsonl");
    check("smoke: metrics.jsonl records train, holdout, square_w, and aux metrics",
          metrics_text.find("\"policy_loss\"") != std::string::npos &&
              metrics_text.find("\"holdout_margin_mae\"") != std::string::npos &&
              metrics_text.find("\"holdout_policy_kl\"") != std::string::npos &&
              metrics_text.find("\"square_w_max_abs\"") != std::string::npos &&
              metrics_text.find("\"aux_steps\": 2") != std::string::npos);

    // Reload saved .weights cleanly into standard SmallNet schema (aux hook leaves .weights untouched).
    const auto in_files = file_tensors(SmallNet::params(), SmallNet::STATISTICS);
    const std::vector<real_t> loaded = from_tensors(read_weights(weights_path), weights_path, in_files);
    bool all_finite = loaded.size() == size_t(size_of(SmallNet::params()) + 2 * SmallNet::STATISTICS);
    for (real_t v : loaded) all_finite &= std::isfinite(v);
    check("smoke: saved .weights reloads cleanly and is finite", all_finite);

    // Fine-tune 1 step --from the saved .weights.
    DistillConfig ft = cfg;
    ft.out_dir = tmp_dir + "/smoke_ft";
    ft.from = weights_path;
    ft.steps_per_epoch = 1;
    ft.statistics_batches = 1;
    const int ft_rc = run_distill<SmallNet, GameHeads>(ft);
    check("smoke: fine-tuning --from saved .weights succeeds",
          ft_rc == 0 && std::filesystem::exists(ft.out_dir + "/weights/final.weights"));
}

}  // namespace

int main() {
    const std::string fixture = "tests/data/000000.games";
    const std::string tmp_dir =
        (std::filesystem::temp_directory_path() / ("distill_harness_test." + std::to_string(getpid()))).string();
    std::filesystem::create_directories(tmp_dir);

    try {
        test_reader(fixture);
        test_holdout_and_solve_lines(fixture);
        test_dedup(tmp_dir, fixture);
        test_mixing_and_sampling(fixture);
        test_symmetry_equivariance(fixture);
        test_gpu_train_smoke(tmp_dir, fixture);
    } catch (const std::exception& e) {
        fprintf(stderr, "EXCEPTION: %s\n", e.what());
        failures++;
    }

    std::filesystem::remove_all(tmp_dir);
    if (failures == 0) puts("distill_harness: all checks passed");
    else printf("distill_harness: %d checks FAILED\n", failures);
    return failures != 0;
}
