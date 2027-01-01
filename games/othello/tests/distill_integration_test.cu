// precision: float64 bf16
// End-to-end integration tests wiring Track 1 (VariantRayNetwork), Track 2 (AuxHeadBank via
// set_aux_grads), Track 3 (Track3TargetBuilder / distill_targets.cuh), and Track 4 (DistillTrainer):
//   1. Float64 finite-difference gradient checks (< 1e-6) verifying AuxHeadBank gradients injected
//      via set_aux_grads flow all the way back into trunk, stem, and pattern weights of BOTH
//      RayNetwork<Rays<1, 32, true, true>> and VariantRayNetwork (combined with Track 3 HL_GAUSS).
//   2. BF16 end-to-end 2-step smoke train on tests/data/000000.games combining Track 1 variant +
//      Track 2 (all 6 aux heads enabled) + Track 3 (KATAGO_PRUNED + PHASE_DECAY + HL_GAUSS +
//      GAUSSIAN close loss), verifying finite losses, per-head aux metrics, aux params excluded
//      from saved `.weights`, clean `.weights` reload, and early-visits COMPLETED_Q fine-tune.
#include <unistd.h>

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

#include "../../../core/checks.cuh"
#include "../12x128/arch_variants.cuh"
#include "../12x128/margin.cuh"
#include "../distill/trainer.cuh"

using SmallRayNet = RayNetwork<othello::Rays<1, 32, true, true>>;
using SmallVarNet = VariantRayNetwork<othello::ArchSpec<1, 24, 3, 2, 2, false, true, true, 4, 6>>;

namespace {

using namespace othello::distill;

#if defined(PRECISION_FLOAT64)

__global__ void k_t3_losses_and_sum(const Track3Sample* samples, int count, MarginLossConfig mcfg,
                                    const real_t* pol_out, const real_t* mar_out, real_t pw, real_t mw,
                                    real_t* pol_grad, real_t* mar_grad, double* main_loss_out) {
    // Single-block reduction (count <= 64) for exact deterministic float64 total loss
    __shared__ double acc[64];
    const int n = threadIdx.x;
    double l = 0.0;
    if (n < count) {
        const Track3Sample& s = samples[n];
        real_t* pg = pol_grad ? pol_grad + size_t(n) * Othello::ACTIONS : nullptr;
        real_t* mg = mar_grad ? mar_grad + size_t(n) * othello::MARGINS : nullptr;
        const real_t pl = Track3TargetBuilder::policy_loss(pol_out + size_t(n) * Othello::ACTIONS, s, mcfg, pg);
        const real_t vl = Track3TargetBuilder::value_loss(mar_out + size_t(n) * othello::MARGINS, s, mcfg, mg);
        if (pg) {
            for (int a = 0; a < Othello::ACTIONS; a++) pg[a] *= pw / real_t(count);
        }
        if (mg) {
            for (int k = 0; k < othello::MARGINS; k++) mg[k] *= mw / real_t(count);
        }
        l = (double(pw) * double(pl) + double(mw) * double(vl)) / double(count);
    }
    acc[n] = l;
    __syncthreads();
    if (n == 0) {
        double sum = 0.0;
        for (int i = 0; i < count; i++) sum += acc[i];
        *main_loss_out = sum;
    }
}

__global__ void k_sum_two(const double* a, const double* b, double* out) {
    if (threadIdx.x == 0) *out = (a ? *a : 0.0) + (b ? *b : 0.0);
}

// End-to-end float64 finite-difference gradient check through Network + Track 3 + AuxHeadBank
// (via set_aux_grads) across every non-frozen parameter tensor, including stem, patterns, and trunk.
template <class Net>
void check_e2e_aux_gradients(Report& report, const char* label, bool include_main_loss, uint64_t seed) {
    using namespace checks;
    constexpr int B = 4;
    constexpr int C = Net::AUX_CHANNELS;
    constexpr int P = Net::AUX_POOLED;
    Scope scope;
    Random rng{seed};

    const auto params = Net::params();
    const int size = size_of(params);
    const std::vector<real_t> start_w = wide_weights(params, rng);
    real_t* d_w = device<real_t>(size);
    real_t* d_start = device<real_t>(size);
    real_t* d_grads = device<real_t>(size);
    to_device(d_w, start_w.data(), size);
    to_device(d_start, start_w.data(), size);

    Statistics stats{device<real_t>(Net::STATISTICS), device<real_t>(Net::STATISTICS)};
    Net net(B, Mode::TRAIN);

    // Build B diverse Othello positions with Track 3 + all 6 Track 2 aux targets
    const auto base_samples = random_samples<Othello>(rng, B);
    std::vector<Othello::Input> h_inputs(B);
    std::vector<Track3Sample> h_t3(B);
    std::vector<AuxTargets> h_aux(B);

    AuxConfig acfg;
    acfg.w_soft_policy = 0.4f;
    acfg.soft_policy_temp = 4.0f;
    acfg.w_opp_reply = 0.35f;
    acfg.w_optimistic_policy = 0.3f;
    acfg.optimistic_scale = 8.0f;
    acfg.w_ownership = 0.45f;
    acfg.w_short_value = 0.5f;
    acfg.w_short_value_early = 0.25f;
    acfg.w_wdl = 0.4f;
    acfg.w_teacher_policy_kl = 0.35f;
    acfg.teacher_policy_temp = 2.0f;
    acfg.w_teacher_margin_kl = 0.35f;
    acfg.teacher_margin_temp = 2.5f;

    MarginLossConfig mcfg;
    mcfg.mode = MarginLossMode::HL_GAUSS;
    mcfg.hl_sigma = 2.0f;

    for (int b = 0; b < B; b++) {
        h_inputs[b] = base_samples[b].input;
        const Othello::State st = Othello::position(h_inputs[b].me, h_inputs[b].opp, 0);
        uint64_t legal = st.moves;
        if (legal == 0) legal = 0x5ULL;

        float visits[AUX_ACTIONS] = {};
        float tlogits[AUX_ACTIONS] = {};
        float tmargin[AUX_MARGINS] = {};
        double vsum = 0.0;
        for (int a = 0; a < 64; a++) {
            if ((legal >> a) & 1ULL) {
                visits[a] = float(1 + rng.below(60));
                vsum += visits[a];
                tlogits[a] = 2.0f * rng.uniform() - 1.0f;
            }
        }
        for (int k = 0; k < AUX_MARGINS; k++) tmargin[k] = 1.5f * rng.uniform() - 0.75f;

        h_t3[b].input = h_inputs[b];
        h_t3[b].target.legal = legal;
        for (int a = 0; a < Othello::ACTIONS; a++) h_t3[b].target.policy[a] = float(visits[a] / vsum);
        h_t3[b].target.margin_target = float(int(rng.below(33)) - 16) + 0.35f;
        h_t3[b].target.outcome_margin = float(int(rng.below(33)) - 16);
        h_t3[b].target.sample_weight = 0.8f + 0.4f * rng.uniform();
        h_t3[b].target.policy_weight = 1.0f;
        h_t3[b].target.margin_weight = 1.0f;

        uint64_t end_me = 0, end_opp = 0;
        for (int sq = 0; sq < 64; sq++) {
            const uint64_t r = rng.below(10);
            if (r < 4) end_me |= (1ULL << sq);
            else if (r < 8) end_opp |= (1ULL << sq);
        }
        const int8_t margin = int8_t(b % 2 == 0 ? 14 : -10);
        const float raw_v = float(margin) - 9.0f;  // positive surprise for optimistic head
        const float search_v = float(margin) + 2.5f;
        const float early_v = float(margin) - 1.5f;
        const uint8_t next_act = uint8_t(__builtin_ctzll(legal));
        if (b == 0) {
            visits[AUX_PASS] = 12.0f;
            tlogits[AUX_PASS] = 0.65f;
        }
        h_aux[b] = make_aux_target(legal, visits, next_act, true, legal, end_me, end_opp, margin, raw_v, search_v,
                                   early_v, tlogits, tmargin, acfg);
        if (b == 0) {
            // Allow pass alongside board squares on sample 0 so pass.b / pass.w receive non-zero teacher KL gradient
            h_aux[b].is_pass = true;
            h_aux[b].teacher_logits[AUX_PASS] = tlogits[AUX_PASS];
            double sv = 0.0, ss = 0.0;
            for (int a = 0; a < AUX_ACTIONS; a++) {
                if (h_aux[b].is_legal(a)) {
                    sv += visits[a];
                    ss += std::pow(double(visits[a]), 1.0 / double(acfg.soft_policy_temp));
                }
            }
            for (int a = 0; a < AUX_ACTIONS; a++) {
                h_aux[b].visits_policy[a] = h_aux[b].is_legal(a) ? float(visits[a] / sv) : 0.0f;
                h_aux[b].soft_policy[a] =
                    h_aux[b].is_legal(a) ? float(std::pow(double(visits[a]), 1.0 / double(acfg.soft_policy_temp)) / ss)
                                         : 0.0f;
            }
        }
    }

    Othello::Input* d_inputs = device<Othello::Input>(B);
    Track3Sample* d_t3 = device<Track3Sample>(B);
    AuxTargets* d_aux = device<AuxTargets>(B);
    to_device(d_inputs, h_inputs.data(), B);
    to_device(d_t3, h_t3.data(), B);
    to_device(d_aux, h_aux.data(), B);

    real_t* outputs[2] = {device<real_t>(B * Othello::ACTIONS), device<real_t>(B * othello::MARGINS)};
    real_t* out_grads[2] = {device<real_t>(B * Othello::ACTIONS), device<real_t>(B * othello::MARGINS)};
    real_t* d_gspatial = device<real_t>(size_t(B) * 64 * C);
    real_t* d_gpooled = device<real_t>(size_t(B) * P);
    double* d_main_loss = device<double>(1);

    AuxHeadBank<C, P> bank(B, acfg, seed + 17);
    net.set_aux_grads(d_gspatial, d_gpooled);

    auto zero_stats = [&] {
        CHECK_CUDA(cudaMemsetAsync(stats.mean, 0, Net::STATISTICS * sizeof(real_t), stream()));
        CHECK_CUDA(cudaMemsetAsync(stats.var, 0, Net::STATISTICS * sizeof(real_t), stream()));
    };

    // Analytical forward + backward
    zero_stats();
    CHECK_CUDA(cudaMemsetAsync(out_grads[0], 0, B * Othello::ACTIONS * sizeof(real_t), stream()));
    CHECK_CUDA(cudaMemsetAsync(out_grads[1], 0, B * othello::MARGINS * sizeof(real_t), stream()));
    CHECK_CUDA(cudaMemsetAsync(d_gspatial, 0, size_t(B) * 64 * C * sizeof(real_t), stream()));
    CHECK_CUDA(cudaMemsetAsync(d_gpooled, 0, size_t(B) * P * sizeof(real_t), stream()));

    net.forward(Mode::TRAIN, d_w, stats, d_inputs, B, outputs);
    if (include_main_loss) {
        LAUNCH(1, 64, k_t3_losses_and_sum, d_t3, B, mcfg, outputs[0], outputs[1], real_t(1.0), real_t(0.5),
               out_grads[0], out_grads[1], d_main_loss);
    }
    bank.forward_backward(B, net.aux_spatial_features(), net.aux_pooled_features(), outputs[0], outputs[1], d_aux,
                          d_gspatial, d_gpooled, out_grads[0], out_grads[1]);
    net.backward(d_w, d_inputs, B, out_grads, d_grads);

    const std::vector<real_t> got = to_host(d_grads, size);

    // Confirm non-zero gradient reached stem, trunk, and pattern weights even in pure-aux mode!
    auto tensor_norm = [&](const std::string& name) {
        double sq = 0.0;
        for (const Param& p : params) {
            if (p.name == name) {
                for (int i = 0; i < p.size(); i++) sq += double(got[p.offset + i]) * double(got[p.offset + i]);
            }
        }
        return std::sqrt(sq);
    };
    const bool stem_nonzero = tensor_norm("stem.w") > 1e-8 && tensor_norm("b0.rays.w") > 1e-8 &&
                              tensor_norm("patterns.edge8.table") > 1e-8;
    report(std::string(label) + ": aux grads reach stem/trunk/patterns", stem_nonzero ? 0.0 : 1.0, 0.0);

    // Finite-difference check across every critical path tensor (stem, patterns, trunk block,
    // final norm, policy/pool/value head convs, pass, and margin head) to stay well under 1s.
    auto want_tensor = [](const std::string& name) {
        return name == "stem.w" || name == "parity" || name == "orbits" || name == "patterns.edge8.table" ||
               name == "patterns.edge8.w" || name == "patterns.w" || name == "b0.gates.w" || name == "b0.rays.w" ||
               name == "b0.expand.w" || name == "b0.project.w" || name == "final.a" || name == "policy.w" ||
               name == "pool.w" || name == "value.w" || name == "square.w" || name == "pass.w" ||
               name == "hidden.w" || name == "margin.w";
    };
    std::vector<int> trained;
    for (size_t t = 0; t < params.size(); t++)
        if (!params[t].frozen && want_tensor(params[t].name)) trained.push_back(int(t));
    std::vector<Slopes> slopes(params.size());

    auto run_probes = [&](const std::vector<Probe>& probes) {
        Scope s;
        double* losses = device<double>(2 * probes.size() + 1);
        auto eval_at = [&](size_t slot) {
            zero_stats();
            net.forward(Mode::TRAIN, d_w, stats, d_inputs, B, outputs);
            if (include_main_loss) {
                LAUNCH(1, 64, k_t3_losses_and_sum, d_t3, B, mcfg, outputs[0], outputs[1], real_t(1.0), real_t(0.5),
                       nullptr, nullptr, d_main_loss);
            }
            bank.forward(B, net.aux_spatial_features(), net.aux_pooled_features(), outputs[0], outputs[1], d_aux);
            LAUNCH(1, 1, k_sum_two, include_main_loss ? d_main_loss : nullptr,
                   bank.device_losses() + detail::NUM_LOSS_SLOTS, losses + slot);
        };
        eval_at(0);
        for (size_t k = 0; k < probes.size(); k++) {
            const Param& p = params[probes[k].t];
            auto nudge = [&](double by) {
                LAUNCH(blocks_of(p.size(), 256), 256, k_nudge, d_start + p.offset, p.size(), probes[k], by,
                       d_w + p.offset);
            };
            nudge(NUDGE);
            eval_at(2 * k + 1);
            nudge(-NUDGE);
            eval_at(2 * k + 2);
            nudge(0.0);
        }
        const std::vector<double> vals = to_host(losses, 2 * probes.size() + 1);
        for (size_t k = 0; k < probes.size(); k++) {
            const Param& p = params[probes[k].t];
            const int n = p.size();
            double grad = 0.0, sq = 0.0;
            for (int i = 0; i < n; i++) sq += double(got[p.offset + i]) * double(got[p.offset + i]);
            if (probes[k].one >= 0) grad = double(got[p.offset + probes[k].one]);
            else for (int i = 0; i < n; i++) grad += probes[k].at(i, n) * double(got[p.offset + i]);
            slopes[probes[k].t].add(vals[2 * k + 1], vals[0], vals[2 * k + 2], grad, std::sqrt(sq / n));
        }
    };

    for (int round = 0; round < 4; round++) {
        std::vector<Probe> probes;
        for (int t : trained)
            if (slopes[t].nudges == slopes[t].corners) probes.push_back({t, -1, rng.next()});
        if (probes.empty()) break;
        run_probes(probes);
    }
    Tensors all;
    for (int t : trained) all.add(report, std::string(label) + " grad", params[t].name, slopes[t]);
    all.finish(report, std::string(label) + " grad");
}

#else

// BF16 end-to-end 2-step smoke train combining Track 1 + Track 2 (all 6 aux heads) + Track 3 + Track 4
void check_e2e_smoke(Report& report) {
    Scope scope;
    const std::string fixture = "tests/data/000000.games";
    const std::string tmp_dir =
        (std::filesystem::temp_directory_path() / ("distill_integration_test." + std::to_string(getpid()))).string();
    std::filesystem::create_directories(tmp_dir);

    try {
        DistillConfig cfg;
        cfg.arch = "small_var";
        cfg.loader.data = fixture;
        cfg.loader.holdout_games = 1;
        cfg.loader.all_positions = false;
        cfg.loader.dedup_cap = 2;
        cfg.out_dir = tmp_dir + "/run_all_tracks";
        cfg.eval_bins = "none";
        cfg.epochs = 1;
        cfg.steps_per_epoch = 2;
        cfg.batch = 8;
        cfg.lr = 1e-3f;
        cfg.lr_min = 1e-4f;
        cfg.warmup_steps = 1;
        cfg.statistics_batches = 1;
        cfg.seed = 7;
        cfg.quiet = true;

        // Track 3: KATAGO_PRUNED + PHASE_DECAY + HL_GAUSS + GAUSSIAN close-loss
        cfg.targets.policy.mode = PolicyTargetMode::KATAGO_PRUNED;
        cfg.targets.value.mode = ValueTargetMode::PHASE_DECAY;
        cfg.targets.value.alpha_max = 0.5f;
        cfg.targets.value.decay = PhaseDecaySchedule::LINEAR;
        cfg.targets.value.horizon = 30.0f;
        cfg.targets.margin.mode = MarginLossMode::HL_GAUSS;
        cfg.targets.margin.hl_sigma = 2.0f;
        cfg.targets.close_loss.mode = SampleWeightMode::CLOSE_FOCUS;
        cfg.targets.close_loss.shape = CloseFocusShape::GAUSSIAN;
        cfg.targets.close_loss.sigma = 10.0f;
        cfg.targets.close_loss.w_min = 0.25f;

        // Track 2: ALL 6 auxiliary heads enabled
        cfg.aux.w_soft_policy = 0.5f;
        cfg.aux.soft_policy_temp = 4.0f;
        cfg.aux.w_opp_reply = 0.25f;
        cfg.aux.w_optimistic_policy = 0.25f;
        cfg.aux.optimistic_scale = 8.0f;
        cfg.aux.w_ownership = 0.5f;
        cfg.aux.w_short_value = 0.5f;
        cfg.aux.w_short_value_early = 0.25f;
        cfg.aux.w_wdl = 0.5f;
        cfg.aux.w_teacher_policy_kl = 0.25f;
        cfg.aux.teacher_policy_temp = 2.0f;
        cfg.aux.w_teacher_margin_kl = 0.25f;
        cfg.aux.teacher_margin_temp = 2.0f;

        const int rc = run_distill<SmallVarNet, GameHeads>(cfg);
        report("smoke (Track 1+2+3+4): run_distill returns 0", rc == 0 ? 0.0 : 1.0, 0.0);

        const std::string metrics = read_file(cfg.out_dir + "/metrics.jsonl");
        const bool has_metrics =
            metrics.find("\"policy_loss\"") != std::string::npos &&
            metrics.find("\"margin_loss\"") != std::string::npos &&
            metrics.find("\"aux_total_loss\"") != std::string::npos &&
            metrics.find("\"aux_soft_policy_loss\"") != std::string::npos &&
            metrics.find("\"aux_opp_reply_loss\"") != std::string::npos &&
            metrics.find("\"aux_optimistic_policy_loss\"") != std::string::npos &&
            metrics.find("\"aux_ownership_loss\"") != std::string::npos &&
            metrics.find("\"aux_short_value_loss\"") != std::string::npos &&
            metrics.find("\"aux_short_value_early_loss\"") != std::string::npos &&
            metrics.find("\"aux_wdl_loss\"") != std::string::npos &&
            metrics.find("\"aux_teacher_policy_kl_loss\"") != std::string::npos &&
            metrics.find("\"aux_teacher_margin_kl_loss\"") != std::string::npos;
        report("smoke: all 6 aux head losses logged to metrics.jsonl", has_metrics ? 0.0 : 1.0, 0.0);

        // Verify saved .weights excludes aux params and reloads cleanly into SmallVarNet
        const std::string wpath = cfg.out_dir + "/weights/final.weights";
        const std::vector<Tensor> raw_tensors = read_weights(wpath);
        bool has_aux_tensor = false;
        for (const Tensor& t : raw_tensors) {
            if (t.name.rfind("aux.", 0) == 0) has_aux_tensor = true;
        }
        const auto in_files = file_tensors(SmallVarNet::params(), SmallVarNet::STATISTICS);
        const std::vector<real_t> loaded = from_tensors(raw_tensors, wpath, in_files);
        bool all_finite = loaded.size() == size_t(size_of(SmallVarNet::params()) + 2 * SmallVarNet::STATISTICS);
        for (real_t v : loaded) all_finite &= std::isfinite(double(v));
        report("smoke: aux weights excluded from .weights & reload finite",
               (!has_aux_tensor && all_finite) ? 0.0 : 1.0, 0.0);

        {  // the heads alone, on the network that was saved
            DistillConfig fit = cfg;
            fit.from = wpath, fit.out_dir = cfg.out_dir + "/fit", fit.freeze_trunk = true;
            fit.epochs = 2, fit.steps_per_epoch = 20, fit.lr = 1e-2f, fit.lr_min = 1e-3f, fit.warmup_steps = 0;
            report("frozen: run_distill returns 0", run_distill<SmallVarNet, GameHeads>(fit), 0.0);
            report("frozen: the network's file has other bytes",
                   read_file(fit.out_dir + "/weights/final.weights") != read_file(wpath), 0.0);
            std::istringstream rows(read_file(fit.out_dir + "/metrics.jsonl"));
            double losses[2] = {};
            std::string row;
            for (double& loss : losses)
                if (std::getline(rows, row)) loss = atof(&row[row.find("\"aux_total_loss\": ") + 18]);
            report("frozen: aux_total_loss of the second epoch, of the first's", losses[1] / losses[0], 0.95);
            // and the files of heads: of the steps of each head, the parameters and two averages of each
            const size_t params = AuxHeadBank<SmallVarNet::AUX_CHANNELS, SmallVarNet::AUX_POOLED>::params().size();
            for (const auto& [dir, steps] : {std::pair{cfg.out_dir, cfg.epochs * cfg.steps_per_epoch}, {fit.out_dir, 40}}) {
                const std::vector<Tensor> heads = read_weights(dir + "/weights/final.aux");
                report("aux file: tensors, off by", fabs(double(heads.size()) - (1 + 3 * params)), 0.0);
                report("aux file: another number of steps", heads[0].name != "aux.steps" || heads[0].values != std::vector<float>(6, steps), 0.0);
            }
        }

        // Verify Track 3 early_visits + COMPLETED_Q + HYBRID_CE_HUBER target builder on 000000.games
        {
            LoaderConfig lcfg = cfg.loader;
            lcfg.holdout_games = 0;
            lcfg.extra_columns = {"early_visits", "early_q", "early_search_value", "q", "logit", "raw_value", "search_value"};
            DatasetLoader loader(lcfg);
            Track3Config t3;
            t3.policy.mode = PolicyTargetMode::COMPLETED_Q;
            t3.use_early_visits = true;
            t3.value.mode = ValueTargetMode::FIXED_MIX;
            t3.value.alpha = 0.4f;
            t3.margin.mode = MarginLossMode::HYBRID_CE_HUBER;
            Track3TargetBuilder tb(t3);
            Track3Sample s{};
            tb.build(loader.train_row(0, 0), 3, 1.0f, s);
            double psum = 0.0;
            for (int a = 0; a < Othello::ACTIONS; a++) psum += s.target.policy[a];
            const bool t3_ok = std::fabs(psum - 1.0) < 1e-5 && std::isfinite(s.target.margin_target);
            report("smoke: early_visits COMPLETED_Q + FIXED_MIX target valid", t3_ok ? 0.0 : 1.0, 0.0);
        }

        // Verify saved .weights can initialize a fresh SmallVarNet in Mode::PLAY and produce finite outputs
        {
            SmallVarNet play_net(4, Mode::PLAY);
            const size_t w_sz = size_of(SmallVarNet::params());
            real_t* d_w = device<real_t>(w_sz);
            Statistics d_st{device<real_t>(SmallVarNet::STATISTICS), device<real_t>(SmallVarNet::STATISTICS)};
            to_device(d_w, loaded.data(), w_sz);
            to_device(d_st.mean, loaded.data() + w_sz, SmallVarNet::STATISTICS);
            to_device(d_st.var, loaded.data() + w_sz + SmallVarNet::STATISTICS, SmallVarNet::STATISTICS);
            prepare(play_net, d_w);
            Random play_rng{99};
            const Othello::Input x0 = Othello::input(Othello::start(play_rng));
            Othello::Input* d_in = device<Othello::Input>(1);
            to_device(d_in, &x0, 1);
            real_t* out[2] = {device<real_t>(Othello::ACTIONS), device<real_t>(othello::MARGINS)};
            play_net.forward(Mode::PLAY, d_w, d_st, d_in, 1, out);
            const auto pol = to_host(out[0], Othello::ACTIONS);
            const auto mar = to_host(out[1], othello::MARGINS);
            bool ok = true;
            for (real_t v : pol) ok &= std::isfinite(double(v));
            for (real_t v : mar) ok &= std::isfinite(double(v));
            report("smoke: reloaded .weights runs Mode::PLAY cleanly", ok ? 0.0 : 1.0, 0.0);
        }
    } catch (const std::exception& e) {
        fprintf(stderr, "EXCEPTION in smoke: %s\n", e.what());
        report("smoke: unexpected exception", 1.0, 0.0);
    }

    std::filesystem::remove_all(tmp_dir);
}

#endif

}  // namespace

int main() {
    Report report;
#if defined(PRECISION_FLOAT64)
    check_e2e_aux_gradients<SmallRayNet>(report, "RayNetwork pure-aux", /*include_main_loss=*/false, 101);
    check_e2e_aux_gradients<SmallVarNet>(report, "VariantRayNetwork main+aux", /*include_main_loss=*/true, 202);
#else
    check_e2e_smoke(report);
#endif
    if (report.failures.empty()) puts("distill_integration: all checks passed");
    else printf("distill_integration: %zu checks FAILED\n", report.failures.size());
    return !report.failures.empty();
}
