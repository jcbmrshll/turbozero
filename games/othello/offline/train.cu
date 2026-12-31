// Offline self-play data generation, dataset inspection, fast fine-tuning, and visits-curve evaluation
// for Othello's 4x64 ray network:
//   ./build.sh othello/offline
//   build/offline generate --weights ... --out ... --games 200000 ...
//   build/offline train --dataset ... --weights ... --dir ... ...
//   build/offline stats <dataset.bin>
//   build/offline curve <positions> <moves> <weights> [visits] [prior_temperature]
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

#include "../visits_curve.cuh"
#include "generate.cuh"
#include "trainer.cuh"

using Net4x64 = RayNetwork<othello::Rays<4, 64, true, true>>;

namespace {
int cmd_stats(const std::string& path) {
    using namespace othello::offline;
    const Dataset ds = read_dataset(path);
    const auto& h = ds.header;
    printf("dataset: %s\n", path.c_str());
    printf("  games=%llu moves=%llu (%.2f/game) visits=%d/%d snap=%d full_share=%.3f noisy_share=%.3f noise=%.2f/%.2f seed=%d\n",
           (unsigned long long)h.games, (unsigned long long)h.moves, double(h.moves) / std::max<uint64_t>(1, h.games),
           h.full_visits, h.fast_visits, h.snapshot_visits, h.full_share, h.noisy_share, h.full_noise, h.fast_noise, h.seed);
    uint64_t n_full = 0, n_noisy = 0, n_proven = 0, n_after = 0;
    double q_err = 0, raw_err = 0, q_err_full = 0, raw_err_full = 0, q_err_noisy = 0;
    double shift_sum = 0, loss_sum = 0, kl_sum = 0, fshift_sum = 0, floss_sum = 0, fkl_sum = 0;
    double top_chg = 0, ftop_chg = 0;
    for (const MoveRecord& r : ds.moves) {
        const double qe = std::fabs(double(r.search_value) - double(r.outcome_margin));
        const double re = std::fabs(double(r.raw_value) - double(r.outcome_margin));
        q_err += qe, raw_err += re;
        shift_sum += r.search_shift, loss_sum += r.search_loss, kl_sum += r.policy_kl;
        fshift_sum += r.fast_shift, floss_sum += r.fast_loss, fkl_sum += r.fast_kl;
        top_chg += (r.search_top_action != r.raw_top_action);
        ftop_chg += (r.fast_top_action != r.raw_top_action);
        if (r.flags & FLAG_FULL) n_full++, q_err_full += qe, raw_err_full += re;
        if (r.flags & FLAG_NOISY) n_noisy++, q_err_noisy += qe;
        if (r.flags & FLAG_PROVEN) n_proven++;
        if (r.flags & FLAG_AFTER_SOLVE) n_after++;
    }
    const double inv = 1.0 / std::max<size_t>(1, ds.moves.size());
    printf("  full=%llu (%.1f%%) noisy=%llu (%.1f%%) proven=%llu (%.1f%%) after_solve=%llu (%.1f%%)\n",
           (unsigned long long)n_full, 100.0 * n_full * inv, (unsigned long long)n_noisy, 100.0 * n_noisy * inv,
           (unsigned long long)n_proven, 100.0 * n_proven * inv, (unsigned long long)n_after, 100.0 * n_after * inv);
    printf("  all:   |Q-z|=%.4f |V_raw-z|=%.4f shift=%.4f loss=%.4f kl=%.4f top_chg=%.4f\n", q_err * inv, raw_err * inv,
           shift_sum * inv, loss_sum * inv, kl_sum * inv, top_chg * inv);
    printf("  snap:  fshift=%.4f floss=%.4f fkl=%.4f ftop_chg=%.4f\n", fshift_sum * inv, floss_sum * inv, fkl_sum * inv,
           ftop_chg * inv);
    if (n_full) printf("  full:  |Q-z|=%.4f |V_raw-z|=%.4f\n", q_err_full / n_full, raw_err_full / n_full);
    if (n_noisy) printf("  noisy: |Q-z|=%.4f\n", q_err_noisy / n_noisy);
    return 0;
}
}  // namespace

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    // Run 1783's tuned RTX 5080 sizes for rays4x64
    Net4x64::tile = 1024;
    Net4x64::back_boards = 4;
    if (argc < 2) {
        fprintf(stderr, "usage: %s <generate|train|stats|curve> [options]\n", argv[0]);
        return 2;
    }
    const std::string cmd = argv[1];
    try {
        if (cmd == "curve") return othello::visits_curve<Net4x64, GameHeads, OthelloEndgame>(argc - 1, argv + 1, {});
        if (cmd == "stats") {
            if (argc < 3) throw std::runtime_error("stats requires <dataset.bin>");
            return cmd_stats(argv[2]);
        }
        if (cmd == "generate") {
            othello::offline::GenerateConfig cfg;
            for (int i = 2; i < argc; i += 2) {
                if (i + 1 >= argc) throw std::runtime_error("missing value for " + std::string(argv[i]));
                const std::string k = argv[i], v = argv[i + 1];
                if (k == "--weights") cfg.weights_path = v;
                else if (k == "--out") cfg.out_path = v;
                else if (k == "--games") cfg.games = std::stoi(v);
                else if (k == "--parallel") cfg.parallel = std::stoi(v);
                else if (k == "--play-batch") cfg.play_batch = std::stoi(v);
                else if (k == "--full-visits") cfg.full_visits = std::stoi(v);
                else if (k == "--fast-visits") cfg.fast_visits = std::stoi(v);
                else if (k == "--snapshot-visits") cfg.snapshot_visits = std::stoi(v);
                else if (k == "--full-share") cfg.full_share = std::stof(v);
                else if (k == "--noisy-share") cfg.noisy_share = std::stof(v);
                else if (k == "--full-noise") cfg.full_noise = std::stof(v);
                else if (k == "--fast-noise") cfg.fast_noise = std::stof(v);
                else if (k == "--seed") cfg.seed = std::stoi(v);
                else throw std::runtime_error("unknown option: " + k);
            }
            if (cfg.weights_path.empty() || cfg.out_path.empty())
                throw std::runtime_error("generate requires --weights and --out");
            othello::offline::generate_dataset<Net4x64>(cfg);
            return 0;
        }
        if (cmd == "train") {
            othello::offline::TrainConfig cfg;
            for (int i = 2; i < argc; i += 2) {
                if (i + 1 >= argc) throw std::runtime_error("missing value for " + std::string(argv[i]));
                const std::string k = argv[i], v = argv[i + 1];
                if (k == "--dataset") cfg.dataset_path = v;
                else if (k == "--weights") cfg.weights_path = v;
                else if (k == "--dir") cfg.out_dir = v;
                else if (k == "--val-games") cfg.val_games = std::stoi(v);
                else if (k == "--pool") cfg.pool = v;
                else if (k == "--select-base") cfg.select_base = std::stof(v);
                else if (k == "--select-top") cfg.select_top = std::stof(v);
                else if (k == "--select-metric") cfg.select_metric = v;
                else if (k == "--select-before-solve") cfg.select_before_solve = std::stoi(v) != 0;
                else if (k == "--picked-policy-weight") cfg.picked_policy_weight = std::stof(v);
                else if (k == "--picked-margin-weight") cfg.picked_margin_weight = std::stof(v);
                else if (k == "--weight-metric") cfg.weight_metric = v;
                else if (k == "--weight-scale") cfg.weight_scale = std::stof(v);
                else if (k == "--weight-power") cfg.weight_power = std::stof(v);
                else if (k == "--weight-cap") cfg.weight_cap = std::stof(v);
                else if (k == "--q-mode") cfg.q_mode = v;
                else if (k == "--share-mode") cfg.share_mode = v;
                else if (k == "--mix-mode") cfg.mix_mode = v;
                else if (k == "--epochs") cfg.epochs = std::stoi(v);
                else if (k == "--steps-per-epoch") cfg.steps_per_epoch = std::stoi(v);
                else if (k == "--batch") cfg.batch = std::stoi(v);
                else if (k == "--lr") cfg.lr = std::stof(v);
                else if (k == "--lr-min") cfg.lr_min = std::stof(v);
                else if (k == "--warmup-steps") cfg.warmup_steps = std::stoi(v);
                else if (k == "--lr-schedule") cfg.lr_schedule = v;
                else if (k == "--weight-decay") cfg.weight_decay = std::stof(v);
                else if (k == "--head-weight-decay") cfg.head_weight_decay = std::stof(v);
                else if (k == "--policy-weight") cfg.policy_weight = std::stof(v);
                else if (k == "--margin-weight") cfg.margin_weight = std::stof(v);
                else if (k == "--average-epochs") cfg.average_epochs = std::stof(v);
                else if (k == "--statistics-batches") cfg.statistics_batches = std::stoi(v);
                else if (k == "--seed") cfg.seed = std::stoi(v);
                else if (k == "--eval-every") cfg.eval_every = std::stoi(v);
                else throw std::runtime_error("unknown option: " + k);
            }
            if (cfg.dataset_path.empty() || cfg.weights_path.empty() || cfg.out_dir.empty())
                throw std::runtime_error("train requires --dataset, --weights, and --dir");
            return othello::offline::train_offline<Net4x64>(cfg);
        }
        throw std::runtime_error("unknown command: " + cmd);
    } catch (const std::exception& e) {
        fprintf(stderr, "offline: %s\n", e.what());
        return 1;
    }
}
