// Offline distillation CLI for Othello 12x128 RayNetwork directly from `.games` dataset shards:
//   ./build.sh othello/distill               -> build/distill
//   ./build.sh othello/distill/train.cu      -> build/train
//
// Usage:
//   build/distill --data dirA:0.5,dirB:0.5 --dir runs/exp1 [options]
//   build/distill curve <positions.bin> <moves.out> <weights> [visits] [prior_temperature]
#include <cstdio>
#include <stdexcept>
#include <string>

#include "../12x128/12x128.cuh"
#include "../endgame.h"
#include "../visits_curve.cuh"
#include "trainer.cuh"

namespace {

void print_usage(const char* prog) {
    printf(
        "usage:\n"
        "  %s --data SPEC --dir OUT_DIR [options]\n"
        "  %s curve <positions.bin> <moves.out> <weights> [visits] [prior_temperature]\n\n"
        "Data & Track 4 options:\n"
        "  --data SPEC                  dirA:0.5,dirB:0.5 or single dir/.games file (required)\n"
        "  --dir DIR                    output directory for config.json, metrics.jsonl, weights/ (required)\n"
        "  --from PATH                  optional initial .weights for fine-tuning (default: from scratch)\n"
        "  --max-shards N               cap shards per source (0 = all)\n"
        "  --holdout-games N            trailing games per source held out (0 = none)\n"
        "  --holdout-shards N           trailing shards per source held out (overrides --holdout-games)\n"
        "  --max-holdout N              cap holdout positions evaluated (default: 16384; 0 = unlimited)\n"
        "  --all-positions 0|1          0 = deep FULL moves only, 1 = all moves (default: 0)\n"
        "  --include-solve-lines 0|1    include replayed exact solve_line positions (default: 0)\n"
        "  --dedup-cap N                0 = off, N >= 1 = keep at most N per canonical 8-fold board (default: 0)\n"
        "  --sample-mode MODE           uniform | disagreement | close | combined (default: uniform)\n"
        "  --weight-metric NAME         search_loss | search_shift | policy_kl | early_* (default: none)\n"
        "  --weight-scale F             disagreement weight scale (default: 0)\n"
        "  --weight-power F             disagreement exponent (default: 1)\n"
        "  --weight-cap F               disagreement weight cap (default: 10)\n"
        "  --close-weight F             upweight multiplier for |margin| <= --close-margin (default: 1)\n"
        "  --close-margin N             disc threshold for close positions (default: 8)\n"
        "  --sample-weight-mode MODE    sample (CDF draw) | loss (loss multiplier) (default: sample)\n"
        "  --augment-symmetry 0|1       random 8-fold dihedral augmentation (default: 1)\n\n"
        "Optimizer, schedule & eval options:\n"
        "  --epochs N                   training epochs (default: 40)\n"
        "  --steps-per-epoch N          steps per epoch (0 = auto ~1 pass/epoch)\n"
        "  --batch N                    batch size (default: 4096)\n"
        "  --lr F                       peak learning rate (default: 5e-4)\n"
        "  --lr-min F                   minimum learning rate (default: 5e-5)\n"
        "  --warmup-steps N             linear warmup steps (default: 128)\n"
        "  --lr-schedule MODE           constant | cosine | step (default: cosine)\n"
        "  --lr-step-gamma F            LR multiplier per step milestone (default: 0.1)\n"
        "  --lr-step-at FRACS           comma-separated step fractions in (0,1) (default: 0.5,0.75)\n"
        "  --weight-decay F             AdamW trunk weight decay (default: 0.25)\n"
        "  --head-weight-decay F        AdamW head weight decay (default: 0.15)\n"
        "  --policy-weight-decay F      optional AdamW decay for square.w/pool_linear.w/pass.w (-1 = head WD)\n"
        "  --grad-clip F                global L2 gradient norm clip (0 = off)\n"
        "  --policy-weight F            policy loss weight (default: 1.0)\n"
        "  --margin-weight F            margin loss weight (default: 0.5)\n"
        "  --average-epochs F           EMA checkpoint averaging window (default: 8; <=1 = off)\n"
        "  --statistics-batches N       BN stat recompute batches (default: 64)\n"
        "  --eval-bins PATHS            comma-separated [name=]path.bin sets, or 'none'\n"
        "  --eval-every N               evaluate every N epochs (default: 1)\n"
        "  --save-every N               save periodic epoch checkpoints every N epochs (default: 0)\n"
        "  --tile N                     RayNetwork tile size (default: 512)\n"
        "  --back-boards N              RayNetwork backward scan boards (default: 4)\n"
        "  --seed N                     RNG seed (default: 1)\n",
        prog, prog);
}

}  // namespace

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    if (argc < 2) {
        print_usage(argv[0]);
        return 2;
    }
    const std::string first = argv[1];
    if (first == "-h" || first == "--help") {
        print_usage(argv[0]);
        return 0;
    }
    if (first == "curve") {
        return othello::visits_curve<GameNetwork, GameHeads, OthelloEndgame>(argc - 1, argv + 1, {});
    }

    othello::distill::DistillConfig cfg;
    try {
        for (int i = 1; i < argc; i += 2) {
            const std::string k = argv[i];
            if (k == "-h" || k == "--help") {
                print_usage(argv[0]);
                return 0;
            }
            if (i + 1 >= argc) throw std::runtime_error("missing value for " + k);
            const std::string v = argv[i + 1];

            if (k == "--data") cfg.loader.data = v;
            else if (k == "--dir") cfg.out_dir = v;
            else if (k == "--from") cfg.from = v;
            else if (k == "--max-shards") cfg.loader.max_shards = std::stoi(v);
            else if (k == "--holdout-games") cfg.loader.holdout_games = std::stoi(v);
            else if (k == "--holdout-shards") cfg.loader.holdout_shards = std::stoi(v);
            else if (k == "--max-holdout") cfg.loader.max_holdout = std::stoi(v);
            else if (k == "--all-positions") cfg.loader.all_positions = std::stoi(v) != 0;
            else if (k == "--include-solve-lines") cfg.loader.include_solve_lines = std::stoi(v) != 0;
            else if (k == "--dedup-cap") cfg.loader.dedup_cap = std::stoi(v);
            else if (k == "--sample-mode") cfg.loader.sample_mode = v;
            else if (k == "--weight-metric") cfg.loader.weight_metric = v;
            else if (k == "--weight-scale") cfg.loader.weight_scale = std::stof(v);
            else if (k == "--weight-power") cfg.loader.weight_power = std::stof(v);
            else if (k == "--weight-cap") cfg.loader.weight_cap = std::stof(v);
            else if (k == "--close-weight") cfg.loader.close_weight = std::stof(v);
            else if (k == "--close-margin") cfg.loader.close_margin = std::stoi(v);
            else if (k == "--sample-weight-mode") cfg.loader.sample_weight_mode = v;
            else if (k == "--augment-symmetry") cfg.loader.augment_symmetry = std::stoi(v) != 0;
            else if (k == "--epochs") cfg.epochs = std::stoi(v);
            else if (k == "--steps-per-epoch") cfg.steps_per_epoch = std::stoi(v);
            else if (k == "--batch") cfg.batch = std::stoi(v);
            else if (k == "--lr") cfg.lr = std::stof(v);
            else if (k == "--lr-min") cfg.lr_min = std::stof(v);
            else if (k == "--warmup-steps") cfg.warmup_steps = std::stoi(v);
            else if (k == "--lr-schedule") cfg.lr_schedule = v;
            else if (k == "--lr-step-gamma") cfg.lr_step_gamma = std::stof(v);
            else if (k == "--lr-step-at") cfg.lr_step_at = v;
            else if (k == "--weight-decay") cfg.weight_decay = std::stof(v);
            else if (k == "--head-weight-decay") cfg.head_weight_decay = std::stof(v);
            else if (k == "--policy-weight-decay") cfg.policy_weight_decay = std::stof(v);
            else if (k == "--grad-clip") cfg.grad_clip = std::stof(v);
            else if (k == "--policy-weight") cfg.policy_weight = std::stof(v);
            else if (k == "--margin-weight") cfg.margin_weight = std::stof(v);
            else if (k == "--average-epochs") cfg.average_epochs = std::stof(v);
            else if (k == "--statistics-batches") cfg.statistics_batches = std::stoi(v);
            else if (k == "--eval-bins") cfg.eval_bins = v;
            else if (k == "--eval-every") cfg.eval_every = std::stoi(v);
            else if (k == "--save-every") cfg.save_every = std::stoi(v);
            else if (k == "--tile") GameNetwork::tile = std::stoi(v);
            else if (k == "--back-boards") GameNetwork::back_boards = std::stoi(v);
            else if (k == "--seed") cfg.seed = std::stoi(v);
            else if (k == "--quiet") cfg.quiet = std::stoi(v) != 0;
            else throw std::runtime_error("unknown option: " + k);
        }
        if (cfg.loader.data.empty() || cfg.out_dir.empty()) {
            throw std::runtime_error("--data and --dir are required");
        }
        return othello::distill::run_distill<GameNetwork, GameHeads>(cfg);
    } catch (const std::exception& e) {
        fprintf(stderr, "distill: %s\n", e.what());
        return 1;
    }
}
