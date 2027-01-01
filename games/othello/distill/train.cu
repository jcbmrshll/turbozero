// Offline distillation CLI for Othello RayNetwork & Track 1 variants directly from `.games` shards:
//   ./build.sh othello/distill               -> build/distill
//   ./build.sh othello/distill/train.cu      -> build/train
//
// Usage:
//   build/distill --list-archs
//   build/distill --data dirA:0.5,dirB:0.5 --dir runs/exp1 [options]
//   build/distill curve [--arch NAME] <positions.bin> <moves.out> <weights> [visits] [prior_temperature]
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

#include "../12x128/12x128.cuh"
#include "../12x128/arch_variants.cuh"
#include "../endgame.h"
#include "../visits_curve.cuh"
#include "trainer.cuh"

namespace {

// Optional compile-time architecture selection:
//   - Default: fast core screening set (12x128 + 8 C=128 Track 1 variants; snappy compile time!)
//   - -DDISTILL_HYBRID_LUT=1: focused pattern-count (0/4/8/11/14) + hybrid ray/MHSA (10r2a/8r4a/6r6a/12a) set (~25s)
//   - -DDISTILL_ALL_ARCHS=1: compile all 22 architectures (including extra widths, pattern counts, and hybrid MHSA)
//   - -DDISTILL_ARCH=othello::variants::Net12x192: compile a single custom architecture
#ifndef DISTILL_ARCH
#if defined(DISTILL_ALL_ARCHS) && DISTILL_ALL_ARCHS
#define DISTILL_ARCH_LIST(X)                                           \
    X("12x128", GameNetwork)                                           \
    X("baseline12x128", othello::variants::Baseline12x128)             \
    X("16x96", othello::variants::Net16x96)                            \
    X("8x160", othello::variants::Net8x160)                            \
    X("16x128", othello::variants::Net16x128)                          \
    X("12x192", othello::variants::Net12x192)                          \
    X("12x128_exp15", othello::variants::Net12x128Exp15)               \
    X("13x128_exp15", othello::variants::Net13x128Exp15)               \
    X("14x128_exp15", othello::variants::Net14x128Exp15)               \
    X("13x128_exp15_plus", othello::variants::Net13x128Exp15Plus)      \
    X("14x128_exp15_plus", othello::variants::Net14x128Exp15Plus)      \
    X("12x128_gated15", othello::variants::Net12x128Gated15)           \
    X("12x128_gated20", othello::variants::Net12x128Gated20)           \
    X("12x128_rich_head", othello::variants::Net12x128RichHead)        \
    X("12x128_nopat", othello::variants::Net12x128NoPat)               \
    X("12x128_pat4", othello::variants::Net12x128Pat4)                 \
    X("12x128_phase2", othello::variants::Net12x128Phase2)             \
    X("12x128_phase4", othello::variants::Net12x128Phase4)             \
    X("12x128_ext_pat", othello::variants::Net12x128ExtPat)            \
    X("12x128_pat14", othello::variants::Net12x128Pat14)               \
    X("12x128_extra_planes", othello::variants::Net12x128ExtraPlanes)  \
    X("12x128_full_stem", othello::variants::Net12x128FullStem)        \
    X("12x128_10r2a", othello::variants::Net12x128_10r2a)              \
    X("12x128_8r4a", othello::variants::Net12x128_8r4a)                \
    X("12x128_6r6a", othello::variants::Net12x128_6r6a)                \
    X("12x128_12a", othello::variants::Net12x128_12a)
#elif defined(DISTILL_COMPACT_DEPTH) && DISTILL_COMPACT_DEPTH
#define DISTILL_ARCH_LIST(X)                                           \
    X("12x128", GameNetwork)                                           \
    X("13x128_exp15", othello::variants::Net13x128Exp15)               \
    X("14x128_exp15", othello::variants::Net14x128Exp15)               \
    X("13x128_exp15_plus", othello::variants::Net13x128Exp15Plus)      \
    X("14x128_exp15_plus", othello::variants::Net14x128Exp15Plus)
#elif defined(DISTILL_HYBRID_LUT) && DISTILL_HYBRID_LUT
#define DISTILL_ARCH_LIST(X)                                           \
    X("12x128", GameNetwork)                                           \
    X("12x128_nopat", othello::variants::Net12x128NoPat)               \
    X("12x128_pat4", othello::variants::Net12x128Pat4)                 \
    X("12x128_ext_pat", othello::variants::Net12x128ExtPat)            \
    X("12x128_pat14", othello::variants::Net12x128Pat14)               \
    X("12x128_10r2a", othello::variants::Net12x128_10r2a)              \
    X("12x128_8r4a", othello::variants::Net12x128_8r4a)                \
    X("12x128_6r6a", othello::variants::Net12x128_6r6a)                \
    X("12x128_12a", othello::variants::Net12x128_12a)
#else
#define DISTILL_ARCH_LIST(X)                                           \
    X("12x128", GameNetwork)                                           \
    X("16x128", othello::variants::Net16x128)                          \
    X("12x128_exp15", othello::variants::Net12x128Exp15)               \
    X("12x128_gated15", othello::variants::Net12x128Gated15)           \
    X("12x128_rich_head", othello::variants::Net12x128RichHead)        \
    X("12x128_phase4", othello::variants::Net12x128Phase4)             \
    X("12x128_ext_pat", othello::variants::Net12x128ExtPat)            \
    X("12x128_extra_planes", othello::variants::Net12x128ExtraPlanes)  \
    X("12x128_full_stem", othello::variants::Net12x128FullStem)
#endif
#endif

void print_archs() {
#if defined(DISTILL_ALL_ARCHS) && DISTILL_ALL_ARCHS
    constexpr const char* core_tag = "";
    constexpr const char* hybrid_tag = "";
    constexpr const char* compact_tag = "";
    constexpr const char* extra_tag = "";
#elif defined(DISTILL_COMPACT_DEPTH) && DISTILL_COMPACT_DEPTH
    constexpr const char* core_tag = " [build without -DDISTILL_COMPACT_DEPTH=1 or with -DDISTILL_ALL_ARCHS=1]";
    constexpr const char* hybrid_tag = " [build with -DDISTILL_HYBRID_LUT=1 or -DDISTILL_ALL_ARCHS=1]";
    constexpr const char* compact_tag = "";
    constexpr const char* extra_tag = " [build with -DDISTILL_ALL_ARCHS=1 or -DDISTILL_ARCH=...]";
#elif defined(DISTILL_HYBRID_LUT) && DISTILL_HYBRID_LUT
    constexpr const char* core_tag = " [build without -DDISTILL_HYBRID_LUT=1 or with -DDISTILL_ALL_ARCHS=1]";
    constexpr const char* hybrid_tag = "";
    constexpr const char* compact_tag = " [build with -DDISTILL_COMPACT_DEPTH=1 or -DDISTILL_ALL_ARCHS=1]";
    constexpr const char* extra_tag = " [build with -DDISTILL_ALL_ARCHS=1 or -DDISTILL_ARCH=...]";
#else
    constexpr const char* core_tag = "";
    constexpr const char* hybrid_tag = " [build with -DDISTILL_HYBRID_LUT=1 or -DDISTILL_ALL_ARCHS=1]";
    constexpr const char* compact_tag = " [build with -DDISTILL_COMPACT_DEPTH=1 or -DDISTILL_ALL_ARCHS=1]";
    constexpr const char* extra_tag = " [build with -DDISTILL_ALL_ARCHS=1 or -DDISTILL_ARCH=...]";
#endif
    printf("Available architectures (--arch NAME):\n");
    othello::variants::Baseline12x128::print_variant_summary("  12x128 (default)");
    othello::variants::Net13x128Exp15::print_variant_summary((std::string("  13x128_exp15") + compact_tag).c_str());
    othello::variants::Net14x128Exp15::print_variant_summary((std::string("  14x128_exp15") + compact_tag).c_str());
    othello::variants::Net13x128Exp15Plus::print_variant_summary(
        (std::string("  13x128_exp15_plus") + compact_tag).c_str());
    othello::variants::Net14x128Exp15Plus::print_variant_summary(
        (std::string("  14x128_exp15_plus") + compact_tag).c_str());
    othello::variants::Net12x128NoPat::print_variant_summary((std::string("  12x128_nopat") + hybrid_tag).c_str());
    othello::variants::Net12x128Pat4::print_variant_summary((std::string("  12x128_pat4") + hybrid_tag).c_str());
    othello::variants::Net12x128ExtPat::print_variant_summary("  12x128_ext_pat");
    othello::variants::Net12x128Pat14::print_variant_summary((std::string("  12x128_pat14") + hybrid_tag).c_str());
    othello::variants::Net12x128_10r2a::print_variant_summary((std::string("  12x128_10r2a") + hybrid_tag).c_str());
    othello::variants::Net12x128_8r4a::print_variant_summary((std::string("  12x128_8r4a") + hybrid_tag).c_str());
    othello::variants::Net12x128_6r6a::print_variant_summary((std::string("  12x128_6r6a") + hybrid_tag).c_str());
    othello::variants::Net12x128_12a::print_variant_summary((std::string("  12x128_12a") + hybrid_tag).c_str());
    othello::variants::Net16x128::print_variant_summary((std::string("  16x128") + core_tag).c_str());
    othello::variants::Net12x128Exp15::print_variant_summary((std::string("  12x128_exp15") + core_tag).c_str());
    othello::variants::Net12x128Gated15::print_variant_summary((std::string("  12x128_gated15") + core_tag).c_str());
    othello::variants::Net12x128RichHead::print_variant_summary((std::string("  12x128_rich_head") + core_tag).c_str());
    othello::variants::Net12x128Phase4::print_variant_summary((std::string("  12x128_phase4") + core_tag).c_str());
    othello::variants::Net12x128ExtraPlanes::print_variant_summary(
        (std::string("  12x128_extra_planes") + core_tag).c_str());
    othello::variants::Net12x128FullStem::print_variant_summary((std::string("  12x128_full_stem") + core_tag).c_str());
    othello::variants::Baseline12x128::print_variant_summary((std::string("  baseline12x128") + extra_tag).c_str());
    othello::variants::Net16x96::print_variant_summary((std::string("  16x96") + extra_tag).c_str());
    othello::variants::Net8x160::print_variant_summary((std::string("  8x160") + extra_tag).c_str());
    othello::variants::Net12x192::print_variant_summary((std::string("  12x192") + extra_tag).c_str());
    othello::variants::Net12x128Gated20::print_variant_summary((std::string("  12x128_gated20") + extra_tag).c_str());
    othello::variants::Net12x128Phase2::print_variant_summary((std::string("  12x128_phase2") + extra_tag).c_str());
}

template <class Net>
bool weights_match_schema(const std::vector<Tensor>& tensors) {
    const auto want = file_tensors(Net::params(), Net::STATISTICS);
    if (tensors.size() != want.size()) return false;
    for (size_t i = 0; i < want.size(); i++) {
        if (tensors[i].name != want[i].name || tensors[i].shape != want[i].shape) return false;
    }
    return true;
}

std::string detect_arch_from_weights(const std::string& weights_path) {
    const std::vector<Tensor> tensors = read_weights(weights_path);
#ifdef DISTILL_ARCH
    if (weights_match_schema<DISTILL_ARCH>(tensors)) return "custom";
    return "";
#else
#define TRY_MATCH(NAME, TYPE) \
    if (weights_match_schema<TYPE>(tensors)) return NAME;
    DISTILL_ARCH_LIST(TRY_MATCH)
#undef TRY_MATCH
    return "";
#endif
}

template <class Net>
int dispatch_train_net(const othello::distill::DistillConfig& cfg) {
    Net::tile = cfg.tile;
    Net::back_boards = cfg.back_boards;
    return othello::distill::run_distill<Net, GameHeads>(cfg);
}

int dispatch_train(const othello::distill::DistillConfig& cfg) {
#ifdef DISTILL_ARCH
    return dispatch_train_net<DISTILL_ARCH>(cfg);
#else
#define TRY_TRAIN(NAME, TYPE) \
    if (cfg.arch == NAME) return dispatch_train_net<TYPE>(cfg);
    DISTILL_ARCH_LIST(TRY_TRAIN)
#undef TRY_TRAIN
    throw std::runtime_error("unknown or uncompiled --arch: " + cfg.arch +
                             " (use --list-archs; rebuild with -DDISTILL_HYBRID_LUT=1, -DDISTILL_ALL_ARCHS=1, or -DDISTILL_ARCH=...)");
#endif
}

int dispatch_curve(const std::string& arch, int tile, int back_boards, int argc, char** argv) {
    std::string chosen = arch;
    if (chosen.empty()) {
        if (argc >= 4) chosen = detect_arch_from_weights(argv[3]);
        if (chosen.empty()) chosen = "12x128";
    }
#ifdef DISTILL_ARCH
    DISTILL_ARCH::tile = tile;
    DISTILL_ARCH::back_boards = back_boards;
    return othello::visits_curve<DISTILL_ARCH, GameHeads, OthelloEndgame>(argc, argv, {});
#else
#define TRY_CURVE(NAME, TYPE)                                                              \
    if (chosen == NAME) {                                                                  \
        TYPE::tile = tile;                                                                 \
        TYPE::back_boards = back_boards;                                                   \
        return othello::visits_curve<TYPE, GameHeads, OthelloEndgame>(argc, argv, {});     \
    }
    DISTILL_ARCH_LIST(TRY_CURVE)
#undef TRY_CURVE
    throw std::runtime_error("unknown --arch for curve: " + chosen + " (use --list-archs to see available names)");
#endif
}

othello::distill::PolicyTargetMode parse_policy_target(const std::string& v) {
    using othello::distill::PolicyTargetMode;
    if (v == "visits") return PolicyTargetMode::VISITS;
    if (v == "katago_pruned") return PolicyTargetMode::KATAGO_PRUNED;
    if (v == "completed_q") return PolicyTargetMode::COMPLETED_Q;
    if (v == "gumbel") return PolicyTargetMode::GUMBEL;
    if (v == "teacher_softmax") return PolicyTargetMode::TEACHER_SOFTMAX;
    throw std::runtime_error("unknown --policy-target: " + v +
                             " (expected visits|katago_pruned|completed_q|gumbel|teacher_softmax)");
}

othello::distill::ValueTargetMode parse_value_target(const std::string& v) {
    using othello::distill::ValueTargetMode;
    if (v == "outcome") return ValueTargetMode::OUTCOME;
    if (v == "search_q") return ValueTargetMode::SEARCH_Q;
    if (v == "fixed_mix") return ValueTargetMode::FIXED_MIX;
    if (v == "phase_decay") return ValueTargetMode::PHASE_DECAY;
    throw std::runtime_error("unknown --value-target: " + v + " (expected outcome|search_q|fixed_mix|phase_decay)");
}

othello::distill::PhaseDecaySchedule parse_q_mix_decay(const std::string& v) {
    using othello::distill::PhaseDecaySchedule;
    if (v == "linear") return PhaseDecaySchedule::LINEAR;
    if (v == "exp") return PhaseDecaySchedule::EXP;
    throw std::runtime_error("unknown --q-mix-decay: " + v + " (expected linear|exp)");
}

othello::distill::MarginLossMode parse_margin_loss(const std::string& v) {
    using othello::distill::MarginLossMode;
    if (v == "two_hot_ce") return MarginLossMode::TWO_HOT_CE;
    if (v == "hl_gauss") return MarginLossMode::HL_GAUSS;
    if (v == "expected_huber") return MarginLossMode::EXPECTED_HUBER;
    if (v == "hybrid_ce_huber") return MarginLossMode::HYBRID_CE_HUBER;
    throw std::runtime_error("unknown --margin-loss: " + v +
                             " (expected two_hot_ce|hl_gauss|expected_huber|hybrid_ce_huber)");
}

void parse_close_loss_mode(const std::string& v, othello::distill::SampleWeightConfig& out) {
    using othello::distill::CloseFocusShape;
    using othello::distill::SampleWeightMode;
    if (v == "uniform") {
        out.mode = SampleWeightMode::UNIFORM;
    } else if (v == "step") {
        out.mode = SampleWeightMode::CLOSE_FOCUS;
        out.shape = CloseFocusShape::STEP;
    } else if (v == "gaussian") {
        out.mode = SampleWeightMode::CLOSE_FOCUS;
        out.shape = CloseFocusShape::GAUSSIAN;
    } else if (v == "sigmoid") {
        out.mode = SampleWeightMode::CLOSE_FOCUS;
        out.shape = CloseFocusShape::SIGMOID;
    } else {
        throw std::runtime_error("unknown --close-loss-mode: " + v + " (expected uniform|step|gaussian)");
    }
}

void print_usage(const char* prog) {
    printf(
        "usage:\n"
        "  %s --list-archs\n"
        "  %s --data SPEC --dir OUT_DIR [options]\n"
        "  %s curve [--arch NAME] <positions.bin> <moves.out> <weights> [visits] [prior_temperature]\n\n"
        "Track 1 — Architecture options:\n"
        "  --arch NAME                  architecture name (default: 12x128; see --list-archs)\n"
        "  --list-archs                 print all supported architectures with param/MAC summaries\n\n"
        "Track 4 — Data & sampling options:\n"
        "  --data SPEC                  dirA:0.5,dirB:0.5 or single dir/.games file (required)\n"
        "                               dirA:0.45:ood,dirB:0.55 uses only dirA's games that start at such an opening:\n"
        "                               all | ood (GGS can't give it) | hard_ood | soft_ood | in_dist (GGS can)\n"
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
        "Track 3 — Policy/value targets & losses:\n"
        "  --policy-target MODE         visits | katago_pruned | completed_q | gumbel | teacher_softmax\n"
        "  --use-early-visits 0|1       use 256v early_visits/early_q/early_search_value on deep rows (default: 0)\n"
        "  --visit-temp F               visit policy temperature (default: 1.0)\n"
        "  --c-puct F                   PUCT exploration c_init for katago_pruned (default: 1.25)\n"
        "  --gumbel-c-visit F           Gumbel/completed_q c_visit (default: 50.0)\n"
        "  --gumbel-c-scale F           Gumbel/completed_q c_scale (default: 0.01)\n"
        "  --teacher-temp F             teacher_softmax logit temperature (default: 1.0)\n"
        "  --value-target MODE          outcome | search_q | fixed_mix | phase_decay (default: outcome)\n"
        "  --q-mix-alpha F              search_value mix weight for fixed_mix / max weight for phase_decay\n"
        "  --q-mix-decay MODE           linear | exp for phase_decay (default: linear)\n"
        "  --q-mix-horizon F            phase_decay horizon in plies (default: 30)\n"
        "  --q-mix-max-horizon N        phase_decay cap on moves_to_outcome (default: 50)\n"
        "  --margin-loss MODE           two_hot_ce | hl_gauss | expected_huber | hybrid_ce_huber\n"
        "  --hl-sigma F                 HL-Gauss std in discs (default: 2.0)\n"
        "  --huber-delta F              Huber delta in discs (default: 4.0)\n"
        "  --huber-weight F             Huber weight in hybrid_ce_huber (default: 0.1)\n"
        "  --close-loss-mode MODE       uniform | step | gaussian (default: uniform)\n"
        "  --close-loss-sigma F         gaussian close-loss std in discs (default: 10.0)\n"
        "  --close-loss-min-weight F    gaussian close-loss floor weight (default: 0.25)\n\n"
        "Track 2 — Train-only auxiliary heads (zero inference cost, excluded from .weights):\n"
        "  --aux-soft-weight F          KataGo soft policy head weight (default: 0)\n"
        "  --aux-soft-temp F            soft policy target visits^(1/T) temperature (default: 4.0)\n"
        "  --aux-reply-weight F         opponent's-reply policy head weight (default: 0)\n"
        "  --aux-optimistic-weight F    surprise-weighted optimistic policy head weight (default: 0)\n"
        "  --aux-optimistic-scale F     optimistic surprise disc scale (default: 8.0)\n"
        "  --aux-ownership-weight F     per-square final ownership head weight (default: 0)\n"
        "  --aux-short-value-weight F   short-term search_value MLP head weight (default: 0)\n"
        "  --aux-short-value-early-weight F  early_search_value MLP head weight (default: 0)\n"
        "  --aux-wdl-weight F           3-class WDL head weight (default: 0)\n"
        "  --aux-teacher-policy-weight F     soft teacher policy KL weight (default: 0)\n"
        "  --aux-teacher-policy-temp F       soft teacher policy KL temperature (default: 2.0)\n"
        "  --aux-teacher-margin-weight F     soft teacher 65-bin margin KL weight (default: 0)\n"
        "  --aux-teacher-margin-temp F       soft teacher margin KL temperature (default: 2.0)\n\n"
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
        "  --seed N                     RNG seed (default: 1)\n"
        "  --quiet 0|1                  suppress stdout progress (default: 0)\n",
        prog, prog, prog);
}

int run_curve_cli(int argc, char** argv) {
    std::string arch;
    int tile = 512, back_boards = 4;
    std::vector<char*> pos_args;
    pos_args.push_back(argv[0]);  // "curve"
    for (int i = 1; i < argc; i++) {
        const std::string k = argv[i];
        if (k == "--arch") {
            if (i + 1 >= argc) throw std::runtime_error("missing value for --arch");
            arch = argv[++i];
        } else if (k == "--tile") {
            if (i + 1 >= argc) throw std::runtime_error("missing value for --tile");
            tile = std::stoi(argv[++i]);
        } else if (k == "--back-boards") {
            if (i + 1 >= argc) throw std::runtime_error("missing value for --back-boards");
            back_boards = std::stoi(argv[++i]);
        } else {
            pos_args.push_back(argv[i]);
        }
    }
    return dispatch_curve(arch, tile, back_boards, int(pos_args.size()), pos_args.data());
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
    if (first == "--list-archs") {
        print_archs();
        return 0;
    }

    try {
        if (first == "curve") {
            return run_curve_cli(argc - 1, argv + 1);
        }

        othello::distill::DistillConfig cfg;
        for (int i = 1; i < argc; i++) {
            const std::string k = argv[i];
            if (k == "-h" || k == "--help") {
                print_usage(argv[0]);
                return 0;
            }
            if (k == "--list-archs") {
                print_archs();
                return 0;
            }
            if (i + 1 >= argc) throw std::runtime_error("missing value for " + k);
            const std::string v = argv[++i];

            // Track 1
            if (k == "--arch") cfg.arch = v;
            // Track 4 — Data & sampling
            else if (k == "--data") cfg.loader.data = v;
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
            // Track 3 — Targets & losses
            else if (k == "--policy-target") cfg.targets.policy.mode = parse_policy_target(v);
            else if (k == "--use-early-visits") cfg.targets.use_early_visits = std::stoi(v) != 0;
            else if (k == "--visit-temp") cfg.targets.policy.visit_temperature = std::stof(v);
            else if (k == "--c-puct") cfg.targets.policy.c_init = std::stof(v);
            else if (k == "--gumbel-c-visit") cfg.targets.policy.c_visit = std::stof(v);
            else if (k == "--gumbel-c-scale") cfg.targets.policy.c_scale = std::stof(v);
            else if (k == "--teacher-temp") cfg.targets.policy.teacher_temperature = std::stof(v);
            else if (k == "--value-target") cfg.targets.value.mode = parse_value_target(v);
            else if (k == "--q-mix-alpha") {
                const float a = std::stof(v);
                cfg.targets.value.alpha = a;
                cfg.targets.value.alpha_max = a;
            }
            else if (k == "--q-mix-decay") cfg.targets.value.decay = parse_q_mix_decay(v);
            else if (k == "--q-mix-horizon") cfg.targets.value.horizon = std::stof(v);
            else if (k == "--q-mix-max-horizon") cfg.targets.value.max_horizon = std::stoi(v);
            else if (k == "--margin-loss") cfg.targets.margin.mode = parse_margin_loss(v);
            else if (k == "--hl-sigma") cfg.targets.margin.hl_sigma = std::stof(v);
            else if (k == "--huber-delta") cfg.targets.margin.huber_delta = std::stof(v);
            else if (k == "--huber-weight") cfg.targets.margin.hybrid_huber_weight = std::stof(v);
            else if (k == "--close-loss-mode") parse_close_loss_mode(v, cfg.targets.close_loss);
            else if (k == "--close-loss-sigma") cfg.targets.close_loss.sigma = std::stof(v);
            else if (k == "--close-loss-min-weight") cfg.targets.close_loss.w_min = std::stof(v);
            // Track 2 — Auxiliary heads
            else if (k == "--aux-soft-weight") cfg.aux.w_soft_policy = std::stof(v);
            else if (k == "--aux-soft-temp") cfg.aux.soft_policy_temp = std::stof(v);
            else if (k == "--aux-reply-weight") cfg.aux.w_opp_reply = std::stof(v);
            else if (k == "--aux-optimistic-weight") cfg.aux.w_optimistic_policy = std::stof(v);
            else if (k == "--aux-optimistic-scale") cfg.aux.optimistic_scale = std::stof(v);
            else if (k == "--aux-ownership-weight") cfg.aux.w_ownership = std::stof(v);
            else if (k == "--aux-short-value-weight") cfg.aux.w_short_value = std::stof(v);
            else if (k == "--aux-short-value-early-weight") cfg.aux.w_short_value_early = std::stof(v);
            else if (k == "--aux-wdl-weight") cfg.aux.w_wdl = std::stof(v);
            else if (k == "--aux-teacher-policy-weight") cfg.aux.w_teacher_policy_kl = std::stof(v);
            else if (k == "--aux-teacher-policy-temp") cfg.aux.teacher_policy_temp = std::stof(v);
            else if (k == "--aux-teacher-margin-weight") cfg.aux.w_teacher_margin_kl = std::stof(v);
            else if (k == "--aux-teacher-margin-temp") cfg.aux.teacher_margin_temp = std::stof(v);
            // Optimizer, schedule & eval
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
            else if (k == "--tile") cfg.tile = std::stoi(v);
            else if (k == "--back-boards") cfg.back_boards = std::stoi(v);
            else if (k == "--seed") cfg.seed = std::stoi(v);
            else if (k == "--quiet") cfg.quiet = std::stoi(v) != 0;
            else throw std::runtime_error("unknown option: " + k);
        }
        if (cfg.loader.data.empty() || cfg.out_dir.empty()) {
            throw std::runtime_error("--data and --dir are required");
        }
        return dispatch_train(cfg);
    } catch (const std::exception& e) {
        fprintf(stderr, "distill: %s\n", e.what());
        return 1;
    }
}
