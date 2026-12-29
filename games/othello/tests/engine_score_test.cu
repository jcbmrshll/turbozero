// The score on engine-labelled positions: from a file of five made-up ones, a network whose answers
// are known and metrics worked out by hand.
#include <unistd.h>

#include "../../../core/checks.cuh"
#include "../engine_score.cuh"

namespace {
using othello::ScoredPosition;

__global__ void k_lookup(const real_t* weights, const Othello::Input* inputs, int count, real_t* logits, real_t* unused,
                         real_t* values) {
    const int n = blockIdx.x;
    if (n >= count) return;
    for (int a = 0; a < 65; a++) logits[n * 65 + a] = weights[a];
    unused[n] = -9;
    values[n] = weights[65 + __popcll(inputs[n].me | inputs[n].opp)];
}
// weights are the logits of every position, then its value by its number of discs
struct Lookup {
    static constexpr int STATISTICS = 0;
    static std::vector<Param> params() { return {{"answers", 0, {130}}}; }
    Lookup(int, Mode) {}
    void forward(Mode mode, const real_t* weights, Statistics, const Othello::Input* inputs, int count,
                 real_t* const* outputs) {
        if (mode != Mode::PLAY) return;
        LAUNCH(count, 1, k_lookup, weights, inputs, count, outputs[0], outputs[1], outputs[2]);
    }
    void backward(const real_t*, const Othello::Input*, int, const real_t* const*, real_t*) {}
};
struct Unused {
    static constexpr const char* NAME = "unused";
    static constexpr int OUTPUTS = 1;
};
struct Plain : Unused {
    __device__ static real_t value(const real_t* out) { return *out; }
};

constexpr int C1 = 2, A3 = 16, C3 = 18;

// Black, to move, has a1 and the last squares of the board, and White b1 and a2: Black has the
// moves c1 and a3, and c3 too if White has b2
ScoredPosition position(int discs, int c1, int a3, int c3 = ScoredPosition::ILLEGAL) {
    const uint64_t opp = 1ull << 1 | 1ull << 8 | uint64_t(c3 != ScoredPosition::ILLEGAL) << 9;
    ScoredPosition p{{1 | ~0ull << (65 - discs + __builtin_popcountll(opp)), opp}, {}};
    std::fill_n(p.scores, 64, ScoredPosition::ILLEGAL);
    p.scores[C1] = c1, p.scores[A3] = a3, p.scores[C3] = c3;
    return p;
}

void write(const std::string& path, const std::vector<ScoredPosition>& positions, size_t cut = 0) {
    const size_t size = positions.size() * sizeof(ScoredPosition) - cut;
    replace_file(path, {reinterpret_cast<const char*>(positions.data()), size});
}
bool refused(const std::string& path) {
    try {
        othello::read_engine_set(path);
    } catch (const std::runtime_error&) {
        return true;
    }
    return false;
}
}  // namespace

int main() {
    Report report;
    const std::string path = std::filesystem::temp_directory_path() / ("engine_score_test." + std::to_string(getpid()));
    report("positions in no file", othello::read_engine_set(path).size());

    // The policy is 1 : 4 over c1 and a3, or 1 : 4 : 16 over c1, a3 and c3, and in result_change
    // 1 : 2 and 1 : 2 : 4. The likeliest move is the last of them
    std::vector<real_t> weights(130, 50);  // illegal moves are the likeliest, if they count
    weights[C1] = 0, weights[A3] = log(4), weights[C3] = log(16);
    const std::vector<ScoredPosition> five = {
        position(12, 4, -2),        // opening, moderate. a3 gives up 6 discs, and the win
        position(24, -10, -7, -7),  // opening, moderate. c3 is one of the best two
        position(25, 0, -2),        // midgame, even: a draw, which a3 loses
        position(40, 20, 0, 2),     // endgame, lopsided. c3 gives up 18 discs, but a3 the win
        position(39, -9, -12),      // midgame, lopsided. a3 gives up 3 discs, and no result
    };
    const std::pair<int, double> values[] = {{12, 0.5}, {24, 0.5}, {25, -0.5}, {40, 0.25}, {39, -1}};
    for (const auto& [discs, value] : values) weights[65 + discs] = value;
    const Metrics known = {
        {"engine_top1", 1 / 5.},
        {"engine_top1_opening", 1 / 2.},
        {"engine_top1_midgame", 0},
        {"engine_top1_endgame", 0},
        {"engine_top1_even", 0},
        {"engine_top1_moderate", 1 / 2.},
        {"engine_top1_lopsided", 0},
        {"engine_regret", 29 / 5.},  // 6, 0, 2, 18, 3
        {"engine_regret_opening", 3},
        {"engine_regret_midgame", 5 / 2.},
        {"engine_regret_endgame", 18},
        {"engine_regret_even", 2},
        {"engine_regret_moderate", 3},
        {"engine_regret_lopsided", 21 / 2.},
        {"engine_exp_regret", 397 / 75.},  // 24/5, 1/7, 8/5, 368/21, 12/5
        {"engine_exp_regret_opening", 173 / 70.},
        {"engine_exp_regret_midgame", 2},
        {"engine_exp_regret_endgame", 368 / 21.},
        {"engine_exp_regret_even", 8 / 5.},
        {"engine_exp_regret_moderate", 173 / 70.},
        {"engine_exp_regret_lopsided", 1046 / 105.},
        {"engine_value_mse", 53 / 80.},  // 1/4, 9/4, 1/4, 9/16, 0
        {"engine_value_mse_opening", 5 / 4.},
        {"engine_value_mse_midgame", 1 / 8.},
        {"engine_value_mse_endgame", 9 / 16.},
        {"engine_value_mse_even", 1 / 4.},
        {"engine_value_mse_moderate", 5 / 4.},
        {"engine_value_mse_lopsided", 9 / 32.},
        {"engine_value_sign", 3 / 4.},  // right, wrong, a draw, right, right
        {"engine_value_sign_opening", 1 / 2.},
        {"engine_value_sign_midgame", 1},
        {"engine_value_sign_endgame", 1},
        {"engine_value_sign_moderate", 1 / 2.},
        {"engine_value_sign_lopsided", 1},
        {"engine_result_change", 34 / 105.},  // 2/3, 0, 2/3, 2/7, 0
        {"engine_result_change_opening", 1 / 3.},
        {"engine_result_change_midgame", 1 / 3.},
        {"engine_result_change_endgame", 2 / 7.},
        {"engine_result_change_even", 2 / 3.},
        {"engine_result_change_moderate", 1 / 3.},
        {"engine_result_change_lopsided", 1 / 7.},
        {"engine_bucket_top1_win_3_6", 0},
        {"engine_bucket_top1_loss_7_10", 1 / 2.},
        {"engine_bucket_top1_even_2", 0},
        {"engine_bucket_top1_win_17p", 0},
    };

    std::vector<ScoredPosition> many;  // more than the network takes at once, and not a whole number of times
    for (int i = 0; i < 103; i++) many.insert(many.end(), five.begin(), five.end());
    write(path, many);
    real_t* gpu_weights = device<real_t>(weights.size());
    for (const float scale : {0, 2}) {
        othello::EngineScore<Lookup, Heads<Policy<Othello>, Unused, Plain>> score(othello::read_engine_set(path),
                                                                                  scale);
        if (scale)  // the same values in other units
            for (const auto& [discs, value] : values) weights[65 + discs] = scale * atanh(value);
        to_device(gpu_weights, weights.data(), weights.size());
        Metrics metrics;
        score(gpu_weights, {}, metrics);
        for (const auto& [name, value] : known)
            report(name, metrics.count(name) ? fabs(metrics[name] - value) : NAN, 1e-5);
        for (const auto& [name, value] : metrics)
            if (!known.count(name)) report(name + ", which no position counts in", NAN);
    }

    write(path, five, 1);
    report("a file cut short, taken", !refused(path));
    std::vector<ScoredPosition> wrong = five;
    wrong[2].scores[C3] = 0;
    write(path, wrong);
    report("a score of an illegal move, taken", !refused(path));
    wrong[2].scores[C3] = wrong[2].scores[C1] = ScoredPosition::ILLEGAL;
    write(path, wrong);
    report("a legal move without a score, taken", !refused(path));
    std::filesystem::remove(path);

    if (report.failures.empty()) puts("all checks passed");
    else printf("%zu checks FAILED\n", report.failures.size());
    return !report.failures.empty();
}
