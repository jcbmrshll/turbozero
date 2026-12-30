// The score on engine-labelled positions: from a file of five made-up ones, a network whose answers
// are known and metrics worked out by hand.
#include <unistd.h>

#include "../../../core/checks.cuh"
#include "../engine_score.cuh"

namespace {
using othello::ScoredPosition;
constexpr int C1 = 2, A3 = 16, C3 = 18;

__global__ void k_lookup(const real_t* weights, const Othello::Input* inputs, int count, real_t* logits, real_t* unused,
                         real_t* values) {
    const int n = blockIdx.x;
    if (n >= count) return;
    for (int a = 0; a < 65; a++) logits[n * 65 + a] = weights[a];
    unused[n] = -9;
    const uint64_t discs = inputs[n].me | inputs[n].opp;
    values[n] = weights[65 + __popcll(discs)];
    for (int i = 0; i < 3; i++)
        if (discs >> (i == 0 ? C1 : i == 1 ? A3 : C3) & 1) values[n] += weights[130 + i];
}
// weights are the logits of every position, then its value by its number of discs, then what a disc on
// c1, a3 or c3 adds to that
struct Lookup {
    static constexpr int STATISTICS = 0;
    static std::vector<Param> params() { return {{"answers", 0, {133}}}; }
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

// Black, to move, has a1 and the last squares of the board, and White b1: Black has the move c1,
// a3 too if White has a2, and c3 if White has b2
ScoredPosition position(int discs, int c1, int a3 = ScoredPosition::ILLEGAL, int c3 = ScoredPosition::ILLEGAL) {
    const uint64_t opp = 1ull << 1 | uint64_t(a3 != ScoredPosition::ILLEGAL) << 8 |
                         uint64_t(c3 != ScoredPosition::ILLEGAL) << 9;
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
    std::vector<real_t> weights(133, 50);  // illegal moves are the likeliest, if they count
    weights[C1] = 0, weights[A3] = log(4), weights[C3] = log(16);
    // Black expects 3 more after a3 than after c1, and 1 less after c3: these are White's
    weights[130] = 0, weights[131] = -3, weights[132] = 1;
    const std::vector<ScoredPosition> five = {
        position(12, 4, -2),        // opening, moderate. a3 gives up 6 discs, and the win
        position(24, -10, -7, -7),  // opening, moderate. c3 is one of the best two
        position(25, 0, -2),        // midgame, even: a draw, which a3 loses
        position(40, 20, 0, 2),     // endgame, lopsided. c3 gives up 18 discs, but a3 the win
        position(39, -9, -12),      // midgame, lopsided. a3 gives up 3 discs, and no result
    };
    // over all, then the opening, midgame, endgame, even, moderate and lopsided ones
    using Known = std::vector<std::pair<std::string, std::vector<double>>>;
    const char* groups[] = {"", "_opening", "_midgame", "_endgame", "_even", "_moderate", "_lopsided"};
    const Known moves = {
        {"top1", {1 / 5., 1 / 2., 0, 0, 0, 1 / 2., 0}},
        {"regret", {29 / 5., 3, 5 / 2., 18, 2, 3, 21 / 2.}},  // 6, 0, 2, 18, 3
        // 24/5, 1/7, 8/5, 368/21, 12/5
        {"exp_regret", {397 / 75., 173 / 70., 2, 368 / 21., 8 / 5., 173 / 70., 1046 / 105.}},
        {"result_change", {34 / 105., 1 / 3., 1 / 3., 2 / 7., 2 / 3., 1 / 3., 1 / 7.}},  // 2/3, 0, 2/3, 2/7, 0
        {"bucket_top1_win_3_6", {0}}, {"bucket_top1_loss_7_10", {1 / 2.}},
        {"bucket_top1_even_2", {0}}, {"bucket_top1_win_17p", {0}},
    };
    // the values 1/2, 1/2, -1/2, 1/4, -1
    const Known wins = {
        {"value_mse", {53 / 80., 5 / 4., 1 / 8., 9 / 16., 1 / 4., 5 / 4., 9 / 32.}},  // 1/4, 9/4, 1/4, 9/16, 0
        {"value_sign", {3 / 4., 1 / 2., 1, 1, NAN, 1 / 2., 1}},  // right, wrong, a draw, right, right
    };
    // the margins 1, 1, -1, 2, -2, which at this scale are the values 1/2, 1/2, -1/2, 4/5, -4/5
    const float scale = 2 / log(3);
    const Known margins = {
        {"margin_value_mse", {283 / 500., 5 / 4., 29 / 200., 1 / 25., 1 / 4., 5 / 4., 1 / 25.}},
        {"margin_value_sign", {3 / 4., 1 / 2., 1, 1, NAN, 1 / 2., 1}},
        {"margin_mae", {37 / 5., 11 / 2., 4, 18, 1, 11 / 2., 25 / 2.}},  // 3, 8, 1, 18, 7
        {"margin_r", {267 / sqrt(2666 * 54), 0, 1, 0, 0, 0, 1}},         // 0 if either is always the same
        {"margin_slope", {267 / 2666., 0, 1 / 9., 0, 0, 0, 4 / 29.}},
        {"bucket_mae_win_3_6", {3}}, {"bucket_mae_loss_7_10", {15 / 2.}},
        {"bucket_mae_even_2", {1}}, {"bucket_mae_win_17p", {18}},
        // always a3, which gives up 6, 0, 2, 20 and 3
        {"v1_top1", {1 / 5., 1 / 2., 0, 0, 0, 1 / 2., 0}},
        {"v1_regret", {31 / 5., 3, 5 / 2., 20, 2, 3, 23 / 2.}},
        {"v1_pair", {1 / 4., 1 / 3., 0, 1 / 3., 0, 1 / 3., 1 / 4.}},  // 0 of 1, 1 of 2, 0 of 1, 1 of 3, 0 of 1
        // 9/2, 16/9, 5/2, 80/9, 3
        {"v1_dmae", {62 / 15., 113 / 36., 11 / 4., 80 / 9., 5 / 2., 113 / 36., 107 / 18.}},
    };

    std::vector<ScoredPosition> many;  // more than the network takes at once, and not a whole number of times
    for (int i = 0; i < 103; i++) many.insert(many.end(), five.begin(), five.end());
    write(path, many);
    real_t* gpu_weights = device<real_t>(weights.size());
    using Score = othello::EngineScore<Lookup, Heads<Policy<Othello>, Unused, Plain>>;
    auto measure = [&](const std::vector<ScoredPosition>& positions, float scale, const std::vector<double>& values) {
        for (size_t i = 0; i < five.size(); i++)
            weights[65 + __builtin_popcountll(five[i].input.me | five[i].input.opp)] = values[i];
        to_device(gpu_weights, weights.data(), weights.size());
        Metrics metrics;
        Score(positions, scale)(gpu_weights, {}, metrics);
        return metrics;
    };
    for (const bool margin : {false, true}) {
        Metrics metrics = margin ? measure(othello::read_engine_set(path), scale, {1, 1, -1, 2, -2})
                                 : measure(othello::read_engine_set(path), 0, {0.5, 0.5, -0.5, 0.25, -1});
        for (const Known& known : {moves, margin ? margins : wins})
            for (const auto& [name, values] : known)
                for (size_t g = 0; g < values.size(); g++) {
                    const std::string full = "engine_" + name + groups[g];
                    if (std::isnan(values[g])) continue;
                    report(full, metrics.count(full) ? fabs(metrics[full] - values[g]) : NAN, 1e-5);
                    metrics.erase(full);
                }
        for (const auto& [name, value] : metrics) report(name + ", which isn't one or no position counts in", NAN);
    }

    // only so many have their moves played, and none without a choice, which would all be right. Of the
    // others only the last that counts is, and the one after it
    std::vector<ScoredPosition> ahead(2 + othello::LOOKED_AHEAD, five[0]);
    ahead[0] = ahead[1] = position(12, 4), ahead.back() = five[1], ahead.push_back(five[1]);
    report("the positions looked ahead from",
           fabs(1 / measure(ahead, scale, {1, 1, -1, 2, -2})["engine_v1_top1"] - othello::LOOKED_AHEAD), 1e-6);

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
