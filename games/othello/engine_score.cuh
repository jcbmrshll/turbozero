// How good a network is without search, after each epoch: its answers on positions of which a strong
// engine has scored every move. The metrics are those of the JAX runs, so that runs compare:
//
//     engine_top1           how often its likeliest move is one of the engine's best
//     engine_regret         the discs that move gives up against the best
//     engine_exp_regret     the same, expected over its policy
//     engine_value_mse      (value - z)^2, z the sign of the best score: the result the engine expects
//     engine_value_sign     how often the value has z's sign, where z isn't 0
//     engine_result_change  the chance that its policy, flattened as in play, picks a move that turns
//                           a win into a draw or a loss, or a draw into a loss
//
// over all positions, and with a suffix over those of a phase (_opening, _midgame, _endgame) or of
// how lopsided they are (_even, _moderate, _lopsided); engine_bucket_top1_* are by the best score.
//
// The positions are in engine_set_path(), which engine_set.py writes. Without it a run has no score.
#pragma once
#include "../../core/run.cuh"
#include "game.h"

namespace othello {
// The file is an array of these
struct ScoredPosition {
    static constexpr int8_t ILLEGAL = -128;
    Othello::Input input;
    int8_t scores[64];  // of a move to each square: its player's final margin, as the engine expects it
};
static_assert(sizeof(ScoredPosition) == 80);

inline std::string engine_set_path() {
    const char* home = getenv("HOME");
    return std::string(home ? home : "") + "/.cache/turbozero/othello/engine-sets/nr26-ggs-25k.bin";
}

inline std::vector<ScoredPosition> read_engine_set(const std::string& path) {  // empty if there is none
    const std::string file = read_file(path);
    std::vector<ScoredPosition> positions(file.size() / sizeof(ScoredPosition));
    memcpy(positions.data(), file.data(), positions.size() * sizeof(ScoredPosition));
    bool right = file.size() % sizeof(ScoredPosition) == 0;
    for (const ScoredPosition& p : positions) {
        uint64_t scored = 0;
        for (int a = 0; a < 64; a++) scored |= uint64_t(p.scores[a] != ScoredPosition::ILLEGAL) << a;
        right &= scored && scored == Othello::position(p.input.me, p.input.opp, 0).moves;
    }
    if (!right)
        throw std::runtime_error(path + " isn't what engine_set.py writes: its scores aren't of the legal moves");
    return positions;
}

enum EngineMetric { TOP1, REGRET, EXP_REGRET, VALUE_MSE, VALUE_SIGN, RESULT_CHANGE, ENGINE_METRICS };
constexpr const char* ENGINE_METRIC_NAMES[] = {"top1",      "regret",     "exp_regret",
                                               "value_mse", "value_sign", "result_change"};
struct EngineRow {  // one position's
    int empties, best;
    double metrics[ENGINE_METRICS];
};

inline EngineRow engine_row(const ScoredPosition& p, const Evaluation<Othello>& answer) {
    constexpr double PLAY_TEMPERATURE = 2;  // of the policy, in games played to win
    auto sign = [](double v) { return (v > 0) - (v < 0); };
    int best = -64, top = -1;
    for (int a = 0; a < 64; a++) {
        if (p.scores[a] == ScoredPosition::ILLEGAL) continue;
        best = std::max(best, int(p.scores[a]));
        if (top < 0 || answer.logits[a] > answer.logits[top]) top = a;
    }
    const int z = sign(best), regret = best - p.scores[top];
    double total = 0, given_up = 0, flat_total = 0, worse = 0;
    for (int a = 0; a < 64; a++) {
        if (p.scores[a] == ScoredPosition::ILLEGAL) continue;
        const double logit = answer.logits[a] - answer.logits[top], flat = exp(logit / PLAY_TEMPERATURE);
        total += exp(logit), given_up += exp(logit) * (best - p.scores[a]);
        flat_total += flat, worse += sign(p.scores[a]) < z ? flat : 0;
    }
    const double value = answer.value, off = value - z;
    return {64 - __builtin_popcountll(p.input.me | p.input.opp), best,
            {double(regret == 0), double(regret), given_up / total, off * off, double(sign(value) == z),
             worse / flat_total}};
}

inline void add_engine_metrics(const std::vector<EngineRow>& rows, Metrics& metrics) {
    auto add = [&](const std::string& name, int metric, auto counts) {
        double sum = 0;
        int n = 0;
        for (const EngineRow& r : rows)
            if (counts(r) && (metric != VALUE_SIGN || r.best)) sum += r.metrics[metric], n++;
        if (n) metrics["engine_" + name] = sum / n;
    };
    struct Range {
        const char* name;
        int least, most;
    };
    for (int m = 0; m < ENGINE_METRICS; m++) {
        const std::string name = ENGINE_METRIC_NAMES[m];
        add(name, m, [](const EngineRow&) { return true; });
        for (const Range& g : {Range{"_opening", 40, 52}, {"_midgame", 25, 39}, {"_endgame", 1, 24}})
            add(name + g.name, m, [&](const EngineRow& r) { return r.empties >= g.least && r.empties <= g.most; });
        for (const Range& g : {Range{"_even", 0, 2}, {"_moderate", 3, 8}, {"_lopsided", 9, 64}})
            add(name + g.name, m, [&](const EngineRow& r) { return abs(r.best) >= g.least && abs(r.best) <= g.most; });
    }
    for (const Range& g : {Range{"loss_17p", -64, -17}, {"loss_11_16", -16, -11}, {"loss_7_10", -10, -7},
                           {"loss_3_6", -6, -3}, {"even_2", -2, 2}, {"win_3_6", 3, 6}, {"win_7_10", 7, 10},
                           {"win_11_16", 11, 16}, {"win_17p", 17, 64}})
        add(std::string("bucket_top1_") + g.name, TOP1,
            [&](const EngineRow& r) { return r.best >= g.least && r.best <= g.most; });
}

// A network's score. Metrics of another head's go beside those above, from its `outputs`. A value in
// other units than from -1 to 1 needs a value_scale: it counts as tanh(value / value_scale)
template <NetworkLike<Othello> N, class H>
class EngineScore {
  public:
    explicit EngineScore(const std::vector<ScoredPosition>& positions, float value_scale = 0)
        : positions(positions), value_scale(value_scale) {
        std::vector<Othello::Input> all;
        for (const ScoredPosition& p : positions) all.push_back(p.input);
        to_device(inputs, all.data(), all.size());
        for (int h = 0; h < H::COUNT; h++) outputs[h] = device<real_t>(size_t(BATCH) * H::OUTPUTS[h]);
    }

    void operator()(const real_t* weights, Statistics statistics, Metrics& metrics) {
        const int all = positions.size(), v = value_head(H{});
        for (int from = 0; from < all; from += BATCH) {
            const int count = std::min(BATCH, all - from);
            net.forward(Mode::PLAY, weights, statistics, inputs + from, count, outputs);
            LAUNCH(blocks_of(count, 128), 128, k_answers<Othello>, H{}, v, outputs[0], outputs[v], count,
                   answers + from);
        }
        std::vector<Evaluation<Othello>> host = to_host(answers, all);
        std::vector<EngineRow> rows;
        for (int i = 0; i < all; i++) {
            if (value_scale) host[i].value = std::tanh(host[i].value / value_scale);
            rows.push_back(engine_row(positions[i], host[i]));
        }
        add_engine_metrics(rows, metrics);
    }

  private:
    static constexpr int BATCH = 512;
    const std::vector<ScoredPosition> positions;
    const float value_scale;
    N net{BATCH, Mode::PLAY};
    Othello::Input* inputs = device<Othello::Input>(positions.size());
    Evaluation<Othello>* answers = device<Evaluation<Othello>>(positions.size());
    real_t* outputs[H::COUNT];
};

// for run()
template <NetworkLike<Othello> N, class H>
OwnMetrics<Othello> engine_score(float value_scale = 0) {
    const std::vector<ScoredPosition> positions = read_engine_set(engine_set_path());
    if (positions.empty()) {
        printf("no engine-labelled positions in %s: training without the engine_ metrics\n", engine_set_path().c_str());
        return nullptr;
    }
    return [positions, value_scale](const EpochEnd<Othello>& end, Metrics& metrics) {
        static EngineScore<N, H> score(positions, value_scale);  // made once, after the first epoch
        score(end.weights, end.statistics, metrics);
    };
}
}  // namespace othello
