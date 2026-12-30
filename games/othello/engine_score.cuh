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
// A network whose value is the final margin it expects, in discs, has these and no engine_value_*:
//
//     engine_margin_value_mse, engine_margin_value_sign    the same two, of tanh(margin / margin_scale)
//     engine_margin_mae     how far the margin is from the best score
//     engine_margin_r       their correlation
//     engine_margin_slope   by how much the margin goes up when the best score does by a disc
//     engine_v1_top1, engine_v1_regret    top1 and regret of the move after which it expects the most
//     engine_v1_pair        of two moves with different scores, how often it expects more after the better
//     engine_v1_dmae        how far what it expects after a move is from the score, both less their mean
//                           over the position's moves
//
// over all positions, and with a suffix over those of a phase (_opening, _midgame, _endgame) or of
// how lopsided they are (_even, _moderate, _lopsided). engine_bucket_top1_* and engine_bucket_mae_*
// are by the best score. The v1 metrics take an evaluation for every move, so they are over the first
// LOOKED_AHEAD positions with a choice of moves: engine_set.py puts those that the JAX runs drew there.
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

enum EngineMetric {
    TOP1, REGRET, EXP_REGRET, RESULT_CHANGE, VALUE_MSE, VALUE_SIGN, MARGIN_VALUE_MSE, MARGIN_VALUE_SIGN, MARGIN_MAE,
    V1_TOP1, V1_REGRET, V1_PAIR, V1_DMAE, ENGINE_METRICS
};
constexpr const char* ENGINE_METRIC_NAMES[] = {
    "top1", "regret", "exp_regret", "result_change", "value_mse", "value_sign", "margin_value_mse", "margin_value_sign",
    "margin_mae", "v1_top1", "v1_regret", "v1_pair", "v1_dmae"};
constexpr int LOOKED_AHEAD = 4096;  // positions whose moves are played, for the v1 metrics

struct EngineRow {  // one position's
    int empties, best;
    double margin;
    struct {
        double sum = 0, weight = 0;  // no weight: the position doesn't count
    } metrics[ENGINE_METRICS];
};

// `after` has the answers to the positions that p's moves lead to, by their squares, or is null
inline EngineRow engine_row(const ScoredPosition& p, const Evaluation<Othello>& answer, float margin_scale,
                            const Evaluation<Othello>* after) {
    constexpr double PLAY_TEMPERATURE = 2;  // of the policy, in games played to win
    auto sign = [](double v) { return (v > 0) - (v < 0); };
    int moves[64], count = 0, best = -64, top = -1;
    for (int a = 0; a < 64; a++) {
        if (p.scores[a] == ScoredPosition::ILLEGAL) continue;
        moves[count++] = a;
        best = std::max(best, int(p.scores[a]));
        if (top < 0 || answer.logits[a] > answer.logits[top]) top = a;
    }
    const int z = sign(best), regret = best - p.scores[top];
    double total = 0, given_up = 0, flat_total = 0, worse = 0;
    for (int i = 0; i < count; i++) {
        const int a = moves[i];
        const double logit = answer.logits[a] - answer.logits[top], flat = exp(logit / PLAY_TEMPERATURE);
        total += exp(logit), given_up += exp(logit) * (best - p.scores[a]);
        flat_total += flat, worse += sign(p.scores[a]) < z ? flat : 0;
    }
    EngineRow row{64 - __builtin_popcountll(p.input.me | p.input.opp), best, answer.value, {}};
    auto& m = row.metrics;
    m[TOP1] = {double(regret == 0), 1};
    m[REGRET] = {double(regret), 1};
    m[EXP_REGRET] = {given_up / total, 1};
    m[RESULT_CHANGE] = {worse / flat_total, 1};
    const double value = margin_scale ? tanh(answer.value / margin_scale) : answer.value;
    m[margin_scale ? MARGIN_VALUE_MSE : VALUE_MSE] = {(value - z) * (value - z), 1};
    m[margin_scale ? MARGIN_VALUE_SIGN : VALUE_SIGN] = {double(z && sign(value) == z), double(z != 0)};
    if (margin_scale) m[MARGIN_MAE] = {fabs(row.margin - best), 1};
    if (!after) return row;

    // what the mover expects after move i, which is minus what the other player does
    auto expects = [&](int i) { return -double(after[i].value); };
    int most = 0, pairs = 0, right = 0;
    double over = 0, off = 0;  // the scores
    for (int i = 0; i < count; i++) {
        if (expects(i) > expects(most)) most = i;
        over += (expects(i) - p.scores[moves[i]]) / count;
    }
    for (int i = 0; i < count; i++) {
        off += fabs(expects(i) - p.scores[moves[i]] - over) / count;
        for (int j = 0; j < count; j++)
            if (p.scores[moves[i]] > p.scores[moves[j]]) pairs++, right += expects(i) > expects(j);
    }
    const int given = best - p.scores[moves[most]];
    m[V1_TOP1] = {double(given == 0), 1};
    m[V1_REGRET] = {double(given), 1};
    m[V1_PAIR] = {double(right), double(pairs)};
    m[V1_DMAE] = {off, 1};
    return row;
}

inline void add_engine_metrics(const std::vector<EngineRow>& rows, Metrics& metrics) {
    auto add = [&](const std::string& name, int metric, auto counts) {
        double sum = 0, weight = 0;
        for (const EngineRow& r : rows)
            if (counts(r)) sum += r.metrics[metric].sum, weight += r.metrics[metric].weight;
        if (weight) metrics["engine_" + name] = sum / weight;
    };
    auto add_all = [&](const std::string& group, auto counts) {
        for (int m = 0; m < ENGINE_METRICS; m++) add(ENGINE_METRIC_NAMES[m] + group, m, counts);
        double n = 0, x = 0, y = 0, xx = 0, xy = 0, yy = 0;  // the best scores and the margins
        for (const EngineRow& r : rows)
            if (counts(r) && r.metrics[MARGIN_MAE].weight)
                n++, x += r.best, y += r.margin, xx += r.best * r.best, xy += r.best * r.margin, yy += r.margin * r.margin;
        if (!n) return;
        const double both = n * xy - x * y, of_x = n * xx - x * x, of_y = n * yy - y * y;
        metrics["engine_margin_r" + group] = of_x > 0 && of_y > 0 ? both / sqrt(of_x * of_y) : 0;
        metrics["engine_margin_slope" + group] = of_x > 0 ? both / of_x : 0;
    };
    struct Range {
        const char* name;
        int least, most;
    };
    add_all("", [](const EngineRow&) { return true; });
    for (const Range& g : {Range{"_opening", 40, 52}, {"_midgame", 25, 39}, {"_endgame", 1, 24}})
        add_all(g.name, [&](const EngineRow& r) { return r.empties >= g.least && r.empties <= g.most; });
    for (const Range& g : {Range{"_even", 0, 2}, {"_moderate", 3, 8}, {"_lopsided", 9, 64}})
        add_all(g.name, [&](const EngineRow& r) { return abs(r.best) >= g.least && abs(r.best) <= g.most; });
    for (const Range& g : {Range{"loss_17p", -64, -17}, {"loss_11_16", -16, -11}, {"loss_7_10", -10, -7},
                           {"loss_3_6", -6, -3}, {"even_2", -2, 2}, {"win_3_6", 3, 6}, {"win_7_10", 7, 10},
                           {"win_11_16", 11, 16}, {"win_17p", 17, 64}}) {
        auto counts = [&](const EngineRow& r) { return r.best >= g.least && r.best <= g.most; };
        add(std::string("bucket_top1_") + g.name, TOP1, counts);
        add(std::string("bucket_mae_") + g.name, MARGIN_MAE, counts);
    }
}

// A network's score. Metrics of another head's go beside those above, from its `outputs`. If its value
// is the margin it expects, margin_scale says how many discs count as a clear win; else it is 0
template <NetworkLike<Othello> N, class H>
class EngineScore {
  public:
    explicit EngineScore(const std::vector<ScoredPosition>& positions, float margin_scale = 0)
        : positions(positions), margin_scale(margin_scale), after(positions.size()) {
        for (const ScoredPosition& p : positions) all.push_back(p.input);
        for (size_t i = 0, ahead = 0; margin_scale && i < positions.size() && ahead < LOOKED_AHEAD; i++) {
            const Othello::State from = Othello::position(positions[i].input.me, positions[i].input.opp, 0);
            if (__builtin_popcountll(from.moves) < 2) continue;
            after[i] = all.size(), ahead++;
            for (int a = 0; a < 64; a++) {
                Othello::State to = from;
                if (Othello::legal(from, a)) Othello::play(to, a), all.push_back(Othello::input(to));
            }
        }
        inputs = device<Othello::Input>(all.size()), answers = device<Evaluation<Othello>>(all.size());
        to_device(inputs, all.data(), all.size());
        for (int h = 0; h < H::COUNT; h++) outputs[h] = device<real_t>(size_t(BATCH) * H::OUTPUTS[h]);
    }

    void operator()(const real_t* weights, Statistics statistics, Metrics& metrics) {
        const int size = all.size(), v = value_head(H{});
        for (int from = 0; from < size; from += BATCH) {
            const int count = std::min(BATCH, size - from);
            net.forward(Mode::PLAY, weights, statistics, inputs + from, count, outputs);
            LAUNCH(blocks_of(count, 128), 128, k_answers<Othello>, H{}, v, outputs[0], outputs[v], count,
                   answers + from);
        }
        const std::vector<Evaluation<Othello>> host = to_host(answers, size);
        std::vector<EngineRow> rows;
        for (size_t i = 0; i < positions.size(); i++)
            rows.push_back(engine_row(positions[i], host[i], margin_scale, after[i] ? &host[after[i]] : nullptr));
        add_engine_metrics(rows, metrics);
    }

  private:
    static constexpr int BATCH = 512;
    const std::vector<ScoredPosition> positions;
    const float margin_scale;
    std::vector<Othello::Input> all;  // the positions, then those their moves lead to
    std::vector<int> after;           // where in `all` a position's are, or 0
    N net{BATCH, Mode::PLAY};
    Othello::Input* inputs;
    Evaluation<Othello>* answers;
    real_t* outputs[H::COUNT];
};

// for run()
template <NetworkLike<Othello> N, class H>
OwnMetrics<Othello> engine_score(float margin_scale = 0) {
    const std::vector<ScoredPosition> positions = read_engine_set(engine_set_path());
    if (positions.empty()) {
        printf("no engine-labelled positions in %s: training without the engine_ metrics\n", engine_set_path().c_str());
        return nullptr;
    }
    return [positions, margin_scale](const EpochEnd<Othello>& end, Metrics& metrics) {
        static EngineScore<N, H> score(positions, margin_scale);  // made once, after the first epoch
        score(end.weights, end.statistics, metrics);
    };
}
}  // namespace othello
