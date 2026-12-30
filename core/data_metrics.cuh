// What an epoch's new positions are like, so that a change of self-play's settings, or what goes wrong
// in it, shows in what it makes. The metrics are those of the JAX runs, so that runs compare:
//
//     data_target_entropy    of the policies to learn: how sharp they are
//     data_target_prior_kl   from the network's policy to them: how far the search moved it, which is
//                            what a position can still teach
//     data_top_move_change   how often their likeliest move isn't the network's
//     data_label_value_mse   (the search's value - the result)^2
//     data_decided_share     how often the search's value is past +-0.9
//     data_value_bias        the network's value - the result
//
// over all positions, and with a suffix over each group the game names (HasGroups in game.h). If fast searches
// were picked to go on (selfplay.cuh), also over their positions, with _picked, and over the others, with _by_chance. Values are
// for the player to move, from -1 to 1. A metric that no position counts for is left out.
#pragma once
#include <array>
#include <cmath>
#include <string>
#include <vector>

#include "files.h"
#include "search.cuh"

// The network's answers to any number of positions, without a search
template <GameLike G, NetworkLike<G> N, class H>
class Answers {
  public:
    Answers() {
        for (int h = 0; h < H::COUNT; h++) outputs[h] = device<real_t>(size_t(BATCH) * H::OUTPUTS[h]);
    }
    std::vector<Evaluation<G>> operator()(const real_t* weights, Statistics statistics,
                                          const std::vector<typename G::Input>& positions) {
        constexpr int v = value_head(H{});
        prepare(net, weights);
        std::vector<Evaluation<G>> all;
        for (size_t from = 0; from < positions.size(); from += BATCH) {
            const int count = std::min<size_t>(BATCH, positions.size() - from);
            to_device(inputs, &positions[from], count);
            const GpuWork work;
            net.forward(Mode::PLAY, weights, statistics, inputs, count, outputs);
            LAUNCH(blocks_of(count * ANSWER_LANES, 256), 256, (k_answers<G>), H{}, v, outputs[0], outputs[v], count,
                   answers);
            const std::vector<Evaluation<G>> some = to_host(answers, count);
            all.insert(all.end(), some.begin(), some.end());
        }
        return all;
    }

  private:
    static constexpr int BATCH = 512;
    N net{BATCH, Mode::PLAY};
    typename G::Input* inputs = device<typename G::Input>(BATCH);
    Evaluation<G>* answers = device<Evaluation<G>>(BATCH);
    real_t* outputs[H::COUNT];
};

enum DataMetric {
    TARGET_ENTROPY, TARGET_PRIOR_KL, TOP_MOVE_CHANGE, LABEL_VALUE_MSE, DECIDED_SHARE, VALUE_BIAS, DATA_METRICS
};
constexpr const char* DATA_METRIC_NAMES[] = {"target_entropy",  "target_prior_kl", "top_move_change",
                                             "label_value_mse", "decided_share",   "value_bias"};
using DataRow = std::array<double, DATA_METRICS>;  // one position's; NaN where it doesn't count

// `logits` and `value` are the network's, and `searched` the search's value, NaN if it isn't known
template <GameLike G>
DataRow data_row(const Sample<G>& s, const float* logits, double value, double searched) {
    // of the network's policy, spread evenly: a move it all but rules out, but the search didn't, costs a
    // finite amount
    constexpr double SPREAD = 1e-3, DECIDED = 0.9;
    int legal = 0, top = -1, likeliest = 0;  // the network's move and the search's
    for (int a = 0; a < G::ACTIONS; a++) {
        if (s.policy[a] > s.policy[likeliest]) likeliest = a;
        if (!s.is_legal(a)) continue;
        legal++;
        if (top < 0 || logits[a] > logits[top]) top = a;
    }
    double total = 0, entropy = 0, cross = 0;
    for (int a = 0; a < G::ACTIONS; a++)
        if (s.is_legal(a)) total += exp(double(logits[a]) - logits[top]);
    for (int a = 0; a < G::ACTIONS; a++) {
        const double p = s.policy[a];
        if (!(p > 0)) continue;
        entropy -= p * log(p);
        cross -= p * log((1 - SPREAD) * exp(double(logits[a]) - logits[top]) / total + SPREAD / legal);
    }
    DataRow row;
    row[TARGET_ENTROPY] = entropy;
    row[TARGET_PRIOR_KL] = cross - entropy;
    row[TOP_MOVE_CHANGE] = top != likeliest;
    row[LABEL_VALUE_MSE] = (searched - s.result) * (searched - s.result);
    row[DECIDED_SHARE] = std::isnan(searched) ? NAN : fabs(searched) > DECIDED;
    row[VALUE_BIAS] = value - s.result;
    return row;
}

template <GameLike G, NetworkLike<G> N, class H>
class DataMetrics {
  public:
    static constexpr int MOST = 4096;  // positions looked at, drawn by `random`

    // `weights` are those self-play uses now. Positions from other machines may be of slightly older ones
    void operator()(const std::vector<Sample<G>>& made, const real_t* weights, Statistics statistics, Random random,
                    Metrics& metrics) {
        // One from each of as many equal parts: those of a game are side by side
        const size_t count = std::min<size_t>(MOST, made.size());
        std::vector<const Sample<G>*> drawn;
        std::vector<typename G::Input> inputs;
        for (size_t i = 0; i < count; i++) {
            const size_t from = i * made.size() / count, to = (i + 1) * made.size() / count;
            drawn.push_back(&made[from + random.below(to - from)]);
            inputs.push_back(drawn.back()->input);
        }
        const std::vector<Evaluation<G>> found = answers(weights, statistics, inputs);
        std::vector<DataRow> rows;
        for (size_t i = 0; i < count; i++)
            rows.push_back(data_row(*drawn[i], found[i].logits, as_result(H{}, value_head(H{}), found[i].value),
                                    as_result(H{}, value_head(H{}), drawn[i]->search_value)));
        auto add = [&](const std::string& group, auto counts) {
            for (int m = 0; m < DATA_METRICS; m++) {
                double sum = 0;
                int n = 0;
                for (size_t i = 0; i < count; i++)
                    if (!std::isnan(rows[i][m]) && counts(*drawn[i])) sum += rows[i][m], n++;
                if (n) metrics[std::string("data_") + DATA_METRIC_NAMES[m] + group] = sum / n;
            }
        };
        add("", [](const Sample<G>&) { return true; });
        if (std::any_of(drawn.begin(), drawn.end(), [](const Sample<G>* s) { return s->picked; }))
            add("_picked", [](const Sample<G>& s) { return s.picked; }), add("_by_chance", [](const Sample<G>& s) { return !s.picked; });
        if constexpr (HasGroups<G>)
            for (int g = 0; g < int(std::size(G::GROUPS)); g++)
                add(std::string("_") + G::GROUPS[g], [&](const Sample<G>& s) { return G::in_group(s.input, g); });
    }

  private:
    Answers<G, N, H> answers;
};
