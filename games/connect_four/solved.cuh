// The network without search against positions solved exactly (solved.txt): its first choice of move
// and its value, for all positions and in groups.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "../../core/gpu.h"
#include "../../core/heads.cuh"
#include "../../core/network.h"
#include "game.h"

namespace connect_four {
constexpr int FULL = -1000;  // the score of a move in a full column

struct Solved {
    ConnectFour::Input input;
    int empty;                             // squares
    std::array<int, COLUMNS> scores;       // of each move, for the player to move
};

inline std::vector<Solved> read_solved(const std::string& path) {  // none if there is no such file
    std::vector<Solved> all;
    std::ifstream file(path);
    Random random;
    for (std::string line; std::getline(file, line);) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream words(line);
        std::string moves, score;
        words >> moves;
        ConnectFour::State s = ConnectFour::start(random);
        auto check = [&](bool ok) { if (!ok) throw std::runtime_error(path + ": not a solved position: " + line); };
        for (char move : moves == "-" ? "" : moves) {
            check(move >= '1' && move <= '7' && !ConnectFour::over(s) && ConnectFour::legal(s, move - '1'));
            ConnectFour::play(s, move - '1');
        }
        Solved solved{ConnectFour::input(s), SQUARES - s.moves, {}};
        for (int a = 0; a < COLUMNS; a++) {
            check(bool(words >> score) && (score == "x") == !ConnectFour::legal(s, a));
            solved.scores[a] = score == "x" ? FULL : std::stoi(score);
        }
        check(!ConnectFour::over(s));
        all.push_back(solved);
    }
    return all;
}

// The metrics, <name>_<metric> of all positions and <name>_<metric>_<group> of each group. `engine`
// goes by the solver's scores, in which a slower win gives something up, `outcome` by win, draw or
// loss alone:
//   top1            how often the likeliest move is one of the best
//   regret          the score that move gives up, and exp_regret, that the policy's average move does
//   result_change   the chance that the policy's move worsens the result
//   value_mse       the value's squared error from the result
//   value_sign      how often its sign is the winner's, where there is one
// `logits` are 7 a position, `values` from -1 to 1
inline void score_solved(const std::vector<Solved>& positions, const std::vector<real_t>& logits,
                         const std::vector<double>& values, std::map<std::string, double>& metrics) {
    auto sign = [](double v) { return (v > 0) - (v < 0); };
    struct Mean {
        double sum = 0, count = 0;
    };
    std::map<std::string, Mean> means;
    for (size_t n = 0; n < positions.size(); n++) {
        const Solved& p = positions[n];
        const real_t* l = &logits[n * COLUMNS];
        int choice = -1, best = FULL, worst = -FULL;
        for (int a = 0; a < COLUMNS; a++) {
            if (p.scores[a] == FULL) continue;
            if (choice < 0 || l[a] > l[choice]) choice = a;
            best = std::max(best, p.scores[a]), worst = std::min(worst, p.scores[a]);
        }
        double total = 0;
        for (int a = 0; a < COLUMNS; a++) total += p.scores[a] == FULL ? 0 : exp(double(l[a]) - l[choice]);

        std::vector<std::string> groups = {"", p.empty > 28 ? "_opening" : p.empty > 14 ? "_midgame" : "_endgame"};
        if (sign(best) != sign(worst)) groups.push_back("_critical");  // the move decides the result
        for (const bool by_outcome : {false, true}) {
            auto given_up = [&](int a) { return by_outcome ? sign(best) - sign(p.scores[a]) : best - p.scores[a]; };
            double expected = 0, change = 0;
            for (int a = 0; a < COLUMNS; a++) {
                if (p.scores[a] == FULL) continue;
                const double chance = exp(double(l[a]) - l[choice]) / total;
                expected += chance * given_up(a), change += chance * (sign(p.scores[a]) < sign(best));
            }
            for (const std::string& group : groups) {
                auto add = [&](const char* metric, double v, bool counts = true) {
                    Mean& m = means[std::string(by_outcome ? "outcome_" : "engine_") + metric + group];
                    if (counts) m.sum += v, m.count++;
                };
                add("top1", given_up(choice) == 0), add("regret", given_up(choice)), add("exp_regret", expected);
                add("result_change", change), add("value_mse", pow(values[n] - sign(best), 2));
                add("value_sign", sign(values[n]) == sign(best), best != 0);
            }
        }
    }
    for (const auto& [name, mean] : means) metrics[name] = mean.sum / std::max(mean.count, 1.0);
}
}  // namespace connect_four

template <NetworkLike<ConnectFour> N>
class SolvedScore {
  public:
    // without the file there is a warning, and no metrics
    explicit SolvedScore(const std::string& path) : positions(connect_four::read_solved(path)) {
        if (positions.empty())
            fprintf(stderr, "no solved positions in %s, so no engine_ and outcome_ metrics: run from the repo's root\n",
                    path.c_str());
        std::vector<ConnectFour::Input> all;
        for (const auto& p : positions) all.push_back(p.input);
        inputs = device<ConnectFour::Input>(all.size());
        to_device(inputs, all.data(), all.size());
    }

    // adds the metrics of a network whose weights and statistics are on the GPU
    void operator()(const real_t* weights, Statistics statistics, std::map<std::string, double>& metrics) {
        prepare(net, weights);
        std::vector<real_t> logits;
        std::vector<double> values;
        for (int at = 0; at < int(positions.size()); at += BATCH) {
            const int count = std::min(BATCH, int(positions.size()) - at);
            net.forward(Mode::PLAY, weights, statistics, inputs + at, count, outputs);
            for (real_t l : to_host(outputs[0], count * ConnectFour::ACTIONS)) logits.push_back(l);
            for (real_t v : to_host(outputs[1], count)) values.push_back(Value<ConnectFour>::value(&v));
        }
        connect_four::score_solved(positions, logits, values, metrics);
    }

  private:
    static constexpr int BATCH = 1024;
    std::vector<connect_four::Solved> positions;
    ConnectFour::Input* inputs;
    N net{BATCH, Mode::PLAY};
    real_t* outputs[2] = {device<real_t>(BATCH * ConnectFour::ACTIONS), device<real_t>(BATCH)};
};
