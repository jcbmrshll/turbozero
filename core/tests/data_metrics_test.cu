// What self-play's positions are like: a position done by hand, then which positions count where.
#include "../checks.cuh"
#include "../data_metrics.cuh"
#include "toy/game.h"

namespace {
struct Grouped : Nim {
    static constexpr const char* GROUPS[] = {"level", "small", "none"};
    static bool in_group(const Input& x, int group) {
        return group == 0 ? x.piles[0] == x.piles[1] : group == 1 && x.piles[0] + x.piles[1] < 5;
    }
};
struct Points {  // a value in other units
    static constexpr const char* NAME = "points";
    static constexpr int OUTPUTS = 1;
    HD static real_t value(const real_t* out) { return *out; }
    static float outcome(const Nim::State& end, int player) { return 8 * Nim::result(end, player); }
    static constexpr float MOST = 8;
    static float as_result(float points) { return points / 8; }
};
struct Unused {
    static constexpr const char* NAME = "unused";
    static constexpr int OUTPUTS = 2;
};

// the policy goes up with the move's number, more so if the second pile is large; the points are the first pile's
__global__ void k_told(const Nim::Input* x, int count, const real_t* weight, real_t* policy, real_t* points) {
    const int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= count) return;
    for (int a = 0; a < Nim::ACTIONS; a++) policy[n * Nim::ACTIONS + a] = *weight * a * x[n].piles[1] / 8;
    points[n] = *weight * x[n].piles[0];
}
struct Told {
    static constexpr int STATISTICS = 0;
    static std::vector<Param> params() { return {{"w", 0, {1}}}; }
    Told(int, Mode) {}
    void forward(Mode, const real_t* weights, Statistics, const Nim::Input* x, int count, real_t* const* outputs) {
        LAUNCH(blocks_of(count, 64), 64, k_told, x, count, weights, outputs[0], outputs[2]);
    }
    void backward(const real_t*, const Nim::Input*, int, const real_t* const*, real_t*) {}
};
using ToldHeads = Heads<Policy<Grouped>, Unused, Points>;
constexpr real_t WEIGHT = 0.5f;

void check_row(Report& report) {
    // three legal moves the network gives 1/2, 1/4 and 1/4, and one that isn't legal, which it likes best
    const float logits[] = {logf(2), 0, 0, 9, -9, 0};
    Sample<Nim> s{};
    s.legal[0] = 0b000111, s.policy[1] = 0.75f, s.policy[2] = 0.25f, s.result = -1;
    auto off = [&](const DataRow& row, const DataRow& want) {
        double off = 0;
        for (int m = 0; m < DATA_METRICS; m++)
            off += std::isnan(want[m]) ? !std::isnan(row[m]) : fabs(row[m] - want[m]);
        return off;
    };
    report("a position by hand, off by", off(data_row(s, logits, 0.5, -0.95), {0.5623351, 0.8236259, 1, 0.0025, 1, 1.5}), 1e-6);
    report("one whose search's value isn't known", off(data_row(s, logits, 0.5, NAN), {0.5623351, 0.8236259, 1, NAN, NAN, 1.5}), 1e-6);
    s.policy[0] = 0.8f, s.policy[1] = 0.2f, s.policy[2] = 0;
    const DataRow row = data_row(s, logits, 0, 0.89);
    report("the network's own move, or a value of 0.89, taken for others", row[TOP_MOVE_CHANGE] + row[DECIDED_SHARE]);
    const float sure[] = {1000, 0, 0, 0, 0, 0};  // of a move the search never chose
    s.policy[0] = 0, s.policy[1] = 1;
    report("against a policy that rules the move out", fabs(data_row(s, sure, 0, 0)[TARGET_PRIOR_KL] - 8.0063676), 1e-6);
}

void check_groups(Report& report, DataMetrics<Grouped, Told, ToldHeads>& measure, const real_t* weights) {
    Random random{3};
    std::vector<Sample<Grouped>> made = random_samples<Grouped>(random, 1300);  // three batches, the last not full
    for (size_t i = 0; i < made.size(); i++) made[i].search_value = i % 3 ? 8 * random.uniform() : NAN, made[i].picked = i % 5 < 2 ? i % 5 + 1 : 0;
    Metrics metrics;
    measure(made, weights, {}, Random{1}, metrics);
    int count = 0;
    const char* names[] = {"", "_level", "_small", "_none", "_picked", "_by_chance"};
    for (int g = -1; g < 5; g++) {
        double sums[DATA_METRICS] = {}, counts[DATA_METRICS] = {};
        for (const auto& s : made) {
            if (g >= 3 ? (g == 3) != (s.picked > 0) : g >= 0 && !Grouped::in_group(s.input, g)) continue;
            float logits[Nim::ACTIONS];
            for (int a = 0; a < Nim::ACTIONS; a++) logits[a] = WEIGHT * a * s.input.piles[1] / 8;
            const DataRow row = data_row(s, logits, WEIGHT * s.input.piles[0] / 8, s.search_value / 8);
            for (int m = 0; m < DATA_METRICS; m++)
                if (!std::isnan(row[m])) sums[m] += row[m], counts[m]++;
        }
        for (int m = 0; m < DATA_METRICS; m++) {
            const std::string name = std::string("data_") + DATA_METRIC_NAMES[m] + names[g + 1];
            if (counts[m]) report(name, metrics.count(name) ? fabs(metrics[name] - sums[m] / counts[m]) : NAN, 1e-6), count++;
        }
    }
    report("metrics of a group without positions, or not 30 others", metrics.size() != 30 || count != 30);
    metrics.clear();
    measure({}, weights, {}, Random{1}, metrics);
    report("metrics of no positions", metrics.size());
}

// of more positions than are looked at, some from everywhere
void check_drawn(Report& report, DataMetrics<Grouped, Told, ToldHeads>& measure, const real_t* weights) {
    Random random{5};
    std::vector<Sample<Grouped>> made;
    for (const auto& s : random_samples<Grouped>(random, 64)) made.insert(made.end(), 2 * measure.MOST / 64, s);
    auto share = [&](uint64_t seed, auto decided) {
        for (size_t i = 0; i < made.size(); i++) made[i].search_value = decided(i) ? 8 : 0;
        Metrics metrics;
        measure(made, weights, {}, Random{seed}, metrics);
        return metrics.at("data_decided_share");
    };
    const double half = share(1, [&](size_t i) { return i < made.size() / 2; });
    report("positions of the first half, other than half of those drawn", fabs(half - 0.5));
    auto even = [](size_t i) { return i % 2 == 0; };
    const double one = share(1, even), other = share(2, even);
    report("every other position, not half of them by", fabs(one - 0.5), 4.5 * 0.5 / sqrt(measure.MOST));
    report("another draw is the same, or the same one isn't", one == other || one != share(1, even));
}
}  // namespace

int main() {
    Report report;
    real_t* weights = device<real_t>(1);
    to_device(weights, &WEIGHT, 1);
    DataMetrics<Grouped, Told, ToldHeads> measure;
    check_row(report), check_groups(report, measure, weights), check_drawn(report, measure, weights);
    if (report.failures.empty()) puts("all checks passed");
    else printf("%zu checks FAILED\n", report.failures.size());
    return !report.failures.empty();
}
