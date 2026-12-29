#include "host.h"

#include <algorithm>
#include <cmath>
#include <string>

uint64_t Random::next() {
    uint64_t z = state += 0x9e3779b97f4a7c15;
    z = (z ^ z >> 30) * 0xbf58476d1ce4e5b9;
    z = (z ^ z >> 27) * 0x94d049bb133111eb;
    return z ^ z >> 31;
}

std::vector<float> initial_params(Random& random) {
    std::vector<float> params(P::size);
    const Tensor* all;
    const int count = tensors(&all);
    int inputs = 1;
    for (int i = 0; i < count; i++) {
        const Tensor& t = all[i];
        const std::string name = t.name;
        const char kind = name.back();
        const bool normalization = i + 1 < count && kind == 'a';
        // offsets of linear layers follow their weights; those of normalizations their scales
        const bool linear = kind == 'w' || name == "pass.b" || name == "hidden.b" || name == "value_out.b";
        if (kind == 'w') inputs = t.size / t.shape[0];
        const float most = 1 / sqrtf(inputs);
        for (int j = 0; j < t.size; j++) {
            float& p = params[t.offset + j];
            if (linear) p = (2 * random.uniform() - 1) * most;
            else p = normalization && name.find("project") == std::string::npos;
        }
    }
    return params;
}

float average_share(int averaged, float horizon) { return 1 / std::min(horizon, 1 + averaged / 10.f); }

void move_average(std::vector<float>& average, const std::vector<float>& params, float share) {
    const Tensor* all;
    const int count = tensors(&all);
    for (int i = 0; i < count; i++) {
        float* a = &average[all[i].offset];
        const float* p = &params[all[i].offset];
        double moved = 0, wanted = 0;
        for (int j = 0; j < all[i].size; j++) {
            a[j] = (1 - share) * a[j] + share * p[j];
            moved += double(a[j]) * a[j], wanted += double(p[j]) * p[j];
        }
        if (all[i].decayed && moved > 0)
            for (int j = 0; j < all[i].size; j++) a[j] *= float(sqrt(wanted / moved));
    }
}

namespace {
// the discs a move at `sq` flips
uint64_t flips(uint64_t me, uint64_t opp, int sq) {
    uint64_t all = 0;
    for (int d = 0; d < 9; d++) {
        if (d == 4) continue;
        const int dy = d / 3 - 1, dx = d % 3 - 1;
        uint64_t line = 0;
        for (int r = sq / 8 + dy, c = sq % 8 + dx; r >= 0 && r < 8 && c >= 0 && c < 8; r += dy, c += dx) {
            const uint64_t bit = 1ull << (r * 8 + c);
            if (me & bit) all |= line;
            if (!(opp & bit)) break;
            line |= bit;
        }
    }
    return all;
}
}  // namespace

void random_boards(Random& random, int n, std::vector<uint64_t>& me, std::vector<uint64_t>& opp) {
    for (int i = 0; i < n; i++) {
        uint64_t m = 1ull << 28 | 1ull << 35, o = 1ull << 27 | 1ull << 36;
        for (int plies = random.below(49), passed = 0; plies > 0 && passed < 2;) {
            int moves[64], count = 0;
            for (int sq = 0; sq < 64; sq++)
                if (!((m | o) >> sq & 1) && flips(m, o, sq)) moves[count++] = sq;
            if (count) {
                const int sq = moves[random.below(count)];
                const uint64_t f = flips(m, o, sq);
                m |= f | 1ull << sq, o &= ~f;
                plies--;
            }
            passed = count ? 0 : passed + 1;
            std::swap(m, o);
        }
        me.push_back(m), opp.push_back(o);
    }
}

HostPositions unpack(const SelfplaySample* samples, int n) {
    const size_t rows = n;
    HostPositions p{std::vector<uint64_t>(rows), std::vector<uint64_t>(rows),        std::vector<uint64_t>(rows),
                    std::vector<uint8_t>(rows),  std::vector<float>(rows * ACTIONS), std::vector<float>(rows)};
    for (int i = 0; i < n; i++) {
        const SelfplaySample& x = samples[i];
        p.me[i] = x.me, p.opp[i] = x.opp, p.legal[i] = x.legal, p.pass[i] = x.legal_pass != 0, p.value[i] = x.outcome;
        auto allowed = [&](int a) { return a < 64 ? x.legal >> a & 1 : uint64_t(p.pass[i]); };
        float total = 0, count = 0;
        for (int a = 0; a < ACTIONS; a++)
            if (allowed(a)) total += x.visits[a], count++;
        for (int a = 0; a < ACTIONS; a++)
            if (allowed(a)) p.policy[size_t(i) * ACTIONS + a] = total > 0 ? x.visits[a] / total : 1 / count;
    }
    return p;
}

void Sampler::sample(Random& random, int size, int count, int* out) {
    if (++mark == 0) std::fill(marks.begin(), marks.end(), 0), mark = 1;
    for (int i = 0; i < count;) {
        const int n = random.below(size);
        if (marks[n] == mark) continue;
        marks[n] = mark;
        out[i++] = n;
    }
}

void Ratio::trained(int more) {
    steps += more;
    credit = std::min(credit - more * batch / passes, most);
}
