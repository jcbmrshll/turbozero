// The training step on Nim, against the same arithmetic on the host.
#include "../checks.cuh"
#include "../trainer.cuh"

#include <algorithm>
#include <cmath>
#include <cstring>

#include "toy/toy.cuh"

namespace {
// the toy's own head, but one that can learn a share of the search's value
struct Learning : Length {
    __device__ static real_t loss(const real_t* out, const Sample<Nim>& s, real_t* grad, real_t share = 0) {
        *grad = *out - (1 - share) * s.labels[0] - (share ? share * s.search_value : 0);
        return *grad * *grad / 2;
    }
};
using TestHeads = Heads<Policy<Nim>, Value<Nim>, Learning>;
constexpr int BATCH = 300, BATCHES = 8, HEADS = TestHeads::COUNT, STATISTICS = GameNetwork::STATISTICS;
constexpr bool DOUBLE = sizeof(real_t) == 8;

// Nim's network with the normalization's scale frozen, which still takes no weight decay, and the
// outputs' weights taking the other one
struct Network : GameNetwork {
    using GameNetwork::GameNetwork;
    static std::vector<Param> params() {
        std::vector<Param> params = GameNetwork::params();
        params[1].frozen = true, params[1].decay = Decay::WEIGHT, params[3].decay = Decay::HEAD;
        return params;
    }
};
using NimTrainer = Trainer<Game, Network, TestHeads>;

int failed = 0;
void report(const char* what, double off, double most) {
    const bool ok = off <= most;  // false for a NaN
    failed += !ok;
    printf("%-55s %.2e, at most %.0e%s\n", what, off, most, ok ? "" : "   FAILED");
}

// the largest difference, as a share of the largest number
template <class A>
double off_by(const std::vector<A>& got, const std::vector<double>& want) {
    double off = 0, most = 0;
    for (size_t i = 0; i < want.size(); i++) {
        off = checks::worse(off, fabs(got[i] - want[i]));
        most = checks::worse(most, fabs(want[i]));
    }
    return off / most;
}

// positions with one right answer for each head: a move that wins if there is one, who wins, and
// a third of the counters left
std::vector<Sample<Nim>> positions(Random& random, int count) {
    std::vector<Sample<Nim>> samples(count);
    for (Sample<Nim>& s : samples) {
        const Nim::State at = Nim::start(random);
        s.input = Nim::input(at);
        int best = -1;
        for (int a = Nim::ACTIONS - 1; a >= 0; a--) {
            if (!Nim::legal(at, a)) continue;
            s.legal[a / 8] |= 1 << a % 8;
            Nim::State next = at;
            Nim::play(next, a);
            if (best < 0 || !Nim::wins(next)) best = a;
        }
        s.policy[best] = 1;
        s.result = Nim::wins(at) ? 1 : -1;
        s.labels[0] = (at.piles[0] + at.piles[1]) / 3.f;
        s.moves_to_outcome = samples.size() ? &s - &samples[0] : 0;
        s.moves_to_outcome %= 20, s.search_value = s.moves_to_outcome == 19 ? NAN : s.moves_to_outcome / 4.f;
    }
    return samples;
}

// All that a trainer's state holds, on the host
std::vector<real_t> held(const NimTrainer& t) {
    std::vector<real_t> all;
    for (const real_t* a : {t.state.weights, t.state.mu, t.state.nu})
        for (real_t v : to_host(a, t.size)) all.push_back(v);
    for (const real_t* a : {t.state.running.mean, t.state.running.var})
        for (real_t v : to_host(a, STATISTICS)) all.push_back(v);
    return all;
}
bool same(const std::vector<real_t>& a, const std::vector<real_t>& b) {
    return a.size() == b.size() && !memcmp(a.data(), b.data(), a.size() * sizeof(real_t));
}

// AdamW and the running statistics in float64 on the host, the losses and gradients straight from
// the network and the heads
struct Plain {
    Network net{BATCH, Mode::TRAIN};
    std::vector<double> weights, mu, nu, mean, var, report;  // what the last step reports
    int steps = 0;

    explicit Plain(const std::vector<real_t>& start)
        : weights(start.begin(), start.end()), mu(start.size()), nu(start.size()), mean(STATISTICS), var(STATISTICS) {}

    // `start`: the trainer's weights before the step, where the gradients are taken
    void step(const std::vector<real_t>& start, const Sample<Nim>* batch, const TrainerSettings& settings,
              double learning_rate) {
        const std::vector<Sample<Nim>> samples = to_host(batch, BATCH);
        std::vector<Nim::Input> x;
        for (const auto& s : samples) x.push_back(s.input);
        auto* inputs = device<Nim::Input>(BATCH);
        to_device(inputs, x.data(), BATCH);
        const int size = weights.size();
        const std::vector<real_t> each(settings.head_weights.begin(), settings.head_weights.end());
        real_t *w = device<real_t>(size), *grads = device<real_t>(size), *gpu_losses = device<real_t>(BATCH * HEADS);
        real_t *outputs[HEADS], *output_grads[HEADS], *head_weights = device<real_t>(HEADS);
        for (int h = 0; h < HEADS; h++)
            for (real_t** a : {outputs, output_grads}) a[h] = device<real_t>(BATCH * TestHeads::OUTPUTS[h]);
        real_t **gpu_outputs = device<real_t*>(HEADS), **gpu_grads = device<real_t*>(HEADS);
        to_device(gpu_outputs, outputs, HEADS), to_device(gpu_grads, output_grads, HEADS);
        to_device(w, start.data(), size), to_device(head_weights, each.data(), HEADS);
        const Statistics normal{device<real_t>(STATISTICS), device<real_t>(STATISTICS)};
        net.forward(Mode::TRAIN, w, normal, inputs, BATCH, outputs);
        auto* share = device<SearchShare>(1);
        to_device(share, &settings.search_share, 1);
        LAUNCH(1, BATCH, k_head_losses, batch, BATCH, TestHeads{}, gpu_outputs, head_weights, share, gpu_grads, gpu_losses);
        net.backward(w, inputs, BATCH, output_grads, grads);

        steps++;
        report.assign(NimTrainer::NUMBERS, 0);
        double *errors = &report[HEADS], *norms = errors + HEADS + 1;
        const std::vector<real_t> lengths = to_host(outputs[2], BATCH);  // the one head with an error
        for (int i = 0; i < BATCH; i++) {
            errors[2] += fabs(lengths[i] - samples[i].labels[0]) / BATCH;
            for (float p : samples[i].policy) errors[HEADS] -= p > 0 ? p * std::log(p) / BATCH : 0;
        }
        const std::vector<real_t> all = to_host(gpu_losses, BATCH * HEADS), g = to_host(grads, size);
        for (int i = 0; i < BATCH * HEADS; i++) report[i % HEADS] += all[i] / BATCH;
        for (const Param& p : Network::params())
            for (int i = p.offset; i < p.offset + p.size() && !p.frozen; i++) {
                norms[trainer::GRAD_NORM] += double(g[i]) * g[i];
                mu[i] = 0.9 * mu[i] + 0.1 * g[i];
                nu[i] = 0.999 * nu[i] + 0.001 * g[i] * g[i];
                const double m = mu[i] / (1 - pow(0.9, steps)), v = nu[i] / (1 - pow(0.999, steps));
                const double decay = p.name == "out.w" ? settings.head_weight_decay : p.decay == Decay::NONE ? 0 : settings.weight_decay;
                const double update = learning_rate * (m / (sqrt(v) + 1e-8) + decay * weights[i]);
                if (p.decay != Decay::NONE) {
                    norms[trainer::WEIGHT_NORM] += weights[i] * weights[i];
                    norms[trainer::UPDATE_NORM] += update * update;
                }
                weights[i] -= update;
            }
        for (int n = 0; n < trainer::NORMS; n++) norms[n] = sqrt(norms[n]);
        const std::vector<real_t> m = to_host(normal.mean, STATISTICS), v = to_host(normal.var, STATISTICS);
        for (int c = 0; c < STATISTICS; c++) {
            mean[c] = settings.momentum * mean[c] + (1 - settings.momentum) * m[c];
            var[c] = settings.momentum * var[c] + (1 - settings.momentum) * v[c];
        }
    }
};

#ifdef __CUDACC__
__global__ void k_wait(int64_t ticks) {
    for (const int64_t from = clock64(); clock64() - from < ticks;) {}
}
#endif
}  // namespace

int main() {
    Random random{1};
    const std::vector<Param> params = Network::params();
    const std::vector<Sample<Nim>> samples = positions(random, BATCH * BATCHES);
    auto* data = device<Sample<Nim>>(samples.size());
    to_device(data, samples.data(), samples.size());
    auto batch = [&](int k) { return data + k % BATCHES * BATCH; };
    const TrainerSettings settings{.batch = BATCH, .weight_decay = 0.01f, .head_weights = {1, 0.5f, 0.1f}};

    const std::vector<real_t> start = initial_weights(params, random);
    double outside = 0, middle = 0, spread = 0;
    for (const Param& p : params)
        for (int i = p.offset; i < p.offset + p.size(); i++) {
            const double from = start[i] - p.constant;
            outside += fabs(from) > p.uniform;
            if (&p == &params[0]) middle += from / p.uniform / p.size(), spread += fabs(from) / p.uniform / p.size();
        }
    report("initial weights outside their range", outside, 0);
    report("their mean, off by", fabs(middle), 0.1);
    report("their mean distance from the middle, off by", fabs(spread - 0.5), 0.05);

    auto trainer = [&] {
        auto* t = new NimTrainer(settings);
        to_device(t->state.weights, start.data(), t->size);
        return t;
    };
    {  // the search's share, by the moves to the outcome
        const SearchShare half{0.5f, 6, 14};
        double off = fabs(SearchShare{}.of(20, 1)) + fabs(half.of(20, NAN));
        const double want[] = {0, 0, 0.0625, 0.25, 0.5, 0.5};
        const int moves[] = {0, 6, 7, 10, 14, 255};
        for (int i = 0; i < 6; i++) off += fabs(half.of(moves[i], 1) - want[i]);
        report("the search's share, off by", off, 0);
    }
    {  // training learns
        NimTrainer& t = *trainer();
        t.step(batch(0), 0.01f);
        const std::vector<double> first = t.read_reports();
        for (int i = 1; i < 300; i++) t.step(batch(i), 0.01f);
        report("steps without a report", 299 - double(t.read_reports().size()) / NimTrainer::NUMBERS, 0);
        for (int i = 0; i < BATCHES; i++) t.step(batch(i), 0.001f);
        const std::vector<double> last = t.read_reports();
        for (int h = 0; h < HEADS; h++) {
            double mean = 0;
            for (int i = 0; i < BATCHES; i++) mean += last[i * NimTrainer::NUMBERS + h] / BATCHES;
            report((std::string(TestHeads::NAMES[h]) + "'s loss after 300 steps, of the first").c_str(), mean / first[h], 0.1);
        }
        const std::vector<real_t> w = to_host(t.state.weights, t.size);
        double moved = 0;
        for (int i = params[1].offset; i < params[1].offset + params[1].size(); i++) moved += w[i] != start[i];
        report("frozen weights that moved", moved, 0);
    }
    {  // the same bits again, and from a copied state
        NimTrainer &a = *trainer(), &b = *trainer(), &c = *trainer();
        for (int i = 0; i < 40; i++) a.step(batch(i), 0.01f), b.step(batch(i), 0.01f);
        report("a second run differs", !same(held(a), held(b)) || a.read_reports() != b.read_reports(), 0);
        NimTrainer& d = *trainer();
        for (int i = 0; i < 20; i++) c.step(batch(i), 0.01f);
        const TrainerState &from = c.state, &to = d.state;
        to_device(to.weights, to_host(from.weights, c.size).data(), c.size);
        to_device(to.mu, to_host(from.mu, c.size).data(), c.size);
        to_device(to.nu, to_host(from.nu, c.size).data(), c.size);
        to_device(to.running.mean, to_host(from.running.mean, STATISTICS).data(), STATISTICS);
        to_device(to.running.var, to_host(from.running.var, STATISTICS).data(), STATISTICS);
        d.state.steps = from.steps;
        for (int i = 20; i < 40; i++) d.step(batch(i), 0.01f);
        report("a run from a copied state differs", !same(held(a), held(d)), 0);
    }
    {  // the formulas. Gradients near AdamW's epsilon at first, which would hide otherwise
        NimTrainer& t = *trainer();
        Plain plain(start);
        std::vector<Sample<Nim>> unsure = samples;  // policies of more than one move
        for (auto& s : unsure)
            for (float& p : s.policy) p = p ? 0.75f : 0.05f;
        to_device(data, unsure.data(), unsure.size());
        std::vector<double> wanted;
        for (int i = 0; i < 6; i++) {
            if (i == 0) t.settings.head_weights = {1e-6f, 5e-7f, 1e-7f};
            if (i == 3) t.settings.head_weights = settings.head_weights, t.settings.weight_decay = 0.25f;
            if (i == 4) t.settings.head_weight_decay = 2, t.settings.search_share.most = 0.5f;
            if (i == 5) t.settings.search_share.none_to = 3;
            plain.step(to_host(t.state.weights, t.size), batch(i), t.settings, 0.01f);
            t.step(batch(i), 0.01f);
            wanted.insert(wanted.end(), plain.report.begin(), plain.report.end());
        }
        const std::vector<double> got = t.read_reports();
        double off = fabs(double(got.size()) - wanted.size());
        for (size_t i = 0; i < std::min(got.size(), wanted.size()); i++)
            off = checks::worse(off, wanted[i] ? fabs(got[i] / wanted[i] - 1) : fabs(got[i]));
        report("a step's losses, errors, entropy and norms, off by", off, 1e-5);
        report("AdamW's weights, off by", off_by(to_host(t.state.weights, t.size), plain.weights), DOUBLE ? 1e-8 : 1e-5);
        report("AdamW's mean gradients, off by", off_by(to_host(t.state.mu, t.size), plain.mu), DOUBLE ? 1e-8 : 1e-4);
        report("AdamW's mean squares, off by", off_by(to_host(t.state.nu, t.size), plain.nu), DOUBLE ? 1e-8 : 1e-4);
        report("running means, off by", off_by(to_host(t.state.running.mean, STATISTICS), plain.mean), DOUBLE ? 1e-8 : 1e-5);
        report("running variances, off by", off_by(to_host(t.state.running.var, STATISTICS), plain.var), DOUBLE ? 1e-8 : 1e-5);

        // the statistics of other weights, in sixteenths, whose sums bfloat16 holds exactly
        std::vector<real_t> other = start;
        for (real_t& w : other) w = round(w * 16) / 16;
        real_t* gpu_other = device<real_t>(t.size);
        to_device(gpu_other, other.data(), t.size);
        const std::vector<real_t> before = held(t);
        const Statistics out{device<real_t>(STATISTICS), device<real_t>(STATISTICS)};
        for (int again = 0; again < 2; again++) {
            t.statistics_begin(gpu_other);
            for (int k = 0; k < BATCHES; k++) t.statistics_add(batch(k));
            t.statistics_finish(out);
        }
        std::vector<double> mean(STATISTICS), var(STATISTICS);
        for (int c = 0; c < STATISTICS; c++) {
            auto hidden = [&](const Sample<Nim>& s) {
                const real_t* w = &other[c * nim::INPUTS];
                return double(w[s.input.piles[0]]) + w[8 + s.input.piles[1]];
            };
            for (const auto& s : samples) mean[c] += hidden(s) / samples.size();
            for (const auto& s : samples) var[c] += pow(hidden(s) - mean[c], 2) / samples.size();
        }
        report("pooled means, off by", off_by(to_host(out.mean, STATISTICS), mean), DOUBLE ? 1e-12 : 1e-5);
        report("pooled variances, off by", off_by(to_host(out.var, STATISTICS), var), DOUBLE ? 1e-12 : 1e-5);
        report("they changed the trainer's state", !same(before, held(t)), 0);
    }
    {  // the average
        std::vector<real_t> average = start, weights = initial_weights(params, random);
        for (real_t& w : weights) w += 0.1f;
        move_average(params, average, weights, 0.25f);
        double off = 0, norms = 0;
        for (const Param& p : params) {
            double moved = 0, wanted = 0, got = 0;
            std::vector<double> want;
            for (int i = p.offset; i < p.offset + p.size(); i++) {
                want.push_back(0.75 * start[i] + 0.25 * weights[i]);
                moved += want.back() * want.back();
                wanted += double(weights[i]) * weights[i], got += double(average[i]) * average[i];
            }
            if (p.decay != Decay::NONE)
                for (double& v : want) v *= sqrt(wanted / moved);
            if (p.decay != Decay::NONE) norms = checks::worse(norms, fabs(sqrt(got / wanted) - 1));
            off = checks::worse(off, off_by(std::vector<real_t>(&average[p.offset], &average[p.offset] + p.size()), want));
        }
        report("the average, off by", off, 1e-6);
        report("its decayed tensors' norms, off by", norms, 1e-6);
    }
#ifdef __CUDACC__
    {  // a step returns while the GPU is busy with what came before
        NimTrainer& t = *trainer();
        t.step(batch(0), 0.01f), t.read_reports();
        const double from = seconds_now();
        LAUNCH(1, 1, k_wait, 100'000'000);
        t.step(batch(1), 0.01f);
        const double returned = seconds_now() - from;
        t.read_reports();
        report("a step's return, of the time the GPU was busy", returned / (seconds_now() - from), 0.2);
    }
#endif
    printf(failed ? "%d checks FAILED\n" : "all checks passed\n", failed);
    return failed != 0;
}
