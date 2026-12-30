// The checks every game gets: its rules, symmetries, gradients, modes and precision. A game's
// test is one line, check_game (core/README.md, "A game's test").
//
// Gradients are compared with the slope of the loss, (loss(w + nudge) - loss(w - nudge)) / 2 nudge.
// A nudge that takes a ReLU or a maximum across its corner gives a wrong slope; then the loss
// also bends, by loss(w + nudge) + loss(w - nudge) - 2 loss(w), about as much as the slope is off.
// A mismatch the bend explains is a corner: it is left out and counted, and many of them fail.
//
// NUDGE is a compromise. All start from the same weights, so if one unit there is right at its corner
// many meet it: with Othello's 4x64 network and 16 positions, over 10% of the nudges through whole
// tensors were off by more than LIMIT with 0 of 10 seeds at a nudge of 2e-6, 2 at 1e-6 and 6 at 5e-7,
// where rounding adds to it. Rounding puts a slope off by about 0.4 of the loss's float64 spacing /
// NUDGE, up to 1.5 or so, whatever the gradient and the nudge: ROUNDING of those are allowed.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <type_traits>
#include <vector>

#include "heads.cuh"
#include "network.h"

struct Report {
    bool quiet = false;
    std::vector<std::string> failures;
    void operator()(const std::string& what, double off, double most = 0) {
        const bool ok = off <= most;  // false for a NaN
        if (!ok) failures.push_back(what);
        if (!quiet) printf("%-60s %.2g, at most %.2g%s\n", what.c_str(), off, most, ok ? "" : "   FAILED");
    }
};

namespace checks {
constexpr double NUDGE = 2e-6, LIMIT = 1e-6;  // of the gradients: relative, a tensor's at a time
constexpr double ROUNDING = 4;  // spacings of the loss, over NUDGE
constexpr double MANY_CORNERS = 0.1;
constexpr int POSITIONS = 16;
// How far outputs may be from float64's, and gradients, relative. Rounding puts a few units on the
// other side of a ReLU, which gradients feel most: in 12x128 bf16's were off by 0.3, float32's by 2e-3
#if defined(PRECISION_FLOAT64)
constexpr double NEAR = 1e-9, NEAR_GRADIENTS = 1e-9;
#elif defined(PRECISION_FLOAT32)
constexpr double NEAR = 1e-4, NEAR_GRADIENTS = 0.02;
#else
constexpr double NEAR = 0.05, NEAR_GRADIENTS = 0.6;
#endif

// the larger of two errors, or NaN if one of them is: std::max can lose it
inline double worse(double a, double b) { return a != a || a > b ? a : b; }
template <class T, class U>
double off_by(const T* got, const U* want, size_t n) {  // relative
    double off = 0, whole = 0;
    for (size_t i = 0; i < n; i++) off += pow(double(got[i]) - want[i], 2), whole += pow(double(want[i]), 2);
    return off == 0 ? 0 : sqrt(off / whole);
}
template <class T>
bool same_bytes(const T& a, const T& b) { return !memcmp(&a, &b, sizeof(T)); }
template <class T>
bool same_bits(const std::vector<T>& a, const std::vector<T>& b) {
    return a.size() == b.size() && !memcmp(a.data(), b.data(), a.size() * sizeof(T));
}

// Random play. The last state is over, unless the rules are broken
template <GameLike G>
struct RandomGame {
    std::vector<typename G::State> states;
    std::vector<int> moves;
};
template <GameLike G>
std::vector<int> legal_moves(const typename G::State& s) {
    std::vector<int> moves;
    for (int a = 0; a < G::ACTIONS; a++)
        if (G::legal(s, a)) moves.push_back(a);
    return moves;
}
template <GameLike G>
RandomGame<G> random_game(Random& random) {
    RandomGame<G> game{{G::start(random)}, {}};
    while (!G::over(game.states.back()) && int(game.moves.size()) < G::MAX_MOVES) {
        const std::vector<int> legal = legal_moves<G>(game.states.back());
        if (legal.empty()) break;
        game.moves.push_back(legal[random.below(legal.size())]);
        auto s = game.states.back();
        G::play(s, game.moves.back());
        game.states.push_back(s);
    }
    return game;
}
}  // namespace checks

// Positions of random play, each from a game of its own, with every field of a Sample
template <GameLike G>
std::vector<Sample<G>> random_samples(Random& random, int count) {
    std::vector<Sample<G>> samples;
    for (int n = 0; n < count; n++) {
        const auto game = checks::random_game<G>(random);
        const auto &at = game.states[random.below(game.moves.size())], &end = game.states.back();
        Sample<G> s{};
        s.input = G::input(at);
        float total = 0;
        for (int a : checks::legal_moves<G>(at)) {
            s.legal[a / 8] |= 1 << a % 8;
            s.policy[a] = random.below(4) ? 1 + random.below(100) : 0;  // a search leaves some unvisited
            total += s.policy[a];
        }
        if (total == 0) total = s.policy[checks::legal_moves<G>(at)[0]] = 1;
        for (float& p : s.policy) p /= total;
        s.result = G::result(end, G::player(at)), s.search_value = NAN;  // which no loss may notice
        G::labels(at, end, s.labels);
        samples.push_back(s);
    }
    return samples;
}

template <GameLike G>
void check_rules(Report& report) {
    static_assert(std::has_unique_object_representations_v<typename G::Input>,
                  "Input is compared as bytes: it can have no padding (name the spare bytes) and no float");
    int stuck = 0, endless = 0, results = 0, players = 0, differ = 0;
    auto labels = [](const typename G::State& at, const typename G::State& end) {
        std::vector<float> out(G::LABELS + 1);
        G::labels(at, end, out.data());
        out[G::LABELS] = G::result(end, 0);
        return out;
    };
    Random random{1};
    for (int n = 0; n < 300; n++) {
        Random same = random;
        const checks::RandomGame<G> game = checks::random_game<G>(random);
        const auto& end = game.states.back();
        if (G::over(end)) {
            const float r = G::result(end, 0);
            results += (r != 0 && fabs(r) != 1) || G::result(end, 1) != -r;
        } else {
            (int(game.moves.size()) < G::MAX_MOVES ? stuck : endless)++;
        }
        const typename G::State first = G::start(same);
        typename G::State s = first;
        for (size_t i = 0; i < game.states.size(); i++) {
            const auto& at = game.states[i];
            if (i) G::play(s, game.moves[i - 1]);
            if (G::over(at) || G::over(s)) {
                differ += G::over(at) != G::over(s) || !checks::same_bits(labels(game.states[0], at), labels(first, s));
                break;
            }
            const int player = G::player(at);
            players += (player != 0 && player != 1) || (i && player == G::player(game.states[i - 1]));
            differ += player != G::player(s) || checks::legal_moves<G>(at) != checks::legal_moves<G>(s) ||
                      !checks::same_bytes(G::input(at), G::input(s));
        }
    }
    report("rules: games stuck without a legal move", stuck);
    report("rules: games longer than MAX_MOVES", endless);
    report("rules: results not 1, 0 or -1, or not opposite", results);
    report("rules: moves that don't pass the turn to the other player", players);
    report("rules: positions that differ when replayed", differ);
}

namespace checks {
template <GameLike G>
struct Turned {
    typename G::Input input;
    float labels[G::LABELS ? G::LABELS : 1];
    int action;
};
// sample n and move n % ACTIONS by symmetry k
template <GameLike G>
HD Turned<G> turned(const Sample<G>* samples, int n, int k) {
    Turned<G> t{};
    t.input = G::turn(samples[n].input, k), t.action = G::turn_action(n % G::ACTIONS, k);
    G::turn_labels(samples[n].labels, k, t.labels);
    return t;
}
template <GameLike G>
__global__ void k_turned(const Sample<G>* samples, int count, Turned<G>* out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count * G::SYMMETRIES) out[i] = turned<G>(samples, i / G::SYMMETRIES, i % G::SYMMETRIES);
}
template <GameLike G>
bool same(const Turned<G>& a, const Turned<G>& b) {
    return same_bytes(a.input, b.input) && a.action == b.action &&
           !memcmp(a.labels, b.labels, G::LABELS * sizeof(float));
}

// Whether a random game from s and its moves turned by k from t, which is s turned, stay so
template <GameLike G>
bool play_alike(const typename G::State& s0, const typename G::State& t0, int k, Random& random) {
    auto s = s0, t = t0;
    while (!G::over(s) && !G::over(t)) {
        if (!same_bytes(G::turn(G::input(s), k), G::input(t))) return false;
        for (int a = 0; a < G::ACTIONS; a++)
            if (G::legal(s, a) != G::legal(t, G::turn_action(a, k))) return false;
        const std::vector<int> legal = legal_moves<G>(s);
        const int a = legal[random.below(legal.size())];
        G::play(s, a), G::play(t, G::turn_action(a, k));
    }
    if (G::over(s) != G::over(t) || G::result(s, G::player(s0)) != G::result(t, G::player(t0))) return false;
    float labels[G::LABELS + 1], turned_labels[G::LABELS + 1], want[G::LABELS + 1];
    G::labels(s0, s, labels), G::labels(t0, t, want);
    G::turn_labels(labels, k, turned_labels);
    return !memcmp(turned_labels, want, G::LABELS * sizeof(float));
}
}  // namespace checks

// Turning is checked against the rules where a turned position is itself met in random play: a
// State can't be made from an Input. Returns how many symmetries were
template <GameLike G>
int check_symmetries(Report& report) {
    using namespace checks;
    constexpr int COUNT = 256, S = G::SYMMETRIES;
    Random random{2};
    const std::vector<Sample<G>> samples = random_samples<G>(random, COUNT);

    int moved = 0, lost = 0;
    for (int n = 0; n < COUNT; n++) {
        const Turned<G> t = turned<G>(samples.data(), n, 0);
        moved += !same_bytes(t.input, samples[n].input) || t.action != n % G::ACTIONS ||
                 memcmp(t.labels, samples[n].labels, G::LABELS * sizeof(float));
    }
    report("symmetries: number 0 changes something", moved);
    for (int k = 0; k < S; k++) {
        std::vector<bool> hit(G::ACTIONS);
        for (int a = 0; a < G::ACTIONS; a++) {
            const int b = G::turn_action(a, k);
            if (b < 0 || b >= G::ACTIONS || hit[b]) lost++;
            else hit[b] = true;
        }
    }
    report("symmetries: moves turned onto another's place or none", lost);
    if (lost) return 0;

    // turning by j and then k is one of the symmetries, the same for inputs, moves and labels
    int open = 0;
    for (int jk = 0; jk < S * S; jk++) {
        bool found = false;
        for (int m = 0; m < S && !found; m++) {
            found = true;
            for (int n = 0; n < COUNT && found; n++) {
                Turned<G> t = turned<G>(samples.data(), n, jk / S), twice = t;
                twice.input = G::turn(t.input, jk % S), twice.action = G::turn_action(t.action, jk % S);
                G::turn_labels(t.labels, jk % S, twice.labels);
                found = same<G>(twice, turned<G>(samples.data(), n, m));
            }
        }
        open += !found;
    }
    report("symmetries: pairs that don't make a third", open);

    auto* on_gpu = device<Sample<G>>(COUNT);
    auto* out = device<Turned<G>>(COUNT * S);
    to_device(on_gpu, samples.data(), COUNT);
    LAUNCH(blocks_of(COUNT * S, 64), 64, k_turned<G>, on_gpu, COUNT, out);
    const std::vector<Turned<G>> gpu = to_host(out, COUNT * S);
    int differ = 0;
    for (int i = 0; i < COUNT * S; i++) differ += !same<G>(gpu[i], turned<G>(samples.data(), i / S, i % S));
    report("symmetries: the GPU's answers that differ from the CPU's", differ);

    // positions met in play, by their move number and input
    auto key = [](size_t move, const typename G::Input& x) {
        return std::to_string(move) + ' ' + std::string(reinterpret_cast<const char*>(&x), sizeof x);
    };
    std::map<std::string, typename G::State> met;
    std::vector<RandomGame<G>> games;
    for (int n = 0; n < 200; n++) {
        games.push_back(random_game<G>(random));
        for (size_t i = 0; i < games[n].moves.size(); i++)
            met.emplace(key(i, G::input(games[n].states[i])), games[n].states[i]);
    }
    int seen = 0, wrong = 0;
    for (int k = 0; k < S; k++) {
        int pairs = 0;
        for (const RandomGame<G>& game : games)
            for (size_t i = 0; i < game.moves.size() && pairs < 200; i++) {
                const auto turned = met.find(key(i, G::turn(G::input(game.states[i]), k)));
                if (turned == met.end()) continue;
                pairs++, wrong += !play_alike<G>(game.states[i], turned->second, k, random);
            }
        seen += pairs > 0;
    }
    report("symmetries: turned games that go otherwise (" + std::to_string(seen) + " of " + std::to_string(S) +
               " symmetries seen in play)", wrong);
    return seen;
}

namespace checks {
// Slopes against the gradients written by hand, for one tensor or head
struct Slopes {
    double off = 0, whole = 0;
    int nudges = 0, corners = 0;
    // `typical`: a gradient's usual size here
    void add(double up, double middle, double down, double gradient, double typical) {
        const double slope = (up - down) / (2 * NUDGE), bend = fabs(up + down - 2 * middle) / (2 * NUDGE);
        double miss = fabs(slope - gradient);  // NaN if the gradient is
        if (miss <= ROUNDING * 0x1p-52 * fabs(middle) / NUDGE) miss = 0;
        nudges++;
        if (miss > LIMIT * typical && bend > miss / 2) {
            corners++;
            return;
        }
        off += miss * miss, whole += slope * slope;
    }
    // NaN if nothing moved the loss, or corners hid most of it
    double relative() const { return 2 * corners > nudges ? NAN : sqrt(off / whole); }
};
struct Tensors {  // all of them: the worst is named, and each that fails
    double worst = -1;
    int nudges = 0, corners = 0, failed = 0;
    std::string name;
    void add(Report& report, const std::string& what, const std::string& tensor, const Slopes& s) {
        nudges += s.nudges, corners += s.corners;
        const double off = s.relative();
        if (!(off <= LIMIT)) failed++, report(what + " of " + tensor, off, LIMIT);
        else if (off > worst) worst = off, name = tensor;
    }
    void finish(Report& report, const std::string& what) {
        if (!failed) report(what + ", worst of " + name, worst, LIMIT);
        report(what + ": share of " + std::to_string(nudges) + " nudges that met a corner (try another seed?)",
               double(corners) / nudges, MANY_CORNERS);
    }
};

template <class H, class T>
struct Arrays {  // one for each head, `count` positions long
    T* host[H::COUNT];
    T** gpu = device<T*>(H::COUNT);
    explicit Arrays(int count) {
        for (int h = 0; h < H::COUNT; h++) host[h] = device<T>(size_t(count) * H::OUTPUTS[h]);
        to_device(gpu, host, H::COUNT);
    }
};

// Everything a network and its heads need to run on random positions with random weights
template <GameLike G, class H>
struct Bench {
    int count;
    Sample<G>* samples;
    typename G::Input* inputs;
    Arrays<H, real_t> outputs, output_grads;
    real_t *head_weights = device<real_t>(H::COUNT), *losses;
    double each[H::COUNT];  // the heads' weights
    SearchShare* no_share = device<SearchShare>(1);

    Bench(int count, Random& random)
        : count(count), samples(device<Sample<G>>(count)), inputs(device<typename G::Input>(count)),
          outputs(count), output_grads(count), losses(device<real_t>(size_t(count) * H::COUNT)) {
        std::vector<Sample<G>> made = random_samples<G>(random, count);
        for (Sample<G>& s : made)  // a move that is only ever legal alone would have no gradient
            for (int a = 0; a < G::ACTIONS; a++) s.legal[a / 8] |= random.below(2) << a % 8;
        std::vector<typename G::Input> x;
        for (const Sample<G>& s : made) x.push_back(s.input);
        to_device(samples, made.data(), count), to_device(inputs, x.data(), count);
        for (int h = 0; h < H::COUNT; h++) weigh(h, 1 / (1 + 0.5 * h));  // a swap shows
    }
    void weigh(int h, double weight) {
        const real_t w = each[h] = weight;
        to_device(head_weights + h, &w, 1);
    }
    void run_heads(int count) {
        LAUNCH(blocks_of(count, 64), 64, k_head_losses, samples, count, H{}, outputs.gpu, head_weights,
               no_share, output_grads.gpu, losses);
    }
};

template <class Head>
__global__ void k_values(const real_t* out, int count, real_t* values) {
    const int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n < count) values[n] = Head::value(out + size_t(n) * Head::OUTPUTS);
}
template <class Head>
void check_value(Report& report, const std::vector<real_t>& outputs, int count) {
    if constexpr (HasValue<Head>) {
        std::vector<real_t> large = outputs;
        for (real_t& v : large) v *= 5;
        real_t *out = device<real_t>(large.size()), *values = device<real_t>(count);
        to_device(out, large.data(), large.size());
        LAUNCH(blocks_of(count, 64), 64, k_values<Head>, out, count, values);
        double most = 0;
        for (real_t v : to_host(values, count)) most = worse(most, fabs(double(v)));
        report(std::string("heads: size of the value of ") + Head::NAME, most, HasOutcome<Head> ? 1e9 : 1);
    }
}
}  // namespace checks

// Each head alone: its loss's gradient against the slope of its outputs. Float64 only
template <GameLike G, class... Head>
void check_heads(Report& report, Heads<Head...>) {
    using namespace checks;
    using H = Heads<Head...>;
    static_assert(H::OUTPUTS[0] == G::ACTIONS, "the first head is the policy");
    constexpr int COUNT = 256;
    Random random{3};
    Bench<G, H> bench(COUNT, random);
    std::vector<real_t> out[H::COUNT], got[H::COUNT];
    int widest = 0;
    for (int h = 0; h < H::COUNT; h++) {
        bench.weigh(h, COUNT);  // cancels the mean's
        for (int i = 0; i < COUNT * H::OUTPUTS[h]; i++) out[h].push_back(4 * random.uniform() - 2);
        widest = std::max(widest, H::OUTPUTS[h]);
    }
    // Positions and heads don't meet, so output i of all is nudged at once
    auto losses = [&](int i, double nudge) {
        for (int h = 0; h < H::COUNT; h++) {
            std::vector<real_t> v = out[h];
            for (int n = 0; i < H::OUTPUTS[h] && n < COUNT; n++) v[n * H::OUTPUTS[h] + i] += nudge;
            to_device(bench.outputs.host[h], v.data(), v.size());
        }
        bench.run_heads(COUNT);
        return to_host(bench.losses, COUNT * H::COUNT);
    };
    const std::vector<real_t> middle = losses(0, 0);
    double typical[H::COUNT];
    for (int h = 0; h < H::COUNT; h++) {
        got[h] = to_host(bench.output_grads.host[h], out[h].size());
        double square = 0;
        for (real_t g : got[h]) square += g * g;
        typical[h] = sqrt(square / got[h].size());
    }
    Slopes slopes[H::COUNT];
    for (int i = 0; i < widest; i++) {
        const std::vector<real_t> up = losses(i, NUDGE), down = losses(i, -NUDGE);
        for (int h = 0; h < H::COUNT; h++)
            for (int n = 0; i < H::OUTPUTS[h] && n < COUNT; n++) {
                const int at = n * H::COUNT + h;
                slopes[h].add(up[at], middle[at], down[at], got[h][n * H::OUTPUTS[h] + i], typical[h]);
            }
    }
    Tensors all;
    for (int h = 0; h < H::COUNT; h++) all.add(report, "heads: gradient", H::NAMES[h], slopes[h]);
    all.finish(report, "heads: gradient");
    int h = 0;
    (check_value<Head>(report, out[h++], COUNT), ...);
}

namespace checks {
// What a network answers: outputs head by head, and with Mode::TRAIN statistics and gradients
struct Answer {
    std::vector<real_t> outputs, statistics, grads;
    bool operator==(const Answer& o) const {
        return same_bits(outputs, o.outputs) && same_bits(statistics, o.statistics) && same_bits(grads, o.grads);
    }
};
inline double off_by(const std::vector<real_t>& a, const std::vector<real_t>& b) {
    return a.size() == b.size() ? off_by(a.data(), b.data(), a.size()) : NAN;
}
inline void compare(Report& report, const std::string& what, const Answer& a, const Answer& b) {
    const double outputs = off_by(a.outputs, b.outputs), statistics = off_by(a.statistics, b.statistics);
    report(what + ", off by", worse(outputs, statistics), NEAR);
    report(what + ", gradients off by", off_by(a.grads, b.grads), NEAR_GRADIENTS);
}

// Wider than a network starts: a scale that starts at 0 would hide what is behind it
inline std::vector<real_t> wide_weights(const std::vector<Param>& params, Random& random) {
    std::vector<real_t> weights;
    for (const Param& p : params)
        for (int i = 0; i < p.size(); i++)
            weights.push_back(p.constant + (p.uniform + 0.1f) * (2 * random.uniform() - 1));
    return weights;
}

template <GameLike G, NetworkLike<G> N, class H>
struct NetworkBench : Bench<G, H> {
    using Bench<G, H>::count, Bench<G, H>::inputs, Bench<G, H>::outputs, Bench<G, H>::output_grads;
    std::vector<Param> params = N::params();
    int size = size_of(params);
    std::vector<real_t> start;  // the weights to begin with
    real_t *weights = device<real_t>(size), *grads = device<real_t>(size);
    Statistics statistics{device<real_t>(N::STATISTICS), device<real_t>(N::STATISTICS)};
    N net;
    int beyond = 0;  // outputs written past the positions asked for

    NetworkBench(int count, Random& random) : Bench<G, H>(count, random), net(count, Mode::TRAIN) {
        start = wide_weights(params, random);
        to_device(weights, start.data(), size);
    }
    void train(N& net, int count) {
        net.forward(Mode::TRAIN, weights, statistics, inputs, count, outputs.host);
        this->run_heads(count);
        net.backward(weights, inputs, count, output_grads.host, grads);
    }
    void set_statistics(std::vector<real_t> to) {  // means, then variances; {} for zeros
        to.resize(2 * N::STATISTICS);
        to_device(statistics.mean, to.data(), N::STATISTICS);
        to_device(statistics.var, to.data() + N::STATISTICS, N::STATISTICS);
    }
    std::vector<real_t> get_statistics() {
        std::vector<real_t> all = to_host(statistics.mean, N::STATISTICS);
        const std::vector<real_t> var = to_host(statistics.var, N::STATISTICS);
        all.insert(all.end(), var.begin(), var.end());
        return all;
    }
    // the first `n` positions' answers, starting from statistics `from`; by `graph` if given
    Answer answer(N& net, Mode mode, int n, const std::vector<real_t>& from = {}, Graph* graph = nullptr) {
        set_statistics(from);
        // NaNs, to show what isn't written
        CHECK_CUDA(cudaMemset(grads, 0xff, size * sizeof(real_t)));
        for (int h = 0; h < H::COUNT; h++)
            CHECK_CUDA(cudaMemset(outputs.host[h], 0xff, size_t(count) * H::OUTPUTS[h] * sizeof(real_t)));
        Answer a;
        if (mode == Mode::PLAY) prepare(net, weights);
        auto launches = [&] {
            if (mode == Mode::TRAIN) train(net, n);
            else net.forward(mode, weights, statistics, inputs, n, outputs.host);
        };
        if (graph) graph->run(inputs, launches);
        else launches();
        if (mode == Mode::TRAIN) a.grads = to_host(grads, size);
        for (int h = 0; h < H::COUNT; h++) {
            const std::vector<real_t> all = to_host(outputs.host[h], size_t(count) * H::OUTPUTS[h]);
            const auto end = all.begin() + size_t(n) * H::OUTPUTS[h];
            a.outputs.insert(a.outputs.end(), all.begin(), end);
            beyond += std::any_of(end, all.end(), [](real_t v) { return v == v; });
        }
        a.statistics = get_statistics();
        return a;
    }
};
}  // namespace checks

namespace checks {
// A direction of length 1 for the n weights of tensor t: weight `one`, or if that is -1 all of
// them a little, up or down as `seed` says
struct Probe {
    int t, one;
    uint64_t seed;
    HD double at(int i, int n) const {
        if (one >= 0) return i == one;
        const uint64_t z = (seed ^ i) * 0xbf58476d1ce4e5b9;
        return ((z ^ z >> 31) * 0x94d049bb133111eb >> 63 ? 1 : -1) / sqrt(double(n));
    }
};
static __global__ void k_nudge(const real_t* start, int n, Probe probe, double by, real_t* weights) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) weights[i] = start[i] + by * probe.at(i, n);
}
}  // namespace checks

// The network's gradient against the slope of the whole loss. Float64 only. Another seed is for a network
// that meets many corners with this one
template <GameLike G, NetworkLike<G> N, class H>
void check_gradients(Report& report, uint64_t seed = 4) {
    using namespace checks;
    Random random{seed};
    NetworkBench<G, N, H> bench(POSITIONS, random);
    const std::vector<real_t> got = bench.answer(bench.net, Mode::TRAIN, POSITIONS).grads;
    real_t* start = device<real_t>(bench.size);
    to_device(start, bench.start.data(), bench.size);
    std::vector<int> trained;
    for (size_t t = 0; t < bench.params.size(); t++)
        if (!bench.params[t].frozen) trained.push_back(t);
    std::vector<Slopes> slopes(bench.params.size());

    // All are queued at once and their losses read at the end, so only one wait for the GPU
    auto run = [&](const std::vector<Probe>& probes) {
        constexpr int EACH = POSITIONS * H::COUNT;
        Scope scope;
        auto* losses = device<real_t>((2 * probes.size() + 1) * EACH);
        auto queue = [&](size_t k) {
            bench.net.forward(Mode::TRAIN, bench.weights, bench.statistics, bench.inputs, POSITIONS, bench.outputs.host);
            bench.losses = losses + k * EACH;
            bench.run_heads(POSITIONS);
        };
        queue(0);
        for (size_t k = 0; k < probes.size(); k++) {
            const Param& p = bench.params[probes[k].t];
            auto nudge = [&](double by) {
                LAUNCH(blocks_of(p.size(), 256), 256, k_nudge, start + p.offset, p.size(), probes[k], by,
                       bench.weights + p.offset);
            };
            nudge(NUDGE), queue(2 * k + 1), nudge(-NUDGE), queue(2 * k + 2), nudge(0);
        }
        const std::vector<real_t> all = to_host(losses, (2 * probes.size() + 1) * EACH);
        auto loss = [&](size_t k) {
            double sum = 0;
            for (int i = 0; i < EACH; i++) sum += all[k * EACH + i] * bench.each[i % H::COUNT] / POSITIONS;
            return sum;
        };
        for (size_t k = 0; k < probes.size(); k++) {
            const Param& p = bench.params[probes[k].t];
            const int n = p.size();
            double gradient = 0, square = 0;
            for (int i = 0; i < n; i++) square += got[p.offset + i] * got[p.offset + i];
            if (probes[k].one >= 0) gradient = got[p.offset + probes[k].one];
            else for (int i = 0; i < n; i++) gradient += probes[k].at(i, n) * got[p.offset + i];
            slopes[probes[k].t].add(loss(2 * k + 1), loss(0), loss(2 * k + 2), gradient, sqrt(square / n));
        }
    };

    for (int round = 0; round < 4; round++) {  // one through each whole tensor, and another if that met a corner
        std::vector<Probe> probes;
        for (int t : trained)
            if (slopes[t].nudges == slopes[t].corners) probes.push_back({t, -1, random.next()});
        if (probes.empty()) break;
        run(probes);
    }
    std::vector<Probe> probes;  // then a single weight of each
    for (int t : trained) probes.push_back({t, int(random.below(bench.params[t].size())), 0});
    run(probes);
    Tensors all;
    for (int t : trained) all.add(report, "network: gradient", bench.params[t].name, slopes[t]);
    all.finish(report, "network: gradient");
}

// A file of weights has all of the network's numbers and statistics once, each tensor by a name of its own
template <class N>
void check_names(Report& report) {
    const std::vector<Param> params = N::params();
    std::vector<int> times(size_of(params) + 2 * N::STATISTICS);  // in the file
    std::map<std::string, int> names;
    int wrong = 0, outside = 0;
    for (const Param& p : file_tensors(params, N::STATISTICS)) {
        names[p.name]++;
        for (int i = p.offset; i < p.offset + p.size(); i++) i >= 0 && i < int(times.size()) ? times[i]++ : outside++;
    }
    for (int n : times) wrong += n != 1;
    report("names: numbers of the network or its statistics not in one tensor", wrong + outside);
    wrong = 0;
    for (const auto& [name, n] : names) wrong += n - 1;
    report("names: tensors with another's name", wrong);
}

template <GameLike G, NetworkLike<G> N, class H>
void check_modes(Report& report) {
    using namespace checks;
    constexpr int COUNT = 64, FEW = 37;
    Random random{5};
    NetworkBench<G, N, H> bench(COUNT, random);
    N& net = bench.net;
    N small(FEW, Mode::TRAIN), player(FEW, Mode::PLAY);
    const Answer train = bench.answer(net, Mode::TRAIN, COUNT);
    const Answer play = bench.answer(net, Mode::PLAY, COUNT, train.statistics);
    report("modes: PLAY by the batch's statistics, off TRAIN's outputs by", off_by(play.outputs, train.outputs), NEAR);
    report("modes: PLAY changed the statistics", !same_bits(play.statistics, train.statistics));

    const Answer few = bench.answer(net, Mode::PLAY, FEW, train.statistics);
    std::vector<real_t> first;  // of play's outputs, the first few positions'
    for (size_t h = 0, at = 0; h < size_t(H::COUNT); at += COUNT * H::OUTPUTS[h++])
        first.insert(first.end(), &play.outputs[at], &play.outputs[at] + FEW * H::OUTPUTS[h]);
    report("modes: PLAY of fewer positions, off by", off_by(few.outputs, first), NEAR);
    report("modes: a network made for PLAY, off by",
           off_by(bench.answer(player, Mode::PLAY, FEW, train.statistics).outputs, few.outputs), NEAR);
    compare(report, "modes: TRAIN of fewer positions", bench.answer(net, Mode::TRAIN, FEW),
            bench.answer(small, Mode::TRAIN, FEW));
    report("modes: heads written past the positions asked for", bench.beyond);

    report("modes: the same call twice gives other bits", !(bench.answer(net, Mode::TRAIN, COUNT) == train));
    compare(report, "modes: TRAIN from other running statistics",
            bench.answer(net, Mode::TRAIN, COUNT, train.statistics), train);
    bench.set_statistics({});
    net.forward(Mode::TRAIN, bench.weights, bench.statistics, bench.inputs, COUNT, nullptr);
    report("modes: statistics alone, without outputs, off by", off_by(bench.get_statistics(), train.statistics), NEAR);

    to_device(bench.weights, wide_weights(bench.params, random).data(), bench.size);
    const Answer after = bench.answer(small, Mode::TRAIN, FEW);
    report("modes: PLAY after the weights change, off by",
           off_by(bench.answer(player, Mode::PLAY, FEW, after.statistics).outputs, after.outputs), NEAR);
}
#ifdef __CUDACC__
// Recorded from its first call, as the trainer and the search do, the network must go on to give what a
// direct call gives, whatever positions, weights and statistics are then in the arrays
template <GameLike G, NetworkLike<G> N, class H>
void check_recording(Report& report) {
    using namespace checks;
    constexpr int COUNT = 64, HALF = COUNT / 2;
    Random random{9};
    NetworkBench<G, N, H> bench(COUNT, random);
    N player(COUNT, Mode::PLAY);
    Graph step, play;
    bench.answer(bench.net, Mode::TRAIN, COUNT, {}, &step);
    bench.answer(player, Mode::PLAY, COUNT, std::vector<real_t>(2 * N::STATISTICS, 1), &play);
    CHECK_CUDA(cudaMemcpy(bench.inputs, bench.inputs + HALF, HALF * sizeof *bench.inputs, cudaMemcpyDeviceToDevice));
    CHECK_CUDA(cudaMemcpy(bench.samples, bench.samples + HALF, HALF * sizeof *bench.samples, cudaMemcpyDeviceToDevice));
    to_device(bench.weights, wide_weights(bench.params, random).data(), bench.size);
    const Answer stepped = bench.answer(bench.net, Mode::TRAIN, COUNT, {}, &step);
    report("modes: replayed from a recording, a step differs from a direct call",
           !(bench.answer(bench.net, Mode::TRAIN, COUNT) == stepped));
    const Answer played = bench.answer(player, Mode::PLAY, COUNT, stepped.statistics, &play);
    report("modes: replayed from a recording, PLAY differs from a direct call",
           !(bench.answer(player, Mode::PLAY, COUNT, stepped.statistics) == played));
}
#endif

#ifdef __CUDACC__
namespace checks {
static __global__ void k_busy(long long ticks) {
    for (const long long from = clock64(); clock64() - from < ticks;) {}
}
}  // namespace checks
template <GameLike G, NetworkLike<G> N, class H>
void check_waits(Report& report) {
    using namespace checks;
    constexpr int COUNT = 16;
    Random random{7};
    NetworkBench<G, N, H> bench(COUNT, random);
    prepare(bench.net, bench.weights);
    bench.train(bench.net, COUNT);  // the first call loads the kernels
    cudaEvent_t busy;
    CHECK_CUDA(cudaEventCreate(&busy));
    LAUNCH(1, 1, k_busy, 100'000'000);  // about 40 ms
    CHECK_CUDA(cudaEventRecord(busy));
    prepare(bench.net, bench.weights);
    bench.train(bench.net, COUNT);
    report("modes: forward or backward waited for the GPU", cudaEventQuery(busy) != cudaErrorNotReady);
    CHECK_CUDA(cudaDeviceSynchronize());
}
#endif

// The float64 program saves its outputs and gradients, and those of the other precisions, which
// test.sh runs after it, compare theirs
// The file by which the programs of two precisions share their answers. The GPU's and the CPU's tests may run at once
inline std::string outputs_path(const std::string& name) {
#ifdef __CUDACC__
    return "build/tests/" + name + ".outputs";
#else
    return "build/tests/" + name + "-cpu.outputs";
#endif
}
template <GameLike G, NetworkLike<G> N, class H>
void check_precision(Report& report, const std::string& name) {
    using namespace checks;
    constexpr int COUNT = 64;
    Random random{6};
    NetworkBench<G, N, H> bench(COUNT, random);
    const Answer a = bench.answer(bench.net, Mode::TRAIN, COUNT);
    std::vector<double> mine(a.outputs.begin(), a.outputs.end());
    mine.insert(mine.end(), a.grads.begin(), a.grads.end());
    const std::string path = outputs_path(name);
#if defined(PRECISION_FLOAT64)
    FILE* file = fopen(path.c_str(), "wb");
    const bool saved = file && fwrite(mine.data(), sizeof(double), mine.size(), file) == mine.size();
    report("precision: couldn't save " + path, !saved || fclose(file));
#else
    std::vector<double> exact(mine.size() + 1);
    FILE* file = fopen(path.c_str(), "rb");
    const size_t read = file ? fread(exact.data(), sizeof(double), exact.size(), file) : 0;
    if (file) fclose(file);
    report("precision: no float64 outputs of this network in " + path, read != mine.size());
    if (read != mine.size()) return;
    double worst = 0;
    std::string where = "none";
    size_t at = 0;
    auto compare = [&](const std::string& what, size_t n) {
        const double off = off_by(&mine[at], &exact[at], n);
        at += n;
        if (!(off <= worst)) worst = off, where = what;
    };
    for (int h = 0; h < H::COUNT; h++) compare(H::NAMES[h], size_t(COUNT) * H::OUTPUTS[h]);
    report("precision: outputs off float64's, worst of " + where, worst, NEAR);
    worst = 0, where = "none";
    for (const Param& p : bench.params)
        if (!p.frozen) at = a.outputs.size() + p.offset, compare(p.name, p.size());
    report("precision: gradients off float64's, worst of " + where, worst, NEAR_GRADIENTS);
#endif
}

// All of them; a program's exit status. `name` is the game's, for the file precisions share
template <GameLike G, NetworkLike<G> N, class H>
int check_game(const std::string& name) {
    Report report;
    std::string seen;
#if defined(PRECISION_FLOAT64)
    remove(outputs_path(name).c_str());  // an older one says nothing of this network
    check_rules<G>(report);
    if (report.failures.empty()) {  // the rest plays random games
        seen = "; " + std::to_string(check_symmetries<G>(report)) + " of " + std::to_string(int(G::SYMMETRIES)) +
               " symmetries seen in play";
        check_heads<G>(report, H{});
        check_gradients<G, N, H>(report);
    }
#endif
    if (report.failures.empty()) {
        check_names<N>(report);
        check_modes<G, N, H>(report);
#ifdef __CUDACC__
        check_waits<G, N, H>(report);
        check_recording<G, N, H>(report);
#endif
        check_precision<G, N, H>(report, name);
    }
    if (report.failures.empty()) printf("all checks passed%s\n", seen.c_str());
    else printf("%zu checks FAILED\n", report.failures.size());
    return !report.failures.empty();
}
