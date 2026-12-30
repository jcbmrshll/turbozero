// The search on Nim, where every position's right answer is known, with an untrained network.
#include <unistd.h>

#include <array>
#include <cstring>
#include <map>
#include <memory>
#include <numeric>

#include "../checks.cuh"
#include "../move_choice.h"
#include "../search.cuh"
#include "toy/endgame.h"
#include "toy/toy.cuh"

namespace {
int failed = 0;
void check(const char* what, bool ok) {
    failed += !ok;
    printf("%-72s %s\n", what, ok ? "ok" : "FAILED");
}

using Results = std::vector<SearchResult<Nim>>;
int total(const SearchResult<Nim>& r) { return std::accumulate(r.visits, r.visits + Nim::ACTIONS, 0); }
// a value in counters, for the network's third output: a win is worth more the sooner it comes
struct Counters {
    static constexpr const char* NAME = "counters";
    static constexpr int OUTPUTS = 1;
    HD static real_t value(const real_t* out) { return 10 * *out; }
    static float outcome(const Nim::State& end, int player) { return Nim::result(end, player) * (20 - end.moves); }
    static constexpr float MOST = 20;
};
using TwoValues = Heads<Policy<Nim>, Value<Nim>, Counters>;
int most_visited(const SearchResult<Nim>& r) { return int(std::max_element(r.visits, r.visits + Nim::ACTIONS) - r.visits); }
bool same(const Results& a, const Results& b) {
    return a.size() == b.size() && !memcmp(a.data(), b.data(), a.size() * sizeof(a[0]));
}

std::vector<Nim::State> positions;  // all of them but the one where the game is over
real_t* weights;
Statistics statistics;
std::map<std::pair<int, int>, Evaluation<Nim>> answers;  // the network's, by the piles
std::map<std::pair<int, int>, float> counters;           // its other value

struct Searcher : Search<Nim, NimNetwork, TwoValues, NimEndgame<>> {  // game i starts at position i
    explicit Searcher(int threads = 4, uint64_t seed = 1, int value_head = 1)
        : Search(int(positions.size()), 10, value_head, seed, threads) {
        set_network(::weights, ::statistics);
        for (size_t i = 0; i < positions.size(); i++) start(int(i), positions[i]);
    }
    // a search of some games, each by its own options
    Results run_some(const std::vector<int>& games, const std::vector<SearchOptions>& options) {
        Results results(games.size());
        run([&](int game, const SearchResult<Nim>* result) -> const SearchOptions* {
            const size_t i = std::find(games.begin(), games.end(), game) - games.begin();
            if (i == games.size()) return nullptr;
            if (result) results[i] = *result;
            return result ? nullptr : &options[i];
        });
        return results;
    }
    Results run_all(const SearchOptions& options) {
        std::vector<int> games(positions.size());
        std::iota(games.begin(), games.end(), 0);
        return run_some(games, std::vector<SearchOptions>(games.size(), options));
    }
};

void make_network() {
    Random random{7};
    std::vector<real_t> w;
    for (const Param& p : NimNetwork::params())
        for (int i = 0; i < p.size(); i++) w.push_back(p.constant + p.uniform * (2 * random.uniform() - 1));
    weights = device<real_t>(w.size());
    to_device(weights, w.data(), w.size());
    const std::vector<real_t> ones(NimNetwork::STATISTICS, 1);
    statistics = {device<real_t>(ones.size()), device<real_t>(ones.size())};
    to_device(statistics.var, ones.data(), ones.size());

    const int count = int(positions.size());
    std::vector<Nim::Input> inputs;
    for (const auto& s : positions) inputs.push_back(Nim::input(s));
    auto* x = device<Nim::Input>(count);
    to_device(x, inputs.data(), count);
    real_t* outputs[] = {device<real_t>(count * 6), device<real_t>(count), device<real_t>(count)};
    NimNetwork net(count, Mode::PLAY);
    prepare(net, weights);
    net.forward(Mode::PLAY, weights, statistics, x, count, outputs);
    const auto logits = to_host(outputs[0], count * 6), values = to_host(outputs[1], count),
               third = to_host(outputs[2], count);
    for (int i = 0; i < count; i++) {
        Evaluation<Nim>& a = answers[{inputs[i].piles[0], inputs[i].piles[1]}];
        a.value = float(std::tanh(values[i]));
        counters[{inputs[i].piles[0], inputs[i].piles[1]}] = float(10 * third[i]);
        for (int j = 0; j < 6; j++) a.logits[j] = float(logits[i * 6 + j]);
    }
}

// The search again, as plainly as it can be written
struct Node {
    int visits = 0;
    double own = 0;  // the sum of the values found here, not below
    double network = 0;  // its value there
    static inline double most = 1;  // that a game can be worth
    double lower = -most, upper = most;  // proven
    std::unique_ptr<Node> below[6];
    Node& after(int a) {
        if (!below[a]) below[a] = std::make_unique<Node>();
        return *below[a];
    }
    double sum() const {
        double sum = own;
        for (const auto& n : below)
            if (n && n->visits) sum -= n->value() * n->visits;
        return sum;
    }
    double value() const { return std::clamp(sum() / visits, lower, upper); }
    // The least and the most its moves can give. One that can't be better than the best proven one, and isn't that, is closed
    void prove(const Nim::State& s) {
        lower = upper = -INFINITY;
        for (int a = 0; a < 6; a++)
            if (Nim::legal(s, a)) lower = std::max(lower, -after(a).upper), upper = std::max(upper, -after(a).lower);
    }
    bool closed(int a) { return -after(a).lower < lower || (-after(a).lower == lower && -after(a).upper < lower); }
    void become_root() {  // the visits that went no further are forgotten, but for its evaluation
        const double mean = sum() / visits;
        int on = 1;
        for (const auto& n : below) on += n ? n->visits : 0;
        own += mean * on - sum(), visits = on;
    }
};
struct Plain {
    static inline int losses = 0, shifts = 0;  // how many that agrees() saw weren't 0
    double temperature, scale;  // with a scale, by the value in counters
    int leaves;                 // solved, but for the root, with so many counters or fewer
    Node root;

    void visit(const Nim::State& s, Node& node, bool is_root = true) {
        const int visits = node.visits++;
        if (Nim::over(s)) node.lower = node.upper = scale ? s.moves - 20. : -1;
        else if (!is_root && s.piles[0] + s.piles[1] <= leaves) {
            const Nim::State end = NimEndgame<>::Solver().end(s);
            node.lower = node.upper = scale ? Counters::outcome(end, s.player) : Nim::wins(s) ? 1 : -1;
        }
        if (Nim::over(s) || (!is_root && node.lower == node.upper)) {
            node.own += node.lower;
            return;
        }
        const Evaluation<Nim>& answer = answers.at({s.piles[0], s.piles[1]});
        if (!visits) {
            node.own = node.network = scale ? counters.at({s.piles[0], s.piles[1]}) : answer.value;
            return;
        }
        node.visits--;
        const double value = node.value();
        node.visits++;
        double all = 0, most = -1;
        for (int a = 0; a < 6; a++)
            if (Nim::legal(s, a)) all += exp(answer.logits[a] / temperature);
        int next = 0;
        for (int a = 0; a < 6; a++) {
            if (!Nim::legal(s, a) || (!is_root && node.closed(a))) continue;
            const int n = node.after(a).visits;
            const double q = !n ? -1 : scale ? tanh((-node.after(a).value() - value) / scale) : -node.after(a).value();
            const double c = 1.25 + log((visits + 19652 + 1) / 19652.);
            const double score = (q + 1) / 2 + c * exp(answer.logits[a] / temperature) / all * sqrt(visits) / (1 + n);
            if (score > most) most = score, next = a;
        }
        Nim::State after = s;
        Nim::play(after, next);
        visit(after, node.after(next), false);
        node.prove(s);
    }
    static bool agrees(const SearchResult<Nim>& r, const Nim::State& s, Node& node) {  // whether `r` is what this found there
        bool ok = fabs(r.value - node.value()) < 1e-4;
        for (int a = 0; a < 6; a++) ok &= r.visits[a] == node.after(a).visits;
        double loss = 0, shift = 0;
        if (node.lower != node.upper) {
            const float* logits = answers.at({s.piles[0], s.piles[1]}).logits;
            int likeliest = -1;
            for (int a = 0; a < 6; a++)
                if (Nim::legal(s, a) && (likeliest < 0 || logits[a] > logits[likeliest])) likeliest = a;
            Node &best = node.after(most_visited(r)), &first = node.after(likeliest);
            if (first.visits) loss = std::max(0., first.value() - best.value());
            shift = fabs(node.value() - node.network);
        }
        losses += loss > 0.01, shifts += shift > 0.01;
        return ok && fabs(r.loss - loss) < 1e-4 && fabs(r.shift - shift) < 1e-4;
    }
};

void check_play() {  // up to 8 counters: a position of 14 needs 30,000 visits
    Searcher search;
    const Results results = search.run_all({.visits = 500});
    int missed = 0, wrong_sign = 0;
    for (size_t i = 0; i < positions.size(); i++) {
        Nim::State after = positions[i];
        if (after.piles[0] + after.piles[1] > 8) continue;
        Nim::play(after, most_visited(results[i]));
        missed += Nim::wins(positions[i]) && Nim::wins(after);
        wrong_sign += (results[i].value > 0) != Nim::wins(positions[i]);
    }
    check("the winning move is found wherever there is one", !missed);
    check("the root's value has the right sign everywhere", !wrong_sign);
}

void check_formula(float scale, int leaves = 0) {
    printf("by the %s, with leaves solved at %d counters:\n", scale ? "value in counters" : "value", leaves);
    Searcher search(4, 1, scale ? 2 : 1);
    search.endgame.leaves = leaves;
    Node::most = scale ? Counters::MOST : 1;
    const SearchOptions options{.visits = scale ? 50 : 200, .prior_temperature = 1.5f, .value_scale = scale};
    const Results first = search.run_all(options);
    std::vector<Plain> plain(positions.size());
    bool fresh = true, kept = true, longer = true;
    for (size_t i = 0; i < positions.size(); i++) {
        plain[i].temperature = options.prior_temperature, plain[i].scale = scale, plain[i].leaves = leaves;
        for (int v = 0; v < 1 + options.visits; v++) plain[i].visit(positions[i], plain[i].root);
        fresh &= Plain::agrees(first[i], positions[i], plain[i].root);
        search.advance(int(i), most_visited(first[i]));
    }
    check("a tree is the plain formula's: visits, value, and how far off the network was", fresh);
    SearchOptions none = options;
    none.visits = 0;
    const Results below = search.run_all(none), second = search.run_all(options);
    for (size_t i = 0; i < positions.size(); i++) {
        const int move = most_visited(first[i]);
        Node& node = plain[i].root.after(move);
        Nim::State after = positions[i];
        Nim::play(after, move);
        // a solved leaf has nothing below it: as the root it is searched from nothing, but its value is known
        if (!Nim::over(after) && after.piles[0] + after.piles[1] <= leaves) node.visits = 0, node.own = 0, plain[i].visit(after, node);
        else node.become_root();
        kept &= Plain::agrees(below[i], after, node);
        for (int v = 0; v < options.visits; v++) plain[i].visit(after, node);
        longer &= Plain::agrees(second[i], after, node);
    }
    check("advance keeps what the plain formula found below the move", kept);
    check("and a search from there goes on as the plain formula does", longer);
    if (!leaves) check("the network was off in some", std::exchange(Plain::losses, 0) > 5 && std::exchange(Plain::shifts, 0) > 20);
}

// A root whose moves are all solved needs the network once, for itself, and finds the move that wins
void check_solved_moves() {
    Searcher search;
    search.endgame.leaves = 6;
    std::vector<int> games;
    for (size_t i = 0; i < positions.size(); i++)
        if (NimEndgame<>::counters(positions[i]) == 7) games.push_back(int(i));
    const std::vector<SearchOptions> options(games.size(), {.visits = 60, .noise = 0.25f});
    const Results results = search.run_some(games, options);
    bool wins = true;
    int solved = 0;
    for (size_t i = 0; i < games.size(); i++) {
        for (int visits : results[i].visits) solved += visits > 0;
        Nim::State after = positions[games[i]];
        Nim::play(after, most_visited(results[i]));
        wins &= Nim::over(after) || Nim::wins(after) != Nim::wins(positions[games[i]]);
    }
    check("a root above solved leaves is evaluated once, and they are solved once",
          search.evaluated == int(games.size()) && search.solved == solved);
    check("and its most visited move is a best one", wins);
}

void check_counts() {
    Searcher search;
    bool whole = true, legal = true;
    std::vector<Nim::State> at = positions;
    std::vector<int> kept(at.size(), 0);
    for (int move = 0; move < 4; move++) {
        const Results results = search.run_all({.visits = 20, .noise = 0.25f});
        for (size_t i = 0; i < at.size(); i++) {
            const bool over = Nim::over(at[i]);
            whole &= over ? !total(results[i]) : total(results[i]) >= 20 && total(results[i]) <= kept[i] + 20;
            for (int a = 0; a < 6; a++) legal &= Nim::legal(at[i], a) || !results[i].visits[a];
            if (over) continue;
            const int a = most_visited(results[i]);
            kept[i] = results[i].visits[a] - 1;  // the first of them evaluated it. Those that ended at a proven value are gone
            search.advance(int(i), a);
            Nim::play(at[i], a);
        }
    }
    check("visits add up, with no more kept by advance than there were", whole);
    check("illegal moves get none", legal);
    // a move made before any search, against a start from the position after it
    Searcher moved, started;
    for (size_t i = 0; i < at.size(); i++) {
        Nim::State after = positions[i];
        const int a = after.piles[0] ? 0 : 3;
        Nim::play(after, a);
        moved.advance(int(i), a), started.start(int(i), after), search.start(int(i), after);
    }
    const SearchOptions options{.visits = 20};
    const Results right = started.run_all(options);
    check("start forgets the tree", same(search.run_all(options), right));
    check("advance makes a move that was never searched", same(moved.run_all(options), right));
}

// three moves of every game, with everything random switched on
std::vector<Results> play(int threads, uint64_t seed, const std::vector<int>& games) {
    Searcher search(threads, seed);
    std::vector<Results> all(3);
    for (Results& results : all) {
        std::vector<SearchOptions> options;
        for (int g : games) options.push_back({.visits = 10 + 5 * (g % 7), .noise = 0.25f});
        results = search.run_some(games, options);
        for (size_t i = 0; i < games.size(); i++)
            if (total(results[i])) search.advance(games[i], most_visited(results[i]));
    }
    return all;
}

void check_repeats() {
    std::vector<int> every(positions.size());
    std::iota(every.begin(), every.end(), 0);
    const auto one = play(1, 5, every), again = play(1, 5, every), several = play(7, 5, every), other = play(1, 6, every);
    const std::vector<int> few{40, 3, 17};
    const auto alone = play(3, 5, few);
    bool repeats = true, threads = true, seeds = false, apart = true;
    for (int m = 0; m < 3; m++) {
        repeats &= same(one[m], again[m]), threads &= same(one[m], several[m]), seeds |= !same(one[m], other[m]);
        for (size_t i = 0; i < few.size(); i++) apart &= !memcmp(&alone[m][i], &one[m][few[i]], sizeof(alone[m][i]));
    }
    check("a second run gives the same", repeats);
    check("7 threads give what 1 does", threads);
    check("another seed doesn't", seeds);
    check("a game's results don't depend on the games beside it", apart);
    Searcher search;
    search.start(0, positions[50]), search.start(1, positions[50]);
    const Results twins = search.run_all({.visits = 20, .noise = 0.25f});
    check("two games in one position get their own noise", memcmp(&twins[0], &twins[1], sizeof(twins[0])));
}

// a search goes by the network it has now: in the same arrays with other numbers, or in other arrays
void check_networks() {
    const int size = size_of(NimNetwork::params());
    std::vector<real_t> mine = to_host(weights, size), other = mine;
    for (real_t& w : other) w = -w;
    real_t *here = device<real_t>(size), *there = device<real_t>(size);
    const SearchOptions options{.visits = 20};
    auto by = [&](Searcher& search, const real_t* w) {
        search.set_network(w, statistics);
        for (size_t i = 0; i < positions.size(); i++) search.start(int(i), positions[i]);
        return search.run_all(options);
    };
    Searcher search, fresh;
    to_device(here, mine.data(), size), to_device(there, other.data(), size);
    const Results first = by(search, here), second = by(fresh, there);
    check("another network searches otherwise", !same(first, second));
    check("a search given other arrays goes by those", same(by(search, there), second));
    to_device(there, mine.data(), size);
    check("and by new weights in the same ones", same(by(search, there), first));
}

// jobs that take long never hold up a loop or an urgent job, however few threads there are
void check_threads() {
    for (int count : {1, 2, 3, 6}) {
        Threads threads(count);
        std::atomic<bool> free = count == 1;  // alone, a thread can only do one after the other
        std::atomic<int> ended = 0, urgent = 0, looped = 0;
        for (int i = 0; i < 8; i++) threads.later(false, [&] {
            for (int ms = 0; ms < 200 && !free; ms++) usleep(1000);
            ended += free;
        });
        for (int i = 0; i < 20; i++) threads.later(true, [&] { urgent++; });
        while (urgent < 20) threads.help();
        threads.each(1000, [&](int) { looped++; });
        const bool ahead = count == 1 || !ended;
        free = true;
        threads.help_until([&] { return ended == 8; });
        std::atomic<int> begun = 0, together = 0, over = 0;
        for (int i = 0; i < count; i++) threads.later(false, [&] {
            begun++;
            for (int ms = 0; ms < 200 && begun < count; ms++) usleep(1000);
            together += begun == count, over++;
        });
        threads.help_until([&] { return over == count; });
        char what[72];
        snprintf(what, sizeof what, "%d threads: loops and urgent jobs pass by the long ones", count);
        check(what, ahead && looped == 1000 && ended == 8);
        check("and all of them do those when nothing else is to be done", together == count);
    }
}

void check_priors() {
    constexpr float SHARE = 0.25f, ALPHA = 0.3f, LOGITS[] = {1, 0, -1, 0.5f, 0.2f, 2};
    constexpr int DRAWS = 20000;
    SearchTree<Nim> tree;
    Nim::Input input;
    tree.random = {3};
    tree.start({{7, 7}, 0, 0});
    tree.begin({.visits = 0});
    tree.next_leaf(input), tree.evaluated(0, LOGITS);
    const std::vector<float> clean = tree.priors();
    double off = 0, least = 0, square = 0, mean = 0;
    for (int i = 0; i < DRAWS; i++) {
        tree.begin({.visits = 0, .noise = SHARE, .noise_alpha = ALPHA});  // the same root again, with new noise
        double sum = 0;
        for (int a = 0; a < 6; a++) {
            const double noise = (tree.priors()[a] - (1 - SHARE) * clean[a]) / SHARE;
            sum += noise, least = std::min(least, noise), mean += a == 0 ? noise / DRAWS : 0;
            square += a == 0 ? noise * noise / DRAWS : 0;
        }
        off = checks::worse(off, fabs(sum - 1));
    }
    check("the priors are the policy's softmax",
          fabs(clean[5] / clean[1] - exp(2.)) < 1e-4 && fabs(clean[0] / clean[2] - exp(2.)) < 1e-4);
    check("noise takes its share of them, and no more when drawn again", off < 1e-4 && least > -1e-4);
    // Dirichlet's variance for k moves: (1/k)(1 - 1/k) / (k alpha + 1)
    const double variance = (square - mean * mean) / (5 / 36. / (6 * ALPHA + 1));
    check("it is spread as Dirichlet's", fabs(mean - 1 / 6.) < 0.01 && fabs(variance - 1) < 0.05);
    tree.begin({.visits = 0});
    check("and is gone from a search without it", tree.priors() == clean);

    const float equal[6] = {};
    int first[6] = {};
    for (int i = 0; i < 600; i++) {
        tree.start({{7, 7}, 0, 0}), tree.begin({.visits = 1});
        tree.next_leaf(input), tree.evaluated(0, equal), tree.next_leaf(input), tree.evaluated(0, equal);
        first[most_visited(tree.result())]++;
    }
    check("each of six equal moves is tried first about as often", *std::min_element(first, first + 6) > 60);
}

// one game by hand: at a pile of 2 the network is far off, where taking both is proven to give 1
void check_proven() {
    SearchTree<Nim> tree;
    tree.most = 64;
    Nim::Input input;
    auto search = [&](int visits) {
        tree.begin({.visits = visits, .value_scale = 8});
        while (tree.next_leaf(input)) {
            const int left = input.piles[0];
            const float first[6] = {20}, both[6] = {0, 0.1f};
            tree.evaluated(left == 3 ? 0 : left == 2 ? -5 : -20, left == 3 ? first : both);
        }
        return tree.result().value;
    };
    tree.start({{3, 0}, 0, 0});
    search(2);  // one from the pile, then both of those left
    tree.advance(0);
    check("a value isn't below what is proven, also as the root's", search(0) == 1);
    check("and the mean behind it is kept", fabs(search(2) - (-5 + 1 + 1 + 20) / 4.) < 1e-4);
    tree.start({{0, 0}, 0, 0});
    check("a root that is over has its result as its value", search(3) == -1);
}

// Nim where the search may know a position again
struct NimGraph : Nim {
    struct Position {
        uint8_t piles[2], player, moves;
        bool operator==(const Position&) const = default;
    };
    static Position position(const State& s) { return {{s.piles[0], s.piles[1]}, s.player, s.moves}; }
    static int level(const State& s) { return s.moves; }
    static bool may_follow(const State& s, const State& later) {
        const int first = s.piles[0] - later.piles[0], second = s.piles[1] - later.piles[1], moves = later.moves - s.moves;
        return first >= 0 && second >= 0 && moves <= first + second && first + second <= 3 * moves;
    }
};
static_assert(HasPositions<NimGraph>);

struct Memory {  // in the place of a file
    bool saving = true;
    std::vector<char> bytes{};
    size_t at = 0;
    template <class T>
    void operator()(const char*, T* values, size_t n) {
        const char* from = reinterpret_cast<const char*>(values);
        if (saving) return void(bytes.insert(bytes.end(), from, from + n * sizeof(T)));
        memcpy(static_cast<void*>(values), bytes.data() + at, n * sizeof(T)), at += n * sizeof(T);
    }
};

// Games from {7, 7}, by made up answers: each position is asked for once in a game, whatever led to it and when. Then
// more visits than there are positions find the value of each game's start
void check_graph() {
    bool once = true, legal = true, right = true, repeats = true, small = true;
    for (int game = 0; game < 40; game++) {
        SearchTree<NimGraph> tree, copy;
        std::map<std::array<int, 3>, int> asked;
        auto search = [&](SearchTree<NimGraph>& tree, int visits) {
            NimGraph::Input input;
            tree.begin({.visits = visits});
            while (tree.next_leaf(input)) {
                const auto* leaf = tree.below_root();
                if (leaf) once &= !asked[{leaf->piles[0], leaf->piles[1], leaf->moves}]++;
                Random random{uint64_t(input.piles[0] * 8 + input.piles[1])};
                float logits[6];
                for (float& l : logits) l = 2 * random.uniform();
                tree.evaluated(random.uniform() - 0.5f, logits);
            }
            return tree.result();
        };
        Random random{uint64_t(game)};
        NimGraph::State at{{7, 7}, 0, 0};
        tree.random = copy.random = {uint64_t(game)};
        for (tree.start(at); !Nim::over(at);) {
            const auto found = search(tree, 60);
            int visits[6];
            for (int a = 0; a < 6; a++) visits[a] = found.visits[a], legal &= Nim::legal(at, a) || !visits[a];
            const int action = draw_by_visits(found, 1, random);
            tree.advance(action), Nim::play(at, action);
            small &= tree.size() < 400;
        }
        tree.start({{7, 6}, 0, 0}), asked.clear();
        right &= search(tree, 3000).value > 0.9f;
        // a tree that was saved goes on as it would have
        Memory file;
        tree.start({{7, 7}, 0, 0}), asked.clear(), search(tree, 100), tree.advance(2);
        tree.keep(file), file.saving = false, copy.keep(file), copy.random = tree.random;
        const auto one = search(tree, 100);
        asked.clear();
        const auto two = search(copy, 100);
        repeats &= !memcmp(&one, &two, sizeof one);
    }
    check("a position that several moves lead to is evaluated once", once && legal);
    check("the right value is found there too", right);
    check("what the game can't come to again is forgotten", small);
    check("a saved tree goes on as the one it was saved from", repeats);
}

void check_cache() {
    AnswerCache<Nim::Input, int> one(1), many(64);  // one place, and 64
    const Nim::Input a{{1, 2}}, b{{2, 1}};
    one.put(one.place(a), a, 5);
    bool right = !one.find(one.place(b), b) && *one.find(one.place(a), a) == 5;
    one.put(one.place(b), b, 6);
    right &= !one.find(one.place(a), a) && *one.find(one.place(b), b) == 6;
    check("an answer is found for its own position only, until another takes its place", right);
    for (const auto& s : positions) many.put(many.place(Nim::input(s)), Nim::input(s), s.piles[0] * 8 + s.piles[1]);
    int found = 0, wrong = 0;
    for (const auto& s : positions)
        if (const int* answer = many.find(many.place(Nim::input(s)), Nim::input(s)))
            found++, wrong += *answer != s.piles[0] * 8 + s.piles[1];
    one.forget();
    check("and none once they are forgotten", found > 32 && !wrong && !one.find(one.place(b), b));
}
}  // namespace

int main() {
    for (int a = 0; a < 8; a++)
        for (int b = 0; b < 8; b++)
            if (a || b) positions.push_back({{uint8_t(a), uint8_t(b)}, 0, 0});
    make_network();
    check_play();
    for (int leaves : {0, 6}) check_formula(0, leaves), check_formula(8, leaves);
    check_solved_moves();
    check_counts();
    check_repeats();
    check_networks();
    check_threads();
    check_priors();
    check_proven();
    check_graph();
    check_cache();
    printf(failed ? "%d checks FAILED\n" : "all checks passed\n", failed);
    return failed != 0;
}
