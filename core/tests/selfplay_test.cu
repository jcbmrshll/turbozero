// Self-play on Nim, with an untrained network. Every position carries its whole game, so the test
// plays the game again, by the rules and with a search of its own, and compares.
#include "../checks.cuh"
#include "../selfplay.cuh"

#include <array>
#include <cstring>
#include <functional>
#include <map>
#include <numeric>

#include "toy/toy.cuh"

namespace {
int failed = 0;
void check(const char* what, bool ok) {
    failed += !ok;
    printf("%-72s %s\n", what, ok ? "ok" : "FAILED");
}

// Nim whose states remember the game
struct Told : Nim {
    struct State : Nim::State {
        uint8_t first[2], played[MAX_MOVES];
        uint32_t id;
    };
    // the state's fields as `labels` puts them in a sample; the moves are the whole game's
    enum { MOVE, PLAYER, LENGTH, ID, FIRST, PLAYED = FIRST + 2, LABELS = PLAYED + MAX_MOVES };

    static State start(Random& random) {
        State s{};
        static_cast<Nim::State&>(s) = Nim::start(random);
        s.player = random.below(2);  // so that the first player isn't always the same
        s.first[0] = s.piles[0], s.first[1] = s.piles[1], s.id = random.below(1 << 24);
        return s;
    }
    static void play(State& s, int a) { s.played[s.moves] = a, Nim::play(s, a); }
    static void labels(const State& at, const State& end, float* out) {
        out[MOVE] = at.moves, out[PLAYER] = at.player, out[LENGTH] = end.moves, out[ID] = at.id;
        for (int i = 0; i < 2; i++) out[FIRST + i] = end.first[i];
        for (int i = 0; i < MAX_MOVES; i++) out[PLAYED + i] = end.played[i];
    }
    static void turn_labels(const float*, int, float*) {}
};
struct Unused {
    static constexpr const char* NAME = "unused";
    static constexpr int OUTPUTS = 1;
};
using ToldHeads = Heads<Policy<Told>, Value<Told>, Unused>;
using Samples = std::vector<Sample<Told>>;

real_t* weights;
Statistics statistics;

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
}

// A game's own choice of moves: any, then the last on the list
struct AnyThenLast {
    int any_moves = 2;
    std::vector<Setting> list() { return {{"any_moves", &any_moves, 0, 100, true}}; }
    int choose(const SearchResult<Told>&, int moves, const Told::State& at, Random& random) const {
        std::vector<int> legal;
        for (int a = 0; a < Told::ACTIONS; a++)
            if (Told::legal(at, a)) legal.push_back(a);
        return moves < any_moves ? legal[random.below(legal.size())] : legal.back();
    }
};

template <class C>
struct Player : SelfPlay<Told, NimNetwork, ToldHeads, C> {
    Player(const SelfPlaySettings& settings, const C& choice, uint64_t seed = 1, int threads = 4)
        : Player::SelfPlay(settings, 1, seed, threads) {
        this->choice = choice, this->set_network(::weights, ::statistics);
    }
};
constexpr ByTemperature FADING{.start = 2, .end = 0.3f, .halflife = 1.5f};
SelfPlaySettings settings() {
    SelfPlaySettings s;
    s.games = 512, s.full = {.visits = 24}, s.fast = {.visits = 5, .prior_temperature = 1.5f};
    return s;
}

// The samples of each game, by the move they are of. A game is known by its id
using Games = std::map<int, std::map<int, Sample<Told>>>;
Games games_of(const Samples& samples) {
    Games games;
    for (const auto& s : samples) games[int(s.labels[Told::ID])][int(s.labels[Told::MOVE])] = s;
    return games;
}

// whether each sample is what the rules say of its game's position, and is there once
void check_rules(const Samples& samples) {
    bool inputs = true, legal = true, results = true, labels = true, policies = true;
    size_t count = 0;
    for (const auto& [id, game] : games_of(samples)) {
        count += game.size();
        const float* told = game.begin()->second.labels;
        Told::State start{};
        for (int i = 0; i < 2; i++) start.piles[i] = start.first[i] = told[Told::FIRST + i];
        start.id = id, start.player = (int(told[Told::MOVE]) + int(told[Told::PLAYER])) % 2;
        std::vector<Told::State> states{start};
        while (!Told::over(states.back())) {
            Told::State s = states.back();
            Told::play(s, int(told[Told::PLAYED + s.moves]));
            states.push_back(s);
        }
        for (const auto& [move, s] : game) {
            const Told::State& at = states[move];
            const Told::Input input = Told::input(at);
            float want[Told::LABELS], total = 0;
            Told::labels(at, states.back(), want);
            inputs &= !memcmp(&s.input, &input, sizeof input);
            labels &= !memcmp(s.labels, want, sizeof want);
            results &= s.result == Told::result(states.back(), at.player);
            for (int a = 0; a < Told::ACTIONS; a++) {
                legal &= s.is_legal(a) == Told::legal(at, a);
                policies &= s.policy[a] >= 0 && (s.is_legal(a) || !s.policy[a]);
                total += s.policy[a];
            }
            policies &= fabs(total - 1) < 1e-5;
        }
    }
    check("inputs are those of the game played again", inputs);
    check("legal moves too", legal);
    check("results too, for the player to move", results);
    check("labels too", labels);
    check("policies are on legal moves and add up to 1", policies);
    check("no position comes twice", count == samples.size());
}

// The first call's games never lost their trees, so a search that makes the same moves with the
// same options has the same visits: full ones where there is a sample, fast ones elsewhere
void check_search(const Samples& samples, const SelfPlaySettings& s) {
    const Games games = games_of(samples);
    Search<Told, NimNetwork, ToldHeads> search(int(games.size()), 100, 1, 99, 4);
    search.set_network(weights, statistics);
    std::vector<const std::map<int, Sample<Told>>*> of;
    for (const auto& [id, game] : games) {
        const float* told = game.begin()->second.labels;
        Told::State start{};
        for (int i = 0; i < 2; i++) start.piles[i] = told[Told::FIRST + i];
        search.start(int(of.size()), start);
        of.push_back(&game);
    }
    int other = 0;
    for (int move = 0; move < Told::MAX_MOVES; move++) {
        search.run([&](int g, const SearchResult<Told>* result) -> const SearchOptions* {
            const auto& game = *of[g];
            const auto at = game.find(move);
            const float* told = game.begin()->second.labels;
            if (!result) return move >= told[Told::LENGTH] ? nullptr : at != game.end() ? &s.full : &s.fast;
            if (at != game.end()) {
                const float total = std::accumulate(result->visits, result->visits + Told::ACTIONS, 0);
                for (int a = 0; a < Told::ACTIONS; a++) other += at->second.policy[a] != result->visits[a] / total;
            }
            search.advance(g, int(told[Told::PLAYED + move]));
            return nullptr;
        });
    }
    check("policies are the shares of the visits, those kept from before too", !other);
}

// A game none of whose moves was searched in full isn't seen, so of a game of n moves that is,
// n share / (1 - (1 - share)^n) are expected
void check_share(const Samples& samples, float share) {
    double seen = 0, expected = 0, spread = 0;
    for (const auto& [id, game] : games_of(samples)) {
        const double n = game.begin()->second.labels[Told::LENGTH], any = 1 - pow(1 - share, n), mean = n * share / any;
        seen += game.size(), expected += mean;
        spread += (n * share * (1 - share) + n * share * n * share) / any - mean * mean;
    }
    check("the share of moves searched in full is as set", fabs(seen - expected) <= 4.5 * sqrt(spread));
}

void check_metrics(const Samples& samples, const Player<ByTemperature>& player, float share) {
    auto count = [&](const char* name) { return player.metrics.at(name); };
    // the games still going have made moves too, and full searches
    check("the metrics' counts fit", count("moves_played") >= count("games_finished") * count("game_length") &&
          fabs(samples.size() / (count("games_finished") * count("game_length")) - share) < 0.02 &&
          count("positions_evaluated") + count("evaluations_reused") > count("moves_played"));
}

// The mean over the samples of log(policy of the move played) against its expectation, for each
// move of a game and for all: that number is all a set of draws says of its temperature
void check_temperature(const Samples& samples, const std::function<double(int move)>& temperature) {
    constexpr int ALL = -1;
    std::map<int, std::array<double, 2>> by_move;
    for (const auto& sample : samples) {
        const int move = int(sample.labels[Told::MOVE]);
        const double t = temperature(move);
        double total = 0, mean = 0, square = 0;
        for (float p : sample.policy)
            if (p) total += pow(p, 1 / t);
        for (float p : sample.policy)
            if (p) mean += pow(p, 1 / t) / total * log(p), square += pow(p, 1 / t) / total * log(p) * log(p);
        for (int m : {move, ALL}) {
            by_move[m][0] += log(sample.policy[int(sample.labels[Told::PLAYED + move])]) - mean;
            by_move[m][1] += square - mean * mean;
        }
    }
    double most = 0;
    for (const auto& [move, sums] : by_move)
        if (sums[1] > 5) most = checks::worse(most, fabs(sums[0]) / sqrt(sums[1]));
    check("moves are drawn by the visits at the temperature of their move", most < 4.5);
}

void check_most_visited() {
    SelfPlaySettings s = settings();
    s.full_share = 1, s.full.visits = 3;
    int less = 0, first = 0, ties = 0;
    for (const auto& sample : Player(s, ByTemperature{.start = 0, .end = 0}).play(2000)) {
        const float *p = sample.policy, *best = std::max_element(p, p + Told::ACTIONS), most = *best;
        const int played = int(sample.labels[Told::PLAYED + int(sample.labels[Told::MOVE])]);
        less += p[played] < most;
        if (std::count(p, p + Told::ACTIONS, most) == 2) ties++, first += played == best - p;
    }
    check("at temperature 0 the most visited move is played", !less);
    check("and of two such moves either, as often", ties > 100 && fabs(first - ties / 2.) < 4.5 * sqrt(ties / 4.));
}

// the first two moves of each game by their visits, the others the most visited
void check_sample_then_best() {
    SelfPlaySettings s = settings();
    s.full_share = 1;
    Samples sampled;
    int less = 0, best = 0;
    for (const auto& sample : Player(s, SampleThenBest{2}).play(3000)) {
        const int move = int(sample.labels[Told::MOVE]), played = int(sample.labels[Told::PLAYED + move]);
        if (move < 2) sampled.push_back(sample);
        else best++, less += sample.policy[played] < *std::max_element(sample.policy, sample.policy + Told::ACTIONS);
    }
    check("after the sampled moves the most visited one is played", !less && best > 500);
    check_temperature(sampled, [](int) { return 1; });
}

void check_own_choice() {
    int other = 0, last = 0, any = 0;
    for (const auto& sample : Player(settings(), AnyThenLast{3}).play(1000)) {
        const int move = int(sample.labels[Told::MOVE]), played = int(sample.labels[Told::PLAYED + move]);
        bool is_last = true;
        for (int a = played + 1; a < Told::ACTIONS; a++) is_last &= !sample.is_legal(a);
        if (move < 3) any += !is_last;
        else last++, other += !is_last;
    }
    check("a game's own choice of moves is played", !other && last > 100 && any > 100);
}

bool same(const Samples& a, const Samples& b) {
    return a.size() == b.size() && !memcmp(a.data(), b.data(), a.size() * sizeof(a[0]));
}
template <class C>
void check_repeats(const C& choice) {
    SelfPlaySettings s = settings();
    s.full.noise = 0.25f, s.full_share = 1;
    Player one(s, choice, 5, 1), several(s, choice, 5, 7), other(s, choice, 6), copy(s, choice, 7);
    const Samples first = one.play(500);
    check("7 threads give what 1 does", same(first, several.play(500)));
    check("another seed doesn't", !same(first, other.play(500)));
    const auto path = std::filesystem::temp_directory_path() / ("selfplay_test." + std::to_string(getpid()));
    StateFile saved(path, true);
    one.keep(saved), saved.place();
    StateFile loaded(path, false);
    copy.keep(loaded);
    std::filesystem::remove(path);
    const Samples second = one.play(500);
    check("saving changes nothing", same(second, several.play(500)));
    check("a copy made by saving and loading goes on with the same bits", same(second, copy.play(500)));

    // a third, stopped after some moves and made again
    struct Stopping : C {
        mutable int in = 0;
        int choose(const SearchResult<Told>& found, int moves, const Told::State& at, Random& random) const {
            if (--in == 0) stop_asked = 1;
            return C::choose(found, moves, at, random);
        }
    };
    Player<Stopping> stopped(s, {choice}, 5, 4);
    stopped.play(500), stopped.play(500);
    stopped.choice.in = 900;
    const bool none = stopped.play(500).empty() && stop_asked;
    stop_asked = 0;
    check("one that is stopped returns nothing", none);
    check("made again, it has the bits of one that wasn't", same(one.play(500), stopped.play(500)));

    // of the games that went on from one call to the next, no position is lost
    Samples both = first;
    both.insert(both.end(), second.begin(), second.end());
    check_rules(both), check_share(both, s.full_share);
}
}  // namespace

int main() {
    make_network();
    for (const float share : {0.25f, 1.f}) {
        SelfPlaySettings s = settings();
        s.full_share = share;
        Player player(s, FADING);
        const Samples samples = player.play(3000);
        check_rules(samples);
        check_search(samples, s);
        check_share(samples, share);
        check_metrics(samples, player, share);
        check_temperature(samples, [](int move) {
            return FADING.end + (FADING.start - FADING.end) * pow(0.5, move / FADING.halflife);
        });
    }
    check_most_visited();
    check_sample_then_best();
    check_own_choice();
    check_repeats(FADING), check_repeats(SampleThenBest{2}), check_repeats(AnyThenLast{});
    printf(failed ? "%d checks FAILED\n" : "all checks passed\n", failed);
    return failed != 0;
}
