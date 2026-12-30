// Self-play on Nim, with an untrained network. Every position carries its whole game, so the test
// plays the game again, by the rules and with a search of its own, and compares.
#include "../checks.cuh"
#include "../selfplay.cuh"

#include <array>
#include <cstring>
#include <functional>
#include <map>
#include <numeric>
#include <set>
#include <string>

#include "toy/endgame.h"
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
        uint8_t first[2], played[MAX_MOVES], solved;  // 1 more than the moves made when a solver took over, 0 for none
        uint32_t id;
    };
    // the state's fields as `labels` puts them in a sample; the moves are the whole game's
    enum { MOVE, PLAYER, LENGTH, ID, SOLVED, FIRST, PLAYED = FIRST + 2, LABELS = PLAYED + MAX_MOVES };

    static State start(Random& random) {
        State s{};
        static_cast<Nim::State&>(s) = Nim::start(random);
        s.player = random.below(2);  // so that the first player isn't always the same
        s.first[0] = s.piles[0], s.first[1] = s.piles[1], s.id = random.below(1 << 24);
        return s;
    }
    struct Starts {  // some of the games at two piles of 7
        float sevens = 0;
        std::vector<Setting> list() { return {{"sevens", &sevens, 0, 1, true}}; }
        void load() {}
        State start(Random& random) const {
            State s = Told::start(random);
            if (sevens && random.uniform() < sevens) s.first[0] = s.first[1] = s.piles[0] = s.piles[1] = 7;
            return s;
        }
    };
    static void play(State& s, int a) { s.played[s.moves] = a, Nim::play(s, a); }
    static void labels(const State& at, const State& end, float* out) {
        out[MOVE] = at.moves, out[PLAYER] = at.player, out[LENGTH] = end.moves, out[ID] = at.id;
        out[SOLVED] = end.solved;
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

void make_network(uint64_t seed) {  // in the place of the last one
    Random random{seed};
    std::vector<real_t> w;
    for (const Param& p : NimNetwork::params())
        for (int i = 0; i < p.size(); i++) w.push_back(p.constant + p.uniform * (2 * random.uniform() - 1));
    if (!weights) {
        weights = device<real_t>(w.size());
        statistics = {device<real_t>(NimNetwork::STATISTICS), device<real_t>(NimNetwork::STATISTICS)};
    }
    to_device(weights, w.data(), w.size());
    const std::vector<real_t> ones(NimNetwork::STATISTICS, 1);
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

// Nim's endgame, by a solver that takes any time and says where it began
struct Slow : NimEndgame<Told> {
    // until that is over or 10 s have passed, at a solve point and not at a leaf, and not on the thread that plays,
    // which helps out. Whoever waits for an outcome meanwhile goes on only after one has given up
    static inline std::atomic<bool> stuck = false;
    static inline std::atomic<int> gave_up = 0;
    static inline const std::thread::id player = std::this_thread::get_id();
    struct Solver : NimEndgame<Told>::Solver {
        Told::State end(const Told::State& at) {
            for (int i = 0; stuck && counters(at) > 5 && std::this_thread::get_id() != player; i++) {
                if (i == 10'000) {
                    gave_up++;
                    break;
                }
                usleep(1000);
            }
            if (at.id % 128 == 0) usleep(uintptr_t(this) / 64 % 200);
            Told::State end = NimEndgame<Told>::Solver::end(at);
            end.solved = at.moves + 1;
            return end;
        }
    };
};

template <class C, class E = NoEndgame>
struct Player : SelfPlay<Told, NimNetwork, ToldHeads, C, E> {
    Player(const SelfPlaySettings& settings, const C& choice, uint64_t seed = 1, int threads = 4, const E& endgame = {},
           float sevens = 0)
        : Player::SelfPlay(settings, {sevens}, 1, seed, threads) {
        this->choice = choice, this->endgame = endgame, this->set_network(::weights, ::statistics);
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

uint8_t picks(const SearchResult<Told>& r, const SelfPlaySettings& s) {
    return (s.pick_loss && r.loss >= s.pick_loss ? PICKED_BY_LOSS : 0) | (s.pick_shift && r.shift >= s.pick_shift ? PICKED_BY_SHIFT : 0);
}
SearchOptions rest_of(const SelfPlaySettings& s) {  // of a picked search
    SearchOptions rest = s.full;
    rest.visits -= s.fast.visits;
    return rest;
}

// A search that makes the same moves with the same options has the same visits, full ones where there is a
// sample, fast ones elsewhere: games keep their trees, from one call to the next too. A fast one goes on to
// be a full one where the sample says so, and there alone it's by the rule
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
    int other = 0, values = 0, picked_otherwise = 0;
    const SearchOptions rest = rest_of(s);
    for (int move = 0; move < Told::MAX_MOVES; move++) {
        std::vector<bool> went_on(games.size());
        search.run([&](int g, const SearchResult<Told>* result) -> const SearchOptions* {
            const auto& game = *of[g];
            const auto at = game.find(move);
            const float* told = game.begin()->second.labels;
            if (!result) return move >= told[Told::LENGTH] ? nullptr : at != game.end() && !at->second.picked ? &s.full : &s.fast;
            const int picked = at != game.end() ? at->second.picked : 0;
            if ((at == game.end() || picked) && !went_on[g]) {
                picked_otherwise += picks(*result, s) != picked;
                if (picked) return went_on[g] = true, &rest;
            }
            if (at != game.end()) {
                const float total = std::accumulate(result->visits, result->visits + Told::ACTIONS, 0);
                for (int a = 0; a < Told::ACTIONS; a++) other += at->second.policy[a] != result->visits[a] / total;
                values += at->second.search_value != result->value;
            }
            search.advance(g, int(told[Told::PLAYED + move]));
            return nullptr;
        });
    }
    check("policies are the shares of the visits, those kept from before too", !other);
    check("the search's values are those it had", !values);
    check("fast searches go on where they disagree with the network by enough", !picked_otherwise);
}

SelfPlaySettings picking() {
    SelfPlaySettings s = settings();
    s.full_share = 0.2f, s.pick_loss = 0.1f, s.pick_shift = 0.25f;
    return s;
}
void check_picks() {
    SelfPlaySettings s = picking();
    Player player(s, FADING);
    Samples samples = player.play(2000);
    std::array<int, 4> by{};
    for (const auto& sample : samples) by[sample.picked]++;
    auto count = [&](const char* name) { return player.metrics.at(name); };
    check("the metrics count the picked positions, by why", count("picked") == by[1] + by[2] + by[3] &&
          count("picked_by_loss") == by[1] + by[3] && count("picked_by_shift") == by[2] + by[3]);
    check("there are some of each, and of the others", *std::min_element(by.begin(), by.end()) > 20);
    const Samples more = player.play(1000);
    samples.insert(samples.end(), more.begin(), more.end());
    check_rules(samples), check_search(samples, s);

    // With noise in full searches the first moves are picked as without: it isn't in the fast part, but in the rest
    s.full.noise = 0.5f;
    const Games games = games_of(Player(s, FADING, 2).play(3000));
    Search<Told, NimNetwork, ToldHeads> search(int(games.size()), 100, 1, 99, 4);
    search.set_network(weights, statistics);
    std::vector<const Sample<Told>*> first;
    for (const auto& [id, game] : games) {
        const float* told = game.begin()->second.labels;
        Told::State start{};
        for (int i = 0; i < 2; i++) start.piles[i] = told[Told::FIRST + i];
        search.start(int(first.size()), start), first.push_back(game.count(0) ? &game.at(0) : nullptr);
    }
    SearchOptions rest = rest_of(s);
    rest.noise = 0;
    int otherwise = 0, noisy = 0, picked = 0;
    std::vector<bool> went_on(games.size());
    search.run([&](int g, const SearchResult<Told>* result) -> const SearchOptions* {
        if (!result) return first[g] && !first[g]->picked ? nullptr : &s.fast;
        if (!went_on[g]) {
            otherwise += picks(*result, s) != (first[g] ? first[g]->picked : 0);
            if (first[g]) return went_on[g] = true, picked++, &rest;
            return nullptr;
        }
        const float total = std::accumulate(result->visits, result->visits + Told::ACTIONS, 0);
        bool same = true;
        for (int a = 0; a < Told::ACTIONS; a++) same &= first[g]->policy[a] == result->visits[a] / total;
        noisy += !same;
        return nullptr;
    });
    check("noise begins once a search is picked", !otherwise && picked > 50 && noisy > picked / 2);

    // An outcome is solved at the first position with 8 counters or fewer: that one can be picked, none after it
    s.full.noise = 0;
    int early = 0, late = 0, late_picked = 0;
    for (const auto& sample : Player(s, FADING, 3, 4, Slow{{.solve = 8, .stop = 4}}).play(3000)) {
        const float* told = sample.labels;
        Told::State at{};
        for (int i = 0; i < 2; i++) at.piles[i] = told[Told::FIRST + i];
        bool solved = false;
        for (int m = 0; m < int(told[Told::MOVE]); m++) solved |= Slow::counters(at) <= 8, Told::play(at, int(told[Told::PLAYED + m]));
        (solved ? late : early)++, late_picked += solved && sample.picked;
    }
    check("no search is picked once an outcome was solved", early > 500 && late > 200 && !late_picked);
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
    for (const auto& sample : Player(s, ByTemperature{.start = 0, .end = 0}).play(3000)) {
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

// the games that begin at two piles of 7 are as many as set, from the first ones on, and by a change of it from then on
void check_starts() {
    SelfPlaySettings s = settings();
    s.full.visits = 3, s.full_share = 1;
    Player player(s, FADING, 1, 4, NoEndgame{}, 1);
    auto share = [](const Samples& samples) {
        const Games games = games_of(samples);
        return std::count_if(games.begin(), games.end(), [](const auto& game) {
                   const float* first = game.second.begin()->second.labels + Told::FIRST;
                   return first[0] == 7 && first[1] == 7;
               }) / double(games.size());
    };
    check("the first games begin as the game's own starts say", share(player.play(300)) == 1);
    player.starts.sevens = 0.3f;
    player.play(12000);  // until those have ended
    const Samples more = player.play(12000);
    const double want = 0.3 + 0.7 / 56, games = games_of(more).size();
    check("so do later ones, after a change", fabs(share(more) - want) < 4.5 * sqrt(want * (1 - want) / games));
}

bool same(const Samples& a, const Samples& b) {
    return a.size() == b.size() && !memcmp(a.data(), b.data(), a.size() * sizeof(a[0]));
}

// whether each position has the outcome the rule in toy/endgame.h finds for it, with every move searched in full
void check_endgame(int solve, int stop_at) {
    const Slow endgame{{.solve = solve, .stop = stop_at}};
    SelfPlaySettings s = settings();
    s.full_share = 1;
    Player player(s, FADING, 3, 4, endgame);
    const Samples samples = player.play(solve < 4 ? 1500 : 4000);
    bool whole = true, places = true, results = true, labels = true, distances = true;
    int later = 0, games = 0, unsolved = 0, solved = 0, changed = 0, ended = 0;
    for (const auto& [id, game] : games_of(samples)) {
        // the moves up to the solve point, then those up to the stop, are the start of what each half was told
        const float *first = game.begin()->second.labels, *last = game.rbegin()->second.labels;
        std::vector<Told::State> states(1);
        for (int i = 0; i < 2; i++) states[0].piles[i] = last[Told::FIRST + i];
        states[0].player = (int(last[Told::MOVE]) + int(last[Told::PLAYER])) % 2;
        const int stop = last[Told::SOLVED] ? int(last[Told::SOLVED]) - 1 : int(last[Told::LENGTH]);
        while (states.back().moves < stop) {
            Told::State s = states.back();
            Told::play(s, int(last[Told::PLAYED + s.moves]));
            states.push_back(s);
        }
        auto left = [&](int move) { return Slow::counters(states[move]); };
        // the first position that has few enough; those before it have the outcome of `point`, it or the next one
        // unless the game is over there, and those from it on that of the last
        int reached = 0;
        while (reached < stop && left(reached) > endgame.solve) reached++;
        const int point = reached && reached < stop ? int(first[Told::SOLVED]) - 1 : stop;
        if (reached && reached < stop) {
            places &= point == reached || (point == reached + 1 && !Told::over(states[point]));
            if (Told::over(states[reached + 1])) ended++;
            else if (left(reached) > endgame.stop) games++, later += point > reached;
        }
        // the one it stops at, without a move, is a position too
        whole &= int(game.size()) == stop + (last[Told::SOLVED] > 0);
        if (last[Told::SOLVED]) {
            places &= left(stop) <= endgame.stop && !Told::over(states[stop]);
            for (int m = reached + 1; m < stop; m++) places &= left(m) > endgame.stop;
        } else places &= Told::over(states[stop]);
        float results_of[2] = {};
        for (const auto& [move, sample] : game) {
            const float* told = sample.labels;
            const int at = move < reached ? point : stop;
            const bool over = Told::over(states[at]);
            places &= told[Told::SOLVED] == (over ? 0 : at + 1);
            const float worth = over || !Told::wins(states[at]) ? -1 : 1;  // to the player to move there
            results &= sample.result == (states[at].player == states[move].player ? worth : -worth);
            labels &= over ? told[Told::LENGTH] == at : told[Told::LENGTH] > at;
            distances &= sample.moves_to_outcome == at - move;
            results_of[move >= reached] = move % 2 ? -sample.result : sample.result;
        }
        unsolved += !last[Told::SOLVED], solved += (reached && reached < stop) + (last[Told::SOLVED] > 0);
        changed += reached && reached < stop && results_of[0] != results_of[1];
    }
    check("with an endgame, every position of a game is there up to its stop", whole);
    check("each has its outcome from the right place", places);
    check("and with the right sign", results);
    check("its labels are of the end played from there", labels);
    check("it knows how many moves away that was", distances);
    check("half of the solve points are a move later",
          games > 100 && fabs(later - games / 2.) < 4.5 * sqrt(games / 4.));
    // with few counters left, by the move after which the other half are solved
    if (solve < 4) return check("some games end by the move after their solve point", ended > 100);
    check("some games end by themselves, more don't", unsolved > 10 && unsolved < games / 2);
    // solves of games still going count too
    const double count = double(games_of(samples).size());
    check("the metrics count solves and changed outcomes", player.metrics.at("outcomes_solved") >= solved &&
          fabs(player.metrics.at("outcomes_changed") * player.metrics.at("games_finished") - changed) < 0.5 &&
          changed > 10 && count == player.metrics.at("games_finished"));
}

// with few moves searched in full, many a solve would be of no position's outcome
void check_needless_solves() {
    SelfPlaySettings s = settings();
    s.games = 128, s.full.visits = 3, s.fast.visits = 2, s.full_share = 0.1f;
    Player player(s, FADING, 3, 4, Slow{{.solve = 8, .stop = 4}});
    std::set<std::pair<int, int>> solves;
    for (const auto& sample : player.play(300))
        if (sample.labels[Told::SOLVED]) solves.insert({int(sample.labels[Told::ID]), int(sample.labels[Told::SOLVED])});
    // those of games still going count too, at most one each, as at the second a game ends
    check("nothing is solved for no position", player.metrics.at("outcomes_solved") <= solves.size() + s.games &&
          player.metrics.at("games_finished") > 2 * (solves.size() + s.games) / 3.);
}

// by a file for the games and, if asked, one for their trees
template <class P>
void save_and_load(P& from, P& to, bool trees) {
    const auto path = std::filesystem::temp_directory_path() / ("selfplay_test." + std::to_string(getpid()));
    bool taken = true, early = false;
    auto pass = [&](P& player, bool saving, bool trees) {
        StateFile file(path, saving);
        if (!trees) player.keep(file);
        else if (saving) player.keep_trees(file);
        else taken = player.keep_trees(file);
        if (saving) file.place();
    };
    if (trees) pass(from, true, true), pass(to, false, true), early = taken;  // not its own games yet
    pass(from, true, false), pass(to, false, false);
    if (trees) pass(from, true, true), pass(to, false, true);
    check("trees are taken with their games, and no others", taken && !early);
    std::filesystem::remove(path);
}

// a stop while play() waits for a solver at its end, which it mustn't wait for
template <class P>
void check_stop(P& one, P& stopped) {
    stopped.play(300);  // as `one` has had
    constexpr int LONG = 600;  // so that games it is stuck on end
    Slow::stuck = true;
    std::jthread person([] { usleep(20'000), stop_asked = 1; });
    const bool none = stopped.play(LONG).empty();
    check("a stop doesn't wait for the solver", none && stop_asked && !Slow::gave_up);
    Slow::stuck = false, stop_asked = 0;
    check("and changes nothing either", same(one.play(LONG), stopped.play(LONG)));
}
SelfPlaySettings all_in_full() {
    SelfPlaySettings s = settings();
    s.full_share = 1;
    return s;
}
template <class C, class E = NoEndgame>
void check_repeats(const C& choice, const E& endgame = {}, SelfPlaySettings s = all_in_full()) {
    s.full.visits = 12, s.full.noise = 0.25f;
    Player one(s, choice, 5, 1, endgame), several(s, choice, 5, 7, endgame), other(s, choice, 6, 4, endgame),
        copy(s, choice, 7, 4, endgame);
    const Samples first = one.play(300);
    check("7 threads give what 1 does", same(first, several.play(300)));
    check("another seed doesn't", !same(first, other.play(300)));
    save_and_load(one, copy, true);
    const Samples second = one.play(300);
    check("saving changes nothing", same(second, several.play(300)));
    check("a copy made by saving and loading goes on with the same bits", same(second, copy.play(300)));

    // a third, stopped after some moves and made again
    struct Stopping : C {
        mutable int in = 0;
        int choose(const SearchResult<Told>& found, int moves, const Told::State& at, Random& random) const {
            if (--in == 0) stop_asked = 1;
            return C::choose(found, moves, at, random);
        }
    };
    Player<Stopping, E> stopped(s, {choice}, 5, 4, endgame);
    stopped.play(300), stopped.play(300);
    stopped.choice.in = 200;
    const bool none = stopped.play(300).empty() && stop_asked;
    stop_asked = 0;
    check("one that is stopped returns nothing", none);
    check("made again, it has the bits of one that wasn't", same(one.play(300), stopped.play(300)));
    if constexpr (std::is_same_v<E, Slow>) return check_stop(one, several);

    // of the games that went on from one call to the next, no position is lost
    Samples both = first;
    both.insert(both.end(), second.begin(), second.end());
    check_rules(both), check_share(both, s.full_share);
}
}  // namespace

// Playing with pauses: the same games, whenever the pauses are
template <class P>
Samples in_pieces(P& player, int steps, size_t positions, const std::function<void()>& between = [] {}) {
    Samples all;
    do {
        int asked = 0;
        const Samples more = player.go_on([&] { return ++asked > steps; });
        all.insert(all.end(), more.begin(), more.end());
        between();
    } while (all.size() < positions);
    return all;
}
bool all_in(const Samples& some, const Samples& all) {
    auto bytes = [](const Sample<Told>& s) { return std::string(reinterpret_cast<const char*>(&s), sizeof s); };
    std::set<std::string> there;
    for (const auto& s : all) there.insert(bytes(s));
    return std::all_of(some.begin(), some.end(), [&](const auto& s) { return there.count(bytes(s)); });
}
void check_go_on() {
    SelfPlaySettings s = settings();
    s.full.visits = 12, s.full_share = 0.5f, s.pick_loss = s.pick_shift = 0.2f;
    Player often(s, FADING), seldom(s, FADING);
    // the network changes while batches of the last are on their way, so early: later on hardly a position is
    // new. Then come steps in which the games of before end, as those begun since must know only the new one
    for (Player<ByTemperature>* player : {&often, &seldom}) in_pieces(*player, 3, 0);
    make_network(8);
    for (Player<ByTemperature>* player : {&often, &seldom})
        player->set_network(weights, statistics), in_pieces(*player, 60, 1);
    std::vector<int> epochs;
    bool one_each = true;
    const Samples a = in_pieces(often, 1, 2500, [&] {  // a pause after each step
        one_each &= often.epochs.size() == size_t(often.made);
        epochs.insert(epochs.end(), often.epochs.begin(), often.epochs.end());
        often.epoch++;
    });
    const Samples first = in_pieces(seldom, 10, 1);
    check_rules(a);
    check_search(a, s);
    check("games with many pauses are those with few", first.size() > 100 && all_in(first, a));
    // a game's positions are of the epochs in which they were searched
    bool order = one_each && epochs.size() == a.size(), several = false;
    for (size_t i = 1; order && i < a.size(); i++) {
        if (a[i].labels[Told::ID] != a[i - 1].labels[Told::ID]) continue;
        order &= epochs[i] >= epochs[i - 1], several |= epochs[i] > epochs[i - 1];
    }
    check("each position has the epoch it was searched in", order && several && epochs[0] < often.epoch);

    // saved in the middle of its searches, and loaded by one that has other games
    Player<ByTemperature> later(s, FADING, 9);
    save_and_load(often, later, false), check_rules(later.play(300));

    // outcomes that take long hold up nothing but their own games
    Player waits(s, FADING, 1, 4, Slow{{.solve = 8, .stop = 4}}), never(s, FADING, 1, 4, Slow{{.solve = 8, .stop = 4}});
    Slow::stuck = true;
    int asked = 0;
    Samples late = waits.go_on([&] { return ++asked > 20; });
    const bool waited = Slow::gave_up;
    Slow::stuck = false;
    const Samples early = in_pieces(never, 12, 101);  // how many come at once depends on when they are solved
    while (late.size() < 100000 && !all_in(early, late)) {
        const Samples more = in_pieces(waits, 20, 1);
        late.insert(late.end(), more.begin(), more.end());
    }
    check("it doesn't wait for outcomes, and their games come later", !waited && all_in(early, late));

    // but not more games than it plays. One thread alone solves them itself, so this doesn't depend on the time
    s.games = 64, s.full.visits = 4;
    Player behind(s, FADING, 1, 1, NimEndgame<Told>{.solve = 8, .stop = 4});
    int calls = 0;
    behind.go_on([&] { return ++calls >= 1000; });
    const double unsolved = behind.metrics["games_unsolved"];
    check("with too few CPUs it plays less", unsolved >= 64 && unsolved < 3 * 64);
    check("until they are solved", in_pieces(behind, 20, 2500).size() && behind.metrics["games_unsolved"] < 2 * 64);
}

int main() {
    make_network(7);
    for (const float share : {0.25f, 1.f}) {
        SelfPlaySettings s = settings();
        s.full_share = share;
        Player player(s, FADING);
        const int half = share < 1 ? 1500 : 1000;
        Samples samples = player.play(half);
        check_metrics(samples, player, share);  // all their moves were in this call
        const Samples more = player.play(half);
        samples.insert(samples.end(), more.begin(), more.end());
        check_rules(samples);
        check_search(samples, s);
        check_share(samples, share);
        check_temperature(samples, [](int move) {
            return FADING.end + (FADING.start - FADING.end) * pow(0.5, move / FADING.halflife);
        });
    }
    check_picks();
    check_most_visited();
    check_sample_then_best();
    check_own_choice();
    check_starts();
    check_repeats(SampleThenBest{2}), check_repeats(AnyThenLast{});
    check_endgame(8, 4), check_endgame(3, 1);
    check_needless_solves();
    check_go_on();
    check_repeats(FADING, Slow{{.solve = 8, .stop = 4, .leaves = 5}}, picking());
    printf(failed ? "%d checks FAILED\n" : "all checks passed\n", failed);
    return failed != 0;
}
