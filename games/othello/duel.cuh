// The players of duel.h that are networks with a search, and the program that has two of them play.
#pragma once
#include <memory>

#include "../../core/exchange.h"
#include "../../core/search.cuh"
#include "duel.h"

namespace othello::duel {
// Plays the most visited move, of two the one that the network finds likelier, as visits_curve.cuh does. Its trees stay
// through a game, as in play: what it found below the moves that were then made counts on top of `visits`
template <NetworkLike<Othello> N, class H>
class SearchPlayer : public Player {
  public:
    SearchPlayer(const std::vector<Tensor>& tensors, const Side& side, const Settings& settings)
        : options{.visits = side.visits, .prior_temperature = settings.prior_temperature, .value_scale = settings.value_scale},
          search_(settings.together(), settings.together(), value_head(H{}), 1, settings.threads) {
        const std::vector<real_t> all = from_tensors(tensors, side.weights, file_tensors(N::params(), N::STATISTICS));
        const size_t size = all.size() - 2 * N::STATISTICS;
        real_t* weights = device<real_t>(size);
        const Statistics statistics{device<real_t>(N::STATISTICS), device<real_t>(N::STATISTICS)};
        to_device(weights, all.data(), size);
        to_device(statistics.mean, &all[size], N::STATISTICS), to_device(statistics.var, &all[size + N::STATISTICS], N::STATISTICS);
        search_.endgame.leaf_empties = settings.endgame_depth;
        search_.set_network(weights, statistics);
    }

    void start(int place, const Othello::State& at, uint64_t seed) override {
        search_.start(place, at), search_.random(place) = Random{seed};
    }
    void advance(int place, int action) override { search_.advance(place, action); }
    void search(const std::function<bool(int)>& turn, const std::function<bool(int, int)>& moved) override {
        const double before = seconds_now();
        search_.run([&](int place, const SearchResult<Othello>* found) -> const SearchOptions* {
            if (!found) return turn(place) ? &options : nullptr;
            spent.moves++;
            return moved(place, most_visited(place)) ? &options : nullptr;
        });
        spent.seconds += seconds_now() - before, spent.evaluated = search_.evaluated;
    }

  private:
    int most_visited(int place) const {
        int best = -1, most = 0;
        float likeliest = 0;
        search_.tree(place).each_move([&](int action, int visits, float, float prior) {
            if (best < 0 || visits > most || (visits == most && prior > likeliest)) best = action, most = visits, likeliest = prior;
        });
        return best;
    }

    const SearchOptions options;
    Search<Othello, N, H, OthelloEndgame> search_;
};

template <class N>
bool is_of(const std::vector<Tensor>& tensors) {  // whether they are a network's, in the order it writes them
    const std::vector<Param> own = file_tensors(N::params(), N::STATISTICS);
    return std::equal(tensors.begin(), tensors.end(), own.begin(), own.end(),
                      [](const Tensor& t, const Param& p) { return t.name == p.name && t.shape == p.shape; });
}

// A kind of network that the program knows
struct Arch {
    std::string name;
    bool (*is)(const std::vector<Tensor>&);
    std::unique_ptr<Player> (*player)(const std::vector<Tensor>&, const Side&, const Settings&);
};
template <class N, class H>
Arch arch(const char* name) {
    return {name, is_of<N>, [](const std::vector<Tensor>& tensors, const Side& side, const Settings& settings) -> std::unique_ptr<Player> {
                return std::make_unique<SearchPlayer<N, H>>(tensors, side, settings);
            }};
}

// Prints the result, and returns the program's exit status
inline int run(const std::vector<std::string>& words, const std::vector<Arch>& archs) {
    std::string names;
    for (const Arch& a : archs) names += " " + a.name;
    if (words.empty() || words[0] == "-h" || words[0] == "--help")
        return printf("Two networks play each other, from each opening once with either colour. The options:\n%s\nNetworks:%s\n", USAGE, names.c_str()), 2;
    try {
        Settings settings = parse(words);
        std::unique_ptr<Player> players[2];
        const std::vector<Opening> from = openings(settings.openings);
        for (int i = 0; i < 2; i++) {
            Side& side = settings.sides[i];
            const std::vector<Tensor> tensors = read_weights(side.weights);
            const auto found = std::find_if(archs.begin(), archs.end(), [&](const Arch& a) { return side.arch.empty() ? a.is(tensors) : a.name == side.arch; });
            if (found == archs.end())
                throw std::runtime_error((side.arch.empty() ? side.weights + " is of none of the networks" : side.arch + " isn't one of the networks") +
                                         " this program was built with:" + names + ". duel.cu says how to build it with others");
            side.arch = found->name;
            players[i] = found->player(tensors, side, settings);
            printf("%c: %s, %s, %d visits\n", "AB"[i], side.weights.c_str(), side.arch.c_str(), side.visits);
        }
        printf("%d pairs of games, %d games at once\n", settings.openings.pairs, settings.together());
        const double before = seconds_now();
        Duel duel(*players[0], *players[1], from, settings.together(), settings.endgame_depth, settings.openings.seed);
        const std::vector<Pair> pairs = duel.play(
            [](int64_t done, int64_t all) { printf("%lld/%lld squares\n", (long long)done, (long long)all), fflush(stdout); }, settings.threads);
        const double seconds = seconds_now() - before;
        const Player::Spent spent[2] = {players[0]->spent, players[1]->spent};
        fputs(text(settings, pairs, spent, seconds).c_str(), stdout);
        if (!settings.json.empty()) replace_file(settings.json, json(settings, pairs, spent, seconds));
        return 0;
    } catch (const std::exception& e) {
        return fprintf(stderr, "duel: %s\n", e.what()), 1;
    }
}
}  // namespace othello::duel
