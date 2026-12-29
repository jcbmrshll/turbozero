// Self-play: games the network plays against itself, as training positions.
#pragma once
#include "files.h"
#include "search.cuh"

struct SelfPlaySettings {
    int games = 4096;  // at once
    SearchOptions full, fast;
    float full_share = 0.25f;     // of moves searched in full; only those become positions
    float temperature_start = 1, temperature_end = 0;  // of the move played, by its visits
    float temperature_halflife = 8;                    // in moves
};

template <GameLike G, NetworkLike<G> N, class H>
class SelfPlay {
  public:
    // the same seed gives the same games, whatever the number of threads
    SelfPlay(const SelfPlaySettings& settings, int value_head, uint64_t seed, int threads = cpus())
        : settings(settings), search(settings.games, value_head, seed, threads), games(settings.games) {
        for (size_t g = 0; g < games.size(); g++) games[g].state = G::start(search.random(g));
    }

    SelfPlaySettings settings;  // may change between calls, but for `games`
    Metrics metrics;            // of the last play()

    void set_network(const real_t* weights, Statistics statistics) { search.set_network(weights, statistics); }

    // Plays on until at least `positions` more have come from games that ended, and returns them.
    // Games still going are kept for the next call, but not their search trees.
    //
    // Short games end first, so the first calls return too many of them. It evens out: no game is
    // dropped, so the long ones come in the calls after. Where games are about equally long they end
    // together, and a call can return up to a whole game of each more than asked for
    std::vector<Sample<G>> play(int positions) {
        const int64_t evaluated = search.evaluated;
        const double waited = search.waited;
        double searched = 0;
        int64_t moves = 0, ended = 0, length = 0, drawn = 0;
        std::vector<Sample<G>> samples;
        std::vector<int> all(games.size());
        std::vector<char> full(games.size());
        std::vector<SearchOptions> options(games.size());
        std::vector<SearchResult<G>> results;
        for (size_t g = 0; g < games.size(); g++) all[g] = g, search.start(g, games[g].state);
        while (samples.size() < size_t(positions)) {  // a move in every game
            for (size_t g = 0; g < games.size(); g++) {
                full[g] = search.random(g).uniform() < settings.full_share;
                options[g] = full[g] ? settings.full : settings.fast;
            }
            const auto before = now();
            search.run(all, options, results);
            searched += seconds(before);
            for (size_t g = 0; g < games.size(); g++) {
                Game& game = games[g];
                Random& random = search.random(g);
                if (full[g]) game.positions.push_back(position(game.state, results[g]));
                const int action = choose(results[g].visits, game.moves++, random);
                G::play(game.state, action);
                moves++;
                if (!G::over(game.state)) {
                    search.advance(g, action);
                    continue;
                }
                for (const Position& p : game.positions) samples.push_back(sample(p, game.state));
                ended++, length += game.moves, drawn += G::result(game.state, 0) == 0;
                game = {G::start(random), 0, {}};
                search.start(g, game.state);
            }
        }
        metrics = {{"games_finished", ended}, {"game_length", double(length) / ended},
                   {"games_drawn", double(drawn) / ended}, {"moves_played", moves},
                   {"positions_evaluated", search.evaluated - evaluated}, {"search_seconds", searched},
                   {"gpu_wait_seconds", search.waited - waited}};
        return samples;
    }

    // Saves or loads all that the next play() depends on: the random state and the games still
    // going. A run stopped and resumed anywhere then has the bits of one that never stopped
    void keep(StateFile& file) {
        for (size_t g = 0; g < games.size(); g++) {
            Game& game = games[g];
            size_t count = game.positions.size();
            file("a game's random", &search.random(g), 1), file("its position", &game.state, 1);
            file("its moves", &game.moves, 1), file("its samples", &count, 1);
            game.positions.resize(count);
            file("them", game.positions.data(), count);
        }
    }

  private:
    struct Position {  // searched in full, in a game still going
        typename G::State state;
        float policy[G::ACTIONS];
    };
    struct Game {
        typename G::State state;
        int moves = 0;
        std::vector<Position> positions;
    };

    // The policy learns the shares of all the root's visits, those kept from the move before too
    static Position position(const typename G::State& state, const SearchResult<G>& result) {
        Position p{state, {}};
        float total = 0;
        for (int visits : result.visits) total += visits;
        for (int a = 0; a < G::ACTIONS; a++) p.policy[a] = result.visits[a] / total;
        return p;
    }

    static Sample<G> sample(const Position& p, const typename G::State& end) {
        Sample<G> s{};
        s.input = G::input(p.state);
        for (int a = 0; a < G::ACTIONS; a++) {
            s.policy[a] = p.policy[a];
            s.legal[a / 8] |= G::legal(p.state, a) << a % 8;
        }
        s.result = G::result(end, G::player(p.state));
        G::labels(p.state, end, s.labels);
        return s;
    }

    // Draws a move by visits^(1 / temperature). At 0 the power is infinite: 1 for the most visited
    // moves, as many as there are, and 0 for the others
    int choose(const int* visits, int moves, Random& random) const {
        const double temperature = settings.temperature_end + (settings.temperature_start - settings.temperature_end) *
                                                                  exp2(-moves / double(settings.temperature_halflife));
        const double most = *std::max_element(visits, visits + G::ACTIONS);
        double total = 0, up_to[G::ACTIONS];
        for (int a = 0; a < G::ACTIONS; a++) up_to[a] = total += pow(visits[a] / most, 1 / temperature);
        return int(std::upper_bound(up_to, up_to + G::ACTIONS, random.uniform() * total) - up_to);
    }

    static std::chrono::steady_clock::time_point now() { return std::chrono::steady_clock::now(); }
    static double seconds(std::chrono::steady_clock::time_point since) {
        return std::chrono::duration<double>(now() - since).count();
    }

    Search<G, N, H> search;
    std::vector<Game> games;
};
