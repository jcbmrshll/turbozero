// Self-play: games the network plays against itself, as training positions.
#pragma once
#include <csignal>
#include <utility>

#include "endgame.h"
#include "files.h"
#include "move_choice.h"
#include "search.cuh"

inline volatile std::sig_atomic_t stop_asked = 0;  // of the program, by a signal

struct SelfPlaySettings {
    int games = 4096;  // at once
    // Positions evaluated together, at most. The best size depends on the network and the GPU, so a new
    // run on a GPU chooses it (sizes.cuh)
    int play_batch = 1024;
    SearchOptions full, fast;
    float full_share = 0.25f;  // of moves searched in full; only those become positions
};

template <GameLike G, NetworkLike<G> N, class H, MoveChoice<G> C = ByTemperature, Endgame<G> E = NoEndgame>
class SelfPlay {
  public:
    // the same seed gives the same games, whatever the number of threads
    SelfPlay(const SelfPlaySettings& settings, int value_head, uint64_t seed, int threads = cpus(),
             int solvers = all_cpus())
        : settings(settings), search(settings.games, settings.play_batch, value_head, seed, threads, solvers),
          solves(solvers, true) {
        for (int g = 0; g < settings.games; g++) games.push_back(begin(search.random(g)));
    }

    SelfPlaySettings settings;  // may change between calls, but for `games` and `play_batch`
    C choice;                   // of the moves played; may change too, as the next
    E endgame;                  // where outcomes are found before the end
    Metrics metrics;            // of the last play()

    void set_network(const real_t* weights, Statistics statistics) { search.set_network(weights, statistics); }

    // Plays on until at least `positions` more have come from games that ended, and returns them. No
    // search begins after that, but those under way are finished and their moves played. Games still
    // going are kept for the next call, but not their search trees.
    //
    // Short games end first, and those that need few evaluations, so the first calls return too many
    // of them. It evens out: no game is dropped, so the others come in the calls after. Where games are
    // about equally long they end together, and a call can return up to a whole game of each more than
    // asked for
    //
    // Outcomes are solved while the games go on. At the end it waits for those of the games that ended,
    // however long that takes: which positions it returns must not depend on how fast they are solved
    //
    // Once a stop is asked for, it ends within seconds and returns none, with everything as it was before
    // the call: made again, in this program or a resumed one, the call gives what it would have given
    std::vector<Sample<G>> play(int positions) {
        const std::vector<Game> games_before = games;
        std::vector<Random> random_before;
        for (size_t g = 0; g < games.size(); g++) random_before.push_back(search.random(g));
        const int64_t evaluated = search.evaluated, reused = search.reused, leaves = search.solved;
        const double waited = search.waited, held = search.held, on_leaves = search.leaves.cpu_seconds();
        const double solving = solves.cpu_seconds();
        int64_t moves = 0, made = 0, solved = 0;
        std::vector<Game> ended;
        search.endgame = endgame;
        for (size_t g = 0; g < games.size(); g++) search.start(g, games[g].state);
        search.run([&](int g, const SearchResult<G>* found) -> const SearchOptions* {
            Game& game = games[g];
            Random& random = search.random(g);
            if (found) {
                if (game.full) game.positions.push_back(position(game.state, *found));
                const int action = choice.choose(*found, game.moves++, game.state, random);
                const typename G::State before = game.state;
                G::play(game.state, action);
                moves++;
                const bool over = G::over(game.state);
                const Find find = over ? Find::END : endgame.find(before, game.state, game.found.size(), game.same);
                if (!over && find != Find::NOTHING)
                    game.found.push_back({game.positions.size(), solves.ask(game.state)}), solved++;
                if (find != Find::END) search.advance(g, action);
                else {
                    made += game.positions.size();
                    ended.push_back(std::exchange(game, begin(random)));
                    search.start(g, game.state);
                }
            }
            if (stop_asked || made >= positions) return nullptr;
            game.full = random.uniform() < settings.full_share;
            return game.full ? &settings.full : &settings.fast;
        });
        const double from = seconds_now();
        for (const Game& game : ended)
            for (const Found& found : game.found)
                while (!found.solve->done && !stop_asked) usleep(200);
        const double solve_wait = seconds_now() - from;
        if (stop_asked) {
            games = games_before;
            for (size_t g = 0; g < games.size(); g++) search.random(g) = random_before[g];
            return {};
        }
        std::vector<Sample<G>> samples;
        double length = 0, drawn = 0, changed = 0;
        for (const Game& game : ended) {
            size_t p = 0;
            for (const Found& found : game.found)
                for (; p < found.before; p++) samples.push_back(sample(game.positions[p], found.solve->end));
            for (; p < game.positions.size(); p++) samples.push_back(sample(game.positions[p], game.state));
            const float result = G::result(G::over(game.state) ? game.state : game.found.back().solve->end, 0);
            length += game.moves, drawn += result == 0;
            changed += !game.found.empty() && G::result(game.found[0].solve->end, 0) != result;
        }
        metrics = {{"games_finished", ended.size()}, {"game_length", length / ended.size()},
                   {"games_drawn", drawn / ended.size()}, {"moves_played", moves},
                   {"positions_evaluated", search.evaluated - evaluated},
                   {"evaluations_reused", search.reused - reused}, {"gpu_wait_seconds", search.waited - waited}};
        if (search.solved > leaves)
            metrics.insert({{"leaves_solved", search.solved - leaves}, {"leaf_wait_seconds", search.held - held},
                            {"leaf_cpu_seconds", search.leaves.cpu_seconds() - on_leaves}});
        if (solved)
            metrics.insert({{"outcomes_solved", solved}, {"outcomes_changed", changed / ended.size()},
                            {"solve_wait_seconds", solve_wait}, {"solve_cpu_seconds", solves.cpu_seconds() - solving}});
        return samples;
    }

    // Saves or loads all that the next play() depends on: the random state and the games still
    // going. A run stopped and resumed anywhere then has the bits of one that never stopped. Of the
    // outcomes found only the positions are saved, and solved again: which are done depends on the time
    void keep(StateFile& file) {
        for (size_t g = 0; g < games.size(); g++) {
            Game& game = games[g];
            size_t count = game.positions.size(), found = game.found.size();
            file("a game's random", &search.random(g), 1), file("its position", &game.state, 1);
            file("its moves", &game.moves, 1), file("its own number", &game.same, 1), file("its samples", &count, 1);
            game.positions.resize(count);
            file("them", game.positions.data(), count);
            file("outcomes found", &found, 1);
            game.found.resize(found);
            for (Found& f : game.found) {
                typename G::State position = file.saving ? f.solve->position : game.state;
                file("the positions before", &f.before, 1), file("the one solved", &position, 1);
                if (!file.saving) f.solve = solves.ask(position);
            }
        }
    }

  private:
    struct Position {  // searched in full, in a game still going
        typename G::State state;
        float policy[G::ACTIONS], value;
    };
    struct Found {  // the outcome of the positions before number `before`, but for those with an earlier one
        size_t before;
        typename Solves<G, E>::Ticket solve;
    };
    struct Game {
        typename G::State state;
        Random same;  // what `endgame` draws by: always from here on
        int moves = 0;
        std::vector<Position> positions;
        std::vector<Found> found;
        bool full = false;  // whether the search under way is
    };
    static Game begin(Random& random) {
        const Random same{~random.state};  // not a draw, so that games without solves don't change by it
        return {G::start(random), same};
    }

    // The policy learns the shares of all the root's visits, those kept from the move before too
    static Position position(const typename G::State& state, const SearchResult<G>& result) {
        Position p{state, {}, result.value};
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
        s.result = G::result(end, G::player(p.state)), s.search_value = p.value;
        G::labels(p.state, end, s.labels);
        return s;
    }

    Search<G, N, H, E> search;
    std::vector<Game> games;
    Solves<G, E> solves;
};
