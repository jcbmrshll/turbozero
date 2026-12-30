// Self-play: games the network plays against itself, as training positions.
#pragma once
#include <algorithm>
#include <csignal>
#include <iterator>
#include <utility>

#include "endgame.h"
#include "files.h"
#include "move_choice.h"
#include "search.cuh"
#include "starts.h"

inline volatile std::sig_atomic_t stop_asked = 0;  // of the program, by a signal

struct SelfPlaySettings {
    int games = 4096;  // at once
    // Positions evaluated together, at most. The best size depends on the network and the GPU, so a new
    // run on a GPU chooses it (sizes.cuh)
    int play_batch = 1024;
    SearchOptions full, fast;
    float full_share = 0.25f;  // of moves searched in full; only those become positions
    // A fast search that disagrees with the network by as much goes on to the visits of a full one, and its
    // position is stored too: by SearchResult's `loss` or `shift`. 0: none does
    float pick_loss = 0, pick_shift = 0;
};

template <GameLike G, NetworkLike<G> N, class H, MoveChoice<G> C = ByTemperature, Endgame<G> E = NoEndgame>
class SelfPlay {
  public:
    // the same seed gives the same games, whatever the number of threads
    SelfPlay(const SelfPlaySettings& settings, const Starts<G>& starts, int value_head, uint64_t seed, int threads = cpus())
        : settings(settings), starts(starts), search(settings.games, settings.play_batch, value_head, seed, threads),
          solves(search.threads, false) {
        for (int g = 0; g < settings.games; g++) games.push_back(begin(search.random(g))), search.start(g, games[g].state);
    }

    SelfPlaySettings settings;  // may change between calls, but for `games` and `play_batch`
    Starts<G> starts;           // of the games that begin from now on; may change too, as the next
    C choice;                   // of the moves played
    E endgame;                  // where outcomes are found before the end
    Metrics metrics;            // of the last play()

    void set_network(const real_t* weights, Statistics statistics) { search.set_network(weights, statistics); }

    // Plays on until at least `positions` more have come from games that ended, and returns them. No
    // search begins after that, but those under way are finished and their moves played. Games still
    // going are kept for the next call, with what was searched of them.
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
        std::vector<SearchTree<G>> trees_before = search.copy_trees();
        count_from_here();
        search.run([&](int g, const SearchResult<G>* found) -> const SearchOptions* {
            if (found)
                if (const SearchOptions* rest = searched(g, *found)) return rest;
            return stop_asked || made >= positions ? nullptr : next_search(g);
        });
        const double from = seconds_now();
        search.threads.help_until([&] {
            return stop_asked || std::all_of(ended.begin(), ended.end(), [](const Game& game) { return game.solved(); });
        });
        const double solve_wait = seconds_now() - from;
        if (stop_asked) {
            games = games_before, search.put_back(std::move(trees_before)), ended.clear();
            return {};
        }
        const std::vector<Sample<G>> samples = collect(ended);
        ended.clear();
        if (metrics.count("outcomes_solved")) metrics["solve_wait_seconds"] = solve_wait;
        return samples;
    }

    // Plays on until pause() is true, which it asks between two batches, so every few milliseconds. The
    // searches stay as they are and go on at the next call, by another network if there is one. Returns the
    // positions of the games that have ended and whose outcomes are solved. For players on several
    // machines: which positions it returns depends on the time. When more games wait for outcomes than are
    // played, no batch begins until some are solved: with too few CPUs it plays less, and nothing gets old
    template <class Pause>
    std::vector<Sample<G>> go_on(const Pause& pause) {
        auto next = [&](int g, const SearchResult<G>* found) {
            if (found)
                if (const SearchOptions* rest = searched(g, *found)) return rest;
            return next_search(g);
        };
        count_from_here();
        if (!std::exchange(begun, true)) search.begin(next);
        const auto behind = [&] {
            return ended.size() > games.size() &&
                   std::count_if(ended.begin(), ended.end(), [](const Game& g) { return !g.solved(); }) > int64_t(games.size());
        };
        double solve_wait = 0;
        search.go_on(next, [&] {
            if (behind()) {
                const double from = seconds_now();
                search.threads.help_until([&] { return pause() || !behind(); });
                solve_wait += seconds_now() - from;
            }
            return pause();
        });
        const auto rest = std::stable_partition(ended.begin(), ended.end(), [](const Game& g) { return g.solved(); });
        const std::vector<Game> done(std::make_move_iterator(ended.begin()), std::make_move_iterator(rest));
        ended.erase(ended.begin(), rest);
        const std::vector<Sample<G>> samples = collect(done);
        if (metrics.count("outcomes_solved") || !ended.empty())
            metrics.insert({{"games_unsolved", ended.size()}, {"solve_wait_seconds", solve_wait}});
        return samples;
    }
    int epoch = 0;            // of the network's weights: a position remembers it
    std::vector<int> epochs;  // of those that searched each of the positions last returned
    int64_t made = 0;         // positions, in the games that ended during this call

    // Saves or loads the random state and the games still going, which begin new search trees then. With
    // keep_trees() too that is all the next play() depends on: a run stopped and resumed anywhere then has
    // the bits of one that never stopped. Of the outcomes found only the positions are saved, and solved
    // again: which are done depends on the time. After go_on(), games that ended and still wait for an
    // outcome are not saved
    void keep(StateFile& file) {
        for (size_t g = 0; g < games.size(); g++) {
            Game& game = games[g];
            size_t count = game.positions.size(), found = game.found.size();
            file("a game's random", &search.random(g), 1), file("its position", &game.state, 1);
            file("its moves", &game.moves, 1), file("its own number", &game.same, 1);
            file("its solve points", &game.points, 1), file("its samples", &count, 1);
            game.positions.resize(count);
            file("them", game.positions.data(), count);
            file("outcomes found", &found, 1);
            game.found.resize(found);
            for (Found& f : game.found) {
                typename G::State position = file.saving ? f.solve->position : game.state;
                file("the positions before", &f.before, 1), file("the moves before", &f.moves, 1), file("the one solved", &position, 1);
                if (!file.saving) f.solve = solves.ask(position);
            }
            if (!file.saving) search.start(g, game.state);
        }
    }
    // Saves the games' trees, or loads them after keep(): false if they are of another moment than its
    // games. Not after go_on(), whose searches are under way
    bool keep_trees(StateFile& file) {
        Random moment;  // each search draws, so no two moments have the same random states
        for (size_t g = 0; g < games.size(); g++) moment.state = moment.next() ^ search.random(g).state;
        const uint64_t now = moment.state;
        file("the moment the trees are of", &moment.state, 1);
        if (moment.state != now) return false;
        for (size_t g = 0; g < games.size(); g++) search.keep(g, file);
        return true;
    }

  private:
    struct Position {  // searched in full, in a game still going
        typename G::State state;
        float policy[G::ACTIONS], value;
        int epoch, moves;  // the network's epoch, and the game's moves before
        uint8_t picked;
    };
    struct Found {  // the outcome of the positions before number `before`, but for those with an earlier one
        size_t before;
        int moves;  // the game's before the one solved
        typename Solves<G, E>::Ticket solve;
    };
    struct Game {
        typename G::State state;
        Random same;  // what `endgame` draws by: always from here on
        int moves = 0;
        std::vector<Position> positions;
        int points = 0;  // where `endgame` has had something found, whether or not a position was open
        std::vector<Found> found;
        bool full = false;   // whether the search under way is
        uint8_t picked = 0;  // and why it is, if it began as a fast one: see Sample
        bool solved() const {
            return std::all_of(found.begin(), found.end(), [](const Found& f) { return bool(f.solve->done); });
        }
    };
    Game begin(Random& random) const {
        const Random same{~random.state};  // not a draw, so that games without solves don't change by it
        return {starts.start(random), same};
    }

    // Plays game g's move, or returns how its search is to go on, in the same tree. The noise of a full search
    // begins only then, as before it would look like a mistake of the network's. Once an outcome was solved in
    // a game none of its moves is picked: a player with the solver needs no network there
    const SearchOptions* searched(int g, const SearchResult<G>& found) {
        Game& game = games[g];
        if (!game.full && !game.points) {
            if (settings.pick_loss && found.loss >= settings.pick_loss) game.picked |= PICKED_BY_LOSS;
            if (settings.pick_shift && found.shift >= settings.pick_shift) game.picked |= PICKED_BY_SHIFT;
            if (game.picked) {
                game.full = true;
                rest = settings.full, rest.visits -= settings.fast.visits;
                return &rest;
            }
        }
        moved(g, found);
        return nullptr;
    }
    void moved(int g, const SearchResult<G>& found) {  // plays game g's move, once its search is done
        Game& game = games[g];
        Random& random = search.random(g);
        const typename G::State at = game.state;
        const size_t before = game.positions.size();
        if (game.full) game.positions.push_back(position(at, found, game.moves, game.picked));
        const Find find = endgame.find(at, game.points, game.same);
        game.points += find != Find::NOTHING;
        if (find == Find::HERE) solve(game, before, at, game.moves);
        if (find == Find::END) {
            solve(game, game.positions.size(), at, game.moves);
        } else {
            const int action = choice.choose(found, game.moves++, at, random);
            G::play(game.state, action);
            moves++;
            const bool over = G::over(game.state);
            if (find == Find::NEXT) solve(game, before, over ? at : game.state, game.moves - over);
            if (!over) return search.advance(g, action);
        }
        made += game.positions.size();
        ended.push_back(std::exchange(game, begin(random)));
        search.start(g, game.state);
    }
    // `at` is solved for the open ones of the first `before` positions, if there are any
    void solve(Game& game, size_t before, const typename G::State& at, int moves) {
        if (before == (game.found.empty() ? 0 : game.found.back().before)) return;
        game.found.push_back({before, moves, solves.ask(at)}), solved++;
    }
    const SearchOptions* next_search(int g) {
        games[g].full = search.random(g).uniform() < settings.full_share, games[g].picked = 0;
        return games[g].full ? &settings.full : &settings.fast;
    }

    void count_from_here() {
        made = moves = solved = 0;
        since = {double(search.evaluated), double(search.reused), double(search.solved), search.waited, search.held,
                  search.leaves.cpu_seconds(), solves.cpu_seconds()};
        search.endgame = endgame;
    }
    // the positions of games that ended, and the metrics since count_from_here()
    std::vector<Sample<G>> collect(const std::vector<Game>& ended) {
        std::vector<Sample<G>> samples;
        epochs.clear();
        double length = 0, drawn = 0, changed = 0;
        for (const Game& game : ended) {
            size_t p = 0;
            for (const Found& found : game.found)
                for (; p < found.before; p++) samples.push_back(sample(game.positions[p], found.solve->end, found.moves));
            for (; p < game.positions.size(); p++) samples.push_back(sample(game.positions[p], game.state, game.moves));
            for (const Position& position : game.positions) epochs.push_back(position.epoch);
            length += game.moves;
            if (!G::over(game.state) && game.found.empty()) continue;  // it has no positions, so it was never solved
            const float result = G::result(G::over(game.state) ? game.state : game.found.back().solve->end, 0);
            drawn += result == 0;
            changed += !game.found.empty() && G::result(game.found[0].solve->end, 0) != result;
        }
        metrics = {{"games_finished", ended.size()}, {"game_length", length / ended.size()},
                   {"games_drawn", drawn / ended.size()}, {"moves_played", moves},
                   {"positions_evaluated", search.evaluated - since.evaluated},
                   {"evaluations_reused", search.reused - since.reused},
                   {"gpu_wait_seconds", search.waited - since.waited}};
        if (search.solved > since.leaves)
            metrics.insert({{"leaves_solved", search.solved - since.leaves}, {"leaf_wait_seconds", search.held - since.held},
                            {"leaf_cpu_seconds", search.leaves.cpu_seconds() - since.on_leaves}});
        if (solved)
            metrics.insert({{"outcomes_solved", solved}, {"outcomes_changed", changed / ended.size()},
                            {"solve_cpu_seconds", solves.cpu_seconds() - since.solving}});
        if (settings.pick_loss || settings.pick_shift) {  // of the positions returned
            for (const char* name : {"picked", "picked_by_loss", "picked_by_shift"}) metrics[name] = 0;
            for (const Sample<G>& s : samples) {
                metrics["picked"] += s.picked > 0;
                metrics["picked_by_loss"] += (s.picked & PICKED_BY_LOSS) > 0;
                metrics["picked_by_shift"] += (s.picked & PICKED_BY_SHIFT) > 0;
            }
        }
        return samples;
    }

    // The policy learns the shares of all the root's visits, those kept from the move before too
    Position position(const typename G::State& state, const SearchResult<G>& result, int moves, uint8_t picked) const {
        Position p{state, {}, result.value, epoch, moves, picked};
        float total = 0;
        for (int visits : result.visits) total += visits;
        for (int a = 0; a < G::ACTIONS; a++) p.policy[a] = result.visits[a] / total;
        return p;
    }

    static Sample<G> sample(const Position& p, const typename G::State& end, int moves) {
        Sample<G> s{};
        s.input = G::input(p.state);
        for (int a = 0; a < G::ACTIONS; a++) {
            s.policy[a] = p.policy[a];
            s.legal[a / 8] |= G::legal(p.state, a) << a % 8;
        }
        s.result = G::result(end, G::player(p.state)), s.search_value = p.value;
        s.moves_to_outcome = std::min(moves - p.moves, 255), s.picked = p.picked;
        G::labels(p.state, end, s.labels);
        return s;
    }

    Search<G, N, H, E> search;
    SearchOptions rest;  // of a picked search
    std::vector<Game> games;
    std::vector<Game> ended;  // in this call or, after go_on(), those that wait for an outcome
    Solves<G, E> solves;
    bool begun = false;  // by go_on()
    int64_t moves = 0, solved = 0;
    struct {
        double evaluated, reused, leaves, waited, held, on_leaves, solving;
    } since{};  // as count_from_here() found them
};
