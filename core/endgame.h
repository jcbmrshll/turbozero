// Outcomes found before a game is over, by a solver or a table of endgames: self-play labels positions
// with them, and the search takes them in place of the network's values. A game's program names a struct
// like NoEndgame from the game's folder: run<Game, GameNetwork, GameHeads, ByTemperature, MyEndgame>.
#pragma once
#include <atomic>
#include <concepts>
#include <memory>
#include <vector>

#include "clock.h"
#include "game.h"
#include "search_threads.h"
#include "setting.h"

enum class Find {
    NOTHING,  // play on
    OUTCOME,  // this position's outcome is that of the positions before it, but for those that have one
    END       // the same, and the game ends here
};

// clang-format off
template <class E, class G>
concept Endgame = std::copyable<E> && requires(E& endgame, const E& fixed, const typename G::State& before,
                                               const typename G::State& position, int found, Random random,
                                               typename E::Solver& solver) {
    { endgame.list() } -> std::same_as<std::vector<Setting>>;  // its own settings, may be none
    // What to find at `position`, which a move of self-play led to from `before` and where the game isn't
    // over, after `found` outcomes in this game. `random` is the same at each of a game's positions
    { fixed.find(before, position, found, random) } -> std::same_as<Find>;
    // Whether the search is to have `position` solved when it comes to it, and end there. Not that of its
    // root. A game goes on only once its leaf is solved, so these must take far less time than the others
    { fixed.leaf(position) } -> std::same_as<bool>;
    // A game that is over, with the result and labels that perfect play from `position` leads to. It
    // depends on nothing else. Each thread makes itself a Solver
    { solver.end(position) } -> std::same_as<typename G::State>;
};
// clang-format on

struct NoEndgame {
    std::vector<Setting> list() { return {}; }
    template <class State>
    Find find(const State&, const State&, int, Random) const { return Find::NOTHING; }
    template <class State>
    bool leaf(const State&) const { return false; }
    struct Solver {
        template <class State>
        State end(const State& position) { return position; }
    };
};

// Has positions solved by the program's threads while the caller goes on
template <GameLike G, Endgame<G> E>
class Solves {
  public:
    struct Solve {
        const typename G::State position;
        typename G::State end{};
        std::atomic<bool> done = false;
    };
    using Ticket = std::shared_ptr<Solve>;

    Solves(Threads& threads, bool urgent) : threads(threads), urgent(urgent) {}

    Ticket ask(const typename G::State& position) {
        Ticket solve(new Solve{position});
        threads.later(urgent, [solve, spent = spent] {
            static thread_local typename E::Solver solver;
            const double before = seconds_of(CLOCK_THREAD_CPUTIME_ID);
            solve->end = solver.end(solve->position);
            *spent += int64_t(1e9 * (seconds_of(CLOCK_THREAD_CPUTIME_ID) - before));
            solve->done = true;
        });
        return solve;
    }
    double cpu_seconds() const { return 1e-9 * *spent; }  // of all threads, so far

  private:
    Threads& threads;
    const bool urgent;
    const std::shared_ptr<std::atomic<int64_t>> spent = std::make_shared<std::atomic<int64_t>>(0);  // ns
};
