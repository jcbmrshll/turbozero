// Nim's outcomes by its rule: solved once `solve` counters or fewer are left or, in half of the games, a
// move later; again where the game stops, at `stop` or fewer; and in the search at `leaf` or fewer.
#pragma once
#include "../../endgame.h"
#include "game.h"

template <class G = Nim>
struct NimEndgame {
    int solve = 0, stop = 0, leaves = 0;

    std::vector<Setting> list() {
        return {{"solve", &solve, 0, 14, true}, {"stop", &stop, 0, 14, true}, {"leaves", &leaves, 0, 14, true}};
    }
    static int counters(const Nim::State& s) { return s.piles[0] + s.piles[1]; }
    bool leaf(const typename G::State& at) const { return counters(at) <= leaves; }
    Find find(const typename G::State& before, const typename G::State& at, int found, Random random) const {
        if (counters(random.below(2) ? before : at) > solve) return Find::NOTHING;
        return counters(at) <= stop ? Find::END : found ? Find::NOTHING : Find::OUTCOME;
    }
    struct Solver {
        // Plays on: to equal piles modulo 4 where it can, or by one counter
        typename G::State end(const typename G::State& at) {
            typename G::State s = at;
            while (!G::over(s)) {
                int best = -1;
                for (int a = 0; a < G::ACTIONS; a++) {
                    if (!G::legal(s, a)) continue;
                    typename G::State next = s;
                    G::play(next, a);
                    if (best < 0 || !G::wins(next)) best = a;
                }
                G::play(s, best);
            }
            return s;
        }
    };
};
