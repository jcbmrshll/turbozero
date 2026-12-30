// Exact outcomes for the end of self-play's games, in place of the ones their players went on to get.
// The first position with `solve_empties` or fewer empty squares is solved, or for a share of games,
// `solve_later`, the one after it: then either colour is to move there as often. That labels the positions
// before it. The game plays on to a number of empty squares drawn from stop_low to stop_high and ends
// there, solved again for the positions since, so that a mistake between the two still counts. The search
// solves its leaves of `leaf_empties` or fewer, which the network then never learns.
#pragma once
#include "../../core/endgame.h"
#include "game.h"
#include "solver.h"

// What a solve finds. The winner takes a third of the time. A win is then labelled as one by 2 discs,
// whatever it is by, so that is for a program in which no head learns the margin
enum class Exact { MARGIN, WINNER };

template <Exact WHAT = Exact::MARGIN>
struct OthelloEndgame {
    int solve_empties = 18, stop_low = 12, stop_high = 13, leaf_empties = 12;  // 0 for none
    float solve_later = 0.5f;

    std::vector<Setting> list() {
        return {{"solve_empties", &solve_empties, 0, 60, true},
                {"solve_later", &solve_later, 0, 1, true},
                {"stop_low", &stop_low, 0, 60, true},
                {"stop_high", &stop_high, 0, 60, true},
                {"leaf_empties", &leaf_empties, 0, 60, true}};
    }
    static int empties(const Othello::State& s) { return __builtin_popcountll(~(s.me | s.opp)); }
    bool leaf(const Othello::State& at) const { return empties(at) <= leaf_empties; }
    Find find(const Othello::State& before, const Othello::State& at, int found, Random random) const {
        const bool later = random.uniform() < solve_later;
        const int stop = stop_low + int(random.uniform() * (stop_high - stop_low + 1));
        if (empties(later ? before : at) > solve_empties) return Find::NOTHING;
        if (empties(at) <= stop) return Find::END;
        return found ? Find::NOTHING : Find::OUTCOME;
    }

    struct Solver {
        ::Solver solver;
        // A full board with that margin
        Othello::State end(const Othello::State& at) {
            const int margin = WHAT == Exact::WINNER ? 2 * solver.winner(at.me, at.opp) : solver.solve(at.me, at.opp);
            const int mine = (64 + margin) / 2;
            const uint64_t me = mine ? ~0ull >> (64 - mine) : 0;
            return {me, ~me, 0, at.player, false, true};
        }
    };
};
