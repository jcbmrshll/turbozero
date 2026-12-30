// precision: cpu
// Where self-play's games are solved and stop, against the rule read off each whole game, and the labels
// a solve gives.
#include "../endgame.h"

#include <cstdio>

int failed = 0;
void check(const char* what, bool ok) {
    failed += !ok;
    printf("%-72s %s\n", what, ok ? "ok" : "FAILED");
}

int empty(const Othello::State& s) { return 64 - __builtin_popcountll(s.me) - __builtin_popcountll(s.opp); }

int main() {
    // later in the game than the defaults, where random play passes often and a solve takes microseconds
    const OthelloEndgame endgame{.solve_empties = 10, .stop_low = 4, .stop_high = 6, .leaf_empties = 3};
    Random random{11};
    bool points = true, stops = true, leaves = true, labels = true, over = true;
    int later = 0, reached = 0, on_pass = 0, stop_on_pass = 0, stopped_at[7] = {};
    OthelloEndgame::Solver solver;
    for (int game = 0; game < 2000; game++) {
        std::vector<Othello::State> all{Othello::start(random)};
        while (!Othello::over(all.back())) {
            Othello::State s = all.back();
            int a = random.below(Othello::ACTIONS);
            while (!Othello::legal(s, a)) a = (a + 1) % Othello::ACTIONS;
            Othello::play(s, a);
            all.push_back(s);
        }
        const int last = int(all.size()) - 1;  // where the game is over, which find() never sees
        const Random same{random.next()};
        int point = 0, stop = 0, first = 0;
        while (first < last && empty(all[first]) > 10) first++;
        for (int i = 0; i < last && !stop; i++) {
            const Find find = endgame.find(all[i], point > 0, same);
            if (find == Find::HERE || find == Find::NEXT)
                points &= !point && i == first, point = find == Find::HERE ? i : i + 1;
            if (find == Find::END) stop = i;
        }
        for (int i = 0; i < last; i++) leaves &= endgame.leaf(all[i]) == (empty(all[i]) <= 3);
        if (first + 1 >= last) continue;  // it ended by itself first
        reached++, later += point == first + 1;
        points &= point > 0;
        on_pass += all[point].passed || !all[point].moves;
        if (stop) {
            stopped_at[std::min(empty(all[stop]), 6)]++;
            // where it has as few for the first time, so before a pass there
            stops &= stop > first && empty(all[stop]) <= 6 && empty(all[stop - 1]) > empty(all[stop]);
            stop_on_pass += !all[stop].moves;
        }
        for (int i = first; i < (stop ? stop : last); i++) stops &= empty(all[i]) > 4;

        // each position up to a solve gets its margin, for its own player to move
        for (int at : {point, stop}) {
            if (!at) continue;
            const Othello::State end = solver.end(all[at]);
            const int margin = solver.solver.solve(all[at].me, all[at].opp);
            over &= Othello::over(end) && empty(end) == 0 && !(end.me & end.opp);
            for (int i = at - 3; i <= at; i++) {
                const int want = all[i].player == all[at].player ? margin : -margin;
                float label;
                Othello::labels(all[i], end, &label);
                labels &= label == want && Othello::result(end, all[i].player) == (want > 0) - (want < 0);
            }
        }
    }
    printf("%d games solved, %d a move later, %d beside a pass; stopped at 4 to 6: %d %d %d, %d before a pass\n", reached,
           later, on_pass, stopped_at[4], stopped_at[5], stopped_at[6], stop_on_pass);
    check("each game is solved once, at the first position with few enough or the next", points);
    check("either as often", abs(later - reached / 2) < 100);
    check("it stops at the first position within the number drawn, after that", stops);
    check("each number is drawn", stopped_at[4] > 300 && stopped_at[5] > 300 && stopped_at[6] > 300);
    check("passes are among both", on_pass > 10 && stop_on_pass > 50);
    check("leaves are solved by their empty squares", leaves);
    check("a solve gives a game that is over, on a full board", over);
    check("its margin and result are right for both players", labels);

    // a win by every disc, a loss by every disc, a draw
    for (auto [me, opp, want] : {std::tuple{0x0001ffffffffffffull, 0x007e000000000000ull, 64},
                                 {0x007e000000000000ull, 0x0001ffffffffffffull, -64},
                                 {0xffffffff00000000ull, 0x00000000ffffffffull, 0}})
        for (int player : {0, 1}) {
            const Othello::State end = solver.end(Othello::position(me, opp, player));
            check("a known end", Othello::margin(end, player) == want && Othello::margin(end, 1 - player) == -want);
        }

    // off
    const OthelloEndgame off{.solve_empties = 0, .stop_low = 0, .stop_high = 0, .leaf_empties = 0};
    const Othello::State near = Othello::position(0x0001ffffffffffff, 0x007e000000000000, 0);
    check("at 0 nothing is solved", off.find(near, 0, {1}) == Find::NOTHING && !off.leaf(near));

    // a game may stop at its solve point, but for those solved a move later
    const OthelloEndgame at_once{.solve_empties = 10, .stop_low = 10, .stop_high = 12};
    int next = 0, end = 0;
    for (uint64_t seed = 0; seed < 400; seed++) {
        const Find find = at_once.find(near, 0, {seed});
        next += find == Find::NEXT, end += find == Find::END && at_once.find(near, 1, {seed}) == Find::END;
    }
    check("one that stops where it is solved may still be solved a move later", next + end == 400 && abs(next - 200) < 45);
    printf(failed ? "%d checks FAILED\n" : "all checks passed\n", failed);
    return failed != 0;
}
