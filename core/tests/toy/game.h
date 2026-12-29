// Nim with two piles of up to 7: take 1 to 3 from one pile; whoever can't move loses. The player
// to move wins exactly when the piles differ modulo 4, so a search can be checked against it.
#pragma once
#include "../../game.h"

struct Nim {
    struct State {
        uint8_t piles[2], player, moves;
    };
    struct Input {
        uint8_t piles[2];
    };
    static constexpr int ACTIONS = 6;  // 1 to 3 from the first pile, then from the second
    static constexpr int MAX_MOVES = 14, SYMMETRIES = 2, LABELS = 1;

    static State start(Random& random) { return {{uint8_t(random.below(8)), uint8_t(1 + random.below(7))}, 0, 0}; }
    static bool over(const State& s) { return !s.piles[0] && !s.piles[1]; }
    static int player(const State& s) { return s.player; }
    static bool legal(const State& s, int a) { return a % 3 + 1 <= s.piles[a / 3]; }
    static void play(State& s, int a) { s.piles[a / 3] -= a % 3 + 1, s.player ^= 1, s.moves++; }
    static float result(const State& s, int player) { return player == s.player ? -1 : 1; }
    static Input input(const State& s) { return {{s.piles[0], s.piles[1]}}; }
    // how many moves were left
    static void labels(const State& at, const State& end, float* out) { *out = end.moves - at.moves; }

    // symmetry 1 swaps the piles
    HD static Input turn(const Input& x, int s) { return s ? Input{{x.piles[1], x.piles[0]}} : x; }
    HD static int turn_action(int a, int s) { return s ? (a + 3) % 6 : a; }
    HD static void turn_labels(const float* in, int, float* out) { *out = *in; }

    static bool wins(const State& s) { return s.piles[0] % 4 != s.piles[1] % 4; }
};
static_assert(GameLike<Nim>);
