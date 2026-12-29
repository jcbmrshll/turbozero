// Othello on bitboards: square 8 * row + column, row by row from a1 to h8.
#pragma once
#include "../../core/game.h"

struct Othello {
    static constexpr int PASS = 64, ACTIONS = 65;  // a square, or a pass when no square is legal
    static constexpr int MAX_MOVES = 120;          // 60 discs, and no more passes than that
    static constexpr int SYMMETRIES = 8, LABELS = 1;

    struct State {
        uint64_t me, opp, moves;  // discs of the player to move and the other's; the legal squares
        uint8_t player;
        bool passed, over;  // the last move was a pass
    };
    struct Input {
        uint64_t me, opp;
    };

    static State position(uint64_t me, uint64_t opp, int player) {
        return {me, opp, moves(me, opp), uint8_t(player), false, false};
    }
    static State start(Random&) { return position(1ull << 28 | 1ull << 35, 1ull << 27 | 1ull << 36, 0); }
    static bool over(const State& s) { return s.over; }
    static int player(const State& s) { return s.player; }
    static bool legal(const State& s, int a) { return a == PASS ? !s.moves : s.moves >> a & 1; }
    static void play(State& s, int a) {
        const uint64_t flipped = a == PASS ? 0 : flips(s.me, s.opp, 1ull << a);
        const uint64_t mine = a == PASS ? s.me : s.me | flipped | 1ull << a, theirs = s.opp & ~flipped;
        const bool ends = !~(mine | theirs) || !theirs || (s.passed && a == PASS);
        s = {theirs, mine, moves(theirs, mine), uint8_t(s.player ^ 1), a == PASS, ends};
    }
    static float result(const State& s, int player) {
        const int m = margin(s, player);
        return (m > 0) - (m < 0);
    }
    static Input input(const State& s) { return {s.me, s.opp}; }
    // the final disc margin
    static void labels(const State& at, const State& end, float* out) { *out = margin(end, at.player); }

    // Symmetry i is a transpose if i is 4 or more, then i % 4 quarter turns counterclockwise.
    // A quarter turn is a transpose, then the rows reversed
    HD static Input turn(const Input& x, int i) { return {turn(x.me, i), turn(x.opp, i)}; }
    HD static constexpr int turn_action(int a, int i) {
        if (a == PASS) return a;
        int row = i / 4 ? a % 8 : a / 8, col = i / 4 ? a / 8 : a % 8;
        for (int t = 0; t < i % 4; t++) {
            const int r = row;
            row = 7 - col, col = r;
        }
        return row * 8 + col;
    }
    HD static void turn_labels(const float* in, int, float* out) { *out = *in; }

    // player's discs less the other's, the empty squares going to the one ahead
    static int margin(const State& s, int player) {
        const int me = __builtin_popcountll(s.me), opp = __builtin_popcountll(s.opp), lead = me - opp;
        const int m = lead + ((lead > 0) - (lead < 0)) * (64 - me - opp);
        return player == s.player ? m : -m;
    }

  private:
    // the squares a step from b's in direction d, 0 to 7, none past the board's edge
    static uint64_t step(uint64_t b, int d) {
        static constexpr int BY[] = {1, 7, 8, 9};
        static constexpr uint64_t NOT_A = 0xfefefefefefefefe, NOT_H = 0x7f7f7f7f7f7f7f7f;
        static constexpr uint64_t KEPT[] = {NOT_A, NOT_H, ~0ull, NOT_A, NOT_H, NOT_A, ~0ull, NOT_H};
        return (d < 4 ? b << BY[d] : b >> BY[d - 4]) & KEPT[d];
    }
    // the unbroken lines of `discs` that start a step from b's squares
    static uint64_t line(uint64_t b, uint64_t discs, int d) {
        uint64_t l = step(b, d) & discs;
        for (int i = 0; i < 5; i++) l |= step(l, d) & discs;
        return l;
    }
    static uint64_t moves(uint64_t me, uint64_t opp) {
        uint64_t m = 0;
        for (int d = 0; d < 8; d++) m |= step(line(me, opp, d), d);
        return m & ~(me | opp);
    }
    static uint64_t flips(uint64_t me, uint64_t opp, uint64_t square) {
        uint64_t f = 0;
        for (int d = 0; d < 8; d++)
            if (const uint64_t l = line(square, opp, d); step(l, d) & me) f |= l;
        return f;
    }

    HD static uint64_t transpose(uint64_t b) {
        uint64_t t = (b ^ b >> 7) & 0x00aa00aa00aa00aa;
        b ^= t ^ t << 7;
        t = (b ^ b >> 14) & 0x0000cccc0000cccc;
        b ^= t ^ t << 14;
        t = (b ^ b >> 28) & 0x00000000f0f0f0f0;
        return b ^ t ^ t << 28;
    }
    HD static uint64_t reverse_rows(uint64_t b) {
        b = b >> 32 | b << 32;
        b = (b >> 16 & 0x0000ffff0000ffff) | (b & 0x0000ffff0000ffff) << 16;
        return (b >> 8 & 0x00ff00ff00ff00ff) | (b & 0x00ff00ff00ff00ff) << 8;
    }
    HD static uint64_t turn(uint64_t b, int i) {
        if (i / 4) b = transpose(b);
        for (int t = 0; t < i % 4; t++) b = reverse_rows(transpose(b));
        return b;
    }
};
static_assert(GameLike<Othello>);
