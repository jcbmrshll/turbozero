// The exact result of an Othello position near the end of a game: the final disc margin when both
// sides play perfectly, the empty squares going to the winner.
//
//     Solver solver;                               // a thread's own
//     int margin = solver.solve(me, opp);          // of the player to move
//     int margin = solver.solve(me, opp, guess);   // the same, a little sooner if the guess is close
//     std::vector<uint8_t> moves = solver.line(me, opp, margin);   // and how both sides play to get there
//
// A network says which moves to try first, if fetch.sh has got its weights: solver_network.h.
//
// Meant for up to about 20 empty squares. It takes any position, but the time more than doubles with
// each empty square. What it learns of one position it keeps for the next ones.
//
// The search itself is in solver_search.h, compiled here for three kinds of processor. The one that
// suits the machine is chosen as it runs, as a program may be built on another.
#pragma once
#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

#include "solver_network.h"

namespace solver {
constexpr uint64_t NOT_A = 0xfefefefefefefefe, NOT_H = 0x7f7f7f7f7f7f7f7f;  // all but a column
constexpr uint64_t COLUMN_A = ~NOT_A, CORNERS = 0x8100000000000081, BORDER = 0xff818181818181ff;
constexpr int NONE = 64, INF = 65, UNKNOWN = INT32_MIN;  // no square; beyond any margin; no value or guess
constexpr int MAX_MOVES = 60;       // an empty square each

// Up to MID empties a table keeps bounds only, one position to a slot, the newest. Those with SMALL
// or fewer have their own: there are so many that they would crowd out the others
constexpr int SHALLOW = 5, SMALL = 6, MID = 11;
constexpr int SMALL_BITS = 13, MID_BITS = 15, DEEP_BITS = 14;

struct __attribute__((packed)) Slot {
    uint64_t me, opp;
    int8_t lower, upper;

    bool is(uint64_t p, uint64_t o) const { return me == p && opp == o; }
};
// Above MID, two to a line of the cache: bounds, and the best move
struct alignas(32) Entry {
    uint64_t me, opp;
    int8_t lower, upper;
    uint8_t move, empties;
    uint8_t pass;    // the one the bounds are from, 0 if they are certain
    uint32_t solve;  // the solve that stored it
};

struct Tables {
    Slot small[1 << SMALL_BITS], mid[1 << MID_BITS];
    alignas(64) Entry deep[1 << DEEP_BITS];
    uint32_t solve = 0;
    uint64_t nodes = 0;
    const Network* network = nullptr;
    int pass = 0, margin = 0;  // which of a solve's first passes, and how far from alpha it trusts values; or 0
};

inline int count(uint64_t x) { return __builtin_popcountll(x); }

inline int final_margin(uint64_t me, uint64_t opp) {
    const int lead = count(me) - count(opp), empty = 64 - count(me | opp);
    return lead + ((lead > 0) - (lead < 0)) * empty;
}

// From each square to the board's edge: right, down, down left, down right, and the other way
struct Rays {
    alignas(64) uint64_t up[64][4], down[64][4];
};
inline constexpr Rays RAYS = [] {
    Rays rays{};
    constexpr int ROW[] = {0, 1, 1, 1}, COLUMN[] = {1, 0, -1, 1};
    for (int s = 0; s < 64; s++)
        for (int d = 0; d < 4; d++)
            for (int sign : {1, -1})
                for (int r = s / 8 + sign * ROW[d], c = s % 8 + sign * COLUMN[d]; r >= 0 && r < 8 && c >= 0 && c < 8;
                     r += sign * ROW[d], c += sign * COLUMN[d])
                    (sign > 0 ? rays.up : rays.down)[s][d] |= 1ull << (8 * r + c);
    return rays;
}();

inline constexpr std::array<uint64_t, 64> NEIGHBOURS = [] {
    std::array<uint64_t, 64> t{};
    for (int s = 0; s < 64; s++)
        for (int d = 0; d < 64; d++) {
            const int r = s / 8 - d / 8, c = s % 8 - d % 8;
            if (s != d && r * r <= 1 && c * c <= 1) t[s] |= 1ull << d;
        }
    return t;
}();

// The last empty square's flips are counted line by line. [x << 8 | mine]: on a line of 8, what a move at
// x turns, all but `mine` being the other's. Shorter lines go on as the other's, which turns nothing
inline constexpr auto FLIPS_IN_LINE = [] {
    std::array<uint8_t, 8 * 256> t{};
    for (int x = 0; x < 8; x++)
        for (int mine = 0; mine < 256; mine++)
            for (int step : {1, -1}) {
                int y = x + step, n = 0;
                while (y >= 0 && y < 8 && !(mine >> y & 1)) y += step, n++;
                if (y >= 0 && y < 8) t[x << 8 | mine] += n;
            }
    return t;
}();
struct Line {
    uint64_t squares;  // none if there are only 1 or 2: nothing can turn there
    uint64_t gather;   // times this, they are in the top byte: by column, or by row if it's a column
    uint16_t at;       // where a square's part of FLIPS_IN_LINE starts,
    uint16_t packed;   // and where if they are gathered one next to the other
};
inline constexpr auto LINES = [] {  // a square's row, column and diagonals
    std::array<std::array<Line, 4>, 64> t{};
    for (int s = 0; s < 64; s++)
        for (int i = 0; i < 4; i++) {
            Line& line = t[s][i];
            for (int d = 0; d < 64; d++) {
                const int r = d / 8 - s / 8, c = d % 8 - s % 8;
                if (i == 0 ? r == 0 : i == 1 ? c == 0 : i == 2 ? r == c : r == -c) line.squares |= 1ull << d;
            }
            if (std::popcount(line.squares) < 3) line.squares = 0;
            line.gather = i == 1 ? 0x0102040810204080 >> s % 8 : COLUMN_A;
            line.at = (i == 1 ? s / 8 : s % 8) << 8;
            line.packed = std::popcount(line.squares & ((1ull << s) - 1)) << 8;
        }
    return t;
}();

// [mine << 8 | other's]: which of my discs on an edge can never be turned, by moves on that edge, the
// only ones that could. Made when first used, from full edges down: a disc is safe if it is after
// every move
inline const std::array<uint8_t, 65536>& edge_table() {
    static const auto table = [] {
        auto t = std::make_unique<std::array<uint8_t, 65536>>();
        const auto play = [](int x, int& me, int& opp) {
            me |= 1 << x;
            for (int step : {1, -1}) {
                int y = x + step, run = 0;
                while (y >= 0 && y < 8 && opp >> y & 1) run |= 1 << y, y += step;
                if (y >= 0 && y < 8 && me >> y & 1) me |= run, opp &= ~run;
            }
        };
        for (int full = 255; full >= 0; full--)  // a move only adds discs, so its result is there already
            for (int mine = full;; mine = (mine - 1) & full) {
                int safe = mine;
                for (int x = 0; x < 8; x++) {
                    if (full >> x & 1) continue;
                    int me = mine, opp = full & ~mine;
                    play(x, me, opp), safe &= (*t)[me << 8 | opp];
                    me = mine, opp = full & ~mine;
                    play(x, opp, me), safe &= (*t)[me << 8 | opp];
                }
                (*t)[mine << 8 | (full & ~mine)] = safe;
                if (!mine) break;
            }
        return t;
    }();
    return *table;
}
inline const uint8_t* const EDGES = edge_table().data();

// A square's worth as a move by its place in its quarter of the board: corners best, those beside them worst
inline constexpr std::array<uint8_t, 64> SQUARE_VALUE = [] {
    constexpr int IN_QUARTER[4][4] = {{16, 2, 12, 10}, {2, 0, 4, 6}, {12, 4, 8, 6}, {10, 6, 6, 0}};
    std::array<uint8_t, 64> t{};
    for (int s = 0; s < 64; s++) t[s] = IN_QUARTER[std::min(s / 8, 7 - s / 8)][std::min(s % 8, 7 - s % 8)];
    return t;
}();
inline constexpr uint64_t QUARTER = 0x0f0f0f0f;
constexpr uint64_t quarter_of(int s) { return QUARTER << (s / 32 * 32 + s % 8 / 4 * 4); }
}  // namespace solver

#if defined(__x86_64__)
#include <immintrin.h>
#pragma GCC push_options
#pragma GCC target("avx512f,avx512bw,avx512cd,avx512dq,avx512vl,avx2,bmi,bmi2,lzcnt,popcnt")
#define SOLVER_AVX512
namespace solver::avx512 {
#include "solver_search.h"
}
#undef SOLVER_AVX512
#pragma GCC pop_options
#pragma GCC push_options
#pragma GCC target("avx2,bmi,bmi2,lzcnt,popcnt")
namespace solver::avx2 {
#include "solver_search.h"
}
#pragma GCC pop_options
#endif
namespace solver::plain {
#include "solver_search.h"
}

struct Processor {  // a kind of it, and the search compiled for that
    const char* name;
    int (*search)(solver::Tables&, uint64_t me, uint64_t opp, int guess);
    int (*line)(solver::Tables&, uint64_t me, uint64_t opp, int margin, uint8_t* moves);
};

class Solver {
  public:
    explicit Solver(const Processor& processor = processors()[0],
                    const solver::Network* network = solver::Network::fetched())
        : processor(processor), tables(new solver::Tables{}) {
        tables->network = network;
    }

    // The margin for the player to move, whose discs are `me`. One close to `guess` is found sooner
    int solve(uint64_t me, uint64_t opp, int guess = solver::UNKNOWN) { return processor.search(*tables, me, opp, guess); }
    // The moves of perfect play until nobody can move, a pass as the game's 64, by a position's margin. Which of
    // several best moves it takes depends on the position alone, and on whether there is a network
    std::vector<uint8_t> line(uint64_t me, uint64_t opp, int margin) {
        std::vector<uint8_t> moves(2 * solver::MAX_MOVES);
        moves.resize(processor.line(*tables, me, opp, margin, moves.data()));
        return moves;
    }
    uint64_t nodes() const { return tables->nodes; }  // positions the last solve looked at

    // Those this machine can run, the fastest first
    static const std::vector<Processor>& processors() {
        static const std::vector<Processor> all = [] {
            std::vector<Processor> all;
#if defined(__x86_64__)
            if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("bmi2") && __builtin_cpu_supports("lzcnt")) {
                if (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") &&
                    __builtin_cpu_supports("avx512cd") && __builtin_cpu_supports("avx512dq") &&
                    __builtin_cpu_supports("avx512vl"))
                    all.push_back({"AVX-512", solver::avx512::solve, solver::avx512::line});
                all.push_back({"AVX2", solver::avx2::solve, solver::avx2::line});
            }
#endif
            all.push_back({"any", solver::plain::solve, solver::plain::line});
            return all;
        }();
        return all;
    }

  private:
    Processor processor;
    std::unique_ptr<solver::Tables> tables;
};
