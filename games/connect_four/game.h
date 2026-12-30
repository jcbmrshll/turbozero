// Connect Four on bitboards: 7 columns of 6 squares, and four in a row wins. The square at `row`,
// from the bottom, of `column` is bit 7 * column + row. A column's seventh bit stays empty, so that
// no line runs from one column into the next.
#pragma once
#include "../../core/game.h"

struct ConnectFour {
    static constexpr int COLUMNS = 7, ROWS = 6, SQUARES = COLUMNS * ROWS;
    static constexpr int ACTIONS = COLUMNS, MAX_MOVES = SQUARES, SYMMETRIES = 2, LABELS = 0;

    struct State {
        uint64_t me, opp;  // discs of the player to move, and the other's
        int moves;
        bool won;  // by the last move
    };
    struct Input {
        uint64_t me, opp;
    };

    static State start(Random&) { return {}; }
    static bool over(const State& s) { return s.won || s.moves == MAX_MOVES; }
    static int player(const State& s) { return s.moves % 2; }
    static bool legal(const State& s, int column) { return !((s.me | s.opp) >> bit(ROWS - 1, column) & 1); }
    static void play(State& s, int column) {
        const uint64_t discs = s.me | s.opp;
        // one more than a column's discs, as a number, is the lowest empty square
        const uint64_t mine = s.me | ((discs + (1ull << bit(0, column))) & COLUMN << bit(0, column));
        s = {s.opp, mine, s.moves + 1, has_four(mine)};
    }
    static float result(const State& s, int player) { return !s.won ? 0 : player == s.moves % 2 ? -1 : 1; }
    static Input input(const State& s) { return {s.me, s.opp}; }
    static void labels(const State&, const State&, float*) {}

    // for the search (HasPositions): whose discs are whose follows from their number
    struct Position {
        uint64_t me, opp;
        bool operator==(const Position&) const = default;
    };
    static Position position(const State& s) { return {s.me, s.opp}; }
    static int level(const State& s) { return s.moves; }
    static bool may_follow(const State& s, const State& later) {
        const bool same = player(s) == player(later);
        return !(s.me & ~(same ? later.me : later.opp)) && !(s.opp & ~(same ? later.opp : later.me));
    }

    // symmetry 1 is the mirror image
    HD static Input turn(const Input& x, int i) { return i ? Input{mirror(x.me), mirror(x.opp)} : x; }
    HD static int turn_action(int column, int i) { return i ? COLUMNS - 1 - column : column; }
    HD static void turn_labels(const float*, int, float*) {}

    HD static constexpr int bit(int row, int column) { return 7 * column + row; }

  private:
    static constexpr uint64_t COLUMN = 0x7f;
    static bool has_four(uint64_t discs) {
        for (int step : {1, 7, 6, 8}) {  // up, along, and the diagonals down and up
            const uint64_t pairs = discs & discs >> step;
            if (pairs & pairs >> 2 * step) return true;
        }
        return false;
    }
    HD static uint64_t mirror(uint64_t discs) {
        uint64_t m = 0;
        for (int c = 0; c < COLUMNS; c++) m |= (discs >> 7 * c & 0x7f) << 7 * (COLUMNS - 1 - c);
        return m;
    }
};
static_assert(GameLike<ConnectFour> && HasPositions<ConnectFour>);
