// A small network that says how a position is likely to end, by which solver.h picks the moves to try
// first. It never changes an answer, only how soon it is found.
//
// It is donnager's, trained on positions with 10 or more empty squares. Its weights aren't in the
// repo: fetch.sh gets them, once. All threads share the one copy in memory.
//
// It reads the board in 26 places: lines, corners and edges. The way a place's squares are filled
// picks a row of 64 numbers. Those rows' sum, and that of four more for counts of moves and of empty
// squares, goes through one layer that depends on how many squares are empty.
#pragma once
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>

namespace solver {
constexpr int PLACES = 26, WIDTH = 64, MOST_EMPTY = 38;
constexpr int COUNTS = 4, MOST_COUNTED = 31, COUNT_ROWS = 167265;  // rows from there on, 32 for each count
constexpr int VALUE_OF_DISC = 64;                                  // a value is in 64ths of a disc

struct Network {  // as in the file
    alignas(64) int8_t rows[COUNT_ROWS + COUNTS * (MOST_COUNTED + 1)][WIDTH];
    int16_t start[WIDTH];
    int16_t last[MOST_EMPTY + 1][WIDTH];
    int32_t add[MOST_EMPTY + 1];
    int32_t unused[MOST_EMPTY + 1];

    // None if the file isn't there, or is of another size
    static std::unique_ptr<const Network> load(const std::string& path) {
        constexpr size_t SIZE = offsetof(Network, unused) + sizeof unused;
        auto network = std::make_unique<Network>();
        FILE* file = fopen(path.c_str(), "rb");
        if (!file) return nullptr;
        const bool right = fread(network.get(), 1, SIZE, file) == SIZE && fgetc(file) == EOF;
        fclose(file);
        return right ? std::move(network) : nullptr;
    }
    // The one fetch.sh got, null if it didn't
    static const Network* fetched() {
        static const std::unique_ptr<const Network> network = [] {
            const char* home = getenv("HOME");
            const std::string path = std::string(home ? home : "") + "/.cache/turbozero/othello/eval_net.bin";
            auto network = load(path);
            if (!network)
                fprintf(stderr, "Endgames are solved without %s, right but slower: games/othello/fetch.sh gets it\n",
                        path.c_str());
            return network;
        }();
        return network.get();
    }
};

// Squares, and where else on the board they are read: bit i for the i-th of its 8 turns. A row for each
// way to fill them, from `row` on (the file has rows of other shapes too, which it doesn't use)
struct Shape {
    uint64_t squares;
    uint8_t turns;
    int row;
};
inline constexpr Shape SHAPES[] = {
    {0x42ff, 0x53, 0},       {0x070707, 0x0f, 59049},           {0x1f1f, 0xff, 78732},
    {0xff00, 0x53, 137781},  {0x8040201008040201, 0x03, 157464}, {0x80402010080402, 0x0f, 164025},
};
constexpr int turned_square(int square, int turn) {
    if (turn & 4) square = square >> 3 | (square & 7) << 3;
    const bool rows = turn & 4 ? turn & 2 : turn & 1, columns = turn & 4 ? turn & 1 : turn & 2;
    return square ^ (rows ? 56 : 0) ^ (columns ? 7 : 0);
}
// A place's row is a number in base 3, a digit for each square: 0 if it's empty, 1 for a disc of the
// player to move, 2 for the other's
struct Places {
    alignas(64) uint16_t digit[64][32] = {};  // [square][place]: what a 1 there is worth, 0 if it's elsewhere
    uint32_t with[64] = {};                   // the places a square is in, a bit each
    int row[PLACES] = {};
};
inline constexpr Places PLACE = [] {
    Places places;
    int n = 0;
    for (const Shape& shape : SHAPES)
        for (int turn = 0; turn < 8; turn++) {
            if (!(shape.turns >> turn & 1)) continue;
            for (int s = 0; s < 64; s++) {
                const int at = turned_square(s, turn);
                if (!(shape.squares >> at & 1)) continue;
                int digit = 1;
                for (int before = std::popcount(shape.squares & ((1ull << at) - 1)); before; before--) digit *= 3;
                places.digit[s][n] = digit, places.with[s] |= 1u << n;
            }
            places.row[n++] = shape.row;
        }
    return places;
}();
}  // namespace solver
