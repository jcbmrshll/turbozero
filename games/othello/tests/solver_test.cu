// precision: cpu
// The endgame solver, on each kind of processor it has code for that this one can run, and with several
// networks to order its moves by: none, one of random weights, and donnager's if fetch.sh has got it.
#include "../solver.h"

#include <unistd.h>

#include <cstdio>
#include <filesystem>
#include <map>
#include <vector>

#include "../game.h"

// The margin by trying everything, by the rules self-play plays by
int by_trying_all(const Othello::State& s) {
    if (Othello::over(s)) return Othello::margin(s, s.player);
    int best = -64;
    for (int a = 0; a < Othello::ACTIONS; a++)
        if (Othello::legal(s, a)) {
            Othello::State next = s;
            Othello::play(next, a);
            best = std::max(best, -by_trying_all(next));
        }
    return best;
}

struct Known {
    uint64_t me, opp;
    int margin;
};
// From games of a strong network against itself, 5 to 20 empty squares; the player has to pass in some.
// Two other solvers agree on their margins
const Known KNOWN[] = {
    {0xfd5d21654b073e3e, 0x00a0de9ab4f8c080, -4},
    {0x81012dbf9f2a04fe, 0x7e7ed24060d4f800, 14},
    {0x01bfd7b199930201, 0xfe00284e666c7c3e, 4},
    {0x0f39f1f3ed858181, 0x20060e0c127a7e7e, -10},
    {0x3f25170f552040bc, 0x80d8e8f0aadebf00, -2},
    {0x3c948c86162c0482, 0xc0697379e9d3f978, -10},
    {0x26003449c1f0c0fe, 0x19ff4b363e0f3e00, -2},
    {0x3f30fcfcbcfca07f, 0x000f030343031f00, -6},
    {0x9c9ca6d6ecf8b03e, 0x6161592913070e00, -10},
    {0x10000202e4ce0606, 0x2d3ffdfd1b317979, 16},
    {0x00192303abc6fe3f, 0x3e26dcfc54390100, 6},
    {0x747f5b65cbdf2c78, 0x8880a49a3420d080, -12},
    {0xbc05235d4f17213e, 0x40f8dca2b0e89c00, -6},
    {0x0406163a346c7400, 0x7839e945cb9388ff, 2},
    {0xfee25aca8a0c0018, 0x011d253575f37c24, 6},
    {0x9dfefcbcfcbc3c00, 0x000103430303033f, -16},
    {0x80c0bbbbf3fb8000, 0x173e44440c043e3e, 2},
    {0x2123674dd341191f, 0x1e1c18322cbea640, 16},
    {0x3030070707133f00, 0x0e0e78f8f8ec40fd, -14},
    {0x7e6060726e463e40, 0x001f9f8d91b9c088, -8},
    {0x1e0cdce1616a1c00, 0x2173231e1e15227e, -8},
    {0x0f009409f3e31f00, 0x003f6bf60c1c203f, -2},
    {0x0031235d7c64783d, 0x7e8cdca2829a0602, -2},
    {0x0019131f43774f01, 0xe8e0e0e0bc88b0f8, -44},
    {0x7860c099999d803f, 0x041c3c6466627f00, 6},
    {0x0000001692626e7e, 0x383e7fe96d9d1101, 6},
    {0xfdc1b7addde3e100, 0x023e4852221c0800, 12},
    {0x00e4d7e4d6ae9cb8, 0xff18281828506040, -18},
    {0x7e7868d83c7448fc, 0x00041626c28ab602, 0},
    {0x80812199b3c7c500, 0x7c7cde664c383800, -6},
    {0x80e0e4daff3c0800, 0x7f1f1a2400c1341c, -2},
    {0x06e4d7e4d6ae9cb8, 0xf818281828506040, -20},
    {0x0080507f776f4d80, 0xf83d2e000810307e, 10},
    {0x7c0c02170e0d343e, 0x0030fde8f0f24880, -10},
    {0x1e3e0f1222cbb03e, 0x0000f0ed5d340e00, -4},
    {0x00372b2d6d2f333f, 0xff08141212100c00, -4},
    {0x001e8e0ab24b003e, 0x7c6070f44c343e40, -10},
    {0x00122c48247cbc16, 0x7cecd2b6db030020, 4},
    {0x00081064c0e0ac38, 0x1e36ef1b3f1f1201, 2},
    {0x0f007648081c5e00, 0xf0bc88b0f0e0a0fe, -50},
    {0x30382eb788bda000, 0x0040d04877425cfc, -4},
    {0x7800e06262d80c06, 0x00101f1d1d277379, -2},
    {0x98140e677f140c04, 0x04e8f09880eaf088, 4},
    {0xff1ea0dafe3e0400, 0x00e15f2501010101, -20},
    {0x706131351d1c0c1c, 0x089ececa62603020, -2},
    {0x3c001233029e3c20, 0x807eedccfd610000, -6},
    {0x30b8f4f0b8f02800, 0x0c040a0f460e147e, 10},
    {0x7f605c087f7f0000, 0x809fa3f780800000, -12},
    {0x3e3c00220e1c3c70, 0x0001ff5df1614000, -6},
    {0x0404c6edfbeea402, 0x3878391204111800, -26},
    {0x302006aa0b030000, 0x0c1cb954f47c3c7e, -10},
    {0x000001105c383c28, 0x30bcfeefa3c78000, 14},
    {0x18300c5e743c1c38, 0x040df3a18ac22100, 10},
    {0x0004f4fca4f03c14, 0x3e380a025b0e0200, 2},
    {0x088ccfb4c0e03000, 0x301030483f1e0c7c, 0},
    {0x088c001f3f3f7c24, 0x00307ee0c0c00018, -12},
    {0x0401034c00163c08, 0x28bcfcb2ffe80000, -6},
    {0x000115f1f5d7bd3c, 0x28180a0e0a280000, -26},
    {0x183d7e2018182062, 0x0000005f67671d0c, -10},
    {0x0001cde9f5390d04, 0x383c32160a060210, -22},
};
// No empty square, three times; nobody can move, twice; a player without discs,
// twice; a move that takes them all; a pass, then that move
const Known ENDS[] = {
    {~0ull, 0, 64},
    {0xffffffff00000000, 0x00000000ffffffff, 0},
    {0x00000000000000ff, 0xffffffffffffff00, -48},
    {0x000000000000ffff, 0xff00000000000000, 48},
    {0x00000000000000ff, 0xff00000000000000, 0},
    {0, 0xffffffffffff0000, -64},
    {0xffffffffffff0000, 0, 64},
    {0x0001ffffffffffff, 0x007e000000000000, 64},
    {0x007e000000000000, 0x0001ffffffffffff, -64},
};

// Donnager's own values of positions, 10 to 20 empty squares
const Known VALUES[] = {
    {0x1e0cdce1616a1c00, 0x2173231e1e15227e, -23},  {0x7860c099999d803f, 0x041c3c6466627f00, 751},
    {0x7e7868d83c7448fc, 0x00041626c28ab602, 508},  {0x0080507f776f4d80, 0xf83d2e000810307e, 533},
    {0x001e8e0ab24b003e, 0x7c6070f44c343e40, 140},  {0x30382eb788bda000, 0x0040d04877425cfc, -638},
    {0x706131351d1c0c1c, 0x089ececa62603020, 464},  {0x3e3c00220e1c3c70, 0x0001ff5df1614000, 444},
    {0x000001105c383c28, 0x30bcfeefa3c78000, 788},  {0x0004f4fca4f03c14, 0x3e380a025b0e0200, -174},
    {0x1803170914383c00, 0x243c2876ea45020e, 946},
};

int failed = 0;
void check(const char* processor, const char* what, uint64_t me, uint64_t opp, int margin, int right) {
    if (margin == right) return;
    if (failed++ < 20)
        printf("%s, %s: %d for 0x%016lx, 0x%016lx, not %d\n", processor, what, margin, me, opp, right);
}

// Discs the edges' table calls safe are still there after any moves on the edge, tried at random
void check_edges(Random& random) {
    for (int mine = 0; mine < 256; mine++)
        for (int others = 0; others < 256; others++) {
            if (mine & others) continue;
            const int safe = solver::EDGES[mine << 8 | others];
            for (int game = 0; game < 20 && safe; game++) {
                int discs[2] = {mine, others};
                for (int empty = ~(mine | others) & 255; empty;) {
                    const int x = random.below(8), player = random.below(2);
                    if (!(empty >> x & 1)) continue;
                    int &me = discs[player], &opp = discs[!player];
                    empty ^= 1 << x, me |= 1 << x;
                    for (int step : {-1, 1}) {
                        int y = x + step, turned = 0;
                        for (; y >= 0 && y < 8 && opp >> y & 1; y += step) turned |= 1 << y;
                        if (y >= 0 && y < 8 && me >> y & 1) me |= turned, opp &= ~turned;
                    }
                }
                if (safe & ~discs[0] && failed++ < 20)
                    printf("edge %02x, %02x: %02x are called safe, but %02x are left\n", mine, others, safe, discs[0]);
            }
        }
}

// The most the opponent's stable discs leave me, by solver_search.h's rules but one disc at a time
int left_by_stable(uint64_t me, uint64_t opp) {
    const auto on = [](int r, int c) { return r >= 0 && r < 8 && c >= 0 && c < 8; };
    const auto has = [](uint64_t x, int r, int c) { return bool(x >> (8 * r + c) & 1); };
    uint64_t stable = 0;
    for (int edge = 0; edge < 4; edge++) {
        const auto square = [&](int i) { return edge == 0 ? i : edge == 1 ? 56 + i : edge == 2 ? 8 * i : 8 * i + 7; };
        int mine = 0, others = 0;
        for (int i = 0; i < 8; i++) mine |= int(opp >> square(i) & 1) << i, others |= int(me >> square(i) & 1) << i;
        for (int i = 0; i < 8; i++) stable |= uint64_t(solver::EDGES[mine << 8 | others] >> i & 1) << square(i);
    }
    for (uint64_t before = ~stable; before != stable;) {
        before = stable;
        for (int r = 0; r < 8; r++)
            for (int c = 0; c < 8; c++) {
                bool safe = has(opp, r, c);
                for (auto [dr, dc] : {std::pair{0, 1}, {1, 0}, {1, 1}, {1, -1}}) {
                    bool full = true, held = false;
                    for (int way : {1, -1}) {
                        const int y = r + way * dr, x = c + way * dc;
                        held |= !on(y, x) || has(stable, y, x);
                        for (int i = 1; on(r + i * way * dr, c + i * way * dc); i++)
                            full &= has(me | opp, r + i * way * dr, c + i * way * dc);
                    }
                    safe &= full || held;
                }
                if (safe) stable |= 1ull << (8 * r + c);
            }
    }
    return 64 - 2 * __builtin_popcountll(stable);
}

// A network's value for the player to move, straight from what solver_network.h says it is
int by_the_book(const solver::Network& network, const Othello::State& s, int empties) {
    const auto disc = [&](int square) { return s.me >> square & 1 ? 1 : s.opp >> square & 1 ? 2 : 0; };
    std::vector<int> rows;
    for (const solver::Shape& shape : solver::SHAPES)
        for (int turn = 0; turn < 8; turn++) {
            if (!(shape.turns >> turn & 1)) continue;
            int row = 0;
            for (int at = 63; at >= 0; at--)  // the first square is the smallest digit
                for (int square = 0; square < 64; square++)
                    if (shape.squares >> at & 1 && solver::turned_square(square, turn) == at) row = 3 * row + disc(square);
            rows.push_back(shape.row + row);
        }
    int counts[4] = {};
    const Othello::State other = Othello::position(s.opp, s.me, 1);
    for (int square = 0; square < 64; square++) {
        counts[0] += Othello::legal(s, square), counts[1] += Othello::legal(other, square);
        if (disc(square)) continue;
        counts[2] += (solver::NEIGHBOURS[square] & s.opp) != 0, counts[3] += (solver::NEIGHBOURS[square] & s.me) != 0;
    }
    for (int i = 0; i < 4; i++) rows.push_back(solver::COUNT_ROWS + 32 * i + std::min(counts[i], 31));
    int all = 0;
    for (int i = 0; i < 64; i++) {
        int sum = network.start[i];
        for (int row : rows) sum += network.rows[row][i];
        all += std::clamp(sum, 0, 96) * network.last[empties][i];
    }
    return network.add[empties] + (all >> 10);
}
// Perfect play from there, move by move under self-play's rules: legal, over at its end and not before, with that margin
void check_line(const char* processor, const Known& k, const std::vector<uint8_t>& moves) {
    Othello::State s = Othello::position(k.me, k.opp, 0);
    bool right = true;
    for (int a : moves) {
        right &= !Othello::over(s) && Othello::legal(s, a);
        if (right) Othello::play(s, a);
    }
    const auto stuck = [](Othello::State s) { return !s.moves && (Othello::play(s, Othello::PASS), !s.moves); };
    check(processor, "a line's end", k.me, k.opp, right && stuck(s) ? Othello::margin(s, 0) : -99, k.margin);
}

// The search's own value, of a position and of those after each of its moves; and its stable discs
#define CHECK_PARTS(kind)                                                                                        \
    void check_##kind(const solver::Network& network, const Othello::State& s, int n) {                          \
        check(#kind, "the most left", s.me, s.opp, solver::kind::most_left_by_stable(s.me, s.opp),               \
              left_by_stable(s.me, s.opp));                                                                      \
        const int right = by_the_book(network, s, n);                                                            \
        check(#kind, "a value", s.me, s.opp, solver::kind::value(network, s.me, s.opp, n), right);               \
        solver::kind::Reading before;                                                                            \
        solver::kind::read(before, network, s.opp, s.me);                                                        \
        for (int a = 0; a < 64; a++) {                                                                           \
            if (!Othello::legal(s, a)) continue;                                                                 \
            const uint64_t turned = solver::kind::flips(a, s.me, s.opp);                                         \
            const Othello::State next = Othello::position(s.opp ^ turned, s.me ^ turned ^ 1ull << a, 1);         \
            const uint64_t replies = solver::kind::legal_moves(next.me, next.opp);                               \
            const solver::kind::Child child{next.me, next.opp, replies, a};                                      \
            const int value = solver::kind::value_after(network, before, child, turned, n - 1);                  \
            check(#kind, "a value after a move", s.me, s.opp, value, by_the_book(network, next, n - 1));         \
        }                                                                                                        \
    }
CHECK_PARTS(plain)
#if defined(__x86_64__)
#pragma GCC push_options
#pragma GCC target("avx2,bmi,bmi2,lzcnt,popcnt")
CHECK_PARTS(avx2)
#pragma GCC pop_options
#pragma GCC push_options
#pragma GCC target("avx512f,avx512bw,avx512cd,avx512dq,avx512vl,avx2,bmi,bmi2,lzcnt,popcnt")
CHECK_PARTS(avx512)
#pragma GCC pop_options
#endif

// One of random weights, through a file. None is made of a file that is cut off, or that goes on
std::unique_ptr<const solver::Network> made_up(Random& random) {
    auto network = std::make_unique<solver::Network>();
    const auto fill = [&](auto& numbers, int most) {
        for (auto* x = &numbers[0][0]; x < &numbers[0][0] + sizeof numbers / sizeof *x; x++) *x = random.below(2 * most + 1) - most;
    };
    fill(network->rows, 20), fill(network->last, 2000);
    for (int16_t& x : network->start) x = random.below(100);
    for (int32_t& x : network->add) x = random.below(4001) - 2000;  // up to 30 discs, which misleads the passes
    const std::string path = std::filesystem::temp_directory_path() / ("solver_test." + std::to_string(getpid()));
    FILE* file = fopen(path.c_str(), "wb");
    const size_t size = offsetof(solver::Network, unused) + sizeof network->unused;
    fwrite(network.get(), 1, size, file), fclose(file);
    auto loaded = solver::Network::load(path);
    if (!loaded || memcmp(loaded.get(), network.get(), size)) failed++, printf("a network isn't what its file has\n");
    for (size_t wrong : {size + 1, size - 1, size_t(0)}) {
        std::filesystem::resize_file(path, wrong);
        if (solver::Network::load(path)) failed++, printf("a file of %zu bytes is taken for a network\n", wrong);
    }
    std::filesystem::remove(path);
    if (solver::Network::load(path)) failed++, printf("a network of no file\n");
    return loaded;
}

int main() {
    Random random{3};
    check_edges(random);
    std::vector<Known> tried;
    while (tried.size() < 600) {
        Othello::State s = Othello::start(random);
        const int left = random.below(9);  // empty squares to stop at
        while (!Othello::over(s) && __builtin_popcountll(~(s.me | s.opp)) > left) {
            int a = random.below(Othello::ACTIONS);
            while (!Othello::legal(s, a)) a = (a + 1) % Othello::ACTIONS;
            Othello::play(s, a);
        }
        // a game that ended with a pass can't be told from one still to pass, but has the same margin
        tried.push_back({s.me, s.opp, by_trying_all(s)});
    }

    const auto random_network = made_up(random);
    const solver::Network* fetched = solver::Network::fetched();
    const std::vector<Processor>& processors = Solver::processors();
    std::vector<Known> positions(std::begin(KNOWN), std::end(KNOWN));
    positions.insert(positions.end(), tried.begin(), tried.begin() + 200);
    for (const Known& k : positions) {
        const Othello::State s = Othello::position(k.me, k.opp, 0);
        const int n = __builtin_popcountll(~(k.me | k.opp));
        check_plain(*random_network, s, n);
#if defined(__x86_64__)
        for (const Processor& processor : processors) {
            if (processor.search == solver::avx2::solve) check_avx2(*random_network, s, n);
            if (processor.search == solver::avx512::solve) check_avx512(*random_network, s, n);
        }
#endif
    }
    for (const Known& k : VALUES)
        if (fetched) {
            const int n = __builtin_popcountll(~(k.me | k.opp));
            const int value = by_the_book(*fetched, Othello::position(k.me, k.opp, 0), n);
            check("donnager's network", "a value", k.me, k.opp, value, k.margin);
        }

    std::map<std::pair<const solver::Network*, uint64_t>, std::vector<uint8_t>> lines;  // by a position's discs
    for (const Processor& processor : processors)
        for (const solver::Network* network : {(const solver::Network*)nullptr, random_network.get(), fetched}) {
            Solver solver(processor, network), other(processor, network);
            Solver without(processor, nullptr);
            const auto all = [&](const char* what, const auto& positions) {
                for (const Known& k : positions)
                    check(processor.name, what, k.me, k.opp, solver.solve(k.me, k.opp), k.margin);
            };
            all("against trying everything", tried);
            all("an end", ENDS);
            const auto line = [&](const Known& k) {
                const std::vector<uint8_t> moves = solver.line(k.me, k.opp, k.margin);
                check_line(processor.name, k, moves);
                // the same by one that has solved other positions, and by every kind of processor
                check(processor.name, "a line again", k.me, k.opp, other.line(k.me, k.opp, k.margin) == moves, true);
                const auto& first = lines.try_emplace({network, k.me ^ k.opp * 3}, moves).first->second;
                check(processor.name, "a line elsewhere", k.me, k.opp, first == moves, true);
            };
            for (const Known& k : tried) line(k);
            for (const Known& k : ENDS) line(k);
            // the largest take most of the time: only the fastest way
            const bool fastest = &processor == &processors[0] && network == fetched;
            for (const Known& k : KNOWN) {
                if (__builtin_popcountll(~(k.me | k.opp)) > (fastest ? 64 : 14)) continue;
                check(processor.name, "a known margin", k.me, k.opp, solver.solve(k.me, k.opp), k.margin);
                check(processor.name, "the same again", k.me, k.opp, solver.solve(k.me, k.opp), k.margin);
                const Othello::Input turned = Othello::turn({k.me, k.opp}, 1 + random.below(7));
                const int guess = k.margin + int(random.below(41)) - 20;  // changes the time, never the margin
                const int margin = other.solve(turned.me, turned.opp, guess);
                check(processor.name, "a turned board", turned.me, turned.opp, margin, k.margin);
                line(k);
                if (__builtin_popcountll(~(k.me | k.opp)) > 14) continue;
                // the positions after it, of which the solver knows some bounds by now
                for (uint64_t moves = solver::plain::legal_moves(k.me, k.opp); moves; moves &= moves - 1) {
                    const int a = __builtin_ctzll(moves);
                    const uint64_t turned = solver::plain::flips(a, k.me, k.opp);
                    const uint64_t me = k.opp ^ turned, opp = k.me ^ turned ^ 1ull << a;
                    check(processor.name, "after a move", me, opp, solver.solve(me, opp), without.solve(me, opp));
                }
            }
        }
    if (failed) return printf("%d wrong\n", failed), 1;
    printf("solver: %zu positions right, on %zu kinds of processor, %s donnager's network\n",
           tried.size() + std::size(ENDS) + std::size(KNOWN), processors.size(), fetched ? "with" : "without");
}
