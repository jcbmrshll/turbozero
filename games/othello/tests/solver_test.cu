// precision: cpu
// The endgame solver, on each kind of processor it has code for that this one can run.
#include "../solver.h"

#include <cstdio>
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

    const std::vector<Processor>& processors = Solver::processors();
    for (const Processor& processor : processors) {
        Solver solver(processor.search), other(processor.search);
        const auto all = [&](const char* what, const auto& positions) {
            for (const Known& k : positions)
                check(processor.name, what, k.me, k.opp, solver.solve(k.me, k.opp), k.margin);
        };
        all("against trying everything", tried);
        all("an end", ENDS);
        for (const Known& k : KNOWN) {
            // the largest take most of the time: only as the fastest
            if (&processor != &processors[0] && __builtin_popcountll(~(k.me | k.opp)) > 15) continue;
            check(processor.name, "a known margin", k.me, k.opp, solver.solve(k.me, k.opp), k.margin);
            check(processor.name, "the same again", k.me, k.opp, solver.solve(k.me, k.opp), k.margin);
            const Othello::Input turned = Othello::turn({k.me, k.opp}, 1 + random.below(7));
            const int guess = k.margin + int(random.below(41)) - 20;  // changes the time, never the margin
            const int margin = other.solve(turned.me, turned.opp, guess);
            check(processor.name, "a turned board", turned.me, turned.opp, margin, k.margin);
        }
    }
    if (failed) return printf("%d wrong\n", failed), 1;
    printf("solver: %zu positions right, on %zu kinds of processor\n",
           tried.size() + std::size(ENDS) + std::size(KNOWN), processors.size());
}
