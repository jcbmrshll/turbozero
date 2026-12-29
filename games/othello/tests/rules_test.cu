// The rules: known counts of games, random games against rules written plainly on an array, and
// the 8 symmetries.
#include <cstdio>
#include <cstring>

#include "../../../core/gpu.h"
#include "../game.h"

namespace {
int failed = 0;
void report(const char* what, long wrong) {
    failed += wrong != 0;
    printf("%-60s %ld wrong%s\n", what, wrong, wrong ? "   FAILED" : "");
}

long perft(const Othello::State& s, int depth) {
    if (!depth || Othello::over(s)) return !depth;
    long games = 0;
    for (int a = 0; a < Othello::ACTIONS; a++) {
        if (!Othello::legal(s, a)) continue;
        Othello::State next = s;
        Othello::play(next, a);
        games += perft(next, depth - 1);
    }
    return games;
}

// a game on an array of squares: 0 empty, else 1 + the player whose disc is there
struct Plain {
    int discs[64] = {}, player = 0, passes = 0;

    explicit Plain(const Othello::State& s) : player(s.player) {
        for (int i = 0; i < 64; i++) discs[i] = s.me >> i & 1 ? 1 + player : s.opp >> i & 1 ? 2 - player : 0;
    }
    // plays on square a if `now`; how many discs that flips
    int place(int a, bool now) {
        if (discs[a]) return 0;
        int flipped = 0;
        for (int dy = -1; dy <= 1; dy++)
            for (int dx = -1; dx <= 1; dx++) {
                int r = a / 8 + dy, c = a % 8 + dx, n = 0;
                auto on = [&] { return r >= 0 && r < 8 && c >= 0 && c < 8; };
                for (; on() && discs[r * 8 + c] == 2 - player; r += dy, c += dx) n++;
                if (!n || !on() || discs[r * 8 + c] != 1 + player) continue;
                flipped += n;
                for (int k = 1; now && k <= n; k++) discs[(a / 8 + k * dy) * 8 + a % 8 + k * dx] = 1 + player;
            }
        if (now) discs[a] = 1 + player;
        return flipped;
    }
    bool legal(int a) {
        if (a < 64) return place(a, false);
        for (int b = 0; b < 64; b++)
            if (place(b, false)) return false;
        return true;
    }
    void play(int a) {
        if (a < 64) place(a, true), passes = 0;
        else passes++;
        player = 1 - player;
    }
    int count(int of) const {
        int n = 0;
        for (int d : discs) n += d == of;
        return n;
    }
    bool over() const { return passes == 2 || !count(0) || !count(1) || !count(2); }
};

bool same(const Othello::Input& a, const Othello::Input& b) { return a.me == b.me && a.opp == b.opp; }

__global__ void k_turn(const Othello::Input* x, Othello::Input* out, int* actions) {
    const int i = blockIdx.x, a = threadIdx.x;
    if (a < 8) out[i * 8 + a] = Othello::turn(x[i], a);
    if (i < 8) actions[i * Othello::ACTIONS + a] = Othello::turn_action(a, i);
}
}  // namespace

int main() {
    Random random{1};
    const long known[] = {4, 12, 56, 244, 1396, 8200, 55092, 390216, 3005288};
    long wrong = 0;
    for (int depth = 1; depth <= 9; depth++) wrong += perft(Othello::start(random), depth) != known[depth - 1];
    report("games of 1 to 9 moves", wrong);

    // the shortest win: Black takes every disc on its fifth move
    Othello::State s = Othello::start(random);
    wrong = 0;
    for (const char* move : {"e6", "f4", "e3", "f6", "g5", "d6", "e7", "f5", "c5"}) {
        const int a = (move[1] - '1') * 8 + move[0] - 'a';
        wrong += Othello::over(s) || !Othello::legal(s, a);
        Othello::play(s, a);
    }
    float label[2];
    Othello::labels(Othello::start(random), s, &label[0]), Othello::labels(s, s, &label[1]);
    wrong += !Othello::over(s) || Othello::result(s, 0) != 1 || Othello::result(s, 1) != -1;
    report("a win by taking every disc", wrong + (label[0] != 64) + (label[1] != -64));

    long moves = 0, plays = 0, ends = 0, scores = 0, turned_moves = 0, turned_plays = 0;
    int passes = 0, passed_out = 0, full = 0, draws = 0;
    std::vector<Othello::Input> inputs;
    for (int game = 0; game < 2000; game++) {
        s = Othello::start(random);
        Plain plain(s);
        std::vector<Othello::State> states;
        while (!Othello::over(s)) {
            int legal[Othello::ACTIONS], n = 0;
            for (int a = 0; a < Othello::ACTIONS; a++) {
                moves += Othello::legal(s, a) != plain.legal(a);
                if (Othello::legal(s, a)) legal[n++] = a;
            }
            if (!n) break;
            const int a = legal[random.below(n)];
            Othello::State next = s;
            Othello::play(next, a);
            for (int i = 0; i < 8; i++) {
                const Othello::Input x = Othello::turn(Othello::input(s), i);
                Othello::State t = Othello::position(x.me, x.opp, s.player);
                for (int b = 0; b < Othello::ACTIONS; b++)
                    turned_moves += Othello::legal(s, b) != Othello::legal(t, Othello::turn_action(b, i));
                Othello::play(t, Othello::turn_action(a, i));
                turned_plays += !same(Othello::input(t), Othello::turn(Othello::input(next), i));
            }
            states.push_back(s), inputs.push_back(Othello::input(s));
            s = next, plain.play(a);
            passes += a == Othello::PASS;
            const Plain now(s);
            plays += memcmp(now.discs, plain.discs, sizeof now.discs) || Othello::player(s) != plain.player;
            ends += Othello::over(s) != plain.over();
        }
        ends += int(states.size()) > Othello::MAX_MOVES;
        passed_out += plain.passes == 2, full += !plain.count(0);
        const int lead = plain.count(1) - plain.count(2), margin = lead + (lead > 0 ? 1 : lead < 0 ? -1 : 0) * plain.count(0);
        draws += !lead;
        for (int player : {0, 1}) {
            const int m = player ? -margin : margin;
            scores += Othello::result(s, player) != (m > 0 ? 1 : m < 0 ? -1 : 0);
        }
        for (const Othello::State& at : states) {
            Othello::labels(at, s, label);
            scores += label[0] != (at.player ? -margin : margin);
        }
    }
    printf("2000 random games: %d passes, %d ended by two, %d with a full board, %d draws\n", passes, passed_out,
           full, draws);
    report("kinds of games missing", !passes + !passed_out + !full + !draws);
    report("legal moves", moves), report("positions after a move", plays), report("ends", ends);
    report("results and labels", scores);
    report("moves of a turned position", turned_moves), report("a turned move played", turned_plays);

    // where a1 and b1 go under each symmetry: a transpose from the fourth on, then np.rot90
    const int a1[] = {0, 56, 63, 7, 0, 56, 63, 7}, b1[] = {1, 48, 62, 15, 8, 57, 55, 6};
    wrong = 0;
    for (int i = 0; i < 8; i++) wrong += Othello::turn_action(0, i) != a1[i] || Othello::turn_action(1, i) != b1[i];
    report("symmetries' numbers", wrong);

    // on the GPU
    const int n = 1000;
    auto *x = device<Othello::Input>(n), *turned = device<Othello::Input>(n * 8);
    int* actions = device<int>(8 * Othello::ACTIONS);
    to_device(x, inputs.data(), n);
    LAUNCH(n, Othello::ACTIONS, k_turn, x, turned, actions);
    const auto got = to_host(turned, n * 8);
    const auto got_actions = to_host(actions, 8 * Othello::ACTIONS);
    wrong = 0;
    for (int i = 0; i < n * 8; i++) wrong += !same(got[i], Othello::turn(inputs[i / 8], i % 8));
    for (int i = 0; i < 8 * Othello::ACTIONS; i++)
        wrong += got_actions[i] != Othello::turn_action(i % Othello::ACTIONS, i / Othello::ACTIONS);
    report("symmetries on the GPU", wrong);
    printf(failed ? "%d checks FAILED\n" : "all checks passed\n", failed);
    return failed != 0;
}
