// precision: cpu
// The search is donnager's, visit for visit: whole games of searches in discs, by a network of no sense, with all that
// was searched kept from move to move.
#include <cstdio>

#include "../../../core/search_tree.h"
#include "../endgame.h"

namespace {
struct Known {
    int game, leaves, full, fast;  // leaves: the search solves those with so many empty squares or fewer
    int searches;
    uint32_t visits;               // of all moves in all searches, as one number
};
// What donnager 64bf9df found, its exponential function replaced by the standard library's. Of 250 games these
// notice the most mistakes
constexpr Known DONNAGER[] = {
    {0, 0, 200, 50, 35, 363125245u},
    {1, 0, 200, 50, 52, 331320979u},
    {2, 0, 200, 50, 57, 1523995007u},
    {6, 0, 200, 50, 56, 3623050088u},
    {14, 0, 200, 50, 34, 2621009128u},
    {35, 0, 200, 50, 39, 19628678u},
    {41, 0, 200, 50, 41, 1212550047u},
    {51, 0, 200, 50, 33, 3522910230u},
    {174, 0, 200, 50, 43, 2621197949u},
    {240, 0, 200, 50, 35, 2445217697u},
    {1, 12, 200, 50, 50, 1165302933u},
    {5, 12, 200, 50, 44, 757986073u},
    {25, 12, 200, 50, 32, 2101919093u},
    {50, 12, 200, 50, 43, 145697294u},
    {3, 12, 1024, 256, 60, 557830299u},
};

// each number from a hash of the position, and a margin near the discs' as they are
float answer(const Othello::Input& at, float* logits) {
    Random random{at.me ^ at.opp * 0x9e3779b97f4a7c15};
    for (int a = 0; a < Othello::ACTIONS; a++) logits[a] = float(random.next() >> 44) * 0x1p-18f;
    const int lead = __builtin_popcountll(at.me) - __builtin_popcountll(at.opp);
    return lead * 0.5f + (float(random.next() >> 44) * 0x1p-16f - 8);
}

// one of the first `n` set bits' numbers
int pick(uint64_t squares, uint64_t n) {
    for (; n; n--) squares &= squares - 1;
    return __builtin_ctzll(squares);
}

// up to 29 random moves from the standard start, none to a pass or the game's end
Othello::State start(Random& dice) {
    Othello::State at = Othello::position(1ull << 28 | 1ull << 35, 1ull << 27 | 1ull << 36, 0);
    for (int n = dice.below(30); n > 0; n--) {
        Othello::State next = at;
        Othello::play(next, pick(at.moves, dice.below(__builtin_popcountll(at.moves))));
        if (next.over || !next.moves) break;
        at = next;
    }
    return at;
}

// `cut`: a full search is made in two parts, the first of `fast` visits
uint32_t play(const Known& known, int& searches, float noise = 0, bool cut = false) {
    static OthelloEndgame::Solver solver;
    Random dice{known.game * 1000003ull};
    SearchTree<Othello> tree;
    tree.outcome = [](const Othello::State& end, int player) { return float(Othello::margin(end, player)); };
    tree.most = 64;
    Othello::State at = start(dice);
    tree.start(at);
    uint32_t hash = 0;
    for (searches = 0; !Othello::over(at); searches++) {
        const int visits = dice.below(4) ? known.fast : known.full;
        tree.random.state = dice.next();
        SearchOptions options{.visits = visits, .noise = noise, .prior_temperature = 1.5f, .value_scale = 6};
        const auto search = [&] {
            tree.begin(options);
            Othello::Input input;
            while (tree.next_leaf(input)) {
                const Othello::State* leaf = tree.below_root();
                float logits[Othello::ACTIONS];
                if (leaf && OthelloEndgame::empties(*leaf) <= known.leaves) tree.solved(solver.end(*leaf));
                else tree.evaluated(answer(input, logits), logits);
            }
        };
        if (cut && visits == known.full) {
            options.visits = known.fast, search();
            options.visits = known.full - known.fast, options.goes_on = true;
        }
        search();
        const auto found = tree.result();
        hash = hash * 31 + tree.visits();
        int total = 0;
        for (int a = 0; a < Othello::ACTIONS; a++)
            if (Othello::legal(at, a)) hash = hash * 31 + a * 1009 + found.visits[a], total += found.visits[a];
        int64_t left = dice.below(total);  // the move played, by its visits
        int action = -1;
        for (int a = 0; a < Othello::ACTIONS && left >= 0; a++)
            if (Othello::legal(at, a)) action = a, left -= found.visits[a];
        tree.advance(action), Othello::play(at, action);
    }
    return hash;
}
}  // namespace

int main() {
    int wrong = 0, all = 0;
    for (const Known& known : DONNAGER) {
        int searches;
        const uint32_t visits = play(known, searches);
        all += searches;
        if (visits != known.visits || searches != known.searches)
            wrong++, printf("game %d, solved from %d: %d searches of %u, but donnager's %d of %u\n", known.game, known.leaves,
                            searches, visits, known.searches, known.visits);
    }
    for (const Known& known : DONNAGER) {
        int searches;
        if (play(known, searches, 0, true) != known.visits) wrong++, printf("game %d: a search cut in two is another\n", known.game);
        const uint32_t noisy = play(known, searches, 0.25f);
        if (noisy == known.visits || play(known, searches, 0.25f, true) != noisy)
            wrong++, printf("game %d: with noise, a search cut in two is another\n", known.game);
    }
    if (!wrong) printf("search: %d searches as donnager's\n", all);
    return wrong != 0;
}
