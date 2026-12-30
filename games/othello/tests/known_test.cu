// precision: float32
// What core/checks.cuh can't know: Othello's rules by known counts and games, its random starts, all
// its symmetries, an answer of the network, and more boards than it takes at once.
#include <map>
#include <utility>

#include "../../../core/checks.cuh"
#include "../othello.cuh"

namespace {
const Othello::State OPENING = Othello::position(1ull << 28 | 1ull << 35, 1ull << 27 | 1ull << 36, 0);  // the usual one

long perft(const Othello::State& s, int depth) {
    if (!depth || Othello::over(s)) return !depth;
    long games = 0;
    for (int a : checks::legal_moves<Othello>(s)) {
        Othello::State next = s;
        Othello::play(next, a);
        games += perft(next, depth - 1);
    }
    return games;
}

// positions by their empty squares: the groups' bounds, and who is to move
void check_groups(Report& report) {
    const std::map<int, std::string> known = {
        {60, "opening black"}, {40, "opening black"}, {39, "midgame white"}, {30, "midgame black"}, {29, "late white"},
        {21, "late white"},    {20, "endgame black"}, {1, "endgame white"}};
    int wrong = 0;
    for (const auto& [empty, want] : known) {
        std::string got;
        for (int g = 0; g < int(std::size(Othello::GROUPS)); g++)
            if (Othello::in_group({1, ~0ull << (empty + 1)}, g)) got += std::string(got.empty() ? "" : " ") + Othello::GROUPS[g];
        wrong += got != want;
    }
    report("positions in other groups than theirs", wrong);
}

void check_known_games(Report& report) {
    const long known[] = {4, 12, 56, 244, 1396, 8200, 55092, 390216};
    int wrong = 0;
    for (int depth = 1; depth <= 8; depth++) wrong += perft(OPENING, depth) != known[depth - 1];
    report("counts of games of 1 to 8 moves that are wrong", wrong);

    // {discs of the player to move, the other's, moves to play, then the mover's margin}
    struct Game {
        const char* what;
        Othello::State from;
        std::vector<const char*> moves;
        int margin;
    };
    const Game games[] = {
        {"the shortest win, by taking every disc", OPENING,
         {"e6", "f4", "e3", "f6", "g5", "d6", "e7", "f5", "c5"}, 64},
        {"six discs taken in a line, and a full board", Othello::position(1ull << 7 | ~0xffull, 0x7e, 1), {"a1"}, 64},
        {"two passes, 2 discs to 1 and 61 empty squares",
         Othello::position(1 | 1ull << 63, 1ull << 28, 1), {"pass", "pass"}, 62},
        {"the same behind", Othello::position(1ull << 28, 1 | 1ull << 63, 0), {"pass", "pass"}, -62},
        {"a draw, the empty squares going to neither", Othello::position(1, 1ull << 63, 0), {"pass", "pass"}, 0},
    };
    for (const Game& game : games) {
        Othello::State s = game.from;
        int wrong = 0;
        for (const char* move : game.moves) {
            const int a = *move == 'p' ? Othello::PASS : (move[1] - '1') * 8 + move[0] - 'a';
            wrong += Othello::over(s) || !Othello::legal(s, a);
            Othello::play(s, a);
        }
        const int player = game.from.player, sign = (game.margin > 0) - (game.margin < 0);
        float label;
        Othello::labels(game.from, s, &label);
        wrong += !Othello::over(s) || label != game.margin || Othello::result(s, player) != sign;
        report(game.what, wrong);
    }
}

// Every start has 12 discs, none on a corner or beside one, at least 4 of each player's, and a move: in one of
// 10,000 only the second player's. About half lie in the central 4x4: the scattered ones all do, and 3% of those
// played, by the count of ggs_set.py's random_setup_2
void check_starts(Report& report) {
    constexpr int COUNT = 100'000;
    constexpr uint64_t BOX = 0x00003c3c3c3c0000, NEAR_CORNERS = 0xc3c300000000c3c3;
    Random random{1};
    int wrong = 0, boxed = 0;
    for (int n = 0; n < COUNT; n++) {
        const Othello::State s = Othello::start(random);
        const uint64_t all = s.me | s.opp;
        wrong += __builtin_popcountll(all) != 12 || s.me & s.opp || !s.moves || s.passed || s.over ||
                 std::min(__builtin_popcountll(s.me), __builtin_popcountll(s.opp)) < 4 || all & NEAR_CORNERS;
        boxed += !(all & ~BOX);
    }
    report("random starts that can't be", wrong);
    report("share of random starts in the central 4x4, off by", fabs(double(boxed) / COUNT - 0.516), 0.01);
}

void check_all_symmetries(Report& report) {
    // where a1 and b1 go: a transpose from the fourth on, then np.rot90
    const int a1[] = {0, 56, 63, 7, 0, 56, 63, 7}, b1[] = {1, 48, 62, 15, 8, 57, 55, 6};
    Random random{1};
    int numbers = 0, games = 0;
    for (int k = 0; k < 8; k++) {
        numbers += Othello::turn_action(0, k) != a1[k] || Othello::turn_action(1, k) != b1[k];
        for (int n = 0; n < 50; n++) {
            const Othello::State s = Othello::start(random);
            const Othello::Input x = Othello::turn(Othello::input(s), k);
            games += !checks::play_alike<Othello>(s, Othello::position(x.me, x.opp, s.player), k, random);
        }
    }
    report("symmetries with another's number", numbers);
    report("turned games that go otherwise", games);
}

// The network's outputs for the positions of one game, as a sum that depends on where each is. A
// mistake made both forward and back shows here alone: the sum is from a plain version of the
// network, written separately in double
void check_known_answer(Report& report) {
    constexpr double KNOWN = 5.45058352;
    Random random{1};
    const std::vector<real_t> start = checks::wide_weights(GameNetwork::params(), random);
    std::vector<Othello::Input> positions;
    Othello::State s = OPENING;
    for (; !Othello::over(s); Othello::play(s, checks::legal_moves<Othello>(s).back()))
        positions.push_back(Othello::input(s));

    checks::NetworkBench<Game, GameNetwork, GameHeads> bench(positions.size(), random);
    to_device(bench.weights, start.data(), start.size()), to_device(bench.inputs, positions.data(), positions.size());
    double sum = 0;
    const std::vector<real_t> outputs = bench.answer(bench.net, Mode::TRAIN, positions.size()).outputs;
    for (size_t i = 0; i < outputs.size(); i++) sum += outputs[i] * sin(double(i));
    report("the network's known answer, off by", fabs(sum / KNOWN - 1), 1e-5);
}

void check_tiles(Report& report) {
    constexpr int HALF = 520;
    const int usual = std::exchange(GameNetwork::tile, 1024);
    Random random{1};
    checks::NetworkBench<Game, GameNetwork, GameHeads> bench(2 * HALF, random);
    GameNetwork::tile = usual;
    CHECK_CUDA(cudaMemcpy(bench.inputs + HALF, bench.inputs, HALF * sizeof *bench.inputs, cudaMemcpyDeviceToDevice));
    CHECK_CUDA(cudaMemcpy(bench.samples + HALF, bench.samples, HALF * sizeof *bench.samples, cudaMemcpyDeviceToDevice));
    const checks::Answer once = bench.answer(bench.net, Mode::TRAIN, HALF);
    const checks::Answer twice = bench.answer(bench.net, Mode::TRAIN, 2 * HALF);
    report("the same positions twice over: policies, off by",
           checks::off_by(&twice.outputs[HALF * 65], once.outputs.data(), HALF * 65), 1e-4);
    report("their gradients", checks::off_by(twice.grads, once.grads), 1e-4);
}

// Squares that share a maximum share its gradient. With no stem or filters all squares are alike and
// each maximum is all 64's, which random features never show. The pooled channels' offsets, all moved
// up their gradient
void check_ties(Report& report) {
    constexpr int COUNT = 16;
    constexpr real_t NUDGE = 1e-3;
    Random random{2};
    checks::NetworkBench<Game, GameNetwork, GameHeads> bench(COUNT, random);
    double gradient = 0, ends[2] = {};
    std::vector<int> moved;
    for (const Param& p : bench.params)
        for (int i = p.offset; i < p.offset + p.size(); i++) {
            if (p.name == "stem.w" || p.name.ends_with("dw.w")) bench.start[i] = 0;
            if (p.name == "pool.b" || p.name == "value.b")
                moved.push_back(i), bench.start[i] += 0.2f;  // off the ReLU's corner
        }
    to_device(bench.weights, bench.start.data(), bench.size);
    const std::vector<real_t> grads = bench.answer(bench.net, Mode::TRAIN, COUNT).grads;
    for (int i : moved) gradient += fabs(grads[i]);
    for (int up : {0, 1}) {
        std::vector<real_t> weights = bench.start;
        for (int i : moved) weights[i] += (up == (grads[i] > 0) ? 1 : -1) * NUDGE;
        to_device(bench.weights, weights.data(), bench.size);
        bench.train(bench.net, COUNT);
        const std::vector<real_t> losses = to_host(bench.losses, COUNT * 2);
        for (int i = 0; i < COUNT * 2; i++) ends[up] += losses[i] * bench.each[i % 2] / COUNT;
    }
    const double slope = (ends[1] - ends[0]) / (2 * NUDGE);
    report("the gradient of maxima that squares share, off by", fabs(gradient / slope - 1), 1e-2);
}
}  // namespace

int main() {
    Report report;
    check_groups(report), check_known_games(report);
    check_starts(report);
    check_all_symmetries(report);
    check_known_answer(report);
    check_tiles(report);
    check_ties(report);
    if (report.failures.empty()) puts("all checks passed");
    else printf("%zu checks FAILED\n", report.failures.size());
    return !report.failures.empty();
}
