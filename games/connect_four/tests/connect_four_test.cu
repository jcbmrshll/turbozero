// precision: float64 bf16 cpu64 cpu
// The checks every game gets, and what they can't know: Connect Four's rules by known counts and by
// a plain board, more positions than a tile, and the score on solved positions.
#include <utility>

#include "../../../core/checks.cuh"
#include "../connect_four.cuh"
#include "../solved.cuh"

namespace {
using Network = ResidualNetwork<2, 16>;  // the same kernels as GameNetwork's

ConnectFour::State played(const std::vector<int>& columns) {
    Random random;
    ConnectFour::State s = ConnectFour::start(random);
    for (int column : columns) ConnectFour::play(s, column);
    return s;
}
long games(const ConnectFour::State& s, int moves) {
    if (!moves) return 1;
    long n = 0;
    for (int a = 0; a < ConnectFour::ACTIONS && !ConnectFour::over(s); a++) {
        if (!ConnectFour::legal(s, a)) continue;
        ConnectFour::State next = s;
        ConnectFour::play(next, a);
        n += games(next, moves - 1);
    }
    return n;
}

// Random games beside a plain board: the discs, the full columns and who has won, by looking along
// each line of four squares
[[maybe_unused]] void check_rules_on_a_board(Report& report) {
    constexpr int ROWS = ConnectFour::ROWS, COLUMNS = ConnectFour::COLUMNS;
    struct Line {
        int squares[4];  // row * COLUMNS + column
        bool won = false;
    };
    std::vector<Line> lines;
    for (auto [up, along] : {std::pair{0, 1}, {1, 0}, {1, 1}, {1, -1}})
        for (int r = 0; r + 3 * up < ROWS; r++)
            for (int c = 0; c < COLUMNS; c++) {
                if (c + 3 * along < 0 || c + 3 * along >= COLUMNS) continue;
                lines.push_back({});
                for (int i = 0; i < 4; i++) lines.back().squares[i] = (r + i * up) * COLUMNS + c + i * along;
            }
    int wrong = 0, draws = 0;
    Random random{8};
    for (int n = 0; n < 10000; n++) {
        ConnectFour::State s = ConnectFour::start(random);
        int board[ROWS * COLUMNS] = {}, height[COLUMNS] = {}, winner = 0;
        for (int moves = 0; !winner && moves < ROWS * COLUMNS; moves++) {
            wrong += ConnectFour::over(s) || ConnectFour::player(s) != moves % 2;
            for (int c = 0; c < COLUMNS; c++) wrong += ConnectFour::legal(s, c) != (height[c] < ROWS);
            int a = random.below(COLUMNS);
            while (height[a] == ROWS) a = (a + 1) % COLUMNS;
            const int mover = 1 + moves % 2, square = height[a]++ * COLUMNS + a;
            board[square] = mover;
            ConnectFour::play(s, a);
            const int at = ConnectFour::bit(square / COLUMNS, a);
            wrong += !(s.opp >> at & 1) || __builtin_popcountll(s.me | s.opp) != moves + 1;
            for (Line& line : lines) {
                int i = 0;
                while (i < 4 && board[line.squares[i]] == mover) i++;
                if (i == 4) winner = mover, line.won = true;
            }
        }
        draws += !winner;
        wrong += !ConnectFour::over(s) || ConnectFour::result(s, 0) != (winner == 1) - (winner == 2);
    }
    report("rules: differences from a plain board", wrong);
    const int won = std::count_if(lines.begin(), lines.end(), [](const Line& line) { return line.won; });
    report("rules: the 69 lines of four, less those a game was won by", 69 - won);
    report("rules: no game was drawn", !draws);

    const long known[] = {7, 49, 343, 2401, 16807, 117649, 823536};
    int off = 0;
    for (int moves = 1; moves <= 7; moves++) off += games(ConnectFour::start(random), moves) != known[moves - 1];
    report("rules: counts of games of 1 to 7 moves that are wrong", off);
}

// a batch of more than a tile, its second half the first again: the same means, so the same gradients
void check_tiles(Report& report) {
    constexpr int HALF = 300;
    const int usual = std::exchange(Network::tile, 512);
    Random random{9};
    checks::NetworkBench<Game, Network, GameHeads> bench(2 * HALF, random);
    Network::tile = usual;
    CHECK_CUDA(cudaMemcpy(bench.inputs + HALF, bench.inputs, HALF * sizeof *bench.inputs, cudaMemcpyDeviceToDevice));
    CHECK_CUDA(cudaMemcpy(bench.samples + HALF, bench.samples, HALF * sizeof *bench.samples, cudaMemcpyDeviceToDevice));
    const checks::Answer once = bench.answer(bench.net, Mode::TRAIN, HALF);
    const checks::Answer twice = bench.answer(bench.net, Mode::TRAIN, 2 * HALF);
    const double near = sizeof(real_t) == 8 ? 1e-9 : 0.05;
    report("network: statistics of more than a tile, off by", checks::off_by(twice.statistics, once.statistics), near);
    report("network: gradients of more than a tile, off by", checks::off_by(twice.grads, once.grads), near);
}

// What a gradient check can't see: a part of the board that the network never looks at, and
// neighbours across the board's edge
[[maybe_unused]] void check_sight(Report& report) {
    constexpr int DISCS = 2 * ConnectFour::SQUARES;
    int on_board = 0;
    for (int square = 0; square < connect_four::SQUARES; square++)
        for (int t = 0; t < connect_four::TAPS; t++) on_board += connect_four::tapped(square, t) >= 0;
    report("network: squares next to each other, off by", abs(on_board - (3 * 7 - 2) * (3 * 6 - 2)));

    Random random{10};
    checks::NetworkBench<Game, Network, GameHeads> bench(DISCS + 1, random);
    std::vector<ConnectFour::Input> x(DISCS + 1);  // one disc each, and an empty board
    for (int i = 0; i < DISCS; i++) (i % 2 ? x[i].opp : x[i].me) = 1ull << ConnectFour::bit(i / 2 / 7, i / 2 % 7);
    to_device(bench.inputs, x.data(), x.size());
    const std::vector<real_t> outputs = bench.answer(bench.net, Mode::TRAIN, x.size()).outputs;
    std::vector<real_t> values(outputs.end() - x.size(), outputs.end());
    std::sort(values.begin(), values.end());
    report("network: boards of one disc it can't tell apart", values.end() - std::unique(values.begin(), values.end()));
}

// scores and answers whose metrics were worked out by hand
[[maybe_unused]] void check_score(Report& report) {
    using connect_four::FULL;
    const std::vector<connect_four::Solved> positions = {
        {{}, 30, {3, 1, 0, -2, FULL, FULL, FULL}},        // a win, sooner by the first move
        {{}, 10, {-4, -4, -2, FULL, FULL, FULL, FULL}},   // lost whatever the move
        {{}, 20, {0, -1, FULL, FULL, FULL, FULL, FULL}},  // a draw, or a loss
    };
    const real_t third = log(3.);  // chances of 3 to 1. The largest logits are of full columns
    const std::vector<real_t> logits = {0, third, -99, -99, 200, 200, 200,  //
                                        -99, 0, third, 200, 200, 200, 200,  //
                                        third, 0, 200, 200, 200, 200, 200};
    std::map<std::string, double> got;
    connect_four::score_solved(positions, logits, {0.5, 0.5, -0.5}, got);
    const std::map<std::string, double> want = {
        {"engine_top1", 2 / 3.}, {"engine_regret", 2 / 3.}, {"engine_exp_regret", (1.5 + 0.5 + 0.25) / 3},
        {"engine_value_mse", (0.25 + 2.25 + 0.25) / 3}, {"engine_value_sign", 0.5}, {"engine_result_change", 0.25 / 3},
        {"outcome_top1", 1}, {"outcome_regret", 0}, {"outcome_exp_regret", 0.25 / 3}, {"engine_top1_opening", 0},
        {"engine_top1_midgame", 1}, {"engine_exp_regret_endgame", 0.5}, {"engine_value_sign_midgame", 0},
        {"outcome_exp_regret_critical", 0.125}, {"engine_top1_critical", 0.5},
    };
    double off = 0;
    for (const auto& [name, value] : want) off = checks::worse(off, got.count(name) ? fabs(got[name] - value) : 1);
    report("score: metrics off those worked out by hand", off, 1e-6);
    report("score: metrics missing or added", fabs(got.size() - 60.));
    const size_t read = connect_four::read_solved("games/connect_four/solved.txt").size();
    report("score: solved positions that aren't there", 5001. - read);
}
}  // namespace

int main() {
    int failed = check_game<Game, Network, GameHeads>("connect_four");
    Report report;
#if defined(PRECISION_FLOAT64)
    check_rules_on_a_board(report);
    if (report.failures.empty()) check_score(report);  // it reads its positions by the rules
    check_sight(report);
#endif
    check_tiles(report);
    failed += report.failures.size();
    printf(failed ? "checks FAILED\n" : "all checks passed\n");
    return failed != 0;
}
