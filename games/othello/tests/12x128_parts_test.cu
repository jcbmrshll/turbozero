// precision: float64 bf16
// The parts the large network can have and that of the runs so far doesn't: the gated layers, the
// stem's pattern tables, and the margin's attention and phases.
#include "12x128_known.cuh"

using Small = RayNetwork<othello::Rays<1, 32, true, true, true>>;

namespace {
__global__ void k_rows(Othello::Input x, int* rows) { rows[threadIdx.x] = othello::pattern_row(x, threadIdx.x); }

// Rows of tables by hand, for the opening with the disc of the player to move on d5 and e4: the first
// square's digit is the lowest, 0 for that player, 1 for the other, 2 for an empty square
void check_rows(Report& report) {
    int* rows = device<int>(64);
    LAUNCH(1, 64, k_rows, Othello::input(OPENING), rows);
    const std::vector<int> got = to_host(rows, 64);
    int wrong = 0, first = 0;
    auto expect = [&](int f, std::vector<const char*> digits) {  // of the pattern as it lies, then turned once
        for (size_t k = 0; k < digits.size(); k++) {
            int row = 0, place = 1;
            for (const char* d = digits[k]; *d; d++, place *= 3) row += (*d - '0') * place;
            wrong += got[f * 8 + k] != first + row;
        }
        first += int(pow(3, strlen(digits[0])) + 0.5);
    };
    expect(0, {"2220222", "2221222"});      // b1 to h7 has e4; turned, a7 to g1 has d4
    expect(1, {"22222222"});
    expect(2, {"22211222", "22200222"});    // d4 and e5 are the other's; a8 to h1 has d5 and e4
    expect(3, {"21022012"});                // c4 to f4, c5 to f5
    expect(4, {"22222222"});
    expect(5, {"22222222"});
    expect(6, {"222222222"});
    expect(7, {"222222221"});               // b2 to d4
    report("rows of the pattern tables that are wrong", wrong + (first != othello::PATTERN_ROWS));
}

// Attention is no sharper than a scale of 16, and one beyond it isn't trained
void check_sharpest(Report& report) {
    constexpr int COUNT = 16;
    Random random{1};
    checks::NetworkBench<Othello, Small, GameHeads> bench(COUNT, random);
    auto answer = [&](double scale) {
        for (const Param& p : bench.params)
            if (p.name == "query_scales") std::fill_n(&bench.start[p.offset], p.size(), log(scale));
        to_device(bench.weights, bench.start.data(), bench.size);
        return bench.answer(bench.net, Mode::TRAIN, COUNT);
    };
    const checks::Answer below = answer(15.99), most = answer(16.01), beyond = answer(40);
    double trained = 0, still = 0;
    for (const Param& p : bench.params)
        for (int i = p.offset; p.name == "query_scales" && i < p.offset + p.size(); i++)
            trained += below.grads[i] != 0, still += beyond.grads[i] == 0;
    report("attention beyond its sharpest, off by", checks::off_by(beyond.outputs, most.outputs), 1e-12);
    report("scales trained beyond it, or not below it", 2 * othello::QUERIES - trained - still);
}
}  // namespace

int main() {
    Report report;
    Small::tile = 15;  // fewer than any check has, so that all of them meet several tiles
#if defined(PRECISION_FLOAT64)
    check_rows(report);
    check_known_answer<Small>(report, -20.7446829042);
    check_sharpest(report);
    check_gradients<Othello, Small, GameHeads>(report);
#endif
    check_names<Small>(report);
    check_modes<Othello, Small, GameHeads>(report);
    check_precision<Othello, Small, GameHeads>(report, "othello_12x128_parts");
    if (report.failures.empty()) puts("all checks passed");
    else printf("%zu checks FAILED\n", report.failures.size());
    return !report.failures.empty();
}
