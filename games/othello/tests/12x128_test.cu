// precision: float64 bf16
// The large network's kernels, in a small one: at full size this takes seconds. Beside the checks
// every network gets, what they can't know. othello_test.cu checks the rules.
#include "../../../core/checks.cuh"
#include "../12x128/12x128.cuh"

using Small = RayNetwork<othello::Rays<3, 32, false, true>>;
using Bench = checks::NetworkBench<Othello, Small, GameHeads>;

namespace {
// The scan, walked square by square as its definition reads
void check_scan(Report& report) {
    using namespace othello;
    constexpr int C = 32, BOARDS = 3, GROUP = C / GATES;
    Random random{1};
    auto numbers = [&](size_t n, double scale = 1) {
        std::vector<real_t> v(n);
        for (real_t& x : v) x = scale * (2 * random.uniform() - 1);
        return v;
    };
    auto on_gpu = [](const auto& v) {
        auto* p = device<std::decay_t<decltype(v[0])>>(v.size());
        to_device(p, v.data(), v.size());
        return p;
    };
    const auto x = numbers(BOARDS * 64 * C), w = numbers(C * TAPS), z = numbers(BOARDS * 64 * GATES, 3);
    const std::vector<real_t> ones(C, 1), zeros(C);
    std::vector<compute_t> logits;
    for (real_t v : z) logits.push_back(compute_t(v));
    const Norm none{on_gpu(zeros), on_gpu(ones), on_gpu(ones), on_gpu(zeros), nullptr, nullptr};
    auto* out = device<compute_t>(x.size());
    LAUNCH(BOARDS, C, k_scan<C>, on_gpu(x), on_gpu(logits), none, on_gpu(w), on_gpu(zeros), out,
           device<real_t>(BOARDS * 2 * C));
    std::vector<real_t> want(x.size());
    for (size_t i = 0; i < x.size(); i++) {
        const int c = i % C, row = i / C % 64 / 8, col = i / C % 8, board = i / C / 64;
        auto at = [&](int r, int k) { return size_t(board * 64 + r * 8 + k); };
        want[i] = w[c * TAPS] * x[i];
        int tap = c * TAPS + 1;
        for (int dy = -1; dy <= 1; dy++)
            for (int dx = -1; dx <= 1; dx++) {
                if (!dy && !dx) continue;
                double through = 1;
                for (int k = 1; k <= 7; k++, tap++) {
                    const int r = row + k * dy, q = col + k * dx;
                    if (r < 0 || r > 7 || q < 0 || q > 7) continue;
                    want[i] += w[tap] * through * x[at(r, q) * C + c];
                    through /= 1 + exp(-double(z[at(r, q) * GATES + c / GROUP]));
                }
            }
    }
    const std::vector<compute_t> got = to_host(out, x.size());
    report("the scan, off a plain loop's by", checks::off_by(std::vector<real_t>(got.begin(), got.end()), want), 1e-12);
}

__global__ void k_rows(Othello::Input x, int* rows) { rows[threadIdx.x] = othello::pattern_row(x, threadIdx.x); }

// Rows of tables by hand, for the start with the disc of the player to move on d5 and e4: the first
// square's digit is the lowest, 0 for that player, 1 for the other, 2 for an empty square
void check_rows(Report& report) {
    int* rows = device<int>(64);
    Random random{1};
    LAUNCH(1, 64, k_rows, Othello::input(Othello::start(random)), rows);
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

// The outputs for the positions of one game, as a sum that depends on where each is, from JAX's
// network of the same shape with the same weights: a mistake made both forward and back shows here
void check_known_answer(Report& report) {
    constexpr double KNOWN = 4.186174;
    Random random{1};
    std::vector<Othello::Input> positions;
    for (Othello::State s = Othello::start(random); !Othello::over(s);
         Othello::play(s, checks::legal_moves<Othello>(s).back()))
        positions.push_back(Othello::input(s));
    Bench bench(positions.size(), random);
    to_device(bench.inputs, positions.data(), positions.size());
    double sum = 0;
    const std::vector<real_t> outputs = bench.answer(bench.net, Mode::TRAIN, positions.size()).outputs;
    for (size_t i = 0; i < outputs.size(); i++) sum += outputs[i] * sin(double(i));
    report("the network's known answer, off by", fabs(sum / KNOWN - 1), 1e-5);
}

// Which margin each output is: sure of one, the head expects it, and has no loss where it came true
__global__ void k_sure(real_t* off) {
    const int i = threadIdx.x, margin = 2 * i - 64;
    real_t logits[Margin::OUTPUTS] = {}, grad[Margin::OUTPUTS];
    logits[i] = 60;
    Sample<Othello> sample{};
    sample.labels[0] = margin;
    off[i] = fabs(Margin::value(logits) - tanh(margin / real_t(6.5))) + Margin::loss(logits, sample, grad);
}
void check_margin(Report& report) {
    real_t* off = device<real_t>(Margin::OUTPUTS);
    LAUNCH(1, Margin::OUTPUTS, k_sure, off);
    double worst = 0;
    for (real_t v : to_host(off, Margin::OUTPUTS)) worst = std::max(worst, double(v));
    report("the margin head when it is sure, off by", worst, 1e-12);
}

// More boards than a tile
void check_tiles(Report& report) {
    constexpr int HALF = 520;
    Random random{1};
    Bench bench(2 * HALF, random);
    CHECK_CUDA(cudaMemcpy(bench.inputs + HALF, bench.inputs, HALF * sizeof *bench.inputs, cudaMemcpyDeviceToDevice));
    CHECK_CUDA(cudaMemcpy(bench.samples + HALF, bench.samples, HALF * sizeof *bench.samples, cudaMemcpyDeviceToDevice));
    const checks::Answer once = bench.answer(bench.net, Mode::TRAIN, HALF);
    const checks::Answer twice = bench.answer(bench.net, Mode::TRAIN, 2 * HALF);
    report("the same positions twice over: policies, off by",
           checks::off_by(&twice.outputs[HALF * 65], once.outputs.data(), HALF * 65), 1e-9);
    report("their gradients", checks::off_by(twice.grads, once.grads), 1e-9);
}

// Squares that share a maximum share its gradient. Without filters a block's pooled channels, its
// last, are alike on all squares, each maximum is all 64's, and only their offsets move it
void check_ties(Report& report) {
    constexpr int COUNT = 16;
    constexpr double NUDGE = 1e-6;
    Random random{1};
    Bench bench(COUNT, random);
    std::vector<int> moved;
    for (const Param& p : bench.params)
        for (int i = p.offset; i < p.offset + p.size(); i++) {
            if (p.name.ends_with("rays.w") && i - p.offset >= (32 - othello::MIXED) * othello::TAPS) bench.start[i] = 0;
            if (p.name == "b1.rays.pooled.b") moved.push_back(i);
        }
    to_device(bench.weights, bench.start.data(), bench.size);
    const std::vector<real_t> grads = bench.answer(bench.net, Mode::TRAIN, COUNT).grads;
    double gradient = 0, ends[2] = {};
    for (int i : moved) gradient += fabs(grads[i]);
    for (int up : {0, 1}) {
        std::vector<real_t> weights = bench.start;
        for (int i : moved) weights[i] += (up == (grads[i] > 0) ? 1 : -1) * NUDGE;
        to_device(bench.weights, weights.data(), bench.size);
        bench.train(bench.net, COUNT);
        const std::vector<real_t> losses = to_host(bench.losses, COUNT * 2);
        for (int i = 0; i < COUNT * 2; i++) ends[up] += losses[i] * bench.each[i % 2] / COUNT;
    }
    report("the gradient of maxima that squares share, off by",
           fabs(gradient / ((ends[1] - ends[0]) / (2 * NUDGE)) - 1), 1e-5);
}
}  // namespace

int main() {
    Report report;
#if defined(PRECISION_FLOAT64)
    check_scan(report);
    check_rows(report);
    check_known_answer(report);
    check_margin(report);
    check_tiles(report);
    check_ties(report);
    check_heads<Othello>(report, GameHeads{});
    check_gradients<Othello, Small, GameHeads>(report);
#endif
    check_modes<Othello, Small, GameHeads>(report);
    check_waits<Othello, Small, GameHeads>(report);
    check_precision<Othello, Small, GameHeads>(report, "othello_12x128");
    if (report.failures.empty()) puts("all checks passed");
    else printf("%zu checks FAILED\n", report.failures.size());
    return !report.failures.empty();
}
