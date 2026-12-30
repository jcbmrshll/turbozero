// precision: float64 bf16
// The large network's kernels, in a small one: at full size this takes seconds. Beside the checks
// every network gets, what they can't know. othello_test.cu checks the rules.
#include "12x128_known.cuh"

using Small = RayNetwork<othello::Rays<2, 32, false, false>>;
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
    const Norm none{on_gpu(zeros), on_gpu(ones), on_gpu(ones), on_gpu(zeros), on_gpu(zeros), on_gpu(zeros)};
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

// Which margin each output is: sure of one, the head expects it, and has no loss where it came true
__global__ void k_sure(real_t* off) {
    const int i = threadIdx.x, margin = 2 * i - 64;
    real_t logits[Margin::OUTPUTS] = {}, grad[Margin::OUTPUTS];
    logits[i] = 60;
    Sample<Othello> sample{};
    sample.labels[0] = margin;
    off[i] = fabs(Margin::value(logits) - margin) + Margin::loss(logits, sample, grad);
}
// A share of the search's margin is that share of the losses of the two even margins around it
__global__ void k_shared(real_t* off) {
    const int i = threadIdx.x;
    real_t logits[Margin::OUTPUTS], grad[4][Margin::OUTPUTS], loss[4];
    for (int k = 0; k < Margin::OUTPUTS; k++) logits[k] = sin(real_t(k * (i + 3)));
    const real_t searched = i == 64 ? 64 : 1.9 * i - 60.5, share = 0.3;  // some of it beyond an even margin
    const int below = i == 64 ? 62 : 2 * int(floor(searched / 2));
    const real_t over = (searched - below) / 2, parts[] = {1 - share, share * (1 - over), share * over};
    Sample<Othello> sample{};
    const int margins[] = {-10, below, below + 2, -10};
    sample.search_value = searched;
    off[i] = 0;
    for (int k = 0; k < 4; k++) sample.labels[0] = margins[k], loss[k] = Margin::loss(logits, sample, grad[k], k < 3 ? 0 : share);
    for (int k = 0; k < 3; k++) loss[3] -= parts[k] * loss[k];
    off[i] = fabs(loss[3]);
    for (int o = 0; o < Margin::OUTPUTS; o++) {
        for (int k = 0; k < 3; k++) grad[3][o] -= parts[k] * grad[k][o];
        off[i] += fabs(grad[3][o]);
    }
}
void check_margin(Report& report) {
    real_t* off = device<real_t>(Margin::OUTPUTS);
    LAUNCH(1, Margin::OUTPUTS, k_sure, off);
    double worst = 0;
    for (real_t v : to_host(off, Margin::OUTPUTS)) worst = checks::worse(worst, v);
    report("the margin head when it is sure, off by", worst, 1e-12);
    LAUNCH(1, Margin::OUTPUTS, k_shared, off);
    worst = 0;
    for (real_t v : to_host(off, Margin::OUTPUTS)) worst = checks::worse(worst, v);
    report("its loss with a share of the search's margin, off by", worst, 1e-5);  // search_value is a float32

    // a game's end is worth to a player what the head learns to expect
    Othello::State end = OPENING;
    while (!Othello::over(end)) Othello::play(end, checks::legal_moves<Othello>(end).back());
    float label;
    Othello::labels(OPENING, end, &label);
    const float mine = Margin::outcome(end, OPENING.player), other = Margin::outcome(end, !OPENING.player);
    report("a game's outcome isn't its label, or the label is 0", !label || mine != label || other != -label);
    report("13 discs as a result, off by", fabs(Margin::as_result(13) - 0.9640276), 1e-6);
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

    constexpr int FEW = 500;  // fit a tile; more are played in parts
    const checks::Answer few = bench.answer(bench.net, Mode::PLAY, FEW, once.statistics);
    const checks::Answer all = bench.answer(bench.net, Mode::PLAY, 2 * HALF, once.statistics);
    double off = 0;
    for (int part = 0; part < 4; part++)  // policies, then margins, each of both halves; a sum keeps a NaN
        off += checks::off_by(&all.outputs[part * HALF * 65], &few.outputs[part / 2 * FEW * 65], FEW * 65);
    report("played in parts, off by", off, 1e-9);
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
    check_known_answer<Small>(report, 14.7762023139);
    check_margin(report);
    check_tiles(report);
    check_ties(report);
    check_heads<Othello>(report, GameHeads{});
    check_gradients<Othello, Small, GameHeads>(report, 5);
#endif
    check_names<Small>(report);
    check_modes<Othello, Small, GameHeads>(report);
    check_waits<Othello, Small, GameHeads>(report);
    check_precision<Othello, Small, GameHeads>(report, "othello_12x128");
    if (report.failures.empty()) puts("all checks passed");
    else printf("%zu checks FAILED\n", report.failures.size());
    return !report.failures.empty();
}
