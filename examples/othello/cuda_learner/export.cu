#include "export.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>

#include "io.h"

namespace {
constexpr int SEARCH_ROWS = 256 * 64;  // the squares the search runs on
constexpr int STEM_LEVELS = 32767 / 18;
const double ALPHAS[] = {0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0};
const float CLIPS[] = {1.0f, 0.9f, 0.8f, 0.7f, 0.6f, 0.5f};
constexpr int SETTINGS = 9 * 6;  // alpha by alpha, then clip by clip; ties go to the earlier
constexpr int CHUNK = 1024, ERROR_BLOCKS = SEARCH_ROWS / CHUNK;

// (blocks, 4, K): each block's columns' least, greatest, sum and count of non-zeros
__global__ void k_columns(const float* __restrict__ x, int rows, int channels, float* part) {
    const int c = threadIdx.x, from = blockIdx.x * CHUNK;
    float low = INFINITY, high = -INFINITY, sum = 0, nonzero = 0;
#pragma unroll 16
    for (int r = from; r < from + CHUNK; r++) {
        if (r >= rows) break;
        const float v = x[size_t(r) * channels + c];
        low = fminf(low, v), high = fmaxf(high, v);
        sum += v;
        nonzero += v != 0;
    }
    part += size_t(blockIdx.x) * 4 * channels + c;
    part[0] = low, part[channels] = high, part[2 * channels] = sum, part[3 * channels] = nonzero;
}

// y = x * scale + bias (through a ReLU); y may be x
__global__ void k_affine(const float* x, int rows, int channels, const float* scale, const float* bias, bool relu,
                         float* y) {
    const int c = threadIdx.x;
    for (int r = blockIdx.x * 64; r < min(int(blockIdx.x + 1) * 64, rows); r++) {
        const float v = x[size_t(r) * channels + c] * scale[c] + bias[c];
        y[size_t(r) * channels + c] = relu && !(v > 0) ? 0.f : v;
    }
}
__global__ void k_add(const float* x, float* y) {
    const size_t at = size_t(blockIdx.x) * 64 * C + threadIdx.x;
    for (int r = 0; r < 64; r++) y[at + r * C] += x[at + r * C];
}

// inputs as the C++ quantizes them: 0 to 255 about the zero point
__global__ void k_quantize(const float* __restrict__ x, int channels, const float* __restrict__ inverse, float zero,
                           float* __restrict__ u) {
    const int c = threadIdx.x;
#pragma unroll
    for (int r = 0; r < 64; r++) {
        const size_t at = (size_t(blockIdx.x) * 64 + r) * channels + c;
        u[at] = fminf(fmaxf(rintf(x[at] * inverse[c]) + zero, 0.f), 255.f);
    }
}

// a block's sum of the squares of sums * scale + bias - want
__global__ void k_error(const float* sums, const float* want, int channels, const float* scale, const float* bias,
                        float* out) {
    __shared__ float squares[HEADS > H ? HEADS : H];
    const int c = threadIdx.x;
    const size_t at = size_t(blockIdx.x) * CHUNK * channels + c;
    float sum = 0;
#pragma unroll 16
    for (int r = 0; r < CHUNK; r++) {
        const float off = sums[at + r * channels] * scale[c] + bias[c] - want[at + r * channels];
        sum += off * off;
    }
    squares[c] = sum;
    __syncthreads();
    if (c) return;
    for (int i = 1; i < channels; i++) sum += squares[i];
    out[blockIdx.x] = sum;
}

__global__ void k_stem(const uint64_t* me, const uint64_t* opp, const float* w, const float* scale,
                       const float* bias, float* out) {
    const int c = threadIdx.x, n = blockIdx.x;
    const uint64_t planes[2] = {me[n], opp[n]};
    for (int sq = 0; sq < 64; sq++) {
        float v = 0;
        for (int i = 0; i < 9; i++) {
            const int r = sq / 8 + i / 3 - 1, col = sq % 8 + i % 3 - 1;
            if (r < 0 || r > 7 || col < 0 || col > 7) continue;
            for (int p = 0; p < 2; p++)
                if (planes[p] >> (r * 8 + col) & 1) v += w[c * 18 + p * 9 + i];
        }
        out[(size_t(n) * 64 + sq) * C + c] = v * scale[c] + bias[c];
    }
}

// A block's filters, its taps the centre first, summed as donnager's int16 scan does: each
// direction from its far end inward. `largest`: the largest magnitude of any partial sum
__global__ void k_scan(const float* __restrict__ x, const float* w, const float* bias, float* __restrict__ y,
                       float* largest) {
    const int c = threadIdx.x;
    const float* board = x + size_t(blockIdx.x) * 64 * C + c;
    w += c * TAPS;
    float most = 0;
    for (int sq = 0; sq < 64; sq++) {
        float total = w[0] * board[sq * C];
        most = fmaxf(most, fabsf(total));
        for (int d = 0; d < 8; d++) {
            float s = 0;
            for (int k = 7; k > 0; k--) {
                const int from = tapped(sq, (d < 4 ? 0 : 1) + d * 7 + k - 1);
                if (from < 0) continue;  // nothing past the edge: s is still 0
                s += w[1 + d * 7 + k - 1] * board[from * C];
                most = fmaxf(most, fabsf(s));
            }
            total += s;
            most = fmaxf(most, fabsf(total));
        }
        y[(size_t(blockIdx.x) * 64 + sq) * C + c] = bias[c] + total;
    }
    atomicMax(reinterpret_cast<int*>(largest) + c, __float_as_int(most));  // floats not below 0 sort as ints
}

// the value's channels, ReLU'd, pooled over each board: means, then maxima
__global__ void k_value_pool(const float* heads, float* pool) {
    const int k = threadIdx.x, n = blockIdx.x;
    float sum = 0, most = 0;
    for (int sq = 0; sq < 64; sq++) {
        const float v = fmaxf(heads[(size_t(n) * 64 + sq) * HEADS + 2 * HEAD + k], 0.f);
        sum += v, most = fmaxf(most, v);
    }
    pool[n * POOLED + k] = sum / 64;
    pool[n * POOLED + HEAD + k] = most;
}

__global__ void k_pick(const uint64_t* from_me, const uint64_t* from_opp, const int* rows, int n, uint64_t* me,
                       uint64_t* opp) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) me[i] = from_me[rows[i]], opp[i] = from_opp[rows[i]];
}

int blocks_of(int n, int size) { return (n + size - 1) / size; }
std::vector<float> slice(const std::vector<float>& v, int at, int n) { return {v.begin() + at, v.begin() + at + n}; }

// (out, in) weights as integers from -levels to levels, and each output's scale
std::pair<std::vector<float>, std::vector<float>> weights_int(const std::vector<float>& w, int out, int levels) {
    const int in = w.size() / out;
    std::vector<float> q(w.size()), scale(out);
    for (int o = 0; o < out; o++) {
        float most = 0;
        for (int i = 0; i < in; i++) most = fmaxf(most, fabsf(w[o * in + i]));
        scale[o] = most > 0 ? most / levels : 1;
        for (int i = 0; i < in; i++)
            q[o * in + i] = fminf(fmaxf(nearbyintf(w[o * in + i] / scale[o]), -levels), levels);
    }
    return {q, scale};
}
}  // namespace

Exporter::Exporter(int positions) : n(positions), S(positions * 64) {
    CHECK_BLAS(cublasCreate(&blas));
    me = device<uint64_t>(n), opp = device<uint64_t>(n), picked = device<int>(n);
    x = device<float>(size_t(S) * C), y = device<float>(size_t(S) * C);
    h = device<float>(size_t(S) * H), u = device<float>(size_t(S) * H);
    want = device<float>(SEARCH_ROWS * H);
    part = device<float>(size_t(blocks_of(S, CHUNK)) * 4 * HIDDEN);
    errors = device<float>(SETTINGS * ERROR_BLOCKS);
    largest = device<float>(C);
    for (float*& s : slots) s = device<float>(HIDDEN * HIDDEN);
    for (int i = 0; i < 2 * BLOCKS; i++) {
        layers.push_back({i % 2 ? H : C, i % 2 ? C : H});
        layers.back().samples = device<float>(SEARCH_ROWS * H);
    }
    layers.push_back({C, HEADS});
}

void Exporter::set_boards(const std::vector<uint64_t>& m, const std::vector<uint64_t>& o) {
    to_device(me, m.data(), n), to_device(opp, o.data(), n);
}

void Exporter::pick_boards(const Positions& buffer, const std::vector<int>& rows) {
    to_device(picked, rows.data(), n);
    k_pick<<<blocks_of(n, 256), 256>>>(buffer.me, buffer.opp, picked, n, me, opp);
}

const float* Exporter::upload(int slot, const std::vector<float>& v) {
    to_device(slots[slot], v.data(), v.size());
    return slots[slot];
}

void Exporter::multiply(const std::vector<float>& w, int in, int out, int rows, const float* from, float* to) {
    const float one = 1, zero = 0;
    CHECK_BLAS(cublasSgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, out, rows, in, &one, upload(0, w), in, from, in, &zero, to,
                           out));
}

void Exporter::affine(const float* from, int rows, int channels, const std::vector<float>& scale,
                      const std::vector<float>& bias, bool relu, float* to) {
    k_affine<<<blocks_of(rows, 64), channels>>>(from, rows, channels, upload(1, scale), upload(2, bias), relu, to);
}

Exporter::Columns Exporter::columns(const float* from, int rows, int channels) {
    const int blocks = blocks_of(rows, CHUNK);
    k_columns<<<blocks, channels>>>(from, rows, channels, part);
    const std::vector<float> p = to_host(part, size_t(blocks) * 4 * channels);
    Columns c{std::vector<float>(channels, INFINITY), std::vector<float>(channels, -INFINITY),
              std::vector<float>(channels), std::vector<float>(channels)};
    for (int i = 0; i < channels; i++) {
        double sum = 0, nonzero = 0;
        for (int b = 0; b < blocks; b++) {
            const float* row = &p[size_t(b) * 4 * channels + i];
            c.low[i] = fminf(c.low[i], row[0]), c.high[i] = fmaxf(c.high[i], row[channels]);
            sum += row[2 * channels], nonzero += row[3 * channels];
        }
        c.mean[i] = sum / rows, c.nonzero[i] = nonzero;
    }
    return c;
}

// SmoothQuant's scales of the inputs, reach^alpha / weights^rest, one range for the scaled
// inputs, and 8-bit weights scaled by output
Exporter::Quantized Exporter::quantize(const Layer& l, float clip, float alpha, float rest) {
    std::vector<float> channel(l.in), w = l.w;
    float most = 0;
    for (int i = 0; i < l.in; i++) {
        const float reach = fmaxf(fmaxf(-l.low[i] * clip, l.high[i] * clip), 1e-3f);
        float weight = 1e-6f;
        for (int o = 0; o < l.out; o++) weight = fmaxf(weight, fabsf(l.w[o * l.in + i]));
        channel[i] = powf(reach, alpha) / powf(weight, rest);
        most = fmaxf(most, channel[i]);
    }
    float low = 0, high = 0;
    for (int i = 0; i < l.in; i++) {
        channel[i] /= most;
        low = fminf(low, l.low[i] * clip / channel[i]), high = fmaxf(high, l.high[i] * clip / channel[i]);
        for (int o = 0; o < l.out; o++) w[o * l.in + i] *= channel[i];
    }
    const float in_scale = fmaxf(high - low, 1e-6f) / 255;
    Quantized z;
    z.zero_point = fminf(fmaxf(nearbyintf(-low / in_scale), 0), 255);
    std::tie(z.q, z.scale) = weights_int(w, l.out, 127);
    for (int o = 0; o < l.out; o++) {
        z.scale[o] *= in_scale;
        // the zero point's share of each sum, taken back out
        const float sum = std::accumulate(&z.q[o * l.in], &z.q[o * l.in] + l.in, 0.f);
        z.bias.push_back(l.b[o] - z.scale[o] * z.zero_point * sum);
    }
    for (int i = 0; i < l.in; i++) z.inverse.push_back(1 / (channel[i] * in_scale));
    return z;
}

// the setting of the least squared error on the samples
int Exporter::searched(const Layer& l) {
    multiply(l.w, l.in, l.out, SEARCH_ROWS, l.samples, want);
    affine(want, SEARCH_ROWS, l.out, std::vector<float>(l.out, 1), l.b, false, want);
    for (int s = 0; s < SETTINGS; s++) {
        const double alpha = ALPHAS[s / 6];
        const Quantized z = quantize(l, CLIPS[s % 6], alpha, 1 - alpha);
        k_quantize<<<SEARCH_ROWS / 64, l.in>>>(l.samples, l.in, upload(3, z.inverse), z.zero_point, u);
        multiply(z.q, l.in, l.out, SEARCH_ROWS, u, h);
        k_error<<<ERROR_BLOCKS, l.out>>>(h, want, l.out, upload(1, z.scale), upload(2, z.bias),
                                         errors + s * ERROR_BLOCKS);
    }
    const std::vector<float> e = to_host(errors, SETTINGS * ERROR_BLOCKS);
    int best = 0;
    double least = INFINITY;
    for (int s = 0; s < SETTINGS; s++) {
        const double error = std::accumulate(&e[s * ERROR_BLOCKS], &e[s * ERROR_BLOCKS] + ERROR_BLOCKS, 0.0);
        if (error < least) least = error, best = s;
    }
    return best;
}

// The network, its convolutions each `conv(layer, from, to)`; returns the value's mean before
// its tanh. With `last`, records the ranges the file gives
template <class Conv>
std::vector<float> Exporter::forward(bool last, Conv conv) {
    const std::vector<float> ones(HIDDEN, 1);
    auto absmax = [&](const float* from) {
        if (!last) return;
        const Columns c = columns(from, S, C);
        for (int i = 0; i < C; i++) x_absmax.push_back(fmaxf(-c.low[i], c.high[i]));
    };
    for (int i = 0; i < BLOCKS; i++) {
        absmax(x);
        CHECK_CUDA(cudaMemset(largest, 0, C * sizeof(float)));
        k_scan<<<n, C>>>(x, upload(0, scan_w[i]), upload(1, dw_bias[i]), y, largest);
        if (last)
            for (float v : to_host(largest, C)) scan_absmax.push_back(v);
        conv(2 * i, y, h);
        affine(h, S, H, slice(ones, 0, H), std::vector<float>(H), true, h);
        conv(2 * i + 1, h, y);
        k_add<<<n, C>>>(y, x);
    }
    absmax(x);
    affine(x, S, C, final_a, final_c, true, y);
    conv(2 * BLOCKS, y, h);
    k_value_pool<<<n, HEAD>>>(h, y);
    multiply(hidden_w, POOLED, HIDDEN, n, y, u);
    affine(u, n, HIDDEN, ones, hidden_b, true, u);
    multiply(value_w, HIDDEN, 1, n, u, y);
    affine(y, n, 1, {1}, value_b, false, y);
    CHECK_CUDA(cudaPeekAtLastError());
    return columns(y, n, 1).mean;
}

std::vector<uint8_t> Exporter::run(const std::vector<float>& params, const std::vector<float>& mean,
                                   const std::vector<float>& var, bool search) {
    // the normalizations folded in
    std::vector<float> scale(N::size), offset(N::size);
    auto fold = [&](int at, int channels, int a, int b) {
        for (int c = 0; c < channels; c++) {
            scale[at + c] = params[a + c] / sqrtf(var[at + c] + BN_EPS);
            offset[at + c] = params[b + c] - mean[at + c] * scale[at + c];
        }
    };
    auto folded = [&](int w, int out, int in, int at, std::vector<float>& to_w, std::vector<float>& to_b) {
        to_w = slice(params, w, out * in), to_b = slice(offset, at, out);
        for (int i = 0; i < out * in; i++) to_w[i] *= scale[at + i / in];
    };
    fold(N::stem, C, P::stem_a, P::stem_b);
    fold(N::final_, C, P::final_a, P::final_b);
    fold(N::heads, HEADS, P::heads_a, P::heads_b);
    folded(P::stem, C, 18, N::stem, stem_w, stem_b);
    folded(P::heads, HEADS, C, N::heads, layers[2 * BLOCKS].w, layers[2 * BLOCKS].b);
    final_a = slice(scale, N::final_, C), final_c = slice(offset, N::final_, C);
    hidden_w = slice(params, P::hidden_w, HIDDEN * POOLED), hidden_b = slice(params, P::hidden_b, HIDDEN);
    value_w = slice(params, P::value_w, HIDDEN), value_b = {params[P::value_b]};
    for (int i = 0; i < BLOCKS; i++) {
        const int o = P::block(i);
        fold(N::dw(i), C, o + P::dw_a, o + P::dw_b);
        fold(N::expand(i), H, o + P::expand_a, o + P::expand_b);
        fold(N::project(i), C, o + P::project_a, o + P::project_b);
        std::vector<float> w;
        folded(o + P::dw, C, TAPS, N::dw(i), w, dw_bias[i]);
        scan_w[i].resize(C * TAPS);
        for (int c = 0; c < C; c++)
            for (int t = 0; t < TAPS; t++)  // the centre first
                scan_w[i][c * TAPS + t] = w[c * TAPS + (t == 0 ? 28 : t <= 28 ? t - 1 : t)];
        folded(o + P::expand, H, C, N::expand(i), layers[2 * i].w, layers[2 * i].b);
        folded(o + P::project, C, H, N::project(i), layers[2 * i + 1].w, layers[2 * i + 1].b);
    }

    // the network in float: its convolutions' inputs' ranges and outputs' means
    k_stem<<<n, C>>>(me, opp, upload(0, stem_w), upload(1, std::vector<float>(C, 1)), upload(2, stem_b), x);
    const std::vector<float> stem_mean = columns(x, S, C).mean;
    const std::vector<float> value_mean = forward(false, [&](int i, const float* from, float* to) {
        Layer& l = layers[i];
        const Columns c = columns(from, S, l.in);
        l.low = c.low, l.high = c.high;
        if (l.samples) CHECK_CUDA(cudaMemcpy(l.samples, from, size_t(SEARCH_ROWS) * l.in * 4, cudaMemcpyDeviceToDevice));
        multiply(l.w, l.in, l.out, S, from, to);
        affine(to, S, l.out, std::vector<float>(l.out, 1), l.b, false, to);
        l.mean = columns(to, S, l.out).mean;
    });
    if (search || choices.empty()) {
        choices.clear();
        for (int i = 0; i < 2 * BLOCKS; i++) choices.push_back(searched(layers[i]));
    }
    for (int i = 0; i < 2 * BLOCKS; i++) {
        const double alpha = ALPHAS[choices[i] / 6];
        layers[i].quantized = quantize(layers[i], CLIPS[choices[i] % 6], alpha, 1 - alpha);
    }
    layers[2 * BLOCKS].quantized = quantize(layers[2 * BLOCKS], 1, 0.75f, 0.25f);

    // and quantized, each convolution's offsets corrected in turn by its outputs' means' shifts
    x_absmax.clear(), scan_absmax.clear();
    auto correct = [&](float* to, int channels, const std::vector<float>& wanted, std::vector<float>& bias) {
        std::vector<float> shift = columns(to, S, channels).mean;
        for (int c = 0; c < channels; c++) shift[c] = wanted[c] - shift[c], bias[c] += shift[c];
        affine(to, S, channels, std::vector<float>(channels, 1), shift, false, to);
    };
    std::vector<float> stem_bias = stem_b, stem_q;
    std::tie(stem_q, stem_scale) = weights_int(stem_w, C, STEM_LEVELS);
    k_stem<<<n, C>>>(me, opp, upload(0, stem_q), upload(1, stem_scale), upload(2, stem_b), x);
    correct(x, C, stem_mean, stem_bias);
    const std::vector<float> value_shifted = forward(true, [&](int i, const float* from, float* to) {
        Layer& l = layers[i];
        Quantized& z = l.quantized;
        if (i % 2) positive[i / 2] = columns(from, S, H).nonzero;
        k_quantize<<<n, l.in>>>(from, l.in, upload(3, z.inverse), z.zero_point, u);
        multiply(z.q, l.in, l.out, S, u, to);
        affine(to, S, l.out, z.scale, z.bias, false, to);
        correct(to, l.out, l.mean, z.bias);
    });
    value_b[0] -= value_shifted[0] - value_mean[0];

    // each block's hidden channels by how often they're not 0, least first
    for (int i = 0; i < BLOCKS; i++) {
        std::vector<int> order(H);
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return positive[i][a] < positive[i][b]; });
        auto rows = [&](std::vector<float>& v) {
            const std::vector<float> old = v;
            const int size = v.size() / H;
            for (int j = 0; j < H; j++) std::copy_n(&old[order[j] * size], size, &v[j * size]);
        };
        auto inputs = [&](std::vector<float>& v) {
            const std::vector<float> old = v;
            for (size_t j = 0; j < v.size(); j++) v[j] = old[j / H * H + order[j % H]];
        };
        Layer &expand = layers[2 * i], &project = layers[2 * i + 1];
        for (auto* v : {&expand.w, &expand.b, &expand.quantized.q, &expand.quantized.scale, &expand.quantized.bias})
            rows(*v);
        for (auto* v : {&project.w, &project.quantized.q, &project.quantized.inverse}) inputs(*v);
    }

    // the file, with donnager's parts that this network lacks set to add nothing: gates of 1
    // (a sigmoid of 40), and pooling, its scales and the parity's and orbits' offsets of 0
    NpzWriter z;
    const std::vector<float> zeros(H * 32);
    auto norm = [&](const char* name, double kind) {
        const double v[2] = {kind, 1e-5};
        z.add(std::string(name) + ".norm", "<f8", {2}, v);
    };
    const int64_t meta[4] = {C, 1, HEAD, BLOCKS};
    z.add("meta", "<i8", {4}, meta);
    z.add("square_w", {HEAD}, &params[P::square]);
    z.add("parity_bias", {C}, zeros.data());
    z.add("orbit_bias", {10, C}, zeros.data());
    z.add("x_absmax", {BLOCKS + 1, C}, x_absmax.data());
    z.add("scan_absmax", {BLOCKS, C}, scan_absmax.data());
    z.add("stem.w", {C, 2, 3, 3}, stem_w.data());
    z.add("stem.b", {C}, stem_b.data());
    norm("stem_norm", 0), norm("final_norm", 1);
    z.add("final_norm.a", {C}, final_a.data());
    z.add("final_norm.c", {C}, final_c.data());
    z.add("head.w", {HEADS, C, 1, 1}, layers[2 * BLOCKS].w.data());
    z.add("head.b", {HEADS}, layers[2 * BLOCKS].b.data());
    norm("policy_norm", 0), norm("pool_norm", 0), norm("value_norm", 0);
    z.add("pool_linear.w", {HEAD, POOLED}, &params[P::pool_linear]);
    z.add("pool_linear.b", {HEAD}, zeros.data());
    z.add("pass_linear.w", {1, POOLED}, &params[P::pass_w]);
    z.add("pass_linear.b", {1}, &params[P::pass_b]);
    z.add("value_hidden.w", {HIDDEN, POOLED}, hidden_w.data());
    z.add("value_hidden.b", {HIDDEN}, hidden_b.data());
    z.add("value_out.w", {1, HIDDEN}, value_w.data());
    z.add("value_out.b", {1}, value_b.data());
    const std::vector<float> open(8, 40);
    for (int i = 0; i < BLOCKS; i++) {
        const std::string b = "b" + std::to_string(i) + ".";
        z.scalar(b + "pool_channels", 16);
        z.add(b + "taps", "<i4", {0, 2}, nullptr);
        z.add(b + "dw", {C, 0}, nullptr);
        z.add(b + "dw_bias", {C}, dw_bias[i].data());
        z.scalar(b + "scan_length", 7);
        z.add(b + "scan_w", {C, TAPS}, scan_w[i].data());
        z.add(b + "scan_gate_w", {8, C}, zeros.data());
        z.add(b + "scan_gate_b", {8}, open.data());
        z.add(b + "expand.w", {H, C, 1, 1}, layers[2 * i].w.data());
        z.add(b + "expand.b", {H}, layers[2 * i].b.data());
        z.add(b + "project.w", {C, H, 1, 1}, layers[2 * i + 1].w.data());
        z.add(b + "project.b", {C}, layers[2 * i + 1].b.data());
        for (const char* part : {"pool", "pool_gamma"}) {
            z.add(b + part + ".w", {H, 32}, zeros.data());
            z.add(b + part + ".b", {H}, zeros.data());
        }
    }
    std::vector<int16_t> stem_int(C * 4 * 9);  // padded to 4 planes
    for (int c = 0; c < C; c++)
        for (int j = 0; j < 18; j++) stem_int[c * 36 + j] = stem_q[c * 18 + j];
    const std::vector<float> ones(4, 1);
    z.add("q.stem.q", "<i2", {C, 4, 3, 3}, stem_int.data());
    z.add("q.stem.scale", {C}, stem_scale.data());
    z.add("q.stem.bias", {C}, stem_bias.data());
    z.add("q.stem.inverse", {4}, ones.data());
    z.scalar("q.stem.zero_point", 0);
    for (int i = 0; i <= 2 * BLOCKS; i++) {
        const Layer& l = layers[i];
        const std::string q =
            i == 2 * BLOCKS ? "q.head." : "q." + std::to_string(i / 2) + (i % 2 ? ".project." : ".expand.");
        const std::vector<int8_t> bytes(l.quantized.q.begin(), l.quantized.q.end());
        z.add(q + "q", "|i1", {l.out, l.in, 1, 1}, bytes.data());
        z.add(q + "scale", {l.out}, l.quantized.scale.data());
        z.add(q + "bias", {l.out}, l.quantized.bias.data());
        z.add(q + "inverse", {l.in}, l.quantized.inverse.data());
        z.scalar(q + "zero_point", int64_t(l.quantized.zero_point));
    }
    return z.finish();
}
