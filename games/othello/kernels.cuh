// The 4x64 network's kernels. Feature maps are (boards, 64 squares, channels). Unless it says
// otherwise, a kernel's block takes a board and a thread a channel, down the squares.
#pragma once
#include "../../core/gpu.h"
#include "game.h"
#include "layout.h"

namespace othello {
constexpr int BACK_BOARDS = 4;  // boards a block takes in the kernels that sum the gradients of the
                                // filters' weights: fewer partial sums of so many weights

__device__ __forceinline__ real_t relu(real_t v) { return v > 0 ? v : real_t(0); }

// A normalization's arrays, a value a channel
struct Norm {
    real_t *mean, *rsq, *scale, *offset;  // 1 / sqrt(variance), and the weights' scale times it
    real_t *gmean, *gzmean;               // the batch's means of its output's gradient g, and of g * z
    Norm at(int c) const { return {mean + c, rsq + c, scale + c, offset + c, gmean + c, gzmean + c}; }
};
// and one channel of it
struct Channel {
    real_t mean, rsq, scale, offset, gmean, gzmean;
    __device__ __forceinline__ Channel(const Norm& n, int c)
        : mean(n.mean[c]), rsq(n.rsq[c]), scale(n.scale[c]), offset(n.offset[c]), gmean(n.gmean[c]),
          gzmean(n.gzmean[c]) {}
    __device__ __forceinline__ real_t z(real_t v) const { return (v - mean) * rsq; }
    __device__ __forceinline__ real_t y(real_t v) const { return (v - mean) * scale + offset; }
    // the gradient of v, from g, that of y(v)
    __device__ __forceinline__ real_t back(real_t g, real_t v) const { return scale * (g - gmean - z(v) * gzmean); }
};
// Two sums a thread makes for its channel, to (blocks, 2, channels): of the values and squares a
// normalization's statistics come from, or of g and g * z
struct Sums {
    real_t first = 0, second = 0;
    __device__ __forceinline__ void add(real_t a, real_t b) { first += a, second += b; }
    __device__ __forceinline__ void store(real_t* part, int channels) const {
        part[(blockIdx.x * 2) * channels + threadIdx.x] = first;
        part[(blockIdx.x * 2 + 1) * channels + threadIdx.x] = second;
    }
};

__global__ void k_cast(const real_t* in, compute_t* out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = compute(in[i]);
}

// out[row / 64, j] = the sum of 64 rows' part[row, j], j < width
__global__ void k_reduce(const real_t* __restrict__ part, int rows, int width, real_t* __restrict__ out) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x, from = blockIdx.y * 64;
    if (j >= width) return;
    real_t sum = 0;
#pragma unroll
    for (int i = 0; i < 64; i++)
        if (from + i < rows) sum += part[size_t(from + i) * width + j];
    out[size_t(blockIdx.y) * width + j] = sum;
}

// y's sums around `near`, for its statistics
template <int K>
__global__ void k_sums(const compute_t* __restrict__ y, const real_t* near, real_t* __restrict__ part) {
    const int c = threadIdx.x;
    y += size_t(blockIdx.x) * 64 * K + c;
    const real_t m = near[c];
    Sums sums;
#pragma unroll
    for (int sq = 0; sq < 64; sq++) {
        const real_t v = real(y[sq * K]) - m;
        sums.add(v, v * v);
    }
    sums.store(part, K);
}

// A thread a channel: what applying a normalization takes. With `sums`, over `rows` squares around
// s.mean, s becomes the batch's statistics first. `weights` are its scales
__global__ void k_norm(const real_t* sums, int channels, int rows, Statistics s, const real_t* weights, Norm norm) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    if (sums) {
        const real_t off = sums[c] / rows;
        s.mean[c] += off;
        s.var[c] = fmax(sums[channels + c] / rows - off * off, real_t(0));
    }
    norm.mean[c] = s.mean[c];
    norm.rsq[c] = 1 / sqrt(s.var[c] + real_t(1e-5));
    norm.scale[c] = norm.rsq[c] * weights[c];
    norm.offset[c] = weights[Norms::size + c];
}

// y normalized (then through a ReLU)
template <class V, int K, bool RELU>
__global__ void k_apply(const V* __restrict__ y, Norm norm, compute_t* __restrict__ out) {
    const int c = threadIdx.x;
    const size_t at = size_t(blockIdx.x) * 64 * K + c;
    y += at, out += at;
    const Channel n(norm, c);
#pragma unroll
    for (int sq = 0; sq < 64; sq++) {
        const real_t v = n.y(real(y[sq * K]));
        out[sq * K] = compute(RELU ? relu(v) : v);
    }
}

// A normalization's backward pass, first half: the sums of its output's gradient g, and of g * z.
// With RELU, g is that of the ReLU after it
template <class G, class V, int K, bool RELU>
__global__ void k_back_sums(const G* __restrict__ g, const V* __restrict__ y, Norm norm, real_t* __restrict__ part) {
    const int c = threadIdx.x;
    const size_t at = size_t(blockIdx.x) * 64 * K + c;
    g += at, y += at;
    const Channel n(norm, c);
    Sums sums;
#pragma unroll
    for (int sq = 0; sq < 64; sq++) {
        const real_t v = real(y[sq * K]), gy = !RELU || n.y(v) > 0 ? real(g[sq * K]) : real_t(0);
        sums.add(gy, gy * n.z(v));
    }
    sums.store(part, K);
}
// from those, a thread a channel, its scales' and offsets' gradients
__global__ void k_norm_back(const real_t* sums, int channels, int rows, Norm norm, real_t* grads) {
    const int c = threadIdx.x;
    grads[Norms::size + c] = sums[c];
    grads[c] = sums[channels + c];
    norm.gmean[c] = sums[c] / rows;
    norm.gzmean[c] = sums[channels + c] / rows;
}
// its second half: y's gradient
template <class G, class V, class O, int K, bool RELU>
__global__ void k_back_apply(const G* __restrict__ g, const V* __restrict__ y, Norm norm, O* __restrict__ out) {
    const int c = threadIdx.x;
    const size_t at = size_t(blockIdx.x) * 64 * K + c;
    g += at, y += at, out += at;
    const Channel n(norm, c);
#pragma unroll
    for (int sq = 0; sq < 64; sq++) {
        const real_t v = real(y[sq * K]), gy = !RELU || n.y(v) > 0 ? real(g[sq * K]) : real_t(0);
        const real_t gv = n.back(gy, v);
        if constexpr (std::is_same_v<O, real_t>) out[sq * K] = gv;
        else out[sq * K] = compute(gv);
    }
}

// The stem, a 3x3 convolution of the two planes of discs. each(i, j) for every square i of the
// filter whose square j is on the board, around sq
template <class F>
__device__ __forceinline__ void around(int sq, F each) {
#pragma unroll
    for (int i = 0; i < 9; i++) {
        const int r = sq / 8 + i / 3 - 1, c = sq % 8 + i % 3 - 1;
        if (r >= 0 && r < 8 && c >= 0 && c < 8) each(i, r * 8 + c);
    }
}
__global__ void k_stem(const Othello::Input* inputs, const real_t* w, const real_t* near, compute_t* __restrict__ out,
                       real_t* part) {
    const int c = threadIdx.x;
    real_t k[18];
#pragma unroll
    for (int i = 0; i < 18; i++) k[i] = w[c * 18 + i];
    const Othello::Input x = inputs[blockIdx.x];
    out += size_t(blockIdx.x) * 64 * C + c;
    Sums sums;
    for (int sq = 0; sq < 64; sq++) {
        real_t v = 0;
        around(sq, [&](int i, int from) {
            if (x.me >> from & 1) v += k[i];
            if (x.opp >> from & 1) v += k[9 + i];
        });
        out[sq * C] = compute(v);
        const real_t o = real(out[sq * C]) - near[c];
        sums.add(o, o * o);
    }
    sums.store(part, C);
}
// its weights' gradients, (blocks, C, 18) partial sums, from gx, that of its output y normalized
__global__ void k_stem_back(const Othello::Input* inputs, int count, const real_t* __restrict__ gx,
                            const compute_t* __restrict__ y, Norm norm, real_t* part) {
    const int c = threadIdx.x;
    const Channel n(norm, c);
    real_t k[18] = {};
    for (int board = blockIdx.x * BACK_BOARDS; board < min(count, int(blockIdx.x + 1) * BACK_BOARDS); board++) {
        const Othello::Input x = inputs[board];
        for (int sq = 0; sq < 64; sq++) {
            const size_t at = (size_t(board) * 64 + sq) * C + c;
            const real_t g = n.back(gx[at], real(y[at]));
            around(sq, [&](int i, int from) {
                if (x.me >> from & 1) k[i] += g;
                if (x.opp >> from & 1) k[9 + i] += g;
            });
        }
    }
#pragma unroll
    for (int i = 0; i < 18; i++) part[(size_t(blockIdx.x) * C + c) * 18 + i] = k[i];
}

// The depthwise filters' taps are the 9 (row, column) steps in turn, 7 distances along each, the
// centre alone in the middle. This lists every square and tap t whose square, `from`, is on the board
struct Taps {
    static constexpr int COUNT = 64 + 1456;  // a queen's moves on an empty board, and staying
    uint8_t square[COUNT], tap[COUNT], from[COUNT];
    constexpr Taps() : square{}, tap{}, from{} {
        int n = 0;
        for (int sq = 0; sq < 64; sq++)
            for (int t = 0; t < TAPS; t++) {
                const int u = t <= 28 ? t : t + 6;  // as if the centre had 7 too
                const int d = u / 7, k = t == 28 ? 0 : u % 7 + 1;
                const int r = sq / 8 + k * (d / 3 - 1), c = sq % 8 + k * (d % 3 - 1);
                if (r >= 0 && r < 8 && c >= 0 && c < 8) square[n] = sq, tap[n] = t, from[n++] = r * 8 + c;
            }
    }
};
__device__ constexpr Taps ALL_TAPS;
// each(square, tap, from) for all of them. A thread has its channel of a board in registers, and with
// this unrolled every index is a constant: 1,520 multiply-adds in a row
template <class F>
__device__ __forceinline__ void taps(F each) {
#pragma unroll
    for (int i = 0; i < Taps::COUNT; i++) each(ALL_TAPS.square[i], ALL_TAPS.tap[i], ALL_TAPS.from[i]);
}

// The trunk before a block, x: that before the last one (null before the first) plus y normalized,
// what the stem or the last block gave. Then the block's filters of it, and the sums of those
__global__ void k_filter(const real_t* __restrict__ before, const compute_t* __restrict__ y, Norm norm,
                         const real_t* w, const real_t* near, real_t* __restrict__ x, compute_t* __restrict__ out,
                         real_t* part) {
    const int c = threadIdx.x;
    const size_t at = size_t(blockIdx.x) * 64 * C + c;
    y += at, x += at, out += at;
    real_t k[TAPS], in[64] = {}, v[64] = {};
#pragma unroll
    for (int t = 0; t < TAPS; t++) k[t] = w[c * TAPS + t];
    if (before)
#pragma unroll
        for (int sq = 0; sq < 64; sq++) in[sq] = before[at + sq * C];
    const Channel n(norm, c);
#pragma unroll
    for (int sq = 0; sq < 64; sq++) x[sq * C] = in[sq] += n.y(real(y[sq * C]));
    taps([&](int sq, int t, int from) { v[sq] += k[t] * in[from]; });
    const real_t m = near[c];
    Sums sums;
#pragma unroll
    for (int sq = 0; sq < 64; sq++) {
        const compute_t o = compute(v[sq]);
        out[sq * C] = o;
        sums.add(real(o) - m, (real(o) - m) * (real(o) - m));
    }
    sums.store(part, C);
}

// Its backward pass, merged with the second half of the normalization after the filters: from g,
// that one's output's gradient, the filters' weights' ((blocks, C, TAPS) partial sums, tap_part)
// and their input x's, added to the trunk's gx. That is then the gradient of `below` normalized,
// which the trunk last added: so also the first half of that normalization
__global__ void k_filter_back(int count, const real_t* __restrict__ x, const compute_t* __restrict__ y,
                              const compute_t* __restrict__ g, const real_t* w, Norm norm,
                              const compute_t* __restrict__ below, Norm below_norm, real_t* __restrict__ gx,
                              real_t* __restrict__ tap_part, real_t* __restrict__ part) {
    const int c = threadIdx.x;
    const Channel n(norm, c), under(below_norm, c);
    real_t gk[TAPS] = {};
    Sums sums;
    for (int board = blockIdx.x * BACK_BOARDS; board < min(count, int(blockIdx.x + 1) * BACK_BOARDS); board++) {
        const size_t at = size_t(board) * 64 * C + c;
        real_t gy[64];
#pragma unroll
        for (int sq = 0; sq < 64; sq++) gy[sq] = n.back(real(g[at + sq * C]), real(y[at + sq * C]));
        {
            real_t k[TAPS], v[64] = {};
#pragma unroll
            for (int t = 0; t < TAPS; t++) k[t] = w[c * TAPS + t];
            taps([&](int sq, int t, int from) { v[from] += k[t] * gy[sq]; });
#pragma unroll
            for (int sq = 0; sq < 64; sq++) {
                const real_t whole = gx[at + sq * C] + v[sq];
                gx[at + sq * C] = whole;
                sums.add(whole, whole * under.z(real(below[at + sq * C])));
            }
        }
        real_t in[64];
#pragma unroll
        for (int sq = 0; sq < 64; sq++) in[sq] = x[at + sq * C];
        taps([&](int sq, int t, int from) { gk[t] += gy[sq] * in[from]; });
    }
#pragma unroll
    for (int t = 0; t < TAPS; t++) tap_part[(size_t(blockIdx.x) * C + c) * TAPS + t] = gk[t];
    sums.store(part, C);
}

// the trunk after the last block, and its sums
__global__ void k_last_trunk(const real_t* __restrict__ before, const compute_t* __restrict__ y, Norm norm,
                             const real_t* near, real_t* __restrict__ x, real_t* __restrict__ part) {
    const int c = threadIdx.x;
    const size_t at = size_t(blockIdx.x) * 64 * C + c;
    before += at, y += at, x += at;
    const Channel n(norm, c);
    const real_t m = near[c];
    Sums sums;
#pragma unroll
    for (int sq = 0; sq < 64; sq++) {
        const real_t v = before[sq * C] + n.y(real(y[sq * C]));
        x[sq * C] = v;
        sums.add(v - m, (v - m) * (v - m));
    }
    sums.store(part, C);
}

// The heads, from their convolutions' output y. A thread a channel of the two that are pooled:
// (boards, 2, POOLED) means and maxima, and (boards, 2, HEAD) how many squares share each maximum
__global__ void k_pool(const compute_t* __restrict__ y, Norm norm, real_t* pooled, uint8_t* ties) {
    const int c = threadIdx.x, board = blockIdx.x;
    const Channel n(norm, HEAD + c);
    y += size_t(board) * 64 * HEADS + HEAD + c;
    real_t sum = 0, most = 0;
    int tied = 0;
#pragma unroll
    for (int sq = 0; sq < 64; sq++) {
        const real_t v = relu(n.y(real(y[sq * HEADS])));
        sum += v;
        tied = v > most ? 1 : tied + (v == most);
        most = v > most ? v : most;
    }
    pooled += (size_t(board) * 2 + c / HEAD) * POOLED + c % HEAD;
    pooled[0] = sum / 64;
    pooled[HEAD] = most;
    ties[size_t(board) * 2 * HEAD + c] = tied;
}
// A maximum's gradient is shared by the squares at it, a mean's by all
__global__ void k_pool_back(const compute_t* __restrict__ y, Norm norm, const real_t* pooled, const uint8_t* ties,
                            const real_t* gpooled, real_t* __restrict__ gy) {
    const int c = threadIdx.x, board = blockIdx.x;
    const Channel n(norm, HEAD + c);
    const size_t at = size_t(board) * 64 * HEADS + HEAD + c;
    const size_t of = (size_t(board) * 2 + c / HEAD) * POOLED + c % HEAD;
    y += at, gy += at;
    const real_t most = pooled[of + HEAD], mean = gpooled[of] / 64;
    const real_t share = gpooled[of + HEAD] / ties[size_t(board) * 2 * HEAD + c];
#pragma unroll
    for (int sq = 0; sq < 64; sq++) {
        const real_t v = n.y(real(y[sq * HEADS]));
        gy[sq * HEADS] = v > 0 ? mean + (v == most ? share : real_t(0)) : real_t(0);
    }
}

// a thread a move: a square's logit from its policy channels, each moved by `bias`, which comes from
// the pooled features; the pass's from those features alone
__global__ void k_logits(const compute_t* __restrict__ y, Norm norm, const real_t* bias, const real_t* pooled,
                         const real_t* weights, real_t* logits) {
    const int board = blockIdx.x, a = threadIdx.x;
    real_t v = 0;
    if (a < Othello::PASS) {
        y += (size_t(board) * 64 + a) * HEADS;
#pragma unroll
        for (int c = 0; c < HEAD; c++)
            v += relu(Channel(norm, c).y(real(y[c])) + bias[board * HEAD + c]) * weights[Weights::square + c];
    } else {
        for (int i = 0; i < POOLED; i++) v += pooled[size_t(board) * 2 * POOLED + i] * weights[Weights::pass_w + i];
        v += weights[Weights::pass_b];
    }
    logits[size_t(board) * Othello::ACTIONS + a] = v;
}
// (boards, HEAD + 1) are the gradients of the squares' weights, then of the pass's offset
__global__ void k_logits_back(const compute_t* __restrict__ y, Norm norm, const real_t* bias, const real_t* weights,
                              const real_t* __restrict__ glogits, real_t* __restrict__ gy, real_t* gbias,
                              real_t* part) {
    const int c = threadIdx.x, board = blockIdx.x;
    const Channel n(norm, c);
    const real_t add = bias[board * HEAD + c], w = weights[Weights::square + c];
    const size_t at = size_t(board) * 64 * HEADS + c;
    y += at, gy += at, glogits += size_t(board) * Othello::ACTIONS;
    real_t gw = 0, sum = 0;
#pragma unroll
    for (int sq = 0; sq < 64; sq++) {
        const real_t v = n.y(real(y[sq * HEADS])) + add, g = v > 0 ? glogits[sq] * w : real_t(0);
        gw += glogits[sq] * relu(v);
        gy[sq * HEADS] = g;
        sum += g;
    }
    gbias[board * HEAD + c] = sum;
    part[board * (HEAD + 1) + c] = gw;
    if (c == 0) part[board * (HEAD + 1) + HEAD] = glogits[Othello::PASS];
}

// the value, and the hidden layer's offsets and ReLU: a warp a board
__global__ void k_value(real_t* hidden, int count, const real_t* weights, real_t* values) {
    const int board = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (board >= count) return;
    hidden += size_t(board) * HIDDEN;
    real_t v = 0;
#pragma unroll
    for (int i = lane; i < HIDDEN; i += 32) {
        hidden[i] = relu(hidden[i] + weights[Weights::hidden_b + i]);
        v += hidden[i] * weights[Weights::value_w + i];
    }
    for (int o = 16; o; o >>= 1) v += __shfl_down_sync(0xffffffff, v, o);
    if (!lane) values[board] = v + weights[Weights::value_b];
}
// the hidden layer's gradient, before its ReLU
__global__ void k_value_back(const real_t* hidden, const real_t* weights, const real_t* gvalue, real_t* ghidden) {
    const int i = threadIdx.x, board = blockIdx.x;
    const size_t at = size_t(board) * HIDDEN + i;
    ghidden[at] = hidden[at] > 0 ? gvalue[board] * weights[Weights::value_w + i] : real_t(0);
}
}  // namespace othello
