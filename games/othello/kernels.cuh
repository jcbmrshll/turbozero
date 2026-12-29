// The 4x64 network's own kernels, laid out as shared.cuh's.
#pragma once
#include "layout.h"

namespace othello {
// the stem's weights' gradients, (blocks, C, 18) partial sums, from gx, that of its output y normalized
// of `boards` boards a block
__global__ void k_stem_back(const Othello::Input* inputs, int count, int boards, const real_t* __restrict__ gx,
                            const compute_t* __restrict__ y, Norm norm, real_t* part) {
    const int c = threadIdx.x;
    const Channel n(norm, c);
    real_t k[18] = {};
    for (int board = blockIdx.x * boards; board < min(count, int(blockIdx.x + 1) * boards); board++) {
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
// which the trunk last added: so also the first half of that normalization. A block takes `boards` boards
__global__ void k_filter_back(int count, int boards, const real_t* __restrict__ x, const compute_t* __restrict__ y,
                              const compute_t* __restrict__ g, const real_t* w, Norm norm,
                              const compute_t* __restrict__ below, Norm below_norm, real_t* __restrict__ gx,
                              real_t* __restrict__ tap_part, real_t* __restrict__ part) {
    const int c = threadIdx.x;
    const Channel n(norm, c), under(below_norm, c);
    real_t gk[TAPS] = {};
    Sums sums;
    for (int board = blockIdx.x * boards; board < min(count, int(blockIdx.x + 1) * boards); board++) {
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
