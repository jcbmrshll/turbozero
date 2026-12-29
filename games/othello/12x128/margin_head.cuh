// What an ATTENTIVE network's margin has besides: features pooled by attention, and a hidden layer
// that moves with the phase of the game. A kernel's block takes a board.
#pragma once
#include "kernels.cuh"

namespace othello {
constexpr int ATTENTION = QUERIES * HEAD;  // its features, and the threads of its kernels
constexpr real_t MOST_SCALE = 16, LENGTH_EPSILON = 1e-6;

// Each query pools a board's value channels v, after their ReLU, over the squares: by the softmax of
// scale * cos(query, v[sq]), its scale at most MOST_SCALE
struct Attention {
    real_t v[64][HEAD], share[QUERIES][64], total[QUERIES];
    real_t logit[QUERIES][64], unit[64];  // 1 / v[sq]'s length

    static __device__ __forceinline__ real_t inverse_length(real_t square) { return 1 / sqrt(square + LENGTH_EPSILON); }
    // `queries` are (QUERIES, HEAD), then their scales' logarithms
    __device__ __forceinline__ void attend(const compute_t* __restrict__ y, Norm norm, const real_t* queries) {
        const int t = threadIdx.x, sq = t % 64;
        const int channel = 2 * HEAD + t % HEAD;
        for (int i = t; i < 64 * HEAD; i += ATTENTION)
            v[i / HEAD][t % HEAD] = relu(Channel(norm, channel).y(real(y[i / HEAD * HEADS + channel])));
        __syncthreads();
        for (int q = t / 64; q < QUERIES; q += ATTENTION / 64) {
            real_t dot = 0, vv = 0, qq = 0;
#pragma unroll
            for (int c = 0; c < HEAD; c++) {
                const real_t a = v[sq][c], b = queries[q * HEAD + c];
                dot += a * b, vv += a * a, qq += b * b;
            }
            const real_t one = inverse_length(vv);
            if (q == 0) unit[sq] = one;
            logit[q][sq] = fmin(exp(queries[ATTENTION + q]), MOST_SCALE) * dot * one * inverse_length(qq);
            share[q][sq] = exp(logit[q][sq]);  // at most e^16
        }
        __syncthreads();
        if (t < QUERIES) {
            real_t sum = 0;
            for (int s = 0; s < 64; s++) sum += share[t][s];
            total[t] = sum;
        }
        __syncthreads();
    }
};

// y is the heads' convolutions' output; the features go after a board's POOLED
__global__ void k_attend(const compute_t* __restrict__ y, Norm norm, const real_t* queries, real_t* features) {
    __shared__ Attention a;
    a.attend(y + size_t(blockIdx.x) * 64 * HEADS, norm, queries);
    const int q = threadIdx.x / HEAD, c = threadIdx.x % HEAD;
    real_t sum = 0;
#pragma unroll
    for (int sq = 0; sq < 64; sq++) sum += a.share[q][sq] * a.v[sq][c];
    features[size_t(blockIdx.x) * (POOLED + ATTENTION) + POOLED + threadIdx.x] = sum / a.total[q];
}
// From g, the gradient of the features normalized: adds that of the value channels' to gy, and writes
// the queries' and their scales', (boards, QUERIES * (HEAD + 1)) partial sums
__global__ void k_attend_back(const compute_t* __restrict__ y, Norm norm, const real_t* queries,
                              const real_t* __restrict__ features, const real_t* __restrict__ g, Norm features_norm,
                              real_t* __restrict__ gy, real_t* part) {
    __shared__ Attention a;
    // the features' gradient; by query and square, that of the dot product and, times it, of the logit
    __shared__ real_t gfeatures[ATTENTION], gdot[QUERIES][64], glogit[QUERIES][64];
    const int t = threadIdx.x, board = blockIdx.x;
    a.attend(y + size_t(board) * 64 * HEADS, norm, queries);
    features += size_t(board) * (POOLED + ATTENTION) + POOLED, g += size_t(board) * (POOLED + ATTENTION) + POOLED;
    gfeatures[t] = Channel(features_norm, POOLED + t).back(g[t], features[t]);
    __syncthreads();
    for (int q = t / 64, sq = t % 64; q < QUERIES; q += ATTENTION / 64) {
        real_t sum = 0, qq = 0;
#pragma unroll
        for (int c = 0; c < HEAD; c++) {
            sum += gfeatures[q * HEAD + c] * (a.v[sq][c] - features[q * HEAD + c]);
            qq += queries[q * HEAD + c] * queries[q * HEAD + c];
        }
        const real_t gl = a.share[q][sq] / a.total[q] * sum;
        glogit[q][sq] = gl * a.logit[q][sq];
        gdot[q][sq] = gl * fmin(exp(queries[ATTENTION + q]), MOST_SCALE) * a.unit[sq] * Attention::inverse_length(qq);
    }
    __syncthreads();
    gy += size_t(board) * 64 * HEADS;
    for (int i = t; i < 64 * HEAD; i += ATTENTION) {
        const int sq = i / HEAD, c = i % HEAD;
        const real_t v = a.v[sq][c];
        if (!(v > 0)) continue;
        real_t sum = 0, along = 0;  // a longer v has the same cosine
#pragma unroll
        for (int q = 0; q < QUERIES; q++) {
            sum += a.share[q][sq] / a.total[q] * gfeatures[q * HEAD + c] + gdot[q][sq] * queries[q * HEAD + c];
            along += glogit[q][sq];
        }
        gy[sq * HEADS + 2 * HEAD + c] += sum - along * a.unit[sq] * a.unit[sq] * v;
    }
    const int q = t / HEAD, c = t % HEAD;
    real_t sum = 0, along = 0, qq = 0;
#pragma unroll
    for (int sq = 0; sq < 64; sq++) sum += gdot[q][sq] * a.v[sq][c], along += glogit[q][sq];
#pragma unroll
    for (int i = 0; i < HEAD; i++) qq += queries[q * HEAD + i] * queries[q * HEAD + i];
    const real_t unit = Attention::inverse_length(qq);
    part += size_t(board) * QUERIES * (HEAD + 1);
    part[t] = sum - along * unit * unit * queries[t];
    if (c == 0) part[ATTENTION + q] = exp(queries[ATTENTION + q]) < MOST_SCALE ? along : real_t(0);
}

// How much of each phase a board is in: 4 discs are all the first, 54 or more all the last, and those
// between are in the two next to them. PHASES threads
__global__ void k_phases(const Othello::Input* inputs, real_t* phases) {
    const Othello::Input x = inputs[blockIdx.x];
    const real_t at = fmin(fmax(real_t(__popcll(x.me | x.opp) - 4) / 50, real_t(0)), real_t(1)) * (PHASES - 1);
    phases[size_t(blockIdx.x) * PHASES + threadIdx.x] = fmax(1 - fabs(at - int(threadIdx.x)), real_t(0));
}
// The hidden layer from its matrix's output h, moved by its offsets, then by the phase: `phased` is
// (boards, 2 HIDDEN), what that adds, and what it scales by, before a tanh. A thread a unit
__global__ void k_phase(const real_t* __restrict__ h, const real_t* offsets, const real_t* __restrict__ phased,
                        real_t* __restrict__ out) {
    const int u = threadIdx.x;
    const size_t at = size_t(blockIdx.x) * HIDDEN + u;
    phased += size_t(blockIdx.x) * 2 * HIDDEN + u;
    out[at] = relu((h[at] + offsets[u]) * (1 + tanh(phased[HIDDEN])) + phased[0]);
}
// g, the gradient of its output, becomes that of h
__global__ void k_phase_back(const real_t* __restrict__ h, const real_t* offsets, const real_t* __restrict__ phased,
                             const real_t* __restrict__ out, real_t* __restrict__ g, real_t* __restrict__ gphased) {
    const int u = threadIdx.x;
    const size_t at = size_t(blockIdx.x) * HIDDEN + u;
    phased += size_t(blockIdx.x) * 2 * HIDDEN + u, gphased += size_t(blockIdx.x) * 2 * HIDDEN + u;
    const real_t turn = tanh(phased[HIDDEN]), gout = out[at] > 0 ? g[at] : real_t(0);
    gphased[0] = gout, gphased[HIDDEN] = gout * (h[at] + offsets[u]) * (1 - turn * turn);
    g[at] = gout * (1 + turn);
}
}  // namespace othello
