// Parameterized Othello ray-network variants for Track 1 architecture & stem screening.
//
// Builds on the existing 12x128 kernels without modifying any baseline files, adding:
//   - Arbitrary depth/width and rational MLP expansion ratio (EXPAND_NUM / EXPAND_DEN)
//   - General-width ray scan backward supporting non-power-of-2 gate groups (e.g., C = 16, 96, 160, 192)
//   - Optional gated MLP (ReLU-GLU matching donnager: relu(u * (1 + tanh(gamma)) + pool_add) * v)
//   - Configurable phase-conditioned pattern LUTs (PAT_PHASES = 0, 1, 2, 3, 4, ...)
//   - Configurable pattern family sets (PAT_MODE: BASE=8, EXT=11, FEW=4, SUPER=14; bool false/true -> BASE/EXT)
//   - Optional explicit bitboard input planes (EXTRA_PLANES: legal moves, frontier discs, stable edges)
//   - Configurable margin-head attention queries (QUERIES) and phase basis count (HEAD_PHASES)
//   - Optional hybrid ray-scan + full 64x64 Multi-Head Self-Attention in upper ATTN_BLOCKS layers
//     (Pre-Norm, QKV + output projections, scaled dot-product attention with D4-equivariant pairwise bias)
//
// Baseline parity: ArchSpec<12, 128, 2, 1, 1, false, false, false, 4, 6> matches
// RayNetwork<othello::Rays<12, 128, true, true>> in parameter layout, tensor names, and math.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "margin_head.cuh"
#include "patterns_ext.cuh"

namespace othello {

// ---------------------------------------------------------------------------
// General-width ray scan backward (supports any C divisible by GATES, up to 1024)
// ---------------------------------------------------------------------------
// Avoids warp-shuffle assumptions on GROUP = C / GATES and keeps per-tap gradients
// directly in tap_part so static shared memory stays small even for C = 160, 192, 256.
template <int C>
__global__ void k_scan_back_var(int count, int boards, const real_t* __restrict__ x, const compute_t* __restrict__ gates,
                                Norm gate_norm, const compute_t* __restrict__ y, const compute_t* __restrict__ g,
                                const real_t* w, Norm norm, real_t* __restrict__ gx, real_t* __restrict__ ggates,
                                real_t* __restrict__ tap_part) {
    constexpr int GROUP = C / GATES;
    static_assert(C % GATES == 0 && C >= GATES);
    __shared__ real_t opened[4][GATES * 64], gopened[GATES * 64], slope[GATES * 64], gopen_buf[7 * C];
    const int c = threadIdx.x, gate = c / GROUP;
    const Channel n(norm, c);
    w += c * TAPS;
    real_t* my_gw = tap_part + (size_t(blockIdx.x) * C + c) * TAPS;
    for (int t = 0; t < TAPS; t++) my_gw[t] = 0;
    for (int board = blockIdx.x * boards; board < min(count, int(blockIdx.x + 1) * boards); board++) {
        __syncthreads();
        for (int i = c; i < GATES * 64; i += C) {
            const real_t v = Channel(gate_norm, i / 64).y(real(gates[(size_t(board) * 64 + i % 64) * GATES + i / 64]));
            const real_t open = sigmoid(v);
            slope[i] = open * sigmoid(-v), gopened[i] = 0;
            for (int quarter = 0; quarter < 4; quarter++)
                opened[quarter][i / 64 * 64 + turned(i % 64, 4 - quarter)] = open;
        }
        __syncthreads();
        const size_t at = size_t(board) * 64 * C + c;
        real_t in[64], gy[64], gin[64], centre = 0;
#pragma unroll
        for (int sq = 0; sq < 64; sq++) {
            in[sq] = x[at + sq * C], gy[sq] = n.back(real(g[at + sq * C]), real(y[at + sq * C]));
            gin[sq] = w[0] * gy[sq], centre += gy[sq] * in[sq];
        }
        my_gw[0] += centre;
#pragma unroll 1
        for (int quarter = 0; quarter < 4; quarter++) {
            const real_t* open = opened[quarter] + gate * 64;
#pragma unroll
            for (int ray = 0; ray < 2; ray++) {
                const int step = ray ? 9 : 1, tap = TURNED_TAPS[quarter][ray] - 1;
                real_t k[8], gk[8] = {};
#pragma unroll
                for (int i = 1; i < 8; i++) k[i] = w[tap + i];
#pragma unroll
                for (int start = 0; start < 64; start++) {
                    if (start % 8 && !(ray && start < 8)) continue;
                    const int last = ray ? 7 - start / 8 - start % 8 : 7;
                    if (!last) continue;
                    real_t gopen[8] = {};
#pragma unroll
                    for (int s = 0; s < last; s++) {
                        const int sq = start + s * step, reach = last - s;
                        real_t h[9], e = gy[sq];
#pragma unroll
                        for (int i = 7; i > 1; i--) {
                            const int from = sq + i * step;
                            if (i == reach) h[i] = k[i] * in[from];
                            else if (i < reach) h[i] = k[i] * in[from] + open[from] * h[i + 1];
                        }
#pragma unroll
                        for (int i = 1; i < 8; i++) {
                            const int from = sq + i * step;
                            if (i > reach) continue;
                            gk[i] += e * in[from], gin[from] += e * k[i];
                            if (i < reach) gopen[s + i] += e * h[i + 1], e *= open[from];
                        }
                    }
#pragma unroll
                    for (int s = 1; s < last; s++) gopen_buf[(s - 1) * C + c] = gopen[s];
                    __syncthreads();
                    if (c % GROUP == 0) {
#pragma unroll
                        for (int s = 1; s < last; s++) {
                            real_t total = 0;
                            for (int m = 0; m < GROUP; m++) total += gopen_buf[(s - 1) * C + gate * GROUP + m];
                            gopened[gate * 64 + start + s * step] += total;
                        }
                    }
                    __syncthreads();
                }
#pragma unroll
                for (int i = 1; i < 8; i++) my_gw[tap + i] += gk[i];
            }
            turn(in), turn(gy), turn(gin);
            if (c % GROUP == 0) turn(gopened + gate * 64);
        }
#pragma unroll
        for (int sq = 0; sq < 64; sq++) gx[at + sq * C] += gin[sq];
        if (c % GROUP == 0) {
            for (int sq = 0; sq < 64; sq++)
                ggates[(size_t(board) * 64 + sq) * GATES + gate] = gopened[gate * 64 + sq] * slope[gate * 64 + sq];
        }
    }
}

// ---------------------------------------------------------------------------
// Gated MLP (ReLU-GLU) hidden layer kernels
// ---------------------------------------------------------------------------
// Input y has shape (boards, 64, 2*H): channels [0, H) are the linear value branch,
// channels [H, 2*H) are the ReLU gate branch, both normalized by `norm` (2*H channels).
// FiLM modulates the value branch: out = (a * (1 + tanh(film_scale)) + film_add) * relu(b).
template <int H>
__global__ void k_hidden_glu(const compute_t* __restrict__ y, Norm norm, const real_t* __restrict__ film,
                             compute_t* __restrict__ out) {
    const int c = threadIdx.x;
    const size_t y_at = size_t(blockIdx.x) * 64 * (2 * H) + c;
    const size_t o_at = size_t(blockIdx.x) * 64 * H + c;
    y += y_at, out += o_at, film += size_t(blockIdx.x) * 2 * H + c;
    const Channel na(norm, c), nb(norm, H + c);
    const real_t add = film[0], scale = 1 + tanh(film[H]);
#pragma unroll
    for (int sq = 0; sq < 64; sq++) {
        const real_t u = na.y(real(y[sq * (2 * H)]));
        const real_t v = nb.y(real(y[sq * (2 * H) + H]));
        out[sq * H] = compute(relu(u * scale + add) * v);
    }
}

template <int H>
__global__ void k_hidden_glu_back(const compute_t* __restrict__ g, const compute_t* __restrict__ y, Norm norm,
                                  const real_t* __restrict__ film, compute_t* __restrict__ gy, real_t* __restrict__ gfilm,
                                  real_t* __restrict__ part) {
    const int c = threadIdx.x;
    const size_t y_at = size_t(blockIdx.x) * 64 * (2 * H) + c;
    const size_t g_at = size_t(blockIdx.x) * 64 * H + c;
    const size_t row = size_t(blockIdx.x) * 2 * H + c;
    g += g_at, y += y_at, gy += y_at, film += row, gfilm += row;
    const Channel na(norm, c), nb(norm, H + c);
    const real_t add = film[0], turn = tanh(film[H]), scale = 1 + turn;
    real_t gadd = 0, gscale = 0;
    Sums sums_a, sums_b;
#pragma unroll
    for (int sq = 0; sq < 64; sq++) {
        const real_t vu = real(y[sq * (2 * H)]), vv = real(y[sq * (2 * H) + H]);
        const real_t u = na.y(vu), v = nb.y(vv);
        const real_t gout = real(g[sq * H]);
        const real_t pre = u * scale + add;
        const bool on = pre > 0;
        const real_t gpre = on ? gout * v : real_t(0);
        gadd += gpre;
        gscale += gpre * u;
        const compute_t gu = compute(gpre * scale);
        const compute_t gv = compute(on ? gout * pre : real_t(0));
        gy[sq * (2 * H)] = gu;
        gy[sq * (2 * H) + H] = gv;
        sums_a.add(real(gu), real(gu) * na.z(vu));
        sums_b.add(real(gv), real(gv) * nb.z(vv));
    }
    gfilm[0] = gadd;
    gfilm[H] = gscale * (1 - turn * turn);
    constexpr int E = 2 * H;
    part[(blockIdx.x * 2) * E + c] = sums_a.first;
    part[(blockIdx.x * 2 + 1) * E + c] = sums_a.second;
    part[(blockIdx.x * 2) * E + H + c] = sums_b.first;
    part[(blockIdx.x * 2 + 1) * E + H + c] = sums_b.second;
}

// ---------------------------------------------------------------------------
// Parameterized margin-head attention (Q queries) and phase basis (P phases)
// ---------------------------------------------------------------------------
template <int Q>
struct AttentionVar {
    static constexpr int ATTN = Q * HEAD;
    static constexpr int THREADS = ((ATTN + 63) / 64) * 64;
    real_t v[64][HEAD], share[Q][64], total[Q];
    real_t logit[Q][64], unit[64];

    static __device__ __forceinline__ real_t inverse_length(real_t square) { return 1 / sqrt(square + LENGTH_EPSILON); }

    __device__ __forceinline__ void attend(const compute_t* __restrict__ y, Norm norm, const real_t* queries) {
        const int t = threadIdx.x, sq = t % 64;
        const int channel = 2 * HEAD + t % HEAD;
        for (int i = t; i < 64 * HEAD; i += THREADS)
            v[i / HEAD][t % HEAD] = relu(Channel(norm, channel).y(real(y[i / HEAD * HEADS + channel])));
        __syncthreads();
        for (int q = t / 64; q < Q; q += THREADS / 64) {
            real_t dot = 0, vv = 0, qq = 0;
#pragma unroll
            for (int c = 0; c < HEAD; c++) {
                const real_t a = v[sq][c], b = queries[q * HEAD + c];
                dot += a * b, vv += a * a, qq += b * b;
            }
            const real_t one = inverse_length(vv);
            if (q == 0) unit[sq] = one;
            logit[q][sq] = fmin(exp(queries[ATTN + q]), MOST_SCALE) * dot * one * inverse_length(qq);
            share[q][sq] = exp(logit[q][sq]);
        }
        __syncthreads();
        if (t < Q) {
            real_t sum = 0;
            for (int s = 0; s < 64; s++) sum += share[t][s];
            total[t] = sum;
        }
        __syncthreads();
    }
};

template <int Q>
__global__ void k_attend_var(const compute_t* __restrict__ y, Norm norm, const real_t* queries, real_t* features) {
    using A = AttentionVar<Q>;
    __shared__ A a;
    a.attend(y + size_t(blockIdx.x) * 64 * HEADS, norm, queries);
    if (threadIdx.x >= A::ATTN) return;
    const int q = threadIdx.x / HEAD, c = threadIdx.x % HEAD;
    real_t sum = 0;
#pragma unroll
    for (int sq = 0; sq < 64; sq++) sum += a.share[q][sq] * a.v[sq][c];
    features[size_t(blockIdx.x) * (POOLED + A::ATTN) + POOLED + threadIdx.x] = sum / a.total[q];
}

template <int Q>
__global__ void k_attend_back_var(const compute_t* __restrict__ y, Norm norm, const real_t* queries,
                                  const real_t* __restrict__ features, const real_t* __restrict__ g, Norm features_norm,
                                  real_t* __restrict__ gy, real_t* part) {
    using A = AttentionVar<Q>;
    __shared__ A a;
    __shared__ real_t gfeatures[A::ATTN], gdot[Q][64], glogit[Q][64];
    const int t = threadIdx.x, board = blockIdx.x;
    a.attend(y + size_t(board) * 64 * HEADS, norm, queries);
    features += size_t(board) * (POOLED + A::ATTN) + POOLED;
    g += size_t(board) * (POOLED + A::ATTN) + POOLED;
    if (t < A::ATTN) gfeatures[t] = Channel(features_norm, POOLED + t).back(g[t], features[t]);
    __syncthreads();
    for (int q = t / 64, sq = t % 64; q < Q; q += A::THREADS / 64) {
        real_t sum = 0, qq = 0;
#pragma unroll
        for (int c = 0; c < HEAD; c++) {
            sum += gfeatures[q * HEAD + c] * (a.v[sq][c] - features[q * HEAD + c]);
            qq += queries[q * HEAD + c] * queries[q * HEAD + c];
        }
        const real_t gl = a.share[q][sq] / a.total[q] * sum;
        glogit[q][sq] = gl * a.logit[q][sq];
        gdot[q][sq] = gl * fmin(exp(queries[A::ATTN + q]), MOST_SCALE) * a.unit[sq] * A::inverse_length(qq);
    }
    __syncthreads();
    gy += size_t(board) * 64 * HEADS;
    for (int i = t; i < 64 * HEAD; i += A::THREADS) {
        const int sq = i / HEAD, c = i % HEAD;
        const real_t v = a.v[sq][c];
        if (!(v > 0)) continue;
        real_t sum = 0, along = 0;
#pragma unroll
        for (int q = 0; q < Q; q++) {
            sum += a.share[q][sq] / a.total[q] * gfeatures[q * HEAD + c] + gdot[q][sq] * queries[q * HEAD + c];
            along += glogit[q][sq];
        }
        gy[sq * HEADS + 2 * HEAD + c] += sum - along * a.unit[sq] * a.unit[sq] * v;
    }
    if (t >= A::ATTN) return;
    const int q = t / HEAD, c = t % HEAD;
    real_t sum = 0, along = 0, qq = 0;
#pragma unroll
    for (int sq = 0; sq < 64; sq++) sum += gdot[q][sq] * a.v[sq][c], along += glogit[q][sq];
#pragma unroll
    for (int i = 0; i < HEAD; i++) qq += queries[q * HEAD + i] * queries[q * HEAD + i];
    const real_t unit = A::inverse_length(qq);
    part += size_t(board) * Q * (HEAD + 1);
    part[t] = sum - along * unit * unit * queries[t];
    if (c == 0) part[A::ATTN + q] = exp(queries[A::ATTN + q]) < MOST_SCALE ? along : real_t(0);
}

template <int P>
__global__ void k_phases_var(const Othello::Input* inputs, real_t* phases) {
    const Othello::Input x = inputs[blockIdx.x];
    if constexpr (P == 1) {
        phases[blockIdx.x] = 1;
    } else {
        const real_t at = fmin(fmax(real_t(__popcll(x.me | x.opp) - 4) / 50, real_t(0)), real_t(1)) * (P - 1);
        phases[size_t(blockIdx.x) * P + threadIdx.x] = fmax(1 - fabs(at - int(threadIdx.x)), real_t(0));
    }
}

// ---------------------------------------------------------------------------
// Full 64x64 spatial Multi-Head Self-Attention with D4-equivariant pairwise bias
// ---------------------------------------------------------------------------
// Every ordered pair of squares (q, k) on the 8x8 board falls into one of 528 D4
// equivalence classes (orbits) under the 8 dihedral symmetries. Using a learned
// per-head bias over these 528 orbits captures both relative offsets and absolute
// board geometry (corners, X/C-squares, edges, center) while preserving exact D4
// equivariance.
struct PairOrbits {
    static constexpr int COUNT = 528;
    uint16_t id[64][64];
    uint8_t members_q[COUNT][8];
    uint8_t members_k[COUNT][8];
    uint8_t count[COUNT];
    int total;
    int total_pairs;

    constexpr PairOrbits() : id{}, members_q{}, members_k{}, count{}, total(0), total_pairs(0) {
        for (int i = 0; i < 64; i++)
            for (int j = 0; j < 64; j++) id[i][j] = 0xFFFF;
        for (int i = 0; i < 64; i++) {
            for (int j = 0; j < 64; j++) {
                if (id[i][j] != 0xFFFF) continue;
                const uint16_t oid = uint16_t(total++);
                for (int k = 0; k < 8; k++) {
                    const int ti = Othello::turn_action(i, k);
                    const int tj = Othello::turn_action(j, k);
                    if (id[ti][tj] == 0xFFFF) {
                        id[ti][tj] = oid;
                        const uint8_t m = count[oid]++;
                        members_q[oid][m] = uint8_t(ti);
                        members_k[oid][m] = uint8_t(tj);
                        total_pairs++;
                    }
                }
            }
        }
    }
};
constexpr PairOrbits HOST_PAIR_ORBITS;
static_assert(HOST_PAIR_ORBITS.total == PairOrbits::COUNT && HOST_PAIR_ORBITS.total_pairs == 64 * 64);
__device__ constexpr PairOrbits DEV_PAIR_ORBITS;

// Forward 64x64 MHSA: grid = (boards, H_ATTN), block = 64 threads (1 thread per query square).
// qkv: (boards, 64, 3 * C) [Q, K, V concatenated per square]; bias: (H_ATTN, 528); ctx: (boards, 64, C).
template <int C, int H_ATTN>
__global__ void k_mhsa_fwd(const compute_t* __restrict__ qkv, const real_t* __restrict__ bias,
                           compute_t* __restrict__ ctx) {
    static_assert(C % H_ATTN == 0 && H_ATTN >= 1);
    constexpr int D = C / H_ATTN;
    constexpr int TD = D < 16 ? D : 16;
    __shared__ real_t s_buf[64][TD + 1];
    const int board = blockIdx.x, h = blockIdx.y, t = threadIdx.x;
    const real_t alpha = real_t(1) / sqrt(real_t(D));
    const compute_t* qkv_b = qkv + size_t(board) * 64 * 3 * C;
    const real_t* bias_h = bias + size_t(h) * PairOrbits::COUNT;
    real_t s[64];
#pragma unroll
    for (int k = 0; k < 64; k++) s[k] = bias_h[DEV_PAIR_ORBITS.id[t][k]];
    for (int d0 = 0; d0 < D; d0 += TD) {
        const int dn = (d0 + TD <= D) ? TD : (D - d0);
        real_t rq[TD];
        const size_t q_off = (size_t(t) * 3 + 0) * C + h * D + d0;
        const size_t k_off = (size_t(t) * 3 + 1) * C + h * D + d0;
        for (int d = 0; d < dn; d++) {
            rq[d] = real(qkv_b[q_off + d]);
            s_buf[t][d] = real(qkv_b[k_off + d]);
        }
        __syncthreads();
        for (int k = 0; k < 64; k++) {
            real_t dot = 0;
            for (int d = 0; d < dn; d++) dot += rq[d] * s_buf[k][d];
            s[k] += alpha * dot;
        }
        __syncthreads();
    }
    real_t max_s = s[0];
#pragma unroll
    for (int k = 1; k < 64; k++) max_s = s[k] > max_s ? s[k] : max_s;
    real_t sum = 0;
#pragma unroll
    for (int k = 0; k < 64; k++) {
        s[k] = exp(s[k] - max_s);
        sum += s[k];
    }
    const real_t inv_sum = real_t(1) / sum;
#pragma unroll
    for (int k = 0; k < 64; k++) s[k] *= inv_sum;

    compute_t* ctx_t = ctx + (size_t(board) * 64 + t) * C + h * D;
    for (int d0 = 0; d0 < D; d0 += TD) {
        const int dn = (d0 + TD <= D) ? TD : (D - d0);
        const size_t v_off = (size_t(t) * 3 + 2) * C + h * D + d0;
        for (int d = 0; d < dn; d++) s_buf[t][d] = real(qkv_b[v_off + d]);
        __syncthreads();
        for (int d = 0; d < dn; d++) {
            real_t acc = 0;
            for (int k = 0; k < 64; k++) acc += s[k] * s_buf[k][d];
            ctx_t[d0 + d] = compute(acc);
        }
        __syncthreads();
    }
}

// Backward 64x64 MHSA (Flash-style softmax recomputation, zero atomics, deterministic):
// grid = (backs, H_ATTN), block = 64 threads. Each block processes `boards` boards for one head,
// writes gqkv (boards, 64, 3*C), and writes per-block bias partial sums to gbias_part (backs, H_ATTN, 528).
template <int C, int H_ATTN>
__global__ void k_mhsa_bwd(int count, int boards, const compute_t* __restrict__ qkv, const compute_t* __restrict__ gctx,
                           const real_t* __restrict__ bias, compute_t* __restrict__ gqkv,
                           real_t* __restrict__ gbias_part) {
    static_assert(C % H_ATTN == 0 && H_ATTN >= 1);
    constexpr int D = C / H_ATTN;
    constexpr int TD = D < 16 ? D : 16;
    __shared__ real_t s_mat[64][65];
    __shared__ real_t s_buf[64][TD + 1];
    __shared__ real_t s_gbias[PairOrbits::COUNT];
    const int blk = blockIdx.x, h = blockIdx.y, t = threadIdx.x;
    const real_t alpha = real_t(1) / sqrt(real_t(D));
    const real_t* bias_h = bias + size_t(h) * PairOrbits::COUNT;
    for (int o = t; o < PairOrbits::COUNT; o += 64) s_gbias[o] = 0;

    const int from = blk * boards;
    const int to = min(count, from + boards);
    for (int board = from; board < to; board++) {
        const compute_t* qkv_b = qkv + size_t(board) * 64 * 3 * C;
        const compute_t* gctx_b = gctx + size_t(board) * 64 * C;
        compute_t* gqkv_b = gqkv + size_t(board) * 64 * 3 * C;

        // 1. Recompute attention weights P[t, k] into s_mat[t][k]
        real_t s[64];
#pragma unroll
        for (int k = 0; k < 64; k++) s[k] = bias_h[DEV_PAIR_ORBITS.id[t][k]];
        for (int d0 = 0; d0 < D; d0 += TD) {
            const int dn = (d0 + TD <= D) ? TD : (D - d0);
            real_t rq[TD];
            const size_t q_off = (size_t(t) * 3 + 0) * C + h * D + d0;
            const size_t k_off = (size_t(t) * 3 + 1) * C + h * D + d0;
            for (int d = 0; d < dn; d++) {
                rq[d] = real(qkv_b[q_off + d]);
                s_buf[t][d] = real(qkv_b[k_off + d]);
            }
            __syncthreads();
            for (int k = 0; k < 64; k++) {
                real_t dot = 0;
                for (int d = 0; d < dn; d++) dot += rq[d] * s_buf[k][d];
                s[k] += alpha * dot;
            }
            __syncthreads();
        }
        real_t max_s = s[0];
#pragma unroll
        for (int k = 1; k < 64; k++) max_s = s[k] > max_s ? s[k] : max_s;
        real_t sum = 0;
#pragma unroll
        for (int k = 0; k < 64; k++) {
            s[k] = exp(s[k] - max_s);
            sum += s[k];
        }
        const real_t inv_sum = real_t(1) / sum;
#pragma unroll
        for (int k = 0; k < 64; k++) s_mat[t][k] = s[k] * inv_sum;
        __syncthreads();

        // 2. Compute dV[t, d] = sum_q P[q, t] * dO[q, d] and dP[t, k] = sum_d dO[t, d] * V[k, d]
        real_t dp[64] = {};
        for (int d0 = 0; d0 < D; d0 += TD) {
            const int dn = (d0 + TD <= D) ? TD : (D - d0);
            real_t rdo[TD];
            const size_t o_off = size_t(t) * C + h * D + d0;
            for (int d = 0; d < dn; d++) {
                const real_t v = real(gctx_b[o_off + d]);
                rdo[d] = v;
                s_buf[t][d] = v;
            }
            __syncthreads();
            const size_t v_off = (size_t(t) * 3 + 2) * C + h * D + d0;
            for (int d = 0; d < dn; d++) {
                real_t acc = 0;
                for (int q = 0; q < 64; q++) acc += s_mat[q][t] * s_buf[q][d];
                gqkv_b[v_off + d] = compute(acc);
            }
            __syncthreads();
            for (int d = 0; d < dn; d++) s_buf[t][d] = real(qkv_b[v_off + d]);
            __syncthreads();
            for (int k = 0; k < 64; k++) {
                real_t dot = 0;
                for (int d = 0; d < dn; d++) dot += rdo[d] * s_buf[k][d];
                dp[k] += dot;
            }
            __syncthreads();
        }

        // 3. Softmax backward: overwrite s_mat[t][k] with dS[t, k] = P[t, k] * (dP[t, k] - dot_t)
        real_t dot_t = 0;
#pragma unroll
        for (int k = 0; k < 64; k++) dot_t += s_mat[t][k] * dp[k];
#pragma unroll
        for (int k = 0; k < 64; k++) s_mat[t][k] = s_mat[t][k] * (dp[k] - dot_t);
        __syncthreads();

        // 4. Accumulate deterministic D4 pairwise bias gradients (disjoint orbits per thread)
        for (int o = t; o < PairOrbits::COUNT; o += 64) {
            real_t bsum = 0;
            const int n = DEV_PAIR_ORBITS.count[o];
            for (int m = 0; m < n; m++) bsum += s_mat[DEV_PAIR_ORBITS.members_q[o][m]][DEV_PAIR_ORBITS.members_k[o][m]];
            s_gbias[o] += bsum;
        }

        // 5. Compute dQ[t, d] = alpha * sum_k dS[t, k] * K[k, d] and dK[t, d] = alpha * sum_q dS[q, t] * Q[q, d]
        for (int d0 = 0; d0 < D; d0 += TD) {
            const int dn = (d0 + TD <= D) ? TD : (D - d0);
            const size_t q_off = (size_t(t) * 3 + 0) * C + h * D + d0;
            const size_t k_off = (size_t(t) * 3 + 1) * C + h * D + d0;
            for (int d = 0; d < dn; d++) s_buf[t][d] = real(qkv_b[k_off + d]);
            __syncthreads();
            for (int d = 0; d < dn; d++) {
                real_t acc = 0;
                for (int k = 0; k < 64; k++) acc += s_mat[t][k] * s_buf[k][d];
                gqkv_b[q_off + d] = compute(alpha * acc);
            }
            __syncthreads();
            for (int d = 0; d < dn; d++) s_buf[t][d] = real(qkv_b[q_off + d]);
            __syncthreads();
            for (int d = 0; d < dn; d++) {
                real_t acc = 0;
                for (int q = 0; q < 64; q++) acc += s_mat[q][t] * s_buf[q][d];
                gqkv_b[k_off + d] = compute(alpha * acc);
            }
            __syncthreads();
        }
    }

    real_t* out_h = gbias_part + (size_t(blk) * H_ATTN + h) * PairOrbits::COUNT;
    for (int o = t; o < PairOrbits::COUNT; o += 64) out_h[o] = s_gbias[o];
}

// Second half of normalization backward accumulated (+=) into `out` (used for Pre-Norm residual skip).
template <int K>
__global__ void k_back_apply_add(const compute_t* __restrict__ g, const real_t* __restrict__ y, Norm norm,
                                 real_t* __restrict__ out) {
    const int c = threadIdx.x;
    const size_t at = size_t(blockIdx.x) * 64 * K + c;
    g += at, y += at, out += at;
    const Channel n(norm, c);
#pragma unroll
    for (int sq = 0; sq < 64; sq++) out[sq * K] += n.back(real(g[sq * K]), y[sq * K]);
}

// ---------------------------------------------------------------------------
// Architecture Specification (ArchSpec)
// ---------------------------------------------------------------------------
template <int BLOCKS_ = 12,
          int CHANNELS_ = 128,
          int EXPAND_NUM_ = 2,
          int EXPAND_DEN_ = 1,
          int PAT_PHASES_ = 1,
          int PAT_MODE_ = PatMode::BASE,
          bool EXTRA_PLANES_ = false,
          bool GATED_MLP_ = false,
          int QUERIES_ = 4,
          int HEAD_PHASES_ = 6,
          int ATTN_BLOCKS_ = 0,
          int ATTN_HEADS_ = 4>
struct ArchSpec {
    static constexpr int BLOCKS = BLOCKS_;
    static constexpr int C = CHANNELS_;
    static constexpr int CHANNELS = CHANNELS_;
    static constexpr int EXPAND_NUM = EXPAND_NUM_;
    static constexpr int EXPAND_DEN = EXPAND_DEN_;
    static constexpr int PAT_PHASES = PAT_PHASES_;
    static constexpr bool PATTERNED = PAT_PHASES_ > 0;
    static constexpr int PAT_MODE = PAT_MODE_;
    static constexpr bool EXT_PATTERNS = (PAT_MODE_ == PatMode::EXT);
    static constexpr bool EXTRA_PLANES = EXTRA_PLANES_;
    static constexpr bool GATED_MLP = GATED_MLP_;
    static constexpr int QUERIES = QUERIES_;
    static constexpr int HEAD_PHASES = HEAD_PHASES_;
    static constexpr bool ATTENTIVE = QUERIES_ > 0;
    static constexpr int ATTN_BLOCKS = ATTN_BLOCKS_;
    static constexpr int RAY_BLOCKS = BLOCKS_ - ATTN_BLOCKS_;
    static constexpr int ATTN_HEADS = ATTN_HEADS_;

    static_assert(BLOCKS >= 1, "BLOCKS must be >= 1");
    static_assert(ATTN_BLOCKS >= 0 && ATTN_BLOCKS <= BLOCKS, "ATTN_BLOCKS must be in [0, BLOCKS]");
    static_assert(ATTN_BLOCKS == 0 || (ATTN_HEADS >= 1 && C % ATTN_HEADS == 0),
                  "CHANNELS must be divisible by ATTN_HEADS when ATTN_BLOCKS > 0");
    static_assert(C >= MIXED && C % GATES == 0 && C <= 1024, "CHANNELS must be >= 16, divisible by 8, and <= 1024");
    static_assert(EXPAND_NUM >= 1 && EXPAND_DEN >= 1);
    static_assert((C * EXPAND_NUM) % EXPAND_DEN == 0, "CHANNELS * EXPAND_NUM must be divisible by EXPAND_DEN");
    static_assert(PAT_PHASES >= 0);
    static_assert(PAT_MODE >= PatMode::BASE && PAT_MODE <= PatMode::SUPER, "invalid PAT_MODE");
    static_assert(QUERIES >= 0 && (!ATTENTIVE || HEAD_PHASES >= 1));

    static constexpr int H = (C * EXPAND_NUM) / EXPAND_DEN;  // hidden channels projected back to C
    static constexpr int E = GATED_MLP ? 2 * H : H;          // expand output channels (value+gate if GLU)
    static constexpr int IN_PLANES = STEM_PLANES<EXTRA_PLANES>;
    static constexpr int STEM_WEIGHTS = IN_PLANES * 9;
    static constexpr int STEM_TOTAL = STEM_EXT_COUNT<EXTRA_PLANES>;
    static constexpr int ATTN_FEATURES = ATTENTIVE ? QUERIES * HEAD : 0;
    static constexpr int FEATURES = POOLED + ATTN_FEATURES;
    static constexpr int ATTENDED_PARAMS = ATTENTIVE ? QUERIES * (HEAD + 1) : 0;

    static_assert(E <= 1024, "expand channels (2*H for GLU, H otherwise) must fit in one CUDA thread block (<= 1024)");
    static_assert(FEATURES <= 1024, "margin features must fit in one CUDA thread block (<= 1024)");

    using PatternsT = PhasePatterns<(PAT_PHASES > 0 ? PAT_PHASES : 1), PAT_MODE>;

    struct Norms {
        static constexpr int RAY_STRIDE = C + GATES + C + E;
        static constexpr int ATTN_STRIDE = C + C + C + E;
        static constexpr int added(int i) {
            return i <= RAY_BLOCKS ? i * RAY_STRIDE : RAY_BLOCKS * RAY_STRIDE + (i - RAY_BLOCKS) * ATTN_STRIDE;
        }
        static constexpr int gates(int i) { return added(i) + C; }
        static constexpr int attn_pre(int a) { return added(RAY_BLOCKS + a) + C; }
        static constexpr int filter(int i) {
            return i < RAY_BLOCKS ? added(i) + C + GATES : added(i) + C + C;
        }
        static constexpr int expand(int i) { return filter(i) + C; }
        static constexpr int last = added(BLOCKS) + C;
        static constexpr int heads = last + C;
        static constexpr int features = heads + HEADS;
        static constexpr int patterns = features + FEATURES;
        static constexpr int grid = patterns + C;
        static constexpr int size = patterns + (PATTERNED ? C + WIDE : 0);
    };

    struct Weights {
        // Multiplied as compute_t
        static constexpr int ray_block_size = GATES * C + E * C + C * H;
        static constexpr int attn_block_size = 3 * C * C + C * C + E * C + C * H;
        static constexpr int block_cast_base(int i) {
            return i <= RAY_BLOCKS ? i * ray_block_size
                                   : RAY_BLOCKS * ray_block_size + (i - RAY_BLOCKS) * attn_block_size;
        }
        static constexpr int gates(int i) { return block_cast_base(i); }
        static constexpr int attn_qkv(int a) { return block_cast_base(RAY_BLOCKS + a); }
        static constexpr int attn_out(int a) { return attn_qkv(a) + 3 * C * C; }
        static constexpr int expand(int i) {
            return i < RAY_BLOCKS ? block_cast_base(i) + GATES * C : block_cast_base(i) + 4 * C * C;
        }
        static constexpr int project(int i) { return expand(i) + E * C; }
        static constexpr int heads = block_cast_base(BLOCKS);
        static constexpr int patterns = heads + HEADS * C;
        static constexpr int cast = patterns + (PATTERNED ? C * WIDE : 0);
        // Kept in real_t
        static constexpr int ray_real_size = C * TAPS + 2 * H * 2 * MIXED;
        static constexpr int attn_real_size = ATTN_HEADS * PairOrbits::COUNT + 2 * H * 2 * MIXED;
        static constexpr int block_real_base(int i) {
            return cast + (i <= RAY_BLOCKS ? i * ray_real_size
                                           : RAY_BLOCKS * ray_real_size + (i - RAY_BLOCKS) * attn_real_size);
        }
        static constexpr int filter(int i) { return block_real_base(i); }
        static constexpr int attn_bias(int a) { return block_real_base(RAY_BLOCKS + a); }
        static constexpr int film(int i) {
            return i < RAY_BLOCKS ? block_real_base(i) + C * TAPS
                                  : block_real_base(i) + ATTN_HEADS * PairOrbits::COUNT;
        }
        static constexpr int stem = block_real_base(BLOCKS);
        static constexpr int parity = stem + C * STEM_WEIGHTS;
        static constexpr int orbits = parity + C;
        static constexpr int pool_linear = orbits + ORBITS * C;
        static constexpr int square = pool_linear + HEAD * POOLED;
        static constexpr int pass_b = square + HEAD;
        static constexpr int pass_w = pass_b + 1;
        static constexpr int hidden_w = pass_w + POOLED;
        static constexpr int hidden_b = hidden_w + HIDDEN * FEATURES;
        static constexpr int margin_w = hidden_b + HIDDEN;
        static constexpr int margin_b = margin_w + MARGINS * HIDDEN;
        static constexpr int queries = margin_b + MARGINS;
        static constexpr int phase = queries + ATTENDED_PARAMS;
        static constexpr int matrices = phase + (ATTENTIVE ? 2 * HIDDEN * HEAD_PHASES : 0);
        static constexpr int tables = matrices + (PATTERNED ? PatternsT::MATRICES_SIZE : 0);
        static constexpr int scales = tables + (PATTERNED ? PatternsT::TABLES_SIZE : 0);
        static constexpr int offsets = scales + Norms::size;
        static constexpr int size = offsets + Norms::size;
    };

    static std::vector<Param> params() {
        using W = Weights;
        using N = Norms;
        std::vector<Param> all;
        auto linear = [&](const std::string& name, int offset, std::vector<int> shape, int inputs,
                          Decay decay = Decay::WEIGHT) {
            all.push_back({name, offset, shape, 1 / sqrtf(inputs), 0, decay});
        };
        auto constant = [&](const std::string& name, int offset, std::vector<int> shape, float value = 0,
                            Decay decay = Decay::NONE, bool frozen = false) {
            all.push_back({name, offset, shape, 0, value, decay, frozen});
        };
        auto block = [](int i) { return "b" + std::to_string(i); };
        for (int i = 0; i < BLOCKS; i++) {
            if (i < RAY_BLOCKS) {
                linear(block(i) + ".gates.w", W::gates(i), {GATES, C}, C);
            } else {
                const int a = i - RAY_BLOCKS;
                linear(block(i) + ".attn.qkv.w", W::attn_qkv(a), {3 * C, C}, C);
                linear(block(i) + ".attn.out.w", W::attn_out(a), {C, C}, C);
            }
            linear(block(i) + ".expand.w", W::expand(i), {E, C}, C);
            linear(block(i) + ".project.w", W::project(i), {C, H}, H);
        }
        const char* heads[] = {"policy", "pool", "value"};
        for (int h = 0; h < 3; h++) linear(heads[h] + std::string(".w"), W::heads + h * HEAD * C, {HEAD, C}, C);
        if constexpr (PATTERNED) linear("patterns.w", W::patterns, {C, WIDE}, WIDE);
        for (int i = 0; i < BLOCKS; i++) {
            if (i < RAY_BLOCKS) {
                linear(block(i) + ".rays.w", W::filter(i), {C, TAPS}, TAPS);
            } else {
                const int a = i - RAY_BLOCKS;
                constant(block(i) + ".attn.bias", W::attn_bias(a), {ATTN_HEADS, PairOrbits::COUNT}, 0, Decay::NONE);
            }
            linear(block(i) + ".pool_add.w", W::film(i), {H, 2 * MIXED}, 2 * MIXED, Decay::HEAD);
            constant(block(i) + ".pool_scale.w", W::film(i) + H * 2 * MIXED, {H, 2 * MIXED}, 0, Decay::HEAD);
        }
        linear("stem.w", W::stem, {C, IN_PLANES, 3, 3}, STEM_WEIGHTS);
        constant("parity", W::parity, {C});
        constant("orbits", W::orbits, {ORBITS, C});
        linear("pool_linear.w", W::pool_linear, {HEAD, POOLED}, POOLED, Decay::HEAD);
        linear("square.w", W::square, {1, HEAD}, HEAD, Decay::HEAD);
        linear("pass.b", W::pass_b, {1}, POOLED, Decay::NONE);
        linear("pass.w", W::pass_w, {1, POOLED}, POOLED, Decay::HEAD);
        linear("hidden.w", W::hidden_w, {HIDDEN, FEATURES}, FEATURES, Decay::HEAD);
        linear("hidden.b", W::hidden_b, {HIDDEN}, FEATURES, Decay::NONE);
        linear("margin.w", W::margin_w, {MARGINS, HIDDEN}, HIDDEN, Decay::HEAD);
        linear("margin.b", W::margin_b, {MARGINS}, HIDDEN, Decay::NONE);
        if constexpr (ATTENTIVE) {
            all.push_back({"queries", W::queries, {QUERIES, HEAD}, sqrtf(3), 0, Decay::NONE});
            constant("query_scales", W::queries + QUERIES * HEAD, {QUERIES}, logf(4));
            constant("phase_add.w", W::phase, {HIDDEN, HEAD_PHASES}, 0, Decay::HEAD);
            constant("phase_scale.w", W::phase + HIDDEN * HEAD_PHASES, {HIDDEN, HEAD_PHASES}, 0, Decay::HEAD);
        }
        if constexpr (PATTERNED) {
            const auto& p = host_patterns<PAT_MODE>();
            for (int f = 0; f < PatternsT::FAMILIES; f++)
                linear(std::string("patterns.") + PatternsT::Set::NAMES[f] + ".w",
                       W::matrices + p.slots[f] * WIDE * WIDE, {PatternsT::Set::SIZES[f] * WIDE, WIDE}, WIDE);
            for (int f = 0; f < PatternsT::FAMILIES; f++) {
                const int ways = p.rows[f + 1] - p.rows[f];
                std::vector<int> shape = PAT_PHASES == 1 ? std::vector<int>{ways, WIDE}
                                                         : std::vector<int>{PAT_PHASES, ways, WIDE};
                all.push_back({std::string("patterns.") + PatternsT::Set::NAMES[f] + ".table",
                               W::tables + p.rows[f] * PAT_PHASES * WIDE, shape, 0.087f, 0, Decay::HEAD});
            }
        }
        for (const bool offsets : {false, true}) {
            auto norm = [&](const std::string& name, int at, int channels, float start, bool frozen = false) {
                constant(name + (offsets ? ".b" : ".a"), (offsets ? W::offsets : W::scales) + at, {channels}, start,
                         Decay::NONE, offsets && frozen);
                if (!offsets) all.back().statistics = at;
            };
            const float one = offsets ? 0 : 1;
            norm("stem", N::added(0), C, one);
            for (int i = 0; i < BLOCKS; i++) {
                if (i < RAY_BLOCKS) {
                    norm(block(i) + ".gates", N::gates(i), GATES, offsets ? 2 : 1);
                    if constexpr (C > MIXED) norm(block(i) + ".rays", N::filter(i), C - MIXED, one, true);
                    norm(block(i) + ".rays.pooled", N::filter(i) + C - MIXED, MIXED, one);
                } else {
                    const int a = i - RAY_BLOCKS;
                    norm(block(i) + ".attn.pre", N::attn_pre(a), C, one);
                    if constexpr (C > MIXED) norm(block(i) + ".attn", N::filter(i), C - MIXED, one, true);
                    norm(block(i) + ".attn.pooled", N::filter(i) + C - MIXED, MIXED, one);
                }
                norm(block(i) + ".expand", N::expand(i), E, one);
                norm(block(i) + ".project", N::added(i + 1), C, 0, i == BLOCKS - 1);
            }
            norm("final", N::last, C, one);
            for (int h = 0; h < 3; h++) norm(heads[h], N::heads + h * HEAD, HEAD, one);
            norm("features", N::features, FEATURES, one);
            if constexpr (PATTERNED) norm("patterns", N::patterns, C, 0), norm("patterns.grid", N::grid, WIDE, one, true);
        }
        return all;
    }
};

// ---------------------------------------------------------------------------
// Architecture summary: parameter breakdown and approximate MACs / board
// ---------------------------------------------------------------------------
struct VariantSummary {
    int blocks, ray_blocks, attn_blocks, attn_heads;
    int channels, hidden_h, expand_out;
    int pat_phases, pat_families, queries, head_phases;
    bool ext_patterns, extra_planes, gated_mlp;
    int64_t trunk_params, pattern_params, head_params, norm_params, total_params;
    int statistics;
    int64_t stem_macs, block_macs, head_macs, total_macs;
};

template <class S>
constexpr VariantSummary variant_summary() {
    using W = typename S::Weights;
    using N = typename S::Norms;
    const int64_t trunk_p = int64_t(S::RAY_BLOCKS) * (W::ray_block_size + W::ray_real_size) +
                            int64_t(S::ATTN_BLOCKS) * (W::attn_block_size + W::attn_real_size) +
                            S::C * S::STEM_WEIGHTS + S::C + ORBITS * S::C;
    const int64_t pat_p = S::PATTERNED ? (int64_t(S::C) * WIDE + S::PatternsT::MATRICES_SIZE + S::PatternsT::TABLES_SIZE)
                                       : 0;
    const int64_t head_p = int64_t(HEADS) * S::C + HEAD * POOLED + HEAD + 1 + POOLED + HIDDEN * S::FEATURES + HIDDEN +
                           MARGINS * HIDDEN + MARGINS +
                           (S::ATTENTIVE ? (S::ATTENDED_PARAMS + 2 * HIDDEN * S::HEAD_PHASES) : 0);
    const int64_t norm_p = 2 * int64_t(N::size);
    const int64_t total_p = W::size;

    // Exact ray-scan taps summed across all 64 squares: 64 center + 4*224 ortho + 4*168 diag = 1632 taps/board,
    // ~2 MACs per non-center tap (k*in + g*h) -> 64 + 2*(1632 - 64) = 3200 MACs per channel per block.
    constexpr int64_t RAY_MACS_PER_CHANNEL = 3200;
    const int64_t stem_m = 64LL * S::C * S::STEM_WEIGHTS + (S::PATTERNED ? 64LL * S::C * WIDE : 0);
    const int64_t ffn_m = 64LL * S::E * S::C + 2LL * S::H * 2 * MIXED + 64LL * S::C * S::H;
    const int64_t one_ray_m = 64LL * GATES * S::C + RAY_MACS_PER_CHANNEL * S::C + ffn_m;
    // Full 64x64 MHSA: QKV (64*3C*C) + QK^T (64*64*C) + AV (64*64*C) + Out (64*C*C)
    const int64_t one_attn_m = 64LL * 4 * S::C * S::C + 2LL * 64 * 64 * S::C + ffn_m;
    const int64_t blocks_m = int64_t(S::RAY_BLOCKS) * one_ray_m + int64_t(S::ATTN_BLOCKS) * one_attn_m;
    const int64_t head_m = 64LL * HEADS * S::C + HEAD * POOLED + 64LL * HEAD + POOLED + int64_t(HIDDEN) * S::FEATURES +
                           (S::ATTENTIVE ? (64LL * S::QUERIES * HEAD + 2LL * HIDDEN * S::HEAD_PHASES) : 0) +
                           int64_t(MARGINS) * HIDDEN;
    const int pat_f = S::PATTERNED ? S::PatternsT::FAMILIES : 0;
    return VariantSummary{
        S::BLOCKS, S::RAY_BLOCKS, S::ATTN_BLOCKS, S::ATTN_HEADS, S::C, S::H, S::E, S::PAT_PHASES, pat_f, S::QUERIES,
        S::HEAD_PHASES, S::EXT_PATTERNS, S::EXTRA_PLANES, S::GATED_MLP, trunk_p, pat_p, head_p, norm_p, total_p,
        N::size, stem_m, blocks_m, head_m, stem_m + blocks_m + head_m,
    };
}

template <class S>
void print_variant_summary(const char* label = nullptr) {
    const VariantSummary s = variant_summary<S>();
    char mix_tag[32] = "";
    if (s.attn_blocks > 0) snprintf(mix_tag, sizeof mix_tag, " (%dr+%da h=%d)", s.ray_blocks, s.attn_blocks, s.attn_heads);
    char pat_tag[32];
    if (s.pat_phases == 0) snprintf(pat_tag, sizeof pat_tag, "0p");
    else snprintf(pat_tag, sizeof pat_tag, "%dp/%df", s.pat_phases, s.pat_families);
    printf("%s%s%dx%d%s expand=%d/%d (H=%d%s) pat=%s planes=%d head=Q%d/P%d | params=%.2fM (trunk=%.2fM pat=%.2fM "
           "head=%.2fM) | MACs=%.2fM/board (stem=%.2fM trunk=%.2fM head=%.2fM)\n",
           label ? label : "", label ? ": " : "", s.blocks, s.channels, mix_tag, S::EXPAND_NUM, S::EXPAND_DEN,
           s.hidden_h, s.gated_mlp ? " ReLU-GLU" : "", pat_tag, S::IN_PLANES, s.queries, s.head_phases,
           s.total_params / 1e6, s.trunk_params / 1e6, s.pattern_params / 1e6, s.head_params / 1e6,
           s.total_macs / 1e6, s.stem_macs / 1e6, s.block_macs / 1e6, s.head_macs / 1e6);
}

}  // namespace othello

// ---------------------------------------------------------------------------
// VariantRayNetwork<S>: NetworkLike<VariantRayNetwork<S>, Othello>
// ---------------------------------------------------------------------------
template <class S>  // othello::ArchSpec<...>
class VariantRayNetwork : othello::Layers {
    using W = typename S::Weights;
    using N = typename S::Norms;
    using Pat = typename S::PatternsT;
    static constexpr int BLOCKS = S::BLOCKS, RAY_BLOCKS = S::RAY_BLOCKS, ATTN_BLOCKS = S::ATTN_BLOCKS;
    static constexpr int ATTN_HEADS = S::ATTN_HEADS;
    static constexpr int RAY_SLOTS = RAY_BLOCKS > 0 ? RAY_BLOCKS : 1;
    static constexpr int ATTN_SLOTS = ATTN_BLOCKS > 0 ? ATTN_BLOCKS : 1;
    static constexpr int C = S::C, H = S::H, E = S::E;
    static constexpr int GATES = othello::GATES, MIXED = othello::MIXED, HIDDEN = othello::HIDDEN;
    static constexpr int HEAD = othello::HEAD, HEADS = othello::HEADS, POOLED = othello::POOLED;
    static constexpr int MARGINS = othello::MARGINS, ACTIONS = Othello::ACTIONS, PASS = Othello::PASS;
    static constexpr int FEATURES = S::FEATURES, HEAD_PHASES = S::HEAD_PHASES;
    static constexpr int QUERIES = S::QUERIES, ATTENDED = S::ATTENDED_PARAMS;
    static constexpr int WIDEST = std::max({E, HEADS, FEATURES, C});

    static size_t reduce_scratch_size(int batch) {
        const size_t backs = blocks_of(batch, back_boards);
        const size_t pat_blocks = blocks_of(batch, othello::PATTERN_BOARDS);
        return std::max<size_t>({
            size_t(batch / 64 + 2) * 2 * WIDEST,
            size_t(backs / 64 + 2) * C * std::max(othello::TAPS, S::STEM_TOTAL),
            ATTN_BLOCKS > 0 ? size_t(backs / 64 + 2) * ATTN_HEADS * othello::PairOrbits::COUNT : size_t(0),
            S::PATTERNED ? size_t(pat_blocks / 64 + 2) * Pat::SLOTS * othello::WIDE * othello::WIDE : size_t(0),
            size_t(batch / 64 + 2) * std::max(HEAD + 1, ATTENDED),
        });
    }

  public:
    using Spec = S;
    static constexpr int STATISTICS = N::size;
    static constexpr int AUX_CHANNELS = C;
    static constexpr int AUX_POOLED = 2 * POOLED;
    const real_t* aux_spatial_features() const { return trunk[BLOCKS]; }
    const real_t* aux_pooled_features() const { return pooled; }
    void set_aux_grads(const real_t* g_spatial, const real_t* g_pooled) {
        aux_gspatial_ = g_spatial;
        aux_gpooled_ = g_pooled;
    }
    static inline int tile = 512;
    static inline int back_boards = 4;
    static std::vector<Size> sizes() {
        return {{"tile", &tile, {128, 256, 384, 512, 768, 1024, 2048}}, {"back_boards", &back_boards, {2, 4, 8, 16}}};
    }
    static std::vector<Param> params() { return S::params(); }
    static othello::VariantSummary summary() { return othello::variant_summary<S>(); }
    static void print_variant_summary(const char* label = nullptr) { othello::print_variant_summary<S>(label); }

    VariantRayNetwork(int batch, Mode mode) : Layers(reduce_scratch_size(batch)) {
        const bool train = mode == Mode::TRAIN;
        if (!train) batch = std::min(batch, tile);
        const size_t boards = batch, squares = boards * 64, tiled = std::min(batch, tile) * size_t(64);
        const size_t backs = blocks_of(batch, back_boards);
        auto keep = [&]<class T>(T*& map, T* last, size_t size) { map = train || !last ? device<T>(size) : last; };
        for (int i = 0; i <= BLOCKS; i++) {
            keep(trunk[i], i ? trunk[i - 1] : nullptr, squares * C);
            keep(added[i], i ? added[i - 1] : nullptr, squares * C);
        }
        for (int i = 0; i < RAY_BLOCKS; i++) {
            keep(gates[i], i ? gates[i - 1] : nullptr, squares * GATES);
        }
        for (int a = 0; a < ATTN_BLOCKS; a++) {
            keep(attn_qkv[a], a ? attn_qkv[a - 1] : nullptr, squares * 3 * C);
            keep(attn_ctx[a], a ? attn_ctx[a - 1] : nullptr, squares * C);
        }
        for (int i = 0; i < BLOCKS; i++) {
            keep(filtered[i], i ? filtered[i - 1] : nullptr, squares * C);
            keep(expanded[i], i ? expanded[i - 1] : nullptr, squares * E);
            keep(mixed[i], i ? mixed[i - 1] : nullptr, boards * 2 * MIXED);
            keep(mixed_ties[i], i ? mixed_ties[i - 1] : nullptr, boards * MIXED);
            keep(film[i], i ? film[i - 1] : nullptr, boards * 2 * H);
        }
        cast = device<compute_t>(W::cast);
        heads = device<compute_t>(squares * HEADS);
        tile_a = device<compute_t>(tiled * WIDEST), tile_b = device<compute_t>(tiled * WIDEST);
        for (auto* a : {&norm.mean, &norm.rsq, &norm.scale, &norm.offset, &norm.gmean, &norm.gzmean})
            *a = device<real_t>(N::size);
        pooled = device<real_t>(boards * 2 * POOLED), ties = device<uint8_t>(boards * 2 * HEAD);
        features = device<real_t>(boards * FEATURES), inputs_of_hidden = device<real_t>(boards * FEATURES);
        bias = device<real_t>(boards * HEAD), hidden = device<real_t>(boards * HIDDEN);
        part = device<real_t>(boards * 2 * WIDEST), sums = device<real_t>(2 * WIDEST);
        if constexpr (S::PATTERNED) {
            grid = device<compute_t>(squares * othello::WIDE), placed = device<compute_t>(squares * C);
            if (!train) fused = device<real_t>(Pat::FUSED_SIZE);
        }
        if constexpr (S::ATTENTIVE) {
            unphased = device<real_t>(boards * HIDDEN);
            phases = device<real_t>(boards * HEAD_PHASES), phased = device<real_t>(boards * 2 * HIDDEN);
        }
        if (!train) return;
        size_t tap_size = std::max<size_t>({
            boards * (HEAD + 1),
            backs * C * std::max(othello::TAPS, S::STEM_TOTAL),
            ATTN_BLOCKS > 0 ? backs * ATTN_HEADS * othello::PairOrbits::COUNT : size_t(0),
        });
        if constexpr (S::PATTERNED) {
            using namespace othello;
            ggrid = device<real_t>(squares * WIDE);
            gtable = device<unsigned long long>(Pat::TABLES_SIZE);
            tap_size = std::max(tap_size, size_t(blocks_of(batch, PATTERN_BOARDS)) * Pat::SLOTS * WIDE * WIDE);
        }
        gtrunk = device<real_t>(squares * C), gheads = device<real_t>(squares * HEADS);
        if constexpr (RAY_BLOCKS > 0) ggates = device<real_t>(squares * GATES);
        if constexpr (ATTN_BLOCKS > 0) gqkv = device<compute_t>(squares * 3 * C);
        gc = device<compute_t>(squares * C), gh = device<compute_t>(squares * E);
        gpooled = device<real_t>(boards * 2 * POOLED), gfeatures = device<real_t>(boards * FEATURES);
        gfilm = device<real_t>(boards * 2 * H), gmixed = device<real_t>(boards * 2 * MIXED);
        gbias = device<real_t>(boards * HEAD), ghidden = device<real_t>(boards * HIDDEN);
        tap_part = device<real_t>(tap_size);
        if constexpr (S::ATTENTIVE)
            gphased = device<real_t>(boards * 2 * HIDDEN), attended_part = device<real_t>(boards * ATTENDED);
    }

    void prepare(const real_t* weights) {
        using namespace othello;
        LAUNCH(blocks_of(W::cast, 256), 256, k_cast, weights, cast, W::cast);
        if constexpr (S::PATTERNED) {
            if (!fused) fused = device<real_t>(Pat::FUSED_SIZE);
            const auto& P = host_patterns<S::PAT_MODE>();
            for (int f = 0; f < Pat::FAMILIES; f++) {
                const int s0 = P.slots[f], sz = Pat::Set::SIZES[f];
                const int ways = P.rows[f + 1] - P.rows[f];
                product(TR, NO, sz * WIDE, S::PAT_PHASES * ways, WIDE, weights + W::matrices + s0 * WIDE * WIDE, WIDE,
                        weights + W::tables + P.rows[f] * S::PAT_PHASES * WIDE, WIDE,
                        fused + size_t(P.fused[f]) * S::PAT_PHASES * WIDE, sz * WIDE);
            }
        }
    }

    void forward(Mode mode, const real_t* weights, Statistics s, const Othello::Input* inputs, int count,
                 real_t* const* outputs) {
        using namespace othello;
        const bool train = mode == Mode::TRAIN;
        if (!train && count > boards_a_tile) {
            const int part = blocks_of(count, blocks_of(count, boards_a_tile));
            return othello::tiles(count, [&](const Tile& t) {
                real_t* const to[] = {outputs[0] + size_t(t.board) * ACTIONS, outputs[1] + size_t(t.board) * MARGINS};
                forward(mode, weights, s, inputs + t.board, t.boards, to);
            }, part);
        }
        auto normalize = [&](const real_t* sums, int at, int channels, int rows, real_t epsilon = 1e-5) {
            LAUNCH(blocks_of(channels, 256), 256, k_norm, sums, channels, rows, Statistics{s.mean + at, s.var + at},
                   weights + W::scales + at, weights + W::offsets + at, epsilon, norm.at(at));
        };
        auto ready = [&](int at, int channels) {
            if (!train) return;
            reduce(part, count, 2 * channels, sums);
            normalize(sums, at, channels, count * 64);
        };
        auto mean = [&](int at) { return s.mean + at; };
        if (train) {
            LAUNCH(blocks_of(W::cast, 256), 256, k_cast, weights, cast, W::cast);
        } else {
            normalize(nullptr, 0, N::size, 0);
            normalize(nullptr, N::features, FEATURES, 0, 1e-3);
        }

        if constexpr (S::EXTRA_PLANES) {
            LAUNCH(count, C, (k_stem_ext<C, true>), inputs, weights + W::stem, mean(N::added(0)), added[0], part);
        } else {
            LAUNCH(count, C, k_stem<C>, inputs, weights + W::stem, mean(N::added(0)), added[0], part);
        }
        ready(N::added(0), C);

        if constexpr (S::PATTERNED) {
            if (train)
                LAUNCH(count, 256, (k_patterns_ext_train<Pat::PHASES, S::PAT_MODE>), inputs, weights + W::tables,
                       weights + W::matrices, grid);
            else
                LAUNCH(count, 256, (k_patterns_ext<Pat::PHASES, S::PAT_MODE>), inputs, fused, grid);
            if (train) LAUNCH(count, WIDE, k_sums<WIDE>, grid, mean(N::grid), part);
            ready(N::grid, WIDE);
            tiles(count, [&](const Tile& t) {
                compute_t* y = placed + t.at * C;
                LAUNCH(t.boards, WIDE, (k_apply<WIDE, false>), grid + t.at * WIDE, norm.at(N::grid), tile_a);
                product(TR, NO, C, t.rows, WIDE, cast + W::patterns, WIDE, tile_a, WIDE, y, C);
                if (train) LAUNCH(t.boards, C, k_sums<C>, y, mean(N::patterns), part + t.board * 2 * C);
            });
            ready(N::patterns, C);
        }

        auto run_ffn_fwd = [&](int i) {
            const int n1 = N::filter(i), n2 = N::expand(i), n3 = N::added(i + 1);
            tiles(count, [&](const Tile& t) {
                compute_t *y = expanded[i] + t.at * E, *x = filtered[i] + t.at * C, *mixed_x = train ? tile_a : x;
                LAUNCH(t.boards, C, k_mix<C>, x, norm.at(n1), mixed_x,
                       mixed[i] + t.board * 2 * MIXED, mixed_ties[i] + t.board * MIXED);
                product(TR, NO, E, t.rows, C, cast + W::expand(i), C, mixed_x, C, y, E);
                if (train) LAUNCH(t.boards, E, k_sums<E>, y, mean(n2), part + t.board * 2 * E);
            });
            product(TR, NO, 2 * H, count, 2 * MIXED, weights + W::film(i), 2 * MIXED, mixed[i], 2 * MIXED, film[i],
                    2 * H);
            ready(n2, E);
            tiles(count, [&](const Tile& t) {
                compute_t *y = added[i + 1] + t.at * C, *x = expanded[i] + t.at * E;
                if constexpr (S::GATED_MLP) {
                    LAUNCH(t.boards, H, k_hidden_glu<H>, x, norm.at(n2), film[i] + t.board * 2 * H, tile_b);
                    product(TR, NO, C, t.rows, H, cast + W::project(i), H, tile_b, H, y, C);
                } else {
                    compute_t* hidden_x = train ? tile_b : x;
                    LAUNCH(t.boards, H, k_hidden<H>, x, norm.at(n2), film[i] + t.board * 2 * H, hidden_x);
                    product(TR, NO, C, t.rows, H, cast + W::project(i), H, hidden_x, H, y, C);
                }
                if (train) LAUNCH(t.boards, C, k_sums<C>, y, mean(n3), part + t.board * 2 * C);
            });
            ready(n3, C);
        };

        if constexpr (RAY_BLOCKS > 0) {
            for (int i = 0; i < RAY_BLOCKS; i++) {
                const real_t* before = i ? trunk_before(i) : nullptr;
                const int n0 = N::added(i), ng = N::gates(i), n1 = N::filter(i);
                tiles(count, [&](const Tile& t) {
                    const compute_t* y = added[i] + t.at * C;
                    real_t* x = trunk[i] + t.at * C;
                    if (i == 0) LAUNCH(t.boards, C, k_start<C>, inputs + t.board, y, norm.at(n0), weights + W::parity,
                                       weights + W::orbits, S::PATTERNED ? placed + t.at * C : nullptr,
                                       norm.at(N::patterns), x, tile_a);
                    else LAUNCH(t.boards, C, k_trunk<C>, before ? before + t.at * C : nullptr, y, norm.at(n0), x,
                                tile_a, nullptr, nullptr);
                    product(TR, NO, GATES, t.rows, C, cast + W::gates(i), C, tile_a, C, gates[i] + t.at * GATES, GATES);
                    if (train) LAUNCH(t.boards, GATES, k_sums<GATES>, gates[i] + t.at * GATES, mean(ng),
                                      part + t.board * 2 * GATES);
                });
                ready(ng, GATES);
                LAUNCH(count, C, k_scan<C>, trunk[i], gates[i], norm.at(ng), weights + W::filter(i), mean(n1),
                       filtered[i], part);
                ready(n1, C);
                run_ffn_fwd(i);
            }
        }

        if constexpr (ATTN_BLOCKS > 0) {
            for (int a = 0; a < ATTN_BLOCKS; a++) {
                const int i = RAY_BLOCKS + a;
                const int n0 = N::added(i), np = N::attn_pre(a), n1 = N::filter(i);
                if (i == 0) {
                    tiles(count, [&](const Tile& t) {
                        LAUNCH(t.boards, C, k_start<C>, inputs + t.board, added[0] + t.at * C, norm.at(n0),
                               weights + W::parity, weights + W::orbits, S::PATTERNED ? placed + t.at * C : nullptr,
                               norm.at(N::patterns), trunk[0] + t.at * C, tile_a);
                    });
                    if (train) LAUNCH(count, C, (k_sums<C, real_t>), trunk[0], mean(np), part);
                } else {
                    LAUNCH(count, C, k_trunk<C>, trunk_before(i), added[i], norm.at(n0), trunk[i], nullptr,
                           train ? mean(np) : nullptr, train ? part : nullptr);
                }
                ready(np, C);
                tiles(count, [&](const Tile& t) {
                    LAUNCH(t.boards, C, (k_apply<C, false, real_t>), trunk[i] + t.at * C, norm.at(np), tile_a);
                    product(TR, NO, 3 * C, t.rows, C, cast + W::attn_qkv(a), C, tile_a, C,
                            attn_qkv[a] + t.at * 3 * C, 3 * C);
                });
                const dim3 mhsa_grid(count, ATTN_HEADS);
                LAUNCH(mhsa_grid, 64, (k_mhsa_fwd<C, ATTN_HEADS>), attn_qkv[a], weights + W::attn_bias(a), attn_ctx[a]);
                tiles(count, [&](const Tile& t) {
                    compute_t* y = filtered[i] + t.at * C;
                    product(TR, NO, C, t.rows, C, cast + W::attn_out(a), C, attn_ctx[a] + t.at * C, C, y, C);
                    if (train) LAUNCH(t.boards, C, k_sums<C>, y, mean(n1), part + t.board * 2 * C);
                });
                ready(n1, C);
                run_ffn_fwd(i);
            }
        }

        LAUNCH(count, C, k_trunk<C>, trunk_before(BLOCKS), added[BLOCKS], norm.at(N::added(BLOCKS)), trunk[BLOCKS],
               nullptr, mean(N::last), part);
        ready(N::last, C);
        tiles(count, [&](const Tile& t) {
            LAUNCH(t.boards, C, (k_apply<C, true, real_t>), trunk[BLOCKS] + t.at * C, norm.at(N::last), tile_a);
            product(TR, NO, HEADS, t.rows, C, cast + W::heads, C, tile_a, C, heads + t.at * HEADS, HEADS);
            if (train) LAUNCH(t.boards, HEADS, k_sums<HEADS>, heads + t.at * HEADS, mean(N::heads),
                              part + t.board * 2 * HEADS);
        });
        ready(N::heads, HEADS);

        const Norm n = norm.at(N::heads);
        LAUNCH(count, 2 * HEAD, k_pool, heads, n, pooled, ties);
        LAUNCH(count, POOLED, k_features<FEATURES>, pooled, features);
        if constexpr (S::ATTENTIVE)
            LAUNCH(count, AttentionVar<QUERIES>::THREADS, k_attend_var<QUERIES>, heads, n, weights + W::queries,
                   features);
        if (train) {
            LAUNCH(count, FEATURES, (k_sums<FEATURES, real_t, 1>), features, mean(N::features), part);
            reduce(part, count, 2 * FEATURES, sums);
            normalize(sums, N::features, FEATURES, count, 1e-3);
        }
        if (!outputs) return;
        product(TR, NO, HEAD, count, POOLED, weights + W::pool_linear, POOLED, pooled, 2 * POOLED, bias, HEAD);
        LAUNCH(count, ACTIONS, k_logits, heads, n, bias, pooled, weights + W::square, outputs[0]);

        LAUNCH(count, FEATURES, (k_apply<FEATURES, false, real_t, real_t, 1>), features, norm.at(N::features),
               inputs_of_hidden);
        real_t* h = S::ATTENTIVE ? unphased : hidden;
        product(TR, NO, HIDDEN, count, FEATURES, weights + W::hidden_w, FEATURES, inputs_of_hidden, FEATURES, h,
                HIDDEN);
        if constexpr (S::ATTENTIVE) {
            LAUNCH(count, HEAD_PHASES, k_phases_var<HEAD_PHASES>, inputs, phases);
            product(TR, NO, 2 * HIDDEN, count, HEAD_PHASES, weights + W::phase, HEAD_PHASES, phases, HEAD_PHASES,
                    phased, 2 * HIDDEN);
            LAUNCH(count, HIDDEN, k_phase, h, weights + W::hidden_b, phased, hidden);
        } else {
            offset<true>(hidden, count, HIDDEN, weights + W::hidden_b);
        }
        product(TR, NO, MARGINS, count, HIDDEN, weights + W::margin_w, HIDDEN, hidden, HIDDEN, outputs[1], MARGINS);
        offset<false>(outputs[1], count, MARGINS, weights + W::margin_b);
    }

    void backward(const real_t* weights, const Othello::Input* inputs, int count, const real_t* const* output_grads,
                  real_t* grads) {
        using namespace othello;
        const real_t *glogits = output_grads[0], *gmargins = output_grads[1];
        auto ready = [&](int at, int channels, int rows) {
            reduce(part, count, 2 * channels, sums);
            LAUNCH(1, channels, k_norm_back, sums, channels, rows, norm.at(at), grads + W::scales + at,
                   grads + W::offsets + at);
        };
        auto weights_grad = [&](int in, int out, const Tile& t, const compute_t* x, const compute_t* g, real_t* to) {
            product(NO, TR, in, out, t.rows, x, in, g, out, to, in, t.board ? 1 : 0);
        };
        const int squares = count * 64;

        // Margin head backward
        reduce(gmargins, count, MARGINS, grads + W::margin_b);
        product(NO, TR, HIDDEN, MARGINS, count, hidden, HIDDEN, gmargins, MARGINS, grads + W::margin_w, HIDDEN);
        product(NO, NO, HIDDEN, count, MARGINS, weights + W::margin_w, HIDDEN, gmargins, MARGINS, ghidden, HIDDEN);
        if constexpr (S::ATTENTIVE) {
            LAUNCH(count, HIDDEN, k_phase_back, unphased, weights + W::hidden_b, phased, hidden, ghidden, gphased);
            product(NO, TR, HEAD_PHASES, 2 * HIDDEN, count, phases, HEAD_PHASES, gphased, 2 * HIDDEN,
                    grads + W::phase, HEAD_PHASES);
        } else {
            LAUNCH(blocks_of(size_t(count) * HIDDEN, 256), 256, k_relu_back, hidden, size_t(count) * HIDDEN, ghidden);
        }
        reduce(ghidden, count, HIDDEN, grads + W::hidden_b);
        product(NO, TR, FEATURES, HIDDEN, count, inputs_of_hidden, FEATURES, ghidden, HIDDEN, grads + W::hidden_w,
                FEATURES);
        product(NO, NO, FEATURES, count, HIDDEN, weights + W::hidden_w, FEATURES, ghidden, HIDDEN, gfeatures, FEATURES);
        LAUNCH(count, FEATURES, (k_back_sums<FEATURES, false, real_t, real_t, 1>), gfeatures, features,
               norm.at(N::features), part);
        ready(N::features, FEATURES, count);
        LAUNCH(count, POOLED, k_features_back<FEATURES>, gfeatures, features, norm.at(N::features), gpooled);

        // Policy + attention pooling backward
        const Norm n = norm.at(N::heads);
        tiles(count, [&](const Tile& t) {
            const size_t row = t.board;
            const compute_t* y = heads + t.at * HEADS;
            real_t *g = gheads + t.at * HEADS, *gpool = gpooled + row * 2 * POOLED, *gb = gbias + row * HEAD;
            LAUNCH(t.boards, HEAD, k_logits_back, y, n, bias + row * HEAD, weights + W::square,
                   glogits + row * ACTIONS, g, gb, tap_part + row * (HEAD + 1));
            product(NO, NO, POOLED, t.boards, HEAD, weights + W::pool_linear, POOLED, gb, HEAD, gpool, 2 * POOLED);
            product(NO, NO, POOLED, t.boards, 1, weights + W::pass_w, POOLED, glogits + row * ACTIONS + PASS, ACTIONS,
                    gpool, 2 * POOLED, 1);
            if (aux_gpooled_) {
                const size_t n_pool = size_t(t.boards) * 2 * POOLED;
                LAUNCH(blocks_of(n_pool, 256), 256, k_add_inplace, gpool, aux_gpooled_ + row * 2 * POOLED, n_pool);
            }
            LAUNCH(t.boards, 2 * HEAD, k_pool_back, y, n, pooled + row * 2 * POOLED, ties + row * 2 * HEAD, gpool, g);
            if constexpr (S::ATTENTIVE)
                LAUNCH(t.boards, AttentionVar<QUERIES>::THREADS, k_attend_back_var<QUERIES>, y, n,
                       weights + W::queries, features + row * FEATURES, gfeatures + row * FEATURES,
                       norm.at(N::features), g, attended_part + row * ATTENDED);
            LAUNCH(t.boards, HEADS, (k_back_sums<HEADS, false, real_t>), g, y, n, part + row * 2 * HEADS);
        });
        reduce(tap_part, count, HEAD + 1, grads + W::square);
        if constexpr (S::ATTENTIVE) reduce(attended_part, count, ATTENDED, grads + W::queries);
        product(NO, TR, POOLED, HEAD, count, pooled, 2 * POOLED, gbias, HEAD, grads + W::pool_linear, POOLED);
        product(NO, TR, POOLED, 1, count, pooled, 2 * POOLED, glogits + PASS, ACTIONS, grads + W::pass_w, POOLED);
        ready(N::heads, HEADS, squares);

        // Head convs + final norm
        const Norm last = norm.at(N::last);
        tiles(count, [&](const Tile& t) {
            const real_t* x = trunk[BLOCKS] + t.at * C;
            LAUNCH(t.boards, HEADS, (k_back_apply<HEADS, false, real_t>), gheads + t.at * HEADS, heads + t.at * HEADS,
                   n, tile_b);
            LAUNCH(t.boards, C, (k_apply<C, true, real_t>), x, last, tile_a);
            weights_grad(C, HEADS, t, tile_a, tile_b, grads + W::heads);
            product(NO, NO, C, t.rows, HEADS, cast + W::heads, C, tile_b, HEADS, gc + t.at * C, C);
            LAUNCH(t.boards, C, (k_back_sums<C, true, compute_t, real_t>), gc + t.at * C, x, last,
                   part + t.board * 2 * C);
        });
        ready(N::last, C, squares);
        LAUNCH(count, C, (k_back_apply<C, true, compute_t, real_t, real_t>), gc, trunk[BLOCKS], last, gtrunk);
        if (aux_gspatial_) {
            const size_t n_sp = size_t(count) * 64 * C;
            LAUNCH(blocks_of(n_sp, 256), 256, k_add_inplace, gtrunk, aux_gspatial_, n_sp);
        }

        // Trunk blocks backward
        LAUNCH(count, C, (k_back_sums<C, false, real_t>), gtrunk, added[BLOCKS], norm.at(N::added(BLOCKS)), part);
        ready(N::added(BLOCKS), C, squares);
        const int backs = blocks_of(count, backs_a_block);
        auto run_ffn_bwd = [&](int i) {
            const Norm n1 = norm.at(N::filter(i)), n2 = norm.at(N::expand(i)), n3 = norm.at(N::added(i + 1));
            tiles(count, [&](const Tile& t) {
                const compute_t* y = expanded[i] + t.at * E;
                const real_t* f = film[i] + t.board * 2 * H;
                LAUNCH(t.boards, C, (k_back_apply<C, false, real_t>), gtrunk + t.at * C, added[i + 1] + t.at * C, n3,
                       tile_a);
                if constexpr (S::GATED_MLP) {
                    LAUNCH(t.boards, H, k_hidden_glu<H>, y, n2, f, tile_b);
                    weights_grad(H, C, t, tile_b, tile_a, grads + W::project(i));
                    product(NO, NO, H, t.rows, C, cast + W::project(i), H, tile_a, C, tile_b, H);
                    LAUNCH(t.boards, H, k_hidden_glu_back<H>, tile_b, y, n2, f, gh + t.at * E,
                           gfilm + t.board * 2 * H, part + t.board * 2 * E);
                } else {
                    LAUNCH(t.boards, H, k_hidden<H>, y, n2, f, tile_b);
                    weights_grad(H, C, t, tile_b, tile_a, grads + W::project(i));
                    product(NO, NO, H, t.rows, C, cast + W::project(i), H, tile_a, C, tile_b, H);
                    LAUNCH(t.boards, H, k_hidden_back<H>, tile_b, y, n2, f, gh + t.at * H, gfilm + t.board * 2 * H,
                           part + t.board * 2 * H);
                }
            });
            ready(N::expand(i), E, squares);
            product(NO, TR, 2 * MIXED, 2 * H, count, mixed[i], 2 * MIXED, gfilm, 2 * H, grads + W::film(i), 2 * MIXED);
            product(NO, NO, 2 * MIXED, count, 2 * H, weights + W::film(i), 2 * MIXED, gfilm, 2 * H, gmixed, 2 * MIXED);
            tiles(count, [&](const Tile& t) {
                const compute_t* y = filtered[i] + t.at * C;
                LAUNCH(t.boards, E, (k_back_apply<E, false>), gh + t.at * E, expanded[i] + t.at * E, n2, tile_b);
                weights_grad(C, E, t, y, tile_b, grads + W::expand(i));
                product(NO, NO, C, t.rows, E, cast + W::expand(i), C, tile_b, E, gc + t.at * C, C);
                LAUNCH(t.boards, C, k_mix_back<C>, gc + t.at * C, y, n1, mixed[i] + t.board * 2 * MIXED,
                       mixed_ties[i] + t.board * MIXED, gmixed + t.board * 2 * MIXED, part + t.board * 2 * C);
            });
            LAUNCH(E, C, k_scale<C>, grads + W::expand(i), n1);
            ready(N::filter(i), C, squares);
        };

        if constexpr (ATTN_BLOCKS > 0) {
            for (int a = ATTN_BLOCKS - 1; a >= 0; a--) {
                const int i = RAY_BLOCKS + a;
                const Norm n1 = norm.at(N::filter(i)), np = norm.at(N::attn_pre(a)), n0 = norm.at(N::added(i));
                run_ffn_bwd(i);
                tiles(count, [&](const Tile& t) {
                    LAUNCH(t.boards, C, (k_back_apply<C, false>), gc + t.at * C, filtered[i] + t.at * C, n1, tile_b);
                    weights_grad(C, C, t, attn_ctx[a] + t.at * C, tile_b, grads + W::attn_out(a));
                    product(NO, NO, C, t.rows, C, cast + W::attn_out(a), C, tile_b, C, gc + t.at * C, C);
                });
                const dim3 mhsa_bwd_grid(backs, ATTN_HEADS);
                LAUNCH(mhsa_bwd_grid, 64, (k_mhsa_bwd<C, ATTN_HEADS>), count, backs_a_block, attn_qkv[a], gc,
                       weights + W::attn_bias(a), gqkv, tap_part);
                reduce(tap_part, backs, ATTN_HEADS * PairOrbits::COUNT, grads + W::attn_bias(a));
                tiles(count, [&](const Tile& t) {
                    LAUNCH(t.boards, C, (k_apply<C, false, real_t>), trunk[i] + t.at * C, np, tile_a);
                    weights_grad(C, 3 * C, t, tile_a, gqkv + t.at * 3 * C, grads + W::attn_qkv(a));
                    product(NO, NO, C, t.rows, 3 * C, cast + W::attn_qkv(a), C, gqkv + t.at * 3 * C, 3 * C,
                            gc + t.at * C, C);
                    LAUNCH(t.boards, C, (k_back_sums<C, false, compute_t, real_t>), gc + t.at * C, trunk[i] + t.at * C,
                           np, part + t.board * 2 * C);
                });
                ready(N::attn_pre(a), C, squares);
                LAUNCH(count, C, k_back_apply_add<C>, gc, trunk[i], np, gtrunk);
                LAUNCH(count, C, (k_back_sums<C, false, real_t>), gtrunk, added[i], n0, part);
                ready(N::added(i), C, squares);
            }
        }

        if constexpr (RAY_BLOCKS > 0) {
            constexpr int GROUP = C / GATES;
            constexpr bool FAST_SCAN_BACK = (C % 32 == 0) && (GROUP <= 32) && ((GROUP & (GROUP - 1)) == 0) && (C <= 128);
            for (int i = RAY_BLOCKS - 1; i >= 0; i--) {
                const Norm ng = norm.at(N::gates(i)), n1 = norm.at(N::filter(i)), n0 = norm.at(N::added(i));
                run_ffn_bwd(i);
                if constexpr (FAST_SCAN_BACK) {
                    LAUNCH(backs, C, k_scan_back<C>, count, backs_a_block, trunk[i], gates[i], ng, filtered[i], gc,
                           weights + W::filter(i), n1, gtrunk, ggates, tap_part);
                } else {
                    LAUNCH(backs, C, k_scan_back_var<C>, count, backs_a_block, trunk[i], gates[i], ng, filtered[i], gc,
                           weights + W::filter(i), n1, gtrunk, ggates, tap_part);
                }
                reduce(tap_part, backs, C * TAPS, grads + W::filter(i));
                LAUNCH(count, GATES, (k_back_sums<GATES, false, real_t>), ggates, gates[i], ng, part);
                ready(N::gates(i), GATES, squares);
                tiles(count, [&](const Tile& t) {
                    LAUNCH(t.boards, GATES, (k_back_apply<GATES, false, real_t>), ggates + t.at * GATES,
                           gates[i] + t.at * GATES, ng, tile_b);
                    LAUNCH(blocks_of(size_t(t.rows) * C, 256), 256, k_cast, trunk[i] + t.at * C, tile_a, t.rows * C);
                    weights_grad(C, GATES, t, tile_a, tile_b, grads + W::gates(i));
                    product(NO, NO, C, t.rows, GATES, cast + W::gates(i), C, tile_b, GATES, gtrunk + t.at * C, C, 1);
                    LAUNCH(t.boards, C, (k_back_sums<C, false, real_t>), gtrunk + t.at * C, added[i] + t.at * C, n0,
                           part + t.board * 2 * C);
                });
                ready(N::added(i), C, squares);
            }
        }

        // Stem + parity + orbits backward
        if constexpr (S::EXTRA_PLANES) {
            LAUNCH(backs, C, (k_start_back_ext<C, true>), inputs, count, backs_a_block, gtrunk, added[0],
                   norm.at(N::added(0)), tap_part);
            reduce(tap_part, backs, C * S::STEM_TOTAL, stem_grads);
            LAUNCH(1, C, (k_stem_grads_ext<C, true>), stem_grads, grads + W::stem);
        } else {
            LAUNCH(backs, C, k_start_back<C>, inputs, count, backs_a_block, gtrunk, added[0], norm.at(N::added(0)),
                   tap_part);
            reduce(tap_part, backs, C * STEM, stem_grads);
            LAUNCH(1, C, k_stem_grads<C>, stem_grads, grads + W::stem);
        }
        if constexpr (S::PATTERNED) {
            // Pattern LUT stem backward
            const Norm np = norm.at(N::patterns), ng = norm.at(N::grid);
            LAUNCH(count, C, (k_back_sums<C, false, real_t>), gtrunk, placed, np, part);
            ready(N::patterns, C, squares);
            LAUNCH(count, C, (k_back_apply<C, false, real_t>), gtrunk, placed, np, gc);
            product(NO, TR, WIDE, C, squares, grid, WIDE, gc, C, grads + W::patterns, WIDE);
            LAUNCH(C, WIDE, k_scale<WIDE>, grads + W::patterns, ng);
            product(NO, NO, WIDE, squares, C, cast + W::patterns, WIDE, gc, C, ggrid, WIDE);
            LAUNCH(count, WIDE, (k_back_sums<WIDE, false, real_t>), ggrid, grid, ng, part);
            ready(N::grid, WIDE, squares);
            CHECK_CUDA(cudaMemsetAsync(gtable, 0, Pat::TABLES_SIZE * sizeof *gtable, stream()));
            const int blocks = blocks_of(count, PATTERN_BOARDS);
            LAUNCH(blocks, 256, (k_patterns_ext_back<Pat::PHASES, S::PAT_MODE>), inputs, count,
                   weights + W::tables, weights + W::matrices, ggrid, grid, ng, gtable, tap_part);
            reduce(tap_part, blocks, Pat::SLOTS * WIDE * WIDE, grads + W::matrices);
            LAUNCH(blocks_of(Pat::TABLES_SIZE, 256), 256, k_table_grads, gtable, Pat::TABLES_SIZE, grads + W::tables);
        }
    }

  private:
    template <class F>
    void tiles(int count, F each) const { othello::tiles(count, each, boards_a_tile); }
    const real_t* trunk_before(int i) const { return trunk[i - 1] == trunk[i] ? nullptr : trunk[i - 1]; }

    template <bool RELU>
    static void offset(real_t* map, int rows, int width, const real_t* offsets) {
        const size_t numbers = size_t(rows) * width;
        LAUNCH(blocks_of(numbers, 256), 256, othello::k_offset<RELU>, map, numbers, width, offsets);
    }

    const int boards_a_tile = tile, backs_a_block = back_boards;
    compute_t* cast;
    real_t* trunk[BLOCKS + 1];
    compute_t *added[BLOCKS + 1], *gates[RAY_SLOTS] = {}, *attn_qkv[ATTN_SLOTS] = {}, *attn_ctx[ATTN_SLOTS] = {};
    compute_t *filtered[BLOCKS], *expanded[BLOCKS], *heads;
    real_t *mixed[BLOCKS], *film[BLOCKS];
    uint8_t *mixed_ties[BLOCKS], *ties;
    compute_t *grid = nullptr, *placed = nullptr;
    real_t *fused = nullptr, *ggrid = nullptr;
    unsigned long long* gtable = nullptr;
    real_t *unphased = nullptr, *phases = nullptr, *phased = nullptr, *gphased = nullptr, *attended_part = nullptr;
    othello::Norm norm;
    real_t *pooled, *features, *inputs_of_hidden, *bias, *hidden;
    real_t *gtrunk, *gheads, *ggates = nullptr, *gpooled, *gfeatures, *gfilm, *gmixed, *gbias, *ghidden;
    compute_t *gc, *gh, *gqkv = nullptr;
    real_t* stem_grads = device<real_t>(C * S::STEM_TOTAL);
    compute_t *tile_a, *tile_b;
    real_t *part, *tap_part, *sums;
    const real_t *aux_gspatial_ = nullptr, *aux_gpooled_ = nullptr;
};

// ---------------------------------------------------------------------------
// Planned Track 1 screening configs + NetworkLike static_asserts
// ---------------------------------------------------------------------------
namespace othello::variants {
// Baseline parity: 12x128, expand=2, 1-phase base patterns, 2 planes, standard MLP, Q=4, P=6
using Baseline12x128 = VariantRayNetwork<ArchSpec<12, 128, 2, 1, 1, false, false, false, 4, 6>>;
// Depth / width / expansion trade-offs
using Net16x96 = VariantRayNetwork<ArchSpec<16, 96, 2, 1, 1, false, false, false, 4, 6>>;
using Net8x160 = VariantRayNetwork<ArchSpec<8, 160, 2, 1, 1, false, false, false, 4, 6>>;
using Net16x128 = VariantRayNetwork<ArchSpec<16, 128, 2, 1, 1, false, false, false, 4, 6>>;
using Net12x192 = VariantRayNetwork<ArchSpec<12, 192, 2, 1, 1, false, false, false, 4, 6>>;
using Net12x128Exp15 = VariantRayNetwork<ArchSpec<12, 128, 3, 2, 1, false, false, false, 4, 6>>;
using Net13x128Exp15 = VariantRayNetwork<ArchSpec<13, 128, 3, 2, 1, false, false, false, 4, 6>>;
using Net14x128Exp15 = VariantRayNetwork<ArchSpec<14, 128, 3, 2, 1, false, false, false, 4, 6>>;
using Net13x128Exp15Plus = VariantRayNetwork<ArchSpec<13, 128, 3, 2, 1, false, true, false, 8, 10>>;
using Net14x128Exp15Plus = VariantRayNetwork<ArchSpec<14, 128, 3, 2, 1, false, true, false, 8, 10>>;
using Net13x128Exp15Full = VariantRayNetwork<ArchSpec<13, 128, 3, 2, 4, true, true, false, 8, 10>>;
// Gated MLP (ReLU-GLU)
using Net12x128Gated15 = VariantRayNetwork<ArchSpec<12, 128, 3, 2, 1, false, false, true, 4, 6>>;
using Net12x128Gated20 = VariantRayNetwork<ArchSpec<12, 128, 2, 1, 1, false, false, true, 4, 6>>;
// Richer margin head
using Net12x128RichHead = VariantRayNetwork<ArchSpec<12, 128, 2, 1, 1, false, false, false, 8, 10>>;
// Stem capacity: phase-conditioned LUT, pattern family count (0/4/8/11/14), explicit bitboard planes
using Net12x128NoPat = VariantRayNetwork<ArchSpec<12, 128, 2, 1, 0, PatMode::BASE, false, false, 4, 6>>;
using Net12x128Pat4 = VariantRayNetwork<ArchSpec<12, 128, 2, 1, 1, PatMode::FEW, false, false, 4, 6>>;
using Net12x128Phase2 = VariantRayNetwork<ArchSpec<12, 128, 2, 1, 2, false, false, false, 4, 6>>;
using Net12x128Phase4 = VariantRayNetwork<ArchSpec<12, 128, 2, 1, 4, false, false, false, 4, 6>>;
using Net12x128ExtPat = VariantRayNetwork<ArchSpec<12, 128, 2, 1, 1, true, false, false, 4, 6>>;
using Net12x128Pat14 = VariantRayNetwork<ArchSpec<12, 128, 2, 1, 1, PatMode::SUPER, false, false, 4, 6>>;
using Net12x128ExtraPlanes = VariantRayNetwork<ArchSpec<12, 128, 2, 1, 1, false, true, false, 4, 6>>;
using Net12x128FullStem = VariantRayNetwork<ArchSpec<12, 128, 2, 1, 4, true, true, false, 4, 6>>;
// Hybrid ray-scan + full 64x64 MHSA in upper layers (4 heads, d_head=32, D4 pairwise bias)
using Net12x128_10r2a = VariantRayNetwork<ArchSpec<12, 128, 2, 1, 1, PatMode::BASE, false, false, 4, 6, 2, 4>>;
using Net12x128_10r2aPlus = VariantRayNetwork<ArchSpec<12, 128, 2, 1, 1, PatMode::BASE, true, false, 8, 10, 2, 4>>;
using Net12x128_10r2aFull = VariantRayNetwork<ArchSpec<12, 128, 2, 1, 4, true, true, false, 8, 10, 2, 4>>;
using Net12x128_8r4a = VariantRayNetwork<ArchSpec<12, 128, 2, 1, 1, PatMode::BASE, false, false, 4, 6, 4, 4>>;
using Net12x128_6r6a = VariantRayNetwork<ArchSpec<12, 128, 2, 1, 1, PatMode::BASE, false, false, 4, 6, 6, 4>>;
using Net12x128_12a = VariantRayNetwork<ArchSpec<12, 128, 2, 1, 1, PatMode::BASE, false, false, 4, 6, 12, 4>>;

static_assert(NetworkLike<Baseline12x128, Othello>);
static_assert(NetworkLike<Net16x96, Othello>);
static_assert(NetworkLike<Net8x160, Othello>);
static_assert(NetworkLike<Net16x128, Othello>);
static_assert(NetworkLike<Net12x192, Othello>);
static_assert(NetworkLike<Net12x128Exp15, Othello>);
static_assert(NetworkLike<Net13x128Exp15, Othello>);
static_assert(NetworkLike<Net14x128Exp15, Othello>);
static_assert(NetworkLike<Net13x128Exp15Plus, Othello>);
static_assert(NetworkLike<Net14x128Exp15Plus, Othello>);
static_assert(NetworkLike<Net13x128Exp15Full, Othello>);
static_assert(NetworkLike<Net12x128Gated15, Othello>);
static_assert(NetworkLike<Net12x128Gated20, Othello>);
static_assert(NetworkLike<Net12x128RichHead, Othello>);
static_assert(NetworkLike<Net12x128NoPat, Othello>);
static_assert(NetworkLike<Net12x128Pat4, Othello>);
static_assert(NetworkLike<Net12x128Phase2, Othello>);
static_assert(NetworkLike<Net12x128Phase4, Othello>);
static_assert(NetworkLike<Net12x128ExtPat, Othello>);
static_assert(NetworkLike<Net12x128Pat14, Othello>);
static_assert(NetworkLike<Net12x128ExtraPlanes, Othello>);
static_assert(NetworkLike<Net12x128FullStem, Othello>);
static_assert(NetworkLike<Net12x128_10r2a, Othello>);
static_assert(NetworkLike<Net12x128_10r2aPlus, Othello>);
static_assert(NetworkLike<Net12x128_10r2aFull, Othello>);
static_assert(NetworkLike<Net12x128_8r4a, Othello>);
static_assert(NetworkLike<Net12x128_6r6a, Othello>);
static_assert(NetworkLike<Net12x128_12a, Othello>);
}  // namespace othello::variants
