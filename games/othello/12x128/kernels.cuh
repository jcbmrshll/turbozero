// The ray network's own kernels, laid out as shared.cuh's.
#pragma once
#include "layout.h"

namespace othello {
__device__ __forceinline__ real_t sigmoid(real_t v) { return 1 / (1 + exp(-v)); }

// squares the symmetries map onto each other are as far from the nearest edges: 10 pairs of distances
HD constexpr int orbit(int sq) {
    const int r = sq / 8, c = sq % 8, y = r < 4 ? r : 7 - r, x = c < 4 ? c : 7 - c;
    const int near = y < x ? y : x, far = y < x ? x : y;
    return near * 4 - near * (near - 1) / 2 + far - near;
}
HD constexpr int orbit_size(int o) {
    int n = 0;
    for (int sq = 0; sq < 64; sq++) n += orbit(sq) == o;
    return n;
}
__device__ __forceinline__ real_t parity(const Othello::Input& x) {  // of the discs: 1 if odd, or -1
    return __popcll(x.me | x.opp) & 1 ? 1 : -1;
}

// The trunk before the first block: the stem's y normalized, and each channel's own values for the
// parity of the discs and for a square's orbit, less those' mean over the board. And what the patterns
// give, normalized, unless null
template <int C>
__global__ void k_start(const Othello::Input* inputs, const compute_t* __restrict__ y, Norm norm,
                        const real_t* parities, const real_t* orbits, const compute_t* __restrict__ patterns,
                        Norm patterns_norm, real_t* __restrict__ x, compute_t* __restrict__ cast) {
    const int c = threadIdx.x;
    const size_t at = size_t(blockIdx.x) * 64 * C + c;
    y += at, x += at, cast += at;
    const Channel n(norm, c);
    real_t o[ORBITS], all = parity(inputs[blockIdx.x]) * parities[c];
#pragma unroll
    for (int i = 0; i < ORBITS; i++) o[i] = orbits[i * C + c], all -= o[i] * orbit_size(i) / 64;
#pragma unroll
    for (int sq = 0; sq < 64; sq++) {
        real_t v = n.y(real(y[sq * C])) + all + o[orbit(sq)];
        if (patterns) v += Channel(patterns_norm, c).y(real(patterns[at + sq * C]));
        x[sq * C] = v, cast[sq * C] = compute(v);
    }
}
// The stem's weights' gradients, from gx, the trunk's: (blocks, C, 18 + 1 + ORBITS) partial sums, a
// block's of `boards` boards
constexpr int STEM = 18 + 1 + ORBITS;
template <int C>
__global__ void k_start_back(const Othello::Input* inputs, int count, int boards, const real_t* __restrict__ gx,
                             const compute_t* __restrict__ y, Norm norm, real_t* part) {
    const int c = threadIdx.x;
    const Channel n(norm, c);
    real_t k[18] = {}, odd = 0, o[ORBITS] = {};
    for (int board = blockIdx.x * boards; board < min(count, int(blockIdx.x + 1) * boards); board++) {
        const Othello::Input x = inputs[board];
        real_t all = 0;
        for (int sq = 0; sq < 64; sq++) {
            const size_t at = (size_t(board) * 64 + sq) * C + c;
            const real_t whole = gx[at], g = n.back(whole, real(y[at]));
            all += whole, o[orbit(sq)] += whole;
            around(sq, [&](int i, int from) {
                if (x.me >> from & 1) k[i] += g;
                if (x.opp >> from & 1) k[9 + i] += g;
            });
        }
        odd += parity(x) * all;
    }
    part += (size_t(blockIdx.x) * C + c) * STEM;
#pragma unroll
    for (int i = 0; i < 18; i++) part[i] = k[i];
    part[18] = odd;
    real_t all = 0;
#pragma unroll
    for (int i = 0; i < ORBITS; i++) all += o[i];
#pragma unroll
    for (int i = 0; i < ORBITS; i++) part[19 + i] = o[i] - all * orbit_size(i) / 64;
}

// from those summed, (C, STEM): the weights', then parity's, then the orbits', which lie so in the weights
template <int C>
__global__ void k_stem_grads(const real_t* sums, real_t* grads) {
    const int c = threadIdx.x;
    sums += c * STEM;
    for (int i = 0; i < 18; i++) grads[c * 18 + i] = sums[i];
    for (int i = 18; i < STEM; i++) grads[i * C + c] = sums[i];
}

// The trunk after a block: `before` it, or x itself if that is null, and what it added, normalized.
// With `cast`, that too as compute_t; with `part`, its sums around `near`
template <int C>
__global__ void k_trunk(const real_t* __restrict__ before, const compute_t* __restrict__ y, Norm norm,
                        real_t* __restrict__ x, compute_t* __restrict__ cast, const real_t* near, real_t* part) {
    const int c = threadIdx.x;
    const size_t at = size_t(blockIdx.x) * 64 * C + c;
    y += at, x += at;
    const Channel n(norm, c);
    const real_t m = part ? near[c] : real_t(0);
    Sums sums;
#pragma unroll
    for (int sq = 0; sq < 64; sq++) {
        const real_t v = (before ? before[at + sq * C] : x[sq * C]) + n.y(real(y[sq * C]));
        x[sq * C] = v;
        if (cast) cast[at + sq * C] = compute(v);
        sums.add(v - m, (v - m) * (v - m));
    }
    if (part) sums.store(part, C);
}

// The scan: each square's sum over its rays, tap k of a ray times the gates of the squares before it,
//
//     y[p] = w[0] x[p] + sum over rays d and k = 1.. of w[d, k] g[p + d] .. g[p + (k - 1) d] x[p + k d]
//
// from the far end inwards, h = w[k] x + g h. A thread has its channel of a board in registers, and
// with everything unrolled every index is a constant
struct Ray {
    int step, tap;  // from a square to the next, and the weight of the square at distance 1
    int8_t reach[64];  // squares that follow each
};
struct RayTable {
    Ray rays[8];
    constexpr RayTable() : rays{} {
        for (int d = 0, i = 0; d < 9; d++) {
            if (d == 4) continue;
            const int dy = d / 3 - 1, dx = d % 3 - 1;
            Ray& ray = rays[i];
            ray.step = dy * 8 + dx, ray.tap = 1 + 7 * i++;
            for (int sq = 0; sq < 64; sq++) {
                int r = sq / 8 + dy, c = sq % 8 + dx, n = 0;
                for (; r >= 0 && r < 8 && c >= 0 && c < 8; r += dy, c += dx) n++;
                ray.reach[sq] = n;
            }
        }
    }
};
__device__ constexpr RayTable RAYS;

// a board's gates to shared memory, (GATES, 64), from the output of their convolution
__device__ __forceinline__ void open_gates(const compute_t* __restrict__ gates, Norm norm, real_t* out) {
    for (int i = threadIdx.x; i < GATES * 64; i += blockDim.x)
        out[i] = sigmoid(Channel(norm, i / 64).y(real(gates[(size_t(blockIdx.x) * 64 + i % 64) * GATES + i / 64])));
}

template <int C>
__global__ void k_scan(const real_t* __restrict__ x, const compute_t* __restrict__ gates, Norm gate_norm,
                       const real_t* w, const real_t* near, compute_t* __restrict__ out, real_t* part) {
    __shared__ real_t opened[GATES * 64];
    const int c = threadIdx.x;
    open_gates(gates, gate_norm, opened);
    __syncthreads();
    const size_t at = size_t(blockIdx.x) * 64 * C + c;
    x += at, out += at, w += c * TAPS;
    real_t in[64], g[64], v[64];
#pragma unroll
    for (int sq = 0; sq < 64; sq++)
        in[sq] = x[sq * C], g[sq] = opened[c / (C / GATES) * 64 + sq], v[sq] = w[0] * in[sq];
#pragma unroll
    for (int d = 0; d < 8; d++) {
        const int step = RAYS.rays[d].step;
        real_t k[8];
#pragma unroll
        for (int i = 1; i < 8; i++) k[i] = w[RAYS.rays[d].tap + i - 1];
#pragma unroll
        for (int sq = 0; sq < 64; sq++) {
            real_t h = 0;
#pragma unroll
            for (int i = 7; i > 0; i--) {
                const int reach = RAYS.rays[d].reach[sq], from = sq + i * step;
                if (i == reach) h = k[i] * in[from];
                else if (i < reach) h = k[i] * in[from] + g[from] * h;
            }
            if (RAYS.rays[d].reach[sq]) v[sq] += h;
        }
    }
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

// The scan's backward pass unrolled for all 8 rays is 211 KiB of code, more than the instruction
// cache holds, and ran many times as long. So two rays are, one right and one down to the right, and the
// board takes 4 quarter turns under them. The weights of the square at distance 1, by turn and ray:
__device__ constexpr uint8_t TURNED_TAPS[4][2] = {{29, 50}, {43, 36}, {22, 1}, {8, 15}};
HD constexpr int turned(int sq, int quarters = 1) {  // the square that comes to sq
    const int by_one = quarters % 2 ? sq % 8 * 8 + 7 - sq / 8 : sq;
    return quarters % 4 > 1 ? 63 - by_one : by_one;
}
__device__ __forceinline__ void turn(real_t* v) {
#pragma unroll
    for (int i = 0; i < 16; i++) {  // the squares of a corner, each with the 3 it comes to
        const int a = i / 4 * 8 + i % 4, b = turned(a), c = turned(b), d = turned(c);
        const real_t old = v[a];
        v[a] = v[b], v[b] = v[c], v[c] = v[d], v[d] = old;
    }
}

// Merged with the second half of the normalization after it: from g, that one's output's gradient, its
// input's, added to the trunk's gx; the filters' weights', (blocks, C, TAPS) partial sums, a
// block's of `boards` boards; and the gates' before their sigmoid, (boards, 64, GATES).
//
// Its shared memory is for speed: it takes 0.80 ms at 4096 boards of 128 channels, and took 1.34 with
// all in variables. A thread has at most 255 registers, and the boards `in`, `gy` and `gin` take 192.
// With the gates and their gradient too, each thread spilled 1.1 KB, so a block 146 KB, where the L1
// cache has 128. So the gates are in shared memory, as each turn lays them; their gradient, summed over
// a gate's channels after each line of squares; and the weights'. All at addresses that are constants
// but for the thread's and the turn's: looking up by the turn where a square's gradient goes, instead
// of turning the gradients, cost up to 0.4 ms
template <int C>
__global__ void k_scan_back(int count, int boards, const real_t* __restrict__ x, const compute_t* __restrict__ gates,
                            Norm gate_norm, const compute_t* __restrict__ y, const compute_t* __restrict__ g,
                            const real_t* w, Norm norm, real_t* __restrict__ gx, real_t* __restrict__ ggates,
                            real_t* __restrict__ tap_part) {
    constexpr int GROUP = C / GATES;
    static_assert(GROUP <= 32 && C % 32 == 0);
    __shared__ real_t opened[4][GATES * 64], gopened[GATES * 64], slope[GATES * 64], gw[TAPS][C];
    const int c = threadIdx.x, gate = c / GROUP;
    const Channel n(norm, c);
    w += c * TAPS;
    for (int t = 0; t < TAPS; t++) gw[t][c] = 0;
    for (int board = blockIdx.x * boards; board < min(count, int(blockIdx.x + 1) * boards); board++) {
        __syncthreads();
        for (int i = c; i < GATES * 64; i += C) {
            const real_t v = Channel(gate_norm, i / 64).y(real(gates[(size_t(board) * 64 + i % 64) * GATES + i / 64]));
            const real_t open = sigmoid(v);
            slope[i] = open * sigmoid(-v), gopened[i] = 0;  // 1 - open loses digits near 1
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
        gw[0][c] += centre;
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
                    if (start % 8 && !(ray && start < 8)) continue;  // a line starts at the board's edge
                    const int last = ray ? 7 - start / 8 - start % 8 : 7;
                    if (!last) continue;
                    real_t gopen[8] = {};
#pragma unroll
                    for (int s = 0; s < last; s++) {
                        const int sq = start + s * step, reach = last - s;
                        // h[i]: what lies i or more out, as seen from there; e: the gradient that reaches it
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
                    for (int s = 1; s < last; s++) {
#pragma unroll
                        for (int o = GROUP / 2; o; o /= 2) gopen[s] += __shfl_xor_sync(0xffffffff, gopen[s], o);
                        if (c % GROUP == 0) gopened[gate * 64 + start + s * step] += gopen[s];
                    }
                }
#pragma unroll
                for (int i = 1; i < 8; i++) gw[tap + i][c] += gk[i];
            }
            turn(in), turn(gy), turn(gin);
            if (c % GROUP == 0) turn(gopened + gate * 64);
        }
#pragma unroll
        for (int sq = 0; sq < 64; sq++) gx[at + sq * C] += gin[sq];
        if (c % GROUP) continue;
        for (int sq = 0; sq < 64; sq++)
            ggates[(size_t(board) * 64 + sq) * GATES + gate] = gopened[gate * 64 + sq] * slope[gate * 64 + sq];
    }
    for (int t = 0; t < TAPS; t++) tap_part[(size_t(blockIdx.x) * C + c) * TAPS + t] = gw[t][c];
}

// A block's filters' output y normalized; and the means, then the maxima, of its last channels over
// the board, (boards, 2 MIXED), and how many squares share each maximum. y and out may be the same
template <int C>
__global__ void k_mix(const compute_t* y, Norm norm, compute_t* out, real_t* pooled, uint8_t* ties) {
    const int c = threadIdx.x, m = c - (C - MIXED), board = blockIdx.x;
    const size_t at = size_t(board) * 64 * C + c;
    y += at, out += at;
    const Channel n(norm, c);
    real_t sum = 0, most = -INFINITY, all[64];
    int tied = 0;
#pragma unroll
    for (int sq = 0; sq < 64; sq++) all[sq] = n.y(real(y[sq * C]));
#pragma unroll
    for (int sq = 0; sq < 64; sq++) {
        const real_t v = all[sq];
        out[sq * C] = compute(v);
        sum += v;
        tied = v > most ? 1 : tied + (v == most);
        most = v > most ? v : most;
    }
    if (m < 0) return;
    pooled[board * 2 * MIXED + m] = sum / 64;
    pooled[board * 2 * MIXED + MIXED + m] = most;
    ties[board * MIXED + m] = tied;
}
// g, the gradient of that output from the matrix after it: what comes through the pooled features is
// added. Then the first half of the normalization
template <int C>
__global__ void k_mix_back(compute_t* __restrict__ g, const compute_t* __restrict__ y, Norm norm, const real_t* pooled,
                           const uint8_t* ties, const real_t* gpooled, real_t* part) {
    const int c = threadIdx.x, m = c - (C - MIXED), board = blockIdx.x;
    const size_t at = size_t(board) * 64 * C + c;
    g += at, y += at;
    const Channel n(norm, c);
    real_t most = 0, mean = 0, share = 0;
    if (m >= 0) {
        most = pooled[board * 2 * MIXED + MIXED + m], mean = gpooled[board * 2 * MIXED + m] / 64;
        share = gpooled[board * 2 * MIXED + MIXED + m] / ties[board * MIXED + m];
    }
    Sums sums;
#pragma unroll
    for (int sq = 0; sq < 64; sq++) {
        const real_t v = real(y[sq * C]);
        real_t gy = real(g[sq * C]);
        if (m >= 0) {
            const compute_t whole = compute(gy + mean + (n.y(v) == most ? share : real_t(0)));
            g[sq * C] = whole, gy = real(whole);
        }
        sums.add(gy, gy * n.z(v));
    }
    sums.store(part, C);
}

// The gradient of the weights (blocks, C) of a matrix whose input is y normalized, from that with y
// itself for its input. A normalization follows the matrix, so its output's gradient has a mean of 0,
// and what y is moved by drops out
template <int C>
__global__ void k_scale(real_t* grads, Norm norm) {
    grads[blockIdx.x * C + threadIdx.x] *= norm.scale[threadIdx.x];
}

// A block's hidden channels, from its first layer's output y: a thread one of U. film is (boards,
// 2 U): what the pooled features add, and what they scale by, before a tanh. Unless GATED, y and out
// may be the same
template <int U, bool GATED>
__global__ void k_hidden(const compute_t* y, Norm norm, const real_t* film, compute_t* out) {
    constexpr int H = GATED ? 2 * U : U;
    const int u = threadIdx.x;
    y += size_t(blockIdx.x) * 64 * H + u, out += size_t(blockIdx.x) * 64 * U + u;
    film += size_t(blockIdx.x) * 2 * U + u;
    const Channel n(norm, u), other(norm, GATED ? U + u : u);
    const real_t add = film[0], scale = 1 + tanh(film[U]);
    real_t all[64];
#pragma unroll
    for (int sq = 0; sq < 64; sq++) {
        all[sq] = relu(n.y(real(y[sq * H])) * scale + add);
        if (GATED) all[sq] *= other.y(real(y[sq * H + U]));
    }
#pragma unroll
    for (int sq = 0; sq < 64; sq++) out[sq * U] = compute(all[sq]);
}
// Its backward pass, from its output's gradient g: that of y normalized, gy, with the normalization's
// first half; and film's
template <int U, bool GATED>
__global__ void k_hidden_back(const compute_t* __restrict__ g, const compute_t* __restrict__ y, Norm norm,
                              const real_t* film, compute_t* __restrict__ gy, real_t* gfilm, real_t* part) {
    constexpr int H = GATED ? 2 * U : U;
    const int u = threadIdx.x;
    const size_t at = size_t(blockIdx.x) * 64 * H + u;
    g += size_t(blockIdx.x) * 64 * U + u, y += at, gy += at;
    film += size_t(blockIdx.x) * 2 * U + u, gfilm += size_t(blockIdx.x) * 2 * U + u;
    const Channel n(norm, u), other(norm, GATED ? U + u : u);
    const real_t add = film[0], turn = tanh(film[U]), scale = 1 + turn;
    real_t gadd = 0, gscale = 0;
    Sums sums, others;
#pragma unroll
    for (int sq = 0; sq < 64; sq++) {
        const real_t v = real(y[sq * H]), a = n.y(v), h = a * scale + add;
        real_t gh = h > 0 ? real(g[sq * U]) : real_t(0);
        if (GATED) {
            const real_t b = real(y[sq * H + U]);
            const compute_t gb = compute(gh * h);
            gy[sq * H + U] = gb;
            others.add(real(gb), real(gb) * other.z(b));
            gh *= other.y(b);
        }
        gadd += gh, gscale += gh * a;
        const compute_t ga = compute(gh * scale);
        gy[sq * H] = ga;
        sums.add(real(ga), real(ga) * n.z(v));
    }
    gfilm[0] = gadd, gfilm[U] = gscale * (1 - turn * turn);
    sums.store(part, H, u);
    if (GATED) others.store(part, H, U + u);
}

// The features pooled for the margin, on their own: the first of its FEATURES
template <int FEATURES>
__global__ void k_features(const real_t* pooled, real_t* features) {
    const int i = threadIdx.x, board = blockIdx.x;
    features[size_t(board) * FEATURES + i] = pooled[(size_t(board) * 2 + 1) * POOLED + i];
}
template <int FEATURES>
__global__ void k_features_back(const real_t* g, const real_t* features, Norm norm, real_t* gpooled) {
    const size_t i = threadIdx.x, board = blockIdx.x, at = board * FEATURES + i;
    gpooled[(board * 2 + 1) * POOLED + i] = Channel(norm, i).back(g[at], features[at]);
}
// a thread a number of (rows, width): offsets added (then a ReLU)
template <bool RELU>
__global__ void k_offset(real_t* map, size_t numbers, int width, const real_t* offsets) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= numbers) return;
    const real_t v = map[i] + offsets[i % width];
    map[i] = RELU ? relu(v) : v;
}
__global__ void k_relu_back(const real_t* out, size_t numbers, real_t* g) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < numbers && !(out[i] > 0)) g[i] = 0;
}
}  // namespace othello
