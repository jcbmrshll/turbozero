// Extended Othello stem components:
//   1. Parameterized pattern families (base 8 families matching patterns.cuh, or extended 11 families
//      adding diag6, edge+2X, and corner2x5).
//   2. Phase-conditioned pattern LUTs (PhasePatterns<N_PHASES, EXT_PATTERNS>) with smooth linear
//      interpolation between adjacent game phases and deterministic TABLE_UNITS atomic backward.
//   3. Cheap explicit bitboard input planes (legal moves, frontier discs, corner/edge stability)
//      computed in a few GPU bitboard instructions and fed directly into the 3x3 stem convolution.
#pragma once
#include "kernels.cuh"

namespace othello {

// ---------------------------------------------------------------------------
// 1. Parameterized pattern family tables (base 8 or extended 11 families)
// ---------------------------------------------------------------------------

template <bool EXT>
struct PatternSet;

template <>
struct PatternSet<false> {
    static constexpr int FAMILIES = othello::FAMILIES;  // 8
    static constexpr int SLOTS = othello::SLOTS;        // 65
    static constexpr int ROWS = othello::PATTERN_ROWS;  // 74,358
    static constexpr int MAX_OVER = 16;
    static constexpr int SIZES[FAMILIES] = {7, 8, 8, 8, 8, 8, 9, 9};
    static constexpr const char* NAMES[FAMILIES] = {"diagonal7", "inner2x4",  "diagonal8", "centre2x4",
                                                    "edge8",     "edge2x4", "corner3x3", "inner3x3"};
    static constexpr uint8_t CANONICAL[SLOTS] = {
        1,  10, 19, 28, 37, 46, 55,          // b1 to h7
        10, 11, 12, 13, 18, 19, 20, 21,      // c2 to f2, c3 to f3
        0,  9,  18, 27, 36, 45, 54, 63,      // a1 to h8
        26, 27, 28, 29, 34, 35, 36, 37,      // c4 to f4, c5 to f5
        0,  1,  2,  3,  4,  5,  6,  7,       // a1 to h1
        1,  2,  3,  4,  9,  10, 11, 12,      // b1 to e1, b2 to e2
        0,  1,  2,  8,  9,  10, 16, 17, 18,  // a1 to c3
        9,  10, 11, 17, 18, 19, 25, 26, 27,  // b2 to d4
    };
};

// Base 8 families + 3 classic high-value Othello patterns:
//   - diag6 (6 squares): c1..h6 (729 rows)
//   - edge2x (10 squares): a1..h1 + b2 + g2 (59,049 rows)
//   - corner2x5 (10 squares): a1..e1 + a2..e2 (59,049 rows)
// Total: 193,185 rows per phase (~12.3 MB/phase in float32).
template <>
struct PatternSet<true> {
    static constexpr int FAMILIES = 11;
    static constexpr int SLOTS = 91;
    static constexpr int ROWS = 193185;
    static constexpr int MAX_OVER = 32;
    static constexpr int SIZES[FAMILIES] = {7, 8, 8, 8, 8, 8, 9, 9, 6, 10, 10};
    static constexpr const char* NAMES[FAMILIES] = {
        "diagonal7", "inner2x4",  "diagonal8", "centre2x4", "edge8",   "edge2x4",
        "corner3x3", "inner3x3",  "diag6",     "edge2x",    "corner2x5",
    };
    static constexpr uint8_t CANONICAL[SLOTS] = {
        1,  10, 19, 28, 37, 46, 55,              // b1 to h7
        10, 11, 12, 13, 18, 19, 20, 21,          // c2 to f2, c3 to f3
        0,  9,  18, 27, 36, 45, 54, 63,          // a1 to h8
        26, 27, 28, 29, 34, 35, 36, 37,          // c4 to f4, c5 to f5
        0,  1,  2,  3,  4,  5,  6,  7,           // a1 to h1
        1,  2,  3,  4,  9,  10, 11, 12,          // b1 to e1, b2 to e2
        0,  1,  2,  8,  9,  10, 16, 17, 18,      // a1 to c3
        9,  10, 11, 17, 18, 19, 25, 26, 27,      // b2 to d4
        2,  11, 20, 29, 38, 47,                  // c1 to h6 (diag6)
        0,  1,  2,  3,  4,  5,  6,  7,  9,  14,  // a1..h1 + b2 + g2 (edge2x)
        0,  1,  2,  3,  4,  8,  9,  10, 11, 12,  // a1..e1 + a2..e2 (corner2x5)
    };
};

template <bool EXT>
struct PatternsLayout {
    using Set = PatternSet<EXT>;
    static constexpr int FAMILIES = Set::FAMILIES;
    static constexpr int SLOTS = Set::SLOTS;
    static constexpr int ROWS = Set::ROWS;
    static constexpr int MAX_OVER = Set::MAX_OVER;

    int slots[FAMILIES + 1], rows[FAMILIES + 1];
    int fused[FAMILIES + 1];
    uint8_t family[SLOTS];
    uint8_t square[SLOTS][8];
    uint8_t over[64];
    uint8_t slot[64][MAX_OVER], symmetry[64][MAX_OVER];
    int max_over_seen;

    constexpr PatternsLayout()
        : slots{}, rows{}, fused{}, family{}, square{}, over{}, slot{}, symmetry{}, max_over_seen(0) {
        for (int f = 0; f < FAMILIES; f++) {
            int ways = 1;
            for (int i = 0; i < Set::SIZES[f]; i++) ways *= 3, family[slots[f] + i] = f;
            slots[f + 1] = slots[f] + Set::SIZES[f];
            rows[f + 1] = rows[f] + ways;
            fused[f + 1] = fused[f] + ways * Set::SIZES[f];
        }
        for (int s = 0; s < SLOTS; s++)
            for (int k = 0; k < 8; k++) {
                const int sq = square[s][k] = Othello::turn_action(Set::CANONICAL[s], k);
                slot[sq][over[sq]] = s;
                symmetry[sq][over[sq]++] = k;
                if (over[sq] > max_over_seen) max_over_seen = over[sq];
            }
    }
};

constexpr PatternsLayout<false> HOST_PATTERNS_BASE;
constexpr PatternsLayout<true> HOST_PATTERNS_EXT;
static_assert(HOST_PATTERNS_BASE.slots[PatternSet<false>::FAMILIES] == PatternSet<false>::SLOTS &&
              HOST_PATTERNS_BASE.rows[PatternSet<false>::FAMILIES] == PatternSet<false>::ROWS &&
              HOST_PATTERNS_BASE.max_over_seen <= PatternSet<false>::MAX_OVER);
static_assert(HOST_PATTERNS_EXT.slots[PatternSet<true>::FAMILIES] == PatternSet<true>::SLOTS &&
              HOST_PATTERNS_EXT.rows[PatternSet<true>::FAMILIES] == PatternSet<true>::ROWS &&
              HOST_PATTERNS_EXT.max_over_seen <= PatternSet<true>::MAX_OVER);

__device__ constexpr PatternsLayout<false> DEV_PATTERNS_BASE;
__device__ constexpr PatternsLayout<true> DEV_PATTERNS_EXT;

template <bool EXT>
constexpr const PatternsLayout<EXT>& host_patterns() {
    if constexpr (EXT) return HOST_PATTERNS_EXT;
    else return HOST_PATTERNS_BASE;
}
template <bool EXT>
__device__ __forceinline__ const PatternsLayout<EXT>& dev_patterns() {
    if constexpr (EXT) return DEV_PATTERNS_EXT;
    else return DEV_PATTERNS_BASE;
}

// ---------------------------------------------------------------------------
// 2. Phase-conditioned pattern LUT (PhasePatterns<N_PHASES, EXT>)
// ---------------------------------------------------------------------------
// For N_PHASES == 1, reproduces standard Patterns bit-for-bit.
// For N_PHASES >= 2, maps empty-square count (60..10 empty, i.e., 4..54 discs)
// linearly onto [0, N_PHASES - 1] and interpolates between the two adjacent
// phase tables (w0 * table[p0] + w1 * table[p1], w0 + w1 = 1). Each board
// touches at most 2 adjacent phase tables while multiplying LUT capacity by N_PHASES.

template <int N_PHASES>
HD __forceinline__ void pattern_phase(const Othello::Input& x, int& p0, int& p1, real_t& w0, real_t& w1) {
    if constexpr (N_PHASES <= 1) {
        p0 = 0, p1 = 0, w0 = 1, w1 = 0;
    } else {
#ifdef __CUDA_ARCH__
        const int discs = __popcll(x.me | x.opp);
#else
        const int discs = __builtin_popcountll(x.me | x.opp);
#endif
        const real_t pos = fmin(fmax(real_t(discs - 4) / 50, real_t(0)), real_t(1)) * (N_PHASES - 1);
        int lo = int(pos);
        if (lo >= N_PHASES - 1) lo = N_PHASES - 2;
        p0 = lo;
        p1 = lo + 1;
        w1 = pos - lo;
        w0 = 1 - w1;
    }
}

template <bool EXT>
__device__ __forceinline__ int pattern_local_row(const Othello::Input& x, int i) {
    const auto& P = dev_patterns<EXT>();
    const int f = i / 8, sym = i % 8;
    int row = 0;
    for (int s = P.slots[f + 1] - 1; s >= P.slots[f]; s--) {
        const int sq = P.square[s][sym];
        row = row * 3 + (x.me >> sq & 1 ? 0 : x.opp >> sq & 1 ? 1 : 2);
    }
    return row;
}

template <int N_PHASES, bool EXT = false>
struct PhasePatterns {
    static_assert(N_PHASES >= 1);
    using Layout = PatternsLayout<EXT>;
    using Set = PatternSet<EXT>;
    static constexpr int PHASES = N_PHASES;
    static constexpr bool EXTENDED = EXT;
    static constexpr int FAMILIES = Set::FAMILIES;
    static constexpr int SLOTS = Set::SLOTS;
    static constexpr int ROWS_PER_PHASE = Set::ROWS;
    static constexpr int TOTAL_ROWS = Set::ROWS * N_PHASES;
    static constexpr size_t FUSED_SIZE = size_t(host_patterns<EXT>().fused[FAMILIES]) * N_PHASES * WIDE;
    static constexpr int MATRICES_SIZE = SLOTS * WIDE * WIDE;
    static constexpr int TABLES_SIZE = TOTAL_ROWS * WIDE;

    struct Found {
        int local_row[FAMILIES * 8];
        real_t numbers[FAMILIES * 8][WIDE];

        __device__ __forceinline__ void find(const Othello::Input& x, const real_t* table, int p0, int p1, real_t w0,
                                             real_t w1) {
            const auto& P = dev_patterns<EXT>();
            const int t = threadIdx.x;
            if (t < FAMILIES * 8) local_row[t] = pattern_local_row<EXT>(x, t);
            __syncthreads();
            for (int i = t; i < FAMILIES * 8 * WIDE; i += blockDim.x) {
                const int k = i / WIDE, e = i % WIDE, f = k / 8;
                const int lr = local_row[k];
                if constexpr (N_PHASES == 1) {
                    numbers[k][e] = table[(P.rows[f] + lr) * WIDE + e];
                } else {
                    const int ways = P.rows[f + 1] - P.rows[f];
                    const int base = P.rows[f] * N_PHASES;
                    real_t v = 0;
                    if (w0 > 0) v += w0 * table[(base + p0 * ways + lr) * WIDE + e];
                    if (w1 > 0) v += w1 * table[(base + p1 * ways + lr) * WIDE + e];
                    numbers[k][e] = v;
                }
            }
            __syncthreads();
        }
    };
};

// Forward lookup from pre-multiplied `fused` table (used in PLAY after prepare()). 256 threads/block.
template <int N_PHASES, bool EXT>
__global__ void k_patterns_ext(const Othello::Input* inputs, const real_t* __restrict__ fused,
                               compute_t* __restrict__ out) {
    using PP = PhasePatterns<N_PHASES, EXT>;
    const auto& P = dev_patterns<EXT>();
    __shared__ int local_row[PP::FAMILIES * 8];
    const Othello::Input x = inputs[blockIdx.x];
    const int t = threadIdx.x;
    if (t < PP::FAMILIES * 8) local_row[t] = pattern_local_row<EXT>(x, t);
    __syncthreads();
    int p0, p1;
    real_t w0, w1;
    pattern_phase<N_PHASES>(x, p0, p1, w0, w1);
    const int d = t % WIDE;
    for (int sq = t / WIDE; sq < 64; sq += blockDim.x / WIDE) {
        real_t sum = 0;
        for (int i = 0; i < P.over[sq]; i++) {
            const int s = P.slot[sq][i], f = P.family[s];
            const int sz = P.slots[f + 1] - P.slots[f];
            const int lr = local_row[f * 8 + P.symmetry[sq][i]];
            if constexpr (N_PHASES == 1) {
                const size_t at = size_t(P.fused[f]) + size_t(lr) * sz + (s - P.slots[f]);
                sum += fused[at * WIDE + d];
            } else {
                const int ways = P.rows[f + 1] - P.rows[f];
                const size_t base = size_t(P.fused[f]) * N_PHASES + (s - P.slots[f]);
                if (w0 > 0) sum += w0 * fused[(base + (size_t(p0) * ways + lr) * sz) * WIDE + d];
                if (w1 > 0) sum += w1 * fused[(base + (size_t(p1) * ways + lr) * sz) * WIDE + d];
            }
        }
        out[(size_t(blockIdx.x) * 64 + sq) * WIDE + d] = compute(sum * GRID_GAIN / P.over[sq]);
    }
}

// Direct forward lookup + matrix multiply from `table` and `matrices` (used in TRAIN so multi-phase
// or extended pattern tables don't have to materialize the full fused table every step). 256 threads/block.
template <int N_PHASES, bool EXT>
__global__ void k_patterns_ext_train(const Othello::Input* inputs, const real_t* __restrict__ table,
                                     const real_t* __restrict__ matrices, compute_t* __restrict__ out) {
    using PP = PhasePatterns<N_PHASES, EXT>;
    const auto& P = dev_patterns<EXT>();
    __shared__ typename PP::Found found;
    const Othello::Input x = inputs[blockIdx.x];
    int p0, p1;
    real_t w0, w1;
    pattern_phase<N_PHASES>(x, p0, p1, w0, w1);
    found.find(x, table, p0, p1, w0, w1);
    const int t = threadIdx.x, d = t % WIDE;
    for (int sq = t / WIDE; sq < 64; sq += blockDim.x / WIDE) {
        real_t sum = 0;
        for (int i = 0; i < P.over[sq]; i++) {
            const int s = P.slot[sq][i], f = P.family[s], sym = P.symmetry[sq][i];
            const real_t* row = found.numbers[f * 8 + sym];
            const real_t* mat = matrices + (s * WIDE + d) * WIDE;
#pragma unroll
            for (int e = 0; e < WIDE; e++) sum += mat[e] * row[e];
        }
        out[(size_t(blockIdx.x) * 64 + sq) * WIDE + d] = compute(sum * GRID_GAIN / P.over[sq]);
    }
}

// Deterministic backward using TABLE_UNITS fixed-point atomic accumulation into `gtable`,
// and per-block partial sums into `part` of shape (blocks, SLOTS, WIDE, WIDE). 256 threads.
template <int N_PHASES, bool EXT>
__global__ void k_patterns_ext_back(const Othello::Input* inputs, int count, const real_t* table,
                                    const real_t* __restrict__ matrices, const real_t* __restrict__ g,
                                    const compute_t* __restrict__ y, Norm norm, unsigned long long* gtable,
                                    real_t* part) {
    using PP = PhasePatterns<N_PHASES, EXT>;
    const auto& P = dev_patterns<EXT>();
    __shared__ typename PP::Found found;
    __shared__ real_t shared[64][WIDE];
    const int t = threadIdx.x, d = t / WIDE, e = t % WIDE;
    const Channel n(norm, e);
    real_t sums[PP::SLOTS] = {};
    const int from = blockIdx.x * PATTERN_BOARDS;
    for (int board = from; board < min(count, from + PATTERN_BOARDS); board++) {
        const Othello::Input x = inputs[board];
        int p0, p1;
        real_t w0, w1;
        pattern_phase<N_PHASES>(x, p0, p1, w0, w1);
        __syncthreads();
        found.find(x, table, p0, p1, w0, w1);
        for (int i = t; i < 64 * WIDE; i += blockDim.x) {
            const size_t at = size_t(board) * 64 * WIDE + i;
            shared[i / WIDE][e] = n.back(g[at], real(y[at])) * GRID_GAIN / P.over[i / WIDE];
        }
        __syncthreads();
        for (int s = 0; s < PP::SLOTS; s++) {
            real_t sum = 0;
#pragma unroll
            for (int k = 0; k < 8; k++)
                sum += shared[P.square[s][k]][d] * found.numbers[P.family[s] * 8 + k][e];
            sums[s] += sum;
        }
        for (int i = t / WIDE; i < PP::FAMILIES * 8; i += blockDim.x / WIDE) {
            const int f = i / 8, sym = i % 8;
            real_t sum = 0;
            for (int s = P.slots[f]; s < P.slots[f + 1]; s++)
#pragma unroll
                for (int o = 0; o < WIDE; o++)
                    sum += shared[P.square[s][sym]][o] * matrices[(s * WIDE + o) * WIDE + e];
            if constexpr (N_PHASES == 1) {
                const int r = P.rows[f] + found.local_row[i];
                atomicAdd(&gtable[r * WIDE + e], static_cast<unsigned long long>(llrint(sum * TABLE_UNITS)));
            } else {
                const int ways = P.rows[f + 1] - P.rows[f];
                const int base = P.rows[f] * N_PHASES;
                if (w0 > 0) {
                    const int r0 = base + p0 * ways + found.local_row[i];
                    atomicAdd(&gtable[r0 * WIDE + e], static_cast<unsigned long long>(llrint(w0 * sum * TABLE_UNITS)));
                }
                if (w1 > 0) {
                    const int r1 = base + p1 * ways + found.local_row[i];
                    atomicAdd(&gtable[r1 * WIDE + e], static_cast<unsigned long long>(llrint(w1 * sum * TABLE_UNITS)));
                }
            }
        }
    }
    for (int s = 0; s < PP::SLOTS; s++) part[(size_t(blockIdx.x) * PP::SLOTS + s) * WIDE * WIDE + t] = sums[s];
}

// ---------------------------------------------------------------------------
// 3. Cheap explicit bitboard feature planes (EXTRA_PLANES)
// ---------------------------------------------------------------------------
// When EXTRA_PLANES == false: 2 planes (me, opp) — identical to standard k_stem.
// When EXTRA_PLANES == true:  8 D4-equivariant bitboard planes computed in a few bitops:
//   0: mover's discs
//   1: opponent's discs
//   2: mover's legal moves
//   3: opponent's legal moves
//   4: mover's frontier discs (adjacent 8-way to an empty square)
//   5: opponent's frontier discs
//   6: mover's stable corner/edge discs (connected to own corner or on a full edge)
//   7: opponent's stable corner/edge discs

constexpr int EXTRA_PLANE_COUNT = 6;

template <bool EXTRA_PLANES>
constexpr int STEM_PLANES = EXTRA_PLANES ? (2 + EXTRA_PLANE_COUNT) : 2;

HD __forceinline__ uint64_t bb_step(uint64_t b, int d) {
    constexpr int BY[4] = {1, 7, 8, 9};
    constexpr uint64_t NOT_A = 0xfefefefefefefefeULL, NOT_H = 0x7f7f7f7f7f7f7f7fULL;
    constexpr uint64_t KEPT[8] = {NOT_A, NOT_H, ~0ULL, NOT_A, NOT_H, NOT_A, ~0ULL, NOT_H};
    return (d < 4 ? b << BY[d] : b >> BY[d - 4]) & KEPT[d];
}

HD __forceinline__ uint64_t bb_moves(uint64_t me, uint64_t opp) {
    uint64_t m = 0;
#ifdef __CUDA_ARCH__
#pragma unroll
#endif
    for (int d = 0; d < 8; d++) {
        uint64_t l = bb_step(me, d) & opp;
#ifdef __CUDA_ARCH__
#pragma unroll
#endif
        for (int i = 0; i < 5; i++) l |= bb_step(l, d) & opp;
        m |= bb_step(l, d);
    }
    return m & ~(me | opp);
}

HD __forceinline__ uint64_t bb_neighbors(uint64_t b) {
    constexpr uint64_t NOT_A = 0xfefefefefefefefeULL, NOT_H = 0x7f7f7f7f7f7f7f7fULL;
    const uint64_t lr = ((b << 1) & NOT_A) | ((b >> 1) & NOT_H);
    const uint64_t all = b | lr;
    return lr | (all << 8) | (all >> 8);
}

HD __forceinline__ uint64_t bb_stable_edges(uint64_t color, uint64_t occ) {
    constexpr uint64_t NOT_A = 0xfefefefefefefefeULL, NOT_H = 0x7f7f7f7f7f7f7f7fULL;
    constexpr uint64_t CORNERS = 0x8100000000000081ULL;
    constexpr uint64_t E_TOP = 0x00000000000000ffULL, E_BOT = 0xff00000000000000ULL;
    constexpr uint64_t E_LEFT = 0x0101010101010101ULL, E_RIGHT = 0x8080808080808080ULL;
    constexpr uint64_t TOP_BOT = E_TOP | E_BOT, LEFT_RIGHT = E_LEFT | E_RIGHT;
    const uint64_t tb_c = TOP_BOT & color, lr_c = LEFT_RIGHT & color;
    uint64_t hr = CORNERS & color, hl = hr, vd = hr, vu = hr;
#ifdef __CUDA_ARCH__
#pragma unroll
#endif
    for (int i = 0; i < 6; i++) {
        hr |= ((hr << 1) & NOT_A) & tb_c;
        hl |= ((hl >> 1) & NOT_H) & tb_c;
        vd |= (vd << 8) & lr_c;
        vu |= (vu >> 8) & lr_c;
    }
    uint64_t full = 0;
    if ((occ & E_TOP) == E_TOP) full |= E_TOP;
    if ((occ & E_BOT) == E_BOT) full |= E_BOT;
    if ((occ & E_LEFT) == E_LEFT) full |= E_LEFT;
    if ((occ & E_RIGHT) == E_RIGHT) full |= E_RIGHT;
    return hr | hl | vd | vu | (full & color);
}

template <bool EXTRA_PLANES>
HD __forceinline__ void build_stem_planes(const Othello::Input& x, uint64_t* planes) {
    planes[0] = x.me;
    planes[1] = x.opp;
    if constexpr (EXTRA_PLANES) {
        const uint64_t occ = x.me | x.opp;
        const uint64_t empty_nbr = bb_neighbors(~occ);
        planes[2] = bb_moves(x.me, x.opp);
        planes[3] = bb_moves(x.opp, x.me);
        planes[4] = x.me & empty_nbr;
        planes[5] = x.opp & empty_nbr;
        planes[6] = bb_stable_edges(x.me, occ);
        planes[7] = bb_stable_edges(x.opp, occ);
    }
}

// Generalized 3x3 stem convolution over STEM_PLANES<EXTRA_PLANES> bitboard planes.
template <int C, bool EXTRA_PLANES>
__global__ void k_stem_ext(const Othello::Input* inputs, const real_t* __restrict__ w, const real_t* near,
                           compute_t* __restrict__ out, real_t* part) {
    constexpr int PLANES = STEM_PLANES<EXTRA_PLANES>;
    constexpr int K = PLANES * 9;
    __shared__ uint64_t planes[PLANES];
    const int c = threadIdx.x;
    if (c == 0) build_stem_planes<EXTRA_PLANES>(inputs[blockIdx.x], planes);
    __syncthreads();
    const real_t* wc = w + c * K;
    out += size_t(blockIdx.x) * 64 * C + c;
    const real_t m = near[c];
    Sums sums;
    for (int sq = 0; sq < 64; sq++) {
        real_t v = 0;
        around(sq, [&](int i, int from) {
#pragma unroll
            for (int p = 0; p < PLANES; p++)
                if (planes[p] >> from & 1) v += wc[p * 9 + i];
        });
        out[sq * C] = compute(v);
        const real_t o = real(out[sq * C]) - m;
        sums.add(o, o * o);
    }
    sums.store(part, C);
}

// Backward pass for generalized stem + parity + orbits.
// Partial sums layout: (blocks, C, STEM_EXT) where STEM_EXT = PLANES * 9 + 1 + ORBITS.
template <bool EXTRA_PLANES>
constexpr int STEM_EXT_COUNT = STEM_PLANES<EXTRA_PLANES> * 9 + 1 + ORBITS;

template <int C, bool EXTRA_PLANES>
__global__ void k_start_back_ext(const Othello::Input* inputs, int count, int boards, const real_t* __restrict__ gx,
                                 const compute_t* __restrict__ y, Norm norm, real_t* part) {
    constexpr int PLANES = STEM_PLANES<EXTRA_PLANES>;
    constexpr int K = PLANES * 9;
    constexpr int TOTAL = STEM_EXT_COUNT<EXTRA_PLANES>;
    __shared__ uint64_t planes[PLANES];
    const int c = threadIdx.x;
    const Channel n(norm, c);
    real_t k[K] = {}, odd = 0, o[ORBITS] = {};
    for (int board = blockIdx.x * boards; board < min(count, int(blockIdx.x + 1) * boards); board++) {
        const Othello::Input x = inputs[board];
        __syncthreads();
        if (c == 0) build_stem_planes<EXTRA_PLANES>(x, planes);
        __syncthreads();
        real_t all = 0;
        for (int sq = 0; sq < 64; sq++) {
            const size_t at = (size_t(board) * 64 + sq) * C + c;
            const real_t whole = gx[at], g = n.back(whole, real(y[at]));
            all += whole, o[orbit(sq)] += whole;
            around(sq, [&](int i, int from) {
#pragma unroll
                for (int p = 0; p < PLANES; p++)
                    if (planes[p] >> from & 1) k[p * 9 + i] += g;
            });
        }
        odd += parity(x) * all;
    }
    part += (size_t(blockIdx.x) * C + c) * TOTAL;
#pragma unroll
    for (int i = 0; i < K; i++) part[i] = k[i];
    part[K] = odd;
    real_t all = 0;
#pragma unroll
    for (int i = 0; i < ORBITS; i++) all += o[i];
#pragma unroll
    for (int i = 0; i < ORBITS; i++) part[K + 1 + i] = o[i] - all * orbit_size(i) / 64;
}

template <int C, bool EXTRA_PLANES>
__global__ void k_stem_grads_ext(const real_t* sums, real_t* grads) {
    constexpr int K = STEM_PLANES<EXTRA_PLANES> * 9;
    constexpr int TOTAL = STEM_EXT_COUNT<EXTRA_PLANES>;
    const int c = threadIdx.x;
    sums += c * TOTAL;
    for (int i = 0; i < K; i++) grads[c * K + i] = sums[i];
    for (int i = K; i < TOTAL; i++) grads[i * C + c] = sums[i];
}

}  // namespace othello
