// The stem's pattern tables. A pattern is up to 9 squares, each the mover's, the other's or empty; a
// table has 16 numbers for each way to fill it. A pattern lies on the board in 8 ways, one a symmetry:
// each looks up its numbers, a matrix makes 16 for each of its squares from them, and a square gets the
// mean of what the patterns over it give, times GRID_GAIN. Then a normalization, a matrix to the trunk's
// channels, and another normalization.
#pragma once
#include "../shared.cuh"

namespace othello {
constexpr int FAMILIES = 8, SLOTS = 65;  // patterns, and the squares of all of them
constexpr int WIDE = 16;                 // numbers of a table's row, and those a square gets
constexpr int PATTERN_ROWS = 74358;
// The tables and matrices are all decayed. With only the second normalization, nothing kept the size of
// what goes into it: in a long run its variance fell to 4e-7, far below the 1e-5 that is added to it, and the
// patterns' signal faded. The first one holds that size, and this gain keeps its own input's variance large
constexpr real_t GRID_GAIN = 16;
struct Patterns {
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
    int slots[FAMILIES + 1], rows[FAMILIES + 1];  // where each pattern's squares and table start
    int fused[FAMILIES + 1];                      // where each pattern's pre-multiplied table starts, in WIDE rows
    uint8_t family[SLOTS];
    uint8_t square[SLOTS][8];  // where symmetry k puts each
    uint8_t over[64];          // how many lie on a square, and which: slot and symmetry
    uint8_t slot[64][16], symmetry[64][16];
    constexpr Patterns() : slots{}, rows{}, fused{}, family{}, square{}, over{}, slot{}, symmetry{} {
        for (int f = 0; f < FAMILIES; f++) {
            int ways = 1;
            for (int i = 0; i < SIZES[f]; i++) ways *= 3, family[slots[f] + i] = f;
            slots[f + 1] = slots[f] + SIZES[f], rows[f + 1] = rows[f] + ways;
            fused[f + 1] = fused[f] + ways * SIZES[f];
        }
        for (int s = 0; s < SLOTS; s++)
            for (int k = 0; k < 8; k++) {
                const int sq = square[s][k] = Othello::turn_action(CANONICAL[s], k);
                slot[sq][over[sq]] = s, symmetry[sq][over[sq]++] = k;
            }
    }
};
constexpr Patterns HOST_PATTERNS;
static_assert(HOST_PATTERNS.slots[FAMILIES] == SLOTS && HOST_PATTERNS.rows[FAMILIES] == PATTERN_ROWS);
constexpr size_t FUSED_SIZE = size_t(HOST_PATTERNS.fused[FAMILIES]) * WIDE;
__device__ constexpr Patterns PATTERNS;

// the table's row for pattern i / 8 as symmetry i % 8 lays it: base 3, its first square's digit the
// lowest, 0 for the mover's disc, 1 for the other's, 2 for none
__device__ __forceinline__ int pattern_row(const Othello::Input& x, int i) {
    int row = 0;
    for (int s = PATTERNS.slots[i / 8 + 1] - 1; s >= PATTERNS.slots[i / 8]; s--) {
        const int sq = PATTERNS.square[s][i % 8];
        row = row * 3 + (x.me >> sq & 1 ? 0 : x.opp >> sq & 1 ? 1 : 2);
    }
    return PATTERNS.rows[i / 8] + row;
}
// a board's rows and their numbers, to shared memory. 256 threads
struct Found {
    int row[FAMILIES * 8];
    real_t numbers[FAMILIES * 8][WIDE];
    __device__ __forceinline__ void find(const Othello::Input& x, const real_t* table) {
        const int t = threadIdx.x;
        if (t < FAMILIES * 8) row[t] = pattern_row(x, t);
        __syncthreads();
        for (int i = t; i < FAMILIES * 8 * WIDE; i += blockDim.x)
            numbers[i / WIDE][i % WIDE] = table[row[i / WIDE] * WIDE + i % WIDE];
        __syncthreads();
    }
};

// out is (boards, 64, WIDE), looked up from `fused` (each family's table * its squares' matrices). 256 threads
__global__ void k_patterns(const Othello::Input* inputs, const real_t* __restrict__ fused, compute_t* __restrict__ out) {
    __shared__ int local_row[FAMILIES * 8];
    const int t = threadIdx.x;
    if (t < FAMILIES * 8) local_row[t] = pattern_row(inputs[blockIdx.x], t) - PATTERNS.rows[t / 8];
    __syncthreads();
    const int d = t % WIDE;
    for (int sq = t / WIDE; sq < 64; sq += blockDim.x / WIDE) {
        real_t sum = 0;
        for (int i = 0; i < PATTERNS.over[sq]; i++) {
            const int s = PATTERNS.slot[sq][i], f = PATTERNS.family[s];
            const int sz = PATTERNS.slots[f + 1] - PATTERNS.slots[f];
            const int lr = local_row[f * 8 + PATTERNS.symmetry[sq][i]];
            const size_t at = size_t(PATTERNS.fused[f]) + size_t(lr) * sz + (s - PATTERNS.slots[f]);
            sum += fused[at * WIDE + d];
        }
        out[(size_t(blockIdx.x) * 64 + sq) * WIDE + d] = compute(sum * GRID_GAIN / PATTERNS.over[sq]);
    }
}

// Many boards add to a row of a table, in any order: as whole numbers of 2^-44, whose sum is the same
constexpr double TABLE_UNITS = 1ll << 44;
constexpr int PATTERN_BOARDS = 16;  // a block's
// from g, the gradient of k_patterns' output y normalized: the tables', and the matrices', (blocks, SLOTS,
// WIDE, WIDE) partial sums
__global__ void k_patterns_back(const Othello::Input* inputs, int count, const real_t* table,
                                const real_t* __restrict__ matrices, const real_t* __restrict__ g,
                                const compute_t* __restrict__ y, Norm norm, unsigned long long* gtable,
                                real_t* part) {
    __shared__ Found found;
    __shared__ real_t shared[64][WIDE];
    const int t = threadIdx.x, d = t / WIDE, e = t % WIDE;
    const Channel n(norm, e);
    real_t sums[SLOTS] = {};
    const int from = blockIdx.x * PATTERN_BOARDS;
    for (int board = from; board < min(count, from + PATTERN_BOARDS); board++) {
        __syncthreads();
        found.find(inputs[board], table);
        for (int i = t; i < 64 * WIDE; i += blockDim.x) {
            const size_t at = size_t(board) * 64 * WIDE + i;
            shared[i / WIDE][e] = n.back(g[at], real(y[at])) * GRID_GAIN / PATTERNS.over[i / WIDE];
        }
        __syncthreads();
        for (int s = 0; s < SLOTS; s++) {
            real_t sum = 0;
#pragma unroll
            for (int k = 0; k < 8; k++)
                sum += shared[PATTERNS.square[s][k]][d] * found.numbers[PATTERNS.family[s] * 8 + k][e];
            sums[s] += sum;
        }
        for (int i = t / WIDE; i < FAMILIES * 8; i += blockDim.x / WIDE) {
            real_t sum = 0;
            for (int s = PATTERNS.slots[i / 8]; s < PATTERNS.slots[i / 8 + 1]; s++)
#pragma unroll
                for (int o = 0; o < WIDE; o++)
                    sum += shared[PATTERNS.square[s][i % 8]][o] * matrices[(s * WIDE + o) * WIDE + e];
            atomicAdd(&gtable[found.row[i] * WIDE + e], static_cast<unsigned long long>(llrint(sum * TABLE_UNITS)));
        }
    }
    for (int s = 0; s < SLOTS; s++) part[(size_t(blockIdx.x) * SLOTS + s) * WIDE * WIDE + t] = sums[s];
}
__global__ void k_table_grads(const unsigned long long* gtable, int numbers, real_t* grads) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < numbers) grads[i] = static_cast<long long>(gtable[i]) / TABLE_UNITS;
}
}  // namespace othello
