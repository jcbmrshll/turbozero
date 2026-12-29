// What Othello's networks share: kernels that normalize, the stem, the heads over pooled features,
// and the matrix products. Feature maps are (boards, 64 squares, channels). Unless it says otherwise,
// a kernel's block takes a board and a thread a channel, down the squares.
#pragma once
#include "../../core/gpu.h"
#include "../../core/network.h"
#include "game.h"

namespace othello {
constexpr int HEAD = 32;    // channels of each of the heads' three convolutions, which run as one:
constexpr int HEADS = 96;   // the policy's, those pooled for the policy, those pooled for the value
constexpr int POOLED = 64;  // features pooled over the board: 32 means, then 32 maxima
constexpr int TAPS = 57;    // a filter's weights along the rays: its centre and 7 along each
constexpr int BACK_BOARDS = 4;  // boards a block takes in the kernels that sum the gradients of the
                                // filters' weights: fewer partial sums of so many weights

__device__ __forceinline__ real_t relu(real_t v) { return v > 0 ? v : real_t(0); }
template <class O>
__device__ __forceinline__ O to(real_t v) {
    if constexpr (std::is_same_v<O, real_t>) return v;
    else return compute(v);
}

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
    __device__ __forceinline__ void store(real_t* part, int channels, int c = threadIdx.x) const {
        part[(blockIdx.x * 2) * channels + c] = first;
        part[(blockIdx.x * 2 + 1) * channels + c] = second;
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

// y's sums around `near`, for its statistics. In this and the next ones a map may also be of one
// value a board and channel, as pooled features are: SQUARES is then 1
template <int K, class V = compute_t, int SQUARES = 64>
__global__ void k_sums(const V* __restrict__ y, const real_t* near, real_t* __restrict__ part) {
    const int c = threadIdx.x;
    y += size_t(blockIdx.x) * SQUARES * K + c;
    const real_t m = near[c];
    Sums sums;
#pragma unroll
    for (int sq = 0; sq < SQUARES; sq++) {
        const real_t v = real(y[sq * K]) - m;
        sums.add(v, v * v);
    }
    sums.store(part, K);
}

// A thread a channel: what applying a normalization takes. With `sums`, over `rows` squares around
// s.mean, s becomes the batch's statistics first
__global__ void k_norm(const real_t* sums, int channels, int rows, Statistics s, const real_t* scales,
                       const real_t* offsets, real_t epsilon, Norm norm) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    if (sums) {
        const real_t off = sums[c] / rows;
        s.mean[c] += off;
        s.var[c] = fmax(sums[channels + c] / rows - off * off, real_t(0));
    }
    norm.mean[c] = s.mean[c];
    norm.rsq[c] = 1 / sqrt(s.var[c] + epsilon);
    norm.scale[c] = norm.rsq[c] * scales[c];
    norm.offset[c] = offsets[c];
}

// y normalized (then through a ReLU)
template <int K, bool RELU, class V = compute_t, class O = compute_t, int SQUARES = 64>
__global__ void k_apply(const V* __restrict__ y, Norm norm, O* __restrict__ out) {
    const int c = threadIdx.x;
    const size_t at = size_t(blockIdx.x) * SQUARES * K + c;
    y += at, out += at;
    const Channel n(norm, c);
#pragma unroll
    for (int sq = 0; sq < SQUARES; sq++) {
        const real_t v = n.y(real(y[sq * K]));
        out[sq * K] = to<O>(RELU ? relu(v) : v);
    }
}

// A normalization's backward pass, first half: the sums of its output's gradient g, and of g * z.
// With RELU, g is that of the ReLU after it
template <int K, bool RELU, class G = compute_t, class V = compute_t, int SQUARES = 64>
__global__ void k_back_sums(const G* __restrict__ g, const V* __restrict__ y, Norm norm, real_t* __restrict__ part) {
    const int c = threadIdx.x;
    const size_t at = size_t(blockIdx.x) * SQUARES * K + c;
    g += at, y += at;
    const Channel n(norm, c);
    Sums sums;
#pragma unroll
    for (int sq = 0; sq < SQUARES; sq++) {
        const real_t v = real(y[sq * K]), gy = !RELU || n.y(v) > 0 ? real(g[sq * K]) : real_t(0);
        sums.add(gy, gy * n.z(v));
    }
    sums.store(part, K);
}
// from those, a thread a channel, its scales' and offsets' gradients
__global__ void k_norm_back(const real_t* sums, int channels, int rows, Norm norm, real_t* gscales,
                          real_t* goffsets) {
    const int c = threadIdx.x;
    goffsets[c] = sums[c];
    gscales[c] = sums[channels + c];
    norm.gmean[c] = sums[c] / rows;
    norm.gzmean[c] = sums[channels + c] / rows;
}
// its second half: y's gradient
template <int K, bool RELU, class G = compute_t, class V = compute_t, class O = compute_t, int SQUARES = 64>
__global__ void k_back_apply(const G* __restrict__ g, const V* __restrict__ y, Norm norm, O* __restrict__ out) {
    const int c = threadIdx.x;
    const size_t at = size_t(blockIdx.x) * SQUARES * K + c;
    g += at, y += at, out += at;
    const Channel n(norm, c);
#pragma unroll
    for (int sq = 0; sq < SQUARES; sq++) {
        const real_t v = real(y[sq * K]), gy = !RELU || n.y(v) > 0 ? real(g[sq * K]) : real_t(0);
        out[sq * K] = to<O>(n.back(gy, v));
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
template <int C>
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
// the pooled features; the pass's from those features alone. `weights` are the squares', (HEAD), then
// the pass's offset, then its weights, (POOLED)
__global__ void k_logits(const compute_t* __restrict__ y, Norm norm, const real_t* bias, const real_t* pooled,
                         const real_t* weights, real_t* logits) {
    const int board = blockIdx.x, a = threadIdx.x;
    real_t v = 0;
    if (a < Othello::PASS) {
        y += (size_t(board) * 64 + a) * HEADS;
#pragma unroll
        for (int c = 0; c < HEAD; c++)
            v += relu(Channel(norm, c).y(real(y[c])) + bias[board * HEAD + c]) * weights[c];
    } else {
        for (int i = 0; i < POOLED; i++) v += pooled[size_t(board) * 2 * POOLED + i] * weights[HEAD + 1 + i];
        v += weights[HEAD];
    }
    logits[size_t(board) * Othello::ACTIONS + a] = v;
}
// (boards, HEAD + 1) are the gradients of the squares' weights, then of the pass's offset
__global__ void k_logits_back(const compute_t* __restrict__ y, Norm norm, const real_t* bias, const real_t* weights,
                              const real_t* __restrict__ glogits, real_t* __restrict__ gy, real_t* gbias,
                              real_t* part) {
    const int c = threadIdx.x, board = blockIdx.x;
    const Channel n(norm, c);
    const real_t add = bias[board * HEAD + c], w = weights[c];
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

constexpr int TILE = 1024;  // boards
struct Tile {
    int board, boards, rows;  // the first board; how many boards, and squares
    size_t at;                // the first square
};
template <class F>
void tiles(int count, F each, int size = TILE) {
    for (int board = 0; board < count; board += size) {
        const int boards = std::min(size, count - board);
        each(Tile{board, boards, boards * 64, size_t(board) * 64});
    }
}

// Matrix products, and sums over the batch, which every pass of a network needs
class Layers {
  protected:
    static constexpr auto NO = CUBLAS_OP_N, TR = CUBLAS_OP_T;

    explicit Layers(size_t numbers) : reduced(device<real_t>(numbers)) {
        CHECK_BLAS(cublasCreate(&blas));
        CHECK_BLAS(cublasSetStream(blas, stream()));  // as in gemm.h
    }

    template <class T>
    static constexpr cudaDataType TYPE = sizeof(T) == 2 ? CUDA_R_16BF : sizeof(T) == 4 ? CUDA_R_32F : CUDA_R_64F;
    // out = a * b + add * out, in cuBLAS's order: columns first
    template <class T, class O>
    void product(cublasOperation_t op_a, cublasOperation_t op_b, int m, int n, int k, const T* a, int lda, const T* b,
                 int ldb, O* out, int ldo, real_t add = 0) {
        const real_t one = 1;
        CHECK_BLAS(cublasGemmEx(blas, op_a, op_b, m, n, k, &one, a, TYPE<T>, lda, b, TYPE<T>, ldb, &add, out,
                                TYPE<O>, ldo, sizeof(real_t) == 8 ? CUBLAS_COMPUTE_64F : CUBLAS_COMPUTE_32F,
                                CUBLAS_GEMM_DEFAULT));
    }

    // out = the sum of the `rows` rows, `width` wide: of 64 at a time, so always in the same order
    void reduce(const real_t* from, int rows, int width, real_t* out) {
        for (real_t* scratch = reduced;;) {
            const int left = blocks_of(rows, 64);
            real_t* to = left == 1 ? out : scratch;
            LAUNCH(dim3(blocks_of(width, 256), left), 256, k_reduce, from, rows, width, to);
            if (left == 1) return;
            from = to, scratch += size_t(left) * width, rows = left;
        }
    }

  private:
    cublasHandle_t blas;
    real_t* reduced;  // `numbers`: those of the reductions' first pass, and a few more
};
}  // namespace othello
