// The training step, as JAX computes it (core/training/train.py's Trainer.train_step with
// az_default_loss_fn): forward, loss, backward, AdamW. Matrix products are cuBLAS's; the
// rest are the kernels below.
//
// Feature maps are (squares, channels), a board's 64 squares together, so a 1x1 convolution
// is one matrix product. Convolutions take and give the compute type T, bfloat16 or float32,
// and everything between them is float32, as in JAX.
//
// A normalization needs its statistics over the whole batch before it can be applied, so
// each takes two passes: partial sums a thread block, then applied within the next kernel.
// Between two normalizations the step goes through the batch a tile of boards at a time,
// whose intermediate maps are small enough to stay in the GPU's 64 MB cache: its memory's
// bandwidth is what bounds the step.
// Sums are of partial sums in a fixed order, never atomics: a step gives the same bits
// every time.
#include "train.h"

#include <cuda_bf16.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <utility>

using bf16 = __nv_bfloat16;

void check_cuda(cudaError_t e, const char* what, const char* file, int line) {
    if (e == cudaSuccess) return;
    fprintf(stderr, "%s:%d: %s: %s\n", file, line, what, cudaGetErrorString(e));
    exit(1);
}
void check_blas(cublasStatus_t e, const char* what, const char* file, int line) {
    if (e == CUBLAS_STATUS_SUCCESS) return;
    fprintf(stderr, "%s:%d: %s: cuBLAS status %d\n", file, line, what, int(e));
    exit(1);
}

namespace {
constexpr int ROWS = 64;        // squares a thread block takes: a board
constexpr int BACK_BOARDS = 4;  // but the kernels that sum the filters' weights' gradients: fewer
                                // partial sums of so many weights

__device__ __forceinline__ float f(float v) { return v; }
__device__ __forceinline__ float f(bf16 v) { return __bfloat162float(v); }
template <class T> __device__ __forceinline__ T to(float v);
template <> __device__ __forceinline__ float to<float>(float v) { return v; }
template <> __device__ __forceinline__ bf16 to<bf16>(float v) { return __float2bfloat16(v); }
// v as it reads back from T
template <class T> __device__ __forceinline__ float round_to(float v) { return f(to<T>(v)); }
__device__ __forceinline__ float relu(float v) { return v > 0 ? v : 0.f; }

// the parameters in the compute type
template <class T>
__global__ void k_cast(const float* in, T* out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = to<T>(in[i]);
}

// What a normalization subtracts before it sums, its running mean (0 before any step): the
// variance then rounds as little as two passes would (azresnet.batch_norms)
__global__ void k_shift(const float* running, float debias, float* shift) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N::size) shift[i] = running[i] / debias;
}

// (blocks, 2, K): each block's sums of its rows' y - shift, and of their squares
template <class T, int K>
__global__ void k_stats(const T* __restrict__ y, const float* __restrict__ shift, float* __restrict__ part) {
    const int c = threadIdx.x;
    y += size_t(blockIdx.x) * ROWS * K + c;
    const float m = shift[c];
    float sum = 0, square = 0;
#pragma unroll
    for (int r = 0; r < ROWS; r++) {
        const float v = f(y[r * K]) - m;
        sum += v;
        square += v * v;
    }
    part[blockIdx.x * 2 * K + c] = sum;
    part[blockIdx.x * 2 * K + K + c] = square;
}

// a warp's sum of v
__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o; o >>= 1) v += __shfl_down_sync(0xffffffff, v, o);
    return v;
}

// out[row / 64, j] = the sum of 64 rows' part[row, j], j < width
__global__ void k_reduce(const float* __restrict__ part, int rows, int width, float* __restrict__ out) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x, from = blockIdx.y * 64;
    if (j >= width) return;
    float sum = 0;
#pragma unroll
    for (int i = 0; i < 64; i++)
        if (from + i < rows) sum += part[size_t(from + i) * width + j];
    out[size_t(blockIdx.y) * width + j] = sum;
}

// A thread a channel: the batch's mean and variance from k_stats' sums, the running averages
// moved, and the scale and offset the normalization multiplies by and adds
__global__ void k_norm(const float* sums, int channels, float count, const float* shift, const float* a,
                       const float* b, float* running_mean, float* running_var, float* mean, float* var,
                       float* rsq, float* scale, float* offset) {
    const int c = threadIdx.x;
    const float off = sums[c] / count, v = fmaxf(sums[channels + c] / count - off * off, 0.f), m = shift[c] + off;
    if (running_mean) {
        running_mean[c] = running_mean[c] * BN_MOMENTUM + m * (1 - BN_MOMENTUM);
        running_var[c] = running_var[c] * BN_MOMENTUM + v * (1 - BN_MOMENTUM);
    }
    mean[c] = m;
    var[c] = v;
    const float r = rsqrtf(v + BN_EPS);
    rsq[c] = r;
    scale[c] = r * a[c];
    offset[c] = b[c];
}

// y normalized (then through a ReLU)
template <class T, class O, int K, bool RELU>
__global__ void k_apply(const T* __restrict__ y, const float* __restrict__ mean, const float* __restrict__ scale,
                        const float* __restrict__ offset, O* __restrict__ out) {
    const int c = threadIdx.x;
    const size_t at = size_t(blockIdx.x) * ROWS * K + c;
    y += at, out += at;
    const float m = mean[c], s = scale[c], b = offset[c];
#pragma unroll
    for (int r = 0; r < ROWS; r++) {
        const float v = (f(y[r * K]) - m) * s + b;
        out[r * K] = to<O>(RELU ? relu(v) : v);
    }
}

// the trunk after the last block, and its statistics
template <class T>
__global__ void k_last_trunk(const float* __restrict__ x, const T* __restrict__ y, const float* __restrict__ mean,
                             const float* __restrict__ scale, const float* __restrict__ offset,
                             const float* __restrict__ shift, float* __restrict__ out, float* __restrict__ part) {
    const int c = threadIdx.x;
    const size_t at = size_t(blockIdx.x) * ROWS * C + c;
    x += at, y += at, out += at;
    const float m = mean[c], s = scale[c], b = offset[c], near = shift[c];
    float sum = 0, square = 0;
#pragma unroll
    for (int r = 0; r < ROWS; r++) {
        const float v = x[r * C] + ((f(y[r * C]) - m) * s + b), o = v - near;
        out[r * C] = v;
        sum += o;
        square += o * o;
    }
    part[blockIdx.x * 2 * C + c] = sum;
    part[blockIdx.x * 2 * C + C + c] = square;
}

// A normalization's backward pass, first half: each block's sums of the output's gradient g,
// and of g times the normalized y. With RELU, g comes from after the ReLU
template <class G, class T, int K, bool RELU>
__global__ void k_norm_back_sums(const G* __restrict__ g, const T* __restrict__ y, const float* __restrict__ mean,
                                 const float* __restrict__ rsq, const float* __restrict__ scale,
                                 const float* __restrict__ offset, float* __restrict__ part) {
    const int c = threadIdx.x;
    const size_t at = size_t(blockIdx.x) * ROWS * K + c;
    g += at, y += at;
    const float m = mean[c], r1 = rsq[c], s = scale[c], b = offset[c];
    float sum = 0, product = 0;
#pragma unroll
    for (int r = 0; r < ROWS; r++) {
        const float v = f(y[r * K]) - m;
        const float gr = !RELU || v * s + b > 0 ? f(g[r * K]) : 0.f;
        sum += gr;
        product += gr * (v * r1);
    }
    part[blockIdx.x * 2 * K + c] = sum;
    part[blockIdx.x * 2 * K + K + c] = product;
}

// from those sums over the blocks, the gradients of the scale and offset, and their means,
// which the second half takes off
__global__ void k_norm_back(const float* sums, int channels, float count, float* ga, float* gb, float* gmean,
                            float* gxmean) {
    const int c = threadIdx.x;
    gb[c] = sums[c];
    ga[c] = sums[channels + c];
    gmean[c] = sums[c] / count;
    gxmean[c] = sums[channels + c] / count;
}

// its second half: the gradient of y
template <class G, class T, class O, int K, bool RELU>
__global__ void k_norm_back_apply(const G* __restrict__ g, const T* __restrict__ y,
                                  const float* __restrict__ mean, const float* __restrict__ rsq,
                                  const float* __restrict__ scale, const float* __restrict__ offset,
                                  const float* __restrict__ gmean, const float* __restrict__ gxmean,
                                  O* __restrict__ out) {
    const int c = threadIdx.x;
    const size_t at = size_t(blockIdx.x) * ROWS * K + c;
    g += at, y += at, out += at;
    const float m = mean[c], r1 = rsq[c], s = scale[c], b = offset[c], gm = gmean[c], gxm = gxmean[c];
#pragma unroll
    for (int r = 0; r < ROWS; r++) {
        const float v = f(y[r * K]) - m;
        const float gr = !RELU || v * s + b > 0 ? f(g[r * K]) : 0.f;
        out[r * K] = to<O>(s * (gr - gm - v * r1 * gxm));
    }
}

// The stem: a 3x3 convolution of the two planes of discs, whose inputs are bits
template <class T>
__global__ void k_stem(const uint64_t* me, const uint64_t* opp, const T* w, const float* shift,
                       T* __restrict__ out, float* part) {
    const int c = threadIdx.x;
    float k[18];
#pragma unroll
    for (int i = 0; i < 18; i++) k[i] = f(w[c * 18 + i]);
    float sum = 0, square = 0;
    const int n = blockIdx.x;
    const uint64_t planes[2] = {me[n], opp[n]};
    for (int sq = 0; sq < 64; sq++) {
        float v = 0;
#pragma unroll
        for (int i = 0; i < 9; i++) {
            const int r = sq / 8 + i / 3 - 1, col = sq % 8 + i % 3 - 1;
            if (r < 0 || r > 7 || col < 0 || col > 7) continue;
            const int from = r * 8 + col;
            if (planes[0] >> from & 1) v += k[i];
            if (planes[1] >> from & 1) v += k[9 + i];
        }
        const T y = to<T>(v);
        out[size_t(n * 64 + sq) * C + c] = y;
        const float o = f(y) - shift[c];
        sum += o;
        square += o * o;
    }
    part[blockIdx.x * 2 * C + c] = sum;
    part[blockIdx.x * 2 * C + C + c] = square;
}

// from the trunk's gradient gx, back through the normalization, its weights' gradient: a
// block's partial sums (C, 18)
template <class T>
__global__ void k_stem_back(const uint64_t* me, const uint64_t* opp, const float* __restrict__ gx,
                            const T* __restrict__ y, const float* mean, const float* rsq, const float* scale,
                            const float* gmean, const float* gxmean, float* part) {
    const int c = threadIdx.x;
    const float m = mean[c], r1 = rsq[c], s = scale[c], gm = gmean[c], gxm = gxmean[c];
    float k[18] = {};
    for (int b = 0; b < BACK_BOARDS; b++) {
        const int n = blockIdx.x * BACK_BOARDS + b;
        const uint64_t planes[2] = {me[n], opp[n]};
        for (int sq = 0; sq < 64; sq++) {
            const size_t at = size_t(n * 64 + sq) * C + c;
            const float v = round_to<T>(s * (gx[at] - gm - (f(y[at]) - m) * r1 * gxm));
#pragma unroll
            for (int i = 0; i < 9; i++) {
                const int r = sq / 8 + i / 3 - 1, col = sq % 8 + i % 3 - 1;
                if (r < 0 || r > 7 || col < 0 || col > 7) continue;
                const int from = r * 8 + col;
                if (planes[0] >> from & 1) k[i] += v;
                if (planes[1] >> from & 1) k[9 + i] += v;
            }
        }
    }
#pragma unroll
    for (int i = 0; i < 18; i++) part[(size_t(blockIdx.x) * C + c) * 18 + i] = k[i];
}

// The depthwise filters. A thread takes one channel of a board, whole, in registers: every index below is a compile-time constant, so a filter is about 1,500
// multiply-adds in a row with no loads between them.
template <int SQ, int... T_>
__device__ __forceinline__ float filtered(const float* x, const float* w, std::integer_sequence<int, T_...>) {
    float v = 0;
    ((tapped(SQ, T_) >= 0 ? void(v += w[T_] * x[tapped(SQ, T_) < 0 ? 0 : tapped(SQ, T_)]) : void()), ...);
    return v;
}
// the transpose: what square SQ gives, by each tap, to the square that tap reads it for
constexpr HD int gave(int sq, int t) {
    const int r = sq / 8 - tap(t).dy, c = sq % 8 - tap(t).dx;
    return r >= 0 && r < 8 && c >= 0 && c < 8 ? r * 8 + c : -1;
}
template <int SQ, int... T_>
__device__ __forceinline__ float filtered_back(const float* g, const float* w, std::integer_sequence<int, T_...>) {
    float v = 0;
    ((gave(SQ, T_) >= 0 ? void(v += w[T_] * g[gave(SQ, T_) < 0 ? 0 : gave(SQ, T_)]) : void()), ...);
    return v;
}
template <int T_, int... SQ>
__device__ __forceinline__ float tap_gradient(const float* x, const float* g, std::integer_sequence<int, SQ...>) {
    float v = 0;
    ((tapped(SQ, T_) >= 0 ? void(v += g[SQ] * x[tapped(SQ, T_) < 0 ? 0 : tapped(SQ, T_)]) : void()), ...);
    return v;
}
using Taps = std::make_integer_sequence<int, TAPS>;
using Squares = std::make_integer_sequence<int, 64>;

template <class T, int... SQ>
__device__ __forceinline__ void filter_board(const float* x, const float* w, float shift, T* out, float& sum,
                                             float& square, std::integer_sequence<int, SQ...>) {
    auto one = [&](float v, int sq) {
        const T y = to<T>(v);
        out[sq * C] = y;
        const float o = f(y) - shift;
        sum += o;
        square += o * o;
    };
    (one(filtered<SQ>(x, w, Taps{}), SQ), ...);
}

// The trunk before a block, x: the one before (none before the first block) plus y normalized,
// the stem's or the last block's output. Then the block's filters of it, and their statistics
template <class T, bool FIRST>
__global__ void k_filter(const float* __restrict__ before, const T* __restrict__ y, const float* mean,
                         const float* scale, const float* offset, const T* w, const float* shift,
                         float* __restrict__ x, T* __restrict__ out, float* part) {
    const int c = threadIdx.x;
    float k[TAPS];
#pragma unroll
    for (int t = 0; t < TAPS; t++) k[t] = f(w[c * TAPS + t]);
    const float m = mean[c], s = scale[c], o = offset[c], near = shift[c];
    float sum = 0, square = 0;
    const size_t at = size_t(blockIdx.x) * 64 * C + c;
    float v[64];
#pragma unroll
    for (int sq = 0; sq < 64; sq++) {
        const float n = (f(y[at + sq * C]) - m) * s + o, trunk = FIRST ? n : before[at + sq * C] + n;
        x[at + sq * C] = trunk;
        v[sq] = round_to<T>(trunk);
    }
    filter_board<T>(v, k, near, out + at, sum, square, Squares{});
    part[blockIdx.x * 2 * C + c] = sum;
    part[blockIdx.x * 2 * C + C + c] = square;
}

template <class T, int... SQ>
__device__ __forceinline__ void back_board(const float* g, const float* w, float* gx, const T* below, float mean,
                                           float rsq, float& sum, float& product,
                                           std::integer_sequence<int, SQ...>) {
    auto one = [&](float v, int sq) {
        const float whole = gx[sq * C] + round_to<T>(v);
        gx[sq * C] = whole;
        sum += whole;
        product += whole * ((f(below[sq * C]) - mean) * rsq);
    };
    (one(filtered_back<SQ>(g, w, Taps{}), SQ), ...);
}
template <int... T_>
__device__ __forceinline__ void tap_gradients(const float* x, const float* g, float* k,
                                              std::integer_sequence<int, T_...>) {
    ((k[T_] += tap_gradient<T_>(x, g, Squares{})), ...);
}

// one normalization's arrays, for a kernel that takes two
struct Norm {
    const float *mean, *rsq, *scale, *offset, *gmean, *gxmean;
};

// The filters' backward pass, with the second half of the normalization after them: ge, that
// one's output's gradient, to the filters' output y's; from that, their input's added to the
// trunk's gx, and their weights' (a block's partial sums, tap_part). gx is then the gradient of
// the normalized output `below` that the trunk last added: that normalization's first half too
template <class T>
__global__ void k_filter_back(const float* __restrict__ x, const T* __restrict__ y, const T* __restrict__ ge,
                              const T* w, Norm norm, const T* __restrict__ below, Norm below_norm,
                              float* __restrict__ gx, float* __restrict__ tap_part, float* __restrict__ part) {
    const int c = threadIdx.x;
    const float m = norm.mean[c], r1 = norm.rsq[c], s = norm.scale[c], gm = norm.gmean[c], gxm = norm.gxmean[c];
    const float below_mean = below_norm.mean[c], below_rsq = below_norm.rsq[c];
    float k[TAPS] = {}, sum = 0, product = 0;
    for (int b = 0; b < BACK_BOARDS; b++) {
        const size_t at = size_t(blockIdx.x * BACK_BOARDS + b) * 64 * C + c;
        float g[64];
#pragma unroll
        for (int sq = 0; sq < 64; sq++)
            g[sq] = round_to<T>(s * (f(ge[at + sq * C]) - gm - (f(y[at + sq * C]) - m) * r1 * gxm));
        {
            float kw[TAPS];
#pragma unroll
            for (int t = 0; t < TAPS; t++) kw[t] = f(w[c * TAPS + t]);
            back_board<T>(g, kw, gx + at, below + at, below_mean, below_rsq, sum, product, Squares{});
        }
        float v[64];
#pragma unroll
        for (int sq = 0; sq < 64; sq++) v[sq] = round_to<T>(x[at + sq * C]);
        tap_gradients(v, g, k, Taps{});
    }
#pragma unroll
    for (int t = 0; t < TAPS; t++) tap_part[(size_t(blockIdx.x) * C + c) * TAPS + t] = k[t];
    part[blockIdx.x * 2 * C + c] = sum;
    part[blockIdx.x * 2 * C + C + c] = product;
}

// The heads. Channels 0 to 31 of their convolution's output are the policy's, 32 to 63 its
// pooled features', 64 to 95 the value's. This pools the last two over each board, ReLU'd:
// (boards, POOLED) means then maxima, and how many squares share each maximum.
template <class T>
__global__ void k_pool(const T* __restrict__ y, const float* mean, const float* scale, const float* offset,
                       float* ppool, float* vpool, uint8_t* pties, uint8_t* vties) {
    const int k = threadIdx.x % HEAD, value = threadIdx.x / HEAD, c = HEAD * (1 + value);
    const float m = mean[c + k], s = scale[c + k], o = offset[c + k];
    for (int b = 0; b < 1; b++) {
        const int n = blockIdx.x;
        const T* v = y + size_t(n) * 64 * HEADS + c + k;
        float sum = 0, most = 0;
        int ties = 0;
#pragma unroll
        for (int sq = 0; sq < 64; sq++) {
            const float r = relu((f(v[sq * HEADS]) - m) * s + o);
            sum += r;
            ties = r > most ? 1 : ties + (r == most);
            most = r > most ? r : most;
        }
        float* pool = (value ? vpool : ppool) + n * POOLED;
        pool[k] = sum / 64;
        pool[HEAD + k] = most;
        (value ? vties : pties)[n * HEAD + k] = ties;
    }
}

// each square's logit, from the policy channels, biased by the board's pooled features; and
// the pass's. A thread a square, and one for the pass
template <class T>
__global__ void k_logits(const T* __restrict__ y, const float* mean, const float* scale, const float* offset,
                         const float* bias, const float* square, const float* ppool, const float* pass_w,
                         const float* pass_b, float* logits) {
    const int n = blockIdx.x, sq = threadIdx.x;
    float v = 0;
    if (sq < 64) {
        const T* row = y + (size_t(n) * 64 + sq) * HEADS;
#pragma unroll
        for (int c = 0; c < HEAD; c++)
            v += relu((f(row[c]) - mean[c]) * scale[c] + offset[c] + bias[n * HEAD + c]) * square[c];
    } else {
        for (int c = 0; c < POOLED; c++) v += ppool[n * POOLED + c] * pass_w[c];
        v += *pass_b;
    }
    logits[n * ACTIONS + sq] = v;
}

// the hidden layer's offsets, a row a board, for the matrix product to add to
__global__ void k_tile(const float* row, float* out) { out[blockIdx.x * HIDDEN + threadIdx.x] = row[threadIdx.x]; }

// the value from the hidden layer before its ReLU: a warp a board
__global__ void k_value(const float* hid, const float* w, const float* b, float* values) {
    const int n = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x % 32;
    float v = 0;
#pragma unroll
    for (int c = lane; c < HIDDEN; c += 32) v += relu(hid[n * HIDDEN + c]) * w[c];
    v = warp_sum(v);
    if (!lane) values[n] = tanhf(v + *b);
}

// each board's losses, and their gradients, of the logits and of the value before its tanh
// (of the batch's mean). Illegal actions' logits are float32's least number, as JAX's
__global__ void k_loss(const float* logits, const float* values, const uint64_t* legal, const uint8_t* pass,
                       const float* policy, const float* target, int batch, float* glogits, float* gpass,
                       float* gvalue, float* part) {
    const int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= batch) return;
    const float* l = logits + size_t(n) * ACTIONS;
    const float* t = policy + size_t(n) * ACTIONS;
    auto allowed = [&](int a) { return a < 64 ? legal[n] >> a & 1 : uint64_t(pass[n]); };
    float most = -INFINITY;
    for (int a = 0; a < ACTIONS; a++)
        if (allowed(a)) most = fmaxf(most, l[a]);
    float total = 0;
    for (int a = 0; a < ACTIONS; a++)
        if (allowed(a)) total += expf(l[a] - most);
    const float log_total = logf(total);
    float loss = 0;
    for (int a = 0; a < ACTIONS; a++) {
        float g = 0;
        if (allowed(a)) {
            loss -= t[a] * (l[a] - most - log_total);
            g = (expf(l[a] - most) / total - t[a]) / batch;
        }
        if (a < 64) glogits[size_t(n) * 64 + a] = g;
        else gpass[n] = g;
    }
    const float v = values[n], off = v - target[n];
    gvalue[n] = off / batch * (1 - v * v);
    part[n * 2] = loss / batch;
    part[n * 2 + 1] = 0.5f * off * off / batch;
}

// (boards, HIDDEN) the gradient of the hidden layer before its ReLU, which hid then goes through
__global__ void k_value_back(float* hid, const float* w, const float* gvalue, float* gpre) {
    const int c = threadIdx.x, n = blockIdx.x;
    const float v = hid[n * HIDDEN + c];
    gpre[n * HIDDEN + c] = v > 0 ? gvalue[n] * w[c] : 0.f;
    hid[n * HIDDEN + c] = relu(v);
}

// the policy channels' backward pass: their part of g96, the bias's gradient, and a block's
// partial sums of the last convolution's weights'
template <class T>
__global__ void k_logits_back(const T* __restrict__ y, const float* mean, const float* scale,
                              const float* offset, const float* bias, const float* square,
                              const float* glogits, float* __restrict__ g96, float* gbias, float* part) {
    const int c = threadIdx.x;
    float gsquare = 0;
    for (int b = 0; b < 1; b++) {
        const int n = blockIdx.x;
        const float add = offset[c] + bias[n * HEAD + c];
        float sum = 0;
#pragma unroll
        for (int sq = 0; sq < 64; sq++) {
            const size_t at = (size_t(n) * 64 + sq) * HEADS + c;
            const float v = (f(y[at]) - mean[c]) * scale[c] + add, gl = glogits[n * 64 + sq];
            const float g = v > 0 ? gl * square[c] : 0.f;
            gsquare += gl * relu(v);
            g96[at] = g;
            sum += g;
        }
        gbias[n * HEAD + c] = sum;
    }
    part[blockIdx.x * HEAD + c] = gsquare;
}

// the pooled channels': a mean's gradient is shared by every square, a maximum's by those at it
template <class T>
__global__ void k_pool_back(const T* __restrict__ y, const float* mean, const float* scale, const float* offset,
                            const float* ppool, const float* vpool, const uint8_t* pties, const uint8_t* vties,
                            const float* gppool, const float* gvpool, float* __restrict__ g96) {
    const int k = threadIdx.x % HEAD, value = threadIdx.x / HEAD, c = HEAD * (1 + value) + k;
    const float m = mean[c], s = scale[c], o = offset[c];
    for (int b = 0; b < 1; b++) {
        const int n = blockIdx.x;
        const float* g = (value ? gvpool : gppool) + n * POOLED;
        const float most = (value ? vpool : ppool)[n * POOLED + HEAD + k];
        const float each = g[k] / 64, tied = g[HEAD + k] / (value ? vties : pties)[n * HEAD + k];
#pragma unroll
        for (int sq = 0; sq < 64; sq++) {
            const size_t at = (size_t(n) * 64 + sq) * HEADS + c;
            const float v = (f(y[at]) - m) * s + o;
            g96[at] = v > 0 ? each + (v == most ? tied : 0.f) : 0.f;
        }
    }
}

// AdamW as optax's, the decay for `decayed` parameters. flags: 1 decayed, 2 frozen
__global__ void k_adam(float* __restrict__ p, float* __restrict__ mu, float* __restrict__ nu,
                       const float* __restrict__ g, const uint8_t* flags, float lr, float wd, float debias1,
                       float debias2, float* part) {
    const int block = blockDim.x, i = blockIdx.x * block + threadIdx.x;
    __shared__ float squares[256];
    float square = 0;
    if (i < P::size) {
        const float gr = flags[i] & 2 ? 0.f : g[i];
        const float m = 0.9f * mu[i] + (1 - 0.9f) * gr, v = 0.999f * nu[i] + (1 - 0.999f) * gr * gr;
        mu[i] = m, nu[i] = v;
        float u = m / debias1 / (sqrtf(v / debias2) + 1e-8f);
        if (flags[i] & 1) u += wd * p[i];
        p[i] -= lr * u;
        square = gr * gr;
    }
    squares[threadIdx.x] = square;
    __syncthreads();
    if (threadIdx.x == 0) {
        float sum = 0;
        for (int j = 0; j < block; j++) sum += squares[j];
        part[blockIdx.x] = sum;
    }
}

// a gradient as the compute type holds it, as JAX's
template <class T>
__global__ void k_round(float* g, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) g[i] = round_to<T>(g[i]);
}

__global__ void k_losses(const float* sums, const float* squares, float* out) {
    out[0] = sums[0] + sums[1];
    out[1] = sums[0];
    out[2] = sums[1];
    out[3] = sqrtf(*squares);
}

// Welford's update of the batches' means (Trainer._norm_state)
__global__ void k_welford(const float* mean, const float* var, float n, float* wf_mean, float* wf_spread,
                          float* wf_var) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N::size) return;
    const float delta = mean[i] - wf_mean[i], m = wf_mean[i] + delta / n;
    wf_spread[i] += delta * (mean[i] - m);
    wf_mean[i] = m;
    wf_var[i] += var[i];
}
__global__ void k_welford_end(const float* wf_mean, const float* wf_spread, const float* wf_var, float n,
                              float* mean, float* var) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N::size) return;
    mean[i] = wf_mean[i];
    var[i] = fmaxf((wf_var[i] + wf_spread[i]) / n, 0.f);
}

// a batch from the buffer: action a of symmetry s's image is action symmetry[s][a]'s
__constant__ uint8_t symmetry[8][ACTIONS];

__global__ void k_gather(Positions from, const int* rows, const uint8_t* symmetries, int batch, Positions out) {
    const int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= batch) return;
    const int row = rows[n];
    const uint8_t* s = symmetry[symmetries[n]];
    const uint64_t me = from.me[row], opp = from.opp[row], legal = from.legal[row];
    uint64_t m = 0, o = 0, l = 0;
    for (int a = 0; a < 64; a++) {
        const int b = s[a];
        m |= (me >> b & 1) << a;
        o |= (opp >> b & 1) << a;
        l |= (legal >> b & 1) << a;
    }
    out.me[n] = m, out.opp[n] = o, out.legal[n] = l;
    out.pass[n] = from.pass[row];
    out.value[n] = from.value[row];
    const float* p = from.policy + size_t(row) * ACTIONS;
    for (int a = 0; a < ACTIONS; a++) out.policy[size_t(n) * ACTIONS + a] = p[s[a]];
}

// With profiling on, an event after each kernel and product, for profile_print
bool profiling = false;
std::vector<std::pair<const char*, cudaEvent_t>> marks;
void mark(const char* what) {
    if (!profiling) return;
    marks.push_back({what, nullptr});
    CHECK_CUDA(cudaEventCreate(&marks.back().second));
    CHECK_CUDA(cudaEventRecord(marks.back().second));
}

int blocks_of(int n, int size) { return (n + size - 1) / size; }
uint8_t* flags_ = nullptr;
}  // namespace

#define LAUNCH(blocks, threads, kernel, ...)                       \
    do {                                                           \
        kernel<<<(blocks), (threads)>>>(__VA_ARGS__);              \
        mark(#kernel);                                             \
        CHECK_CUDA(cudaPeekAtLastError());                         \
    } while (0)

void profile_start() {
    profiling = true;
    mark("start");
}
void profile_print() {
    CHECK_CUDA(cudaDeviceSynchronize());
    std::map<std::string, std::pair<float, int>> by_name;
    float total = 0;
    for (size_t i = 1; i < marks.size(); i++) {
        float ms;
        CHECK_CUDA(cudaEventElapsedTime(&ms, marks[i - 1].second, marks[i].second));
        auto& [sum, count] = by_name[marks[i].first];
        sum += ms, count++, total += ms;
    }
    std::vector<std::pair<float, std::string>> order;
    for (const auto& [name, v] : by_name) order.push_back({v.first, name});
    std::sort(order.rbegin(), order.rend());
    for (const auto& [ms, name] : order)
        printf("%8.3f ms %5.1f%%  %4d  %s\n", ms, 100 * ms / total, by_name[name].second, name.c_str());
    printf("%8.3f ms in all\n", total);
    for (auto& m : marks) cudaEventDestroy(m.second);
    marks.clear();
    profiling = false;
}

Positions Positions::allocate(size_t n) {
    return {device<uint64_t>(n), device<uint64_t>(n),        device<uint64_t>(n),
            device<uint8_t>(n),  device<float>(n * ACTIONS), device<float>(n)};
}

Trainer::Trainer(int batch_size, Type t, int tile)
    : TILE(std::min(tile, batch_size)), B(batch_size), S(batch_size * 64), type(t) {
    if (B % BACK_BOARDS) {
        fprintf(stderr, "a batch is a multiple of %d positions\n", BACK_BOARDS);
        exit(1);
    }
    CHECK_BLAS(cublasCreate(&blas));
    const size_t size = t == Type::bf16 ? 2 : 4;
    auto maps = [&](int channels) { return static_cast<void*>(device<uint8_t>(size * S * channels)); };
    params = device<float>(P::size), mu = device<float>(P::size), nu = device<float>(P::size);
    grads = device<float>(P::size);
    w = device<uint8_t>(size * P::size);
    running_mean = device<float>(N::size), running_var = device<float>(N::size);
    batch = Positions::allocate(B);
    for (int i = 0; i <= BLOCKS; i++) x[i] = device<float>(size_t(S) * C);
    for (int i = 0; i < BLOCKS; i++) d[i] = maps(C), h[i] = maps(H), q[i] = maps(C);
    stem = maps(C), hh = maps(HEADS), g64 = maps(C), g128 = maps(H);
    gx = device<float>(size_t(S) * C), g96 = device<float>(size_t(S) * HEADS);
    for (void** a : {&tile_a, &tile_b}) *a = device<uint8_t>(size * TILE * 64 * H);
    for (float** a : {&shift, &mean, &rsq, &scale, &offset, &gmean, &gxmean, &var, &wf_mean, &wf_spread, &wf_var})
        *a = device<float>(N::size);
    part = device<float>(size_t(B) * 2 * H + P::size);
    tap_part = device<float>(size_t(B / BACK_BOARDS) * C * TAPS);
    part2 = device<float>(4), sums = device<float>(2 * H);
    reduced = device<float>(size_t(blocks_of(B, 64) + 1) * C * TAPS);
    for (float** a : {&ppool, &vpool, &gppool, &gvpool}) *a = device<float>(size_t(B) * POOLED);
    pbias = device<float>(size_t(B) * HEAD), gbias = device<float>(size_t(B) * HEAD);
    hid = device<float>(size_t(B) * HIDDEN), gpre = device<float>(size_t(B) * HIDDEN);
    gpass = device<float>(B), gvalue = device<float>(B), values = device<float>(B);
    logits = device<float>(size_t(B) * ACTIONS), glogits = device<float>(size_t(B) * 64);
    pties = device<uint8_t>(size_t(B) * HEAD), vties = device<uint8_t>(size_t(B) * HEAD);
    losses = device<float>(SLOTS * 4);
    if (!flags_) {
        std::vector<uint8_t> flags(P::size);
        const Tensor* all;
        const int n = tensors(&all);
        for (int i = 0; i < n; i++)
            for (int j = 0; j < all[i].size; j++) flags[all[i].offset + j] = all[i].decayed | all[i].frozen << 1;
        flags_ = device<uint8_t>(P::size);
        to_device(flags_, flags.data(), P::size);
    }
}

// game.symmetry_actions: a transpose, or not, then 0 to 3 quarter turns (numpy.rot90)
void Trainer::set_symmetries() {
    uint8_t s[8][ACTIONS];
    for (int i = 0; i < 8; i++) {
        int g[8][8], t[8][8];
        for (int r = 0; r < 8; r++)
            for (int c = 0; c < 8; c++) g[r][c] = i >= 4 ? c * 8 + r : r * 8 + c;
        for (int turn = 0; turn < i % 4; turn++) {
            for (int r = 0; r < 8; r++)
                for (int c = 0; c < 8; c++) t[r][c] = g[c][7 - r];
            memcpy(g, t, sizeof g);
        }
        for (int a = 0; a < 64; a++) s[i][a] = g[a / 8][a % 8];
        s[i][64] = 64;
    }
    CHECK_CUDA(cudaMemcpyToSymbol(symmetry, s, sizeof s));
}

void Trainer::gather(const Positions& buffer, const int* rows, const uint8_t* symmetries) {
    LAUNCH(blocks_of(B, 64), 64, k_gather, buffer, rows, symmetries, B, batch);
}

template <class T>
void Trainer::gemm(cublasOperation_t a, cublasOperation_t b, int m, int n, int k, const T* A, int lda, const T* Bm,
                   int ldb, T* Cm, int ldc) {
    const float one = 1, zero = 0;
    const cudaDataType t = sizeof(T) == 2 ? CUDA_R_16BF : CUDA_R_32F;
    CHECK_BLAS(cublasGemmEx(blas, a, b, m, n, k, &one, A, t, lda, Bm, t, ldb, &zero, Cm, t, ldc,
                            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
    mark("cuBLAS, 1x1 convolutions");
}

// a 1x1 convolution's weights' gradient, a tile's added to those of the tiles before
template <class T>
void Trainer::weight_grads(int in, int out, const Tile& t, const T* x, const T* g, float* grad) {
    const float one = 1, beta = t.board ? 1 : 0;
    const cudaDataType type = sizeof(T) == 2 ? CUDA_R_16BF : CUDA_R_32F;
    CHECK_BLAS(cublasGemmEx(blas, CUBLAS_OP_N, CUBLAS_OP_T, in, out, t.rows, &one, x, type, in, g, type, out,
                            &beta, grad, CUDA_R_32F, in, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
    mark("cuBLAS, 1x1 convolutions' gradients");
}

void Trainer::sgemm(cublasOperation_t a, cublasOperation_t b, int m, int n, int k, const float* A, int lda,
                    const float* Bm, int ldb, float* Cm, int ldc, float beta) {
    const float one = 1;
    CHECK_BLAS(cublasSgemm(blas, a, b, m, n, k, &one, A, lda, Bm, ldb, &beta, Cm, ldc));
    mark("cuBLAS, linear layers");
}

void Trainer::start_forward(const float* weights) {
    weights_ = weights;
    if (type == Type::bf16) LAUNCH(blocks_of(P::size, 256), 256, k_cast<bf16>, weights, (bf16*)w, P::size);
    else LAUNCH(blocks_of(P::size, 256), 256, k_cast<float>, weights, (float*)w, P::size);
    const float debias = bn_steps ? 1 - powf(BN_MOMENTUM, float(bn_steps)) : 1.f;
    LAUNCH(blocks_of(N::size, 256), 256, k_shift, running_mean, debias, shift);
}

namespace {
// where each normalization's scale and offset are in the parameters
std::pair<int, int> affine_of(int at) {
    if (at == N::stem) return {P::stem_a, P::stem_b};
    if (at == N::final_) return {P::final_a, P::final_b};
    if (at == N::heads) return {P::heads_a, P::heads_b};
    for (int i = 0; i < BLOCKS; i++) {
        const int o = P::block(i);
        if (at == N::dw(i)) return {o + P::dw_a, o + P::dw_b};
        if (at == N::expand(i)) return {o + P::expand_a, o + P::expand_b};
        if (at == N::project(i)) return {o + P::project_a, o + P::project_b};
    }
    abort();
}
}  // namespace

// the sum of part's `rows` rows of `width`, to out
void Trainer::reduce(const float* rows_of, int rows, int width, float* out) {
    for (float* scratch = reduced; rows > 1; rows = blocks_of(rows, 64)) {
        float* to = rows <= 64 ? out : scratch;
        LAUNCH(dim3(blocks_of(width, 256), blocks_of(rows, 64)), 256, k_reduce, rows_of, rows, width, to);
        rows_of = to;
        scratch += size_t(blocks_of(rows, 64)) * width;
    }
}

void Trainer::norm_stats(int at, int channels) {
    const auto [a, b] = affine_of(at);
    const bool training = weights_ == params;
    reduce(part, B, 2 * channels, sums);
    LAUNCH(1, channels, k_norm, sums, channels, float(S), shift + at, weights_ + a, weights_ + b,
           training ? running_mean + at : nullptr, training ? running_var + at : nullptr, mean + at, var + at,
           rsq + at, scale + at, offset + at);
}

void Trainer::norm_grads(int at, int channels, int blocks) {
    const auto [a, b] = affine_of(at);
    reduce(part, blocks, 2 * channels, sums);
    LAUNCH(1, channels, k_norm_back, sums, channels, float(S), grads + a, grads + b, gmean + at, gxmean + at);
}

constexpr auto NO = CUBLAS_OP_N, TR = CUBLAS_OP_T;

template <class F>
void Trainer::tiles(F each) {
    for (int board = 0; board < B; board += TILE) {
        const int boards = std::min(TILE, B - board);
        each(Tile{board, boards, boards * 64, size_t(board) * 64});
    }
}

// Kept for the backward pass: x[i] the trunk before block i; d[i] that filtered; h[i] that
// normalized and expanded; q[i] that normalized, ReLU'd and projected
template <class T>
void Trainer::forward(const float* weights, bool heads) {
    start_forward(weights);
    const int blocks = B;
    const T* wt = static_cast<T*>(w);
    T *ta = (T*)tile_a, *tb = (T*)tile_b;
    LAUNCH(blocks, C, k_stem<T>, batch.me, batch.opp, wt + P::stem, shift + N::stem, (T*)stem, part);
    norm_stats(N::stem, C);
    for (int i = 0; i < BLOCKS; i++) {
        const int o = P::block(i), n1 = N::dw(i), n2 = N::expand(i), n3 = N::project(i);
        T *dt = (T*)d[i], *ht = (T*)h[i], *qt = (T*)q[i];
        if (i == 0) {
            LAUNCH(blocks, C, (k_filter<T, true>), nullptr, (T*)stem, mean, scale, offset, wt + o + P::dw,
                   shift + n1, x[0], dt, part);
        } else {
            const int n0 = N::project(i - 1);
            LAUNCH(blocks, C, (k_filter<T, false>), x[i - 1], (T*)q[i - 1], mean + n0, scale + n0, offset + n0,
                   wt + o + P::dw, shift + n1, x[i], dt, part);
        }
        norm_stats(n1, C);
        tiles([&](const Tile& t) {
            LAUNCH(t.boards, C, (k_apply<T, T, C, false>), dt + t.at * C, mean + n1, scale + n1, offset + n1, ta);
            gemm<T>(TR, NO, H, t.rows, C, wt + o + P::expand, C, ta, C, ht + t.at * H, H);
            LAUNCH(t.boards, H, (k_stats<T, H>), ht + t.at * H, shift + n2, part_of(t, H));
        });
        norm_stats(n2, H);
        tiles([&](const Tile& t) {
            LAUNCH(t.boards, H, (k_apply<T, T, H, true>), ht + t.at * H, mean + n2, scale + n2, offset + n2, tb);
            gemm<T>(TR, NO, C, t.rows, H, wt + o + P::project, H, tb, H, qt + t.at * C, C);
            LAUNCH(t.boards, C, (k_stats<T, C>), qt + t.at * C, shift + n3, part_of(t, C));
        });
        norm_stats(n3, C);
    }
    const int n0 = N::project(BLOCKS - 1), n1 = N::final_;
    LAUNCH(blocks, C, k_last_trunk<T>, x[BLOCKS - 1], (T*)q[BLOCKS - 1], mean + n0, scale + n0, offset + n0,
           shift + n1, x[BLOCKS], part);
    norm_stats(n1, C);
    tiles([&](const Tile& t) {
        LAUNCH(t.boards, C, (k_apply<float, T, C, true>), x[BLOCKS] + t.at * C, mean + n1, scale + n1, offset + n1,
               ta);
        gemm<T>(TR, NO, HEADS, t.rows, C, wt + P::heads, C, ta, C, (T*)hh + t.at * HEADS, HEADS);
        LAUNCH(t.boards, HEADS, (k_stats<T, HEADS>), (T*)hh + t.at * HEADS, shift + N::heads, part_of(t, HEADS));
    });
    norm_stats(N::heads, HEADS);
    if (!heads) return;

    const float *m = mean + N::heads, *s = scale + N::heads, *b = offset + N::heads;
    LAUNCH(blocks, 2 * HEAD, k_pool<T>, (T*)hh, m, s, b, ppool, vpool, pties, vties);
    sgemm(TR, NO, HEAD, B, POOLED, weights + P::pool_linear, POOLED, ppool, POOLED, pbias, HEAD);
    LAUNCH(B, ACTIONS, k_logits<T>, (T*)hh, m, s, b, pbias, weights + P::square, ppool, weights + P::pass_w,
           weights + P::pass_b, logits);
    LAUNCH(B, HIDDEN, k_tile, weights + P::hidden_b, hid);
    sgemm(TR, NO, HIDDEN, B, POOLED, weights + P::hidden_w, POOLED, vpool, POOLED, hid, HIDDEN, 1);
    LAUNCH(blocks_of(B, 4), 128, k_value, hid, weights + P::value_w, weights + P::value_b, values);
}

template <class T>
void Trainer::backward() {
    const float* weights = weights_;
    const T* wt = static_cast<T*>(w);
    T *ta = (T*)tile_a, *tb = (T*)tile_b, *ga = (T*)g64, *gb = (T*)g128;
    const float *m = mean + N::heads, *s = scale + N::heads, *b = offset + N::heads;

    // the value head
    LAUNCH(B, HIDDEN, k_value_back, hid, weights + P::value_w, gvalue, gpre);
    sgemm(NO, NO, HIDDEN, 1, B, hid, HIDDEN, gvalue, B, grads + P::value_w, HIDDEN);
    reduce(gvalue, B, 1, grads + P::value_b);
    sgemm(NO, TR, POOLED, HIDDEN, B, vpool, POOLED, gpre, HIDDEN, grads + P::hidden_w, POOLED);
    reduce(gpre, B, HIDDEN, grads + P::hidden_b);
    sgemm(NO, NO, POOLED, B, HIDDEN, weights + P::hidden_w, POOLED, gpre, HIDDEN, gvpool, POOLED);

    // the policy head, to the gradient of the heads' convolution's output normalized
    tiles([&](const Tile& t) {
        const int p = t.board * POOLED, one = t.board * HEAD;
        const T* y = (T*)hh + t.at * HEADS;
        float* g = g96 + t.at * HEADS;
        LAUNCH(t.boards, HEAD, k_logits_back<T>, y, m, s, b, pbias + one, weights + P::square,
               glogits + t.at, g, gbias + one, tap_part + t.board * HEAD);
        sgemm(NO, NO, POOLED, t.boards, HEAD, weights + P::pool_linear, POOLED, gbias + one, HEAD, gppool + p,
              POOLED);
        sgemm(NO, NO, POOLED, t.boards, 1, weights + P::pass_w, POOLED, gpass + t.board, 1, gppool + p, POOLED, 1);
        LAUNCH(t.boards, 2 * HEAD, k_pool_back<T>, y, m, s, b, ppool + p, vpool + p, pties + one, vties + one,
               gppool + p, gvpool + p, g);
        LAUNCH(t.boards, HEADS, (k_norm_back_sums<float, T, HEADS, false>), g, y, m, rsq + N::heads, s, b,
               part_of(t, HEADS));
    });
    reduce(tap_part, B, HEAD, grads + P::square);
    sgemm(NO, TR, POOLED, HEAD, B, ppool, POOLED, gbias, HEAD, grads + P::pool_linear, POOLED);
    sgemm(NO, NO, POOLED, 1, B, ppool, POOLED, gpass, B, grads + P::pass_w, POOLED);
    reduce(gpass, B, 1, grads + P::pass_b);
    norm_grads(N::heads, HEADS, B);

    // the heads' convolution and the final normalization
    const int nf = N::final_;
    tiles([&](const Tile& t) {
        const float* xt = x[BLOCKS] + t.at * C;
        LAUNCH(t.boards, HEADS, (k_norm_back_apply<float, T, T, HEADS, false>), g96 + t.at * HEADS,
               (T*)hh + t.at * HEADS, m, rsq + N::heads, s, b, gmean + N::heads, gxmean + N::heads, tb);
        LAUNCH(t.boards, C, (k_apply<float, T, C, true>), xt, mean + nf, scale + nf, offset + nf, ta);
        weight_grads<T>(C, HEADS, t, ta, tb, grads + P::heads);
        gemm<T>(NO, NO, C, t.rows, HEADS, wt + P::heads, C, tb, HEADS, ga + t.at * C, C);
        LAUNCH(t.boards, C, (k_norm_back_sums<T, float, C, true>), ga + t.at * C, xt, mean + nf, rsq + nf,
               scale + nf, offset + nf, part_of(t, C));
    });
    norm_grads(nf, C, B);
    int n3 = N::project(BLOCKS - 1);
    tiles([&](const Tile& t) {
        LAUNCH(t.boards, C, (k_norm_back_apply<T, float, float, C, true>), ga + t.at * C, x[BLOCKS] + t.at * C,
               mean + nf, rsq + nf, scale + nf, offset + nf, gmean + nf, gxmean + nf, gx + t.at * C);
        LAUNCH(t.boards, C, (k_norm_back_sums<float, T, C, false>), gx + t.at * C, (T*)q[BLOCKS - 1] + t.at * C,
               mean + n3, rsq + n3, scale + n3, offset + n3, part_of(t, C));
    });
    norm_grads(n3, C, B);
    const int back = B / BACK_BOARDS;
    auto norm = [&](int at) { return Norm{mean + at, rsq + at, scale + at, offset + at, gmean + at, gxmean + at}; };

    for (int i = BLOCKS - 1; i >= 0; i--) {
        const int o = P::block(i), n1 = N::dw(i), n2 = N::expand(i);
        const T *dt = (T*)d[i], *ht = (T*)h[i], *qt = (T*)q[i];
        tiles([&](const Tile& t) {
            LAUNCH(t.boards, C, (k_norm_back_apply<float, T, T, C, false>), gx + t.at * C, qt + t.at * C,
                   mean + n3, rsq + n3, scale + n3, offset + n3, gmean + n3, gxmean + n3, ta);
            LAUNCH(t.boards, H, (k_apply<T, T, H, true>), ht + t.at * H, mean + n2, scale + n2, offset + n2, tb);
            weight_grads<T>(H, C, t, tb, ta, grads + o + P::project);
            gemm<T>(NO, NO, H, t.rows, C, wt + o + P::project, H, ta, C, gb + t.at * H, H);
            LAUNCH(t.boards, H, (k_norm_back_sums<T, T, H, true>), gb + t.at * H, ht + t.at * H, mean + n2,
                   rsq + n2, scale + n2, offset + n2, part_of(t, H));
        });
        norm_grads(n2, H, B);
        tiles([&](const Tile& t) {
            LAUNCH(t.boards, H, (k_norm_back_apply<T, T, T, H, true>), gb + t.at * H, ht + t.at * H, mean + n2,
                   rsq + n2, scale + n2, offset + n2, gmean + n2, gxmean + n2, tb);
            LAUNCH(t.boards, C, (k_apply<T, T, C, false>), dt + t.at * C, mean + n1, scale + n1, offset + n1, ta);
            weight_grads<T>(C, H, t, ta, tb, grads + o + P::expand);
            gemm<T>(NO, NO, C, t.rows, H, wt + o + P::expand, C, tb, H, ga + t.at * C, C);
            LAUNCH(t.boards, C, (k_norm_back_sums<T, T, C, false>), ga + t.at * C, dt + t.at * C, mean + n1,
                   rsq + n1, scale + n1, offset + n1, part_of(t, C));
        });
        norm_grads(n1, C, B);
        const int below = i ? N::project(i - 1) : N::stem;
        LAUNCH(back, C, k_filter_back<T>, x[i], dt, ga, wt + o + P::dw, norm(n1), (T*)(i ? q[i - 1] : stem),
               norm(below), gx, tap_part, part);
        reduce(tap_part, back, C * TAPS, grads + o + P::dw);
        norm_grads(below, C, back);
        n3 = below;
    }
    LAUNCH(back, C, k_stem_back<T>, batch.me, batch.opp, gx, (T*)stem, mean, rsq, scale, gmean, gxmean, tap_part);
    reduce(tap_part, back, C * 18, grads + P::stem);

    auto round = [&](int at, int n) { LAUNCH(blocks_of(n, 256), 256, k_round<T>, grads + at, n); };
    round(P::heads, HEADS * C);
    for (int i = 0; i < BLOCKS; i++) round(P::block(i) + P::expand, H * C), round(P::block(i) + P::project, C * H);
}

void Trainer::forward_backward() {
    if (type == Type::bf16) forward<bf16>(params, true);
    else forward<float>(params, true);
    bn_steps++;
    LAUNCH(blocks_of(B, 64), 64, k_loss, logits, values, batch.legal, batch.pass, batch.policy, batch.value, B,
           glogits, gpass, gvalue, part);
    reduce(part, B, 2, part2);
    if (type == Type::bf16) backward<bf16>();
    else backward<float>();
}

void Trainer::step(int slot) {
    forward_backward();
    adam_steps++;
    const float debias1 = 1 - pow(0.9, double(adam_steps)), debias2 = 1 - pow(0.999, double(adam_steps));
    const int blocks = blocks_of(P::size, 256);
    LAUNCH(blocks, 256, k_adam, params, mu, nu, grads, flags_, lr, weight_decay, debias1, debias2, part);
    reduce(part, blocks, 1, part2 + 2);
    LAUNCH(1, 1, k_losses, part2, part2 + 2, losses + size_t(slot % SLOTS) * 4);
}

std::vector<Losses> Trainer::read_losses(int n) {
    std::vector<Losses> v(n);
    CHECK_CUDA(cudaMemcpy(v.data(), losses, n * sizeof(Losses), cudaMemcpyDeviceToHost));
    return v;
}

void Trainer::norm_start(const float* weights) {
    weights_ = weights;
    wf_n = 0;
    for (float* a : {wf_mean, wf_spread, wf_var}) CHECK_CUDA(cudaMemset(a, 0, N::size * sizeof(float)));
}

void Trainer::norm_add() {
    if (type == Type::bf16) forward<bf16>(weights_, false);
    else forward<float>(weights_, false);
    LAUNCH(blocks_of(N::size, 256), 256, k_welford, mean, var, float(++wf_n), wf_mean, wf_spread, wf_var);
}

void Trainer::norm_finish(float* m, float* v) {
    LAUNCH(blocks_of(N::size, 256), 256, k_welford_end, wf_mean, wf_spread, wf_var, float(wf_n), m, v);
}
