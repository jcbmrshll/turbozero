// AlphaZero's residual network for Connect Four: a 3x3 convolution, BLOCKS blocks of two more, and
// the policy's and the value's layers. A normalization and a ReLU follow each convolution; a block
// adds its input before its last ReLU.
//
// Feature maps are (rows, channels), a position's 42 squares being 42 rows. A 3x3 convolution copies
// the 9 squares around each square side by side, 9 * channels numbers a row, and is then one matrix
// product, which gemm.h does well. Its backward pass is two more: the weights' gradient, and the
// input's, which is the same convolution with the weights turned round.
//
// For another board, change the squares and what k_stem_taps reads; for other heads, dense layers.
#pragma once
#include <algorithm>

#include "../../core/gemm.h"
#include "../../core/gpu.h"
#include "../../core/network.h"
#include "game.h"

namespace connect_four {
constexpr int COLUMNS = ConnectFour::COLUMNS, ROWS = ConnectFour::ROWS, SQUARES = ConnectFour::SQUARES;
constexpr int TAPS = 9;     // squares a convolution reads for one: tap / 3 - 1 rows on, tap % 3 - 1 columns
constexpr int PLANES = 2;   // of the input: whether the player to move has a disc there, and the other
constexpr int HEAD = 4;     // channels of the last convolution, which both heads read whole
constexpr int FEATURES = HEAD * SQUARES, HIDDEN = 256;

// the square that tap `t` reads for `square`, or -1 past the edge
HD constexpr int tapped(int square, int t) {
    const int row = square / COLUMNS + t / 3 - 1, column = square % COLUMNS + t % 3 - 1;
    return row < 0 || row >= ROWS || column < 0 || column >= COLUMNS ? -1 : row * COLUMNS + column;
}

// ---- convolutions ----
static __global__ void k_to_compute(const real_t* in, int size, compute_t* out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < size) out[i] = compute(in[i]);
}

// weights (OUT, TAPS, IN) as (IN, TAPS, OUT), each tap the opposite one. A block an input channel
template <int IN, int OUT>
__global__ void k_turn_round(const compute_t* __restrict__ w, compute_t* __restrict__ turned) {
    const int in = blockIdx.x, out = threadIdx.x;
    for (int t = 0; t < TAPS; t++) turned[(in * TAPS + t) * OUT + out] = w[(out * TAPS + TAPS - 1 - t) * IN + in];
}

// The squares around each square, (rows, TAPS, C), a block a position. The CPU has its own version, as
// 8 bytes a thread took it nearly as long as the network's matrix products
#ifdef __CUDACC__
template <int C>
constexpr int AROUND_THREADS = TAPS * C * sizeof(compute_t) / 8;  // each copies 8 bytes of a tap
template <int C>
__global__ void k_around(const compute_t* __restrict__ x, compute_t* __restrict__ around) {
    constexpr int WORDS = C * sizeof(compute_t) / 8;
    const int t = threadIdx.x / WORDS, word = threadIdx.x % WORDS;
    const uint64_t* from = reinterpret_cast<const uint64_t*>(x + size_t(blockIdx.x) * SQUARES * C) + word;
    uint64_t* to = reinterpret_cast<uint64_t*>(around + size_t(blockIdx.x) * SQUARES * TAPS * C) + threadIdx.x;
    for (int s = 0; s < SQUARES; s++) {
        const int at = tapped(s, t);
        to[s * TAPS * WORDS] = at < 0 ? 0 : from[at * WORDS];
    }
}
#else
template <int C>
constexpr int AROUND_THREADS = 1;
template <int C>
void k_around(const compute_t* x, compute_t* around) {
    x += size_t(blockIdx.x) * SQUARES * C, around += size_t(blockIdx.x) * SQUARES * TAPS * C;
    for (int s = 0; s < SQUARES; s++)
        for (int t = 0; t < TAPS; t++, around += C) {
            const int at = tapped(s, t);
            if (at < 0) std::fill_n(around, C, 0);
            else std::copy_n(x + at * C, C, around);
        }
}
#endif
// the same of the input's planes, (rows, TAPS, PLANES)
static __global__ void k_input_around(const ConnectFour::Input* x, compute_t* around) {
    const int n = blockIdx.x, t = threadIdx.x / PLANES, plane = threadIdx.x % PLANES;
    const uint64_t discs = plane ? x[n].opp : x[n].me;
    for (int s = 0; s < SQUARES; s++) {
        const int at = tapped(s, t);
        const bool disc = at >= 0 && discs >> ConnectFour::bit(at / COLUMNS, at % COLUMNS) & 1;
        around[(size_t(n) * SQUARES + s) * TAPS * PLANES + threadIdx.x] = compute(disc);
    }
}

// ---- normalizations: a thread a channel ----
struct Norm {  // a normalization's arrays, a number a channel
    const real_t *mean, *var, *scale, *offset;
};
struct Channel {  // a thread's of them
    real_t mean, rsq, scale, offset;
    __device__ Channel(const Norm& n, int c)
        : mean(n.mean[c]), rsq(1 / sqrt(n.var[c] + real_t(1e-5))), scale(n.scale[c]), offset(n.offset[c]) {}
    __device__ real_t z(compute_t y) const { return (real(y) - mean) * rsq; }
};

// Sums over the batch are of a position's squares, then of the positions (sum_rows), in a fixed order:
// the same bits every time. parts is (positions, 2, C)

// y less the running mean, which loses little to rounding, and its square
template <int C>
__global__ void k_sums(const compute_t* __restrict__ y, const real_t* near, real_t* __restrict__ parts) {
    const int c = threadIdx.x;
    const real_t m = near[c];
    y += size_t(blockIdx.x) * SQUARES * C + c;
    real_t sum = 0, square = 0;
#pragma unroll
    for (int s = 0; s < SQUARES; s++) {
        const real_t v = real(y[s * C]) - m;
        sum += v, square += v * v;
    }
    parts += size_t(blockIdx.x) * 2 * C + c;
    parts[0] = sum, parts[C] = square;
}
template <int C>
__global__ void k_statistics(const real_t* sums, int rows, real_t* mean, real_t* var) {
    const int c = threadIdx.x;
    const real_t off = sums[c] / rows;
    mean[c] += off, var[c] = fmax(sums[C + c] / rows - off * off, real_t(0));
}

// out = relu(y normalized + skip), a block a position; skip may be null
template <int C, class T>
__global__ void k_normalize(const compute_t* __restrict__ y, Norm norm, const compute_t* __restrict__ skip,
                            T* __restrict__ out) {
    const Channel c(norm, threadIdx.x);
    for (int s = 0; s < SQUARES; s++) {
        const size_t i = (size_t(blockIdx.x) * SQUARES + s) * C + threadIdx.x;
        real_t v = c.z(y[i]) * c.scale + c.offset;
        if (skip) v += real(skip[i]);
        v = fmax(v, real_t(0));
        if constexpr (std::is_same_v<T, real_t>) out[i] = v;
        else out[i] = compute(v);
    }
}

// Back through k_normalize. First g, the gradient of its `out`, goes back through the ReLU, in
// place, and is summed: the offset's gradient, and by z, the scale's
template <int C, class T>
__global__ void k_back_sums(real_t* __restrict__ g, const T* __restrict__ out, const compute_t* __restrict__ y,
                            Norm norm, real_t* __restrict__ parts) {
    const Channel c(norm, threadIdx.x);
    const size_t at = size_t(blockIdx.x) * SQUARES * C + threadIdx.x;
    g += at, out += at, y += at;
    real_t sum = 0, product = 0;
#pragma unroll
    for (int s = 0; s < SQUARES; s++) {
        const real_t v = real(out[s * C]) > 0 ? g[s * C] : real_t(0);
        g[s * C] = v;
        sum += v, product += v * c.z(y[s * C]);
    }
    parts += size_t(blockIdx.x) * 2 * C + threadIdx.x;
    parts[0] = sum, parts[C] = product;
}
template <int C>
__global__ void k_back_totals(const real_t* sums, real_t* offset_grad, real_t* scale_grad) {
    offset_grad[threadIdx.x] = sums[threadIdx.x], scale_grad[threadIdx.x] = sums[C + threadIdx.x];
}
// Then y's gradient: each y also moves the mean and the variance, which the sums above pay for
template <int C>
__global__ void k_back_normalize(const real_t* __restrict__ g, const compute_t* __restrict__ y, Norm norm, int rows,
                                 const real_t* sums, compute_t* __restrict__ y_grad) {
    const Channel c(norm, threadIdx.x);
    const real_t sum = sums[threadIdx.x] / rows, product = sums[C + threadIdx.x] / rows;
    for (int s = 0; s < SQUARES; s++) {
        const size_t i = (size_t(blockIdx.x) * SQUARES + s) * C + threadIdx.x;
        y_grad[i] = compute(c.scale * c.rsq * (g[i] - sum - c.z(y[i]) * product));
    }
}

// ---- the value's hidden layer ----
static __global__ void k_relu(real_t* x, int size) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < size) x[i] = fmax(x[i], real_t(0));
}
// the gradient of the hidden units before the ReLU; a block a position
static __global__ void k_hidden_back(const real_t* hidden, const real_t* w, const real_t* value_grad, real_t* grad) {
    const int i = blockIdx.x * HIDDEN + threadIdx.x;
    grad[i] = hidden[i] > 0 ? value_grad[blockIdx.x] * w[threadIdx.x] : 0;
}
}  // namespace connect_four

template <int BLOCKS, int C>  // C channels
class ResidualNetwork {
    static_assert(C % 4 == 0, "k_around copies 8 bytes at a time");
    static constexpr int TAPS = connect_four::TAPS, PLANES = connect_four::PLANES, HEAD = connect_four::HEAD;
    static constexpr int FEATURES = connect_four::FEATURES, HIDDEN = connect_four::HIDDEN;
    static constexpr int SQUARES = connect_four::SQUARES;

    // Where each tensor starts. Convolution 0 is the stem, 2b + 1 and 2b + 2 are block b's, and
    // LAST is the heads', of single squares
    static constexpr int LAST = 2 * BLOCKS + 1;
    static constexpr int channels(int i) { return i < LAST ? C : HEAD; }
    static constexpr int conv(int i) { return i ? C * TAPS * PLANES + 2 * C + (i - 1) * (C * TAPS * C + 2 * C) : 0; }
    static constexpr int conv_size(int i) { return i == LAST ? HEAD * C : C * TAPS * (i ? C : PLANES); }
    static constexpr int scale(int i) { return conv(i) + conv_size(i); }
    static constexpr int offset(int i) { return scale(i) + channels(i); }
    static constexpr int POLICY = offset(LAST) + HEAD, POLICY_B = POLICY + ConnectFour::ACTIONS * FEATURES;
    static constexpr int HIDDEN_W = POLICY_B + ConnectFour::ACTIONS, HIDDEN_B = HIDDEN_W + HIDDEN * FEATURES;
    static constexpr int VALUE = HIDDEN_B + HIDDEN, VALUE_B = VALUE + HIDDEN;

  public:
    static constexpr int STATISTICS = LAST * C + HEAD;
    // Positions convolved at a time, so that their copies of neighbours stay in the cache: one of 64 MB on
    // the GPU, 96 MB on the CPU, whose numbers are twice as large. Read when a network is made. The
    // gradients' last bits depend on it
#ifdef __CUDACC__
    static inline int tile = 640;
#else
    static inline int tile = 128;
#endif
    static std::vector<Size> sizes() { return {{"tile", &tile, {128, 256, 384, 512, 640, 768, 1024, 2048}}}; }

    static std::vector<Param> params() {
        std::vector<Param> all;
        auto weights = [&](const std::string& name, int at, std::vector<int> shape) {
            int inputs = 1;
            for (size_t i = 1; i < shape.size(); i++) inputs *= shape[i];
            all.push_back({name, at, shape, 1 / sqrtf(inputs)});
        };
        auto undecayed = [&](const std::string& name, int at, int size, float start) {
            all.push_back({name, at, {size}, 0, start, Decay::NONE});
        };
        for (int i = 0; i <= LAST; i++) {
            std::string name = i ? "heads" : "stem";
            if (i && i < LAST) name = "block" + std::to_string((i - 1) / 2) + ".conv" + std::to_string((i - 1) % 2);
            if (i == LAST) weights(name + ".w", conv(i), {HEAD, C});
            else weights(name + ".w", conv(i), {C, 3, 3, i ? C : PLANES});
            undecayed(name + ".scale", scale(i), channels(i), 1);
            all.back().statistics = i * C;
            undecayed(name + ".offset", offset(i), channels(i), 0);
        }
        weights("policy.w", POLICY, {ConnectFour::ACTIONS, FEATURES});
        undecayed("policy.b", POLICY_B, ConnectFour::ACTIONS, 0);
        weights("hidden.w", HIDDEN_W, {HIDDEN, FEATURES});
        undecayed("hidden.b", HIDDEN_B, HIDDEN, 0);
        weights("value.w", VALUE, {1, HIDDEN});
        undecayed("value.b", VALUE_B, 1, 0);
        return all;
    }

    ResidualNetwork(int batch, Mode) {
        const size_t rows = size_t(batch) * SQUARES;
        for (int i = 0; i <= LAST; i++) y[i] = device<compute_t>(rows * channels(i));
        for (int i = 0; i < LAST; i++) x[i] = device<compute_t>(rows * C);
        const size_t rows_a_tile = size_t(std::min(batch, tile)) * SQUARES;
        around = device<compute_t>(rows_a_tile * TAPS * C), y_grad = device<compute_t>(rows_a_tile * std::max(C, HEAD));
        parts = device<real_t>(size_t(batch) * 2 * std::max(C, HEAD)), sums = device<real_t>(2 * std::max(C, HEAD));
        scratch = device<real_t>(size_t(batch / 64 + 2) * 2 * std::max(C, HEAD));
        trunk_grad = device<real_t>(rows * C), inner_grad = device<real_t>(rows * C);
        for (real_t** a : {&features, &features_grad}) *a = device<real_t>(size_t(batch) * FEATURES);
        for (real_t** a : {&hidden, &hidden_grad}) *a = device<real_t>(size_t(batch) * HIDDEN);
        ones = device<real_t>(batch);
        to_device(ones, std::vector<real_t>(batch, 1).data(), batch);
    }

    void prepare(const real_t* weights) {
        LAUNCH(blocks_of(POLICY, 256), 256, connect_four::k_to_compute, weights, POLICY, w);
    }

    void forward(Mode mode, const real_t* weights, Statistics statistics, const ConnectFour::Input* inputs, int count,
                 real_t* const* outputs) {
        using namespace connect_four;
        normal = statistics;
        const bool train = mode == Mode::TRAIN;
        if (train) prepare(weights);
        auto normalize = [&](int i) {  // to x[i], after the ReLU
            if (train) take_statistics<C>(i, count);
            LAUNCH(count, C, (k_normalize<C>), y[i], norm(weights, i), i && i % 2 == 0 ? x[i - 2] : nullptr, x[i]);
        };
        // convolution i's, of what is in `around`, and its sums
        auto convolve = [&](int i, int inputs, const Tile& t) {
            blas.gemm('T', 'N', C, t.rows, inputs, w + conv(i), inputs, around, inputs, y[i] + t.at * C);
            if (train) sum<C>(i, t);
        };
        tiles(count, [&](const Tile& t) {
            LAUNCH(t.positions, TAPS * PLANES, k_input_around, inputs + t.first, around);
            convolve(0, TAPS * PLANES, t);
        });
        normalize(0);
        for (int i = 1; i < LAST; i++) {
            tiles(count, [&](const Tile& t) {
                copy_around(x[i - 1] + t.at * C, t);
                convolve(i, TAPS * C, t);
            });
            normalize(i);
        }
        tiles(count, [&](const Tile& t) {
            blas.gemm('T', 'N', HEAD, t.rows, C, w + conv(LAST), C, x[LAST - 1] + t.at * C, C, y[LAST] + t.at * HEAD);
            if (train) sum<HEAD>(LAST, t);
        });
        if (train) take_statistics<HEAD>(LAST, count);
        if (!outputs) return;
        LAUNCH(count, HEAD, (k_normalize<HEAD>), y[LAST], norm(weights, LAST), nullptr, features);

        dense(count, FEATURES, ConnectFour::ACTIONS, weights + POLICY, weights + POLICY_B, features, outputs[0]);
        dense(count, FEATURES, HIDDEN, weights + HIDDEN_W, weights + HIDDEN_B, features, hidden);
        LAUNCH(blocks_of(count * HIDDEN, 256), 256, k_relu, hidden, count * HIDDEN);
        dense(count, HIDDEN, 1, weights + VALUE, weights + VALUE_B, hidden, outputs[1]);
    }

    void backward(const real_t* weights, const ConnectFour::Input* inputs, int count, const real_t* const* output_grads,
                  real_t* grads) {
        using namespace connect_four;
        dense_back(count, HIDDEN, 1, hidden, output_grads[1], grads + VALUE, grads + VALUE_B);
        LAUNCH(count, HIDDEN, k_hidden_back, hidden, weights + VALUE, output_grads[1], hidden_grad);
        dense_back(count, FEATURES, HIDDEN, features, hidden_grad, grads + HIDDEN_W, grads + HIDDEN_B);
        dense_back(count, FEATURES, ConnectFour::ACTIONS, features, output_grads[0], grads + POLICY, grads + POLICY_B);
        blas.gemm('N', 'N', FEATURES, count, HIDDEN, weights + HIDDEN_W, FEATURES, hidden_grad, HIDDEN, features_grad);
        blas.gemm('N', 'N', FEATURES, count, ConnectFour::ACTIONS, weights + POLICY, FEATURES, output_grads[0],
                  ConnectFour::ACTIONS, features_grad, 1);

        // Each pass goes back through a normalization to y_grad, the gradient of its convolution's
        // output; from that, to the convolution's weights' and its input's; and sums that for the
        // normalization below, which can go on once every tile has
        tiles(count, [&](const Tile& t) { sum_back<HEAD>(LAST, t, weights, features_grad, features); });
        take_sums_back<HEAD>(LAST, count, grads);
        tiles(count, [&](const Tile& t) {
            normalize_back<HEAD>(LAST, count, t, weights, features_grad);
            const compute_t* from = x[LAST - 1] + t.at * C;
            blas.gemm('N', 'T', C, HEAD, t.rows, from, C, y_grad, HEAD, grads + conv(LAST), t.first ? 1 : 0);
            blas.gemm('N', 'N', C, t.rows, HEAD, w + conv(LAST), C, y_grad, HEAD, trunk_grad + t.at * C);
            sum_back<C>(LAST - 1, t, weights, trunk_grad, x[LAST - 1]);
        });
        take_sums_back<C>(LAST - 1, count, grads);
        // trunk_grad is the gradient of a block's output; its part from before the ReLU is also the
        // block's input's, to which the block's own is added
        for (int i = LAST - 1; i > 0; i -= 2) {
            convolve_back(i, count, weights, trunk_grad, inner_grad, grads, 0);
            convolve_back(i - 1, count, weights, inner_grad, trunk_grad, grads, 1);
        }
        tiles(count, [&](const Tile& t) {
            normalize_back<C>(0, count, t, weights, trunk_grad);
            LAUNCH(t.positions, TAPS * PLANES, k_input_around, inputs + t.first, around);
            weights_grad(TAPS * PLANES, t, grads);
        });
    }

  private:
    // out = in w + b, w (OUT, IN); and the gradients of w and b
    void dense(int count, int in, int out, const real_t* w, const real_t* b, const real_t* from, real_t* to) {
        blas.gemm('T', 'N', out, count, in, w, in, from, in, to);
        blas.gemm('N', 'N', out, count, 1, b, out, ones, 1, to, 1);
    }
    void dense_back(int count, int in, int out, const real_t* from, const real_t* to_grad, real_t* w_grad,
                    real_t* b_grad) {
        blas.gemm('N', 'T', in, out, count, from, in, to_grad, out, w_grad);
        blas.gemm('N', 'N', out, 1, count, to_grad, out, ones, count, b_grad);
    }

    struct Tile {
        int first, positions, rows;  // the first position, how many, and how many squares
        size_t at;                   // the first square
    };
    template <class F>
    void tiles(int count, F each) const {
        const int even = blocks_of(count, blocks_of(count, at_once));  // so that no small one is left at the end
        for (int first = 0; first < count; first += even) {
            const int positions = std::min(count - first, even);
            each(Tile{first, positions, positions * SQUARES, size_t(first) * SQUARES});
        }
    }
    void copy_around(const compute_t* from, const Tile& t) {
        LAUNCH(t.positions, connect_four::AROUND_THREADS<C>, connect_four::k_around<C>, from, around);
    }
    // a convolution's weights' gradient, from `around` and y_grad; a tile's is added to those before
    void weights_grad(int inputs, const Tile& t, real_t* grad) {
        blas.gemm('N', 'T', inputs, C, t.rows, around, inputs, y_grad, C, grad, t.first ? 1 : 0);
    }
    // back through normalization and convolution i, from g to the gradient of x[i - 1], which is
    // added to `keep` times what `to` has
    void convolve_back(int i, int count, const real_t* weights, const real_t* g, real_t* to, real_t* grads,
                       real_t keep) {
        LAUNCH(C, C, (connect_four::k_turn_round<C, C>), w + conv(i), turned);
        tiles(count, [&](const Tile& t) {
            normalize_back<C>(i, count, t, weights, g);
            copy_around(x[i - 1] + t.at * C, t);
            weights_grad(TAPS * C, t, grads + conv(i));
            copy_around(y_grad, t);
            blas.gemm('T', 'N', C, t.rows, TAPS * C, turned, TAPS * C, around, TAPS * C, to + t.at * C, keep);
            sum_back<C>(i - 1, t, weights, to, x[i - 1]);
        });
        take_sums_back<C>(i - 1, count, grads);
    }

    connect_four::Norm norm(const real_t* weights, int i) const {
        return {normal.mean + i * C, normal.var + i * C, weights + scale(i), weights + offset(i)};
    }
    // Normalization i's sums over a tile, which go to `parts`, and from all of them the batch's
    // statistics. K channels
    template <int K>
    void sum(int i, const Tile& t) {
        LAUNCH(t.positions, K, connect_four::k_sums<K>, y[i] + t.at * K, normal.mean + i * C, parts + t.first * 2 * K);
    }
    template <int K>
    void take_statistics(int i, int count) {
        sum_rows(parts, count, 2 * K, scratch, sums);
        LAUNCH(1, K, connect_four::k_statistics<K>, sums, count * SQUARES, normal.mean + i * C, normal.var + i * C);
    }
    // The same backward, from g, the gradient of its output `out` after the ReLU: g becomes that
    // before it, and the sums are the scale's and the offset's gradients
    template <int K, class T>
    void sum_back(int i, const Tile& t, const real_t* weights, real_t* g, const T* out) {
        LAUNCH(t.positions, K, connect_four::k_back_sums<K>, g + t.at * K, out + t.at * K, y[i] + t.at * K,
               norm(weights, i), parts + t.first * 2 * K);
    }
    template <int K>
    void take_sums_back(int i, int count, real_t* grads) {
        sum_rows(parts, count, 2 * K, scratch, sums);
        LAUNCH(1, K, connect_four::k_back_totals<K>, sums, grads + offset(i), grads + scale(i));
    }
    template <int K>  // then to the gradient of y[i], in y_grad
    void normalize_back(int i, int count, const Tile& t, const real_t* weights, const real_t* g) {
        LAUNCH(t.positions, K, connect_four::k_back_normalize<K>, g + t.at * K, y[i] + t.at * K, norm(weights, i),
               count * SQUARES, sums, y_grad);
    }

    const int at_once = tile;  // as it was when this one was made
    Blas blas;
    Statistics normal{};                                     // of the last forward
    compute_t* w = device<compute_t>(POLICY);                // the convolutions' weights
    compute_t* turned = device<compute_t>(C * TAPS * C);
    compute_t *y[LAST + 1], *x[LAST];                        // each convolution's output; normalized, after the ReLU
    compute_t *around, *y_grad;                              // a tile's neighbours; its gradient of a y
    real_t *parts, *sums, *scratch;                          // each position's sums, the batch's, and sum_rows'
    real_t *trunk_grad, *inner_grad;                         // the gradients of a block's output and middle
    real_t *features, *features_grad, *hidden, *hidden_grad;  // what the heads read; the value's hidden layer
    real_t* ones;                                            // the biases' input
};
static_assert(NetworkLike<ResidualNetwork<4, 64>, ConnectFour>);
