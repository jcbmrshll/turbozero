// The 4x64 network: a stem, 4 blocks of depthwise filters along each square's rays between two 1x1
// convolutions, and heads for the policy and the value that pool features over the board.
//
// A 1x1 convolution is one matrix product over the squares of many boards, by cuBLAS. A
// normalization needs its statistics over the whole batch before it is applied, so it takes two
// passes: partial sums a thread block, then applied within the next kernel. Between two
// normalizations a batch goes through a tile of boards at a time, whose maps are small enough to
// stay in the GPU's cache: its memory's bandwidth is what bounds the speed.
#pragma once
#include "../../core/network.h"
#include "kernels.cuh"

class OthelloNetwork {
    using W = othello::Weights;
    using N = othello::Norms;
    static constexpr int BLOCKS = othello::BLOCKS, C = othello::C, H = othello::H, HEAD = othello::HEAD;
    static constexpr int HEADS = othello::HEADS, POOLED = othello::POOLED, HIDDEN = othello::HIDDEN;
    static constexpr int ACTIONS = Othello::ACTIONS, PASS = Othello::PASS;
    static constexpr int TILE = 1024;  // boards

  public:
    static constexpr int STATISTICS = N::size;
    static std::vector<Param> params() { return othello::params(); }

    explicit OthelloNetwork(int batch) {
        const size_t boards = batch, squares = boards * 64, tile = std::min(batch, TILE) * size_t(64);
        const size_t backs = blocks_of(batch, othello::BACK_BOARDS);
        CHECK_BLAS(cublasCreate(&blas));
        cast = device<compute_t>(W::size);
        for (auto& map : trunk) map = device<real_t>(squares * C);
        for (auto& map : added) map = device<compute_t>(squares * C);
        for (int i = 0; i < BLOCKS; i++)
            filtered[i] = device<compute_t>(squares * C), expanded[i] = device<compute_t>(squares * H);
        heads = device<compute_t>(squares * HEADS);
        gtrunk = device<real_t>(squares * C), gheads = device<real_t>(squares * HEADS);
        gc = device<compute_t>(squares * C), gh = device<compute_t>(squares * H);
        tile_a = device<compute_t>(tile * H), tile_b = device<compute_t>(tile * H);
        for (auto* a : {&norm.mean, &norm.rsq, &norm.scale, &norm.offset, &norm.gmean, &norm.gzmean})
            *a = device<real_t>(N::size);
        pooled = device<real_t>(boards * 2 * POOLED), gpooled = device<real_t>(boards * 2 * POOLED);
        ties = device<uint8_t>(boards * 2 * HEAD);
        bias = device<real_t>(boards * HEAD), gbias = device<real_t>(boards * HEAD);
        hidden = device<real_t>(boards * HIDDEN), ghidden = device<real_t>(boards * HIDDEN);
        part = device<real_t>(boards * 2 * H), tap_part = device<real_t>(backs * C * othello::TAPS);
        sums = device<real_t>(2 * H), reduced = device<real_t>((boards / 64 + 2) * C * othello::TAPS);
    }

    void forward(Mode mode, const real_t* weights, Statistics s, const Othello::Input* inputs, int count,
                 real_t* const* outputs) {
        using namespace othello;
        const bool train = mode == Mode::TRAIN;
        auto normalize = [&](const real_t* sums, int at, int channels) {
            LAUNCH(blocks_of(channels, 256), 256, k_norm, sums, channels, count * 64,
                   Statistics{s.mean + at, s.var + at}, weights + W::norms + at, norm.at(at));
        };
        // makes a normalization ready for the next kernel to apply, from the sums in `part`
        auto ready = [&](int at, int channels) {
            if (!train) return;
            reduce(part, count, 2 * channels, sums);
            normalize(sums, at, channels);
        };
        if (!train) normalize(nullptr, 0, N::size);
        LAUNCH(blocks_of(W::size, 256), 256, k_cast, weights, cast, W::size);

        LAUNCH(count, C, k_stem, inputs, weights + W::stem, s.mean + N::added(0), added[0], part);
        ready(N::added(0), C);
        for (int i = 0; i < BLOCKS; i++) {
            const int n1 = N::filter(i), n2 = N::expand(i), n3 = N::added(i + 1);
            LAUNCH(count, C, k_filter, i ? trunk[i - 1] : nullptr, added[i], norm.at(N::added(i)),
                   weights + W::filter(i), s.mean + n1, trunk[i], filtered[i], part);
            ready(n1, C);
            tiles(count, [&](const Tile& t) {
                LAUNCH(t.boards, C, (k_apply<compute_t, C, false>), filtered[i] + t.at * C, norm.at(n1), tile_a);
                product(TR, NO, H, t.rows, C, cast + W::expand(i), C, tile_a, C, expanded[i] + t.at * H, H);
                if (train) LAUNCH(t.boards, H, k_sums<H>, expanded[i] + t.at * H, s.mean + n2, part + t.board * 2 * H);
            });
            ready(n2, H);
            tiles(count, [&](const Tile& t) {
                LAUNCH(t.boards, H, (k_apply<compute_t, H, true>), expanded[i] + t.at * H, norm.at(n2), tile_b);
                product(TR, NO, C, t.rows, H, cast + W::project(i), H, tile_b, H, added[i + 1] + t.at * C, C);
                if (train) LAUNCH(t.boards, C, k_sums<C>, added[i + 1] + t.at * C, s.mean + n3, part + t.board * 2 * C);
            });
            ready(n3, C);
        }
        LAUNCH(count, C, k_last_trunk, trunk[BLOCKS - 1], added[BLOCKS], norm.at(N::added(BLOCKS)), s.mean + N::last,
               trunk[BLOCKS], part);
        ready(N::last, C);
        tiles(count, [&](const Tile& t) {
            LAUNCH(t.boards, C, (k_apply<real_t, C, true>), trunk[BLOCKS] + t.at * C, norm.at(N::last), tile_a);
            product(TR, NO, HEADS, t.rows, C, cast + W::heads, C, tile_a, C, heads + t.at * HEADS, HEADS);
            if (train) LAUNCH(t.boards, HEADS, k_sums<HEADS>, heads + t.at * HEADS, s.mean + N::heads,
                              part + t.board * 2 * HEADS);
        });
        ready(N::heads, HEADS);
        if (!outputs) return;

        const Norm n = norm.at(N::heads);
        LAUNCH(count, 2 * HEAD, k_pool, heads, n, pooled, ties);
        product(TR, NO, HEAD, count, POOLED, weights + W::pool_linear, POOLED, pooled, 2 * POOLED, bias, HEAD);
        LAUNCH(count, ACTIONS, k_logits, heads, n, bias, pooled, weights, outputs[0]);
        product(TR, NO, HIDDEN, count, POOLED, weights + W::hidden_w, POOLED, pooled + POOLED, 2 * POOLED,
                hidden, HIDDEN);
        LAUNCH(blocks_of(count, 4), 128, k_value, hidden, count, weights, outputs[1]);
    }

    void backward(const real_t* weights, const Othello::Input* inputs, int count, const real_t* const* output_grads,
                  real_t* grads) {
        using namespace othello;
        const real_t *glogits = output_grads[0], *gvalue = output_grads[1];
        // the gradients of a normalization's scales and offsets, and what the next kernel needs to
        // go back through it, from the sums in `part`
        auto ready = [&](int at, int channels, int blocks) {
            reduce(part, blocks, 2 * channels, sums);
            LAUNCH(1, channels, k_norm_back, sums, channels, count * 64, norm.at(at), grads + W::norms + at);
        };
        // a 1x1 convolution's weights' gradient, a tile's added to those before
        auto weights_grad = [&](int in, int out, const Tile& t, const compute_t* x, const compute_t* g, real_t* to) {
            product(NO, TR, in, out, t.rows, x, in, g, out, to, in, t.board ? 1 : 0);
        };

        // the value's layers
        LAUNCH(count, HIDDEN, k_value_back, hidden, weights, gvalue, ghidden);
        product(NO, NO, HIDDEN, 1, count, hidden, HIDDEN, gvalue, count, grads + W::value_w, HIDDEN);
        reduce(gvalue, count, 1, grads + W::value_b);
        product(NO, TR, POOLED, HIDDEN, count, pooled + POOLED, 2 * POOLED, ghidden, HIDDEN,
                grads + W::hidden_w, POOLED);
        reduce(ghidden, count, HIDDEN, grads + W::hidden_b);
        product(NO, NO, POOLED, count, HIDDEN, weights + W::hidden_w, POOLED, ghidden, HIDDEN, gpooled + POOLED,
                2 * POOLED);

        // the policy's, and the gradient of the heads' convolutions' output normalized
        const Norm n = norm.at(N::heads);
        tiles(count, [&](const Tile& t) {
            const size_t row = t.board;
            const compute_t* y = heads + t.at * HEADS;
            real_t *g = gheads + t.at * HEADS, *gpool = gpooled + row * 2 * POOLED, *gb = gbias + row * HEAD;
            LAUNCH(t.boards, HEAD, k_logits_back, y, n, bias + row * HEAD, weights, glogits + row * ACTIONS, g, gb,
                   tap_part + row * (HEAD + 1));
            product(NO, NO, POOLED, t.boards, HEAD, weights + W::pool_linear, POOLED, gb, HEAD, gpool, 2 * POOLED);
            product(NO, NO, POOLED, t.boards, 1, weights + W::pass_w, POOLED, glogits + row * ACTIONS + PASS, ACTIONS,
                    gpool, 2 * POOLED, 1);
            LAUNCH(t.boards, 2 * HEAD, k_pool_back, y, n, pooled + row * 2 * POOLED, ties + row * 2 * HEAD, gpool, g);
            LAUNCH(t.boards, HEADS, (k_back_sums<real_t, compute_t, HEADS, false>), g, y, n, part + row * 2 * HEADS);
        });
        reduce(tap_part, count, HEAD + 1, grads + W::square);
        product(NO, TR, POOLED, HEAD, count, pooled, 2 * POOLED, gbias, HEAD, grads + W::pool_linear, POOLED);
        product(NO, TR, POOLED, 1, count, pooled, 2 * POOLED, glogits + PASS, ACTIONS, grads + W::pass_w, POOLED);
        ready(N::heads, HEADS, count);

        // the heads' convolutions and the last normalization
        const Norm last = norm.at(N::last);
        tiles(count, [&](const Tile& t) {
            const real_t* x = trunk[BLOCKS] + t.at * C;
            LAUNCH(t.boards, HEADS, (k_back_apply<real_t, compute_t, compute_t, HEADS, false>), gheads + t.at * HEADS,
                   heads + t.at * HEADS, n, tile_b);
            LAUNCH(t.boards, C, (k_apply<real_t, C, true>), x, last, tile_a);
            weights_grad(C, HEADS, t, tile_a, tile_b, grads + W::heads);
            product(NO, NO, C, t.rows, HEADS, cast + W::heads, C, tile_b, HEADS, gc + t.at * C, C);
            LAUNCH(t.boards, C, (k_back_sums<compute_t, real_t, C, true>), gc + t.at * C, x, last,
                   part + t.board * 2 * C);
        });
        ready(N::last, C, count);
        tiles(count, [&](const Tile& t) {
            LAUNCH(t.boards, C, (k_back_apply<compute_t, real_t, real_t, C, true>), gc + t.at * C,
                   trunk[BLOCKS] + t.at * C, last, gtrunk + t.at * C);
            LAUNCH(t.boards, C, (k_back_sums<real_t, compute_t, C, false>), gtrunk + t.at * C, added[BLOCKS] + t.at * C,
                   norm.at(N::added(BLOCKS)), part + t.board * 2 * C);
        });
        ready(N::added(BLOCKS), C, count);

        const int backs = blocks_of(count, BACK_BOARDS);
        for (int i = BLOCKS - 1; i >= 0; i--) {
            const Norm n0 = norm.at(N::added(i)), n1 = norm.at(N::filter(i)), n2 = norm.at(N::expand(i));
            const Norm n3 = norm.at(N::added(i + 1));
            tiles(count, [&](const Tile& t) {
                const compute_t* y = expanded[i] + t.at * H;
                LAUNCH(t.boards, C, (k_back_apply<real_t, compute_t, compute_t, C, false>), gtrunk + t.at * C,
                       added[i + 1] + t.at * C, n3, tile_a);
                LAUNCH(t.boards, H, (k_apply<compute_t, H, true>), y, n2, tile_b);
                weights_grad(H, C, t, tile_b, tile_a, grads + W::project(i));
                product(NO, NO, H, t.rows, C, cast + W::project(i), H, tile_a, C, gh + t.at * H, H);
                LAUNCH(t.boards, H, (k_back_sums<compute_t, compute_t, H, true>), gh + t.at * H, y, n2,
                       part + t.board * 2 * H);
            });
            ready(N::expand(i), H, count);
            tiles(count, [&](const Tile& t) {
                const compute_t* y = filtered[i] + t.at * C;
                LAUNCH(t.boards, H, (k_back_apply<compute_t, compute_t, compute_t, H, true>), gh + t.at * H,
                       expanded[i] + t.at * H, n2, tile_b);
                LAUNCH(t.boards, C, (k_apply<compute_t, C, false>), y, n1, tile_a);
                weights_grad(C, H, t, tile_a, tile_b, grads + W::expand(i));
                product(NO, NO, C, t.rows, H, cast + W::expand(i), C, tile_b, H, gc + t.at * C, C);
                LAUNCH(t.boards, C, (k_back_sums<compute_t, compute_t, C, false>), gc + t.at * C, y, n1,
                       part + t.board * 2 * C);
            });
            ready(N::filter(i), C, count);
            LAUNCH(backs, C, k_filter_back, count, trunk[i], filtered[i], gc, weights + W::filter(i), n1, added[i], n0,
                   gtrunk, tap_part, part);
            reduce(tap_part, backs, C * TAPS, grads + W::filter(i));
            ready(N::added(i), C, backs);
        }
        LAUNCH(backs, C, k_stem_back, inputs, count, gtrunk, added[0], norm.at(N::added(0)), tap_part);
        reduce(tap_part, backs, C * 18, grads + W::stem);
    }

  private:
    static constexpr auto NO = CUBLAS_OP_N, TR = CUBLAS_OP_T;

    struct Tile {
        int board, boards, rows;  // the first board; how many boards, and squares
        size_t at;                // the first square
    };
    template <class F>
    static void tiles(int count, F each) {
        for (int board = 0; board < count; board += TILE) {
            const int boards = std::min(TILE, count - board);
            each(Tile{board, boards, boards * 64, size_t(board) * 64});
        }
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
            LAUNCH(dim3(blocks_of(width, 256), left), 256, othello::k_reduce, from, rows, width, to);
            if (left == 1) return;
            from = to, scratch += size_t(left) * width, rows = left;
        }
    }

    cublasHandle_t blas;
    compute_t* cast;  // the weights
    // Kept for backward: the trunk before each block and after the last; what the stem and each block
    // added to it, before its normalization; each block's filters' output, and its first convolution's;
    // the heads' convolutions'
    real_t* trunk[BLOCKS + 1];
    compute_t *added[BLOCKS + 1], *filtered[BLOCKS], *expanded[BLOCKS], *heads;
    othello::Norm norm;
    real_t *pooled, *bias, *hidden;
    uint8_t* ties;
    // gradients
    real_t *gtrunk, *gheads, *gpooled, *gbias, *ghidden;
    compute_t *gc, *gh;
    compute_t *tile_a, *tile_b;                // one tile's
    real_t *part, *tap_part, *reduced, *sums;  // partial sums, a row a thread block, and sums of those
};
static_assert(NetworkLike<OthelloNetwork, Othello>);
