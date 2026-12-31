// The ray network: a stem, blocks that sum along each square's rays through gates that the board can
// close, then mix channels, which features pooled over the board move and scale; and heads for the
// policy and the final margin.
//
// Its passes follow the 4x64 network's (../network.cuh): partial sums for a normalization at the end
// of one kernel, applied at the start of the next, and a tile of boards at a time in between.
#pragma once
#include "margin_head.cuh"

template <class S>  // othello::Rays<...>
class RayNetwork : othello::Layers {
    using W = typename S::Weights;
    using N = typename S::Norms;
    static constexpr int BLOCKS = S::BLOCKS, C = S::C, H = S::H;
    static constexpr int GATES = othello::GATES, MIXED = othello::MIXED, HIDDEN = othello::HIDDEN;
    static constexpr int HEAD = othello::HEAD, HEADS = othello::HEADS, POOLED = othello::POOLED;
    static constexpr int MARGINS = othello::MARGINS, ACTIONS = Othello::ACTIONS, PASS = Othello::PASS;
    static constexpr int FEATURES = S::FEATURES, PHASES = othello::PHASES, ATTENDED = othello::QUERIES * (HEAD + 1);
    static constexpr int WIDEST = std::max({H, HEADS, FEATURES});  // of the maps, in channels

  public:
    static constexpr int STATISTICS = N::size;
    static constexpr int AUX_CHANNELS = C;
    static constexpr int AUX_POOLED = 2 * POOLED;
    const real_t* aux_spatial_features() const { return trunk[BLOCKS]; }
    const real_t* aux_pooled_features() const { return pooled; }
    void set_aux_grads(const real_t* g_spatial, const real_t* g_pooled) {
        aux_gspatial_ = g_spatial;
        aux_gpooled_ = g_pooled;
    }
    // Sizes that fit the GPU, read when a network is made. The gradients' last bits depend on both
    static inline int tile = 512;       // boards whose maps stay in the cache together: for one of 64 MB, where
                                        // 384 is as fast, 256 and 768 take 6% longer. PLAY goes by it too
    static inline int back_boards = 4;  // that a block takes in the scan's backward pass: 2 to 8 are within 2%
    static std::vector<Size> sizes() {
        return {{"tile", &tile, {128, 256, 384, 512, 768, 1024, 2048}}, {"back_boards", &back_boards, {2, 4, 8, 16}}};
    }
    static std::vector<Param> params() { return S::params(); }

    RayNetwork(int batch, Mode mode) : Layers((batch / 64 + 2) * size_t(C) * othello::TAPS) {
        const bool train = mode == Mode::TRAIN;
        if (!train) batch = std::min(batch, tile);  // the most it plays at once
        const size_t boards = batch, squares = boards * 64, tiled = std::min(batch, tile) * size_t(64);
        const size_t backs = blocks_of(batch, back_boards);
        // backward needs every block's; to play, a block takes the place of the one before
        auto keep = [&]<class T>(T*& map, T* last, size_t size) { map = train || !last ? device<T>(size) : last; };
        for (int i = 0; i <= BLOCKS; i++) {
            keep(trunk[i], i ? trunk[i - 1] : nullptr, squares * C);
            keep(added[i], i ? added[i - 1] : nullptr, squares * C);
        }
        for (int i = 0; i < BLOCKS; i++) {
            keep(gates[i], i ? gates[i - 1] : nullptr, squares * GATES);
            keep(filtered[i], i ? filtered[i - 1] : nullptr, squares * C);
            keep(expanded[i], i ? expanded[i - 1] : nullptr, squares * H);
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
        if (S::PATTERNED) {
            grid = device<compute_t>(squares * othello::WIDE), placed = device<compute_t>(squares * C);
            fused = device<real_t>(othello::FUSED_SIZE);
        }
        if (S::ATTENTIVE) {
            unphased = device<real_t>(boards * HIDDEN);
            phases = device<real_t>(boards * PHASES), phased = device<real_t>(boards * 2 * HIDDEN);
        }
        if (!train) return;
        size_t tap_size = backs * C * othello::TAPS;
        if (S::PATTERNED) {
            using namespace othello;
            ggrid = device<real_t>(squares * WIDE), gtable = device<unsigned long long>(PATTERN_ROWS * WIDE);
            tap_size = std::max(tap_size, size_t(blocks_of(batch, PATTERN_BOARDS)) * SLOTS * WIDE * WIDE);
        }
        gtrunk = device<real_t>(squares * C), gheads = device<real_t>(squares * HEADS);
        ggates = device<real_t>(squares * GATES);
        gc = device<compute_t>(squares * C), gh = device<compute_t>(squares * H);
        gpooled = device<real_t>(boards * 2 * POOLED), gfeatures = device<real_t>(boards * FEATURES);
        gfilm = device<real_t>(boards * 2 * H), gmixed = device<real_t>(boards * 2 * MIXED);
        gbias = device<real_t>(boards * HEAD), ghidden = device<real_t>(boards * HIDDEN);
        tap_part = device<real_t>(tap_size);
        if (S::ATTENTIVE)
            gphased = device<real_t>(boards * 2 * HIDDEN), attended_part = device<real_t>(boards * ATTENDED);
    }

    void prepare(const real_t* weights) {
        using namespace othello;
        LAUNCH(blocks_of(W::cast, 256), 256, k_cast, weights, cast, W::cast);
        if constexpr (S::PATTERNED)
            for (int f = 0; f < FAMILIES; f++) {
                const int s0 = HOST_PATTERNS.slots[f], sz = Patterns::SIZES[f];
                const int ways = HOST_PATTERNS.rows[f + 1] - HOST_PATTERNS.rows[f];
                product(TR, NO, sz * WIDE, ways, WIDE, weights + W::matrices + s0 * WIDE * WIDE, WIDE,
                        weights + W::tables + HOST_PATTERNS.rows[f] * WIDE, WIDE,
                        fused + size_t(HOST_PATTERNS.fused[f]) * WIDE, sz * WIDE);
            }
    }

    void forward(Mode mode, const real_t* weights, Statistics s, const Othello::Input* inputs, int count,
                 real_t* const* outputs) {
        using namespace othello;
        const bool train = mode == Mode::TRAIN;
        if (!train && count > boards_a_tile) {  // in equal parts, each with all its maps in the cache
            const int part = blocks_of(count, blocks_of(count, boards_a_tile));
            return othello::tiles(count, [&](const Tile& t) {
                real_t* const to[] = {outputs[0] + size_t(t.board) * ACTIONS, outputs[1] + size_t(t.board) * MARGINS};
                forward(mode, weights, s, inputs + t.board, t.boards, to);
            }, part);
        }
        // `rows` squares, or boards for the features, whose variance over the batch can be very small
        auto normalize = [&](const real_t* sums, int at, int channels, int rows, real_t epsilon = 1e-5) {
            LAUNCH(blocks_of(channels, 256), 256, k_norm, sums, channels, rows, Statistics{s.mean + at, s.var + at},
                   weights + W::scales + at, weights + W::offsets + at, epsilon, norm.at(at));
        };
        // makes a normalization ready for the next kernel to apply, from the sums in `part`
        auto ready = [&](int at, int channels) {
            if (!train) return;
            reduce(part, count, 2 * channels, sums);
            normalize(sums, at, channels, count * 64);
        };
        auto mean = [&](int at) { return s.mean + at; };
        if (train) prepare(weights);
        else {
            normalize(nullptr, 0, N::size, 0);
            normalize(nullptr, N::features, FEATURES, 0, 1e-3);
        }

        LAUNCH(count, C, k_stem<C>, inputs, weights + W::stem, mean(N::added(0)), added[0], part);
        ready(N::added(0), C);
        if (S::PATTERNED) {
            LAUNCH(count, 256, k_patterns, inputs, fused, grid);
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
        for (int i = 0; i < BLOCKS; i++) {
            const real_t* before = i ? trunk_before(i) : nullptr;
            const int n0 = N::added(i), ng = N::gates(i), n1 = N::filter(i), n2 = N::expand(i), n3 = N::added(i + 1);
            tiles(count, [&](const Tile& t) {
                const compute_t* y = added[i] + t.at * C;
                real_t* x = trunk[i] + t.at * C;
                if (i == 0) LAUNCH(t.boards, C, k_start<C>, inputs + t.board, y, norm.at(n0), weights + W::parity,
                                   weights + W::orbits, S::PATTERNED ? placed + t.at * C : nullptr,
                                   norm.at(N::patterns), x, tile_a);
                else LAUNCH(t.boards, C, k_trunk<C>, before ? before + t.at * C : nullptr, y, norm.at(n0), x, tile_a,
                            nullptr, nullptr);
                product(TR, NO, GATES, t.rows, C, cast + W::gates(i), C, tile_a, C, gates[i] + t.at * GATES, GATES);
                if (train) LAUNCH(t.boards, GATES, k_sums<GATES>, gates[i] + t.at * GATES, mean(ng),
                                  part + t.board * 2 * GATES);
            });
            ready(ng, GATES);
            LAUNCH(count, C, k_scan<C>, trunk[i], gates[i], norm.at(ng), weights + W::filter(i), mean(n1), filtered[i],
                   part);
            ready(n1, C);
            tiles(count, [&](const Tile& t) {
                compute_t *y = expanded[i] + t.at * H, *x = filtered[i] + t.at * C, *mixed_x = train ? tile_a : x;
                LAUNCH(t.boards, C, k_mix<C>, x, norm.at(n1), mixed_x,
                       mixed[i] + t.board * 2 * MIXED, mixed_ties[i] + t.board * MIXED);
                product(TR, NO, H, t.rows, C, cast + W::expand(i), C, mixed_x, C, y, H);
                if (train) LAUNCH(t.boards, H, k_sums<H>, y, mean(n2), part + t.board * 2 * H);
            });
            product(TR, NO, 2 * H, count, 2 * MIXED, weights + W::film(i), 2 * MIXED, mixed[i], 2 * MIXED, film[i],
                    2 * H);
            ready(n2, H);
            tiles(count, [&](const Tile& t) {
                compute_t *y = added[i + 1] + t.at * C, *x = expanded[i] + t.at * H;
                compute_t* hidden_x = train ? tile_b : x;
                LAUNCH(t.boards, H, k_hidden<H>, x, norm.at(n2), film[i] + t.board * 2 * H, hidden_x);
                product(TR, NO, C, t.rows, H, cast + W::project(i), H, hidden_x, H, y, C);
                if (train) LAUNCH(t.boards, C, k_sums<C>, y, mean(n3), part + t.board * 2 * C);
            });
            ready(n3, C);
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
        if (S::ATTENTIVE) LAUNCH(count, ATTENTION, k_attend, heads, n, weights + W::queries, features);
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
        if (S::ATTENTIVE) {
            LAUNCH(count, PHASES, k_phases, inputs, phases);
            product(TR, NO, 2 * HIDDEN, count, PHASES, weights + W::phase, PHASES, phases, PHASES, phased, 2 * HIDDEN);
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
        // the gradients of a normalization's scales and offsets, and what the next kernel needs to
        // go back through it, from the sums in `part`
        auto ready = [&](int at, int channels, int rows) {
            reduce(part, count, 2 * channels, sums);
            LAUNCH(1, channels, k_norm_back, sums, channels, rows, norm.at(at), grads + W::scales + at,
                   grads + W::offsets + at);
        };
        // a 1x1 convolution's weights' gradient, a tile's added to those before
        auto weights_grad = [&](int in, int out, const Tile& t, const compute_t* x, const compute_t* g, real_t* to) {
            product(NO, TR, in, out, t.rows, x, in, g, out, to, in, t.board ? 1 : 0);
        };
        const int squares = count * 64;

        // the margin's layers
        reduce(gmargins, count, MARGINS, grads + W::margin_b);
        product(NO, TR, HIDDEN, MARGINS, count, hidden, HIDDEN, gmargins, MARGINS, grads + W::margin_w, HIDDEN);
        product(NO, NO, HIDDEN, count, MARGINS, weights + W::margin_w, HIDDEN, gmargins, MARGINS, ghidden, HIDDEN);
        if (S::ATTENTIVE) {
            LAUNCH(count, HIDDEN, k_phase_back, unphased, weights + W::hidden_b, phased, hidden, ghidden, gphased);
            product(NO, TR, PHASES, 2 * HIDDEN, count, phases, PHASES, gphased, 2 * HIDDEN, grads + W::phase, PHASES);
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

        // the policy's, and the gradient of the heads' convolutions' output normalized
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
            if (S::ATTENTIVE)
                LAUNCH(t.boards, ATTENTION, k_attend_back, y, n, weights + W::queries, features + row * FEATURES,
                       gfeatures + row * FEATURES, norm.at(N::features), g, attended_part + row * ATTENDED);
            LAUNCH(t.boards, HEADS, (k_back_sums<HEADS, false, real_t>), g, y, n, part + row * 2 * HEADS);
        });
        reduce(tap_part, count, HEAD + 1, grads + W::square);
        if (S::ATTENTIVE) reduce(attended_part, count, ATTENDED, grads + W::queries);
        product(NO, TR, POOLED, HEAD, count, pooled, 2 * POOLED, gbias, HEAD, grads + W::pool_linear, POOLED);
        product(NO, TR, POOLED, 1, count, pooled, 2 * POOLED, glogits + PASS, ACTIONS, grads + W::pass_w, POOLED);
        ready(N::heads, HEADS, squares);

        // the heads' convolutions and the last normalization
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

        // gtrunk is that of the trunk after a block, and so of what the block added, normalized
        LAUNCH(count, C, (k_back_sums<C, false, real_t>), gtrunk, added[BLOCKS], norm.at(N::added(BLOCKS)), part);
        ready(N::added(BLOCKS), C, squares);
        const int backs = blocks_of(count, backs_a_block);
        for (int i = BLOCKS - 1; i >= 0; i--) {
            const Norm ng = norm.at(N::gates(i)), n1 = norm.at(N::filter(i)), n2 = norm.at(N::expand(i));
            const Norm n3 = norm.at(N::added(i + 1)), n0 = norm.at(N::added(i));
            tiles(count, [&](const Tile& t) {
                const compute_t* y = expanded[i] + t.at * H;
                const real_t* f = film[i] + t.board * 2 * H;
                LAUNCH(t.boards, C, (k_back_apply<C, false, real_t>), gtrunk + t.at * C, added[i + 1] + t.at * C, n3,
                       tile_a);
                LAUNCH(t.boards, H, k_hidden<H>, y, n2, f, tile_b);
                weights_grad(H, C, t, tile_b, tile_a, grads + W::project(i));
                product(NO, NO, H, t.rows, C, cast + W::project(i), H, tile_a, C, tile_b, H);
                LAUNCH(t.boards, H, k_hidden_back<H>, tile_b, y, n2, f, gh + t.at * H, gfilm + t.board * 2 * H,
                       part + t.board * 2 * H);
            });
            ready(N::expand(i), H, squares);
            product(NO, TR, 2 * MIXED, 2 * H, count, mixed[i], 2 * MIXED, gfilm, 2 * H, grads + W::film(i), 2 * MIXED);
            product(NO, NO, 2 * MIXED, count, 2 * H, weights + W::film(i), 2 * MIXED, gfilm, 2 * H, gmixed, 2 * MIXED);
            tiles(count, [&](const Tile& t) {
                const compute_t* y = filtered[i] + t.at * C;
                LAUNCH(t.boards, H, (k_back_apply<H, false>), gh + t.at * H, expanded[i] + t.at * H, n2, tile_b);
                weights_grad(C, H, t, y, tile_b, grads + W::expand(i));
                product(NO, NO, C, t.rows, H, cast + W::expand(i), C, tile_b, H, gc + t.at * C, C);
                LAUNCH(t.boards, C, k_mix_back<C>, gc + t.at * C, y, n1, mixed[i] + t.board * 2 * MIXED,
                       mixed_ties[i] + t.board * MIXED, gmixed + t.board * 2 * MIXED, part + t.board * 2 * C);
            });
            LAUNCH(H, C, k_scale<C>, grads + W::expand(i), n1);
            ready(N::filter(i), C, squares);
            LAUNCH(backs, C, k_scan_back<C>, count, backs_a_block, trunk[i], gates[i], ng, filtered[i], gc,
                   weights + W::filter(i), n1, gtrunk, ggates, tap_part);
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
        LAUNCH(backs, C, k_start_back<C>, inputs, count, backs_a_block, gtrunk, added[0], norm.at(N::added(0)),
               tap_part);
        reduce(tap_part, backs, C * STEM, stem_grads);
        LAUNCH(1, C, k_stem_grads<C>, stem_grads, grads + W::stem);
        if (!S::PATTERNED) return;

        const Norm np = norm.at(N::patterns), ng = norm.at(N::grid);
        LAUNCH(count, C, (k_back_sums<C, false, real_t>), gtrunk, placed, np, part);
        ready(N::patterns, C, squares);
        LAUNCH(count, C, (k_back_apply<C, false, real_t>), gtrunk, placed, np, gc);
        product(NO, TR, WIDE, C, squares, grid, WIDE, gc, C, grads + W::patterns, WIDE);
        LAUNCH(C, WIDE, k_scale<WIDE>, grads + W::patterns, ng);
        product(NO, NO, WIDE, squares, C, cast + W::patterns, WIDE, gc, C, ggrid, WIDE);
        LAUNCH(count, WIDE, (k_back_sums<WIDE, false, real_t>), ggrid, grid, ng, part);
        ready(N::grid, WIDE, squares);
        CHECK_CUDA(cudaMemsetAsync(gtable, 0, PATTERN_ROWS * WIDE * sizeof *gtable, stream()));
        const int blocks = blocks_of(count, PATTERN_BOARDS);
        LAUNCH(blocks, 256, k_patterns_back, inputs, count, weights + W::tables, weights + W::matrices, ggrid, grid,
               ng, gtable, tap_part);
        reduce(tap_part, blocks, SLOTS * WIDE * WIDE, grads + W::matrices);
        LAUNCH(blocks_of(PATTERN_ROWS * WIDE, 256), 256, k_table_grads, gtable, PATTERN_ROWS * WIDE, grads + W::tables);
    }

  private:
    template <class F>
    void tiles(int count, F each) const { othello::tiles(count, each, boards_a_tile); }
    const real_t* trunk_before(int i) const { return trunk[i - 1] == trunk[i] ? nullptr : trunk[i - 1]; }

    // rows of `width` numbers, each moved by its column's offset (then a ReLU)
    template <bool RELU>
    static void offset(real_t* map, int rows, int width, const real_t* offsets) {
        const size_t numbers = size_t(rows) * width;
        LAUNCH(blocks_of(numbers, 256), 256, othello::k_offset<RELU>, map, numbers, width, offsets);
    }

    const int boards_a_tile = tile, backs_a_block = back_boards;  // as they were when it was made
    compute_t* cast;  // the first of the weights
    // Kept for backward: the trunk before each block and after the last; what the stem and each block
    // added to it, before its normalization; each block's gates' convolution's output, its scan's and
    // its first layer's, and the features it pools and what they add and scale by
    real_t* trunk[BLOCKS + 1];
    compute_t *added[BLOCKS + 1], *gates[BLOCKS], *filtered[BLOCKS], *expanded[BLOCKS], *heads;
    real_t *mixed[BLOCKS], *film[BLOCKS];
    uint8_t *mixed_ties[BLOCKS], *ties;
    // of the patterns: the pre-multiplied table, what they give each square, and that as the trunk's channels
    compute_t *grid = nullptr, *placed = nullptr;
    real_t *fused = nullptr, *ggrid = nullptr;
    unsigned long long* gtable = nullptr;  // a sum of whole numbers
    // of an ATTENTIVE margin: its hidden layer before the phase moves it, the phases, and what they do
    real_t *unphased = nullptr, *phases = nullptr, *phased = nullptr, *gphased = nullptr, *attended_part = nullptr;
    othello::Norm norm;
    real_t *pooled, *features, *inputs_of_hidden, *bias, *hidden;
    // gradients
    real_t *gtrunk, *gheads, *ggates, *gpooled, *gfeatures, *gfilm, *gmixed, *gbias, *ghidden;
    compute_t *gc, *gh;
    real_t* stem_grads = device<real_t>(C * othello::STEM);
    compute_t *tile_a, *tile_b;             // one tile's
    real_t *part, *tap_part, *sums;         // partial sums, a row a thread block, and sums of those
    const real_t *aux_gspatial_ = nullptr, *aux_gpooled_ = nullptr;
};
