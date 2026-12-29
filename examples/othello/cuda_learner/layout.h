// The one network this learner trains, resnet:4x64,block=convnext,layout=pre,expand=2,
// dw_taps=rays,heads=pooled, as offsets into flat arrays: its parameters, and the
// statistics of its batch normalizations. Everything here is a compile-time constant.
#pragma once
#include <cstdint>

#ifdef __CUDACC__
#define HD __host__ __device__
#else
#define HD
#endif

constexpr int BLOCKS = 4;
constexpr int C = 64;         // the trunk's channels
constexpr int H = 128;        // a block's hidden channels
constexpr int HEAD = 32;      // channels of each head's convolution
constexpr int HEADS = 96;     // the three convolutions of the heads, run as one: policy,
                              // policy's pooled features, value
constexpr int POOLED = 64;    // a head's features pooled over the board: means, then maxima
constexpr int HIDDEN = 256;   // the value head's hidden layer
constexpr int TAPS = 57;      // a depthwise filter's weights: its centre and 7 along each ray
constexpr int ACTIONS = 65;   // the squares, then a pass
constexpr float BN_EPS = 1e-5f, BN_MOMENTUM = 0.9f;

// The depthwise filters' taps in game.RAY_TAPS' order: the 9 (dy, dx) steps in turn, 7
// distances along each and the centre alone in the middle.
struct Tap {
    int dy, dx;
};
HD constexpr Tap tap(int t) {
    if (t == 28) return {0, 0};
    const int u = t < 28 ? t : t - 1;
    const int d = u / 7 < 4 ? u / 7 : u / 7 + 1, k = u % 7 + 1;
    return {k * (d / 3 - 1), k * (d % 3 - 1)};
}
// the square a tap reads from square `sq`, or -1 off the board
HD constexpr int tapped(int sq, int t) {
    const int r = sq / 8 + tap(t).dy, c = sq % 8 + tap(t).dx;
    return r >= 0 && r < 8 && c >= 0 && c < 8 ? r * 8 + c : -1;
}

// Offsets into the parameters' flat array. Matrices are (outputs, inputs), row by row.
struct Params {
    static constexpr int stem = 0;                        // (C, 2 planes, 3, 3)
    static constexpr int stem_a = stem + C * 18;          // normalizations: scale a, offset b
    static constexpr int stem_b = stem_a + C;
    static constexpr int blocks = stem_b + C;
    // in each block
    static constexpr int dw = 0;                          // (C, TAPS)
    static constexpr int dw_a = dw + C * TAPS, dw_b = dw_a + C;
    static constexpr int expand = dw_b + C;               // (H, C)
    static constexpr int expand_a = expand + H * C, expand_b = expand_a + H;
    static constexpr int project = expand_b + H;          // (C, H)
    static constexpr int project_a = project + C * H, project_b = project_a + C;
    static constexpr int block_size = project_b + C;
    static constexpr int block(int i) { return blocks + i * block_size; }
    static constexpr int final_a = blocks + BLOCKS * block_size, final_b = final_a + C;
    static constexpr int heads = final_b + C;             // (HEADS, C)
    static constexpr int heads_a = heads + HEADS * C, heads_b = heads_a + HEADS;
    static constexpr int pool_linear = heads_b + HEADS;   // (HEAD, POOLED), no offset
    static constexpr int square = pool_linear + HEAD * POOLED;  // (HEAD)
    static constexpr int pass_w = square + HEAD;          // (POOLED)
    static constexpr int pass_b = pass_w + POOLED;
    static constexpr int hidden_w = pass_b + 1;           // (HIDDEN, POOLED)
    static constexpr int hidden_b = hidden_w + HIDDEN * POOLED;
    static constexpr int value_w = hidden_b + HIDDEN;     // (HIDDEN)
    static constexpr int value_b = value_w + HIDDEN;
    static constexpr int size = value_b + 1;
};
using P = Params;

// Offsets into the arrays of the normalizations' statistics, a value a channel.
struct Norms {
    static constexpr int stem = 0;
    static constexpr int dw(int i) { return C + i * (C + H + C); }
    static constexpr int expand(int i) { return dw(i) + C; }
    static constexpr int project(int i) { return expand(i) + H; }
    static constexpr int final_ = C + BLOCKS * (C + H + C);
    static constexpr int heads = final_ + C;
    static constexpr int size = heads + HEADS;
};
using N = Norms;

// A named tensor in the parameters. Weight decay, and the average's rescaling to its
// weights' norms, are for `decayed` ones: JAX's arrays of 2 or more dimensions, each head's
// convolution its own. `frozen` offsets never move: the next normalization cancels them.
struct Tensor {
    char name[28];
    int offset, size;
    int shape[4];
    int dims;
    bool decayed, frozen;
};
int tensors(const Tensor** out);  // params.cpp

// A replay buffer row, packed from a SelfplaySample; and that struct (CONTRACT.md, 3)
struct SelfplaySample {
    uint64_t me, opp, legal;
    uint32_t visits[65];
    float root_q;
    uint32_t weight_version, game_id;
    uint8_t legal_pass;
    int8_t outcome, margin;
    uint8_t cur_player, ply, pad[3];
};
static_assert(sizeof(SelfplaySample) == 304);
