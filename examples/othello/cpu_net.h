// An Othello ResNet's forward pass on CPU, int8 in the convolutions and float everywhere else, one position at a time: what `cpu_net.py` builds from a trained network, for
// `cpu_search.cpp`'s engine. It covers basic blocks in either layout, with BatchNorm folded into the
// convolutions or normalizations between them, global pooling biases (and ConvNeXt blocks' FiLM
// scales), the stem's disc-count parity and square-orbit biases, and the pooled heads (see
// `core.networks.azresnet`).
//
// Each convolution takes 8-bit unsigned inputs (a scale and a zero point for the whole tensor, from
// calibration) and 8-bit signed weights (a scale for each output channel; the stem's 16-bit), sums in 32-bit integers, and
// writes float outputs, acc * scale + bias, which per-square normalizations, the residual sum and the
// global pooling then take in float, in as few passes over the board as they can: a normalization, its
// ReLU and the next convolution's quantized input in one, where OpenVINO runs separate ops (see
// `Lanes`). The stem's input is the discs, 0 or 1, so its sums are looked up (`stem`).
//
// The convolutions come in three kernels, for the levels engines ship builds for: AVX-512 with VNNI
// (x86-64-v4), 4 products a lane an instruction; AVX2 (x86-64-v3), Winograd's F(2x2, 3x3) in 16-bit
// integers, or with AVX-VNNI (Intel's client chips from Alder Lake) directly as AVX-512's at half the
// width; and ARM's NEON with the dot product (ARMv8.2, Apple's M1 on), 4 products a lane. All of them
// sum exactly the same integers. Elsewhere the library builds without the network.
#pragma once

#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VNNI__)
#define NET_ISA 2
#elif defined(__AVX2__) && defined(__FMA__)
#define NET_ISA 1
#elif defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
#define NET_ISA 3
#else
#define NET_ISA 0
#endif
#define NET_NATIVE (NET_ISA > 0)

#if defined(__x86_64__)
#include <immintrin.h>
#elif defined(__aarch64__)
#include <arm_neon.h>
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

// a profiler's mark at the end of each stage of `forward` (see `profile_native.cpp`), by default none
#ifndef NET_STAGE
#define NET_STAGE(name)
#endif

namespace net {

constexpr int SQUARES = 64;
// the orbits of the board's squares under its 8 symmetries (rotations and reflections)
constexpr int ORBITS = 10;
// each square's orbit, as `core.networks.azresnet.board_orbits(8, 8)` numbers them: its unordered
// pair of distances to the nearest edge across rows and columns (lo <= hi, both 0 to 3), in order
// of lo, then hi
constexpr std::array<uint8_t, SQUARES> ORBIT = [] {
    std::array<uint8_t, SQUARES> orbit{};
    for (int sq = 0; sq < SQUARES; sq++) {
        const int a = std::min(sq / 8, 7 - sq / 8), b = std::min(sq % 8, 7 - sq % 8);
        const int lo = std::min(a, b), hi = std::max(a, b);
        orbit[sq] = (uint8_t)(lo * 4 - lo * (lo - 1) / 2 + hi - lo);  // lo's pairs after the smaller lo's
    }
    return orbit;
}();
// the input of a 3x3 convolution: the board with a border of a square all round
constexpr int PADDED = 100;
// AVX2's Winograd convolutions: the board's 2x2 tiles of outputs, 4 by 4
constexpr int TILES = 16;
// and the planes of their transformed input, one for each of the 16 transformed values, (16 tiles,
// cin), with a cache line between them: unpadded, 128 channels would put all 16 a power of two (4 KB)
// apart, in one set of any cache that indexes by the address's low bits
inline size_t winograd_plane(int cin) { return (size_t)TILES * cin + 32; }

// a convolution's quantized input: 8 bits for VNNI, widened to 16 for AVX2, and for NEON, whose dot
// product takes signed bytes, less 128, which `Conv::offset` adds back
#if NET_ISA == 2
using Activation = uint8_t;
#elif NET_ISA == 3
using Activation = int8_t;
#else
using Activation = int16_t;
#endif
constexpr int ACTIVATION_SHIFT = NET_ISA == 3 ? 128 : 0;
// AVX2's ConvNeXt project without AVX-VNNI (`NET_SPLIT1`) multiplies bytes too, by vpmaddubsw, whose
// sums of two products saturate at 16 bits: its inputs, a in 0..255, are kept as bytes min(a, 127),
// where no sum of two products by weights within +-127 saturates, and the rest, a - 127 for the few
// above (ReLU's outputs: 0.1-0.5% of them in trained nets), added to the sums apart (`Residuals`), so
// the sums are the exact ones still. Its expand stays in 16 bits (vpmaddwd): its input, the depthwise
// filter's, centres on its zero point, and would leave any such window too often. (Level v3-7bit's
// inputs are all within 0..127, both 1x1s' in bytes: see `seven_bit`.)
#if NET_ISA == 1 && !defined(__AVXVNNI__) && !defined(NET_SEVEN_BIT)
#define NET_SPLIT1 1
#else
#define NET_SPLIT1 0
#endif
// the largest value a 1x1's quantized input takes (`seven_bit`'s 127)
#if NET_ISA == 1 && defined(NET_SEVEN_BIT) && !defined(__AVXVNNI__)
constexpr int INPUT1_TOP = 127;
#else
constexpr int INPUT1_TOP = 255;
#endif
// a ConvNeXt block's 1x1 convolutions' input, unpadded: bytes (NEON's signed); but `NET_SPLIT1`'s
// expand's in 16 bits (vpmaddwd)
#if NET_ISA == 3
using Input1 = int8_t;
#else
using Input1 = uint8_t;
#endif
#if NET_SPLIT1
using ExpandInput = int16_t;
#else
using ExpandInput = Input1;
#endif
// where square `s`'s channel `ch` goes in such an input of `cin` channels: (64, cin), or for i8mm in
// pairs of neighbouring squares, (32 pairs, cin / 8, 2 squares, 8 channels), as smmla takes them
inline size_t input1_at(int s, int ch, int cin) {
#if NET_ISA == 3 && defined(__ARM_FEATURE_MATMUL_INT8)
    return ((size_t)(s >> 1) * (cin >> 3) + (ch >> 3)) * 16 + (s & 1) * 8 + (ch & 7);
#else
    return (size_t)s * cin + ch;
#endif
}

// an allocator of memory 64-byte aligned, for vector loads that don't straddle cache lines
template <class T>
struct Aligned {
    using value_type = T;
    Aligned() = default;
    template <class U>
    Aligned(const Aligned<U>&) {}
    T* allocate(size_t n) { return (T*)::operator new(n * sizeof(T), std::align_val_t(64)); }
    void deallocate(T* p, size_t) { ::operator delete(p, std::align_val_t(64)); }
    template <class U>
    bool operator==(const Aligned<U>&) const { return true; }
    template <class U>
    bool operator!=(const Aligned<U>&) const { return false; }
};

struct Conv {
    int cin = 0, cout = 0, k = 3;
    // the weights for the kernel (see `pack`)
    std::vector<int8_t, Aligned<int8_t>> packed;
    std::vector<int16_t, Aligned<int16_t>> packed16;
    std::vector<float> scale, bias;  // of each output: acc * scale + bias
    std::vector<int32_t> offset;  // NEON: 128 times each output's weights' sum
    // `NET_SPLIT1`'s project: the weights in 16 bits by pairs of inputs, [cin / 2][cout][2], for `Residuals`
    std::vector<int16_t, Aligned<int16_t>> columns;
    std::vector<int32_t> shifts;  // AVX-VNNI's 3x3: where each tap's 4 channels are, from a patch's first
    std::vector<int16_t, Aligned<int16_t>> table;  // the stem's, in place of the packed weights (see `stem_table`)
    std::vector<float> inverse;  // of each input channel: its quantization is round(x * inverse) + zero_point
    int zero_point = 0;
    int top = 255;  // the quantized input's largest value (127 for `seven_bit`'s)
#if NET_ISA == 2
    std::vector<int8_t> raw_q;  // 1x1 weights in (cout, cin) order, for fast-path repacking at load time
#endif
};

enum NormType { NORM_NONE = 0, NORM_AFFINE = 1, NORM_CHANNEL = 2 };

// of each square's channels: none; x * a + c; or (x - mean) / sqrt(var + eps) * a + c, the mean and
// variance over the square's channels
struct Norm {
    int type = NORM_NONE;
    int channels = 0;
    std::vector<float> a, c;
    float eps = 1e-5f;
};

struct Linear {
    int in = 0, out = 0;
    std::vector<float> w;  // (out, in)
    std::vector<float> b;
    // x86: `w`'s outputs in blocks of a vector's width V (16 or 8), each block's weights in the order
    // `linear` reads them, [in / V][V outputs][V inputs], so that it reads one stream (`set_linear`)
    std::vector<float, Aligned<float>> packed;
};

// a depthwise filter in float, each channel on its own (a ConvNeXt block's, its BatchNorm folded
// in): y = bias + the taps' products in order, those off the board adding nothing
struct Depthwise {
    std::vector<int> dy, dx;  // each tap's offset, in order of dy, then dx
    std::vector<float, Aligned<float>> w;  // (taps, channels)
    std::vector<float, Aligned<float>> bias;  // (channels)
    // by `prepare`: whether the taps are the rays (the row, the column and both diagonals, 7
    // squares each way, 57 taps), which `depthwise` has a kernel of its own for
    bool rays = false;
    // and the rays' weights by vectors of channels, each vector's taps in one run: (channels / V,
    // taps, V) for the level's vector width V, read in order
    std::vector<float, Aligned<float>> ray_w;
    // Or a gated scan (see `gated_scan.GatedScan`), when `scan`: along the 8 directions
    // `SCAN_DY`/`SCAN_DX`, `length` steps each, every tap's weight multiplied by the gates of the
    // squares between it and the output. The gates sigmoid(gate_w x + gate_b) of the trunk x, the
    // gate BatchNorm and offset folded in, each shared by `channels / gates` channels in a row
    bool scan = false;
    int length = 0, gates = 0;
    std::vector<float, Aligned<float>> gate_w;  // (gates, channels)
    std::vector<float, Aligned<float>> gate_b;  // (64 gates): each square's gate_b in turn
    // the first block of a pre net: its gates' sums as a function of the discs (`fold_disc_gates`),
    // (3, 64, gates), each of a square's 3 rows' patterns' sums as `stem_table`'s, then (2,
    // disc_orbits, gates) constants: the stem's bias's sums (`Net::stem_bias`'s, by disc-count
    // parity and the square's orbit, of `disc_orbits`) and gate_b
    std::vector<float, Aligned<float>> disc_gates;
    int disc_orbits = 1;
    // the scan's weights by vectors of channels, (channels / V, 1 + 8 length, V): the square's own,
    // then each direction's, from 1 step to `length`
    std::vector<float, Aligned<float>> scan_w;
};

// the gated scan's directions, as `examples/othello/gated_scan.py`'s DIRECTIONS
constexpr int SCAN_DY[8] = {-1, -1, -1, 0, 0, 1, 1, 1};
constexpr int SCAN_DX[8] = {-1, 0, 1, -1, 1, -1, 0, 1};

// the float vector's width: AVX-512's 16, AVX2's 8, NEON's 4
constexpr int FLOAT_LANES = NET_ISA == 2 ? 16 : NET_ISA == 1 ? 8 : 4;

// sets `d.rays` and `d.ray_w`
inline void prepare(Depthwise& d) {
    std::vector<std::pair<int, int>> rays, taps;
    for (int dy = -7; dy <= 7; dy++)
        for (int dx = -7; dx <= 7; dx++)
            if (dy == 0 || dx == 0 || dy == dx || dy == -dx) rays.emplace_back(dy, dx);
    for (size_t t = 0; t < d.dy.size(); t++) taps.emplace_back(d.dy[t], d.dx[t]);
    d.rays = taps == rays;
    d.ray_w.clear();
    if (!d.rays) return;
    const int T = (int)taps.size(), C = (int)d.bias.size(), V = FLOAT_LANES;
    for (int v = 0; v < C; v += V)
        for (int t = 0; t < T; t++) d.ray_w.insert(d.ray_w.end(), d.w.begin() + (size_t)t * C + v, d.w.begin() + (size_t)t * C + v + V);
}

// makes `d` a gated scan of `length` steps and `gates` gate channels, for `channels` channels: `w`,
// (channels, 1 + 8 length), the square's own weight then each direction's in `SCAN_DY` order, from 1
// step out; `bias`, (channels); `gate_w`, (gates, channels); `gate_b`, (gates)
inline void prepare_scan(Depthwise& d, int channels, int length, int gates, const float* w, const float* bias,
                         const float* gate_w, const float* gate_b) {
    const int T = 1 + 8 * length, C = channels, V = FLOAT_LANES;
    d.scan = true;
    d.rays = false;
    d.length = length;
    d.gates = gates;
    d.dy.clear();
    d.dx.clear();
    d.bias.assign(bias, bias + C);
    d.gate_w.assign(gate_w, gate_w + (size_t)gates * C);
    d.gate_b.clear();
    for (int sq = 0; sq < 64; sq++) d.gate_b.insert(d.gate_b.end(), gate_b, gate_b + gates);
    d.gate_b.resize(d.gate_b.size() + 64, 0.0f);  // room for a vector's loads past the end
    d.scan_w.assign((size_t)C * T, 0.0f);
    for (int c = 0; c < C; c++)
        for (int t = 0; t < T; t++) d.scan_w[((size_t)(c / V) * T + t) * V + c % V] = w[(size_t)c * T + t];
}

// A basic block (conv1, conv2), or with `convnext` ConvNeXt's (pre layout only): x + project(relu(
// expand(y) + pool bias)), y = dw(x), the pool bias from the last `pool_channels` of y; with
// `pool_gamma` (FiLM), relu(expand(y) * (1 + tanh(pool_gamma(pooled))) + pool bias).
struct Block {
    Conv conv1, conv2;
    Norm norm1, norm2;
    int pool_channels = 0;
    Linear pool;
    Linear pool_gamma;  // out 0 for none
    bool convnext = false;
    Depthwise dw;
    Conv expand, project;
};

struct Net {
    int channels = 0;
    bool pre = false;
    int head_channels = 0;
    Conv stem;
    Norm stem_norm;
    std::vector<float> parity_bias;  // (channels), empty unless the network adds disc-count parity
    std::vector<float> orbit_bias;  // (ORBITS, channels), empty unless it adds a bias by square orbit
    // the stem's bias for each disc-count parity (even, odd) and square orbit, (2, orbits,
    // channels): stem.bias, -/+ parity_bias but when stem_norm is active, + orbit_bias, its orbits
    // ORBITS, or 1 without orbit_bias (see `update_stem_bias`)
    std::vector<float> stem_bias;
    int stem_orbits = 1;
    Norm stem_norm_parity[2];  // stem_norm with c -/+ parity_bias when !pre and stem_norm is active
    std::vector<Block> blocks;
    Norm final_norm;
    // the heads' three 1x1 convolutions in one, to 3 * head_channels: policy, its pooled part, value
    Conv head;
    Norm policy_norm, pool_norm, value_norm;
    // value_out: 1 output, the value's tanh; or 3, the logits of a win, a draw and a loss (see
    // `head_value`)
    Linear pool_linear, pass_linear, value_hidden, value_out;
    // what a draw is worth to a win/draw/loss value head
    float draw_value = 0.0f;
    std::vector<float> square_w;  // (head_channels)
    std::vector<float> x_absmax;  // optional calibrated (blocks + 1, channels) per-channel absmax of trunk x
    // optional calibrated (blocks, channels) largest partial sum of each block's gated scan, bias left out
    std::vector<float> scan_absmax;
#if NET_ISA == 2
    struct FastScan64Block {
        bool has_pool = false, has_film = false;
        alignas(64) float x_inv_orig[64];
        alignas(64) float x_scale_orig[64];
        alignas(64) int16_t x_rescale_p[64];
        alignas(64) float proj_to_i16_m[64];
        alignas(64) float proj_to_i16_b[64];
        alignas(64) float proj_scale[64];
        alignas(64) float proj_bias[64];
        alignas(64) int16_t gate_w_i16[16][32];
        alignas(64) float gate_scale_i16[16];
        alignas(64) float gate_b2_i16[16];
        alignas(64) float gate_w_f32[8][64];
        alignas(64) float gate_b2_f32[16];
        std::vector<float, Aligned<float>> disc_gates;
        int disc_orbits = 1;
        alignas(64) int16_t scan_w_i16[2][57][32];
        alignas(64) float scan_w_scale_p[64];  // w_scale * 32768 in packs32_i16 order (for dynamic mode)
        alignas(64) float scan_bias_p[64];     // dw.bias in packs32_i16 order
        alignas(64) float exp_inv_p[64];       // expand.inverse in packs32_i16 order
        int exp_zero_point = 0;
        alignas(64) int16_t scan_exp_m16[2][32];
        alignas(64) int16_t scan_exp_b16[2][32];
        alignas(64) uint16_t scan_exp_sh[2][32];
        alignas(64) float scan_pool_mean_s[16];
        alignas(64) float scan_pool_max_s[16];
        alignas(64) float scan_pool_b[16];
        alignas(64) float scan_pool_w_scale[16]; // w_scale * 32768 for orig ch 48..63 (for dynamic mode)
        alignas(64) int8_t pf_q[256 * 32];
        alignas(64) float pf_wscale[256];
        alignas(64) int32_t pf_wsum[256];
        alignas(64) float pf_b[256];
        alignas(64) float exp_scale_p[128];
        alignas(64) float exp_bias_p[128];
        alignas(64) float proj_inv_p[128];
        alignas(64) float exp_scale_nofilm[128];
        alignas(64) float exp_bias_nofilm[128];
        alignas(64) int8_t exp_64_q[2 * 16 * 4 * 64];
        alignas(64) int8_t exp_64_q_dyn[2 * 16 * 4 * 64]; // input c4 matches packs32+packus16 of packs32_i16
        alignas(64) int8_t proj_tile_q[32 * 4 * 64];
    };
    struct FastScan64 {
        bool enabled = false;
        bool calibrated = false;
        std::vector<FastScan64Block, Aligned<FastScan64Block>> blocks;
        alignas(64) float fn_i16_m[64];
        alignas(64) float fn_i16_b[64];
        alignas(64) float fn_f32_m[64];
        alignas(64) float fn_f32_b[64];
        std::vector<int8_t, Aligned<int8_t>> head_packed_i16;
        std::vector<int8_t, Aligned<int8_t>> head_packed_f32;
    } fast64;
#endif
};

// The most `forward`'s buffers on the stack hold: a block's pooled channels, a block's widths after its
// pool's bias (a ConvNeXt block's expanded channels, a basic block's conv2 inputs), the heads' channels,
// the value's hidden units, and the pass's and value's outputs.
constexpr int MAX_POOLED = 512, MAX_WIDTH = 1024, MAX_HEAD = 128, MAX_HEAD_OUT = 16;

// What of `n` is too big for `forward`'s buffers (`MAX_POOLED` and the rest), or nullptr if none is.
inline const char* too_big(const Net& n) {
    const auto fits = [](const Linear& l, int in, int out) { return l.in <= in && l.out <= out; };
    for (const Block& b : n.blocks) {
        if (b.pool_channels > MAX_POOLED) return "a block's pool_channels";
        if (b.convnext && b.expand.cout > MAX_WIDTH) return "a block's expanded channels";
        if (!b.convnext && b.pool_channels &&
            (n.channels - b.conv2.cin > MAX_POOLED || b.conv2.cin > MAX_WIDTH))
            return "a block's pool-biased channels";
        if (!fits(b.pool, 2 * MAX_POOLED, MAX_WIDTH)) return "a block's pool";
        if (!fits(b.pool_gamma, 2 * MAX_POOLED, MAX_WIDTH)) return "a block's FiLM";
    }
    if (n.head_channels > MAX_HEAD) return "head_channels";
    if (!fits(n.pool_linear, 2 * MAX_HEAD, MAX_HEAD)) return "the heads' pool";
    if (!fits(n.pass_linear, 2 * MAX_HEAD, MAX_HEAD_OUT)) return "the pass";
    if (!fits(n.value_hidden, 2 * MAX_HEAD, MAX_WIDTH)) return "the value's hidden layer";
    if (!fits(n.value_out, MAX_WIDTH, MAX_HEAD_OUT)) return "the value's output";
    return nullptr;
}

// `l` of `in` inputs and `out` outputs, `w` (out, in) and `b` (out), with its packed weights
inline void set_linear(Linear& l, int in, int out, const float* w, const float* b) {
    l.in = in;
    l.out = out;
    l.w.assign(w, w + (size_t)in * out);
    l.b.assign(b, b + out);
    l.packed.clear();
#if NET_ISA == 1 || NET_ISA == 2
    constexpr int V = NET_ISA == 2 ? 16 : 8;  // the x86 vector's width
    if (in % V) return;
    l.packed.reserve((size_t)in * (out - out % V));
    for (int o = 0; o + V <= out; o += V)
        for (int i = 0; i < in; i += V)
            for (int k = 0; k < V; k++) {
                const float* row = w + (size_t)(o + k) * in + i;
                l.packed.insert(l.packed.end(), row, row + V);
            }
#endif
}

// The project's inputs above 127 (`NET_SPLIT1`): each square's channels' a - 127, or 0, as bytes,
// written for every channel without a test. `start_sums` then gives each square's row of sums to
// start from: zeros, or for a square with any above (one in 5 to 10 in trained nets) its row of
// `rows` with theirs added.
struct Residuals {
    int cin = 0;
    std::vector<uint8_t, Aligned<uint8_t>> dense;  // (64, cin)
    const int32_t* start[SQUARES];
    std::vector<int32_t, Aligned<int32_t>> rows, zeros;  // (64, cout), (cout)
    void reserve(int in, int cout) {
        cin = in;
        dense.assign((size_t)SQUARES * cin, 0);
        rows.assign((size_t)SQUARES * cout, 0);
        zeros.assign(cout, 0);
    }
};

// square `s`'s quantized values `a`, (cin), into a project's input `in` as the kernels write it (and
// for `NET_SPLIT1` those above 127 to `rest`), one at a time: for checks
inline void put_square1(const Conv& c, int s, const int* a, Input1* in, Residuals& rest) {
    for (int ch = 0; ch < c.cin; ch++) {
        const int v = a[ch] - ACTIVATION_SHIFT;
        in[input1_at(s, ch, c.cin)] = (Input1)(NET_SPLIT1 ? std::min(v, 127) : v);
        if (NET_SPLIT1) rest.dense[(size_t)s * c.cin + ch] = (uint8_t)(v - std::min(v, 127));
    }
}

// what a forward pass writes as it goes, one to a thread
struct Scratch {
    std::vector<Activation, Aligned<Activation>> padded;  // (100, max channels), a convolution's input
    std::vector<float, Aligned<float>> x, y, h;   // (64, max channels): the trunk, a block's middle, the heads
    std::vector<int16_t, Aligned<int16_t>> winograd;  // (16 planes, `winograd_plane`): AVX2's transformed input
    std::vector<uint8_t, Aligned<uint8_t>> bytes;  // AVX-VNNI: `padded` as bytes
    // i8mm: the padded input in pairs of neighbouring squares, from even and from odd columns
    std::vector<int8_t, Aligned<int8_t>> pairs;
    // a ConvNeXt block's expand's and project's inputs (see `input1`)
    std::vector<ExpandInput, Aligned<ExpandInput>> expand_in;
    std::vector<Input1, Aligned<Input1>> project_in;
    Residuals project_rest;  // `NET_SPLIT1`
    // a gated scan's gates: each square's, (64, gates); in the scan's layout, then the trunk copied
    // by vectors of channels (see `scan_gates`), (2, channels / W, 64, W)
    std::vector<float, Aligned<float>> gates, gate_x;
    int patterns[10 * 8];  // `stem`'s rows' patterns of discs
    int parity = 0;  // 0 if the board's disc count is even, 1 if odd
#if NET_ISA == 2
    std::vector<int16_t, Aligned<int16_t>> x_i16, g_i16;  // (64, 64) for FastScan64
#endif
    explicit Scratch(const Net& n) {
        if (const char* what = too_big(n)) throw std::length_error(std::string("too big for net::forward: ") + what);
        int c = std::max(n.channels, 4), hidden = 0, most_gates = 0;
        for (const Block& b : n.blocks) hidden = std::max(hidden, b.expand.cout);
        for (const Block& b : n.blocks) most_gates = std::max(most_gates, b.dw.gates);
        gates.assign((size_t)SQUARES * most_gates + 64, 0);
        gate_x.assign((size_t)2 * SQUARES * c, 0);
        expand_in.assign((size_t)SQUARES * c + 64, 0);
        project_in.assign((size_t)SQUARES * hidden + 64, 0);
        if (NET_SPLIT1) project_rest.reserve(hidden, c);
        // and room for NEON's loads of 16 channels past the last square's
        padded.assign((size_t)PADDED * c + 16, 0);
#if NET_ISA == 1 && defined(__AVXVNNI__)
        bytes.assign((size_t)PADDED * c + 32, 0);  // and room for the last 32's store
#elif NET_ISA == 1
        winograd.assign(16 * winograd_plane(c), 0);
#endif
        pairs.assign((size_t)10 * 9 * 16 * ((c + 7) / 8), 0);  // 10 rows of 9 pairs, by eights of channels
        x.assign((size_t)SQUARES * c, 0);
        y.assign((size_t)SQUARES * c, 0);
        h.assign((size_t)SQUARES * std::max(c, 3 * n.head_channels), 0);
#if NET_ISA == 2
        if (n.fast64.enabled) {
            x_i16.assign((size_t)SQUARES * 64, 0);
            g_i16.assign((size_t)SQUARES * 64, 0);
        }
#endif
    }
};

#if NET_NATIVE
inline int32_t load_u32(const void* p) {
    int32_t v;
    std::memcpy(&v, p, 4);
    return v;
}
inline int64_t load_u64(const void* p) {
    int64_t v;
    std::memcpy(&v, p, 8);
    return v;
}

// The 1x1 kernels' loops over their fixed tile, unrolled before GCC places the sums: arrays of
// vectors in loops it unrolls only later stay on the stack, a store and a load on every sum's chain.
#define NET_UNROLL _Pragma("GCC unroll 16")
#define NET_INLINE __attribute__((always_inline)) inline

#if NET_ISA == 2
// Inline-asm VNNI dot products: avoids GCC 13's extra vmovdqa copies and ZMM spills around
// _mm512_dpbusd_epi32 in register-tight inner loops, bit-identical to the intrinsics.
NET_INLINE __m512i dpbusd(__m512i acc, __m512i a, __m512i b) {
    asm("vpdpbusd %2, %1, %0" : "+v"(acc) : "v"(a), "v"(b));
    return acc;
}
NET_INLINE __m512i dpwssd(__m512i acc, __m512i a, __m512i b) {
    asm("vpdpwssd %2, %1, %0" : "+v"(acc) : "v"(a), "v"(b));
    return acc;
}

// One output row of a convolution, `RO` blocks of 16 outputs from `o`, for the 8 squares of row `y`.
// The tile is the board's row by two blocks: 16 sums, 8 broadcast inputs and 2 weight vectors, 26 of
// AVX-512's 32 registers, each weight used 8 times. It follows from the instruction set, not from
// any one CPU's caches or timings. A kernel row's three taps and all their channels are one run of
// both the padded input (3 squares of `cin`) and the packed weights, so each is one loop. Out of
// line: GCC's copies inlined into `forward` keep some sums on the stack.
template <int K, int RO>
__attribute__((noinline)) void conv_row(const Conv& c, const int8_t* w, const uint8_t* in, int y, int o, float* out,
                                        int out_stride, bool add) {
    const int cin = c.cin;
    const int steps = K * cin / 4;  // a kernel row's 4 channels at a time
    __m512i acc[8][RO];
    for (int i = 0; i < 8; i++)
        for (int r = 0; r < RO; r++) acc[i][r] = _mm512_setzero_si512();
    auto step = [&](const uint8_t* row, const int8_t* wt, int j) {
        __m512i a[8];
        for (int i = 0; i < 8; i++) a[i] = _mm512_set1_epi32(load_u32(row + i * cin + 4 * j));
        for (int r = 0; r < RO; r++) {
            __m512i wv = _mm512_loadu_si512(wt + (j * RO + r) * 64);
            for (int i = 0; i < 8; i++) acc[i][r] = dpbusd(acc[i][r], a[i], wv);
        }
    };
    for (int dy = 0; dy < K; dy++) {
        // the 1x1's one tap is the 3x3's middle
        const uint8_t* row = in + ((y + (K == 3 ? dy : 1)) * 10 + (K == 3 ? 0 : 1)) * cin;
        const int8_t* wt = w + (size_t)dy * steps * RO * 64;
        int j = 0;
        for (; j + 2 <= steps; j += 2) {
            step(row, wt, j);
            step(row, wt, j + 1);
        }
        if (j < steps) step(row, wt, j);
    }
    for (int r = 0; r < RO; r++) {
        __m512 m = _mm512_loadu_ps(c.scale.data() + o + 16 * r);
        __m512 b = _mm512_loadu_ps(c.bias.data() + o + 16 * r);
        for (int i = 0; i < 8; i++) {
            float* dst = out + (y * 8 + i) * out_stride + o + 16 * r;
            __m512 v = _mm512_fmadd_ps(_mm512_cvtepi32_ps(acc[i][r]), m, b);
            _mm512_storeu_ps(dst, add ? _mm512_add_ps(_mm512_loadu_ps(dst), v) : v);
        }
    }
}

// A 1x1 convolution's (the heads') 4 squares from `first`, of one row, by 48 outputs from `o`: 12
// sums, 3 weight vectors and a broadcast input. Its sums take only cin / 4 multiply-adds each, so the
// tile is narrower than the 3x3's, to keep them in registers.
NET_INLINE void conv_1x1(const Conv& c, const int8_t* w, const uint8_t* in, int first, int o, float* out,
                         int out_stride) {
    __m512i acc[4][3];
    NET_UNROLL for (int i = 0; i < 4; i++) NET_UNROLL for (int r = 0; r < 3; r++) acc[i][r] = _mm512_setzero_si512();
    const uint8_t* row = in + ((first / 8 + 1) * 10 + first % 8 + 1) * c.cin;
    // channels come in 16s
    for (int c4 = 0; c4 < c.cin / 4; c4 += 4) {
        NET_UNROLL for (int u = 0; u < 4; u++) {
            __m512i wv[3];
            NET_UNROLL for (int r = 0; r < 3; r++) wv[r] = _mm512_loadu_si512(w + ((c4 + u) * 3 + r) * 64);
            NET_UNROLL for (int i = 0; i < 4; i++) {
                __m512i a = _mm512_set1_epi32(load_u32(row + i * c.cin + (c4 + u) * 4));
                NET_UNROLL for (int r = 0; r < 3; r++) acc[i][r] = dpbusd(acc[i][r], a, wv[r]);
            }
        }
    }
    NET_UNROLL for (int r = 0; r < 3; r++) {
        __m512 m = _mm512_loadu_ps(c.scale.data() + o + 16 * r);
        __m512 b = _mm512_loadu_ps(c.bias.data() + o + 16 * r);
        NET_UNROLL for (int i = 0; i < 4; i++)
            _mm512_storeu_ps(out + (first + i) * out_stride + o + 16 * r,
                             _mm512_fmadd_ps(_mm512_cvtepi32_ps(acc[i][r]), m, b));
    }
}

// a 1x1 convolution (the heads', never a residual), out of line: inlined into `convolve`, it moves
// the 3x3's timings
__attribute__((noinline)) inline void convolve_1x1(const Conv& c, Scratch& s, float* out, int out_stride) {
    for (int g = 0; g < c.cout / 48; g++)
        for (int sq = 0; sq < SQUARES; sq += 4)
            conv_1x1(c, c.packed.data() + (size_t)g * c.cin * 48, s.padded.data(), sq, 48 * g, out, out_stride);
}

// `c` of the padded input `in`, written to `out`, (64, out_stride), its first `c.cout` columns, or
// added to them if `add` (a residual)
inline void convolve(const Conv& c, Scratch& s, float* out, int out_stride, bool add = false) {
    if (c.k == 1) return convolve_1x1(c, s, out, out_stride);
    const Activation* in = s.padded.data();
    const int c4n = c.cin / 4;
    const int pairs = c.cout / 32;
    const size_t taps = (size_t)c.k * c.k;
    for (int g = 0; g < pairs; g++) {
        const int8_t* w = c.packed.data() + (size_t)g * taps * c4n * 128;
        for (int y = 0; y < 8; y++) conv_row<3, 2>(c, w, in, y, 32 * g, out, out_stride, add);
    }
    if (c.cout % 32) {
        const int8_t* w = c.packed.data() + (size_t)pairs * taps * c4n * 128;
        for (int y = 0; y < 8; y++) conv_row<3, 1>(c, w, in, y, 32 * pairs, out, out_stride, add);
    }
}

// A ConvNeXt block's 1x1 convolution (expand or project), of `in`, its unpadded input (`input1_at`):
// `S` squares from `s0` by `RO` blocks of 16 outputs from `o`, as the 3x3's tile (8 squares by 2
// blocks: 16 sums, 8 broadcast inputs, 2 weight vectors). Each output vector, acc * scale + `bias`,
// goes to `out.put(square, output, v)`. Weights [cout / 32][cin / 4][2][16][4], the last 16 alone.
template <int S, int RO, class Out>
__attribute__((noinline)) void conv1x1_tile(const Conv& c, const int8_t* w, const uint8_t* in, int s0, int o,
                                            const float* scale, const float* bias, const Out& out) {
    const int cin = c.cin;
    __m512i acc[S][RO];
    NET_UNROLL for (int i = 0; i < S; i++) NET_UNROLL for (int r = 0; r < RO; r++) acc[i][r] = _mm512_setzero_si512();
    const uint8_t* row = in + (size_t)s0 * cin;
#pragma GCC unroll 2
    for (int c4 = 0; c4 < cin / 4; c4++) {
        __m512i wv[RO];
        NET_UNROLL for (int r = 0; r < RO; r++) wv[r] = _mm512_loadu_si512(w + (c4 * RO + r) * 64);
        NET_UNROLL for (int i = 0; i < S; i++) {
            const __m512i a = _mm512_set1_epi32(load_u32(row + i * cin + 4 * c4));
            NET_UNROLL for (int r = 0; r < RO; r++) acc[i][r] = dpbusd(acc[i][r], a, wv[r]);
        }
    }
    NET_UNROLL for (int r = 0; r < RO; r++) {
        const __m512 m = _mm512_loadu_ps(scale + o + 16 * r), b = _mm512_loadu_ps(bias + o + 16 * r);
        NET_UNROLL for (int i = 0; i < S; i++)
            out.put(s0 + i, o + 16 * r, _mm512_fmadd_ps(_mm512_cvtepi32_ps(acc[i][r]), m, b));
    }
}

template <class Out>
inline void conv1x1(const Conv& c, const Input1* in, Residuals*, const float* scale, const float* bias,
                    const Out& out) {
    int o = 0;
    for (; o + 32 <= c.cout; o += 32)
        for (int s0 = 0; s0 < SQUARES; s0 += 8) conv1x1_tile<8, 2>(c, c.packed.data() + (size_t)o * c.cin, in, s0, o, scale, bias, out);
    if (o < c.cout)
        for (int s0 = 0; s0 < SQUARES; s0 += 8) conv1x1_tile<8, 1>(c, c.packed.data() + (size_t)o * c.cin, in, s0, o, scale, bias, out);
}
#elif NET_ISA == 1
// AVX2: 3x3 convolutions by Winograd's F(2x2, 3x3) in integers (but see AVX-VNNI's below), the 1x1
// directly. Each 2x2 tile of
// outputs comes from its 4x4 patch of the padded input: the patch is transformed (B^T d B: sums and
// differences, values within +-1020), multiplied value by value with the weights transformed (G g G^T,
// G doubled to whole numbers: within +-1143), summed over the input channels, and transformed back (A^T
// m A), which gives 4 times VNNI's sums exactly, in 16 products where the direct convolution takes 36.
// The products are 16-bit pairs summed into 32 bits (vpmaddwd, or vpdpwssd with AVX-VNNI): exact,
// and wrapping 32-bit sums cancel out as the outputs fit in 32 bits.
inline __m256i multiply_add(__m256i acc, __m256i a, __m256i b) {
#ifdef __AVXVNNI__
    return _mm256_dpwssd_avx_epi32(acc, a, b);
#else
    return _mm256_add_epi32(acc, _mm256_madd_epi16(a, b));
#endif
}

inline __m256i load16(const int16_t* p) { return _mm256_loadu_si256((const __m256i*)p); }
inline void store16(int16_t* p, __m256i v) { _mm256_storeu_si256((__m256i*)p, v); }

// each tile's patch of `in`, the padded input, (100, cin), transformed, to `v`, (16 values, 16 tiles,
// cin) in planes `winograd_plane` apart. 16 channels at a time; B^T d B's first half, down each column of
// the 4 rows of a row of tiles, is shared by the two tiles that overlap there. cin is a multiple of 4,
// not always of 16 (a block's second convolution takes only its unpooled channels), so a tile's last
// 16 may run into the next tile's first: the next tile's own, written after, put those right, as the
// groups go from the last down and the tiles in order (and the last tile's run into the plane's padding).
inline void winograd_input(const int16_t* in, int cin, int16_t* v) {
    const size_t plane = winograd_plane(cin);
    for (int ty = 0; ty < 4; ty++)
        for (int c = (cin - 1) / 16 * 16; c >= 0; c -= 16) {
            const int16_t* d = in + (size_t)ty * 20 * cin + c;
            // column x's 4 values, (d0 - d2, d1 + d2, d2 - d1, d1 - d3), at t[x % 4]
            __m256i t[4][4];
            auto column = [&](int x) {
                const int16_t* p = d + (size_t)x * cin;
                __m256i d0 = load16(p), d1 = load16(p + 10 * cin), d2 = load16(p + 20 * cin), d3 = load16(p + 30 * cin);
                __m256i* u = t[x % 4];
                u[0] = _mm256_sub_epi16(d0, d2);
                u[1] = _mm256_add_epi16(d1, d2);
                u[2] = _mm256_sub_epi16(d2, d1);
                u[3] = _mm256_sub_epi16(d1, d3);
            };
            column(0);
            column(1);
            _Pragma("GCC unroll 4") for (int tx = 0; tx < 4; tx++) {
                column(2 * tx + 2);
                column(2 * tx + 3);
                const __m256i *c0 = t[(2 * tx) % 4], *c1 = t[(2 * tx + 1) % 4], *c2 = t[(2 * tx + 2) % 4],
                              *c3 = t[(2 * tx + 3) % 4];
                int16_t* out = v + (size_t)(ty * 4 + tx) * cin + c;
                _Pragma("GCC unroll 4") for (int i = 0; i < 4; i++) {
                    store16(out + (4 * i) * plane, _mm256_sub_epi16(c0[i], c2[i]));
                    store16(out + (4 * i + 1) * plane, _mm256_add_epi16(c1[i], c2[i]));
                    store16(out + (4 * i + 2) * plane, _mm256_sub_epi16(c2[i], c1[i]));
                    store16(out + (4 * i + 3) * plane, _mm256_sub_epi16(c1[i], c3[i]));
                }
            }
        }
}

// one transformed value's sums for 16 outputs: `v`, (16 tiles, cin), by `w`, (cin / 2, 2, 8 outputs,
// 2 inputs), to `m`, (16 tiles, 16 outputs). Tiles 4 at a time by the 16 outputs: 8 sums, 4 broadcast
// input pairs and 2 weight vectors, 14 of AVX2's 16 registers.
inline void winograd_multiply(const int16_t* v, const int16_t* w, int cin, int32_t* m) {
    const int c2n = cin / 2;
    for (int q = 0; q < TILES; q += 4) {
        __m256i acc[4][2];
        for (int i = 0; i < 4; i++) acc[i][0] = acc[i][1] = _mm256_setzero_si256();
        const int16_t* vq = v + (size_t)q * cin;
#pragma GCC unroll 2
        for (int c2 = 0; c2 < c2n; c2++) {
            __m256i a[4];
            for (int i = 0; i < 4; i++) a[i] = _mm256_set1_epi32(load_u32(vq + i * cin + 2 * c2));
            for (int r = 0; r < 2; r++) {
                __m256i wv = _mm256_loadu_si256((const __m256i*)(w + c2 * 32 + 16 * r));
                for (int i = 0; i < 4; i++) acc[i][r] = multiply_add(acc[i][r], a[i], wv);
            }
        }
        for (int i = 0; i < 4; i++)
            for (int r = 0; r < 2; r++) _mm256_storeu_si256((__m256i*)(m + (q + i) * 16 + 8 * r), acc[i][r]);
    }
}

// `m`, (16 values, 16 tiles, 16 outputs), transformed back, to outputs `o` to `o + 16` of `out`
inline void winograd_output(const Conv& c, const int32_t* m, int o, float* out, int out_stride, bool add) {
    const float* scale = c.scale.data() + o;
    const float* bias = c.bias.data() + o;
    for (int tile = 0; tile < TILES; tile++) {
        float* y = out + ((tile / 4) * 16 + (tile % 4) * 2) * out_stride + o;
#pragma omp simd
        for (int k = 0; k < 16; k++) {
            // unsigned: the sums wrap as the instructions' do
            uint32_t t[2][4];
            for (int j = 0; j < 4; j++) {
                uint32_t m0 = m[((0 + j) * TILES + tile) * 16 + k], m1 = m[((4 + j) * TILES + tile) * 16 + k];
                uint32_t m2 = m[((8 + j) * TILES + tile) * 16 + k], m3 = m[((12 + j) * TILES + tile) * 16 + k];
                t[0][j] = m0 + m1 + m2;
                t[1][j] = m1 - m2 - m3;
            }
            for (int i = 0; i < 2; i++) {
                float v0 = std::fma((float)(int32_t)(t[i][0] + t[i][1] + t[i][2]), 0.25f * scale[k], bias[k]);
                float v1 = std::fma((float)(int32_t)(t[i][1] - t[i][2] - t[i][3]), 0.25f * scale[k], bias[k]);
                float* y0 = y + (8 * i) * out_stride + k;
                float* y1 = y0 + out_stride;
                *y0 = add ? *y0 + v0 : v0;
                *y1 = add ? *y1 + v1 : v1;
            }
        }
    }
}

#ifdef __AVXVNNI__
// the padded input as bytes, 32 at a time (100 cin is a multiple of 16, as cin is of 4: the last 32
// may take 16 past the end, which `Scratch` has room for)
inline void to_bytes(const int16_t* in, int cin, uint8_t* bytes) {
    for (int i = 0; i < PADDED * cin; i += 32) {
        const __m256i lo = _mm256_loadu_si256((const __m256i*)(in + i)), hi = _mm256_loadu_si256((const __m256i*)(in + i + 16));
        _mm256_storeu_si256((__m256i*)(bytes + i), _mm256_permute4x64_epi64(_mm256_packus_epi16(lo, hi), 0xd8));
    }
}

// With AVX-VNNI, 3x3 convolutions directly instead, as AVX-512's at half the width: vpdpbusd takes 4
// products a lane, unsigned 8-bit inputs by signed 8-bit weights, so that 36 of a direct convolution's
// products cost 9 instructions where Winograd's 16 cost 8, and there's no transform either way. (Faster
// than Winograd at up to 64 channels, and level with it at 128, on a Raptor Cove core.) The tile is `S`
// squares by 16 outputs: 2S sums (12 at most, more than the 8 that its latency times its throughput
// needs), 2 weight vectors and a broadcast input. Squares come 6 at a time, in the board's order, the
// last 4; `bytes` is the padded input as bytes, (100, cin).
template <int S>
inline void direct_tiles(const Conv& c, const int8_t* w, const uint8_t* bytes, int s0, int o, float* out, int out_stride,
                         bool add) {
    const int* shifts = c.shifts.data();
    const int n = (int)c.shifts.size();
    __m256i acc[S][2];
    _Pragma("GCC unroll 16") for (int i = 0; i < S; i++) acc[i][0] = acc[i][1] = _mm256_setzero_si256();
    const uint8_t* p[S];  // each square's patch's first square
    _Pragma("GCC unroll 16") for (int i = 0; i < S; i++) p[i] = bytes + ((s0 + i) / 8 * 10 + (s0 + i) % 8) * c.cin;
    // the taps and their fours of channels in one loop: at 16 or 32 channels a loop over each tap's
    // would be 4 or 8 long
#pragma GCC unroll 4
    for (int k = 0; k < n; k++) {
        const __m256i w0 = _mm256_loadu_si256((const __m256i*)(w + k * 64));
        const __m256i w1 = _mm256_loadu_si256((const __m256i*)(w + k * 64 + 32));
        const int shift = shifts[k];
        _Pragma("GCC unroll 16") for (int i = 0; i < S; i++) {
            const __m256i a = _mm256_set1_epi32(load_u32(p[i] + shift));
            acc[i][0] = _mm256_dpbusd_avx_epi32(acc[i][0], a, w0);
            acc[i][1] = _mm256_dpbusd_avx_epi32(acc[i][1], a, w1);
        }
    }
    _Pragma("GCC unroll 2") for (int r = 0; r < 2; r++) {
        const __m256 m = _mm256_loadu_ps(c.scale.data() + o + 8 * r), b = _mm256_loadu_ps(c.bias.data() + o + 8 * r);
        _Pragma("GCC unroll 16") for (int i = 0; i < S; i++) {
            float* dst = out + (s0 + i) * out_stride + o + 8 * r;
            const __m256 v = _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc[i][r]), m, b);
            _mm256_storeu_ps(dst, add ? _mm256_add_ps(_mm256_loadu_ps(dst), v) : v);
        }
    }
}
#endif

// A 1x1 convolution's (the heads') 4 squares from `first`, of one row, by `HEAD_BLOCKS` blocks of 8
// outputs from `o`. With AVX-VNNI, in bytes as its 3x3 (vpdpbusd, 4 channels a lane), 3 blocks: 12
// sums, 3 weight vectors and a broadcast input, all 16 registers, the channels' loop 4 fours at a time
// (they come in 16s). Without it, in 16 bits, 2 blocks, as each product needs a register of its own
// before it's added: 8 sums and the 4 squares' inputs held, a weight vector at a time, the channels'
// loop as GCC unrolls it, which times best there.
#ifdef __AVXVNNI__
constexpr int HEAD_BLOCKS = 3;
using HeadWeight = int8_t;
using HeadInput = uint8_t;
#else
constexpr int HEAD_BLOCKS = 2;
using HeadWeight = int16_t;
using HeadInput = int16_t;
#endif
NET_INLINE void conv_1x1(const Conv& c, const HeadWeight* w, const HeadInput* in, int first, int o, float* out,
                         int out_stride) {
    constexpr int R = HEAD_BLOCKS;
    __m256i acc[4][R];
    NET_UNROLL for (int i = 0; i < 4; i++) NET_UNROLL for (int r = 0; r < R; r++) acc[i][r] = _mm256_setzero_si256();
    const HeadInput* row = in + ((first / 8 + 1) * 10 + first % 8 + 1) * c.cin;
#ifdef __AVXVNNI__
    for (int c4 = 0; c4 < c.cin / 4; c4 += 4) {
        NET_UNROLL for (int u = 0; u < 4; u++) {
            __m256i wv[R];
            NET_UNROLL for (int r = 0; r < R; r++)
                wv[r] = _mm256_loadu_si256((const __m256i*)(w + ((c4 + u) * R + r) * 32));
            NET_UNROLL for (int i = 0; i < 4; i++) {
                __m256i a = _mm256_set1_epi32(load_u32(row + i * c.cin + 4 * (c4 + u)));
                NET_UNROLL for (int r = 0; r < R; r++) acc[i][r] = _mm256_dpbusd_avx_epi32(acc[i][r], a, wv[r]);
            }
        }
    }
#else
#pragma GCC unroll 2
    for (int c2 = 0; c2 < c.cin / 2; c2++) {
        __m256i a[4];
        NET_UNROLL for (int i = 0; i < 4; i++) a[i] = _mm256_set1_epi32(load_u32(row + i * c.cin + 2 * c2));
        NET_UNROLL for (int r = 0; r < R; r++) {
            __m256i wv = _mm256_loadu_si256((const __m256i*)(w + (c2 * R + r) * 16));
            NET_UNROLL for (int i = 0; i < 4; i++) acc[i][r] = multiply_add(acc[i][r], a[i], wv);
        }
    }
#endif
    NET_UNROLL for (int r = 0; r < R; r++) {
        __m256 m = _mm256_loadu_ps(c.scale.data() + o + 8 * r);
        __m256 b = _mm256_loadu_ps(c.bias.data() + o + 8 * r);
        NET_UNROLL for (int i = 0; i < 4; i++)
            _mm256_storeu_ps(out + (first + i) * out_stride + o + 8 * r,
                             _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc[i][r]), m, b));
    }
}

// a 1x1 convolution (the heads', never a residual), out of line as for AVX-512
__attribute__((noinline)) inline void convolve_1x1(const Conv& c, Scratch& s, float* out, int out_stride) {
    constexpr int outputs = 8 * HEAD_BLOCKS;
#ifdef __AVXVNNI__
    to_bytes(s.padded.data(), c.cin, s.bytes.data());
    const HeadInput* in = s.bytes.data();
    const HeadWeight* w = c.packed.data();
#else
    const HeadInput* in = s.padded.data();
    const HeadWeight* w = c.packed16.data();
#endif
    for (int g = 0; g < c.cout / outputs; g++)
        for (int sq = 0; sq < SQUARES; sq += 4) conv_1x1(c, w + (size_t)g * c.cin * outputs, in, sq, outputs * g, out, out_stride);
}

inline void convolve(const Conv& c, Scratch& s, float* out, int out_stride, bool add = false) {
    if (c.k == 1) return convolve_1x1(c, s, out, out_stride);
    const Activation* in = s.padded.data();
#ifdef __AVXVNNI__
    uint8_t* bytes = s.bytes.data();
    to_bytes(in, c.cin, bytes);
    const size_t group = (size_t)9 * c.cin * 16;
    for (int g = 0; g < c.cout / 16; g++) {
        const int8_t* w = c.packed.data() + g * group;
        for (int s0 = 0; s0 < 60; s0 += 6) direct_tiles<6>(c, w, bytes, s0, 16 * g, out, out_stride, add);
        direct_tiles<4>(c, w, bytes, 60, 16 * g, out, out_stride, add);
    }
#else
    int16_t* v = s.winograd.data();
    winograd_input(in, c.cin, v);
    const size_t plane = winograd_plane(c.cin);
    alignas(32) int32_t m[16 * TILES * 16];
    const size_t chunk = (size_t)(c.cin / 2) * 32;
    for (int g = 0; g < c.cout / 16; g++) {
        const int16_t* w = c.packed16.data() + (size_t)g * 16 * chunk;
        for (int p = 0; p < 16; p++)
            winograd_multiply(v + p * plane, w + p * chunk, c.cin, m + p * TILES * 16);
        winograd_output(c, m, 16 * g, out, out_stride, add);
    }
#endif
}

// 4 products a lane, unsigned bytes by signed bytes, added to `acc`: AVX-VNNI's vpdpbusd, or AVX2's
// vpmaddubsw (its inputs within 0..127, so its sums of pairs never saturate) and vpmaddwd
NET_INLINE __m256i dot4(__m256i acc, __m256i a, __m256i w) {
#ifdef __AVXVNNI__
    return _mm256_dpbusd_avx_epi32(acc, a, w);
#else
    return _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(a, w), _mm256_set1_epi16(1)));
#endif
}

// A ConvNeXt block's 1x1 convolution (expand or project), of `in`, its unpadded input in bytes, or
// in 16 bits (`ExpandInput`): `S` squares from `s0` by 16 outputs from `o` (2S sums, 2 weight
// vectors, an input broadcast at a time); each output vector, acc * scale + `bias`, to `out.put16`,
// 16 outputs at once. In bytes, weights [cout / 16][cin / 4][2][8 outputs][4 inputs], and for
// `NET_SPLIT1` the sums start from `rest.start` (`start_sums`); in 16 bits (vpmaddwd), [cout / 16][cin
// / 2][2][8][2]. The channels' loop unrolled 16 times (Zen 5: 1x1s 9% faster than 2).
template <int S, class In, class Out>
__attribute__((noinline)) void conv1x1_tile(const Conv& c, const In* in, const Residuals* rest, int s0, int o,
                                            const float* scale, const float* bias, const Out& out) {
    const int cin = c.cin;
    __m256i acc[S][2];
    if constexpr (NET_SPLIT1 && sizeof(In) == 1) {
        NET_UNROLL for (int i = 0; i < S; i++) {
            acc[i][0] = _mm256_loadu_si256((const __m256i*)(rest->start[s0 + i] + o));
            acc[i][1] = _mm256_loadu_si256((const __m256i*)(rest->start[s0 + i] + o + 8));
        }
    } else {
        (void)rest;
        NET_UNROLL for (int i = 0; i < S; i++) acc[i][0] = acc[i][1] = _mm256_setzero_si256();
    }
    const In* row = in + (size_t)s0 * cin;
    if constexpr (sizeof(In) == 1) {
        const int8_t* w = c.packed.data() + (size_t)o * cin;
#pragma GCC unroll 16
        for (int c4 = 0; c4 < cin / 4; c4++) {
            const __m256i w0 = _mm256_loadu_si256((const __m256i*)(w + c4 * 64));
            const __m256i w1 = _mm256_loadu_si256((const __m256i*)(w + c4 * 64 + 32));
            NET_UNROLL for (int i = 0; i < S; i++) {
                const __m256i a = _mm256_set1_epi32(load_u32(row + i * cin + 4 * c4));
                acc[i][0] = dot4(acc[i][0], a, w0);
                acc[i][1] = dot4(acc[i][1], a, w1);
            }
        }
    } else {
        const int16_t* w = c.packed16.data() + (size_t)o * cin;
#pragma GCC unroll 16
        for (int c2 = 0; c2 < cin / 2; c2++) {
            const __m256i w0 = load16(w + c2 * 32), w1 = load16(w + c2 * 32 + 16);
            NET_UNROLL for (int i = 0; i < S; i++) {
                const __m256i a = _mm256_set1_epi32(load_u32(row + i * cin + 2 * c2));
                acc[i][0] = multiply_add(acc[i][0], a, w0);
                acc[i][1] = multiply_add(acc[i][1], a, w1);
            }
        }
    }
    // a copy of `out`, which stores can't alias: its vector members, as `out`'s, would be loaded
    // again after each store (vector types may alias any memory)
    const Out sink = out;
    const __m256 m0 = _mm256_loadu_ps(scale + o), b0 = _mm256_loadu_ps(bias + o);
    const __m256 m1 = _mm256_loadu_ps(scale + o + 8), b1 = _mm256_loadu_ps(bias + o + 8);
    NET_UNROLL for (int i = 0; i < S; i++)
        sink.put16(s0 + i, o, _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc[i][0]), m0, b0),
                   _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc[i][1]), m1, b1));
}

// `NET_SPLIT1`: each square's sums' start, `rest.start`, for `c`: zeros, or for a square with inputs
// above 127 its row of `rest.rows` with their residuals' share (vpmaddwd by the channel's weights and
// its pair's, 0: exact)
inline void start_sums(const Conv& c, Residuals& rest) {
    // the squares with any, as bits, without a branch a square
    uint64_t flagged = 0;
    for (int s = 0; s < SQUARES; s++) {
        const uint8_t* r = rest.dense.data() + (size_t)s * c.cin;
        __m256i any = _mm256_setzero_si256();
        for (int k = 0; k + 32 <= c.cin; k += 32) any = _mm256_or_si256(any, _mm256_loadu_si256((const __m256i*)(r + k)));
        if (c.cin % 32) any = _mm256_or_si256(any, _mm256_castsi128_si256(_mm_loadu_si128((const __m128i*)(r + c.cin - 16))));
        flagged |= (uint64_t)!_mm256_testz_si256(any, any) << s;
        rest.start[s] = rest.zeros.data();
    }
    for (; flagged; flagged &= flagged - 1) {
        const int s = __builtin_ctzll(flagged);
        const uint8_t* r = rest.dense.data() + (size_t)s * c.cin;
        int32_t* row = rest.rows.data() + (size_t)s * c.cout;
        std::fill(row, row + c.cout, 0);
        rest.start[s] = row;
        for (int k = 0; k < c.cin; k += 32) {
            const __m256i v = c.cin - k >= 32 ? _mm256_loadu_si256((const __m256i*)(r + k))
                                              : _mm256_castsi128_si256(_mm_loadu_si128((const __m128i*)(r + k)));
            uint32_t set = ~(uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(v, _mm256_setzero_si256()));
            if (c.cin - k < 32) set &= 0xffff;
            for (; set; set &= set - 1) {
                const int ch = k + __builtin_ctz(set);
                const __m256i pair = _mm256_set1_epi32((int32_t)r[ch] << (16 * (ch & 1)));
                const int16_t* col = c.columns.data() + (size_t)(ch / 2) * c.cout * 2;
                for (int o = 0; o < c.cout; o += 8) {
                    __m256i* at = (__m256i*)(row + o);
                    _mm256_storeu_si256(at, _mm256_add_epi32(_mm256_loadu_si256(at), _mm256_madd_epi16(pair, load16(col + 2 * o))));
                }
            }
        }
    }
}

// squares a tile: with AVX-VNNI 6 (12 sums); without, 4, as vpmaddubsw's products take registers of
// their own before they're added (6 spilled sums to the stack: 1x1s 30% slower on Zen 5)
#ifdef __AVXVNNI__
constexpr int TILE1 = 6;
#else
constexpr int TILE1 = 4;
#endif
template <class In, class Out>
inline void conv1x1(const Conv& c, const In* in, Residuals* rest, const float* scale, const float* bias,
                    const Out& out) {
    if constexpr (NET_SPLIT1 && sizeof(In) == 1) start_sums(c, *rest);
    for (int o = 0; o < c.cout; o += 16) {
        int s0 = 0;
        for (; s0 + TILE1 <= SQUARES; s0 += TILE1) conv1x1_tile<TILE1>(c, in, rest, s0, o, scale, bias, out);
        if (s0 < SQUARES) conv1x1_tile<SQUARES % TILE1>(c, in, rest, s0, o, scale, bias, out);
    }
}
#elif NET_ISA == 3 && defined(__ARM_FEATURE_MATMUL_INT8)
// NEON with i8mm (ARMv8.6; Apple's M2 on, Graviton 3 on, Axion): smmla multiplies a 2x8 block of
// inputs, two neighbouring squares' 8 channels, by a 2x8 block of weights, two outputs' 8 channels,
// into a 2x2 block of sums, twice sdot's products an instruction. The input is laid out in such pairs
// first, from even columns and from odd, since a tap's column shift moves the pairs. The tile is a row's
// 4 pairs by 4 pairs of outputs: 16 sums, 4 input and 4 weight vectors.

// channels in eights, the last padded with zeros
inline int eights(int cin) { return (cin + 7) / 8; }

// `in`, the padded input, (100, cin), to (10 rows, 5 pairs from even columns then 4 from odd, eights,
// 2 squares, 8 channels); for a 1x1 (`K` 1) only the pairs it takes, the board's: rows 1 to 8, from odd
// columns
template <int K>
inline void pair_up(const int8_t* in, int cin, int8_t* out) {
    const int e = eights(cin);
    if (cin % 8) std::memset(out, 0, (size_t)10 * 9 * e * 16);
    for (int y = K == 1; y < 10 - (K == 1); y++)
        for (int k = K == 1 ? 5 : 0; k < 9; k++) {
            int x = k < 5 ? 2 * k : 2 * (k - 5) + 1;
            int8_t* o = out + ((size_t)y * 9 + k) * e * 16;
            const int8_t* left = in + (y * 10 + x) * cin;
            const int8_t* right = left + cin;
            if (cin % 8 == 0) {
                for (int j = 0; j < e; j++) {
                    vst1_s8(o + j * 16, vld1_s8(left + j * 8));
                    vst1_s8(o + j * 16 + 8, vld1_s8(right + j * 8));
                }
            } else {
                for (int ch = 0; ch < cin; ch++) {
                    o[(ch / 8) * 16 + ch % 8] = left[ch];
                    o[(ch / 8) * 16 + 8 + ch % 8] = right[ch];
                }
            }
        }
}

template <int K>
inline void conv_row(const Conv& c, const int8_t* w, const int8_t* pairs, int y, int o, float* out, int out_stride,
                     bool add) {
    const int e = eights(c.cin);
    // a 1x1's sums start at the offsets, each block's (output 2r, 2r + 1) for both squares; a 3x3's
    // add them at the end (starting there times worse on Neoverse V2)
    int32x4_t acc[4][4];
    for (int r = 0; r < 4; r++) {
        int64_t pair = 0;
        if (K == 1) std::memcpy(&pair, c.offset.data() + o + 2 * r, 8);
        int32x4_t f = vreinterpretq_s32_s64(vdupq_n_s64(pair));
        for (int i = 0; i < 4; i++) acc[i][r] = f;
    }
    for (int t = 0; t < K * K; t++) {
        int dy = K == 3 ? t / 3 : 1, dx = K == 3 ? t % 3 : 1;
        // pairs from column dx: even columns' pair dx / 2 on, or odd columns' from the first
        const int first = dx % 2 == 0 ? dx / 2 : 5;
        const int8_t* row = pairs + ((size_t)(y + dy) * 9 + first) * e * 16;
        const int8_t* wt = w + (size_t)t * e * 64;
        for (int k = 0; k < e; k++) {
            int8x16_t a[4], b[4];
            for (int i = 0; i < 4; i++) a[i] = vld1q_s8(row + ((size_t)i * e + k) * 16);
            for (int r = 0; r < 4; r++) b[r] = vld1q_s8(wt + k * 64 + r * 16);
            for (int i = 0; i < 4; i++)
                for (int r = 0; r < 4; r++) acc[i][r] = vmmlaq_s32(acc[i][r], a[i], b[r]);
        }
    }
    // each sum block is (square 2i, outputs 2r and 2r + 1), then (square 2i + 1, the same)
    const float32x4_t m0 = vld1q_f32(c.scale.data() + o), m1 = vld1q_f32(c.scale.data() + o + 4);
    const float32x4_t b0 = vld1q_f32(c.bias.data() + o), b1 = vld1q_f32(c.bias.data() + o + 4);
    const int32x4_t f0 = vld1q_s32(c.offset.data() + o), f1 = vld1q_s32(c.offset.data() + o + 4);
    for (int i = 0; i < 4; i++)
        for (int sq = 0; sq < 2; sq++) {
            int32x4_t lo, hi;
            if (sq == 0) {
                lo = vreinterpretq_s32_s64(vzip1q_s64(vreinterpretq_s64_s32(acc[i][0]), vreinterpretq_s64_s32(acc[i][1])));
                hi = vreinterpretq_s32_s64(vzip1q_s64(vreinterpretq_s64_s32(acc[i][2]), vreinterpretq_s64_s32(acc[i][3])));
            } else {
                lo = vreinterpretq_s32_s64(vzip2q_s64(vreinterpretq_s64_s32(acc[i][0]), vreinterpretq_s64_s32(acc[i][1])));
                hi = vreinterpretq_s32_s64(vzip2q_s64(vreinterpretq_s64_s32(acc[i][2]), vreinterpretq_s64_s32(acc[i][3])));
            }
            float* dst = out + (y * 8 + 2 * i + sq) * out_stride + o;
            if (K == 3) lo = vaddq_s32(lo, f0), hi = vaddq_s32(hi, f1);
            float32x4_t v0 = vfmaq_f32(b0, vcvtq_f32_s32(lo), m0);
            float32x4_t v1 = vfmaq_f32(b1, vcvtq_f32_s32(hi), m1);
            vst1q_f32(dst, add ? vaddq_f32(vld1q_f32(dst), v0) : v0);
            vst1q_f32(dst + 4, add ? vaddq_f32(vld1q_f32(dst + 4), v1) : v1);
        }
}

// a 1x1 convolution (the heads', never a residual), out of line: inlined into `convolve`, it moves
// the 3x3's timings (about 2% at 4x64 on Neoverse V2)
__attribute__((noinline)) inline void convolve_1x1(const Conv& c, Scratch& s, float* out, int out_stride) {
    int8_t* pairs = s.pairs.data();
    pair_up<1>(s.padded.data(), c.cin, pairs);
    const size_t group = (size_t)eights(c.cin) * 64;
    for (int g = 0; g < c.cout / 8; g++)
        for (int y = 0; y < 8; y++) conv_row<1>(c, c.packed.data() + g * group, pairs, y, 8 * g, out, out_stride, false);
}

inline void convolve(const Conv& c, Scratch& s, float* out, int out_stride, bool add = false) {
    if (c.k == 1) return convolve_1x1(c, s, out, out_stride);
    int8_t* pairs = s.pairs.data();
    pair_up<3>(s.padded.data(), c.cin, pairs);
    const size_t group = (size_t)9 * eights(c.cin) * 64;
    for (int g = 0; g < c.cout / 8; g++)
        for (int y = 0; y < 8; y++) conv_row<3>(c, c.packed.data() + g * group, pairs, y, 8 * g, out, out_stride, add);
}

// A ConvNeXt block's 1x1 convolution (expand or project), of `in`, its input in pairs of squares
// (`input1_at`): 4 pairs from `p0` by 8 outputs from `o`, as the 3x3's tile, the sums starting at
// the offsets; each output vector, acc * scale + `bias`, to `out.put(square, output, v)`. Weights as
// `pack`'s 1x1, [cout / 8][cin / 8][4][2][8].
template <class Out>
__attribute__((noinline)) void conv1x1_tile(const Conv& c, const int8_t* in, int p0, int o, const float* scale,
                                            const float* bias, const Out& out) {
    const int e = c.cin / 8;
    const int8_t* w = c.packed.data() + (size_t)o * c.cin;
    int32x4_t acc[4][4];
    for (int r = 0; r < 4; r++) {
        int64_t pair;
        std::memcpy(&pair, c.offset.data() + o + 2 * r, 8);
        const int32x4_t f = vreinterpretq_s32_s64(vdupq_n_s64(pair));
        for (int i = 0; i < 4; i++) acc[i][r] = f;
    }
    const int8_t* row = in + (size_t)p0 * e * 16;
    for (int k = 0; k < e; k++) {
        int8x16_t a[4], b[4];
        for (int i = 0; i < 4; i++) a[i] = vld1q_s8(row + ((size_t)i * e + k) * 16);
        for (int r = 0; r < 4; r++) b[r] = vld1q_s8(w + k * 64 + r * 16);
        for (int i = 0; i < 4; i++)
            for (int r = 0; r < 4; r++) acc[i][r] = vmmlaq_s32(acc[i][r], a[i], b[r]);
    }
    const float32x4_t m0 = vld1q_f32(scale + o), m1 = vld1q_f32(scale + o + 4);
    const float32x4_t b0 = vld1q_f32(bias + o), b1 = vld1q_f32(bias + o + 4);
    for (int i = 0; i < 4; i++)
        for (int sq = 0; sq < 2; sq++) {
            int32x4_t lo, hi;
            if (sq == 0) {
                lo = vreinterpretq_s32_s64(vzip1q_s64(vreinterpretq_s64_s32(acc[i][0]), vreinterpretq_s64_s32(acc[i][1])));
                hi = vreinterpretq_s32_s64(vzip1q_s64(vreinterpretq_s64_s32(acc[i][2]), vreinterpretq_s64_s32(acc[i][3])));
            } else {
                lo = vreinterpretq_s32_s64(vzip2q_s64(vreinterpretq_s64_s32(acc[i][0]), vreinterpretq_s64_s32(acc[i][1])));
                hi = vreinterpretq_s32_s64(vzip2q_s64(vreinterpretq_s64_s32(acc[i][2]), vreinterpretq_s64_s32(acc[i][3])));
            }
            out.put8(2 * (p0 + i) + sq, o, vfmaq_f32(b0, vcvtq_f32_s32(lo), m0), vfmaq_f32(b1, vcvtq_f32_s32(hi), m1));
        }
}

template <class Out>
inline void conv1x1(const Conv& c, const Input1* in, Residuals*, const float* scale, const float* bias,
                    const Out& out) {
    for (int o = 0; o < c.cout; o += 8)
        for (int p0 = 0; p0 < SQUARES / 2; p0 += 4) conv1x1_tile(c, in, p0, o, scale, bias, out);
}
#else
// NEON with the dot product: the board's row of 8 squares by 8 outputs, 16 sums, 8 squares' inputs of 16
// channels and 2 weight vectors, 26 of its 32 registers, each weight used 8 times. An sdot multiplies 4
// outputs' weights for 4 channels by one square's 4 channels, picked from its vector by lane.
template <int K>
inline void conv_row(const Conv& c, const int8_t* w, const int8_t* in, int y, int o, float* out, int out_stride,
                     bool add) {
    const int cin = c.cin;
    // a kernel row's three taps and all their channels are one run of both the padded input (3
    // squares of `cin`) and the packed weights, so each is one loop, 4 channels a step
    const int steps = K * cin / 4;
    int32x4_t acc[8][2];
    for (int i = 0; i < 8; i++) acc[i][0] = acc[i][1] = vdupq_n_s32(0);
    for (int dy = 0; dy < K; dy++) {
        // the 1x1's one tap is the 3x3's middle
        const int8_t* row = in + ((y + (K == 3 ? dy : 1)) * 10 + (K == 3 ? 0 : 1)) * cin;
        const int8_t* wt = w + (size_t)dy * steps * 32;
        for (int j = 0; j < steps; j += 4) {
            int8x16_t a[8];
            for (int i = 0; i < 8; i++) a[i] = vld1q_s8(row + i * cin + 4 * j);
            // the lane must be a constant; channels come in fours, so the last group may be short
#define NET_LANE(L)                                                                  \
            if (j + L < steps) {                                                     \
                int8x16_t w0 = vld1q_s8(wt + (j + L) * 32), w1 = vld1q_s8(wt + (j + L) * 32 + 16); \
                for (int i = 0; i < 8; i++) {                                        \
                    acc[i][0] = vdotq_laneq_s32(acc[i][0], w0, a[i], L);             \
                    acc[i][1] = vdotq_laneq_s32(acc[i][1], w1, a[i], L);             \
                }                                                                    \
            }
            NET_LANE(0) NET_LANE(1) NET_LANE(2) NET_LANE(3)
#undef NET_LANE
        }
    }
    for (int r = 0; r < 2; r++) {
        int32x4_t offset = vld1q_s32(c.offset.data() + o + 4 * r);
        float32x4_t m = vld1q_f32(c.scale.data() + o + 4 * r), b = vld1q_f32(c.bias.data() + o + 4 * r);
        for (int i = 0; i < 8; i++) {
            float* dst = out + (y * 8 + i) * out_stride + o + 4 * r;
            float32x4_t v = vfmaq_f32(b, vcvtq_f32_s32(vaddq_s32(acc[i][r], offset)), m);
            vst1q_f32(dst, add ? vaddq_f32(vld1q_f32(dst), v) : v);
        }
    }
}

inline void convolve(const Conv& c, Scratch& s, float* out, int out_stride, bool add = false) {
    const Activation* in = s.padded.data();
    const size_t group = (size_t)c.k * c.k * (c.cin / 4) * 32;
    for (int g = 0; g < c.cout / 8; g++)
        for (int y = 0; y < 8; y++) {
            if (c.k == 3) conv_row<3>(c, c.packed.data() + g * group, in, y, 8 * g, out, out_stride, add);
            else conv_row<1>(c, c.packed.data() + g * group, in, y, 8 * g, out, out_stride, add);
        }
}

// A ConvNeXt block's 1x1 convolution (expand or project), of `in`, its unpadded input: 8 squares
// from `s0` by 8 outputs from `o`, as the 3x3's tile; each output vector, acc * scale + `bias`, to
// `out.put(square, output, v)`. Weights as `pack`'s, [cout / 8][cin / 4][8][4]; cin a multiple of 16.
template <class Out>
__attribute__((noinline)) void conv1x1_tile(const Conv& c, const int8_t* in, int s0, int o, const float* scale,
                                            const float* bias, const Out& out) {
    const int cin = c.cin, steps = cin / 4;
    const int8_t* w = c.packed.data() + (size_t)o * cin;
    const int8_t* row = in + (size_t)s0 * cin;
    int32x4_t acc[8][2];
    for (int i = 0; i < 8; i++) acc[i][0] = acc[i][1] = vdupq_n_s32(0);
    for (int j = 0; j < steps; j += 4) {
        int8x16_t a[8];
        for (int i = 0; i < 8; i++) a[i] = vld1q_s8(row + i * cin + 4 * j);
#define NET_LANE(L)                                                                              \
        {                                                                                        \
            const int8x16_t w0 = vld1q_s8(w + (j + L) * 32), w1 = vld1q_s8(w + (j + L) * 32 + 16); \
            for (int i = 0; i < 8; i++) {                                                        \
                acc[i][0] = vdotq_laneq_s32(acc[i][0], w0, a[i], L);                             \
                acc[i][1] = vdotq_laneq_s32(acc[i][1], w1, a[i], L);                             \
            }                                                                                    \
        }
        NET_LANE(0) NET_LANE(1) NET_LANE(2) NET_LANE(3)
#undef NET_LANE
    }
    const int32x4_t f0 = vld1q_s32(c.offset.data() + o), f1 = vld1q_s32(c.offset.data() + o + 4);
    const float32x4_t m0 = vld1q_f32(scale + o), m1 = vld1q_f32(scale + o + 4);
    const float32x4_t b0 = vld1q_f32(bias + o), b1 = vld1q_f32(bias + o + 4);
    for (int i = 0; i < 8; i++)
        out.put8(s0 + i, o, vfmaq_f32(b0, vcvtq_f32_s32(vaddq_s32(acc[i][0], f0)), m0),
                 vfmaq_f32(b1, vcvtq_f32_s32(vaddq_s32(acc[i][1], f1)), m1));
}

template <class Out>
inline void conv1x1(const Conv& c, const Input1* in, Residuals*, const float* scale, const float* bias,
                    const Out& out) {
    for (int o = 0; o < c.cout; o += 8)
        for (int s0 = 0; s0 < SQUARES; s0 += 8) conv1x1_tile(c, in, s0, o, scale, bias, out);
}
#endif

// The float work between the convolutions, a vector of `Lanes::W` floats at a time: `Lanes` is each
// level's vector, and the passes below are written once for all three. Each value comes from the same
// operations in the same order as a square at a time, one operation over the board at a time, would
// give it, bit for bit (`tests/cpu_net_checks.cpp`): sums over many squares' channels, or many outputs,
// are reduced together in each level's own order of a vector's lanes (`Lanes::reduce`).
#if NET_ISA == 2
// the first `n` lanes (all 16 when n >= 16), the rest zero
inline __mmask16 lanes(int n) { return n >= 16 ? (__mmask16)0xffff : (__mmask16)((1u << n) - 1); }
inline __m512 load(const float* p, int n) { return _mm512_maskz_loadu_ps(lanes(n), p); }
inline void store(float* p, __m512 v, int n) { _mm512_mask_storeu_ps(p, lanes(n), v); }

struct Lanes {
    using F = __m512;
    static constexpr int W = 16;
    static F zero() { return _mm512_setzero_ps(); }
    static F set1(float v) { return _mm512_set1_ps(v); }
    static F load(const float* p) { return _mm512_loadu_ps(p); }
    static void store(float* p, F v) { _mm512_storeu_ps(p, v); }
    // the first `n` (all when n >= W), the rest zero
    static F load(const float* p, int n) { return net::load(p, n); }
    static void store(float* p, F v, int n) { net::store(p, v, n); }
    static F add(F a, F b) { return _mm512_add_ps(a, b); }
    static F sub(F a, F b) { return _mm512_sub_ps(a, b); }
    static F mul(F a, F b) { return _mm512_mul_ps(a, b); }
    static F div(F a, F b) { return _mm512_div_ps(a, b); }
    static F sqrt(F a) { return _mm512_sqrt_ps(a); }
    static F fma(F a, F b, F c) { return _mm512_fmadd_ps(a, b, c); }  // a * b + c, rounded once
    // the sums of 3 rows of W 16-bit integers, as floats
    static F widen(const int16_t* a, const int16_t* b, const int16_t* c) {
        __m256i s = _mm256_add_epi16(_mm256_add_epi16(_mm256_loadu_si256((const __m256i*)a), _mm256_loadu_si256((const __m256i*)b)),
                                     _mm256_loadu_si256((const __m256i*)c));
        return _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(s));
    }
    // the first 16 of `p` as bits: p[i] > 0.5
    static uint64_t bits(const float* p) { return _mm512_cmp_ps_mask(_mm512_loadu_ps(p), set1(0.5f), _CMP_GT_OQ); }
    // a * b, rounded on its own: GCC's intrinsics are its vector operators, and fuses an add of a
    // product into an fma where it can
    static F product(F a, F b) {
        F p = _mm512_mul_ps(a, b);
        asm("" : "+v"(p));
        return p;
    }
    // a normalization's ReLU, and a sum's (the residual's, a pooling bias's)
    static F relu(F v) { return _mm512_max_ps(v, zero()); }
    static F relu_sum(F v) { return _mm512_max_ps(v, zero()); }
    // the sums of 16 vectors' lanes, lane s v[s]'s, each added as `_mm512_reduce_add_ps` adds them:
    // lane j and lane j + 8, those sums' j and j + 4, then j + 2, then j + 1. Pairs of vectors are
    // shuffled so that each addition adds those same pairs, for several vectors at once.
    static F reduce(const F* v) {
        F r1[8], r2[4], r3[2];
        for (int k = 0; k < 8; k++)  // [v[2k] lanes 0-7, v[2k + 1] lanes 0-7]
            r1[k] = add(_mm512_shuffle_f32x4(v[2 * k], v[2 * k + 1], _MM_SHUFFLE(1, 0, 1, 0)),
                        _mm512_shuffle_f32x4(v[2 * k], v[2 * k + 1], _MM_SHUFFLE(3, 2, 3, 2)));
        for (int k = 0; k < 4; k++)  // 4 lanes each of vectors 4k to 4k + 3
            r2[k] = add(_mm512_shuffle_f32x4(r1[2 * k], r1[2 * k + 1], _MM_SHUFFLE(2, 0, 2, 0)),
                        _mm512_shuffle_f32x4(r1[2 * k], r1[2 * k + 1], _MM_SHUFFLE(3, 1, 3, 1)));
        for (int k = 0; k < 2; k++)  // in each 4 lanes b, 2 of vector 8k + b, then 2 of 8k + 4 + b
            r3[k] = add(_mm512_shuffle_ps(r2[2 * k], r2[2 * k + 1], _MM_SHUFFLE(1, 0, 1, 0)),
                        _mm512_shuffle_ps(r2[2 * k], r2[2 * k + 1], _MM_SHUFFLE(3, 2, 3, 2)));
        // lane 4b + i is vector b + 4i's
        F r4 = add(_mm512_shuffle_ps(r3[0], r3[1], _MM_SHUFFLE(2, 0, 2, 0)),
                   _mm512_shuffle_ps(r3[0], r3[1], _MM_SHUFFLE(3, 1, 3, 1)));
        return _mm512_permutexvar_ps(_mm512_setr_epi32(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15), r4);
    }
    // 16 vectors as a 16 by 16 matrix, transposed in place: r[j] lane i to r[i] lane j
    static void transpose(F* r) {
        F a[16], b[16];
        for (int k = 0; k < 16; k += 2) {
            a[k] = _mm512_unpacklo_ps(r[k], r[k + 1]);
            a[k + 1] = _mm512_unpackhi_ps(r[k], r[k + 1]);
        }
        for (int k = 0; k < 16; k += 4) {  // b[k + e]: in each 4 lanes q, lane 4q + e of r[k] to r[k + 3]
            b[k] = _mm512_shuffle_ps(a[k], a[k + 2], _MM_SHUFFLE(1, 0, 1, 0));
            b[k + 1] = _mm512_shuffle_ps(a[k], a[k + 2], _MM_SHUFFLE(3, 2, 3, 2));
            b[k + 2] = _mm512_shuffle_ps(a[k + 1], a[k + 3], _MM_SHUFFLE(1, 0, 1, 0));
            b[k + 3] = _mm512_shuffle_ps(a[k + 1], a[k + 3], _MM_SHUFFLE(3, 2, 3, 2));
        }
        for (int e = 0; e < 4; e++) {
            F c1 = _mm512_shuffle_f32x4(b[e], b[4 + e], _MM_SHUFFLE(2, 0, 2, 0));
            F c2 = _mm512_shuffle_f32x4(b[e], b[4 + e], _MM_SHUFFLE(3, 1, 3, 1));
            F d1 = _mm512_shuffle_f32x4(b[8 + e], b[12 + e], _MM_SHUFFLE(2, 0, 2, 0));
            F d2 = _mm512_shuffle_f32x4(b[8 + e], b[12 + e], _MM_SHUFFLE(3, 1, 3, 1));
            r[e] = _mm512_shuffle_f32x4(c1, d1, _MM_SHUFFLE(2, 0, 2, 0));
            r[4 + e] = _mm512_shuffle_f32x4(c2, d2, _MM_SHUFFLE(2, 0, 2, 0));
            r[8 + e] = _mm512_shuffle_f32x4(c1, d1, _MM_SHUFFLE(3, 1, 3, 1));
            r[12 + e] = _mm512_shuffle_f32x4(c2, d2, _MM_SHUFFLE(3, 1, 3, 1));
        }
    }
    // std::max(v, 0.0f), as the compiler's loops take it (a -0 kept)
    static F max0(F v) { return _mm512_max_ps(zero(), v); }
    // a board pool's maximum, so far `most`, with `v`
    static F most(F most, F v) { return _mm512_max_ps(most, v); }
};

// a square's channels quantized for `c`'s input
struct Quantizer {
    const float* inverse;
    __m512i zero_point;
    explicit Quantizer(const Conv& c) : inverse(c.inverse.data()), zero_point(_mm512_set1_epi32(c.zero_point)) {}
    // the first `n` lanes of `v`, channels `ch` on, into the square's place `q`
    void operator()(__m512 v, int ch, Activation* q, int n = 16) const { put(v, ch, q + ch, n); }
    // the same, to `at`
    void put(__m512 v, int ch, Activation* at, int n = 16) const {
        __m512i i = _mm512_add_epi32(_mm512_cvtps_epi32(_mm512_mul_ps(v, load(inverse + ch, n))), zero_point);
        // at least 0, then at most 255 as it narrows
        __m128i b = _mm512_cvtusepi32_epi8(_mm512_max_epi32(i, _mm512_setzero_si512()));
        if (n >= 16) _mm_storeu_si128((__m128i*)at, b);
        else _mm_mask_storeu_epi8(at, lanes(n), b);
    }
    // 16 channels from `ch`, `v[1]`
    void group(const __m512* v, int ch, Activation* q) const { (*this)(v[0], ch, q); }
};

inline void linear(const Linear& l, const float* in, float* out) {
    int o = 0;
    // 16 outputs at a time, their sums reduced together, from the packed weights (a line a load,
    // fetched 2 KB ahead); the inputs outside the outputs, so that the 16 sums stay in registers
    if (l.in % 16 == 0)
        for (const float* w = l.packed.data(); o + 16 <= l.out; o += 16) {
            __m512 acc[16];
            for (int k = 0; k < 16; k++) acc[k] = _mm512_setzero_ps();
            for (int i = 0; i < l.in; i += 16, w += 256) {
                const __m512 x = _mm512_loadu_ps(in + i);
                for (int k = 0; k < 16; k++) {
                    _mm_prefetch((const char*)(w + 16 * k + 512), _MM_HINT_T0);
                    acc[k] = _mm512_fmadd_ps(_mm512_load_ps(w + 16 * k), x, acc[k]);
                }
            }
            _mm512_storeu_ps(out + o, _mm512_add_ps(_mm512_loadu_ps(l.b.data() + o), Lanes::reduce(acc)));
        }
    for (; o < l.out; o++) {
        const float* w = l.w.data() + (size_t)o * l.in;
        __m512 sum = _mm512_setzero_ps();
        int i = 0;
        for (; i + 16 <= l.in; i += 16) sum = _mm512_fmadd_ps(_mm512_loadu_ps(w + i), _mm512_loadu_ps(in + i), sum);
        float total = l.b[o] + _mm512_reduce_add_ps(sum);
        for (; i < l.in; i++) total += w[i] * in[i];
        out[o] = total;
    }
}

inline void relu(float* x, int count) {
    for (int i = 0; i < count; i++) x[i] = std::max(x[i], 0.0f);
}

#elif NET_ISA == 1
// AVX2: the first `n` of 8 lanes (all when n >= 8)
inline __m256i lanes8(int n) {
    return _mm256_cmpgt_epi32(_mm256_set1_epi32(n), _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7));
}
inline __m256 load8(const float* p, int n) { return n >= 8 ? _mm256_loadu_ps(p) : _mm256_maskload_ps(p, lanes8(n)); }
inline void store8(float* p, __m256 v, int n) {
    if (n >= 8) _mm256_storeu_ps(p, v);
    else _mm256_maskstore_ps(p, lanes8(n), v);
}

struct Lanes {
    using F = __m256;
    static constexpr int W = 8;
    static F zero() { return _mm256_setzero_ps(); }
    static F set1(float v) { return _mm256_set1_ps(v); }
    static F load(const float* p) { return _mm256_loadu_ps(p); }
    static void store(float* p, F v) { _mm256_storeu_ps(p, v); }
    static F load(const float* p, int n) { return load8(p, n); }
    static void store(float* p, F v, int n) { store8(p, v, n); }
    static F add(F a, F b) { return _mm256_add_ps(a, b); }
    static F sub(F a, F b) { return _mm256_sub_ps(a, b); }
    static F mul(F a, F b) { return _mm256_mul_ps(a, b); }
    static F div(F a, F b) { return _mm256_div_ps(a, b); }
    static F sqrt(F a) { return _mm256_sqrt_ps(a); }
    static F fma(F a, F b, F c) { return _mm256_fmadd_ps(a, b, c); }
    static F widen(const int16_t* a, const int16_t* b, const int16_t* c) {
        __m128i s = _mm_add_epi16(_mm_add_epi16(_mm_loadu_si128((const __m128i*)a), _mm_loadu_si128((const __m128i*)b)),
                                  _mm_loadu_si128((const __m128i*)c));
        return _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(s));
    }
    static uint64_t bits(const float* p) {
        return (uint64_t)_mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(p), set1(0.5f), _CMP_GT_OQ));
    }
    // a * b, rounded on its own (see AVX-512's)
    static F product(F a, F b) {
        F p = _mm256_mul_ps(a, b);
        asm("" : "+x"(p));
        return p;
    }
    // a normalization's ReLU, max(v, 0); and a sum's, std::max(v, 0.0f) as the compiler's loops took
    // it, which keeps a -0
    static F relu(F v) { return _mm256_max_ps(v, zero()); }
    static F relu_sum(F v) { return _mm256_max_ps(zero(), v); }
    // the sums of 8 vectors' lanes, lane s v[s]'s, each added as a vector's lanes were added on their
    // own: lane j and j + 4, then j + 2, then j + 1
    static F reduce(const F* v) {
        F r1[4], r2[2];
        for (int k = 0; k < 4; k++)  // [v[2k] lanes 0-3, v[2k + 1] lanes 0-3]
            r1[k] = add(_mm256_permute2f128_ps(v[2 * k], v[2 * k + 1], 0x20),
                        _mm256_permute2f128_ps(v[2 * k], v[2 * k + 1], 0x31));
        for (int k = 0; k < 2; k++)  // in each half b, 2 of vector 4k + b, then 2 of 4k + 2 + b
            r2[k] = add(_mm256_shuffle_ps(r1[2 * k], r1[2 * k + 1], _MM_SHUFFLE(1, 0, 1, 0)),
                        _mm256_shuffle_ps(r1[2 * k], r1[2 * k + 1], _MM_SHUFFLE(3, 2, 3, 2)));
        // lanes: vectors 0, 2, 4, 6, 1, 3, 5, 7
        F r3 = add(_mm256_shuffle_ps(r2[0], r2[1], _MM_SHUFFLE(2, 0, 2, 0)),
                   _mm256_shuffle_ps(r2[0], r2[1], _MM_SHUFFLE(3, 1, 3, 1)));
        return _mm256_permutevar8x32_ps(r3, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
    }
    // 8 vectors as an 8 by 8 matrix, transposed in place: r[j] lane i to r[i] lane j
    static void transpose(F* r) {
        F t[8], u[8];
        for (int k = 0; k < 8; k += 2) {
            t[k] = _mm256_unpacklo_ps(r[k], r[k + 1]);
            t[k + 1] = _mm256_unpackhi_ps(r[k], r[k + 1]);
        }
        for (int k = 0; k < 8; k += 4)  // u[k + e]: lanes e and e + 4 of r[k] to r[k + 3]
            for (int j = 0; j < 2; j++) {
                u[k + 2 * j] = _mm256_shuffle_ps(t[k + j], t[k + j + 2], _MM_SHUFFLE(1, 0, 1, 0));
                u[k + 2 * j + 1] = _mm256_shuffle_ps(t[k + j], t[k + j + 2], _MM_SHUFFLE(3, 2, 3, 2));
            }
        for (int e = 0; e < 4; e++) {
            r[e] = _mm256_permute2f128_ps(u[e], u[e + 4], 0x20);
            r[e + 4] = _mm256_permute2f128_ps(u[e], u[e + 4], 0x31);
        }
    }
    static F max0(F v) { return _mm256_max_ps(zero(), v); }
    // a board pool's maximum, so far `most`, with `v`: v > most ? v : most, as the compiler's loop took it
    static F most(F most, F v) { return _mm256_max_ps(v, most); }
};

// a square's channels quantized for `c`'s input
struct Quantizer {
    const float* inverse;
    __m256 low, high;
    __m256i zero_point;
    // x * inverse clamped to -zero point to 255 - zero point before it's rounded, which gives what
    // rounding and then clamping to 0 to 255 does (rounding keeps the order, and the bounds are whole),
    // infinities included; a NaN, which max takes as its second operand, to 0
    explicit Quantizer(const Conv& c)
        : inverse(c.inverse.data()), low(_mm256_set1_ps((float)-c.zero_point)), high(_mm256_set1_ps((float)(c.top - c.zero_point))),
          zero_point(_mm256_set1_epi32(c.zero_point)) {}
    __m256i integers(__m256 v, int ch, int n = 8) const {
        __m256 t = _mm256_mul_ps(v, load8(inverse + ch, n));
        t = _mm256_min_ps(_mm256_max_ps(t, low), high);
        // rounded to the nearest, ties to even, as `rint`
        return _mm256_add_epi32(_mm256_cvtps_epi32(t), zero_point);
    }
    // the first `n` lanes of `v` (8, or 4: channels come in fours), channels `ch` on, into the square's
    // place `q`
    void operator()(__m256 v, int ch, Activation* q, int n = 8) const { put(v, ch, q + ch, n); }
    // the same, to `at`
    void put(__m256 v, int ch, int16_t* at, int n = 8) const {
        __m256i i = integers(v, ch, n);
        __m128i packed = _mm_packs_epi32(_mm256_castsi256_si128(i), _mm256_extracti128_si256(i, 1));
        if (n >= 8) _mm_storeu_si128((__m128i*)at, packed);
        else _mm_storel_epi64((__m128i*)at, packed);
    }
    // and as 8 bytes (AVX-VNNI's ConvNeXt 1x1 inputs)
    void put(__m256 v, int ch, uint8_t* at) const {
        __m256i i = integers(v, ch);
        __m128i words = _mm_packs_epi32(_mm256_castsi256_si128(i), _mm256_extracti128_si256(i, 1));
        _mm_storel_epi64((__m128i*)at, _mm_packus_epi16(words, words));
    }
    // A project's input, ReLU's outputs, its zero point 0 (`net_set_conv`): relu(v0) and relu(v1),
    // channels `ch` to `ch` + 16, rounded and narrowed to bytes, in order. The narrowing's saturation
    // takes v * inverse's integers to 0..255 as the ReLU (the inverse is positive) and clamping
    // would: the same bytes for any |v * inverse| < 2^31 (beyond, 0, as AVX-512's)
    __m128i project_bytes(__m256 v0, __m256 v1, int ch) const {
        const __m256i words = _mm256_packs_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(v0, _mm256_loadu_ps(inverse + ch))),
                                                 _mm256_cvtps_epi32(_mm256_mul_ps(v1, _mm256_loadu_ps(inverse + ch + 8))));
        // lane 0: 4 of v0's, 4 of v1's, twice; lane 1 the next 4 of each
        const __m256i bytes = _mm256_packus_epi16(words, words);
        return _mm256_castsi256_si128(_mm256_permutevar8x32_epi32(bytes, _mm256_setr_epi32(0, 4, 1, 5, 2, 3, 6, 7)));
    }
    // `NET_SPLIT1`'s: as bytes min(a, 127) at `at`, and a - 127 or 0 to `rest`, for square `s`
    void project_split(__m256 v0, __m256 v1, int s, int ch, uint8_t* at, Residuals& rest) const {
        const __m128i b = project_bytes(v0, v1, ch), top = _mm_set1_epi8(127);
        _mm_storeu_si128((__m128i*)at, _mm_min_epu8(b, top));
        _mm_storeu_si128((__m128i*)(rest.dense.data() + (size_t)s * rest.cin + ch), _mm_subs_epu8(b, top));
    }
    // 16 channels from `ch`, `v[2]`: both vectors narrowed at once, each 128-bit lane's 4 of each,
    // then put in order
    void group(const __m256* v, int ch, Activation* q) const {
        __m256i words = _mm256_packs_epi32(integers(v[0], ch), integers(v[1], ch + 8));
        _mm256_storeu_si256((__m256i*)(q + ch), _mm256_permute4x64_epi64(words, _MM_SHUFFLE(3, 1, 2, 0)));
    }
};

#else
// NEON: 4 lanes
struct Lanes {
    using F = float32x4_t;
    static constexpr int W = 4;
    static F zero() { return vdupq_n_f32(0); }
    static F set1(float v) { return vdupq_n_f32(v); }
    static F load(const float* p) { return vld1q_f32(p); }
    static void store(float* p, F v) { vst1q_f32(p, v); }
    // channels come in fours: always all 4
    static F load(const float* p, int) { return vld1q_f32(p); }
    static void store(float* p, F v, int) { vst1q_f32(p, v); }
    static F add(F a, F b) { return vaddq_f32(a, b); }
    static F sub(F a, F b) { return vsubq_f32(a, b); }
    static F mul(F a, F b) { return vmulq_f32(a, b); }
    static F div(F a, F b) { return vdivq_f32(a, b); }
    static F sqrt(F a) { return vsqrtq_f32(a); }
    static F fma(F a, F b, F c) { return vfmaq_f32(c, a, b); }
    static F widen(const int16_t* a, const int16_t* b, const int16_t* c) {
        return vcvtq_f32_s32(vmovl_s16(vadd_s16(vadd_s16(vld1_s16(a), vld1_s16(b)), vld1_s16(c))));
    }
    static uint64_t bits(const float* p) {
        uint64_t b = 0;
        for (int i = 0; i < W; i++) b |= (uint64_t)(p[i] > 0.5f) << i;
        return b;
    }
    // a * b, rounded on its own (see AVX-512's; GCC's NEON intrinsics fuse as its x86 ones do)
    static F product(F a, F b) {
        F p = vmulq_f32(a, b);
        asm("" : "+w"(p));
        return p;
    }
    // a normalization's ReLU, max(v, 0); and a sum's, std::max(v, 0.0f) as the compiler's loops took
    // it, which keeps a -0
    static F relu(F v) { return vmaxq_f32(v, zero()); }
    static F relu_sum(F v) { return vbslq_f32(vcltq_f32(v, zero()), zero(), v); }
    static F max0(F v) { return relu_sum(v); }
    // 4 vectors as a 4 by 4 matrix, transposed in place: r[j] lane i to r[i] lane j
    static void transpose(F* r) {
        const float64x2_t t0 = vreinterpretq_f64_f32(vtrn1q_f32(r[0], r[1])), t1 = vreinterpretq_f64_f32(vtrn2q_f32(r[0], r[1]));
        const float64x2_t t2 = vreinterpretq_f64_f32(vtrn1q_f32(r[2], r[3])), t3 = vreinterpretq_f64_f32(vtrn2q_f32(r[2], r[3]));
        r[0] = vreinterpretq_f32_f64(vtrn1q_f64(t0, t2));
        r[1] = vreinterpretq_f32_f64(vtrn1q_f64(t1, t3));
        r[2] = vreinterpretq_f32_f64(vtrn2q_f64(t0, t2));
        r[3] = vreinterpretq_f32_f64(vtrn2q_f64(t1, t3));
    }
    // the sums of 4 vectors' lanes, lane s v[s]'s, each added as `vaddvq_f32` adds them, in pairs:
    // (lane 0 + lane 1) + (lane 2 + lane 3)
    static F reduce(const F* v) { return vpaddq_f32(vpaddq_f32(v[0], v[1]), vpaddq_f32(v[2], v[3])); }
    // a board pool's maximum, so far `most`, with `v`: v > most ? v : most, as the compiler's loop took it
    static F most(F most, F v) { return vbslq_f32(vcgtq_f32(v, most), v, most); }
};

// a square's channels quantized for `c`'s input, less 128 for the signed dot product: round(x *
// inverse) + zero point - 128 within -128 to 127. The conversion, the addition and the narrowing all
// saturate, which clamps every value, infinities included, as clamping the float to the zero point's
// range and then the integer did (and a NaN converts to 0 either way).
struct Quantizer {
    const float* inverse;
    int32x4_t zero_point;
    explicit Quantizer(const Conv& c) : inverse(c.inverse.data()), zero_point(vdupq_n_s32(c.zero_point - ACTIVATION_SHIFT)) {}
    int32x4_t integers(float32x4_t v, int ch) const {
        // rounded to the nearest, ties to even, as `rint`
        return vqaddq_s32(vcvtnq_s32_f32(vmulq_f32(v, vld1q_f32(inverse + ch))), zero_point);
    }
    // `v`, channels `ch` to `ch + 4`, into the square's place `q`
    void operator()(float32x4_t v, int ch, Activation* q, int = 4) const { put(v, ch, q + ch); }
    // the same, to `at`
    void put(float32x4_t v, int ch, Activation* at, int = 4) const {
        int8x8_t b = vqmovn_s16(vcombine_s16(vqmovn_s32(integers(v, ch)), vdup_n_s16(0)));
        vst1_lane_s32((int32_t*)at, vreinterpret_s32_s8(b), 0);
    }
    // 8 channels, `v0` and `v1`, already multiplied by their inverses and after a ReLU, to `at`
    void put8_scaled(float32x4_t v0, float32x4_t v1, Activation* at) const {
        const int32x4_t i0 = vqaddq_s32(vcvtnq_s32_f32(v0), zero_point), i1 = vqaddq_s32(vcvtnq_s32_f32(v1), zero_point);
        vst1_s8(at, vqmovn_s16(vqmovn_high_s32(vqmovn_s32(i0), i1)));
    }
    // 16 channels from `ch`, `v[4]`
    void group(const float32x4_t* v, int ch, Activation* q) const {
        int16x8_t lo = vqmovn_high_s32(vqmovn_s32(integers(v[0], ch)), integers(v[1], ch + 4));
        int16x8_t hi = vqmovn_high_s32(vqmovn_s32(integers(v[2], ch + 8)), integers(v[3], ch + 12));
        vst1q_s8(q + ch, vqmovn_high_s16(vqmovn_s16(lo), hi));
    }
};
#endif

#if NET_ISA != 2
// AVX2's and NEON's: plain loops, which the compiler vectorizes
inline void linear(const Linear& l, const float* in, float* out) {
    int o = 0;
#if NET_ISA == 1
    // 8 outputs at a time, summed as the compiler's loop below sums one: products, unfused, added up
    // 8 lanes at a time, then the lanes in order onto 0. From the packed weights; the inputs outside
    // the outputs, so that the 8 sums stay in registers.
    if (l.in % 8 == 0)
        for (const float* w = l.packed.data(); o + 8 <= l.out; o += 8) {
            __m256 acc[8];
            for (int k = 0; k < 8; k++) acc[k] = _mm256_setzero_ps();
            for (int i = 0; i < l.in; i += 8, w += 64) {
                const __m256 x = _mm256_loadu_ps(in + i);
                for (int k = 0; k < 8; k++) {
                    // a line every two loads, fetched 2 KB ahead
                    if (k % 2 == 0) _mm_prefetch((const char*)(w + 8 * k + 512), _MM_HINT_T0);
                    acc[k] = _mm256_add_ps(acc[k], Lanes::product(_mm256_load_ps(w + 8 * k), x));
                }
            }
            // lane j of each output's sum to acc[j]
            Lanes::transpose(acc);
            __m256 total = _mm256_setzero_ps();
            for (int j = 0; j < 8; j++) total = _mm256_add_ps(total, acc[j]);
            _mm256_storeu_ps(out + o, _mm256_add_ps(total, _mm256_loadu_ps(l.b.data() + o)));
        }
#endif
    for (; o < l.out; o++) {
        const float* w = l.w.data() + (size_t)o * l.in;
        float sum = 0;
#pragma omp simd reduction(+ : sum)
        for (int i = 0; i < l.in; i++) sum += w[i] * in[i];
        out[o] = l.b[o] + sum;
    }
}

inline void relu(float* x, int count) {
#pragma omp simd
    for (int i = 0; i < count; i++) x[i] = std::max(x[i], 0.0f);
}
#endif

using F = Lanes::F;
constexpr int W = Lanes::W;
// the passes take channels 16 at a time, G vectors: a fixed number, which the compiler keeps in
// registers (channels come in 16s, but for a convolution's input after a block's pooled channels)
constexpr int G = 16 / W;

// where square `s` goes in a convolution's padded input of `cin` channels
inline Activation* padded_square(Activation* padded, int s, int cin) {
    return padded + ((s / 8 + 1) * 10 + s % 8 + 1) * cin;
}

// the border all round the board of `c`'s padded input, its zero point; the board is written by the
// passes below
inline void border(const Conv& c, Activation* padded) {
    const Activation zero = (Activation)(c.zero_point - ACTIVATION_SHIFT);
    const int cin = c.cin;
    std::fill(padded, padded + 11 * cin, zero);  // the first row, and the second's first square
    for (int r = 1; r < 8; r++)  // a row's last square and the next's first
        std::fill(padded + (r * 10 + 9) * cin, padded + (r * 10 + 11) * cin, zero);
    std::fill(padded + 89 * cin, padded + PADDED * cin, zero);  // the ninth row's last, and the last row
}

// a channel normalization's mean and 1 / std for each square of `x`, (64, stride), over its first `ch`
// (a multiple of W) channels: W squares at a time, so that their sums don't wait on each other. The
// channels' loop is the outer one, so that the W sums stay in registers (under a loop of a runtime
// length the compiler keeps them in memory); each square's sum still adds its channels in order.
inline void norm_stats(const float* x, int stride, int ch, float eps, float* mean, float* rstd) {
    const F count = Lanes::set1((float)ch);
    for (int s0 = 0; s0 < SQUARES; s0 += W) {
        const float* v = x + (size_t)s0 * stride;
        F acc[W];
        for (int s = 0; s < W; s++) acc[s] = Lanes::zero();
        for (int i = 0; i < ch; i += W)
            for (int s = 0; s < W; s++) acc[s] = Lanes::add(acc[s], Lanes::load(v + (size_t)s * stride + i));
        Lanes::store(mean + s0, Lanes::div(Lanes::reduce(acc), count));
        F m[W];
        for (int s = 0; s < W; s++) {
            m[s] = Lanes::set1(mean[s0 + s]);
            acc[s] = Lanes::zero();
        }
        for (int i = 0; i < ch; i += W)
            for (int s = 0; s < W; s++) {
                F d = Lanes::sub(Lanes::load(v + (size_t)s * stride + i), m[s]);
                acc[s] = Lanes::fma(d, d, acc[s]);
            }
        Lanes::store(rstd + s0, Lanes::div(Lanes::set1(1.0f), Lanes::sqrt(Lanes::add(Lanes::div(Lanes::reduce(acc), count),
                                                                                       Lanes::set1(eps)))));
    }
}

// a normalization of type `TYPE` of every square, with its statistics for a channel normalization
template <int TYPE>
struct Normalizer {
    const float* a;
    const float* c;
    alignas(64) float mean[SQUARES], rstd[SQUARES];
    Normalizer(const Norm& n, const float* x, int stride, int ch) : a(n.a.data()), c(n.c.data()) {
        if (TYPE == NORM_CHANNEL) norm_stats(x, stride, ch, n.eps, mean, rstd);
    }
    // square `s`'s
    struct Square {
        const float* a;
        const float* c;
        F mean, rstd;
        // its channels `i` to `i + W`, `v`, normalized
        F operator()(F v, int i) const {
            if (TYPE == NORM_CHANNEL)
                return Lanes::fma(Lanes::mul(Lanes::sub(v, mean), rstd), Lanes::load(a + i), Lanes::load(c + i));
            if (TYPE == NORM_AFFINE) return Lanes::fma(v, Lanes::load(a + i), Lanes::load(c + i));
            return v;
        }
    };
    Square square(int s) const {
        if (TYPE == NORM_CHANNEL) return {a, c, Lanes::set1(mean[s]), Lanes::set1(rstd[s])};
        return {a, c, Lanes::zero(), Lanes::zero()};
    }
    // channel `i` of squares `s` to `s + W`, `v`, normalized
    F column(F v, int s, int i) const {
        if (TYPE == NORM_CHANNEL)
            return Lanes::fma(Lanes::mul(Lanes::sub(v, Lanes::load(mean + s)), Lanes::load(rstd + s)), Lanes::set1(a[i]),
                              Lanes::set1(c[i]));
        if (TYPE == NORM_AFFINE) return Lanes::fma(v, Lanes::set1(a[i]), Lanes::set1(c[i]));
        return v;
    }
};

// `f` called with the `Normalizer` of `n`, for `x`, (64, stride), its first `ch` (a multiple of W)
// channels
template <class Fn>
inline void with_norm(const Norm& n, const float* x, int stride, int ch, Fn f) {
    if (n.type == NORM_CHANNEL) f(Normalizer<NORM_CHANNEL>(n, x, stride, ch));
    else if (n.type == NORM_AFFINE) f(Normalizer<NORM_AFFINE>(n, x, stride, ch));
    else f(Normalizer<NORM_NONE>(n, x, stride, ch));
}

// `n` of each square's first `ch` (a multiple of W) channels of `x`, (64, stride), in place, then a
// ReLU if `relu`
inline void normalize(const Norm& n, float* x, int stride, int ch, bool relu) {
    if (n.type == NORM_NONE && !relu) return;
    with_norm(n, x, stride, ch, [&](const auto& norm) {
        for (int s = 0; s < SQUARES; s++) {
            const auto square = norm.square(s);
            float* v = x + s * stride;
            for (int i = 0; i < ch; i += W) {
                F out = square(Lanes::load(v + i), i);
                Lanes::store(v + i, relu ? Lanes::relu(out) : out);
            }
        }
    });
}

// a square's `cin` (a multiple of 16) channels quantized for `quantize`'s convolution into its place
// `q`, 16 at a time, each W from `i` given by `value(i)`. (`quantize` by value: the float stores could
// alias it otherwise, and the compiler would load it again after each. Always inlined: Apple's clang
// otherwise calls it, a square at a time.)
template <class Fn>
__attribute__((always_inline)) inline void quantize_square(const Quantizer quantize, const int cin, Activation* q, Fn value) {
    for (int i = 0; i < cin; i += 16) {
        F out[G];
        for (int g = 0; g < G; g++) out[g] = value(i + g * W);
        quantize.group(out, i, q);
    }
}

// relu(n(x)), each square's `c.cin` (a multiple of 16) channels of `x`, (64, stride), quantized for `c`
// into `padded`; and kept in `keep` too if given
inline void normalize_quantize(const Norm& n, const float* x, int stride, const Conv& c, Activation* padded,
                               float* keep = nullptr) {
    border(c, padded);
    const Quantizer quantize(c);
    const int cin = c.cin;
    with_norm(n, x, stride, cin, [&](const auto& norm) {
        for (int s = 0; s < SQUARES; s++) {
            const auto square = norm.square(s);
            const float* v = x + s * stride;
            quantize_square(quantize, cin, padded_square(padded, s, cin), [&](int i) {
                F out = Lanes::relu(square(Lanes::load(v + i), i));
                if (keep) Lanes::store(keep + s * stride + i, out);
                return out;
            });
        }
    });
}

// the post layout's residual: x = max(x + n(y), 0), each square's `c.cin` channels of `x` and `y`,
// (64, stride), quantized for `c`, the next convolution, into `padded`
inline void residual_quantize(const Norm& n, const float* y, float* x, int stride, const Conv& c, Activation* padded) {
    border(c, padded);
    const Quantizer quantize(c);
    const int cin = c.cin;
    with_norm(n, y, stride, cin, [&](const auto& norm) {
        for (int s = 0; s < SQUARES; s++) {
            const auto square = norm.square(s);
            float* v = x + s * stride;
            quantize_square(quantize, cin, padded_square(padded, s, cin), [&](int j) {
                F out = Lanes::relu_sum(Lanes::add(Lanes::load(v + j), square(Lanes::load(y + s * stride + j), j)));
                Lanes::store(v + j, out);
                return out;
            });
        }
    });
}

// a block's global pooling bias, and its second convolution's input: of `y`, (64, stride), the first
// convolution's output, n of each square's `ch` channels; the last `ch - c.cin` after a ReLU pooled
// (each one's mean and maximum over the board) and through `pool`, the bias; the first `c.cin` plus the
// bias, after a ReLU (`pre`) or with one after the sum, quantized for `c` into `padded`. y stays as it
// was.
inline void pool_bias_quantize(const Norm& n, const Linear& pool, const float* y, int stride, int ch, bool pre,
                               const Conv& c, Activation* padded) {
    border(c, padded);
    const Quantizer quantize(c);
    const int kept = c.cin, count = ch - kept;
    with_norm(n, y, stride, ch, [&](const auto& norm) {
        float pooled[2 * MAX_POOLED], bias[MAX_WIDTH];
        // 16 channels at a time from the 16 the first pooled one is in (whole vectors, all within the
        // `ch`); only the pooled ones' kept
        for (int first = kept & ~15; first < ch; first += 16) {
            F sum[G], most[G];
            for (int g = 0; g < G; g++) {
                sum[g] = Lanes::zero();
                most[g] = Lanes::set1(-INFINITY);
            }
            for (int s = 0; s < SQUARES; s++) {
                const auto square = norm.square(s);
                for (int g = 0; g < G; g++) {
                    const int i = first + g * W;
                    const F v = Lanes::relu(square(Lanes::load(y + s * stride + i), i));
                    sum[g] = Lanes::add(sum[g], v);
                    most[g] = Lanes::most(most[g], v);
                }
            }
            alignas(64) float mean[16], top[16];
            for (int g = 0; g < G; g++) {
                Lanes::store(mean + g * W, Lanes::mul(sum[g], Lanes::set1(1.0f / SQUARES)));
                Lanes::store(top + g * W, most[g]);
            }
            for (int j = std::max(kept - first, 0); j < 16; j++) {
                pooled[first + j - kept] = mean[j];
                pooled[count + first + j - kept] = top[j];
            }
        }
        linear(pool, pooled, bias);
        const int whole = kept & ~15;
        for (int s = 0; s < SQUARES; s++) {
            const auto square = norm.square(s);
            const float* v = y + s * stride;
            Activation* q = padded_square(padded, s, kept);
            quantize_square(quantize, whole, q, [&](int i) {
                const F x = square(Lanes::load(v + i), i), b = Lanes::load(bias + i);
                return pre ? Lanes::add(Lanes::relu(x), b) : Lanes::relu_sum(Lanes::add(x, b));
            });
            // channels come in fours: the norm's whole vector is within `ch`, its last lanes unused
            for (int i = whole; i < kept; i += W) {
                const int m = kept - i;
                const F x = square(Lanes::load(v + i), i), b = Lanes::load(bias + i, m);
                quantize(pre ? Lanes::add(Lanes::relu(x), b) : Lanes::relu_sum(Lanes::add(x, b)), i, q, m);
            }
        }
    });
}

// relu(n(x)) of each square's `ch` (a multiple of 16) channels of `x`, (64, stride), pooled:
// each one's mean and maximum over the board, to (2 * ch); x as it was
inline void normalize_pool(const Norm& n, const float* x, int stride, int ch, float* out) {
    with_norm(n, x, stride, ch, [&](const auto& norm) {
        for (int first = 0; first < ch; first += 16) {
            F sum[G], most[G];
            for (int g = 0; g < G; g++) {
                sum[g] = Lanes::zero();
                most[g] = Lanes::set1(-INFINITY);
            }
            for (int s = 0; s < SQUARES; s++) {
                const auto square = norm.square(s);
                for (int g = 0; g < G; g++) {
                    const int i = first + g * W;
                    F v = Lanes::relu(square(Lanes::load(x + s * stride + i), i));
                    sum[g] = Lanes::add(sum[g], v);
                    most[g] = Lanes::most(most[g], v);
                }
            }
            for (int g = 0; g < G; g++) {
                Lanes::store(out + first + g * W, Lanes::mul(sum[g], Lanes::set1(1.0f / SQUARES)));
                Lanes::store(out + ch + first + g * W, most[g]);
            }
        }
    });
}

// the policy's logit of each square: the sum, in order onto 0, of std::max(p + bias, 0) * square_w, the
// products rounded on their own, over p = n(h), the square's first H (a multiple of W) channels of h,
// (64, stride); as the compiler's loop summed one square, here W squares a lane each, their channels
// transposed. K groups of W squares at a time, so that their sums don't wait on each other (AVX-512's
// and NEON's 32 registers hold 4 groups' columns; AVX2's 16 only one group's).
inline void policy_logits(const Norm& n, const float* h, int stride, int H, const float* bias, const float* square_w,
                          float* logits) {
    constexpr int K = NET_ISA == 1 ? 1 : 4;
    with_norm(n, h, stride, H, [&](const auto& norm) {
        for (int s0 = 0; s0 < SQUARES; s0 += K * W) {
            F logit[K];
            for (int k = 0; k < K; k++) logit[k] = Lanes::zero();
            for (int i0 = 0; i0 < H; i0 += W) {
                F column[K][W];
                for (int k = 0; k < K; k++) {
                    for (int s = 0; s < W; s++) column[k][s] = Lanes::load(h + (s0 + k * W + s) * stride + i0);
                    Lanes::transpose(column[k]);
                }
                for (int j = 0; j < W; j++) {
                    const int i = i0 + j;
                    const F b = Lanes::set1(bias[i]), w = Lanes::set1(square_w[i]);
                    for (int k = 0; k < K; k++) {
                        F p = Lanes::add(norm.column(column[k][j], s0 + k * W, i), b);
                        logit[k] = Lanes::add(logit[k], Lanes::product(Lanes::max0(p), w));
                    }
                }
            }
            for (int k = 0; k < K; k++) Lanes::store(logits + s0 + k * W, logit[k]);
        }
    });
}

// ConvNeXt blocks. Square `s`'s W channels from `ch`, `v`, quantized by `q` into a 1x1's input of
// `cin` channels, `in` (see `input1_at`)
template <class In>
NET_INLINE void quantize1(const Quantizer& q, F v, int s, int ch, int cin, In* in) { q.put(v, ch, in + input1_at(s, ch, cin)); }

// expand's outputs, after a ReLU, quantized for the project into its input, `in`, of `cin` channels.
// NEON's come with the project's inverses folded into expand's scale and bias (`convnext_block`), and
// 8 outputs from `o` at a time (`put8`): the epilogue only rounds, where it was half of expand's time
struct ExpandOut {
    Quantizer quantize;
    Input1* in;
    int cin;
    NET_INLINE void put(int s, int o, F v) const { quantize1(quantize, Lanes::relu(v), s, o, cin, in); }
#if NET_ISA == 3
    NET_INLINE void put8(int s, int o, F v0, F v1) const {
        quantize.put8_scaled(Lanes::relu(v0), Lanes::relu(v1), in + input1_at(s, o, cin));
    }
#elif NET_SPLIT1
    Residuals* rest;  // the project's inputs above 127
    // 16 outputs from `o`, narrowed together
    NET_INLINE void put16(int s, int o, F v0, F v1) const { quantize.project_split(v0, v1, s, o, in + (size_t)s * cin + o, *rest); }
#elif NET_ISA == 1
    NET_INLINE void put16(int s, int o, F v0, F v1) const {
        __m128i b = quantize.project_bytes(v0, v1, o);
        if (INPUT1_TOP == 127) b = _mm_min_epu8(b, _mm_set1_epi8(127));  // v3-7bit's
        _mm_storeu_si128((__m128i*)(in + (size_t)s * cin + o), b);
    }
#endif
};

// project's outputs, added to the trunk `x`, (64, channels)
struct ProjectOut {
    float* x;
    int channels;
    NET_INLINE void put(int s, int o, F v) const {
        float* at = x + (size_t)s * channels + o;
        Lanes::store(at, Lanes::add(Lanes::load(at), v));
    }
    NET_INLINE void put8(int s, int o, F v0, F v1) const {
        put(s, o, v0);
        put(s, o + 4, v1);
    }
    NET_INLINE void put16(int s, int o, F v0, F v1) const {
        put(s, o, v0);
        put(s, o + 8, v1);
    }
};

// the rays' taps: 7 rows of 3 above, the middle row's 15, 7 rows of 3 below
constexpr int RAY_TAPS = 57;
static_assert(FLOAT_LANES == W);

// The rays' depthwise filter (see `Depthwise::rays`), a row of 8 outputs by `CV` vectors of channels
// at a time, `acc` (vector c's output i at acc[8c + i]), `row` and `w` at the first vector's
// channels. From the row D rows away, its 3 taps (dy, -D), (dy, 0) and (dy, D), `w` the first's
// weights, in that order, the squares off the board skipped as the unrolled loop is compiled
template <int D, int CV>
NET_INLINE void ray_row(F* acc, const float* row, int C, const float* w) {
    NET_UNROLL for (int c = 0; c < CV; c++) {
        const float* wc = w + c * RAY_TAPS * W;
        const F w0 = Lanes::load(wc), w1 = Lanes::load(wc + W), w2 = Lanes::load(wc + 2 * W);
        const float* r = row + c * W;
        // with 32 registers the row's 8 inputs loaded once (NEON has no memory operands); AVX2's
        // fmas take them from memory
        F in[8];
        if (NET_ISA != 1) NET_UNROLL for (int x = 0; x < 8; x++) in[x] = Lanes::load(r + x * C);
        auto input = [&](int x) { return NET_ISA != 1 ? in[x] : Lanes::load(r + x * C); };
        NET_UNROLL for (int i = 0; i < 8; i++) {
            F& a = acc[8 * c + i];
            if (i - D >= 0) a = Lanes::fma(w0, input(i - D), a);
            a = Lanes::fma(w1, input(i), a);
            if (i + D < 8) a = Lanes::fma(w2, input(i + D), a);
        }
    }
}

// and from the output's own row: its 15 taps (0, -7) to (0, 7), `w` the first's weights. A vector of
// channels at a time, its row's 8 inputs in registers and each tap's weights loaded once (NEON has no
// memory operands: a weight a fma made its loads twice its fmas); each output's taps in order.
template <int CV>
NET_INLINE void ray_middle(F* acc, const float* row, int C, const float* w) {
    NET_UNROLL for (int c = 0; c < CV; c++) {
        F in[8];
        NET_UNROLL for (int x = 0; x < 8; x++) in[x] = Lanes::load(row + x * C + c * W);
        NET_UNROLL for (int d = -7; d <= 7; d++) {
            const F wd = Lanes::load(w + c * RAY_TAPS * W + (d + 7) * W);
            NET_UNROLL for (int i = 0; i < 8; i++) if (i + d >= 0 && i + d < 8)
                acc[8 * c + i] = Lanes::fma(wd, in[i + d], acc[8 * c + i]);
        }
    }
}

// the rays' filter of the board's row `y`, CV vectors of channels from `ch`, into `acc`: only taps on
// the board
template <int CV>
NET_INLINE void ray_filter_row(const Depthwise& d, const float* x, int C, int ch, int y, F* acc) {
    const float* w = d.ray_w.data() + (size_t)ch * RAY_TAPS;
    for (int dy = -7; dy <= 7; dy++) {
        const int yy = y + dy;
        if (yy < 0 || yy >= 8) continue;
        const float* row = x + (size_t)yy * 8 * C + ch;
        if (dy == 0) {
            ray_middle<CV>(acc, row, C, w + 21 * W);
            continue;
        }
        // the row's 3 taps: rows above the middle's first, 3 each
        const float* wt = w + (dy < 0 ? 3 * (dy + 7) : 36 + 3 * (dy - 1)) * W;
        switch (dy < 0 ? -dy : dy) {
            case 1: ray_row<1, CV>(acc, row, C, wt); break;
            case 2: ray_row<2, CV>(acc, row, C, wt); break;
            case 3: ray_row<3, CV>(acc, row, C, wt); break;
            case 4: ray_row<4, CV>(acc, row, C, wt); break;
            case 5: ray_row<5, CV>(acc, row, C, wt); break;
            case 6: ray_row<6, CV>(acc, row, C, wt); break;
            default: ray_row<7, CV>(acc, row, C, wt); break;
        }
    }
}


// The gated scan (see `Depthwise::scan`). Along each direction from the output square, Horner's
// scheme from the far end: s = w_L x_L, then s = w_k x_k + g_k s down to 1 step out, so each step is
// one product and one fma, and no products of gates are formed; the last step adds into the output,
// acc += g_1 s + w_1 x_1. Each tap's input and gate at a constant offset from its vector's, in one of
// these layouts (`scan_gates` writes them):
// - SCAN_BLOCKED: the trunk copied and the gates spread over their channels, both by vectors of
//   channels, (C / W, 64, W);
// - SCAN_DIRECT: the trunk as it is, (64, C), and the gates by gate channel, (G, 64), each gate
//   broadcast over a vector of channels (a gate of W channels or more);
// - SCAN_SPREAD: the trunk as it is, the gates spread over their channels, (64, C);
// - SCAN_BROADCAST: the trunk copied as for SCAN_BLOCKED, and the gates by gate channel, each
//   broadcast to a vector a square, (G, 64, W) (a gate of W channels or more).
// STRIDE is the floats from one square's vector to the next's, W for a copied trunk, else C: a
// constant, so each tap's offset is one (a stride known only at run time cost Zen 5 46% of the scan
// in address arithmetic), and each width read in place is its own kernel (see `scan_layout`).
enum { SCAN_BLOCKED, SCAN_DIRECT, SCAN_SPREAD, SCAN_BROADCAST };
// (SCAN_BROADCAST tested only on AVX2, the one ISA `scan_layout` picks it on: tested on AVX-512 too,
// GCC's gate code for a 9x64 cost it 3% in MCTS)
constexpr bool scan_trunk_copied(int layout) { return layout == SCAN_BLOCKED || (NET_ISA == 1 && layout == SCAN_BROADCAST); }

// the lengths the scan is compiled for (see `mix`)
inline bool scan_length_compiled(int length) { return length == 4 || length == 7; }

// the steps from (y, x) along (dy, dx) to the board's edge, at most `n`
constexpr int scan_steps(int y, int x, int dy, int dx, int n) {
    const int a = dy > 0 ? 7 - y : dy < 0 ? y : n, b = dx > 0 ? 7 - x : dx < 0 ? x : n;
    return std::min(n, std::min(a, b));
}

// direction D's sums of row Y's outputs I0 to I0 + NI - 1, into acc (output i at acc[i])
template <int N, int Y, int D, int I0, int NI, int LAYOUT, int STRIDE>
NET_INLINE void scan_direction(F* acc, const float* x, const float* g, const float* w) {
    constexpr int dy = SCAN_DY[D], dx = SCAN_DX[D];
    F s[NI];
    NET_UNROLL for (int k = N; k >= 1; k--) {
        const F wk = Lanes::load(w + (1 + D * N + k - 1) * W);
        NET_UNROLL for (int j = 0; j < NI; j++) {
            const int i = I0 + j, L = scan_steps(Y, i, dy, dx, N);
            if (k > L) continue;
            const int sq = (Y + k * dy) * 8 + i + k * dx;
            const F xk = Lanes::load(x + sq * STRIDE);
            auto gate = [&] { return LAYOUT == SCAN_DIRECT ? Lanes::set1(g[sq]) : Lanes::load(g + sq * STRIDE); };
            if (k == L && k == 1) {
                acc[i] = Lanes::fma(wk, xk, acc[i]);
            } else if (k == L) {
                s[j] = Lanes::mul(wk, xk);
            } else if (k > 1) {
                s[j] = Lanes::fma(s[j], gate(), Lanes::mul(wk, xk));
            } else {
                acc[i] = Lanes::fma(s[j], gate(), acc[i]);
                acc[i] = Lanes::fma(wk, xk, acc[i]);
            }
        }
    }
}

// AVX2's 16 registers hold a row's 8 sums and 4 directions' partial sums; the others' 32, 8 of each
constexpr int SCAN_CHAINS = NET_ISA == 1 ? 4 : 8;

template <int N, int Y, int D, int LAYOUT, int STRIDE>
NET_INLINE void scan_direction_row(F* acc, const float* x, const float* g, const float* w) {
    scan_direction<N, Y, D, 0, SCAN_CHAINS, LAYOUT, STRIDE>(acc, x, g, w);
    if (SCAN_CHAINS < 8) scan_direction<N, Y, D, SCAN_CHAINS % 8, 8 - SCAN_CHAINS, LAYOUT, STRIDE>(acc, x, g, w);
}

// row Y's outputs, CV vectors of channels from `ch`, into acc (vector c's output i at acc[8c + i]),
// from the trunk `x` and the gates `g` in LAYOUT
template <int N, int Y, int CV, int LAYOUT, int STRIDE>
NET_INLINE void scan_row(const Depthwise& d, const float* x, const float* g, int ch, F* acc) {
    constexpr int T = 1 + 8 * N;
    const int size = (int)d.bias.size() / d.gates;  // channels a gate
    NET_UNROLL for (int c = 0; c < CV; c++) {
        const int at = ch + c * W;
        const float* w = d.scan_w.data() + (size_t)at * T;
        const float* xc = scan_trunk_copied(LAYOUT) ? x + (size_t)at * SQUARES : x + at;
        const float* gc = LAYOUT == SCAN_BLOCKED     ? g + (size_t)at * SQUARES
                          : LAYOUT == SCAN_DIRECT    ? g + (size_t)(at / size) * SQUARES
                          : LAYOUT == SCAN_BROADCAST ? g + (size_t)(at / size) * SQUARES * W
                                                     : g + at;
        F* a = acc + 8 * c;
        const F w0 = Lanes::load(w);
        NET_UNROLL for (int i = 0; i < 8; i++) a[i] = Lanes::fma(w0, Lanes::load(xc + (Y * 8 + i) * STRIDE), a[i]);
        scan_direction_row<N, Y, 0, LAYOUT, STRIDE>(a, xc, gc, w);
        scan_direction_row<N, Y, 1, LAYOUT, STRIDE>(a, xc, gc, w);
        scan_direction_row<N, Y, 2, LAYOUT, STRIDE>(a, xc, gc, w);
        scan_direction_row<N, Y, 3, LAYOUT, STRIDE>(a, xc, gc, w);
        scan_direction_row<N, Y, 4, LAYOUT, STRIDE>(a, xc, gc, w);
        scan_direction_row<N, Y, 5, LAYOUT, STRIDE>(a, xc, gc, w);
        scan_direction_row<N, Y, 6, LAYOUT, STRIDE>(a, xc, gc, w);
        scan_direction_row<N, Y, 7, LAYOUT, STRIDE>(a, xc, gc, w);
    }
}

template <int N, int CV, int LAYOUT, int STRIDE>
NET_INLINE void scan_row_n(const Depthwise& d, const float* x, const float* g, int ch, int y, F* acc) {
    switch (y) {
        case 0: scan_row<N, 0, CV, LAYOUT, STRIDE>(d, x, g, ch, acc); break;
        case 1: scan_row<N, 1, CV, LAYOUT, STRIDE>(d, x, g, ch, acc); break;
        case 2: scan_row<N, 2, CV, LAYOUT, STRIDE>(d, x, g, ch, acc); break;
        case 3: scan_row<N, 3, CV, LAYOUT, STRIDE>(d, x, g, ch, acc); break;
        case 4: scan_row<N, 4, CV, LAYOUT, STRIDE>(d, x, g, ch, acc); break;
        case 5: scan_row<N, 5, CV, LAYOUT, STRIDE>(d, x, g, ch, acc); break;
        case 6: scan_row<N, 6, CV, LAYOUT, STRIDE>(d, x, g, ch, acc); break;
        default: scan_row<N, 7, CV, LAYOUT, STRIDE>(d, x, g, ch, acc); break;
    }
}

// The layout `scan_gates` writes for `d` on C channels (see `SCAN_BLOCKED`). The trunk is read in
// place only at the widths `scan` compiles that for, each a large unrolled kernel a length (about 1.3
// s of compile time a level); a 9x96 read in place (SCAN_SPREAD) was no faster than SCAN_BLOCKED on
// Zen 5. Gates of a vector of channels or more: AVX-512's and NEON's fmas take a broadcast operand
// (`{1to16}`, by element), so SCAN_DIRECT; AVX2's don't, and a broadcast at each use cost its scan
// 11-13% (Zen 5), more than broadcasting each gate once beforehand, SCAN_BROADCAST, at any width.
inline int scan_layout(const Depthwise& d, int C) {
    const bool vector_gates = (C / d.gates) % W == 0;
    if (NET_ISA == 1 && vector_gates) return SCAN_BROADCAST;
    if (C == 64) return vector_gates ? SCAN_DIRECT : SCAN_SPREAD;
    return C == 128 && vector_gates ? SCAN_DIRECT : SCAN_BLOCKED;
}

// sigmoid(z) = 1 / (1 + exp(-z)), exp by 2^n (n = round(-z log2 e)) times a polynomial of the rest
// (relative error about 2e-7), of K vectors `z` in place, each step of all K at once: a vector's steps
// are one chain of about 12 dependent operations, which one at a time left the pipes idle (Neoverse
// V2: 8 at once 37% faster)
template <int K>
NET_INLINE void sigmoids(F* z) {
    F n[K], r[K], p[K];
    NET_UNROLL for (int k = 0; k < K; k++) {
        const F t = Lanes::most(Lanes::set1(-87.0f), Lanes::mul(Lanes::set1(-1.0f), z[k]));
        z[k] = Lanes::sub(Lanes::zero(), Lanes::most(Lanes::set1(-87.0f), Lanes::sub(Lanes::zero(), t)));  // within -87 to 87
    }
    NET_UNROLL for (int k = 0; k < K; k++) {
#if NET_ISA == 2
        n[k] = _mm512_roundscale_ps(Lanes::mul(z[k], Lanes::set1(1.44269504f)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
#elif NET_ISA == 1
        n[k] = _mm256_round_ps(Lanes::mul(z[k], Lanes::set1(1.44269504f)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
#else
        n[k] = vrndnq_f32(Lanes::mul(z[k], Lanes::set1(1.44269504f)));
#endif
    }
    NET_UNROLL for (int k = 0; k < K; k++) r[k] = Lanes::fma(n[k], Lanes::set1(-0.693145752f), z[k]);
    NET_UNROLL for (int k = 0; k < K; k++) r[k] = Lanes::fma(n[k], Lanes::set1(-1.42860677e-6f), r[k]);
    NET_UNROLL for (int k = 0; k < K; k++) p[k] = Lanes::fma(Lanes::set1(1.0f / 720), r[k], Lanes::set1(1.0f / 120));
    NET_UNROLL for (int k = 0; k < K; k++) p[k] = Lanes::fma(p[k], r[k], Lanes::set1(1.0f / 24));
    NET_UNROLL for (int k = 0; k < K; k++) p[k] = Lanes::fma(p[k], r[k], Lanes::set1(1.0f / 6));
    NET_UNROLL for (int k = 0; k < K; k++) p[k] = Lanes::fma(p[k], r[k], Lanes::set1(0.5f));
    NET_UNROLL for (int k = 0; k < K; k++) p[k] = Lanes::fma(p[k], r[k], Lanes::set1(1.0f));
    NET_UNROLL for (int k = 0; k < K; k++) p[k] = Lanes::fma(p[k], r[k], Lanes::set1(1.0f));
    NET_UNROLL for (int k = 0; k < K; k++) {
#if NET_ISA == 2
        const F e = _mm512_scalef_ps(p[k], n[k]);
        const F d = _mm512_add_ps(_mm512_set1_ps(1.0f), e);
        const F rcp = _mm512_rcp14_ps(d);
        z[k] = _mm512_fmadd_ps(rcp, _mm512_fnmadd_ps(d, rcp, _mm512_set1_ps(1.0f)), rcp);
#elif NET_ISA == 1
        const F e = Lanes::mul(p[k], _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(n[k]), _mm256_set1_epi32(127)), 23)));
        z[k] = Lanes::div(Lanes::set1(1.0f), Lanes::add(Lanes::set1(1.0f), e));
#else
        const F e = Lanes::mul(p[k], vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(vcvtnq_s32_f32(n[k]), vdupq_n_s32(127)), 23)));
        z[k] = Lanes::div(Lanes::set1(1.0f), Lanes::add(Lanes::set1(1.0f), e));
#endif
    }
}

// `sigmoids` of `n` floats at `v` in place, n a multiple of W
inline void sigmoid(float* v, int n) {
    constexpr int K = NET_ISA == 1 ? 4 : 8;  // AVX2's 16 registers: 3 vectors a sigmoid in flight
    int j = 0;
    for (; j + K * W <= n; j += K * W) {
        F z[K];
        NET_UNROLL for (int k = 0; k < K; k++) z[k] = Lanes::load(v + j + k * W);
        sigmoids<K>(z);
        NET_UNROLL for (int k = 0; k < K; k++) Lanes::store(v + j + k * W, z[k]);
    }
    for (; j < n; j += W) {
        F z = Lanes::load(v + j);
        sigmoids<1>(&z);
        Lanes::store(v + j, z);
    }
}

// `d`'s gates' sums of the trunk `x`, (64, C), gate_w x + gate_b, to `gates`, (64, G), and for
// a copied trunk (`scan_trunk_copied`) the trunk copied to `xb`: W sums at a time (squares by gate
// channels, in order), each a vector of channels' products, then the vectors' lanes summed
// (`Lanes::reduce`)
template <int G>
inline void gate_sums(const Depthwise& d, const float* x, int C, float* gates, float* xb) {
    // the sums of S squares' gates at once, each weight's vector loaded once for them all, in
    // registers: 16 sums (AVX2: 8), S G a multiple of W for `Lanes::reduce`
    constexpr int sums = NET_ISA == 1 ? 8 : 16, S = G >= sums ? 1 : sums / G;
    static_assert(S * G % W == 0);
    const bool blocked = scan_trunk_copied(scan_layout(d, C));
    const float* gate_w = d.gate_w.data();
    for (int sq0 = 0; sq0 < SQUARES; sq0 += S) {
        F acc[S * G];
        NET_UNROLL for (int k = 0; k < S * G; k++) acc[k] = Lanes::zero();
        for (int i = 0; i < C; i += W) {
            F xs[S];
            NET_UNROLL for (int s = 0; s < S; s++) {
                xs[s] = Lanes::load(x + (size_t)(sq0 + s) * C + i);
                if (blocked) Lanes::store(xb + (size_t)i * SQUARES + (sq0 + s) * W, xs[s]);
            }
            NET_UNROLL for (int o = 0; o < G; o++) {
                F w = Lanes::load(gate_w + (size_t)o * C + i);
#if NET_ISA == 2 || NET_ISA == 1
                // in a register for the S squares: GCC would fold the load into each fma, S loads for one,
                // and loads, not fmas, would bound the sums (v4: 72 a 64 fmas)
                if constexpr (S > 1) asm("" : "+v"(w));
#endif
                NET_UNROLL for (int s = 0; s < S; s++) acc[s * G + o] = Lanes::fma(w, xs[s], acc[s * G + o]);
            }
        }
        NET_UNROLL for (int k = 0; k < S * G; k += W) {
            const int j = sq0 * G + k;
            Lanes::store(gates + j, Lanes::add(Lanes::reduce(acc + k), Lanes::load(d.gate_b.data() + j)));
        }
    }
}

// The first block's gates' sums from the discs, as `fold_disc_gates` tabled them: a square's 3 rows'
// patterns (`stem`'s `rows`) each look up G sums, added to the constants'. For a copied trunk
// (`scan_trunk_copied`) `x` copied to `xb` as `gate_sums` does.
template <int G>
inline void disc_gate_sums(const Depthwise& d, const int* rows, int parity, const float* x, int C, float* gates,
                           float* xb) {
    const float* table = d.disc_gates.data();
    const float* constants = table + (size_t)(3 * 64 + parity * d.disc_orbits) * G;
    const bool by_orbit = d.disc_orbits > 1;
    for (int sq = 0; sq < SQUARES; sq++) {
        const int y = sq / 8, x0 = sq % 8;
        const float* constant = constants + (by_orbit ? (size_t)ORBIT[sq] * G : 0);
        const float* r0 = table + (size_t)rows[y * 8 + x0] * G;
        const float* r1 = table + (size_t)(64 + rows[(y + 1) * 8 + x0]) * G;
        const float* r2 = table + (size_t)(128 + rows[(y + 2) * 8 + x0]) * G;
        float* out = gates + sq * G;
        // by vectors of 8 (x86) or 4 (NEON) gates where they fill them: else GCC vectorizes over the
        // squares, by gathers
#if NET_ISA == 2 || NET_ISA == 1
        if constexpr (G % 8 == 0) {
            NET_UNROLL for (int o = 0; o < G; o += 8)
                _mm256_storeu_ps(out + o, _mm256_add_ps(_mm256_add_ps(_mm256_add_ps(_mm256_loadu_ps(constant + o), _mm256_loadu_ps(r0 + o)),
                                                                      _mm256_loadu_ps(r1 + o)), _mm256_loadu_ps(r2 + o)));
            continue;
        }
#else
        if constexpr (G % 4 == 0) {
            NET_UNROLL for (int o = 0; o < G; o += 4)
                vst1q_f32(out + o, vaddq_f32(vaddq_f32(vaddq_f32(vld1q_f32(constant + o), vld1q_f32(r0 + o)), vld1q_f32(r1 + o)), vld1q_f32(r2 + o)));
            continue;
        }
#endif
        NET_UNROLL for (int o = 0; o < G; o++) out[o] = ((constant[o] + r0[o]) + r1[o]) + r2[o];
    }
    if (scan_trunk_copied(scan_layout(d, C)))
        for (int sq = 0; sq < SQUARES; sq++)
            for (int i = 0; i < C; i += W) Lanes::store(xb + (size_t)i * SQUARES + sq * W, Lanes::load(x + (size_t)sq * C + i));
}

// `d`'s gates from their sums `gates`, (64, G), sigmoid of each, to `g` in `scan_layout`'s layout
template <int G>
inline void finish_gates(const Depthwise& d, int C, float* gates, float* g) {
    constexpr int n = SQUARES * G;
    const int size = C / G, layout = scan_layout(d, C);
    sigmoid(gates, n);
#if NET_ISA == 1  // (the only ISA `scan_layout` picks it on)
    if (layout == SCAN_BROADCAST) {
        // by gate channel, a vector a square, (G, 64, W) (no faster by permutes in registers)
        for (int sq = 0; sq < SQUARES; sq++)
            NET_UNROLL for (int o = 0; o < G; o++) Lanes::store(g + ((size_t)o * SQUARES + sq) * W, Lanes::set1(gates[sq * G + o]));
        return;
    }
#endif
    if (layout == SCAN_DIRECT) {
        // by gate channel, (G, 64)
        if constexpr (G == 1) std::memcpy(g, gates, SQUARES * sizeof(float));
        else if constexpr (G % W == 0) {
            // W squares by W gates at a time, transposed in registers
            for (int sq = 0; sq < SQUARES; sq += W) NET_UNROLL for (int o = 0; o < G; o += W) {
                F r[W];
                NET_UNROLL for (int k = 0; k < W; k++) r[k] = Lanes::load(gates + (sq + k) * G + o);
                Lanes::transpose(r);
                NET_UNROLL for (int k = 0; k < W; k++) Lanes::store(g + (o + k) * SQUARES + sq, r[k]);
            }
        } else for (int sq = 0; sq < SQUARES; sq++) NET_UNROLL for (int o = 0; o < G; o++) g[o * SQUARES + sq] = gates[sq * G + o];
        return;
    }
    auto at = [&](int sq, int i) { return layout == SCAN_BLOCKED ? g + (size_t)i * SQUARES + sq * W : g + (size_t)sq * C + i; };
    if (size % W == 0) {  // a gate a vector or more of channels
        for (int sq = 0; sq < SQUARES; sq++)
            for (int i = 0; i < C; i += W) Lanes::store(at(sq, i), Lanes::set1(gates[sq * G + i / size]));
        return;
    }
#if NET_ISA == 2 || NET_ISA == 1
    // each vector's lanes' gates, from its first's: lane l of the vector at channel i takes gate (i + l) / size
    for (int i = 0; i < C; i += W) {
        alignas(64) int idx[W];
        for (int l = 0; l < W; l++) idx[l] = (i + l) / size - i / size;
#if NET_ISA == 2
        const __m512i spread = _mm512_load_si512(idx);
        for (int sq = 0; sq < SQUARES; sq++) Lanes::store(at(sq, i), _mm512_permutexvar_ps(spread, Lanes::load(gates + sq * G + i / size)));
#else
        const __m256i spread = _mm256_load_si256((const __m256i*)idx);
        for (int sq = 0; sq < SQUARES; sq++) Lanes::store(at(sq, i), _mm256_permutevar8x32_ps(Lanes::load(gates + sq * G + i / size), spread));
#endif
    }
#else
    for (int sq = 0; sq < SQUARES; sq++)
        for (int c = 0; c < C; c++) *(at(sq, c - c % W) + c % W) = gates[sq * G + c / size];
#endif
}


// `d`'s gates of the trunk `x`, (64, C), sigmoid(gate_w x + gate_b), to `g` in `scan_layout`'s layout,
// `gates` the sums, (64, gates), and for a copied trunk (`scan_trunk_copied`) the trunk copied to `xb`; from the discs' rows'
// patterns `rows` instead when `d` has `disc_gates`
template <int G>
inline void scan_gates_of(const Depthwise& d, const float* x, const int* rows, int parity, int C, float* gates,
                          float* g, float* xb) {
    if (d.disc_gates.empty()) gate_sums<G>(d, x, C, gates, xb);
    else disc_gate_sums<G>(d, rows, parity, x, C, gates, xb);
    finish_gates<G>(d, C, gates, g);
}

inline void scan_gates(const Depthwise& d, const float* x, const int* rows, int parity, int C, float* gates, float* g,
                       float* xb) {
    switch (d.gates) {
        case 1: return scan_gates_of<1>(d, x, rows, parity, C, gates, g, xb);
        case 2: return scan_gates_of<2>(d, x, rows, parity, C, gates, g, xb);
        case 4: return scan_gates_of<4>(d, x, rows, parity, C, gates, g, xb);
        case 8: return scan_gates_of<8>(d, x, rows, parity, C, gates, g, xb);
        default: return scan_gates_of<16>(d, x, rows, parity, C, gates, g, xb);
    }
}

// `CV` vectors of channels from `ch` of `depthwise`'s, each sum adding its taps in their order
template <int CV, int N, int LAYOUT, int STRIDE, class Store>
NET_INLINE void depthwise_vectors(const Depthwise& d, const float* x, const float* g, int C, int P, int ch, float* pooled,
                                  Store& store) {
    const int taps = (int)d.dy.size();
    bool pool[CV];
    F sum[CV], most[CV], bias[CV];
    NET_UNROLL for (int c = 0; c < CV; c++) {
        pool[c] = ch + (c + 1) * W > C - P;
        sum[c] = Lanes::zero();
        most[c] = Lanes::set1(-INFINITY);
        bias[c] = Lanes::load(d.bias.data() + ch + c * W);
    }
    for (int y = 0; y < 8; y++) {
        F acc[8 * CV];
        NET_UNROLL for (int c = 0; c < CV; c++) NET_UNROLL for (int i = 0; i < 8; i++) acc[8 * c + i] = bias[c];
        if constexpr (N > 0) scan_row_n<N, CV, LAYOUT, STRIDE>(d, scan_trunk_copied(LAYOUT) ? g + (size_t)C * SQUARES : x, g, ch, y, acc);
        else if (d.rays) ray_filter_row<CV>(d, x, C, ch, y, acc);
        else for (int t = 0; t < taps; t++) {
            const int yy = y + d.dy[t], dx = d.dx[t];
            if (yy < 0 || yy >= 8) continue;
            NET_UNROLL for (int c = 0; c < CV; c++) {
                const F w = Lanes::load(d.w.data() + (size_t)t * C + ch + c * W);
                NET_UNROLL for (int i = 0; i < 8; i++) if (i + dx >= 0 && i + dx < 8)
                    acc[8 * c + i] = Lanes::fma(w, Lanes::load(x + (size_t)(yy * 8 + i + dx) * C + ch + c * W), acc[8 * c + i]);
            }
        }
        NET_UNROLL for (int c = 0; c < CV; c++) NET_UNROLL for (int i = 0; i < 8; i++) {
            store(y * 8 + i, ch + c * W, acc[8 * c + i]);
            if (pool[c]) {
                sum[c] = Lanes::add(sum[c], acc[8 * c + i]);
                most[c] = Lanes::most(most[c], acc[8 * c + i]);
            }
        }
    }
    for (int c = 0; c < CV; c++) {
        if (!pool[c]) continue;
        const int first = ch + c * W;
        alignas(64) float mean[W], top[W];
        Lanes::store(mean, Lanes::mul(sum[c], Lanes::set1(1.0f / SQUARES)));
        Lanes::store(top, most[c]);
        for (int j = std::max(C - P - first, 0); j < W; j++) {
            pooled[first + j - (C - P)] = mean[j];
            pooled[P + first + j - (C - P)] = top[j];
        }
    }
}

// AVX-512's and NEON's 32 registers hold two vectors' row of sums (16 chains of fmas, and the
// rows' inputs: 9% faster on Zen 5, 10% on the M4); AVX2's 16 one's
constexpr int DEPTHWISE_VECTORS = NET_ISA == 1 ? 1 : 2;
#ifndef NET_SCAN_VECTORS
#define NET_SCAN_VECTORS 1
#endif
constexpr int SCAN_VECTORS = NET_SCAN_VECTORS;

// `d` of the trunk `x`, (64, C): each square's y, W channels from `ch` at a time, to `store(square,
// ch, y)`, and the last `P` channels' means and maxima over the board to `pooled`, (2P). A row of 8
// squares by `DEPTHWISE_VECTORS` vectors of channels at a time in registers, each tap's weights
// loaded once for the row; each sum adds its taps in their order, from the bias, those off the
// board skipped.
// GCC on ARM schedules instructions before it allocates registers, which spilled the two vectors'
// sums (Neoverse V2: depthwise 41 -> 34 us of a 7x64 without it; its 1x1s are faster with it). x86
// GCC doesn't schedule then by default, and clang has no such pass. GCC also unswitches the rows'
// loop on the pooled flag, which copies the whole unrolled filter: twice the code (a gated scan's
// pass is 20-30 KB) for one branch a row.
#if defined(__aarch64__) && defined(__GNUC__) && !defined(__clang__)
#define NET_DEPTHWISE_ATTRIBUTES __attribute__((optimize("no-schedule-insns", "no-unswitch-loops")))
#elif defined(__GNUC__) && !defined(__clang__)
#define NET_DEPTHWISE_ATTRIBUTES __attribute__((optimize("no-unswitch-loops")))
#else
#define NET_DEPTHWISE_ATTRIBUTES
#endif

template <int N, int LAYOUT, int STRIDE, class Store>
NET_DEPTHWISE_ATTRIBUTES inline void depthwise(const Depthwise& d, const float* x, const float* g, int C, int P, float* pooled,
                                               Store store) {
    constexpr int CV = N > 0 ? SCAN_VECTORS : DEPTHWISE_VECTORS;
    int ch = 0;
    for (; ch + CV * W <= C; ch += CV * W) depthwise_vectors<CV, N, LAYOUT, STRIDE>(d, x, g, C, P, ch, pooled, store);
    if constexpr (CV > 1)  // (with one vector at a time a second copy of the unrolled filter would never run)
        for (; ch < C; ch += W) depthwise_vectors<1, N, LAYOUT, STRIDE>(d, x, g, C, P, ch, pooled, store);
}

// `depthwise`, or `d`'s gated scan (`Depthwise::scan`) from `scan_gates`'s output `g`
template <int N, class Store>
inline void scan(const Depthwise& d, const float* x, const float* g, int C, int P, float* pooled, Store store) {
    switch (scan_layout(d, C)) {
        // only the layouts `scan_layout` picks on this ISA, at its widths
#if NET_ISA == 1
        case SCAN_BROADCAST: return depthwise<N, SCAN_BROADCAST, W>(d, x, g, C, P, pooled, store);
#else
        case SCAN_DIRECT:
            if (C == 128) return depthwise<N, SCAN_DIRECT, 128>(d, x, g, C, P, pooled, store);
            return depthwise<N, SCAN_DIRECT, 64>(d, x, g, C, P, pooled, store);
#endif
        case SCAN_SPREAD: return depthwise<N, SCAN_SPREAD, 64>(d, x, g, C, P, pooled, store);
        default: return depthwise<N, SCAN_BLOCKED, W>(d, x, g, C, P, pooled, store);
    }
}

template <class Store>
inline void mix(const Depthwise& d, const float* x, const float* g, int C, int P, float* pooled, Store store) {
    if (!d.scan) return depthwise<0, 0, 0>(d, x, g, C, P, pooled, store);
    // the lengths compiled (`scan_length_compiled`): each is a large unrolled kernel
    switch (d.length) {
        case 4: return scan<4>(d, x, g, C, P, pooled, store);
        default: return scan<7>(d, x, g, C, P, pooled, store);
    }
}

// a ConvNeXt block, `b`, on the trunk `x`, (64, C)
inline void convnext_block(const Block& b, Scratch& s, float* x, int C) {
    const int P = b.pool_channels, H = b.expand.cout;
    ExpandInput* expand_in = s.expand_in.data();
    Input1* project_in = s.project_in.data();
    alignas(64) float pooled[2 * MAX_POOLED], bias[MAX_WIDTH];
    const Quantizer quantize(b.expand);
    if (b.dw.scan) {
        scan_gates(b.dw, x, s.patterns, s.parity, C, s.gates.data(), s.gate_x.data(),
                   s.gate_x.data() + (size_t)C * SQUARES);
        NET_STAGE("gates");
    }
    mix(b.dw, x, s.gate_x.data(), C, P, pooled, [&](int sq, int ch, F v) { quantize1(quantize, v, sq, ch, C, expand_in); });
#if NET_SPLIT1
    const ExpandOut sink{Quantizer(b.project), project_in, H, &s.project_rest};
#else
    const ExpandOut sink{Quantizer(b.project), project_in, H};
#endif
    NET_STAGE("depthwise");
    const float* expand_bias = b.expand.bias.data();
    const float* expand_scale = b.expand.scale.data();
    alignas(64) float scaled[MAX_WIDTH];
    if (P) {
        linear(b.pool, pooled, bias);
        if (b.pool_gamma.out) {
            // FiLM, (acc scale + expand_bias) g + bias, folded into the expand's scale and bias once
            // a board: g = 1 + tanh(gamma) = 2 sigmoid(2 gamma). Most of its time is loading
            // pool_gamma's weights, as the pool's is
            alignas(64) float g[MAX_WIDTH];
            linear(b.pool_gamma, pooled, g);
            for (int o = 0; o < H; o += W) Lanes::store(g + o, Lanes::add(Lanes::load(g + o), Lanes::load(g + o)));
            sigmoid(g, H);
            for (int o = 0; o < H; o += W) {
                const F two = Lanes::add(Lanes::load(g + o), Lanes::load(g + o));
                Lanes::store(scaled + o, Lanes::mul(Lanes::load(expand_scale + o), two));
                Lanes::store(bias + o, Lanes::fma(Lanes::load(expand_bias + o), two, Lanes::load(bias + o)));
            }
            expand_scale = scaled;
        } else {
            for (int o = 0; o < H; o += W) Lanes::store(bias + o, Lanes::add(Lanes::load(expand_bias + o), Lanes::load(bias + o)));
        }
        expand_bias = bias;
    }
#if NET_ISA == 3
    // the project's inverse (positive: it commutes with the ReLU) folded in, for `ExpandOut::put8`
    const float* inverse = b.project.inverse.data();
    for (int o = 0; o < H; o++) {
        scaled[o] = expand_scale[o] * inverse[o];
        bias[o] = expand_bias[o] * inverse[o];
    }
    expand_scale = scaled;
    expand_bias = bias;
#endif
    conv1x1(b.expand, expand_in, nullptr, expand_scale, expand_bias, sink);
    NET_STAGE("expand");
    conv1x1(b.project, project_in, &s.project_rest, b.project.scale.data(), b.project.bias.data(), ProjectOut{x, C});
    NET_STAGE("project");
}

// The stem's convolution directly from bitboards `(me, opp)` to `out`, (64, c.cout): each
// square's sums are those of its 3 rows of 3 squares' discs' weights, looked up (`stem_table`): the
// integers the convolution summed directly would give, scaled as the other convolutions' are. Plus
// `square_bias`'s bias for the disc count's parity and, of `orbits` 1 or ORBITS, the square's orbit
// (`Net::stem_bias`), or else c.bias.
inline void stem_bits(const Conv& c, uint64_t me, uint64_t opp, float* out, int* rows = nullptr,
                      const float* square_bias = nullptr, int orbits = 1, int* parity = nullptr) {
    const int odd = __builtin_popcountll(me ^ opp) & 1;
    if (parity) *parity = odd;
    // each square's 3 squares of its row, the one it's centred on: 6 bits as `stem_table` takes them;
    // and rows of none above and below the board
    int patterns[10][8] = {};
    for (int y = 0; y < 8; y++) {
        // the row's discs, from bit 1 (bit 0 and 9 off the board)
        const int mine = (int)((me >> (8 * y)) & 0xff) << 1, theirs = (int)((opp >> (8 * y)) & 0xff) << 1;
        for (int x = 0; x < 8; x++) patterns[y + 1][x] = ((mine >> x) & 7) | ((theirs >> x) & 7) << 3;
    }
    if (rows) std::memcpy(rows, patterns, sizeof(patterns));
    const int C = c.cout;
    const float* scale = c.scale.data();
    const float* biases = square_bias ? square_bias + (size_t)odd * orbits * C : c.bias.data();
    const int16_t* table = c.table.data();
    // a loop of its own for a bias by orbit, so that without one the board's bias stays hoisted
    auto squares = [&](auto by_orbit) {
        for (int sq = 0; sq < SQUARES; sq++) {
            const int y = sq / 8, x = sq % 8;
            const float* bias = by_orbit ? biases + (size_t)ORBIT[sq] * C : biases;
            const int16_t* r[3];
            for (int dy = 0; dy < 3; dy++) r[dy] = table + ((size_t)dy * 64 + patterns[y + dy][x]) * C;
            for (int i = 0; i < C; i += W)
                Lanes::store(out + sq * C + i, Lanes::fma(Lanes::widen(r[0] + i, r[1] + i, r[2] + i),
                                                          Lanes::load(scale + i), Lanes::load(bias + i)));
        }
    };
    if (square_bias && orbits > 1) squares(std::true_type{});
    else squares(std::false_type{});
}

// The stem's convolution of the board, `obs`, (2, 8, 8), its discs 0 or 1, to `out`, (64, c.cout).
inline void stem(const Conv& c, const float* obs, float* out, int* rows = nullptr,
                 const float* square_bias = nullptr, int orbits = 1, int* parity = nullptr) {
    // each side's discs, a bit a square
    uint64_t discs[2] = {0, 0};
    for (int p = 0; p < 2; p++)
        for (int sq = 0; sq < SQUARES; sq += W) discs[p] |= Lanes::bits(obs + p * SQUARES + sq) << sq;
    stem_bits(c, discs[0], discs[1], out, rows, square_bias, orbits, parity);
}

// The value from the value head's outputs `out`: tanh of its one, or from three, the logits of a
// win, a draw and a loss, p_win - p_loss + draw_value * p_draw.
inline float head_value(const Net& n, const float* out) {
    if (n.value_out.out != 3) return std::tanh(out[0]);
    const float top = std::max(out[0], std::max(out[1], out[2]));
    const float win = std::exp(out[0] - top), draw = std::exp(out[1] - top), loss = std::exp(out[2] - top);
    return (win - loss + n.draw_value * draw) / (win + draw + loss);
}

// the heads' float work, from the head convolution's output `h`, (64, 3 * head_channels)
inline void heads(const Net& n, float* h, float* logits, float* value) {
    const int H = n.head_channels, H3 = 3 * H;
    // each part normalized, of its own channels: the pooled part's and the value's pooled as they go
    // (out: a vector of outputs, as `linear` writes them, though it takes 1)
    alignas(64) float pooled[2 * MAX_HEAD], bias[MAX_HEAD], hidden[MAX_WIDTH], out[MAX_HEAD_OUT];
    normalize_pool(n.pool_norm, h + H, H3, H, pooled);
    linear(n.pool_linear, pooled, bias);
    NET_STAGE("head policy pool");
    policy_logits(n.policy_norm, h, H3, H, bias, n.square_w.data(), logits);
    NET_STAGE("head square logits");
    linear(n.pass_linear, pooled, out);
    logits[SQUARES] = out[0];
    normalize_pool(n.value_norm, h + 2 * H, H3, H, pooled);
    linear(n.value_hidden, pooled, hidden);
    relu(hidden, n.value_hidden.out);
    linear(n.value_out, hidden, out);
    *value = head_value(n, out);
    NET_STAGE("head pass and value");
}

// Trunk and heads after `stem` / `stem_bits` has written `s.x`.
inline void forward_trunk(const Net& n, Scratch& s, float* logits, float* value) {
    const int C = n.channels;
    float* x = s.x.data();
    float* y = s.y.data();
    Activation* padded = s.padded.data();
    NET_STAGE("stem");
    // what takes the trunk's output next: the next block's first convolution, or the heads'
    auto next = [&](size_t i) -> const Conv& { return i < n.blocks.size() ? n.blocks[i].conv1 : n.head; };
    if (!n.pre) {
        const Norm& sn = n.stem_norm_parity[s.parity].type != NORM_NONE ? n.stem_norm_parity[s.parity] : n.stem_norm;
        normalize_quantize(sn, x, C, next(0), padded, x);
    }
    NET_STAGE("stem norm");
    for (size_t i = 0; i < n.blocks.size(); i++) {
        const Block& b = n.blocks[i];
        if (b.convnext) {
            convnext_block(b, s, x, C);
            continue;
        }
        // the post layout's x is quantized for conv1 already
        if (n.pre) normalize_quantize(b.norm1, x, C, b.conv1, padded);
        NET_STAGE("norm1 quantize");
        convolve(b.conv1, s, y, C);
        NET_STAGE("conv1");
        if (b.pool_channels) {
            pool_bias_quantize(n.pre ? b.norm2 : b.norm1, b.pool, y, C, C, n.pre, b.conv2, padded);
        } else {
            normalize_quantize(n.pre ? b.norm2 : b.norm1, y, C, b.conv2, padded);
        }
        NET_STAGE("norm2 pool quantize");
        if (n.pre) {
            convolve(b.conv2, s, x, C, true);
            NET_STAGE("conv2");
        } else {
            convolve(b.conv2, s, y, C);
            NET_STAGE("conv2");
            residual_quantize(b.norm2, y, x, C, next(i + 1), padded);
            NET_STAGE("residual quantize");
        }
    }
    if (n.pre) normalize_quantize(n.final_norm, x, C, n.head, padded);
    NET_STAGE("final norm quantize");

    // the heads: the three 1x1 convolutions at once, then in float
    float* h = s.h.data();
    convolve(n.head, s, h, 3 * n.head_channels);
    NET_STAGE("head conv");
    heads(n, h, logits, value);
}

#if NET_ISA == 2
// ============================================================================
// Fast AVX-512 VNNI path for pre-act ConvNeXt + GatedScan (C=64, H=128, L=7, G=8):
// Q15 int16 Horner scan (28 KB L1i-resident, 0 spills), packs_epi32 residual stream
// (calibrated) or dynamic per-board absmax (uncalibrated), fast VNNI gates, dynamic int8
// pool/FiLM, 4x64 packs32+packus16 expand, bit-exact S=2 tile-sparse project, fused heads.
// ============================================================================
namespace fast64 {

constexpr int FLIP_DIR[8] = {5, 6, 7, 3, 4, 0, 1, 2};
constexpr int PACKUS16_C4[16] = {
    0, 1, 8, 9,
    2, 3, 10, 11,
    4, 5, 12, 13,
    6, 7, 14, 15,
};
constexpr int PACKS32_C4[16] = {
    0, 4, 8, 12,
    1, 5, 9, 13,
    2, 6, 10, 14,
    3, 7, 11, 15,
};
constexpr int packs32_i16_orig(int s32) {
    return ((s32 >> 2) & 1) * 16 + (s32 >> 3) * 4 + (s32 & 3);
}
constexpr int p32_orig(int s64) {
    return (s64 / 32) * 32 + packs32_i16_orig(s64 % 32);
}

inline __m512i load_spread_idx(int base, int half32) {
    alignas(64) int16_t a[32];
    for (int s = 0; s < 32; s++) {
        int orig_c = half32 * 32 + packs32_i16_orig(s);
        a[s] = (int16_t)(base + (orig_c >> 3));
    }
    return _mm512_load_si512(a);
}

template <int K>
NET_INLINE void sigmoids_rcp(__m512* z) {
    __m512 n[K], r[K], p[K];
    const __m512 m87 = _mm512_set1_ps(-87.0f), p87 = _mm512_set1_ps(87.0f), m1 = _mm512_set1_ps(-1.0f);
    NET_UNROLL for (int k = 0; k < K; k++)
        z[k] = _mm512_min_ps(_mm512_max_ps(m87, _mm512_mul_ps(m1, z[k])), p87);
    const __m512 log2e = _mm512_set1_ps(1.44269504f);
    NET_UNROLL for (int k = 0; k < K; k++)
        n[k] = _mm512_roundscale_ps(_mm512_mul_ps(z[k], log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m512 c1 = _mm512_set1_ps(-0.69314718f);
    NET_UNROLL for (int k = 0; k < K; k++) r[k] = _mm512_fmadd_ps(n[k], c1, z[k]);
    NET_UNROLL for (int k = 0; k < K; k++) p[k] = _mm512_fmadd_ps(_mm512_set1_ps(1.0f / 24), r[k], _mm512_set1_ps(1.0f / 6));
    NET_UNROLL for (int k = 0; k < K; k++) p[k] = _mm512_fmadd_ps(p[k], r[k], _mm512_set1_ps(0.5f));
    NET_UNROLL for (int k = 0; k < K; k++) p[k] = _mm512_fmadd_ps(p[k], r[k], _mm512_set1_ps(1.0f));
    NET_UNROLL for (int k = 0; k < K; k++) p[k] = _mm512_fmadd_ps(p[k], r[k], _mm512_set1_ps(1.0f));
    const __m512 one = _mm512_set1_ps(1.0f);
    NET_UNROLL for (int k = 0; k < K; k++)
        z[k] = _mm512_rcp14_ps(_mm512_add_ps(one, _mm512_scalef_ps(p[k], n[k])));
}

NET_INLINE void spread_gates_2sq(const __m512 g2sq, int16_t* dst0, int16_t* dst1,
                                 __m512i idx_lo, __m512i idx_hi, __m512i idx_lo2, __m512i idx_hi2) {
    const __m512i q32 = _mm512_cvtps_epi32(_mm512_mul_ps(g2sq, _mm512_set1_ps(32767.0f)));
    const __m512i qz = _mm512_castsi256_si512(_mm512_cvtsepi32_epi16(q32));
    _mm512_store_si512(dst0, _mm512_permutexvar_epi16(idx_lo, qz));
    _mm512_store_si512(dst0 + 32, _mm512_permutexvar_epi16(idx_hi, qz));
    _mm512_store_si512(dst1, _mm512_permutexvar_epi16(idx_lo2, qz));
    _mm512_store_si512(dst1 + 32, _mm512_permutexvar_epi16(idx_hi2, qz));
}

__attribute__((noinline)) inline void stem_bits_i16(const Conv& c, uint64_t me, uint64_t opp,
                                                    const float* stem_bias, int orbits, bool has_stem_bias,
                                                    const float* x_inv, int16_t* x_i16, int* rows, int* parity_out) {
    const int C = 64;
    const int parity = __builtin_popcountll(me ^ opp) & 1;
    if (parity_out) *parity_out = parity;
    for (int sq = 0; sq < 10 * 8; sq++) rows[sq] = 0;
    for (int y = 0; y < 8; y++) {
        uint32_t rm = (uint32_t)((me >> (y * 8)) & 0xff) << 1;
        uint32_t ro = (uint32_t)((opp >> (y * 8)) & 0xff) << 1;
        for (int x = 0; x < 8; x++)
            rows[(y + 1) * 8 + x] = (int)(((rm >> x) & 7) | (((ro >> x) & 7) << 3));
    }
    const int16_t* table = c.table.data();
    const float* base_b = has_stem_bias ? stem_bias + (size_t)parity * orbits * C : c.bias.data();
    const bool by_orbit = has_stem_bias && orbits > 1;
    const __m512 s0 = _mm512_mul_ps(_mm512_loadu_ps(c.scale.data()),      _mm512_load_ps(x_inv));
    const __m512 s1 = _mm512_mul_ps(_mm512_loadu_ps(c.scale.data() + 16), _mm512_load_ps(x_inv + 16));
    const __m512 s2 = _mm512_mul_ps(_mm512_loadu_ps(c.scale.data() + 32), _mm512_load_ps(x_inv + 32));
    const __m512 s3 = _mm512_mul_ps(_mm512_loadu_ps(c.scale.data() + 48), _mm512_load_ps(x_inv + 48));
    const __m512 i0 = _mm512_load_ps(x_inv), i1 = _mm512_load_ps(x_inv + 16);
    const __m512 i2 = _mm512_load_ps(x_inv + 32), i3 = _mm512_load_ps(x_inv + 48);
    for (int sq = 0; sq < 64; sq++) {
        const int y = sq >> 3, x0 = sq & 7;
        const int16_t* r0 = table + (size_t)rows[y * 8 + x0] * C;
        const int16_t* r1 = table + (size_t)(64 + rows[(y + 1) * 8 + x0]) * C;
        const int16_t* r2 = table + (size_t)(128 + rows[(y + 2) * 8 + x0]) * C;
        const float* bb = base_b + (by_orbit ? (size_t)ORBIT[sq] * C : 0);
        int16_t* dst = x_i16 + (size_t)sq * C;
        auto do32 = [&](int off, __m512 sa, __m512 sb, __m512 ia, __m512 ib) {
            const __m512i sum = _mm512_add_epi16(_mm512_add_epi16(_mm512_loadu_si512(r0 + off), _mm512_loadu_si512(r1 + off)),
                                                 _mm512_loadu_si512(r2 + off));
            const __m512 fa = _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_castsi512_si256(sum)));
            const __m512 fb = _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(sum, 1)));
            const __m512i qa = _mm512_cvtps_epi32(_mm512_fmadd_ps(fa, sa, _mm512_mul_ps(_mm512_loadu_ps(bb + off), ia)));
            const __m512i qb = _mm512_cvtps_epi32(_mm512_fmadd_ps(fb, sb, _mm512_mul_ps(_mm512_loadu_ps(bb + off + 16), ib)));
            _mm512_store_si512(dst + off, _mm512_packs_epi32(qa, qb));
        };
        do32(0, s0, s1, i0, i1);
        do32(32, s2, s3, i2, i3);
    }
}

// 512-bit int16 VNNI gates: broadcasts 4 int16 channels via vpbroadcastq into even/odd 32-bit lanes
// so all 8 gates x 4 channels accumulate in one 512-bit vpdpwssd (16 c4 steps instead of 32 c2 steps).
__attribute__((noinline)) inline void gates_i16(const Net::FastScan64Block& b, const int16_t* x_i16, int16_t* g_i16) {
    const __m512 sc = _mm512_load_ps(b.gate_scale_i16);
    const __m512 gb = _mm512_load_ps(b.gate_b2_i16);
    const __m512i idx_lo = load_spread_idx(0, 0), idx_hi = load_spread_idx(0, 1);
    const __m512i idx_lo2 = load_spread_idx(8, 0), idx_hi2 = load_spread_idx(8, 1);
    const __m512i idx_even = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
    const __m512i idx_odd = _mm512_setr_epi32(1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31);
    for (int s0 = 0; s0 < 64; s0 += 16) {
        __m512i acc[16];
        NET_UNROLL for (int k = 0; k < 16; k++) acc[k] = _mm512_setzero_si512();
        const int16_t* row = x_i16 + (size_t)s0 * 64;
        for (int c4 = 0; c4 < 16; c4++) {
            const __m512i wv = _mm512_load_si512(b.gate_w_i16[c4]);
            NET_UNROLL for (int k = 0; k < 16; k++) {
                const __m512i xv = _mm512_set1_epi64((long long)load_u64(row + k * 64 + 4 * c4));
                acc[k] = dpwssd(acc[k], xv, wv);
            }
        }
        __m512 z[8];
        NET_UNROLL for (int k = 0; k < 8; k++) {
            const __m512i e = _mm512_permutex2var_epi32(acc[2 * k], idx_even, acc[2 * k + 1]);
            const __m512i o = _mm512_permutex2var_epi32(acc[2 * k], idx_odd, acc[2 * k + 1]);
            z[k] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_add_epi32(e, o)), sc, gb);
        }
        sigmoids_rcp<8>(z);
        NET_UNROLL for (int k = 0; k < 8; k++)
            spread_gates_2sq(z[k], g_i16 + (size_t)(s0 + 2 * k) * 64, g_i16 + (size_t)(s0 + 2 * k + 1) * 64,
                             idx_lo, idx_hi, idx_lo2, idx_hi2);
    }
}

__attribute__((noinline)) inline void gates_f32(const Net::FastScan64Block& b, const float* x, int16_t* g_i16) {
    const __m512 gb = _mm512_load_ps(b.gate_b2_f32);
    const __m512i idx_lo = load_spread_idx(0, 0), idx_hi = load_spread_idx(0, 1);
    const __m512i idx_lo2 = load_spread_idx(8, 0), idx_hi2 = load_spread_idx(8, 1);
    for (int s0 = 0; s0 < 64; s0 += 16) {
        __m512 z[8];
        for (int k = 0; k < 8; k++) {
            __m512 acc0[8], acc1[8];
            const float* r0 = x + (size_t)(s0 + 2 * k) * 64;
            const float* r1 = x + (size_t)(s0 + 2 * k + 1) * 64;
            NET_UNROLL for (int o = 0; o < 8; o++) acc0[o] = acc1[o] = _mm512_setzero_ps();
            for (int c = 0; c < 64; c += 16) {
                const __m512 x0 = _mm512_load_ps(r0 + c);
                const __m512 x1 = _mm512_load_ps(r1 + c);
                NET_UNROLL for (int o = 0; o < 8; o++) {
                    const __m512 w = _mm512_load_ps(b.gate_w_f32[o] + c);
                    acc0[o] = _mm512_fmadd_ps(x0, w, acc0[o]);
                    acc1[o] = _mm512_fmadd_ps(x1, w, acc1[o]);
                }
            }
            __m512 v[16];
            NET_UNROLL for (int o = 0; o < 8; o++) { v[o] = acc0[o]; v[8 + o] = acc1[o]; }
            z[k] = _mm512_add_ps(Lanes::reduce(v), gb);
        }
        sigmoids_rcp<8>(z);
        NET_UNROLL for (int k = 0; k < 8; k++)
            spread_gates_2sq(z[k], g_i16 + (size_t)(s0 + 2 * k) * 64, g_i16 + (size_t)(s0 + 2 * k + 1) * 64,
                             idx_lo, idx_hi, idx_lo2, idx_hi2);
    }
}

__attribute__((noinline)) inline void disc_gates_i16(const Net::FastScan64Block& b, const int* rows, int parity, int16_t* g_i16) {
    const float* table = b.disc_gates.data();
    const float* constants = table + (size_t)(3 * 64 + parity * b.disc_orbits) * 8;
    const bool by_orbit = b.disc_orbits > 1;
    const __m512i idx_lo = load_spread_idx(0, 0), idx_hi = load_spread_idx(0, 1);
    const __m512i idx_lo2 = load_spread_idx(8, 0), idx_hi2 = load_spread_idx(8, 1);
    auto load_sq = [&](int sq) -> __m256 {
        const int y = sq >> 3, x0 = sq & 7;
        const float* constant = constants + (by_orbit ? (size_t)ORBIT[sq] * 8 : 0);
        const float* r0 = table + (size_t)rows[y * 8 + x0] * 8;
        const float* r1 = table + (size_t)(64 + rows[(y + 1) * 8 + x0]) * 8;
        const float* r2 = table + (size_t)(128 + rows[(y + 2) * 8 + x0]) * 8;
        return _mm256_add_ps(_mm256_add_ps(_mm256_loadu_ps(constant), _mm256_loadu_ps(r0)),
                             _mm256_add_ps(_mm256_loadu_ps(r1), _mm256_loadu_ps(r2)));
    };
    for (int s0 = 0; s0 < 64; s0 += 16) {
        __m512 z[8];
        NET_UNROLL for (int k = 0; k < 8; k++)
            z[k] = _mm512_insertf32x8(_mm512_castps256_ps512(load_sq(s0 + 2 * k)), load_sq(s0 + 2 * k + 1), 1);
        sigmoids_rcp<8>(z);
        NET_UNROLL for (int k = 0; k < 8; k++)
            spread_gates_2sq(z[k], g_i16 + (size_t)(s0 + 2 * k) * 64, g_i16 + (size_t)(s0 + 2 * k + 1) * 64,
                             idx_lo, idx_hi, idx_lo2, idx_hi2);
    }
}

// The sums wrap (vpaddw: on Zen 4 saturating vpaddsw shares FP0/1 with vpmulhrsw, and saturating
// adds cost about 8% of the search's speed there); prepare_fast's SCAN_HEADROOM keeps them inside int16.
template <int Y, int D, bool FLIP>
NET_INLINE void scan_dir_i16(__m512i* acc, const int16_t* x_row, const int16_t* g_row, const int16_t (*w)[32]) {
    constexpr int dy = SCAN_DY[D], dx = SCAN_DX[D];
    constexpr int WD = FLIP ? FLIP_DIR[D] : D;
    constexpr int row_step = FLIP ? -512 : 512;
    __m512i s[8];
    NET_UNROLL for (int k = 7; k >= 1; k--) {
        const __m512i wk = _mm512_load_si512(w[1 + WD * 7 + k - 1]);
        const ptrdiff_t y_off = (ptrdiff_t)(k * dy) * row_step;
        NET_UNROLL for (int i = 0; i < 8; i++) {
            const int L = scan_steps(Y, i, dy, dx, 7);
            if (k <= L) {
                const ptrdiff_t off = y_off + (ptrdiff_t)(i + k * dx) * 64;
                const __m512i wx = _mm512_mulhrs_epi16(wk, _mm512_load_si512(x_row + off));
                if (k == L && k == 1) {
                    acc[i] = _mm512_add_epi16(acc[i], wx);
                } else if (k == L) {
                    s[i] = wx;
                } else if (k > 1) {
                    s[i] = _mm512_add_epi16(_mm512_mulhrs_epi16(s[i], _mm512_load_si512(g_row + off)), wx);
                } else {
                    acc[i] = _mm512_add_epi16(acc[i], _mm512_add_epi16(_mm512_mulhrs_epi16(s[i], _mm512_load_si512(g_row + off)), wx));
                }
            }
        }
    }
    asm volatile("" : "+v"(acc[0]), "+v"(acc[1]), "+v"(acc[2]), "+v"(acc[3]),
                      "+v"(acc[4]), "+v"(acc[5]), "+v"(acc[6]), "+v"(acc[7]) : : "memory");
}

template <int Y, bool FLIP>
__attribute__((noinline)) inline void scan_row_i16(const int16_t* x_row, const int16_t* g_row,
                                                   const int16_t (*w)[32], int16_t* out_row) {
    __m512i acc[8];
    const __m512i w0 = _mm512_load_si512(w[0]);
    NET_UNROLL for (int i = 0; i < 8; i++)
        acc[i] = _mm512_mulhrs_epi16(w0, _mm512_load_si512(x_row + i * 64));
    asm volatile("" : "+v"(acc[0]), "+v"(acc[1]), "+v"(acc[2]), "+v"(acc[3]),
                      "+v"(acc[4]), "+v"(acc[5]), "+v"(acc[6]), "+v"(acc[7]) : : "memory");
    scan_dir_i16<Y, 0, FLIP>(acc, x_row, g_row, w);
    scan_dir_i16<Y, 1, FLIP>(acc, x_row, g_row, w);
    scan_dir_i16<Y, 2, FLIP>(acc, x_row, g_row, w);
    scan_dir_i16<Y, 3, FLIP>(acc, x_row, g_row, w);
    scan_dir_i16<Y, 4, FLIP>(acc, x_row, g_row, w);
    scan_dir_i16<Y, 5, FLIP>(acc, x_row, g_row, w);
    scan_dir_i16<Y, 6, FLIP>(acc, x_row, g_row, w);
    scan_dir_i16<Y, 7, FLIP>(acc, x_row, g_row, w);
    NET_UNROLL for (int i = 0; i < 8; i++) _mm512_store_si512(out_row + i * 32, acc[i]);
}

NET_INLINE void run_scan_rows(const Net::FastScan64Block& b, const int16_t* x_i16, const int16_t* g_i16,
                              int16_t* y0, int16_t* y1) {
    {
        const int16_t (*w)[32] = b.scan_w_i16[0];
        scan_row_i16<0, false>(x_i16 + 0 * 512, g_i16 + 0 * 512, w, y0 + 0 * 256);
        scan_row_i16<1, false>(x_i16 + 1 * 512, g_i16 + 1 * 512, w, y0 + 1 * 256);
        scan_row_i16<2, false>(x_i16 + 2 * 512, g_i16 + 2 * 512, w, y0 + 2 * 256);
        scan_row_i16<3, false>(x_i16 + 3 * 512, g_i16 + 3 * 512, w, y0 + 3 * 256);
        scan_row_i16<3, true> (x_i16 + 4 * 512, g_i16 + 4 * 512, w, y0 + 4 * 256);
        scan_row_i16<2, true> (x_i16 + 5 * 512, g_i16 + 5 * 512, w, y0 + 5 * 256);
        scan_row_i16<1, true> (x_i16 + 6 * 512, g_i16 + 6 * 512, w, y0 + 6 * 256);
        scan_row_i16<0, true> (x_i16 + 7 * 512, g_i16 + 7 * 512, w, y0 + 7 * 256);
    }
    {
        const int16_t* xc = x_i16 + 32;
        const int16_t* gc = g_i16 + 32;
        const int16_t (*w)[32] = b.scan_w_i16[1];
        scan_row_i16<0, false>(xc + 0 * 512, gc + 0 * 512, w, y1 + 0 * 256);
        scan_row_i16<1, false>(xc + 1 * 512, gc + 1 * 512, w, y1 + 1 * 256);
        scan_row_i16<2, false>(xc + 2 * 512, gc + 2 * 512, w, y1 + 2 * 256);
        scan_row_i16<3, false>(xc + 3 * 512, gc + 3 * 512, w, y1 + 3 * 256);
        scan_row_i16<3, true> (xc + 4 * 512, gc + 4 * 512, w, y1 + 4 * 256);
        scan_row_i16<2, true> (xc + 5 * 512, gc + 5 * 512, w, y1 + 5 * 256);
        scan_row_i16<1, true> (xc + 6 * 512, gc + 6 * 512, w, y1 + 6 * 256);
        scan_row_i16<0, true> (xc + 7 * 512, gc + 7 * 512, w, y1 + 7 * 256);
    }
}

__attribute__((noinline)) inline void scan_i16_cal(const Net::FastScan64Block& b, const int16_t* x_i16, const int16_t* g_i16,
                                                   uint8_t* expand_in, float* pooled) {
    alignas(64) int16_t y0[64 * 32], y1[64 * 32];
    run_scan_rows(b, x_i16, g_i16, y0, y1);
    const __m512i m0 = _mm512_load_si512(b.scan_exp_m16[0]), b0 = _mm512_load_si512(b.scan_exp_b16[0]), s0 = _mm512_load_si512(b.scan_exp_sh[0]);
    const __m512i m1 = _mm512_load_si512(b.scan_exp_m16[1]), b1 = _mm512_load_si512(b.scan_exp_b16[1]), s1 = _mm512_load_si512(b.scan_exp_sh[1]);
    if (b.has_pool) {
        __m512i psum_lo = _mm512_setzero_si512(), psum_hi = _mm512_setzero_si512();
        __m512i pmax = _mm512_set1_epi16(-32768);
        for (int sq = 0; sq < 64; sq++) {
            const __m512i v0 = _mm512_load_si512(y0 + sq * 32);
            const __m512i v1 = _mm512_load_si512(y1 + sq * 32);
            pmax = _mm512_max_epi16(pmax, v1);
            psum_lo = _mm512_add_epi32(psum_lo, _mm512_cvtepi16_epi32(_mm512_castsi512_si256(v1)));
            psum_hi = _mm512_add_epi32(psum_hi, _mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(v1, 1)));
            const __m512i q0 = _mm512_srav_epi16(_mm512_adds_epi16(_mm512_mulhrs_epi16(v0, m0), b0), s0);
            const __m512i q1 = _mm512_srav_epi16(_mm512_adds_epi16(_mm512_mulhrs_epi16(v1, m1), b1), s1);
            _mm512_store_si512(expand_in + sq * 64, _mm512_packus_epi16(q0, q1));
        }
        alignas(64) int32_t s_lo[16], s_hi[16], ps16[16], pm16[16];
        alignas(64) int16_t mx[32];
        _mm512_store_si512(s_lo, psum_lo); _mm512_store_si512(s_hi, psum_hi); _mm512_store_si512(mx, pmax);
        for (int k = 0; k < 4; k++) {
            ps16[0 + k]  = s_lo[4 + k];  pm16[0 + k]  = mx[4 + k];
            ps16[4 + k]  = s_lo[12 + k]; pm16[4 + k]  = mx[12 + k];
            ps16[8 + k]  = s_hi[4 + k];  pm16[8 + k]  = mx[20 + k];
            ps16[12 + k] = s_hi[12 + k]; pm16[12 + k] = mx[28 + k];
        }
        const __m512 pb = _mm512_load_ps(b.scan_pool_b);
        _mm512_store_ps(pooled,      _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_load_si512(ps16)), _mm512_load_ps(b.scan_pool_mean_s), pb));
        _mm512_store_ps(pooled + 16, _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_load_si512(pm16)), _mm512_load_ps(b.scan_pool_max_s), pb));
    } else {
        for (int sq = 0; sq < 64; sq++) {
            const __m512i v0 = _mm512_load_si512(y0 + sq * 32);
            const __m512i v1 = _mm512_load_si512(y1 + sq * 32);
            const __m512i q0 = _mm512_srav_epi16(_mm512_adds_epi16(_mm512_mulhrs_epi16(v0, m0), b0), s0);
            const __m512i q1 = _mm512_srav_epi16(_mm512_adds_epi16(_mm512_mulhrs_epi16(v1, m1), b1), s1);
            _mm512_store_si512(expand_in + sq * 64, _mm512_packus_epi16(q0, q1));
        }
    }
}

// Dynamic per-board absmax quantization of float32 x -> packs32_i16 x_i16 (for uncalibrated .npz / profile_native!)
__attribute__((noinline)) inline void quantize_x_dynamic(const float* x, int16_t* x_i16, float* x_scale_p, float* x_scale_pool) {
    const __m512 abs_mask = _mm512_castsi512_ps(_mm512_set1_epi32(0x7fffffff));
    __m512 mx0 = _mm512_set1_ps(1e-6f), mx1 = mx0, mx2 = mx0, mx3 = mx0;
    for (int sq = 0; sq < 64; sq++) {
        const float* r = x + (size_t)sq * 64;
        mx0 = _mm512_max_ps(mx0, _mm512_and_ps(_mm512_load_ps(r), abs_mask));
        mx1 = _mm512_max_ps(mx1, _mm512_and_ps(_mm512_load_ps(r + 16), abs_mask));
        mx2 = _mm512_max_ps(mx2, _mm512_and_ps(_mm512_load_ps(r + 32), abs_mask));
        mx3 = _mm512_max_ps(mx3, _mm512_and_ps(_mm512_load_ps(r + 48), abs_mask));
    }
    const __m512 c32767 = _mm512_set1_ps(32767.0f), inv32767 = _mm512_set1_ps(1.0f / 32767.0f);
    const __m512 i0 = _mm512_div_ps(c32767, mx0), i1 = _mm512_div_ps(c32767, mx1);
    const __m512 i2 = _mm512_div_ps(c32767, mx2), i3 = _mm512_div_ps(c32767, mx3);
    alignas(64) float sc_orig[64];
    _mm512_store_ps(sc_orig,      _mm512_mul_ps(mx0, inv32767));
    _mm512_store_ps(sc_orig + 16, _mm512_mul_ps(mx1, inv32767));
    _mm512_store_ps(sc_orig + 32, _mm512_mul_ps(mx2, inv32767));
    _mm512_store_ps(sc_orig + 48, _mm512_mul_ps(mx3, inv32767));
    for (int s = 0; s < 64; s++) x_scale_p[s] = sc_orig[p32_orig(s)];
    for (int k = 0; k < 16; k++) x_scale_pool[k] = sc_orig[48 + k];
    for (int sq = 0; sq < 64; sq++) {
        const float* r = x + (size_t)sq * 64;
        int16_t* dst = x_i16 + (size_t)sq * 64;
        const __m512i q0 = _mm512_cvtps_epi32(_mm512_mul_ps(_mm512_load_ps(r), i0));
        const __m512i q1 = _mm512_cvtps_epi32(_mm512_mul_ps(_mm512_load_ps(r + 16), i1));
        const __m512i q2 = _mm512_cvtps_epi32(_mm512_mul_ps(_mm512_load_ps(r + 32), i2));
        const __m512i q3 = _mm512_cvtps_epi32(_mm512_mul_ps(_mm512_load_ps(r + 48), i3));
        _mm512_store_si512(dst,      _mm512_packs_epi32(q0, q1));
        _mm512_store_si512(dst + 32, _mm512_packs_epi32(q2, q3));
    }
}

__attribute__((noinline)) inline void scan_i16_dyn(const Net::FastScan64Block& b, const int16_t* x_i16, const int16_t* g_i16,
                                                   const float* x_scale_p, const float* x_scale_pool,
                                                   uint8_t* expand_in, float* pooled) {
    alignas(64) int16_t y0[64 * 32], y1[64 * 32];
    run_scan_rows(b, x_i16, g_i16, y0, y1);
    const __m512 vzp = _mm512_set1_ps((float)b.exp_zero_point);
    const __m512 m0 = _mm512_mul_ps(_mm512_mul_ps(_mm512_load_ps(x_scale_p),      _mm512_load_ps(b.scan_w_scale_p)),      _mm512_load_ps(b.exp_inv_p));
    const __m512 m1 = _mm512_mul_ps(_mm512_mul_ps(_mm512_load_ps(x_scale_p + 16), _mm512_load_ps(b.scan_w_scale_p + 16)), _mm512_load_ps(b.exp_inv_p + 16));
    const __m512 m2 = _mm512_mul_ps(_mm512_mul_ps(_mm512_load_ps(x_scale_p + 32), _mm512_load_ps(b.scan_w_scale_p + 32)), _mm512_load_ps(b.exp_inv_p + 32));
    const __m512 m3 = _mm512_mul_ps(_mm512_mul_ps(_mm512_load_ps(x_scale_p + 48), _mm512_load_ps(b.scan_w_scale_p + 48)), _mm512_load_ps(b.exp_inv_p + 48));
    const __m512 b0 = _mm512_fmadd_ps(_mm512_load_ps(b.scan_bias_p),      _mm512_load_ps(b.exp_inv_p),      vzp);
    const __m512 b1 = _mm512_fmadd_ps(_mm512_load_ps(b.scan_bias_p + 16), _mm512_load_ps(b.exp_inv_p + 16), vzp);
    const __m512 b2 = _mm512_fmadd_ps(_mm512_load_ps(b.scan_bias_p + 32), _mm512_load_ps(b.exp_inv_p + 32), vzp);
    const __m512 b3 = _mm512_fmadd_ps(_mm512_load_ps(b.scan_bias_p + 48), _mm512_load_ps(b.exp_inv_p + 48), vzp);
    __m512i psum_lo = _mm512_setzero_si512(), psum_hi = _mm512_setzero_si512();
    __m512i pmax = _mm512_set1_epi16(-32768);
    for (int sq = 0; sq < 64; sq++) {
        const __m512i v0 = _mm512_load_si512(y0 + sq * 32);
        const __m512i v1 = _mm512_load_si512(y1 + sq * 32);
        const __m512i i0 = _mm512_cvtepi16_epi32(_mm512_castsi512_si256(v0));
        const __m512i i1 = _mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(v0, 1));
        const __m512i i2 = _mm512_cvtepi16_epi32(_mm512_castsi512_si256(v1));
        const __m512i i3 = _mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(v1, 1));
        if (b.has_pool) {
            pmax = _mm512_max_epi16(pmax, v1);
            psum_lo = _mm512_add_epi32(psum_lo, i2);
            psum_hi = _mm512_add_epi32(psum_hi, i3);
        }
        const __m512i q0 = _mm512_cvtps_epi32(_mm512_fmadd_ps(_mm512_cvtepi32_ps(i0), m0, b0));
        const __m512i q1 = _mm512_cvtps_epi32(_mm512_fmadd_ps(_mm512_cvtepi32_ps(i1), m1, b1));
        const __m512i q2 = _mm512_cvtps_epi32(_mm512_fmadd_ps(_mm512_cvtepi32_ps(i2), m2, b2));
        const __m512i q3 = _mm512_cvtps_epi32(_mm512_fmadd_ps(_mm512_cvtepi32_ps(i3), m3, b3));
        _mm512_store_si512(expand_in + sq * 64, _mm512_packus_epi16(_mm512_packs_epi32(q0, q1), _mm512_packs_epi32(q2, q3)));
    }
    if (b.has_pool) {
        alignas(64) int32_t s_lo[16], s_hi[16], ps16[16], pm16[16];
        alignas(64) int16_t mx[32];
        _mm512_store_si512(s_lo, psum_lo); _mm512_store_si512(s_hi, psum_hi); _mm512_store_si512(mx, pmax);
        for (int k = 0; k < 4; k++) {
            ps16[0 + k]  = s_lo[4 + k];  pm16[0 + k]  = mx[4 + k];
            ps16[4 + k]  = s_lo[12 + k]; pm16[4 + k]  = mx[12 + k];
            ps16[8 + k]  = s_hi[4 + k];  pm16[8 + k]  = mx[20 + k];
            ps16[12 + k] = s_hi[12 + k]; pm16[12 + k] = mx[28 + k];
        }
        const __m512 stot = _mm512_mul_ps(_mm512_load_ps(x_scale_pool), _mm512_load_ps(b.scan_pool_w_scale));
        const __m512 pb = _mm512_load_ps(b.scan_pool_b);
        _mm512_store_ps(pooled,      _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_load_si512(ps16)), _mm512_mul_ps(stot, _mm512_set1_ps(1.0f / 64.0f)), pb));
        _mm512_store_ps(pooled + 16, _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_load_si512(pm16)), stot, pb));
    }
}

__attribute__((noinline)) inline void pool_film_i8(const Net::FastScan64Block& b, const float* pooled,
                                                   float* expand_scale, float* expand_bias) {
    const __m512 p0 = _mm512_load_ps(pooled), p1 = _mm512_load_ps(pooled + 16);
    const float lo = std::min(_mm512_reduce_min_ps(_mm512_min_ps(p0, p1)), 0.0f);
    const float hi = std::max(_mm512_reduce_max_ps(_mm512_max_ps(p0, p1)), 0.0f);
    const float in_scale = std::max(hi - lo, 1e-6f) / 255.0f;
    const float inv_s = 1.0f / in_scale;
    const int zp = (int)std::lrint(-lo * inv_s);
    const __m512 vinv = _mm512_set1_ps(inv_s);
    const __m512i vzp = _mm512_set1_epi32(zp), z0 = _mm512_setzero_si512();
    alignas(64) uint8_t qin[32];
    _mm_storeu_si128((__m128i*)qin, _mm512_cvtusepi32_epi8(_mm512_max_epi32(_mm512_add_epi32(_mm512_cvtps_epi32(_mm512_mul_ps(p0, vinv)), vzp), z0)));
    _mm_storeu_si128((__m128i*)(qin + 16), _mm512_cvtusepi32_epi8(_mm512_max_epi32(_mm512_add_epi32(_mm512_cvtps_epi32(_mm512_mul_ps(p1, vinv)), vzp), z0)));
    const __m512 vs = _mm512_set1_ps(in_scale);
    if (b.has_film) {
        __m512i acc[16];
        NET_UNROLL for (int r = 0; r < 16; r++) acc[r] = _mm512_setzero_si512();
        for (int c4 = 0; c4 < 8; c4++) {
            const __m512i a = _mm512_set1_epi32(load_u32(qin + 4 * c4));
            const int8_t* wc = b.pf_q + c4 * 16 * 64;
            NET_UNROLL for (int r = 0; r < 16; r++)
                acc[r] = dpbusd(acc[r], a, _mm512_load_si512(wc + r * 64));
        }
        __m512 pb[8], fg[8];
        NET_UNROLL for (int r = 0; r < 8; r++) {
            const __m512i d0 = _mm512_sub_epi32(acc[r], _mm512_mullo_epi32(vzp, _mm512_load_si512(b.pf_wsum + r * 16)));
            pb[r] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(d0), _mm512_mul_ps(vs, _mm512_load_ps(b.pf_wscale + r * 16)), _mm512_load_ps(b.pf_b + r * 16));
            const __m512i d1 = _mm512_sub_epi32(acc[8 + r], _mm512_mullo_epi32(vzp, _mm512_load_si512(b.pf_wsum + (8 + r) * 16)));
            fg[r] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(d1), _mm512_mul_ps(vs, _mm512_load_ps(b.pf_wscale + (8 + r) * 16)), _mm512_load_ps(b.pf_b + (8 + r) * 16));
        }
        sigmoids_rcp<8>(fg);
        NET_UNROLL for (int r = 0; r < 8; r++) {
            const __m512 two = _mm512_add_ps(fg[r], fg[r]);
            const __m512 pinv = _mm512_load_ps(b.proj_inv_p + r * 16);
            const __m512 es = _mm512_mul_ps(_mm512_load_ps(b.exp_scale_p + r * 16), two);
            const __m512 eb = _mm512_fmadd_ps(_mm512_load_ps(b.exp_bias_p + r * 16), two, pb[r]);
            _mm512_store_ps(expand_scale + r * 16, _mm512_mul_ps(es, pinv));
            _mm512_store_ps(expand_bias + r * 16, _mm512_mul_ps(eb, pinv));
        }
    } else {
        __m512i acc[8];
        NET_UNROLL for (int r = 0; r < 8; r++) acc[r] = _mm512_setzero_si512();
        for (int c4 = 0; c4 < 8; c4++) {
            const __m512i a = _mm512_set1_epi32(load_u32(qin + 4 * c4));
            const int8_t* wc = b.pf_q + c4 * 16 * 64;
            NET_UNROLL for (int r = 0; r < 8; r++)
                acc[r] = dpbusd(acc[r], a, _mm512_load_si512(wc + r * 64));
        }
        NET_UNROLL for (int r = 0; r < 8; r++) {
            const __m512i d0 = _mm512_sub_epi32(acc[r], _mm512_mullo_epi32(vzp, _mm512_load_si512(b.pf_wsum + r * 16)));
            const __m512 pb = _mm512_fmadd_ps(_mm512_cvtepi32_ps(d0), _mm512_mul_ps(vs, _mm512_load_ps(b.pf_wscale + r * 16)), _mm512_load_ps(b.pf_b + r * 16));
            const __m512 pinv = _mm512_load_ps(b.proj_inv_p + r * 16);
            _mm512_store_ps(expand_scale + r * 16, _mm512_load_ps(b.exp_scale_nofilm + r * 16));
            _mm512_store_ps(expand_bias + r * 16, _mm512_mul_ps(_mm512_add_ps(_mm512_load_ps(b.exp_bias_p + r * 16), pb), pinv));
        }
    }
}

__attribute__((noinline)) inline void expand_4x64_pack(const int8_t* w_all, const uint8_t* in,
                                                       const float* scale, const float* bias, uint8_t* project_in) {
    for (int half = 0; half < 2; half++) {
        const int o = half * 64;
        const int8_t* w = w_all + half * 16 * 256;
        const __m512 m0 = _mm512_load_ps(scale + o),      b0 = _mm512_load_ps(bias + o);
        const __m512 m1 = _mm512_load_ps(scale + o + 16), b1 = _mm512_load_ps(bias + o + 16);
        const __m512 m2 = _mm512_load_ps(scale + o + 32), b2 = _mm512_load_ps(bias + o + 32);
        const __m512 m3 = _mm512_load_ps(scale + o + 48), b3 = _mm512_load_ps(bias + o + 48);
        for (int s0 = 0; s0 < 64; s0 += 4) {
            __m512i a[4][4];
            NET_UNROLL for (int i = 0; i < 4; i++)
                NET_UNROLL for (int r = 0; r < 4; r++) a[i][r] = _mm512_setzero_si512();
            const uint8_t* row = in + (size_t)s0 * 64;
            for (int c4 = 0; c4 < 16; c4++) {
                const int8_t* wc = w + c4 * 256;
                const __m512i w0 = _mm512_load_si512(wc), w1 = _mm512_load_si512(wc + 64);
                const __m512i w2 = _mm512_load_si512(wc + 128), w3 = _mm512_load_si512(wc + 192);
                const __m512i x0 = _mm512_set1_epi32(load_u32(row + 0 * 64 + 4 * c4));
                const __m512i x1 = _mm512_set1_epi32(load_u32(row + 1 * 64 + 4 * c4));
                const __m512i x2 = _mm512_set1_epi32(load_u32(row + 2 * 64 + 4 * c4));
                const __m512i x3 = _mm512_set1_epi32(load_u32(row + 3 * 64 + 4 * c4));
                a[0][0] = dpbusd(a[0][0], x0, w0); a[1][0] = dpbusd(a[1][0], x1, w0); a[2][0] = dpbusd(a[2][0], x2, w0); a[3][0] = dpbusd(a[3][0], x3, w0);
                a[0][1] = dpbusd(a[0][1], x0, w1); a[1][1] = dpbusd(a[1][1], x1, w1); a[2][1] = dpbusd(a[2][1], x2, w1); a[3][1] = dpbusd(a[3][1], x3, w1);
                a[0][2] = dpbusd(a[0][2], x0, w2); a[1][2] = dpbusd(a[1][2], x1, w2); a[2][2] = dpbusd(a[2][2], x2, w2); a[3][2] = dpbusd(a[3][2], x3, w2);
                a[0][3] = dpbusd(a[0][3], x0, w3); a[1][3] = dpbusd(a[1][3], x1, w3); a[2][3] = dpbusd(a[2][3], x2, w3); a[3][3] = dpbusd(a[3][3], x3, w3);
            }
            NET_UNROLL for (int i = 0; i < 4; i++) {
                const __m512i q0 = _mm512_cvtps_epi32(_mm512_fmadd_ps(_mm512_cvtepi32_ps(a[i][0]), m0, b0));
                const __m512i q1 = _mm512_cvtps_epi32(_mm512_fmadd_ps(_mm512_cvtepi32_ps(a[i][1]), m1, b1));
                const __m512i q2 = _mm512_cvtps_epi32(_mm512_fmadd_ps(_mm512_cvtepi32_ps(a[i][2]), m2, b2));
                const __m512i q3 = _mm512_cvtps_epi32(_mm512_fmadd_ps(_mm512_cvtepi32_ps(a[i][3]), m3, b3));
                _mm512_store_si512(project_in + (size_t)(s0 + i) * 128 + o,
                                   _mm512_packus_epi16(_mm512_packs_epi32(q0, q1), _mm512_packs_epi32(q2, q3)));
            }
        }
    }
}

// Bit-exact hybrid sparse project: S=4 dense on the 6 hottest c4 groups (c4 = 26..31) for 2x weight
// reuse and zero branches, plus S=2 tile-sparse on the 26 colder c4 groups (c4 = 0..25).
__attribute__((noinline)) inline void project_hyb_i16(const Net::FastScan64Block& b, const uint8_t* project_in,
                                                      int16_t* x_i16) {
    constexpr int K_DENSE = 6;
    constexpr uint32_t COLD_MASK = (1u << (32 - K_DENSE)) - 1u;
    const int8_t* pw = b.proj_tile_q;
    const __m512 m0 = _mm512_load_ps(b.proj_to_i16_m), m1 = _mm512_load_ps(b.proj_to_i16_m + 16);
    const __m512 m2 = _mm512_load_ps(b.proj_to_i16_m + 32), m3 = _mm512_load_ps(b.proj_to_i16_m + 48);
    const __m512 b0 = _mm512_load_ps(b.proj_to_i16_b), b1 = _mm512_load_ps(b.proj_to_i16_b + 16);
    const __m512 b2 = _mm512_load_ps(b.proj_to_i16_b + 32), b3 = _mm512_load_ps(b.proj_to_i16_b + 48);
    const __m512i rs0 = _mm512_load_si512(b.x_rescale_p);
    const __m512i rs1 = _mm512_load_si512(b.x_rescale_p + 32);
    for (int s0 = 0; s0 < 64; s0 += 4) {
        const uint8_t* r0 = project_in + (size_t)(s0 + 0) * 128;
        const uint8_t* r1 = project_in + (size_t)(s0 + 1) * 128;
        const uint8_t* r2 = project_in + (size_t)(s0 + 2) * 128;
        const uint8_t* r3 = project_in + (size_t)(s0 + 3) * 128;
        __m512i a[4][4];
        NET_UNROLL for (int i = 0; i < 4; i++)
            NET_UNROLL for (int r = 0; r < 4; r++) a[i][r] = _mm512_setzero_si512();
        for (int c4 = 32 - K_DENSE; c4 < 32; c4++) {
            const int8_t* w = pw + (size_t)c4 * 256;
            const __m512i w0 = _mm512_load_si512(w), w1 = _mm512_load_si512(w + 64);
            const __m512i w2 = _mm512_load_si512(w + 128), w3 = _mm512_load_si512(w + 192);
            const __m512i x0 = _mm512_set1_epi32(load_u32(r0 + 4 * c4));
            const __m512i x1 = _mm512_set1_epi32(load_u32(r1 + 4 * c4));
            const __m512i x2 = _mm512_set1_epi32(load_u32(r2 + 4 * c4));
            const __m512i x3 = _mm512_set1_epi32(load_u32(r3 + 4 * c4));
            a[0][0] = dpbusd(a[0][0], x0, w0); a[1][0] = dpbusd(a[1][0], x1, w0); a[2][0] = dpbusd(a[2][0], x2, w0); a[3][0] = dpbusd(a[3][0], x3, w0);
            a[0][1] = dpbusd(a[0][1], x0, w1); a[1][1] = dpbusd(a[1][1], x1, w1); a[2][1] = dpbusd(a[2][1], x2, w1); a[3][1] = dpbusd(a[3][1], x3, w1);
            a[0][2] = dpbusd(a[0][2], x0, w2); a[1][2] = dpbusd(a[1][2], x1, w2); a[2][2] = dpbusd(a[2][2], x2, w2); a[3][2] = dpbusd(a[3][2], x3, w2);
            a[0][3] = dpbusd(a[0][3], x0, w3); a[1][3] = dpbusd(a[1][3], x1, w3); a[2][3] = dpbusd(a[2][3], x2, w3); a[3][3] = dpbusd(a[3][3], x3, w3);
        }
        auto sparse_pair = [&](const uint8_t* ra, const uint8_t* rb, __m512i* pa, __m512i* pb) {
            const __m512i or0 = _mm512_or_si512(_mm512_load_si512(ra), _mm512_load_si512(rb));
            const __m512i or1 = _mm512_or_si512(_mm512_load_si512(ra + 64), _mm512_load_si512(rb + 64));
            uint32_t mask = ((uint32_t)_mm512_test_epi32_mask(or0, or0) | ((uint32_t)_mm512_test_epi32_mask(or1, or1) << 16)) & COLD_MASK;
            while (mask) {
                const int c4 = __builtin_ctz(mask);
                mask &= mask - 1;
                const int8_t* w = pw + (size_t)c4 * 256;
                const __m512i w0 = _mm512_load_si512(w), w1 = _mm512_load_si512(w + 64);
                const __m512i w2 = _mm512_load_si512(w + 128), w3 = _mm512_load_si512(w + 192);
                const __m512i x0 = _mm512_set1_epi32(load_u32(ra + 4 * c4));
                const __m512i x1 = _mm512_set1_epi32(load_u32(rb + 4 * c4));
                pa[0] = dpbusd(pa[0], x0, w0); pb[0] = dpbusd(pb[0], x1, w0);
                pa[1] = dpbusd(pa[1], x0, w1); pb[1] = dpbusd(pb[1], x1, w1);
                pa[2] = dpbusd(pa[2], x0, w2); pb[2] = dpbusd(pb[2], x1, w2);
                pa[3] = dpbusd(pa[3], x0, w3); pb[3] = dpbusd(pb[3], x1, w3);
            }
        };
        sparse_pair(r0, r1, a[0], a[1]);
        sparse_pair(r2, r3, a[2], a[3]);
        NET_UNROLL for (int i = 0; i < 4; i++) {
            int16_t* d16 = x_i16 + (size_t)(s0 + i) * 64;
            const __m512i p01 = _mm512_packs_epi32(_mm512_cvtps_epi32(_mm512_fmadd_ps(_mm512_cvtepi32_ps(a[i][0]), m0, b0)),
                                                   _mm512_cvtps_epi32(_mm512_fmadd_ps(_mm512_cvtepi32_ps(a[i][1]), m1, b1)));
            _mm512_store_si512(d16, _mm512_adds_epi16(_mm512_mulhrs_epi16(_mm512_load_si512(d16), rs0), p01));
            const __m512i p23 = _mm512_packs_epi32(_mm512_cvtps_epi32(_mm512_fmadd_ps(_mm512_cvtepi32_ps(a[i][2]), m2, b2)),
                                                   _mm512_cvtps_epi32(_mm512_fmadd_ps(_mm512_cvtepi32_ps(a[i][3]), m3, b3)));
            _mm512_store_si512(d16 + 32, _mm512_adds_epi16(_mm512_mulhrs_epi16(_mm512_load_si512(d16 + 32), rs1), p23));
        }
    }
}

__attribute__((noinline)) inline void project_s2_f32(const Net::FastScan64Block& b, const uint8_t* project_in, float* x) {
    const int8_t* pw = b.proj_tile_q;
    const __m512 m0 = _mm512_load_ps(b.proj_scale), m1 = _mm512_load_ps(b.proj_scale + 16);
    const __m512 m2 = _mm512_load_ps(b.proj_scale + 32), m3 = _mm512_load_ps(b.proj_scale + 48);
    const __m512 b0 = _mm512_load_ps(b.proj_bias), b1 = _mm512_load_ps(b.proj_bias + 16);
    const __m512 b2 = _mm512_load_ps(b.proj_bias + 32), b3 = _mm512_load_ps(b.proj_bias + 48);
    for (int s0 = 0; s0 < 64; s0 += 2) {
        const uint8_t* r0 = project_in + (size_t)s0 * 128;
        const uint8_t* r1 = project_in + (size_t)(s0 + 1) * 128;
        const __m512i or0 = _mm512_or_si512(_mm512_load_si512(r0), _mm512_load_si512(r1));
        const __m512i or1 = _mm512_or_si512(_mm512_load_si512(r0 + 64), _mm512_load_si512(r1 + 64));
        uint32_t mask = (uint32_t)_mm512_test_epi32_mask(or0, or0) | ((uint32_t)_mm512_test_epi32_mask(or1, or1) << 16);
        __m512i a0 = _mm512_setzero_si512(), a1 = a0, a2 = a0, a3 = a0;
        __m512i c0 = a0, c1 = a0, c2 = a0, c3 = a0;
        while (mask) {
            const int c4 = __builtin_ctz(mask);
            mask &= mask - 1;
            const int8_t* w = pw + (size_t)c4 * 256;
            const __m512i w0 = _mm512_load_si512(w), w1 = _mm512_load_si512(w + 64);
            const __m512i w2 = _mm512_load_si512(w + 128), w3 = _mm512_load_si512(w + 192);
            const __m512i x0 = _mm512_set1_epi32(load_u32(r0 + 4 * c4));
            const __m512i x1 = _mm512_set1_epi32(load_u32(r1 + 4 * c4));
            a0 = dpbusd(a0, x0, w0); c0 = dpbusd(c0, x1, w0);
            a1 = dpbusd(a1, x0, w1); c1 = dpbusd(c1, x1, w1);
            a2 = dpbusd(a2, x0, w2); c2 = dpbusd(c2, x1, w2);
            a3 = dpbusd(a3, x0, w3); c3 = dpbusd(c3, x1, w3);
        }
        auto ep = [&](int sq, __m512i u0, __m512i u1, __m512i u2, __m512i u3) {
            float* xs = x + (size_t)sq * 64;
            _mm512_store_ps(xs,      _mm512_add_ps(_mm512_load_ps(xs),      _mm512_fmadd_ps(_mm512_cvtepi32_ps(u0), m0, b0)));
            _mm512_store_ps(xs + 16, _mm512_add_ps(_mm512_load_ps(xs + 16), _mm512_fmadd_ps(_mm512_cvtepi32_ps(u1), m1, b1)));
            _mm512_store_ps(xs + 32, _mm512_add_ps(_mm512_load_ps(xs + 32), _mm512_fmadd_ps(_mm512_cvtepi32_ps(u2), m2, b2)));
            _mm512_store_ps(xs + 48, _mm512_add_ps(_mm512_load_ps(xs + 48), _mm512_fmadd_ps(_mm512_cvtepi32_ps(u3), m3, b3)));
        };
        ep(s0, a0, a1, a2, a3);
        ep(s0 + 1, c0, c1, c2, c3);
    }
}

__attribute__((noinline)) inline void head_1x1(const Conv& c, const int8_t* packed, const uint8_t* in, float* h) {
    for (int g = 0; g < 2; g++) {
        const int o = 48 * g;
        const int8_t* w = packed + (size_t)g * 64 * 48;
        const __m512 m0 = _mm512_loadu_ps(c.scale.data() + o), b0 = _mm512_loadu_ps(c.bias.data() + o);
        const __m512 m1 = _mm512_loadu_ps(c.scale.data() + o + 16), b1 = _mm512_loadu_ps(c.bias.data() + o + 16);
        const __m512 m2 = _mm512_loadu_ps(c.scale.data() + o + 32), b2 = _mm512_loadu_ps(c.bias.data() + o + 32);
        for (int s0 = 0; s0 < 64; s0 += 8) {
            __m512i a[8][3];
            NET_UNROLL for (int i = 0; i < 8; i++) a[i][0] = a[i][1] = a[i][2] = _mm512_setzero_si512();
            const uint8_t* row = in + (size_t)s0 * 64;
            for (int c4 = 0; c4 < 16; c4++) {
                const __m512i w0 = _mm512_loadu_si512(w + c4 * 192);
                const __m512i w1 = _mm512_loadu_si512(w + c4 * 192 + 64);
                const __m512i w2 = _mm512_loadu_si512(w + c4 * 192 + 128);
                NET_UNROLL for (int i = 0; i < 8; i++) {
                    const __m512i x = _mm512_set1_epi32(load_u32(row + i * 64 + 4 * c4));
                    a[i][0] = dpbusd(a[i][0], x, w0);
                    a[i][1] = dpbusd(a[i][1], x, w1);
                    a[i][2] = dpbusd(a[i][2], x, w2);
                }
            }
            NET_UNROLL for (int i = 0; i < 8; i++) {
                float* dst = h + (size_t)(s0 + i) * 96 + o;
                _mm512_storeu_ps(dst, _mm512_fmadd_ps(_mm512_cvtepi32_ps(a[i][0]), m0, b0));
                _mm512_storeu_ps(dst + 16, _mm512_fmadd_ps(_mm512_cvtepi32_ps(a[i][1]), m1, b1));
                _mm512_storeu_ps(dst + 32, _mm512_fmadd_ps(_mm512_cvtepi32_ps(a[i][2]), m2, b2));
            }
        }
    }
}

__attribute__((noinline)) inline void heads_pooled(const Net& n, const float* h, float* logits, float* value) {
    __m512 ps0 = _mm512_setzero_ps(), ps1 = ps0, pm0 = _mm512_set1_ps(-INFINITY), pm1 = pm0;
    __m512 vs0 = _mm512_setzero_ps(), vs1 = vs0, vm0 = _mm512_set1_ps(-INFINITY), vm1 = vm0;
    const __m512 z0 = _mm512_setzero_ps();
    for (int sq = 0; sq < 64; sq++) {
        const float* r = h + sq * 96;
        const __m512 p0 = _mm512_max_ps(_mm512_loadu_ps(r + 32), z0);
        const __m512 p1 = _mm512_max_ps(_mm512_loadu_ps(r + 48), z0);
        const __m512 v0 = _mm512_max_ps(_mm512_loadu_ps(r + 64), z0);
        const __m512 v1 = _mm512_max_ps(_mm512_loadu_ps(r + 80), z0);
        ps0 = _mm512_add_ps(ps0, p0); ps1 = _mm512_add_ps(ps1, p1);
        pm0 = _mm512_max_ps(pm0, p0); pm1 = _mm512_max_ps(pm1, p1);
        vs0 = _mm512_add_ps(vs0, v0); vs1 = _mm512_add_ps(vs1, v1);
        vm0 = _mm512_max_ps(vm0, v0); vm1 = _mm512_max_ps(vm1, v1);
    }
    const __m512 inv64 = _mm512_set1_ps(1.0f / 64.0f);
    alignas(64) float pp[64], vp[64], bias[32];
    _mm512_store_ps(pp, _mm512_mul_ps(ps0, inv64)); _mm512_store_ps(pp + 16, _mm512_mul_ps(ps1, inv64));
    _mm512_store_ps(pp + 32, pm0); _mm512_store_ps(pp + 48, pm1);
    _mm512_store_ps(vp, _mm512_mul_ps(vs0, inv64)); _mm512_store_ps(vp + 16, _mm512_mul_ps(vs1, inv64));
    _mm512_store_ps(vp + 32, vm0); _mm512_store_ps(vp + 48, vm1);

    linear(n.pool_linear, pp, bias);
    NET_STAGE("head policy pool");
    policy_logits(n.policy_norm, h, 96, 32, bias, n.square_w.data(), logits);
    NET_STAGE("head square logits");
    alignas(64) float pass_out[MAX_HEAD_OUT], hidden[MAX_WIDTH];
    linear(n.pass_linear, pp, pass_out);
    logits[SQUARES] = pass_out[0];

    linear(n.value_hidden, vp, hidden);
    const int vh_out = n.value_hidden.out;
    if (n.value_out.out != 1) {
        alignas(64) float out[MAX_HEAD_OUT];
        relu(hidden, vh_out);
        linear(n.value_out, hidden, out);
        *value = head_value(n, out);
        NET_STAGE("head pass and value");
        return;
    }
    __m512 vsum_out = _mm512_setzero_ps();
    const float* vow = n.value_out.w.data();
    int r = 0;
    for (; r + 16 <= vh_out; r += 16) {
        const __m512 h16 = _mm512_max_ps(_mm512_load_ps(hidden + r), z0);
        vsum_out = _mm512_fmadd_ps(h16, _mm512_loadu_ps(vow + r), vsum_out);
    }
    float vsum = _mm512_reduce_add_ps(vsum_out) + n.value_out.b[0];
    for (; r < vh_out; r++) vsum += std::max(hidden[r], 0.0f) * vow[r];
    *value = std::tanh(vsum);
    NET_STAGE("head pass and value");
}

// Calibrated all-int16 residual path (512-bit int16 VNNI gates + Q15 scan + hybrid dense/sparse project)
inline void forward_cal(const Net& n, Scratch& s, uint64_t me, uint64_t opp, float* logits, float* value) {
    const auto& fn = n.fast64;
    stem_bits_i16(n.stem, me, opp, n.stem_bias.empty() ? nullptr : n.stem_bias.data(), n.stem_orbits,
                  !n.stem_bias.empty(), fn.blocks[0].x_inv_orig, s.x_i16.data(), s.patterns, &s.parity);
    NET_STAGE("stem");
    NET_STAGE("stem norm");
    for (size_t i = 0; i < fn.blocks.size(); i++) {
        const auto& b = fn.blocks[i];
        if (!b.disc_gates.empty()) disc_gates_i16(b, s.patterns, s.parity, s.g_i16.data());
        else gates_i16(b, s.x_i16.data(), s.g_i16.data());
        NET_STAGE("gates");
        alignas(64) float pooled[32];
        scan_i16_cal(b, s.x_i16.data(), s.g_i16.data(), s.expand_in.data(), pooled);
        NET_STAGE("depthwise");
        alignas(64) float expand_scale[128], expand_bias[128];
        const float *es = b.exp_scale_nofilm, *eb = b.exp_bias_nofilm;
        if (b.has_pool) {
            pool_film_i8(b, pooled, expand_scale, expand_bias);
            es = expand_scale;
            eb = expand_bias;
        }
        expand_4x64_pack(b.exp_64_q, s.expand_in.data(), es, eb, s.project_in.data());
        NET_STAGE("expand");
        project_hyb_i16(b, s.project_in.data(), s.x_i16.data());
        NET_STAGE("project");
    }
    const __m512i zp = _mm512_set1_epi32(n.head.zero_point);
    const __m512 fm0 = _mm512_load_ps(fn.fn_i16_m), fm1 = _mm512_load_ps(fn.fn_i16_m + 16);
    const __m512 fm2 = _mm512_load_ps(fn.fn_i16_m + 32), fm3 = _mm512_load_ps(fn.fn_i16_m + 48);
    const __m512 fb0 = _mm512_load_ps(fn.fn_i16_b), fb1 = _mm512_load_ps(fn.fn_i16_b + 16);
    const __m512 fb2 = _mm512_load_ps(fn.fn_i16_b + 32), fb3 = _mm512_load_ps(fn.fn_i16_b + 48);
    const __m512 zf = _mm512_setzero_ps();
    for (int sq = 0; sq < 64; sq++) {
        const int16_t* v = s.x_i16.data() + sq * 64;
        auto qh = [&](const int16_t* p, __m512 m, __m512 bb) {
            __m512 fv = _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm256_load_si256((const __m256i*)p)));
            return _mm512_add_epi32(_mm512_cvtps_epi32(_mm512_max_ps(_mm512_fmadd_ps(fv, m, bb), zf)), zp);
        };
        const __m512i q0 = qh(v, fm0, fb0), q1 = qh(v + 16, fm1, fb1);
        const __m512i q2 = qh(v + 32, fm2, fb2), q3 = qh(v + 48, fm3, fb3);
        _mm512_store_si512(s.expand_in.data() + sq * 64, _mm512_packus_epi16(_mm512_packs_epi32(q0, q1), _mm512_packs_epi32(q2, q3)));
    }
    NET_STAGE("final norm quantize");
    head_1x1(n.head, fn.head_packed_i16.data(), s.expand_in.data(), s.h.data());
    NET_STAGE("head conv");
    heads_pooled(n, s.h.data(), logits, value);
}

// Uncalibrated dynamic per-board absmax path (float32 residual + exact float32 gates + Q15 scan)
inline void forward_dyn(const Net& n, Scratch& s, uint64_t me, uint64_t opp, float* logits, float* value) {
    const auto& fn = n.fast64;
    stem_bits(n.stem, me, opp, s.x.data(), s.patterns, n.stem_bias.empty() ? nullptr : n.stem_bias.data(), n.stem_orbits,
              &s.parity);
    NET_STAGE("stem");
    NET_STAGE("stem norm");
    for (size_t i = 0; i < fn.blocks.size(); i++) {
        const auto& b = fn.blocks[i];
        alignas(64) float x_scale_p[64], x_scale_pool[16];
        quantize_x_dynamic(s.x.data(), s.x_i16.data(), x_scale_p, x_scale_pool);
        if (!b.disc_gates.empty()) disc_gates_i16(b, s.patterns, s.parity, s.g_i16.data());
        else gates_f32(b, s.x.data(), s.g_i16.data());
        NET_STAGE("gates");
        alignas(64) float pooled[32];
        scan_i16_dyn(b, s.x_i16.data(), s.g_i16.data(), x_scale_p, x_scale_pool, s.expand_in.data(), pooled);
        NET_STAGE("depthwise");
        alignas(64) float expand_scale[128], expand_bias[128];
        const float *es = b.exp_scale_nofilm, *eb = b.exp_bias_nofilm;
        if (b.has_pool) {
            pool_film_i8(b, pooled, expand_scale, expand_bias);
            es = expand_scale;
            eb = expand_bias;
        }
        expand_4x64_pack(b.exp_64_q_dyn, s.expand_in.data(), es, eb, s.project_in.data());
        NET_STAGE("expand");
        project_s2_f32(b, s.project_in.data(), s.x.data());
        NET_STAGE("project");
    }
    const __m512i zp = _mm512_set1_epi32(n.head.zero_point);
    const __m512 fm0 = _mm512_load_ps(fn.fn_f32_m), fm1 = _mm512_load_ps(fn.fn_f32_m + 16);
    const __m512 fm2 = _mm512_load_ps(fn.fn_f32_m + 32), fm3 = _mm512_load_ps(fn.fn_f32_m + 48);
    const __m512 fb0 = _mm512_load_ps(fn.fn_f32_b), fb1 = _mm512_load_ps(fn.fn_f32_b + 16);
    const __m512 fb2 = _mm512_load_ps(fn.fn_f32_b + 32), fb3 = _mm512_load_ps(fn.fn_f32_b + 48);
    const __m512 zf = _mm512_setzero_ps();
    for (int sq = 0; sq < 64; sq++) {
        const float* v = s.x.data() + sq * 64;
        auto qh = [&](const float* p, __m512 m, __m512 bb) {
            return _mm512_add_epi32(_mm512_cvtps_epi32(_mm512_max_ps(_mm512_fmadd_ps(_mm512_load_ps(p), m, bb), zf)), zp);
        };
        const __m512i q0 = qh(v, fm0, fb0), q1 = qh(v + 16, fm1, fb1);
        const __m512i q2 = qh(v + 32, fm2, fb2), q3 = qh(v + 48, fm3, fb3);
        _mm512_store_si512(s.expand_in.data() + sq * 64, _mm512_packus_epi16(_mm512_packs_epi32(q0, q1), _mm512_packs_epi32(q2, q3)));
    }
    NET_STAGE("final norm quantize");
    head_1x1(n.head, fn.head_packed_f32.data(), s.expand_in.data(), s.h.data());
    NET_STAGE("head conv");
    heads_pooled(n, s.h.data(), logits, value);
}

}  // namespace fast64
#endif

// One position: `obs`, (2, 8, 8) channels-first, the mover's discs then the opponent's, to (65)
// policy logits and a value.
inline void forward(const Net& n, Scratch& s, const float* obs, float* logits, float* value) {
#if NET_ISA == 2
    if (n.fast64.enabled) {
        uint64_t discs[2] = {0, 0};
        for (int p = 0; p < 2; p++)
            for (int sq = 0; sq < SQUARES; sq += W) discs[p] |= Lanes::bits(obs + p * SQUARES + sq) << sq;
        if (n.fast64.calibrated) fast64::forward_cal(n, s, discs[0], discs[1], logits, value);
        else fast64::forward_dyn(n, s, discs[0], discs[1], logits, value);
        return;
    }
#endif
    stem(n.stem, obs, s.x.data(), s.patterns, n.stem_bias.empty() ? nullptr : n.stem_bias.data(), n.stem_orbits, &s.parity);
    forward_trunk(n, s, logits, value);
}

// One position directly from `(me, opp)` bitboards, skipping float expansion and bit repacking.
inline void forward_bits(const Net& n, Scratch& s, uint64_t me, uint64_t opp, float* logits, float* value) {
#if NET_ISA == 2
    if (n.fast64.enabled) {
        if (n.fast64.calibrated) fast64::forward_cal(n, s, me, opp, logits, value);
        else fast64::forward_dyn(n, s, me, opp, logits, value);
        return;
    }
#endif
    stem_bits(n.stem, me, opp, s.x.data(), s.patterns, n.stem_bias.empty() ? nullptr : n.stem_bias.data(), n.stem_orbits,
              &s.parity);
    forward_trunk(n, s, logits, value);
}

#else
inline void forward(const Net&, Scratch&, const float*, float*, float*) {
    throw std::runtime_error("the native network needs AVX2, AVX-512 VNNI or NEON's dot product");
}
inline void forward_bits(const Net&, Scratch&, uint64_t, uint64_t, float*, float*) {
    throw std::runtime_error("the native network needs AVX2, AVX-512 VNNI or NEON's dot product");
}
#endif

// Packs `q`, (cout, cin, k, k) signed 8-bit weights, for `convolve`: for VNNI, 3x3 as [cout / 32][9]
// [cin / 4][2][16 outputs][4 inputs], the last 16 outputs alone if cout / 16 is odd, and 1x1 as
// [cout / 48][cin / 4][3][16][4]; for AVX2, in 16 bits, 3x3 as each of the 16 transformed values,
// [cout / 16][16][cin / 2][2][8 outputs][2 inputs], 2G g 2G^T, but with AVX-VNNI in 8 bits as
// [cout / 16][9][cin / 4][2][8 outputs][4 inputs], and 1x1 as [cout / (8 HEAD_BLOCKS)][cin / 2]
// [HEAD_BLOCKS][8][2], with AVX-VNNI [cout / 24][cin / 4][3][8][4]; for NEON, [cout / 8][k * k][cin / 4][8 outputs][4 inputs]. A 1x1's cout is the
// heads', 3 * head_channels, a multiple of 48.
// The stem's sums, for `stem`, from its weights `q`, (cout, 4, 3, 3), the last 2 input channels padding:
// for each row of the 3 rows of 3 squares a square's sums take in (above, its own, below) and each
// pattern of discs on that row's squares (6 bits: the mover's from the left, then the opponent's), the
// sum of those discs' weights, (3, 64, cout), within 16 bits, and 3 rows' too: 18 weights of at most
// 1820 (`cpu_net.py`'s STEM_LEVELS), finer than the other convolutions' 8 bits at no cost here.
inline void stem_table(Conv& c, const int16_t* q) {
    c.table.assign((size_t)3 * 64 * c.cout, 0);
    for (int dy = 0; dy < 3; dy++)
        for (int pattern = 0; pattern < 64; pattern++)
            for (int o = 0; o < c.cout; o++) {
                int sum = 0;
                for (int k = 0; k < 6; k++)
                    if (pattern >> k & 1) sum += q[(((size_t)o * c.cin + k / 3) * 3 + dy) * 3 + k % 3];
                c.table[((size_t)dy * 64 + pattern) * c.cout + o] = (int16_t)sum;
            }
}

// In a pre net the first block's input is the stem's output, linear in the discs, (table sums) scale +
// bias (`stem`), so its gates' sums gate_w x + gate_b are too: tabled by the stem's rows' patterns
// for that block's `Depthwise::disc_gates` (in double, rounded once), when the stem and a gated scan
// in the first block are both set; the bias's part by disc-count parity and orbit
// (`Net::stem_bias`).
inline void fold_disc_gates(Net& n) {
    if (!n.blocks.empty()) n.blocks[0].dw.disc_gates.clear();
    if (!n.pre || n.blocks.empty() || n.stem.table.empty() || n.stem.cout != n.channels || n.stem_bias.empty()) return;
    Depthwise& d = n.blocks[0].dw;
    if (!d.scan) return;
    const int C = n.channels, G = d.gates;
    d.disc_orbits = n.stem_orbits;
    d.disc_gates.assign((size_t)(3 * 64 + 2 * d.disc_orbits) * G, 0);
    for (int o = 0; o < G; o++) {
        const float* w = d.gate_w.data() + (size_t)o * C;
        for (int dy = 0; dy < 3; dy++)
            for (int pattern = 0; pattern < 64; pattern++) {
                double sum = 0;
                for (int c = 0; c < C; c++)
                    sum += (double)w[c] * n.stem.scale[c] * n.stem.table[((size_t)dy * 64 + pattern) * C + c];
                d.disc_gates[((size_t)dy * 64 + pattern) * G + o] = (float)sum;
            }
        for (int k = 0; k < 2 * d.disc_orbits; k++) {
            const float* stem_bias = n.stem_bias.data() + (size_t)k * C;
            double sum = d.gate_b[o];
            for (int c = 0; c < C; c++) sum += (double)w[c] * stem_bias[c];
            d.disc_gates[(size_t)(3 * 64 + k) * G + o] = (float)sum;
        }
    }
}

inline void prepare_fast(Net& n);

// Sums `n.stem_bias` from the stem's bias, `n.parity_bias` and `n.orbit_bias` (the parity's on the
// stem_norm's offsets instead, `n.stem_norm_parity`, when !pre and stem_norm is active), and re-folds
// block 0's `disc_gates`.
inline void update_stem_bias(Net& n) {
    const int C = n.channels;
    const bool parity = !n.parity_bias.empty(), norm = n.stem_norm.type != NORM_NONE;
    const int orbits = n.stem_orbits = n.orbit_bias.empty() ? 1 : ORBITS;
    n.stem_bias.clear();
    n.stem_norm_parity[0] = Norm{};
    n.stem_norm_parity[1] = Norm{};
    if ((int)n.stem.bias.size() == C) {
        n.stem_bias.resize((size_t)2 * orbits * C);
        for (int p = 0; p < 2; p++)
            for (int o = 0; o < orbits; o++)
                for (int c = 0; c < C; c++) {
                    float b = n.stem.bias[c];
                    if (parity && !norm) b += (p ? 1.0f : -1.0f) * n.parity_bias[c];
                    if (orbits > 1) b += n.orbit_bias[(size_t)o * C + c];
                    n.stem_bias[((size_t)p * orbits + o) * C + c] = b;
                }
    }
    if (parity && !n.pre && norm && (int)n.stem_norm.c.size() == C)
        for (int p = 0; p < 2; p++) {
            const float sign = p ? 1.0f : -1.0f;
            n.stem_norm_parity[p] = n.stem_norm;
            for (int c = 0; c < C; c++) n.stem_norm_parity[p].c[c] = n.stem_norm.c[c] + sign * n.parity_bias[c];
        }
    fold_disc_gates(n);
    prepare_fast(n);
}

inline void pack(Conv& c, const int8_t* q, bool head = true) {
    const int c4n = c.cin / 4, taps = c.k * c.k;
    if (head && c.k == 1 && (c.cout % 48 || c.cin % 16))
        throw std::invalid_argument("a 1x1 convolution (the heads') takes 48s of outputs and 16s of inputs");
#if NET_ISA == 3 && defined(__ARM_FEATURE_MATMUL_INT8)
    // for i8mm, [cout / 8][k * k][cin / 8, rounded up][4 pairs of outputs][2 outputs][8 inputs]
    const int e = (c.cin + 7) / 8;
    c.packed.assign((size_t)c.cout * e * 8 * taps, 0);
    for (int g = 0; g < c.cout / 8; g++)
        for (int t = 0; t < taps; t++)
            for (int k = 0; k < e; k++)
                for (int o = 0; o < 8; o++)
                    for (int ch = 0; ch < 8; ch++)
                        if (8 * k + ch < c.cin)
                            c.packed[(((size_t)g * taps + t) * e + k) * 64 + o * 8 + ch] =
                                q[((size_t)(8 * g + o) * c.cin + 8 * k + ch) * taps + t];
#elif NET_ISA == 3
    c.packed.assign((size_t)c.cout * c.cin * taps, 0);
    size_t at8 = 0;
    for (int g = 0; g < c.cout / 8; g++)
        for (int t = 0; t < taps; t++)
            for (int c4 = 0; c4 < c4n; c4++)
                for (int o = 0; o < 8; o++)
                    for (int k = 0; k < 4; k++) c.packed[at8++] = q[((size_t)(8 * g + o) * c.cin + 4 * c4 + k) * taps + t];
#endif
#if NET_ISA == 3
    c.offset.assign(c.cout, 0);
    for (int o = 0; o < c.cout; o++)
        for (size_t i = 0; i < (size_t)c.cin * taps; i++) c.offset[o] += ACTIVATION_SHIFT * q[(size_t)o * c.cin * taps + i];
    return;
#endif
#if NET_ISA == 1 && defined(__AVXVNNI__)
    if (c.k == 1) {
        // AVX-VNNI's 1x1, [cout / 24][cin / 4][3][8 outputs][4 inputs]
        c.packed.assign((size_t)c.cout * c.cin, 0);
        size_t at = 0;
        for (int o0 = 0; o0 < c.cout; o0 += 8 * HEAD_BLOCKS)
            for (int c4 = 0; c4 < c4n; c4++)
                for (int r = 0; r < HEAD_BLOCKS; r++)
                    for (int o = 0; o < 8; o++)
                        for (int k = 0; k < 4; k++) c.packed[at++] = q[(size_t)(o0 + 8 * r + o) * c.cin + 4 * c4 + k];
        return;
    }
    if (c.k == 3) {
        // AVX-VNNI's 3x3, [cout / 16][9][cin / 4][2][8 outputs][4 inputs]
        c.packed.assign((size_t)c.cout * c.cin * 9, 0);
        size_t at = 0;
        for (int g = 0; g < c.cout / 16; g++)
            for (int t = 0; t < 9; t++)
                for (int c4 = 0; c4 < c4n; c4++)
                    for (int o = 0; o < 16; o++)
                        for (int k = 0; k < 4; k++) c.packed[at++] = q[((size_t)(16 * g + o) * c.cin + 4 * c4 + k) * 9 + t];
        c.shifts.clear();
        for (int t = 0; t < 9; t++)
            for (int c4 = 0; c4 < c4n; c4++) c.shifts.push_back((t / 3 * 10 + t % 3) * c.cin + 4 * c4);
        return;
    }
#endif
#if NET_ISA == 1
    if (c.k == 1) {
        c.packed16.assign((size_t)c.cout * c.cin, 0);
        size_t at = 0;
        for (int o0 = 0; o0 < c.cout; o0 += 8 * HEAD_BLOCKS)
            for (int c2 = 0; c2 < c.cin / 2; c2++)
                for (int r = 0; r < HEAD_BLOCKS; r++)
                    for (int o = 0; o < 8; o++)
                        for (int k = 0; k < 2; k++) c.packed16[at++] = q[(size_t)(o0 + 8 * r + o) * c.cin + 2 * c2 + k];
        return;
    }
    // G of F(2x2, 3x3), doubled
    static const int G[4][3] = {{2, 0, 0}, {1, 1, 1}, {1, -1, 1}, {0, 0, 2}};
    c.packed16.assign((size_t)c.cout * c.cin * 16, 0);
    size_t at16 = 0;
    for (int g = 0; g < c.cout / 16; g++)
        for (int p = 0; p < 16; p++)
            for (int c2 = 0; c2 < c.cin / 2; c2++)
                for (int r = 0; r < 2; r++)
                    for (int o = 0; o < 8; o++)
                        for (int k = 0; k < 2; k++) {
                            const int8_t* w = q + ((size_t)(16 * g + 8 * r + o) * c.cin + 2 * c2 + k) * taps;
                            int u = 0;
                            for (int a = 0; a < 3; a++)
                                for (int b = 0; b < 3; b++) u += G[p / 4][a] * w[a * 3 + b] * G[p % 4][b];
                            c.packed16[at16++] = (int16_t)u;
                        }
    return;
#endif
#if NET_ISA == 2
    if (c.k == 1) c.raw_q.assign(q, q + (size_t)c.cout * c.cin);
#endif
    c.packed.assign((size_t)c.cout * c.cin * taps, 0);
    size_t at = 0;
    for (int o0 = 0; o0 < c.cout;) {
        int ro = c.k == 1 ? 3 : c.cout - o0 >= 32 ? 2 : 1;
        for (int t = 0; t < taps; t++)
            for (int c4 = 0; c4 < c4n; c4++)
                for (int r = 0; r < ro; r++)
                    for (int o = 0; o < 16; o++)
                        for (int k = 0; k < 4; k++) {
                            int out = o0 + 16 * r + o, in = 4 * c4 + k;
                            c.packed[at++] = q[(((size_t)out * c.cin + in) * taps) + t];
                        }
        o0 += 16 * ro;
    }
}

// Packs a ConvNeXt block's 1x1 convolution's weights `q`, (cout, cin), for `conv1x1`, the block's
// `expand` or its project: for VNNI [cout / 32][cin / 4][2][16 outputs][4 inputs], the last 16
// outputs alone; for AVX2 [cout / 16][cin / 4][2][8][4], but without AVX-VNNI the expand's in 16 bits,
// [cout / 16][cin / 2][2][8][2], and the project's also by pairs of inputs (`Conv::columns`); for
// NEON as `pack`'s.
inline void pack1x1(Conv& c, const int8_t* q, bool expand) {
    if (c.k != 1 || c.cin % 16 || c.cout % 16)
        throw std::invalid_argument("a ConvNeXt block's 1x1 convolutions take 16s of inputs and outputs");
    const int cin = c.cin;
    auto weight = [&](int o, int i) { return q[(size_t)o * cin + i]; };
#if NET_ISA == 3
    pack(c, q, false);
    (void)weight;
#elif NET_ISA == 2
    c.raw_q.assign(q, q + (size_t)c.cout * cin);
    c.packed.clear();
    for (int o0 = 0; o0 < c.cout;) {
        const int ro = c.cout - o0 >= 32 ? 2 : 1;
        for (int c4 = 0; c4 < cin / 4; c4++)
            for (int r = 0; r < ro; r++)
                for (int o = 0; o < 16; o++)
                    for (int k = 0; k < 4; k++) c.packed.push_back(weight(o0 + 16 * r + o, 4 * c4 + k));
        o0 += 16 * ro;
    }
#elif NET_ISA == 1
    if (expand && sizeof(ExpandInput) == 2) {
        c.packed16.clear();
        for (int o0 = 0; o0 < c.cout; o0 += 16)
            for (int c2 = 0; c2 < cin / 2; c2++)
                for (int r = 0; r < 2; r++)
                    for (int o = 0; o < 8; o++)
                        for (int k = 0; k < 2; k++) c.packed16.push_back(weight(o0 + 8 * r + o, 2 * c2 + k));
        return;
    }
    c.packed.clear();
    for (int o0 = 0; o0 < c.cout; o0 += 16)
        for (int c4 = 0; c4 < cin / 4; c4++)
            for (int r = 0; r < 2; r++)
                for (int o = 0; o < 8; o++)
                    for (int k = 0; k < 4; k++) c.packed.push_back(weight(o0 + 8 * r + o, 4 * c4 + k));
#if NET_SPLIT1
    c.columns.clear();
    for (int c2 = 0; c2 < cin / 2; c2++)
        for (int o = 0; o < c.cout; o++)
            for (int k = 0; k < 2; k++) c.columns.push_back(weight(o, 2 * c2 + k));
#endif
#else
    (void)weight;
#endif
}

// A ConvNeXt 1x1's input quantized to 0..127 instead of 0..255 (level v3-7bit, see `NET_BYTES1`): its
// inverse, zero point, scale and bias for that grid, from those for 255 levels; `q`, (cout, cin), its
// weights
inline void seven_bit(Conv& c, const int8_t* q) {
    const float r = 127.0f / 255.0f;
    const int zero_point = (int)std::lround(c.zero_point * r);
    for (auto& v : c.inverse) v *= r;
    for (int o = 0; o < c.cout; o++) {
        int sum = 0;
        for (int i = 0; i < c.cin; i++) sum += q[(size_t)o * c.cin + i];
        // the float bias, b - scale * zero point * sum, for the new scale and zero point
        const float scale = c.scale[o] / r;
        c.bias[o] = c.bias[o] + c.scale[o] * (float)c.zero_point * sum - scale * (float)zero_point * sum;
        c.scale[o] = scale;
    }
    c.zero_point = zero_point;
    c.top = 127;
}

// Builds `n.fast64` (AVX-512 VNNI fast path for pre-act ConvNeXt + GatedScan, C=64, H=128, L=7, G=8)
// once all weights and biases are loaded. No-op on other ISAs or ineligible architectures.
inline void prepare_fast(Net& n) {
#if NET_ISA != 2
    (void)n;
#else
    n.fast64 = Net::FastScan64{};
    if (!n.pre || n.channels != 64 || n.head_channels != 32 || n.blocks.empty()) return;
    if (n.stem_norm.type != NORM_NONE || n.final_norm.type != NORM_AFFINE) return;
    if (n.policy_norm.type != NORM_NONE || n.pool_norm.type != NORM_NONE || n.value_norm.type != NORM_NONE) return;
    if (n.stem.table.size() != 3 * 64 * 64 || n.stem.scale.size() != 64 || n.stem.bias.size() != 64) return;
    if (n.final_norm.a.size() != 64 || n.final_norm.c.size() != 64) return;
    if (n.head.cin != 64 || n.head.cout != 96 || n.head.raw_q.size() != 96 * 64) return;
    if (n.head.scale.size() != 96 || n.head.bias.size() != 96 || n.head.inverse.size() != 64) return;
    if (n.pool_linear.in != 64 || n.pool_linear.out != 32 || n.pass_linear.in != 64 || n.pass_linear.out < 1) return;
    if (n.value_hidden.in != 64 || n.value_hidden.out <= 0 || n.value_out.in != n.value_hidden.out || n.value_out.out < 1) return;
    if (n.square_w.size() != 32) return;

    const size_t nblocks = n.blocks.size();
    for (const Block& b : n.blocks) {
        if (!b.convnext || !b.dw.scan || b.dw.length != 7 || b.dw.gates != 8) return;
        if (b.dw.scan_w.size() != 64 * 57 || b.dw.bias.size() != 64 || b.dw.gate_w.size() != 8 * 64 || b.dw.gate_b.size() < 8) return;
        if (b.expand.cin != 64 || b.expand.cout != 128 || b.expand.raw_q.size() != 128 * 64) return;
        if (b.expand.scale.size() != 128 || b.expand.bias.size() != 128 || b.expand.inverse.size() != 64) return;
        if (b.project.cin != 128 || b.project.cout != 64 || b.project.zero_point != 0 || b.project.raw_q.size() != 64 * 128) return;
        if (b.project.scale.size() != 64 || b.project.bias.size() != 64 || b.project.inverse.size() != 128) return;
        if (b.pool_channels != 0 && !(b.pool_channels == 16 && b.pool.in == 32 && b.pool.out == 128)) return;
        if (b.pool_gamma.out != 0 && !(b.pool_channels == 16 && b.pool_gamma.in == 32 && b.pool_gamma.out == 128)) return;
    }

    auto& fn = n.fast64;
    fn.blocks.resize(nblocks);
    fn.calibrated = (n.x_absmax.size() == (nblocks + 1) * 64);
    const bool scan_calibrated = fn.calibrated && n.scan_absmax.size() == nblocks * 64;

    constexpr float MARGIN = 1.35f;
    // With `scan_absmax`, each channel's scan sums count in steps up to SCAN_GAIN times finer than
    // its weights' L1 norm (the worst case) needs, the largest calibration sum SCAN_HEADROOM below
    // int16's limit, past which the sums wrap (`scan_dir_i16`). On late scan 9x64 nets
    // calibrated on 4000 search leaves, millions of search leaves reach 2.6x that sum (the total;
    // the chain's, 1.8x), positions of random games 2.8x (2.2x); a headroom of 2 was no more
    // accurate. At the L1 steps, 0.1-0.5 of the expand's uint8 step on late scan 9x64 nets, the
    // expand's second rounding of the coarse sums shifted each channel's input by a constant of its
    // own: value bias -0.003 to -0.008 and value MAE +4-19% over the Python reference
    // (`int8_forward`) on two such nets
    constexpr float SCAN_GAIN = 16.0f, SCAN_HEADROOM = 4.0f;
    std::vector<std::array<float, 64>> cal_xmax(nblocks + 1);
    if (fn.calibrated) {
        for (size_t i = 0; i <= nblocks; i++)
            for (int c = 0; c < 64; c++) {
                float v = n.x_absmax[i * 64 + c];
                if (!std::isfinite(v) || v < 1e-3f) v = 1e-3f;
                cal_xmax[i][c] = v;
            }
        for (size_t i = 1; i <= nblocks; i++)
            for (int c = 0; c < 64; c++) cal_xmax[i][c] = std::max(cal_xmax[i][c], cal_xmax[i - 1][c]);
    }

    std::array<int, 128> exp_src;
    for (int half = 0; half < 2; half++)
        for (int c4_exp = 0; c4_exp < 16; c4_exp++) {
            const int c4_out = fast64::PACKS32_C4[c4_exp];
            for (int k = 0; k < 4; k++) exp_src[half * 64 + 4 * c4_exp + k] = half * 64 + 4 * c4_out + k;
        }

    for (size_t i = 0; i < nblocks; i++) {
        const Block& b = n.blocks[i];
        auto& fb = fn.blocks[i];
        fb.has_pool = (b.pool_channels == 16);
        fb.has_film = fb.has_pool && (b.pool_gamma.out == 128);
        fb.disc_gates = b.dw.disc_gates;
        fb.disc_orbits = b.dw.disc_orbits;
        fb.exp_zero_point = b.expand.zero_point;

        for (int c = 0; c < 64; c++) {
            fb.proj_scale[c] = b.project.scale[c];
            fb.proj_bias[c] = b.project.bias[c];
        }
        for (int o = 0; o < 8; o++) {
            fb.gate_b2_f32[o] = fb.gate_b2_f32[8 + o] = b.dw.gate_b[o];
            for (int c = 0; c < 64; c++) fb.gate_w_f32[o][c] = b.dw.gate_w[(size_t)o * 64 + c];
        }

        auto sw = [&](int c, int t) { return b.dw.scan_w[((size_t)(c / 16) * 57 + t) * 16 + c % 16]; };

        if (fn.calibrated) {
            for (int c = 0; c < 64; c++) {
                const float xm = cal_xmax[i][c] * MARGIN;
                const float xm_next = cal_xmax[i + 1][c] * MARGIN;
                fb.x_scale_orig[c] = xm / 32767.0f;
                fb.x_inv_orig[c] = 32767.0f / xm;
                const float next_inv = 32767.0f / xm_next;
                fb.proj_to_i16_m[c] = b.project.scale[c] * next_inv;
                fb.proj_to_i16_b[c] = b.project.bias[c] * next_inv;
            }
            for (int s = 0; s < 64; s++) {
                const int c = fast64::p32_orig(s);
                const float ratio = cal_xmax[i][c] / cal_xmax[i + 1][c];
                fb.x_rescale_p[s] = (int16_t)std::clamp((int)std::lrint(ratio * 32768.0f), 0, 32767);
            }
            int16_t gw16[8][64];
            for (int o = 0; o < 8; o++) {
                float mx = 0.0f;
                for (int c = 0; c < 64; c++)
                    mx = std::max(mx, std::fabs(b.dw.gate_w[(size_t)o * 64 + c] * fb.x_scale_orig[c]));
                const float sc = mx > 0.0f ? mx / 1023.0f : 1.0f;
                fb.gate_scale_i16[o] = fb.gate_scale_i16[8 + o] = sc;
                fb.gate_b2_i16[o] = fb.gate_b2_i16[8 + o] = b.dw.gate_b[o];
                for (int c = 0; c < 64; c++)
                    gw16[o][c] = (int16_t)std::clamp(
                        (int)std::lrint((b.dw.gate_w[(size_t)o * 64 + c] * fb.x_scale_orig[c]) / sc), -1023, 1023);
            }
            for (int c4 = 0; c4 < 16; c4++)
                for (int g = 0; g < 8; g++) {
                    fb.gate_w_i16[c4][(2 * g) * 2 + 0] = gw16[g][fast64::p32_orig(4 * c4 + 0)];
                    fb.gate_w_i16[c4][(2 * g) * 2 + 1] = gw16[g][fast64::p32_orig(4 * c4 + 1)];
                    fb.gate_w_i16[c4][(2 * g + 1) * 2 + 0] = gw16[g][fast64::p32_orig(4 * c4 + 2)];
                    fb.gate_w_i16[c4][(2 * g + 1) * 2 + 1] = gw16[g][fast64::p32_orig(4 * c4 + 3)];
                }
        }

        for (int s = 0; s < 64; s++) {
            const int c = fast64::p32_orig(s);
            float l1 = 0.0f, largest_w = 0.0f;
            for (int t = 0; t < 57; t++) {
                l1 += std::fabs(sw(c, t));
                largest_w = std::max(largest_w, std::fabs(sw(c, t)));
            }
            float wsc = std::max(l1, 1e-6f) / 32767.0f;
            if (scan_calibrated) {
                // a count's value at the worst case's steps, and the share of int16 the sums reach
                const float used = n.scan_absmax[i * 64 + c] * SCAN_HEADROOM / (fb.x_scale_orig[c] * wsc * 32768.0f * 32767.0f);
                // no weight past 32767 steps
                const float most = std::min(SCAN_GAIN, std::max(l1, 1e-6f) / std::max(largest_w, 1e-12f));
                wsc /= std::clamp(used > 0.0f ? 1.0f / used : most, 1.0f, std::max(most, 1.0f));
            }
            fb.scan_w_scale_p[s] = wsc * 32768.0f;
            fb.scan_bias_p[s] = b.dw.bias[c];
            fb.exp_inv_p[s] = b.expand.inverse[c];
            if (c >= 48) {
                fb.scan_pool_w_scale[c - 48] = wsc * 32768.0f;
                fb.scan_pool_b[c - 48] = b.dw.bias[c];
            }
            for (int t = 0; t < 57; t++)
                fb.scan_w_i16[s / 32][t][s % 32] = (int16_t)std::clamp((int)std::lrint(sw(c, t) / wsc), -32767, 32767);
            if (fn.calibrated) {
                const float s_tot = fb.x_scale_orig[c] * wsc * 32768.0f;
                const float m_exp = s_tot * b.expand.inverse[c];
                const float b_exp = b.dw.bias[c] * b.expand.inverse[c] + (float)b.expand.zero_point;
                if (c >= 48) {
                    fb.scan_pool_mean_s[c - 48] = s_tot / 64.0f;
                    fb.scan_pool_max_s[c - 48] = s_tot;
                }
                int sh = 6;
                while (sh > 0 && (std::fabs(m_exp) * (1 << sh) >= 0.99f || std::fabs(b_exp) * (1 << sh) >= 16000.0f)) sh--;
                const float sc = (float)(1 << sh);
                fb.scan_exp_sh[s / 32][s % 32] = (uint16_t)sh;
                fb.scan_exp_m16[s / 32][s % 32] = (int16_t)std::clamp((int)std::lrint(m_exp * sc * 32768.0f), -32767, 32767);
                fb.scan_exp_b16[s / 32][s % 32] = (int16_t)std::clamp(
                    (int)std::lrint(b_exp * sc + (sh > 0 ? (float)(1 << (sh - 1)) - 0.5f : 0.0f)), -32000, 32000);
            }
        }

        for (int o = 0; o < 128; o++) {
            const int src = exp_src[o];
            fb.exp_scale_p[o] = b.expand.scale[src];
            fb.exp_bias_p[o] = b.expand.bias[src];
            fb.proj_inv_p[o] = b.project.inverse[src];
            fb.exp_scale_nofilm[o] = b.expand.scale[src] * b.project.inverse[src];
            fb.exp_bias_nofilm[o] = b.expand.bias[src] * b.project.inverse[src];
        }

        if (fb.has_pool) {
            float pf_w[256][32];
            std::memset(pf_w, 0, sizeof(pf_w));
            std::memset(fb.pf_b, 0, sizeof(fb.pf_b));
            for (int o = 0; o < 128; o++) {
                const int src = exp_src[o];
                fb.pf_b[o] = b.pool.b[src];
                for (int ii = 0; ii < 32; ii++) pf_w[o][ii] = b.pool.w[(size_t)src * 32 + ii];
                if (fb.has_film) {
                    fb.pf_b[128 + o] = 2.0f * b.pool_gamma.b[src];
                    for (int ii = 0; ii < 32; ii++) pf_w[128 + o][ii] = 2.0f * b.pool_gamma.w[(size_t)src * 32 + ii];
                }
            }
            int8_t pf_raw[256][32];
            std::memset(pf_raw, 0, sizeof(pf_raw));
            const int rows = fb.has_film ? 256 : 128;
            for (int o = 0; o < rows; o++) {
                float mx = 0.0f;
                for (int ii = 0; ii < 32; ii++) mx = std::max(mx, std::fabs(pf_w[o][ii]));
                const float sc = mx > 0.0f ? mx / 127.0f : 1.0f;
                fb.pf_wscale[o] = sc;
                int32_t sum = 0;
                for (int ii = 0; ii < 32; ii++) {
                    const int v = std::clamp((int)std::lrint(pf_w[o][ii] / sc), -127, 127);
                    pf_raw[o][ii] = (int8_t)v;
                    sum += v;
                }
                fb.pf_wsum[o] = sum;
            }
            size_t at = 0;
            for (int c4 = 0; c4 < 8; c4++)
                for (int r = 0; r < 16; r++)
                    for (int o = 0; o < 16; o++)
                        for (int k = 0; k < 4; k++) fb.pf_q[at++] = pf_raw[r * 16 + o][4 * c4 + k];
        }

        size_t at_cal = 0, at_dyn = 0;
        for (int half = 0; half < 2; half++)
            for (int c4 = 0; c4 < 16; c4++) {
                const int p32_cal = fast64::PACKUS16_C4[c4];
                const int p32_dyn = fast64::PACKS32_C4[c4];
                for (int r = 0; r < 4; r++)
                    for (int o = 0; o < 16; o++) {
                        const int src_out = exp_src[half * 64 + r * 16 + o];
                        for (int k = 0; k < 4; k++) {
                            fb.exp_64_q[at_cal++] = b.expand.raw_q[(size_t)src_out * 64 + fast64::p32_orig(4 * p32_cal + k)];
                            fb.exp_64_q_dyn[at_dyn++] = b.expand.raw_q[(size_t)src_out * 64 + fast64::p32_orig(4 * p32_dyn + k)];
                        }
                    }
            }

        size_t at_p = 0;
        for (int c4 = 0; c4 < 32; c4++)
            for (int r = 0; r < 4; r++)
                for (int o = 0; o < 16; o++)
                    for (int k = 0; k < 4; k++)
                        fb.proj_tile_q[at_p++] = b.project.raw_q[(size_t)(r * 16 + o) * 128 + 4 * c4 + k];
    }

    for (int c = 0; c < 64; c++) {
        fn.fn_f32_m[c] = n.final_norm.a[c] * n.head.inverse[c];
        fn.fn_f32_b[c] = n.final_norm.c[c] * n.head.inverse[c];
    }
    if (fn.calibrated) {
        for (int s = 0; s < 64; s++) {
            const int c = fast64::p32_orig(s);
            const float final_x_scale = (cal_xmax[nblocks][c] * MARGIN) / 32767.0f;
            fn.fn_i16_m[s] = final_x_scale * n.final_norm.a[c] * n.head.inverse[c];
            fn.fn_i16_b[s] = n.final_norm.c[c] * n.head.inverse[c];
        }
    }
    fn.head_packed_i16.resize(96 * 64);
    fn.head_packed_f32.resize(96 * 64);
    size_t at_hi = 0, at_hf = 0;
    for (int g = 0; g < 2; g++)
        for (int c4 = 0; c4 < 16; c4++) {
            const int p32_c4 = fast64::PACKS32_C4[c4];
            for (int r = 0; r < 3; r++)
                for (int o = 0; o < 16; o++) {
                    const int out = g * 48 + r * 16 + o;
                    for (int k = 0; k < 4; k++) {
                        fn.head_packed_i16[at_hi++] = n.head.raw_q[(size_t)out * 64 + fast64::p32_orig(4 * p32_c4 + k)];
                        fn.head_packed_f32[at_hf++] = n.head.raw_q[(size_t)out * 64 + 4 * p32_c4 + k];
                    }
                }
        }
    fn.enabled = true;
#endif
}

}  // namespace net
