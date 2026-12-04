// Times the native network (`cpu_net.h`) at batch 1 on one thread, whole and stage by stage, on a
// network of random weights of the given shape (its time doesn't depend on them).
//
//     g++ -std=c++17 -O3 -march=x86-64-v4 -mavx512vnni -mtune=generic -fopenmp-simd profile_native.cpp
//         -o /tmp/profile_native  (or another level's flags, `native_target.LEVELS`)
//     taskset -c 9 /tmp/profile_native 4 64 pre channel
//     taskset -c 9 /tmp/profile_native 7 64 ray batch     (ConvNeXt blocks of Othello's ray filters)
//     taskset -c 9 /tmp/profile_native 9 64 scan batch pool_every=1 pool_channels=16 film orbit parity
//
// after the 4 arguments, ROUNDS and VALUE_HIDDEN, and options: pool_every=N (2 by default),
// pool_channels=P (32 from 96 channels, else 16), film (ConvNeXt blocks' FiLM pooling), orbit and
// parity (the stem's biases by square orbit and disc-count parity, folded as play folds them).
// (value_pool_norm folds into the value's hidden layer: no work of its own.)
//
// prints one JSON line: the shape, ns a forward pass without the marks (the median of rounds), and ns
// a pass in each stage with them (each mark costs a few ns of its own).
#if defined(__x86_64__)
#include <x86intrin.h>
#endif

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

namespace profile {
// a fine clock: the cycle counter on x86, elsewhere the steady clock's ns
#if defined(__x86_64__)
inline unsigned long long now() { return __rdtsc(); }
#else
inline unsigned long long now() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
#endif
inline std::vector<std::string> names;
inline std::vector<unsigned long long> ticks;
inline unsigned long long last = 0;
inline bool on = false;
inline int id(const char* name) {
    for (size_t i = 0; i < names.size(); i++)
        if (names[i] == name) return (int)i;
    names.push_back(name);
    ticks.push_back(0);
    return (int)names.size() - 1;
}
inline void mark(int i) {
    if (!on) return;
    unsigned long long t = now();
    ticks[i] += t - last;
    last = t;
}
}  // namespace profile

#define NET_STAGE(name)                            \
    do {                                           \
        static const int stage_ = profile::id(name); \
        profile::mark(stage_);                     \
    } while (0)

#include "cpu_net.h"

using namespace net;

std::mt19937 rng(1);
float normal() { return std::normal_distribution<float>(0, 1)(rng); }

Conv make_conv(int cin, int cout, int k, int zero_point) {
    Conv c;
    c.cin = cin;
    c.cout = cout;
    c.k = k;
    std::vector<int8_t> q((size_t)cout * cin * k * k);
    for (auto& v : q) v = (int8_t)std::uniform_int_distribution<int>(-127, 127)(rng);
    if (cin == 4) stem_table(c, std::vector<int16_t>(q.begin(), q.end()).data());  // the stem
    else pack(c, q.data());
    for (int o = 0; o < cout; o++) {
        c.scale.push_back(1.0f / (40.0f * cin * k * k));
        c.bias.push_back(0.1f * normal());
    }
    for (int i = 0; i < cin; i++) c.inverse.push_back(40.0f);
    c.zero_point = zero_point;
    return c;
}

Norm make_norm(int type, int channels) {
    Norm n;
    n.type = type;
    n.channels = channels;
    if (type != NORM_NONE)
        for (int i = 0; i < channels; i++) {
            n.a.push_back(1 + 0.1f * normal());
            n.c.push_back(0.1f * normal());
        }
    return n;
}

Linear make_linear(int in, int out) {
    std::vector<float> w, b;
    for (int i = 0; i < in * out; i++) w.push_back(normal() / std::sqrt((float)in));
    for (int o = 0; o < out; o++) b.push_back(0.1f * normal());
    Linear l;
    set_linear(l, in, out, w.data(), b.data());
    return l;
}

// a ConvNeXt block of Othello's ray filters (57 taps: the row, the column and both diagonals, 7
// squares each way), expand 2; with a pooling bias from `pool_channels` if `pooled`, and FiLM if
// `film`; with `scan_length`, a gated scan of that many steps and `scan_gates` gate channels instead
Block make_ray_block(int channels, bool pooled, int pool_channels, int scan_length = 0, int scan_gates = 8,
                     bool film = false) {
    Block b;
    b.convnext = true;
    for (int dy = -7; dy <= 7; dy++)
        for (int dx = -7; dx <= 7; dx++)
            if (dy == 0 || dx == 0 || dy == dx || dy == -dx) {
                b.dw.dy.push_back(dy);
                b.dw.dx.push_back(dx);
            }
    for (size_t i = 0; i < b.dw.dy.size() * channels; i++) b.dw.w.push_back(0.1f * normal());
    for (int i = 0; i < channels; i++) b.dw.bias.push_back(0.1f * normal());
    prepare(b.dw);
    auto conv1x1 = [&](int cin, int cout, int zero_point) {
        Conv c;
        c.cin = cin;
        c.cout = cout;
        c.k = 1;
        std::vector<int8_t> q((size_t)cout * cin);
        for (auto& v : q) v = (int8_t)std::uniform_int_distribution<int>(-127, 127)(rng);
        for (int o = 0; o < cout; o++) {
            c.scale.push_back(1.0f / (40.0f * cin));
            c.bias.push_back(0.1f * normal());
        }
        for (int i = 0; i < cin; i++) c.inverse.push_back(40.0f);
        c.zero_point = zero_point;
        pack1x1(c, q.data(), cin < cout);
        return c;
    };
    if (scan_length) {
        // a gated scan in place of the rays' filter
        const int T = 1 + 8 * scan_length;
        std::vector<float> w((size_t)channels * T), bias(channels), gate_w((size_t)scan_gates * channels), gate_b(scan_gates);
        for (auto& v : w) v = 0.1f * normal();
        for (auto& v : bias) v = 0.1f * normal();
        for (auto& v : gate_w) v = normal() / std::sqrt((float)channels);
        for (auto& v : gate_b) v = 2 + 0.1f * normal();
        prepare_scan(b.dw, channels, scan_length, scan_gates, w.data(), bias.data(), gate_w.data(), gate_b.data());
    }
    b.expand = conv1x1(channels, 2 * channels, 128);
    b.project = conv1x1(2 * channels, channels, 0);
    if (pooled) {
        b.pool_channels = pool_channels;
        b.pool = make_linear(2 * pool_channels, 2 * channels);
        if (film) b.pool_gamma = make_linear(2 * pool_channels, 2 * channels);
    }
    return b;
}

struct Options {
    int pool_every = 2, pool_channels = 0;
    bool film = false, orbit = false, parity = false;
};

// as `core.networks.azresnet` builds a ResNet of pooled heads, pooling every `o.pool_every`th block;
// with `ray`, of ConvNeXt blocks (`make_ray_block`), pre layout
Net make_net(int blocks, int channels, bool pre, int norm, int pool_channels, int head_channels, int hidden,
             bool ray = false, int scan_length = 0, int scan_gates = 8, int scan_every = 1, Options o = {}) {
    Net n;
    n.channels = channels;
    n.pre = pre;
    n.head_channels = head_channels;
    // channel norms aren't folded; BatchNorm is, before (affine) or into the convolution after
    const int after = norm == NORM_CHANNEL ? NORM_CHANNEL : NORM_NONE;
    const int before = norm == NORM_CHANNEL ? NORM_CHANNEL : NORM_AFFINE;
    n.stem = make_conv(4, channels, 3, 0);
    n.stem_norm = make_norm(pre ? NORM_NONE : after, channels);
    for (int i = 0; i < blocks; i++) {
        Block b;
        // a pooling bias's block: its second convolution takes the channels not pooled
        const bool pooled = (i + 1) % o.pool_every == 0;
        if (ray) {
            const bool scan = scan_length && (i + 1) % scan_every == 0;
            n.blocks.push_back(make_ray_block(channels, pooled, pool_channels, scan ? scan_length : 0, scan_gates, o.film));
            continue;
        }
        b.conv1 = make_conv(channels, channels, 3, pre ? 0 : 0);
        b.conv2 = make_conv(pooled ? channels - pool_channels : channels, channels, 3, pre ? 40 : 0);
        b.norm1 = make_norm(pre ? before : after, channels);
        b.norm2 = make_norm(pre ? before : after, channels);
        if (pooled) {
            b.pool_channels = pool_channels;
            b.pool = make_linear(2 * pool_channels, channels - pool_channels);
        }
        n.blocks.push_back(b);
    }
    n.final_norm = make_norm(pre ? before : NORM_NONE, channels);
    n.head = make_conv(channels, 3 * head_channels, 1, pre ? 0 : 0);
    n.policy_norm = make_norm(after, head_channels);
    n.pool_norm = make_norm(after, head_channels);
    n.value_norm = make_norm(after, head_channels);
    n.pool_linear = make_linear(2 * head_channels, head_channels);
    n.pass_linear = make_linear(2 * head_channels, 1);
    n.value_hidden = make_linear(2 * head_channels, hidden);
    n.value_out = make_linear(hidden, 1);
    for (int i = 0; i < head_channels; i++) n.square_w.push_back(normal());
    for (int c = 0; o.parity && c < channels; c++) n.parity_bias.push_back(0.1f * normal());
    for (int c = 0; o.orbit && c < ORBITS * channels; c++) n.orbit_bias.push_back(0.1f * normal());
    // as play sets it up: the stem's biases summed, and the first block's gates folded from the discs
    update_stem_bias(n);
    return n;
}

int main(int argc, char** argv) {
    if (argc < 5) {
        std::fprintf(stderr, "usage: profile_native BLOCKS CHANNELS pre|post channel|batch [ROUNDS] [VALUE_HIDDEN]\n");
        return 2;
    }
    int blocks = std::atoi(argv[1]), channels = std::atoi(argv[2]);
    // "scan" or "scan:GATES:LENGTH:EVERY": ray blocks with gated scans (8 gates, 7 steps, in every
    // block by default; EVERY 2 puts them in every second block, the others the rays' filter)
    const std::string kind = argv[3];
    int scan_gates = 8, scan_length = 0, scan_every = 1;
    if (kind.rfind("scan", 0) == 0) {
        scan_length = 7;
        std::sscanf(kind.c_str(), "scan:%d:%d:%d", &scan_gates, &scan_length, &scan_every);
    }
    if (scan_length && !scan_length_compiled(scan_length)) {
        std::fprintf(stderr, "no gated scan of length %d compiled\n", scan_length);
        return 2;
    }
    const bool ray = kind == "ray" || scan_length;
    bool pre = ray || std::string(argv[3]) == "pre";
    int norm = std::string(argv[4]) == "channel" ? NORM_CHANNEL : NORM_AFFINE;
    int rounds = 15, hidden = 256, numbers = 0;
    Options o;
    for (int i = 5; i < argc; i++) {
        const std::string a = argv[i];
        if (a.rfind("pool_every=", 0) == 0) o.pool_every = std::atoi(a.c_str() + 11);
        else if (a.rfind("pool_channels=", 0) == 0) o.pool_channels = std::atoi(a.c_str() + 14);
        else if (a == "film") o.film = true;
        else if (a == "orbit") o.orbit = true;
        else if (a == "parity") o.parity = true;
        else if (numbers++ == 0) rounds = std::atoi(a.c_str());
        else hidden = std::atoi(a.c_str());
    }
    const int pool_channels = o.pool_channels ? o.pool_channels : channels >= 96 ? 32 : 16;
    Net n = make_net(blocks, channels, pre, norm, pool_channels, 32, hidden, ray, scan_length, scan_gates, scan_every, o);
    Scratch s(n);
    // positions of random discs, the same every run
    const int P = 1024;
    std::vector<float> obs((size_t)P * 128);
    for (int p = 0; p < P; p++)
        for (int sq = 0; sq < 64; sq++) {
            int r = std::uniform_int_distribution<int>(0, 2)(rng);
            obs[(size_t)p * 128 + sq] = r == 1;
            obs[(size_t)p * 128 + 64 + sq] = r == 2;
        }
    float logits[65], value, check = 0;
    // passes a round: about 20 ms of them
    int reps = std::max(200, (int)(2e6 / (1.0 * blocks * channels * channels / 64 + 2000)));
    for (int i = 0; i < reps; i++) forward(n, s, obs.data() + (size_t)(i % P) * 128, logits, &value);
    std::vector<double> times;
    for (int r = 0; r < rounds; r++) {
        auto t = std::chrono::steady_clock::now();
        for (int i = 0; i < reps; i++) {
            forward(n, s, obs.data() + (size_t)(i % P) * 128, logits, &value);
            check += value;
        }
        times.push_back(std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t).count() / reps);
    }
    std::sort(times.begin(), times.end());
    // the marks, and the clock's ticks a ns
    auto t0 = std::chrono::steady_clock::now();
    unsigned long long c0 = profile::now();
    profile::on = true;
    const int marked = reps * 5;
    for (int i = 0; i < marked; i++) {
        profile::last = profile::now();
        forward(n, s, obs.data() + (size_t)(i % P) * 128, logits, &value);
    }
    double ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count();
    double per_ns = (profile::now() - c0) / ns;
    std::printf("{\"shape\": \"%dx%d%s\", \"pool_every\": %d, \"pool_channels\": %d, \"film\": %d, \"orbit\": %d, \"parity\": %d, \"pre\": %d, \"norm\": \"%s\", \"ns\": %.1f, \"min_ns\": %.1f, \"marked_ns\": %.1f, \"stages\": {",
                blocks, channels, scan_length ? (" " + kind).c_str() : ray ? " ray" : "", o.pool_every, pool_channels, (int)o.film,
                (int)o.orbit, (int)o.parity, (int)pre, argv[4], times[times.size() / 2], times[0], ns / marked);
    for (size_t i = 0; i < profile::names.size(); i++)
        std::printf("%s\"%s\": %.1f", i ? ", " : "", profile::names[i].c_str(), profile::ticks[i] / per_ns / marked);
    std::printf("}, \"check\": %g}\n", (double)check);
}
