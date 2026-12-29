// A network of Nim: a layer of 32 hidden units, batch normalization, a ReLU and a layer of outputs.
#pragma once
#include "../../heads.cuh"
#include "../../network.h"
#include "game.h"

// Nim's own head: how many moves are left
struct Length {
    static constexpr const char* NAME = "length";
    static constexpr int OUTPUTS = 1;
    __device__ static real_t loss(const real_t* out, const Sample<Nim>& s, real_t* grad) {
        *grad = *out - s.labels[0];
        return *grad * *grad / 2;
    }
};
using NimHeads = Heads<Policy<Nim>, Value<Nim>, Length>;

namespace nim {
constexpr int HIDDEN = 32, INPUTS = 16, OUT = 8;  // inputs: each pile's size, one-hot
constexpr int W1 = 0, SCALE = W1 + HIDDEN * INPUTS, OFFSET = SCALE + HIDDEN, W2 = OFFSET + HIDDEN;
constexpr int B2 = W2 + OUT * HIDDEN, SIZE = B2 + OUT;

// output j's place: 6 of the policy's, the value, the length
__device__ __forceinline__ int head_of(int j) { return j < 6 ? 0 : j - 5; }
template <class T>
__device__ __forceinline__ T& output(T* const* outputs, int n, int j) {
    return j < 6 ? outputs[0][n * 6 + j] : outputs[head_of(j)][n];
}

// a thread a hidden unit c: its value h for every position, and the statistics of those
__global__ void k_hidden(const Nim::Input* x, int count, const real_t* w, bool train, Statistics s, compute_t* h) {
    const int c = threadIdx.x;
    real_t sum = 0, square = 0;
    const real_t near = s.mean[c];
    for (int n = 0; n < count; n++) {
        const compute_t v = compute(w[W1 + c * INPUTS + x[n].piles[0]] + w[W1 + c * INPUTS + 8 + x[n].piles[1]]);
        h[n * HIDDEN + c] = v;
        sum += real(v) - near, square += (real(v) - near) * (real(v) - near);
    }
    if (!train) return;
    s.mean[c] = near + sum / count;
    s.var[c] = square / count - sum / count * (sum / count);
}

struct Normal {  // hidden unit c's normalization
    real_t mean, rsq, scale, offset;
    __device__ Normal(const real_t* w, Statistics s, int c)
        : mean(s.mean[c]), rsq(1 / sqrt(s.var[c] + real_t(1e-5))), scale(w[SCALE + c]), offset(w[OFFSET + c]) {}
    __device__ real_t z(compute_t h) const { return (real(h) - mean) * rsq; }
    __device__ real_t y(compute_t h) const { return z(h) * scale + offset; }
};

// a block a position, a thread an output
__global__ void k_outputs(const compute_t* h, const real_t* w, Statistics s, real_t* const* outputs) {
    const int n = blockIdx.x, j = threadIdx.x;
    real_t v = w[B2 + j];
    for (int c = 0; c < HIDDEN; c++) v += w[W2 + j * HIDDEN + c] * fmax(Normal(w, s, c).y(h[n * HIDDEN + c]), real_t(0));
    output(outputs, n, j) = v;
}

// a thread a hidden unit: the gradients of all its weights
__global__ void k_back(const Nim::Input* x, int count, const compute_t* h, const real_t* w, Statistics s,
                       const real_t* const* output_grads, real_t* g) {
    const int c = threadIdx.x;
    const Normal norm(w, s, c);
    real_t in[INPUTS] = {}, out[OUT] = {}, sum = 0, product = 0;
    auto of_y = [&](int n) {  // the gradient of the normalized unit, before the ReLU
        real_t v = 0;
        if (norm.y(h[n * HIDDEN + c]) > 0)
            for (int j = 0; j < OUT; j++) v += output(output_grads, n, j) * w[W2 + j * HIDDEN + c];
        return v;
    };
    for (int n = 0; n < count; n++) {
        const real_t gy = of_y(n), y = norm.y(h[n * HIDDEN + c]);
        sum += gy, product += gy * norm.z(h[n * HIDDEN + c]);
        if (y > 0)
            for (int j = 0; j < OUT; j++) out[j] += output(output_grads, n, j) * y;
    }
    for (int n = 0; n < count; n++) {
        const real_t v = norm.scale * norm.rsq * (of_y(n) - sum / count - norm.z(h[n * HIDDEN + c]) * product / count);
        in[x[n].piles[0]] += v, in[8 + x[n].piles[1]] += v;
    }
    g[SCALE + c] = product, g[OFFSET + c] = sum;
    for (int i = 0; i < INPUTS; i++) g[W1 + c * INPUTS + i] = in[i];
    for (int j = 0; j < OUT; j++) g[W2 + j * HIDDEN + c] = out[j];
    if (c >= OUT) return;
    real_t offset = 0;
    for (int n = 0; n < count; n++) offset += output(output_grads, n, c);
    g[B2 + c] = offset;
}
}  // namespace nim

struct NimNetwork {
    static constexpr int STATISTICS = nim::HIDDEN;
    static std::vector<Param> params() {
        using namespace nim;
        return {{"hidden.w", W1, {HIDDEN, INPUTS}, 0.7f},
                {"norm.scale", SCALE, {HIDDEN}, 0, 1, false},
                {"norm.offset", OFFSET, {HIDDEN}, 0, 0, false},
                {"out.w", W2, {OUT, HIDDEN}, 0.18f},
                {"out.b", B2, {OUT}, 0, 0, false}};
    }

    explicit NimNetwork(int batch) : h(device<compute_t>(size_t(batch) * nim::HIDDEN)), pointers(device<real_t*>(3)) {}

    void forward(Mode mode, const real_t* weights, Statistics s, const Nim::Input* x, int count, real_t* const* outputs) {
        LAUNCH(1, nim::HIDDEN, nim::k_hidden, x, count, weights, mode == Mode::TRAIN, s, h);
        used = s;
        if (!outputs) return;
        to_device(pointers, const_cast<real_t**>(outputs), 3);
        LAUNCH(count, nim::OUT, nim::k_outputs, h, weights, s, pointers);
    }
    void backward(const real_t* weights, const Nim::Input* x, int count, const real_t* const* output_grads, real_t* grads) {
        to_device(pointers, const_cast<real_t**>(output_grads), 3);
        LAUNCH(1, nim::HIDDEN, nim::k_back, x, count, h, weights, used, pointers, grads);
    }

  private:
    compute_t* h;
    real_t** pointers;  // the heads' arrays
    Statistics used{};
};
static_assert(NetworkLike<NimNetwork, Nim>);
static_assert(HeadLike<Length, Nim> && !HasValue<Length> && HasValue<Value<Nim>>);
