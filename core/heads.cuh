// Heads: what a network's outputs mean, and the loss each learns by. A game lists its own:
//
//     using GameHeads = Heads<Policy<Othello>, Margin>;
//
// The core's are below. A game's own are structs like them, in its folder.
#pragma once
#include <concepts>

#include "game.h"
#include "gpu.h"
#include "setting.h"

// clang-format off
template <class H, class G>
concept HeadLike = requires(const real_t* out, const Sample<G>& sample, real_t* grad) {
    { H::NAME } -> std::convertible_to<const char*>;  // in the settings and the metrics
    { H::OUTPUTS } -> std::convertible_to<int>;       // numbers the network gives a position
    // one position's loss, and its gradient for each output. Runs on the GPU
    { H::loss(out, sample, grad) } -> std::same_as<real_t>;
};
// a head the search can take a position's value from, for the player to move: from -1 to 1, unless
// the head has outcome() too
template <class H>
concept HasValue = requires(const real_t* out) { { H::value(out) } -> std::same_as<real_t>; };
// A head whose value is in other units, such as points. `static float outcome(const State& end, int
// player)`, on the CPU, says what a game that is over was worth to a player in them: minus what it
// was to the other. `static constexpr float MOST` is the most that can be. The search takes these in the
// place of G::result, and needs a value_scale. And `static float as_result(float value)`, on the CPU, is
// what a value says of the result: from -1 to 1
template <class H>
concept HasOutcome = requires { H::outcome, H::MOST; };
// A head that says how far its output for a position is from what it learns, in its own units. The mean
// over the positions trained on is the metric <NAME>_error
template <class H, class G>
concept HasError = requires(const real_t* out, const Sample<G>& s) { { H::error(out, s) } -> std::same_as<real_t>; };
// A head whose loss has settings of its own, in a struct Options of numbers with a list() and an ==. It has
// loss(out, sample, options, grad) too, and the shorter one is by the defaults. What depends on where self-play
// finds outcomes, it takes from the run's `endgame` (endgame.h) in know(endgame), if it has that
template <class H>
concept HasOptions = requires(typename H::Options& options) {
    { options.list() } -> std::same_as<std::vector<Setting>>;
    { options == options } -> std::same_as<bool>;
};
// clang-format on

// The options of all of a list's heads
template <class H>
struct OptionsOf {
    bool operator==(const OptionsOf&) const = default;
};
template <HasOptions H>
struct OptionsOf<H> {
    typename H::Options options;
    bool operator==(const OptionsOf&) const = default;
};
template <class... H>
struct HeadOptions : OptionsOf<H>... {
    bool operator==(const HeadOptions&) const = default;
    std::vector<Setting> list() {
        std::vector<Setting> all;
        each([&](auto& options) {
            for (const Setting& s : options.list()) all.push_back(s);
        });
        return all;
    }
    template <class E>
    void know(const E& endgame) {
        each([&](auto& options) {
            if constexpr (requires { options.know(endgame); }) options.know(endgame);
        });
    }

  private:
    template <class F>
    void each(F f) {
        auto one = [&]<class Head>() {
            if constexpr (HasOptions<Head>) f(static_cast<OptionsOf<Head>&>(*this).options);
        };
        (one.template operator()<H>(), ...);
    }
};

// Cross-entropy with the search's visits, over the legal moves. A game's first head is its policy.
template <GameLike G>
struct Policy {
    static constexpr const char* NAME = "policy";
    static constexpr int OUTPUTS = G::ACTIONS;
    __device__ static real_t loss(const real_t* logits, const Sample<G>& s, real_t* grad) {
        real_t most = -INFINITY, total = 0, loss = 0;
        for (int a = 0; a < OUTPUTS; a++)
            if (s.is_legal(a)) most = fmax(most, logits[a]);
        for (int a = 0; a < OUTPUTS; a++)
            if (s.is_legal(a)) total += exp(logits[a] - most);
        for (int a = 0; a < OUTPUTS; a++) {
            grad[a] = 0;
            if (!s.is_legal(a)) continue;
            loss -= s.policy[a] * (logits[a] - most - log(total));
            grad[a] = exp(logits[a] - most) / total - s.policy[a];
        }
        return loss;
    }
};

// Half the squared error of tanh(output) from the game's result.
template <GameLike G>
struct Value {
    static constexpr const char* NAME = "value";
    static constexpr int OUTPUTS = 1;
    HD static real_t value(const real_t* out) { return tanh(*out); }
    __device__ static real_t loss(const real_t* out, const Sample<G>& s, real_t* grad) {
        const real_t v = value(out), off = v - s.result;
        *grad = off * (1 - v * v);
        return off * off / 2;
    }
};

template <class... H>
struct Heads {
    static constexpr int COUNT = sizeof...(H);
    static constexpr const char* NAMES[] = {H::NAME...};
    static constexpr int OUTPUTS[] = {H::OUTPUTS...};
    using Options = HeadOptions<H...>;
};
template <class G, class... H>
constexpr bool has_error(Heads<H...>, int head) {
    const bool each[] = {HasError<H, G>...};
    return each[head];
}

// what a value of head `head` says of the result, from -1 to 1
template <class... H>
float as_result(Heads<H...>, int head, float value) {
    int h = 0;
    auto one = [&]<class Head>() {
        if constexpr (HasOutcome<Head>)
            if (h == head) value = Head::as_result(value);
        h++;
    };
    (one.template operator()<H>(), ...);
    return value;
}

// Position n's loss under each head, to losses[n, head], and the gradients of the batch's mean
// loss, each head's times its weight, to grads[head][n]. Without `options`, by the defaults
template <class G, class... H>
__global__ void k_head_losses(const Sample<G>* samples, int count, Heads<H...>, const real_t* const* outputs,
                              const real_t* weights, real_t* const* grads, real_t* losses,
                              const HeadOptions<H...>* options = nullptr) {
    const int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= count) return;
    int h = 0;
    auto one = [&]<class Head>() {
        real_t* grad = grads[h] + size_t(n) * Head::OUTPUTS;
        const real_t* out = outputs[h] + size_t(n) * Head::OUTPUTS;
        real_t& loss = losses[size_t(n) * sizeof...(H) + h];
        if constexpr (HasOptions<Head>)
            loss = options ? Head::loss(out, samples[n], static_cast<const OptionsOf<Head>*>(options)->options, grad)
                           : Head::loss(out, samples[n], grad);
        else loss = Head::loss(out, samples[n], grad);
        for (int i = 0; i < Head::OUTPUTS; i++) grad[i] *= weights[h] / count;
        h++;
    };
    (one.template operator()<H>(), ...);
}
