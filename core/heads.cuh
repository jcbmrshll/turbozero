// Heads: what a network's outputs mean, and the loss each learns by. A game lists its own:
//
//     using GameHeads = Heads<Policy<Othello>, Margin>;
//
// The core's are below. A game's own are structs like them, in its folder.
#pragma once
#include <concepts>

#include "game.h"
#include "gpu.h"

// clang-format off
template <class H, class G>
concept HeadLike = requires(const real_t* out, const Sample<G>& sample, real_t* grad) {
    { H::NAME } -> std::convertible_to<const char*>;  // in the settings and the metrics
    { H::OUTPUTS } -> std::convertible_to<int>;       // numbers the network gives a position
    // one position's loss, and its gradient for each output. Runs on the GPU
    { H::loss(out, sample, grad) } -> std::same_as<real_t>;
};
// A head that can learn a share of what the search thought of a position (Sample::search_value), and the rest
// from the outcome: its loss takes the share too, 0 if the search's value isn't known
template <class H, class G>
concept LearnsSearch = requires(const real_t* out, const Sample<G>& sample, real_t* grad, real_t share) {
    { H::loss(out, sample, grad, share) } -> std::same_as<real_t>;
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
// clang-format on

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

// How much of what such heads learn is the search's value: none up to `none_to` moves before the outcome was
// known, `most` from `most_from` moves on, and in between in proportion. The outcome has the luck of the moves
// in between, which the search's value hasn't, and close to a solve there is none
struct SearchShare {
    float most = 0;
    int none_to = 6, most_from = 14;
    bool operator==(const SearchShare&) const = default;
    HD real_t of(int moves, float search_value) const {
        if (!most || moves <= none_to || search_value != search_value) return 0;
        return moves >= most_from ? most : most * real_t(moves - none_to) / (most_from - none_to);
    }
};

template <class... H>
struct Heads {
    static constexpr int COUNT = sizeof...(H);
    static constexpr const char* NAMES[] = {H::NAME...};
    static constexpr int OUTPUTS[] = {H::OUTPUTS...};
};
template <class G, class... H>
constexpr bool learns_search(Heads<H...>) { return (LearnsSearch<H, G> || ...); }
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
// loss, each head's times its weight, to grads[head][n]
template <class G, class... H>
__global__ void k_head_losses(const Sample<G>* samples, int count, Heads<H...>, const real_t* const* outputs,
                              const real_t* weights, const SearchShare* share, real_t* const* grads,
                              real_t* losses) {
    const int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= count) return;
    int h = 0;
    auto one = [&]<class Head>() {
        real_t* grad = grads[h] + size_t(n) * Head::OUTPUTS;
        const real_t* out = outputs[h] + size_t(n) * Head::OUTPUTS;
        real_t& loss = losses[size_t(n) * sizeof...(H) + h];
        if constexpr (LearnsSearch<Head, G>)
            loss = Head::loss(out, samples[n], grad, share->of(samples[n].moves_to_outcome, samples[n].search_value));
        else loss = Head::loss(out, samples[n], grad);
        for (int i = 0; i < Head::OUTPUTS; i++) grad[i] *= weights[h] / count;
        h++;
    };
    (one.template operator()<H>(), ...);
}
