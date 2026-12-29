// AlphaZero's search of many games at once, their positions evaluated together on the GPU. The
// rules of the search are in search_tree.h.
#pragma once
#include <chrono>
#include <vector>

#include "gpu.h"
#include "heads.cuh"
#include "network.h"
#include "search_threads.h"
#include "search_tree.h"

template <GameLike G>
struct Evaluation {  // the network's, for one position
    float value, logits[G::ACTIONS];
};

template <class... H>
constexpr bool has_value(Heads<H...>, int head) {
    const bool each[] = {HasValue<H>...};
    return head >= 0 && head < int(sizeof...(H)) && each[head];
}

// the first head the search can take a position's value from
template <class... H>
constexpr int value_head(Heads<H...>) {
    int h = 0;
    (void)((HasValue<H> || (h++, false)) || ...);
    return h;
}

// the tree's values are head `head`'s: those of games that are over too, if it has them
template <GameLike G, class... H>
void set_outcome(SearchTree<G>& tree, Heads<H...>, int head) {
    int h = 0;
    auto one = [&]<class Head>() {
        if constexpr (HasOutcome<Head>)
            if (h == head)
                tree.outcome = [](const typename G::State& end, int player) { return Head::outcome(end, player); };
        h++;
    };
    (one.template operator()<H>(), ...);
}

// a thread a position. `value` is the output of head `value_head`
template <class G, class... H>
__global__ void k_answers(Heads<H...>, int value_head, const real_t* policy, const real_t* value, int count,
                          Evaluation<G>* answers) {
    const int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= count) return;
    for (int a = 0; a < G::ACTIONS; a++) answers[n].logits[a] = float(policy[size_t(n) * G::ACTIONS + a]);
    int h = 0;
    auto one = [&]<class Head>() {
        if constexpr (HasValue<Head>)
            if (h == value_head) answers[n].value = float(Head::value(value + size_t(n) * Head::OUTPUTS));
        h++;
    };
    (one.template operator()<H>(), ...);
}

template <GameLike G, NetworkLike<G> N, class H>
class Search {
  public:
    // the value comes from head `value_head`, which must have one (HasValue)
    Search(int games, int value_head, uint64_t seed, int threads = cpus())
        : value_head(value_head), trees(games), threads(threads), net((games + 1) / 2, Mode::PLAY) {
        if (!has_value(H{}, value_head)) fprintf(stderr, "head %d has no value to search by\n", value_head), exit(1);
        Random seeds{seed};
        for (auto& tree : trees) tree.random.state = seeds.next(), set_outcome(tree, H{}, value_head);
        const int half = (games + 1) / 2;
        inputs = device<typename G::Input>(half), answers = device<Evaluation<G>>(half);
        for (int h = 0; h < H::COUNT; h++) outputs[h] = device<real_t>(size_t(half) * H::OUTPUTS[h]);
        for (Batch& b : batches) {
            CHECK_CUDA(cudaMallocHost(&b.inputs, half * sizeof(*b.inputs)));
            CHECK_CUDA(cudaMallocHost(&b.answers, half * sizeof(*b.answers)));
            CHECK_CUDA(cudaEventCreate(&b.answered));
            b.waiting.resize(half);
        }
    }

    void set_network(const real_t* weights, Statistics statistics) {  // on the GPU; used from now on
        this->weights = weights, this->statistics = statistics;
    }
    void start(int game, const typename G::State& position) { trees[game].start(position); }  // forgets the game's tree
    void advance(int game, int action) { trees[game].advance(action); }  // keeps what is below the move
    Random& random(int game) { return trees[game].random; }  // the game's own; a saved run keeps it

    // Searches games[i] by options[i]; results in the same order. The same seed, calls and network
    // give the same results, whatever the number of threads
    void run(const std::vector<int>& games, const std::vector<SearchOptions>& options,
             std::vector<SearchResult<G>>& results) {
        results.resize(games.size());
        // two batches take turns: the GPU evaluates one while the CPU searches the other's games
        for (Batch& b : batches) b.searches.clear();
        for (size_t i = 0; i < games.size(); i++) batches[i >= (games.size() + 1) / 2].searches.push_back(int(i));
        for (bool first = true; !batches[0].searches.empty() || !batches[1].searches.empty(); first = false)
            for (Batch& b : batches) {
                if (b.searches.empty()) continue;
                const auto before = std::chrono::steady_clock::now();
                if (!first) CHECK_CUDA(cudaEventSynchronize(b.answered));
                waited += std::chrono::duration<double>(std::chrono::steady_clock::now() - before).count();
                threads.each(int(b.searches.size()), [&](int i) {
                    const int s = b.searches[i];
                    SearchTree<G>& tree = trees[games[s]];
                    if (first) tree.begin(options[s]);
                    else tree.evaluated(b.answers[i].value, b.answers[i].logits);
                    b.waiting[i] = tree.next_leaf(b.inputs[i]);
                    if (!b.waiting[i]) results[s] = tree.result();
                });
                // each game has one leaf at a time, so its search doesn't depend on the others
                int count = 0;
                for (size_t i = 0; i < b.searches.size(); i++)
                    if (b.waiting[i]) b.inputs[count] = b.inputs[i], b.searches[count++] = b.searches[i];
                b.searches.resize(count);
                if (count) evaluate(b, count), evaluated += count;
            }
    }

    int64_t evaluated = 0;  // positions, by the network
    double waited = 0;      // seconds in which run() had nothing to do until the GPU was done

  private:
    struct Batch {
        std::vector<int> searches;  // whose leaves these are, as indices of `games`
        std::vector<char> waiting;
        typename G::Input* inputs;  // these two in memory the GPU copies from and to by itself
        Evaluation<G>* answers;
        cudaEvent_t answered;
    };

    void evaluate(Batch& b, int count) {  // doesn't wait
        CHECK_CUDA(cudaMemcpyAsync(inputs, b.inputs, count * sizeof(*inputs), cudaMemcpyHostToDevice));
        net.forward(Mode::PLAY, weights, statistics, inputs, count, outputs);
        LAUNCH(blocks_of(count, 256), 256, (k_answers<G>), H{}, value_head, outputs[0], outputs[value_head], count,
               answers);
        CHECK_CUDA(cudaMemcpyAsync(b.answers, answers, count * sizeof(*answers), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaEventRecord(b.answered));
    }

    const int value_head;
    std::vector<SearchTree<G>> trees;
    Threads threads;
    N net;
    const real_t* weights = nullptr;
    Statistics statistics{};
    Batch batches[2];
    typename G::Input* inputs;  // on the GPU, as the next two
    real_t* outputs[H::COUNT];
    Evaluation<G>* answers;
};
