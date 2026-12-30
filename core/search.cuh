// AlphaZero's search of many games at once, their positions evaluated together on the GPU. The
// rules of the search are in search_tree.h.
#pragma once
#include <vector>

#include "clock.h"
#include "endgame.h"
#include "gpu.h"
#include "heads.cuh"
#include "network.h"
#include "search_cache.h"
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
                tree.outcome = [](const typename G::State& end, int player) { return Head::outcome(end, player); }, tree.most = Head::MOST;
        h++;
    };
    (one.template operator()<H>(), ...);
}

#ifdef __CUDACC__
constexpr int ANSWER_LANES = 32;  // a warp a position, so its reads and writes of logits coalesce
#else
constexpr int ANSWER_LANES = 1;
#endif

// ANSWER_LANES threads a position. `value` is the output of head `value_head`
template <class G, class... H>
__global__ void k_answers(Heads<H...>, int value_head, const real_t* policy, const real_t* value, int count,
                          Evaluation<G>* answers) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int n = tid / ANSWER_LANES, lane = tid % ANSWER_LANES;
    if (n >= count) return;
    for (int a = lane; a < G::ACTIONS; a += ANSWER_LANES)
        answers[n].logits[a] = float(policy[size_t(n) * G::ACTIONS + a]);
    if (lane) return;
    int h = 0;
    auto one = [&]<class Head>() {
        if constexpr (HasValue<Head>)
            if (h == value_head) answers[n].value = float(Head::value(value + size_t(n) * Head::OUTPUTS));
        h++;
    };
    (one.template operator()<H>(), ...);
}

// Games are searched in groups of up to `batch`, whose positions are evaluated together. There are two at
// least, as the CPU searches one while the GPU evaluates another
inline int group_count(int games, int batch) { return std::max(2, blocks_of(games, batch)); }
inline int group_size(int games, int batch) { return blocks_of(games, group_count(games, batch)); }

template <GameLike G, NetworkLike<G> N, class H, Endgame<G> E = NoEndgame>
class Search {
  public:
    E endgame;  // which leaves are solved. May change between searches
    // Batches are never filled up to less than `batch`: a game's searches then have the same bits however many others
    // go on beside it, as other sizes can round otherwise. Slower only while few games are left
    bool whole_batches = false;

    // `batch` is the most positions evaluated together. The value comes from head `value_head`, which must have one (HasValue)
    Search(int games, int batch, int value_head, uint64_t seed, int threads = cpus())
        : threads(threads), leaves(this->threads, true), value_head(value_head), trees(games),
          groups(group_count(games, batch)), size(group_size(games, batch)), net(size, Mode::PLAY), known(KNOWN) {
        if (!has_value(H{}, value_head)) fprintf(stderr, "head %d has no value to search by\n", value_head), exit(1);
        Random seeds{seed};
        for (auto& tree : trees) tree.random.state = seeds.next(), set_outcome(tree, H{}, value_head);
        inputs = device<typename G::Input>(size), answers = device<Evaluation<G>>(size);
        for (int h = 0; h < H::COUNT; h++) outputs[h] = device<real_t>(size_t(size) * H::OUTPUTS[h]);
        for (Group& g : groups) {
            CHECK_CUDA(cudaMallocHost(&g.inputs, size * sizeof(*g.inputs)));
            CHECK_CUDA(cudaMallocHost(&g.answers, size * sizeof(*g.answers)));
            CHECK_CUDA(cudaEventCreate(&g.answered));
            g.places.resize(size);
        }
        waits.resize(size), results.resize(size);
    }

    void set_network(const real_t* weights, Statistics statistics) {  // on the GPU; used from now on
        if (weights != this->weights || statistics.mean != this->statistics.mean || statistics.var != this->statistics.var)
            graphs = std::vector<Graph>(32);  // the old ones read the arrays of before
        this->weights = weights, this->statistics = statistics;
        prepare(net, weights);
        forget();
    }
    void start(int game, const typename G::State& position) { trees[game].start(position); }  // forgets the game's tree
    void advance(int game, int action) { trees[game].advance(action); }  // keeps what is below the move
    const SearchTree<G>& tree(int game) const { return trees[game]; }  // for next(), while its game's search is done
    Random& random(int game) { return trees[game].random; }  // the game's own; a saved run keeps it
    // Between two searches: a game's tree, saved or loaded, but for its random numbers, and all of them with those,
    // to be put back later
    void keep(int game, StateFile& file) { trees[game].keep(file); }
    std::vector<SearchTree<G>> copy_trees() {
        std::vector<SearchTree<G>> copy(trees.size());
        threads.each(int(trees.size()), [&](int game) { copy[game] = trees[game]; });
        return copy;
    }
    void put_back(std::vector<SearchTree<G>>&& copy) { trees = std::move(copy); }

    // Searches every game, again and again: next(game, result) takes the result of a game's last
    // search, null at first, and returns the options of its next, or null for none. Between the two
    // it may start or advance the game. It is called on this thread, in an order that is always the
    // same. A game doesn't wait for the slowest of the others, so batches stay nearly full.
    //
    // The same seed, calls and network give the same results, whatever the number of threads
    template <class Next>
    void run(const Next& next) {
        begin(next);
        go_on(next, [] { return false; });
    }
    // The same in two parts. go_on() also returns when pause() is true, which it asks between two steps,
    // and goes on from there when it is called again: the network may be another one by then
    template <class Next>
    void begin(const Next& next) {
        forget();  // a resumed run has none of the answers
        turn = 0;
        for (size_t k = 0; k < groups.size(); k++) {
            Group& g = groups[k];
            g.searches.clear();
            for (int game = int(k) * size; game < std::min(int(k + 1) * size, int(trees.size())); game++)
                if (const SearchOptions* options = next(game, nullptr)) g.searches.push_back({game, options});
            step(g, next);
        }
    }
    template <class Next, class Pause>
    void go_on(const Next& next, const Pause& pause) {
        for (size_t done = 0; done < groups.size(); turn = (turn + 1) % groups.size()) {
            Group& g = groups[turn];
            if (g.searches.empty()) {
                done++;
                continue;
            }
            if (pause()) return;
            const double before = seconds_now();
            while (cudaEventQuery(g.answered) == cudaErrorNotReady)
                if (!threads.help()) std::this_thread::yield();
            CHECK_CUDA(cudaEventSynchronize(g.answered));
            waited += seconds_now() - before;
            if (!g.old) keep_answers(g);
            step(g, next);
            done = 0;
        }
    }

    int64_t evaluated = 0;  // positions, by the network
    int64_t reused = 0;     // those whose answer was known
    int64_t solved = 0;     // and those solved
    double waited = 0;      // seconds until the GPU was done, in which run() only solved leaves
    double held = 0;        // or until leaves were solved, which the GPU may then wait for too
    Threads threads;
    Solves<G, E> leaves;

  private:
    static constexpr int KNOWN = 1 << 20;  // answers kept at most

    struct Searching {
        int game;
        const SearchOptions* begins;  // by these options at the next step; null if it is under way
        typename Solves<G, E>::Ticket solve = nullptr;  // of its leaf, if it waits for that
    };
    enum Wait : char { NOTHING, NETWORK, SOLVER };
    struct Group {
        std::vector<Searching> searches;  // the first `waiting` of them wait for the network, others for a solver
        int waiting;
        std::vector<size_t> places;  // of the answers in `known`
        typename G::Input* inputs;   // each search's leaf. These two in memory the GPU copies from and to by itself
        Evaluation<G>* answers;
        cudaEvent_t answered;
        bool old = false;  // these are the answers of the network of before
    };

    void forget() {  // the answers, those on their way too
        known.forget();
        for (Group& g : groups) g.old = true;
    }

    // Goes on with each of a group's searches until it waits for the network or a solver, or is done. The
    // next of a game whose search is done begins at the next step: a game with only known positions, which
    // never waits, would otherwise run far ahead of the others. Leaves are solved while the other groups have
    // their turns, and a game with one is back at its group's next: when must not depend on the time it took
    template <class Next>
    void step(Group& g, const Next& next) {
        std::atomic<int64_t> found = 0;
        const double before = seconds_now();
        for (const Searching& s : g.searches)
            while (s.solve && !s.solve->done)
                if (!threads.help()) std::this_thread::yield();
        held += seconds_now() - before;
        threads.each(int(g.searches.size()), [&](int i) {
            const Searching& s = g.searches[i];
            SearchTree<G>& tree = trees[s.game];
            if (s.begins) tree.begin(*s.begins);
            else if (s.solve) tree.solved(s.solve->end);
            else tree.evaluated(g.answers[i].value, g.answers[i].logits);
            int hits = 0;
            while ((waits[i] = tree.next_leaf(g.inputs[i]) ? NETWORK : NOTHING)) {
                const typename G::State* leaf = tree.below_root();
                if (leaf && endgame.leaf(*leaf)) {
                    waits[i] = SOLVER;
                    break;
                }
                g.places[i] = known.place(g.inputs[i]);
                const Evaluation<G>* answer = known.find(g.places[i], g.inputs[i]);
                if (!answer) break;
                tree.evaluated(answer->value, answer->logits), hits++;
            }
            if (hits) found += hits;
            if (!waits[i]) results[i] = tree.result();
        });
        reused += found;
        // each game has one leaf at a time, so its search doesn't depend on the others
        std::vector<Searching> others;
        g.waiting = 0;
        for (int i = 0; i < int(g.searches.size()); i++) {
            const int game = g.searches[i].game;
            if (waits[i] == SOLVER) {
                others.push_back({game, nullptr, leaves.ask(*trees[game].below_root())}), solved++;
            } else if (waits[i]) {
                g.inputs[g.waiting] = g.inputs[i], g.places[g.waiting] = g.places[i];
                g.searches[g.waiting++] = {game, nullptr};
            } else if (const SearchOptions* options = next(game, &results[i])) others.push_back({game, options});
        }
        g.searches.resize(g.waiting);
        g.searches.insert(g.searches.end(), others.begin(), others.end());
        if (g.waiting) evaluate(g);
    }

    // Each part of the cache is written by one thread, in the batch's order: of two positions with
    // the same place the same one stays every time
    void keep_answers(const Group& g) {
        constexpr int PARTS = 16;
        threads.each(PARTS, [&](int part) {
            for (int i = 0; i < g.waiting; i++)
                if (g.places[i] % PARTS == size_t(part)) known.put(g.places[i], g.inputs[i], g.answers[i]);
        }, 1);
    }

    void evaluate(Group& g) {  // doesn't wait
        // Filled up to all of `size`, or to a half of it, a quarter and so on, with whatever `inputs` had there:
        // for other counts cuBLAS can take kernels so slow that fewer positions take longer. On an L40S 456 to
        // 511 boards of Othello's 12x128 take 1.41 to 1.49 ms, and 512 take 1.13
        int halved = 0;
        while (Graph::REPLAYS && !whole_batches && size >> (halved + 1) >= g.waiting) halved++;
        const int count = Graph::REPLAYS ? size >> halved : g.waiting;
        evaluated += g.waiting, g.old = false;
        const GpuWork work;
        CHECK_CUDA(cudaMemcpyAsync(inputs, g.inputs, g.waiting * sizeof(*inputs), cudaMemcpyHostToDevice, stream()));
        graphs[halved].run(inputs, [&] {
            net.forward(Mode::PLAY, weights, statistics, inputs, count, outputs);
            LAUNCH(blocks_of(count * ANSWER_LANES, 256), 256, (k_answers<G>), H{}, value_head, outputs[0],
                   outputs[value_head], count, answers);
        });
        CHECK_CUDA(cudaMemcpyAsync(g.answers, answers, g.waiting * sizeof(*answers), cudaMemcpyDeviceToHost, stream()));
        CHECK_CUDA(cudaEventRecord(g.answered, stream()));
    }

    const int value_head;
    std::vector<SearchTree<G>> trees;
    std::vector<Group> groups;
    const int size;   // of a group, in games
    size_t turn = 0;  // the group that go_on() goes on with
    N net;
    std::vector<Graph> graphs;  // of an evaluation of `size` positions, of half as many, and so on
    AnswerCache<typename G::Input, Evaluation<G>> known;
    const real_t* weights = nullptr;
    Statistics statistics{};
    std::vector<Wait> waits;  // of the group being searched, as the results
    std::vector<SearchResult<G>> results;
    typename G::Input* inputs;  // on the GPU, as the next two
    real_t* outputs[H::COUNT];
    Evaluation<G>* answers;
};
