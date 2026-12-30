// One game's tree and the rules of its search, on the CPU: ideas about search go here. search.cuh
// searches many trees at once and has their positions evaluated.
#pragma once
#include <algorithm>
#include <cmath>
#include <random>
#include <span>
#include <vector>

#include "game.h"

struct SearchOptions {
    int visits = 128;             // more of them, on top of those kept from the last move
    float noise = 0;              // the share of Dirichlet noise in the root's priors
    float noise_alpha = 0.3f;
    float prior_temperature = 1;  // the policy's logits are divided by it
    // For values of any size: a move is scored by tanh((its value - the position's) / value_scale),
    // in the place of its value. 0: by its value, which is from -1 to 1
    float value_scale = 0;
};

template <GameLike G>
struct SearchResult {
    int visits[G::ACTIONS];
    float value;  // the root's, for the player to move
};

// A search is begin(), then evaluated() after each next_leaf() that is true.
//
// What is certain counts more than an average. Where a game is over or solved its value is proven, and a
// position's is once its moves' are: each node has bounds, by minimax. Averages keep within them, a position
// with a proven value isn't searched below, and a move that can't be better than what another is proven to
// give gets no more visits. At the root it does: there the visits are what the policy learns
template <GameLike G>
class SearchTree {
  public:
    Random random;
    // what a game that is over was worth to a player, in the units of the network's values
    float (*outcome)(const typename G::State& end, int player) =
        [](const typename G::State& end, int player) { return G::result(end, player); };

    void start(const typename G::State& position) {
        nodes.assign(1, {position, 0, 0});
        edges.clear();
        root = root_visits = 0;
        path.clear(), leaf = 0;
        if (G::over(position)) prove();
    }

    void advance(int action) {
        typename G::State position = nodes[root].state;
        G::play(position, action);
        for (const Edge& e : edges_of(nodes[root]))
            if (e.action == action && e.child) {
                if (G::over(nodes[e.child].state) != G::over(position)) break;  // a solved one
                root = e.child, root_visits = 1, root_mean = -e.mean, root_value = -e.value;
                // without the visits that ended here, at a proven value
                for (const Edge& below : edges_of(nodes[root])) root_visits += below.visits;
                return;
            }
        start(position);
    }

    // A kept tree keeps its evaluations, the root's too: only the root's noise is new
    void begin(const SearchOptions& search) {
        options = search, left = search.visits;
        if (root) forget_all_but_root();
        if (nodes[0].count) set_root_priors();
    }

    // Searches on until the network is needed, for the position `input`; false once the search is
    // done. A root without an evaluation takes one more than `visits`
    bool next_leaf(typename G::Input& input) {
        if (!root_visits && !G::over(nodes[0].state)) {
            path.clear(), leaf = 0;
            input = G::input(nodes[0].state);
            return true;
        }
        while (left > 0) {
            left--;
            if (!descend()) {
                input = G::input(nodes[leaf].state);
                return true;
            }
            back_up(nodes[leaf].lower);
        }
        return false;
    }

    // the last leaf's position, or null if it is the root
    const typename G::State* below_root() const { return path.empty() ? nullptr : &nodes[leaf].state; }
    // The last leaf was solved: `end` is a game that is over, and takes the position's place in the tree
    void solved(const typename G::State& end) { nodes[leaf].state = end, prove(), back_up(nodes[leaf].lower); }

    // the network's answer for the last leaf: its value for the player to move, the policy's logits
    void evaluated(float value, const float* logits) {
        Node& node = nodes[leaf];
        node.first = int(edges.size());
        float most = -INFINITY, total = 0;
        for (int a = 0; a < G::ACTIONS; a++)
            if (G::legal(node.state, a)) {
                edges.push_back({logits[a] / options.prior_temperature, 0, UNVISITED, 0, 0, uint8_t(a), false});
                most = std::max(most, edges.back().prior);
            }
        node.count = int(edges.size()) - node.first;
        for (Edge& e : edges_of(node)) total += e.prior = std::exp(e.prior - most);
        for (Edge& e : edges_of(node)) e.prior /= total;
        if (!leaf) set_root_priors();
        back_up(value);
    }

    SearchResult<G> result() {
        SearchResult<G> r{{}, root_value};
        for (const Edge& e : edges_of(nodes[root])) r.visits[e.action] = e.visits;
        return r;
    }

    const std::vector<float>& priors() const { return root_priors; }  // the root's legal moves', noise and all

  private:
    // AlphaZero's constants. A move without visits counts as a loss, or with a value_scale as
    // infinitely worse than the position: both score 0
    static constexpr float C_INIT = 1.25f, C_BASE = 19652, UNVISITED = -1;

    struct Edge {     // a move
        float prior;
        float mean;   // of its visits' values, for the player who makes it
        float value;  // the same, but within what is proven
        int visits;
        int child;    // a node, or 0 before the first visit
        uint8_t action;
        bool closed;  // another is proven to be at least as good
    };
    static_assert(G::ACTIONS <= 256);
    struct Node {     // a position; its edges are edges[first] on, none if the game is over
        typename G::State state;
        int first, count;
        float lower = -INFINITY, upper = INFINITY;  // what its value is proven to be within, for its player to move
        bool proven() const { return lower == upper; }
    };
    std::span<Edge> edges_of(const Node& node) { return {edges.data() + node.first, size_t(node.count)}; }

    // The move with the highest PUCT score, ties broken at random. `visits` are the node's, its own
    // evaluation and its moves', and `value` their mean for the player to move
    Edge& choose(const Node& node, int visits, float value) {
        const float explore = (C_INIT + std::log((visits + C_BASE + 1) / C_BASE)) * std::sqrt(float(visits));
        float most = -INFINITY;
        int best = 0, ties = 0;
        for (int i = 0; i < node.count; i++) {
            const Edge& e = edges[node.first + i];
            if (e.closed && &node != nodes.data()) continue;
            const float prior = &node == nodes.data() ? root_priors[i] : e.prior;
            const bool scaled = options.value_scale && e.visits;
            const float worth = scaled ? std::tanh((e.value - value) / options.value_scale) : e.value;
            const float score = (worth + 1) / 2 + explore * prior / (e.visits + 1);
            if (score > most) most = score, best = i, ties = 1;
            else if (score == most && !random.below(++ties)) best = i;
        }
        return edges[node.first + best];
    }

    // Walks from the root to `leaf`, a new node or one whose value is proven; true if it is
    bool descend() {
        path.clear(), leaf = 0;
        float value = root_value;
        for (int visits = root_visits; nodes[leaf].count && !(leaf && nodes[leaf].proven());) {
            Edge& e = choose(nodes[leaf], visits, value);
            path.push_back(int(&e - edges.data()));
            visits = e.visits, value = -e.value;
            if (!e.child) {
                e.child = int(nodes.size());
                nodes.push_back({nodes[leaf].state, 0, 0});
                leaf = e.child;
                G::play(nodes[leaf].state, e.action);
                if (!G::over(nodes[leaf].state)) return false;
                prove();
                return true;
            }
            leaf = e.child;
        }
        return true;
    }

    // The leaf is a game that is over: that proves its value, and may tighten the bounds of those above it. Its
    // player to move is by the path, as the end of a solved leaf may have another. The players take turns
    void prove() {
        Node& end = nodes[leaf];
        end.lower = end.upper = outcome(end.state, G::player(nodes[0].state) ^ (path.size() & 1));
        for (size_t i = path.size(); i--;) {
            Node& node = nodes[i ? edges[path[i - 1]].child : 0];
            float lower = -INFINITY, upper = -INFINITY;
            for (const Edge& e : edges_of(node)) {
                lower = std::max(lower, e.child ? -nodes[e.child].upper : -INFINITY);
                upper = std::max(upper, e.child ? -nodes[e.child].lower : INFINITY);
            }
            for (Edge& e : edges_of(node))
                if (e.child) {
                    const float least = -nodes[e.child].upper, most = -nodes[e.child].lower;
                    e.closed = most < lower || (most == lower && least < lower);
                }
            if (lower == node.lower && upper == node.upper) return;
            node.lower = lower, node.upper = upper;
        }
    }

    // A visit to `leaf` found `value` for its player to move. Where that, or what it proved, moves a mean by
    // more or less because of its bounds, those above it move as much
    void back_up(float value) {
        auto add = [&](float& mean, float& held, int& visits, float lower, float upper) {
            const float before = visits ? (held - mean) * visits : 0;
            mean = (mean * visits + value) / (visits + 1);
            visits++;
            held = std::clamp(mean, lower, upper);
            value += (held - mean) * visits - before;
        };
        for (size_t i = path.size(); i--;) {
            Edge& e = edges[path[i]];
            value = -value;
            add(e.mean, e.value, e.visits, -nodes[e.child].upper, -nodes[e.child].lower);
        }
        add(root_mean, root_value, root_visits, nodes[0].lower, nodes[0].upper);
    }

    void set_root_priors() {
        root_priors.clear();
        for (const Edge& e : edges_of(nodes[0])) root_priors.push_back(e.prior);
        if (!options.noise) return;
        struct Bits {  // `random`, as the standard library takes it
            using result_type = uint64_t;
            Random& random;
            static constexpr result_type min() { return 0; }
            static constexpr result_type max() { return ~result_type(0); }
            result_type operator()() { return random.next(); }
        } bits{random};
        // draws from a gamma distribution, divided by their sum, are one from Dirichlet's
        std::gamma_distribution<double> gamma(options.noise_alpha);
        std::vector<double> draws;
        double total = 0;
        for (size_t i = 0; i < root_priors.size(); i++) draws.push_back(gamma(bits)), total += draws.back();
        for (size_t i = 0; i < root_priors.size(); i++)
            root_priors[i] = (1 - options.noise) * root_priors[i] + options.noise * float(draws[i] / total);
    }

    // Moves the root's subtree to the front of the arrays. A node comes after its parent, and the
    // edges of both in the same order, so nothing is overwritten before it has moved
    void forget_all_but_root() {
        std::vector<int> edge_to(nodes.size(), -1);  // of each node below the root, where it is now
        int kept = 0, kept_edges = 0;
        for (int i = root; i < int(nodes.size()); i++) {
            if (i != root && edge_to[i] < 0) continue;
            if (i != root) edges[edge_to[i]].child = kept;
            Node node = nodes[i];
            for (const Edge& e : edges_of(node)) {
                if (e.child) edge_to[e.child] = kept_edges;
                edges[kept_edges++] = e;
            }
            node.first = kept_edges - node.count;
            nodes[kept++] = node;
        }
        nodes.resize(kept), edges.resize(kept_edges);
        root = 0;
    }

    std::vector<Node> nodes;  // the root at 0 during a search
    std::vector<Edge> edges;
    std::vector<float> root_priors;
    int root = 0, root_visits = 0;
    float root_mean = 0, root_value = 0;  // as an edge's
    SearchOptions options;
    int left = 0;           // visits still to make
    std::vector<int> path;  // the edges from the root to `leaf`
    int leaf = 0;
};
