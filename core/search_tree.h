// One game's tree and the rules of its search, on the CPU: ideas about search go here. search.cuh
// searches many trees at once and has their positions evaluated.
#pragma once
#include <algorithm>
#include <bit>
#include <cfloat>
#include <cmath>
#include <queue>
#include <random>
#include <span>
#include <tuple>
#include <utility>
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
    // Goes on with the last search, whose root it is still: no new noise is drawn. A search cut in two like this
    // is the same as an unbroken one, visit for visit, and what it had found by then can be looked at
    bool goes_on = false;
};

template <GameLike G>
struct SearchResult {
    int visits[G::ACTIONS];
    float value;        // the root's, for the player to move
    float raw_value;    // the network's own value at the root
    float loss, shift;  // Q(best) - Q(raw_top) and |value - raw_value|; 0 when proven
    float policy_kl;    // KL(visits || prior) with 1e-3 uniform spread on prior
    uint8_t raw_top_action, best_action;
    bool proven;
};

// A search is begin(), then evaluated() or solved() after each next_leaf() that is true.
//
// Its rules are those of donnager's search, visit for visit. These aren't AlphaZero's:
//
// - Where a game's moves can lead to one position in several ways (HasPositions), it is one node, with all its
//   visits. A move's visits are those that went through it, and its value is the mean of its node's, over all of them.
// - A visit updates the moves on its path. The other moves that lead to a node on it learn of the new value from
//   time to time, and those above them if it changes theirs by enough: see back_up().
// - What is certain counts more than a mean. Where a game is over or solved its value is proven, and a position's is
//   once its moves' are: each node has bounds, by minimax. Values keep within them, a proven position isn't
//   searched below, and a move that can't be better than what another is proven to give gets no more visits. At
//   the root it does: there the visits are what the policy learns.
// - All that was searched stays, for the whole game, as long as the game can still come to it.
template <GameLike G>
class SearchTree {
  public:
    Random random;
    // what a game that is over was worth to a player, in the units of the network's values, and the most it can be
    float (*outcome)(const typename G::State& end, int player) =
        [](const typename G::State& end, int player) { return G::result(end, player); };
    float most = 1;

    void start(const typename G::State& position) {
        nodes.clear(), edges.clear(), links.clear(), table.assign(64, NONE);
        set_units();
        root = node_of(position, 0), moved = false;
        path.clear(), leaf = root;
    }

    void advance(int action) {
        Edge* taken = nullptr;
        for (Edge& e : edges_of(nodes[root]))
            if (e.action == action) taken = &e;
        if (!taken || taken->child == NONE) {
            typename G::State position = nodes[root].state;
            G::play(position, action);
            const int next = node_of(position, nodes[root].level + 1);
            if (taken) link(root, int(taken - &edges[nodes[root].first]), next);
            root = next;
        } else root = taken->child;
        moved = true;
        // The visits that ended here, as its value was proven, say nothing of its moves: as the root it has
        // its own evaluation's and theirs
        Node& node = nodes[root];
        if (G::over(node.state)) return;
        int own = node.count ? 1 : 0;
        for (const Edge& e : edges_of(node)) own += e.visits;
        if (own < node.visits) node.total = std::llround(double(node.total) * (own / double(node.visits))), node.visits = own;
    }

    // A kept tree keeps its evaluations, the root's too: only the root's noise is new
    void begin(const SearchOptions& search) {
        options = search, left = search.visits;
        if (moved) forget_the_past();
        if (nodes[root].count && !search.goes_on) set_root_priors();
    }

    // Searches on until the network is needed, for the position `input`; false once the search is
    // done. A root without an evaluation takes one more than `visits`
    bool next_leaf(typename G::Input& input) {
        const Node& node = nodes[root];
        path.clear(), leaf = root;
        if (!node.count && !G::over(node.state)) {
            input = G::input(node.state);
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
    // The last leaf was solved: `end` is a game that is over, what perfect play leads to
    void solved(const typename G::State& end) {
        Node& node = nodes[leaf];
        node.lower = node.upper = outcome(end, G::player(node.state));
        back_up(node.lower);
    }

    // the network's answer for the last leaf: its value for the player to move, the policy's logits
    void evaluated(float value, const float* logits) {
        Node& node = nodes[leaf];
        node.first = int(edges.size()), node.first_value = value;
        float highest = -INFINITY, total = 0;
        for (int a = 0; a < G::ACTIONS; a++)
            if (G::legal(node.state, a)) {
                edges.push_back({0, logits[a], NONE, 0, uint8_t(a), false});
                highest = std::max(highest, logits[a]);
            }
        node.count = int(edges.size()) - node.first;
        for (Edge& e : edges_of(node)) total += e.prior = std::exp((e.prior - highest) * (1 / options.prior_temperature));
        for (Edge& e : edges_of(node)) e.prior *= 1 / total;
        if (leaf == root) set_root_priors();
        back_up(value);
    }

    SearchResult<G> result() {
        const Node& node = nodes[root];
        SearchResult<G> r{};
        r.value = node.visits ? float(std::clamp(node.total / (unit * node.visits), double(node.lower), double(node.upper))) : 0;
        r.raw_value = node.first_value;
        r.proven = node.proven();
        const Edge *likeliest = nullptr, *best = nullptr;
        int total_visits = 0;
        for (const Edge& e : edges_of(node)) {
            r.visits[e.action] = e.visits;
            total_visits += e.visits;
            if (!likeliest || e.prior > likeliest->prior) likeliest = &e;
            if (!best || e.visits > best->visits) best = &e;
        }
        if (likeliest) r.raw_top_action = likeliest->action;
        if (best) r.best_action = best->action;
        if (total_visits > 0 && node.count > 0) {
            constexpr double SPREAD = 1e-3;
            double kl = 0;
            for (const Edge& e : edges_of(node)) {
                if (!e.visits) continue;
                const double p = double(e.visits) / total_visits;
                const double q = (1 - SPREAD) * e.prior + SPREAD / node.count;
                kl += p * std::log(p / q);
            }
            r.policy_kl = float(std::max(0.0, kl));
        }
        if (!best || node.proven()) return r;
        r.shift = std::fabs(r.value - node.first_value);
        if (likeliest->visits)
            r.loss = std::max(0.f, mean(best->total, best->visits) - mean(likeliest->total, likeliest->visits));
        return r;
    }

    // What the last search found of each move of its root's, by each(action, visits, value, prior): the value for the
    // player who makes it, NaN without visits, and the prior it was searched by, noise and all
    template <class F>
    void each_move(const F& each) const {
        const Node& node = nodes[root];
        for (int i = 0; i < node.count; i++) {
            const Edge& e = edges[node.first + i];
            each(e.action, e.visits, e.visits ? mean(e.total, e.visits) : NAN, root_priors[i]);
        }
    }
    bool proven() const { return nodes[root].proven(); }  // whether the root's value is certain

    // Saves or loads the tree as it is between two searches. `random` is the caller's to keep
    template <class File>
    void keep(File& file) {
        size_t count[] = {nodes.size(), edges.size(), links.size()};
        if (moved && file.saving) forget_the_past(), keep(file);
        else {
            file("the size of a tree", count, 3);
            nodes.resize(count[0]), edges.resize(count[1]), links.resize(count[2]);
            file("its positions", nodes.data(), count[0]), file("its moves", edges.data(), count[1]);
            file("its links", links.data(), count[2]), file("its root", &root, 1);
            if (file.saving) return;
            for (Node& node : nodes) node.queued = 0;
            set_units(), round = 0, moved = false;
            if constexpr (HasPositions<G>) fill_table(std::bit_ceil(nodes.size() * 4));
        }
    }

    const std::vector<float>& priors() const { return root_priors; }  // the root's legal moves', noise and all
    size_t size() const { return nodes.size(); }                      // positions in the tree
    int visits() const { return nodes[root].visits; }                 // the root's

  private:
    // AlphaZero's constants. A move without visits scores 0, as a loss does
    static constexpr float C_INIT = 1.25f, C_BASE = 19652;
    static constexpr int NONE = -1, GONE = -2;  // GONE: there was one, in a part of the game that is past

    struct Edge {       // a move
        int64_t total;  // its visits times its node's mean when it was last updated, for the player who makes it, in units
        float prior;
        int child;      // a node, or NONE before the first visit
        int visits;
        uint8_t action;
        bool closed;    // another is proven to be at least as good
    };
    static_assert(G::ACTIONS <= 256);
    struct Node {      // a position; its edges are edges[first] on, none before it is evaluated or if it never is
        typename G::State state;
        int64_t total;       // of its visits' values, for its player to move, in units
        int visits;
        int first, count;
        int level;           // grows with every move
        int parent, move;    // the first that led here: the number of its edge among the parent's
        int others;          // the last of the other ones, in `links`
        int queued;          // the last round of updates it was in
        float lower, upper;  // what its value is proven to be within
        float first_value;   // the network's own value, once evaluated
        bool proven() const { return lower == upper; }
    };
    struct Link {
        int parent, move, next;
    };
    struct Step {
        int parent, move, child;
    };
    void set_units() {  // values are summed as whole numbers, so that a sum changed many times is still exact
        unit = std::exp2(std::floor(std::log2(double(1 << 30) / most)));
        enough = std::llround((most > 1 ? most / 3200. : 0.002) * unit);
    }
    std::span<Edge> edges_of(const Node& node) { return {edges.data() + node.first, size_t(node.count)}; }
    Edge& edge(int parent, int move) { return edges[nodes[parent].first + move]; }

    // The node of a position, a new one if there is none. A game that is over is a node of its own each time
    int node_of(const typename G::State& state, int level) {
        const bool over = G::over(state);
        size_t place = 0;
        if constexpr (HasPositions<G>) {
            level = G::level(state);
            if (!over && table[place = place_of(state)] != NONE) return table[place];
        }
        const int made = int(nodes.size());
        const float least = over ? outcome(state, G::player(state)) : -most;
        nodes.push_back({state, 0, 0, 0, 0, level, NONE, 0, NONE, 0, least, over ? least : most, over ? least : 0.f});
        if constexpr (HasPositions<G>)
            if (!over) {
                table[place] = made;
                if (nodes.size() * 2 > table.size()) fill_table(table.size() * 4);
            }
        return made;
    }
    size_t place_of(const typename G::State& state) const {  // in `table`: where its node is, or would be
        const auto key = G::position(state);
        size_t place = hash_of(key) & (table.size() - 1);
        while (table[place] != NONE && !(G::position(nodes[table[place]].state) == key)) place = (place + 1) & (table.size() - 1);
        return place;
    }
    void fill_table(size_t size) {
        table.assign(size, NONE);
        for (int i = 0; i < int(nodes.size()); i++)
            if (!G::over(nodes[i].state)) table[place_of(nodes[i].state)] = i;
    }

    void link(int parent, int move, int child) {
        edge(parent, move).child = child;
        Node& node = nodes[child];
        if (node.parent == NONE) node.parent = parent, node.move = move;
        else links.push_back({parent, move, node.others}), node.others = int(links.size()) - 1;
    }

    // The number of the move with the highest PUCT score, ties broken at random
    int choose(const Node& node) {
        const float visits = float(node.visits);
        const float explore = (C_INIT + std::log((visits + C_BASE + 1) / C_BASE)) * std::sqrt(visits);
        const float value = std::clamp(mean(node.total, node.visits), node.lower, node.upper);
        const bool at_root = &node == &nodes[root];
        float highest = -INFINITY;
        int best = 0, ties = 0;
        for (int i = 0; i < node.count; i++) {
            const Edge& e = edges[node.first + i];
            if (e.closed && !at_root) continue;
            float worth = 0;
            if (e.visits && !options.value_scale) worth = (mean(e.total, e.visits) + 1) * 0.5f;
            else if (e.visits) worth = sigmoid((mean(e.total, e.visits) - value) * (2 / options.value_scale));
            const float score = worth + explore * (at_root ? root_priors[i] : e.prior) / float(e.visits + 1);
            if (score > highest) highest = score, best = i, ties = 1;
            else if (score == highest && !random.below(++ties)) best = i;
        }
        return best;
    }
    float mean(int64_t total, int visits) const { return float(double(total) / unit) / float(visits); }
    static float sigmoid(float x) {
        const float e = std::exp(-std::fabs(x));
        return x >= 0 ? 1 / (1 + e) : e / (1 + e);
    }

    // Walks from the root to `leaf`, a new node or one whose value is proven; true if it is
    bool descend() {
        path.clear(), leaf = root;
        while (nodes[leaf].count && (leaf == root || !nodes[leaf].proven())) {
            const int from = leaf, move = nodes[from].count > 1 ? choose(nodes[from]) : 0;
            if (edge(from, move).child == NONE) {
                typename G::State next = nodes[from].state;
                G::play(next, edge(from, move).action);
                link(from, move, node_of(next, nodes[from].level + 1));
            }
            leaf = edge(from, move).child;
            path.push_back({from, move, leaf});
        }
        return nodes[leaf].proven();
    }

    // A visit to `leaf` found `value` for its player to move. The moves on the path take the new means of their
    // nodes. A node that others lead to as well tells them so at each of its first 16 visits, then at every 2nd, from 32
    // on at every 4th, and so on: 8 times while its visits double
    void back_up(float value) {
        nodes[leaf].total += std::llround(value * unit), nodes[leaf].visits++;
        const bool first = !path.empty() && (nodes[leaf].visits == 1 || !edge(path.back().parent, path.back().move).visits);
        telling.clear();
        for (size_t i = path.size(); i--;) {
            const Step& step = path[i];
            const Node& node = nodes[step.child];
            if (node.others != NONE && (node.visits & (stride(node.visits) - 1)) == 0) telling.push_back(step.child);
            edge(step.parent, step.move).visits++;
            update(step.parent, step.move, step.child);
            nodes[step.parent].visits++;
        }
        round++;
        for (int node : telling) tell_parents(node, false);
        for (int node; (node = next_queued()) != NONE;) tell_parents(node, false);
        if (first && nodes[leaf].proven()) prove(path.back().parent);
    }
    static int stride(int visits) { return 1 << std::max(0, int(std::bit_width(unsigned(visits))) - 4); }

    // a move's total by its node's mean, within what is proven: returns by how much it changed, as its parent's did
    int64_t update(int parent, int move, int child) {
        Edge& e = edge(parent, move);
        if (!e.visits || !nodes[child].visits) return 0;
        const int64_t change = total_of(e.visits, nodes[child]) - e.total;
        e.total += change, nodes[parent].total += change;
        return change;
    }
    int64_t total_of(int visits, const Node& child) const {
        int64_t total = child.total;
        if (child.lower > -most || child.upper < most)
            total = std::clamp<int64_t>(total, child.visits * std::llround(child.lower * unit), child.visits * std::llround(child.upper * unit));
        return visits == child.visits ? -total : -std::llround(double(visits) * double(total) / double(child.visits));
    }

    // Updates the moves that lead to `node`. Those whose own nodes changed by enough are queued to tell theirs, or all of
    // them if `node` has new bounds. Nodes on a level before the root's are past
    void tell_parents(int node, bool bounds) {
        auto tell = [&](int parent, int move) {
            if (parent < 0 || nodes[parent].level < nodes[root].level) return;
            const int64_t change = update(parent, move, node);
            if (bounds || (change && parent != root && (std::abs(change) >= nodes[parent].visits * enough || is_news(parent)))) queue(parent);
        };
        tell(nodes[node].parent, nodes[node].move);
        for (int i = nodes[node].others; i != NONE; i = links[i].next) tell(links[i].parent, links[i].move);
    }
    // whether the first move that led to a node has a mean too far from what the node's is now
    bool is_news(int node) {
        const Node& n = nodes[node];
        if (!n.visits || n.parent < 0 || nodes[n.parent].level < nodes[root].level) return false;
        const Edge& e = edge(n.parent, n.move);
        return e.visits && std::abs(total_of(e.visits, n) - e.total) >= e.visits * enough;
    }
    void queue(int node) {  // once in a round
        if (std::exchange(nodes[node].queued, round) != round) waiting.push({nodes[node].level, queued++, node});
    }
    int next_queued() {  // the one furthest on in the game, so that a node comes after all below it
        if (waiting.empty()) return NONE;
        const int node = std::get<2>(waiting.top());
        waiting.pop();
        return node;
    }

    // Something below `node` is proven: its bounds may be tighter, and then those of all that lead to it
    void prove(int node) {
        round++, queue(node);
        while ((node = next_queued()) != NONE) {
            const bool tighter = tighten(nodes[node]);
            if (node != root && (tighter || is_news(node))) tell_parents(node, tighter);
        }
    }
    bool tighten(Node& node) {  // the most its moves give at least, and the most they can give
        float lower = -most, upper = -most;
        for (const Edge& e : edges_of(node)) {
            lower = std::max(lower, e.child < 0 ? -most : -nodes[e.child].upper);
            upper = std::max(upper, e.child < 0 ? most : -nodes[e.child].lower);
        }
        lower = std::max(lower, node.lower), upper = std::min(upper, node.upper);
        for (Edge& e : edges_of(node))
            if (e.child >= 0) {
                const float least = -nodes[e.child].upper, highest = -nodes[e.child].lower;
                e.closed |= highest < lower || (highest == lower && least < lower);
            }
        const bool tighter = lower > node.lower || upper < node.upper;
        node.lower = lower, node.upper = upper;
        return tighter;
    }

    void set_root_priors() {
        root_priors.clear();
        for (const Edge& e : edges_of(nodes[root])) root_priors.push_back(e.prior);
        if (!options.noise || root_priors.size() < 2) return;
        struct Bits {  // `random`, as the standard library takes it
            using result_type = uint64_t;
            Random& random;
            static constexpr result_type min() { return 0; }
            static constexpr result_type max() { return ~result_type(0); }
            result_type operator()() { return random.next(); }
        } bits{random};
        // draws from a gamma distribution, divided by their sum, are one from Dirichlet's
        std::gamma_distribution<float> gamma(options.noise_alpha);
        std::vector<float> draws;
        float total = 0;
        for (size_t i = 0; i < root_priors.size(); i++) draws.push_back(gamma(bits)), total += draws.back();
        if (total > 0)
            for (size_t i = 0; i < root_priors.size(); i++)
                root_priors[i] = std::max((1 - options.noise) * root_priors[i] + options.noise * draws[i] / total, FLT_MIN);
    }

    // Keeps the nodes that the game can still come to: what is below the root, and with HasPositions what other moves led
    // to and these may too. Of those before it only the first parents of a node that stays, for is_news()
    void forget_the_past() {
        const int count = int(nodes.size()), level = nodes[root].level;
        std::vector<int> to(count, NONE);
        std::vector<bool> stays(count, false);
        stays[root] = true;
        for (int i = 0; i < count; i++) {
            const Node& node = nodes[i];
            if (i == root || node.level <= level) continue;
            if constexpr (HasPositions<G>)
                if (!G::over(node.state)) {
                    stays[i] = G::may_follow(nodes[root].state, node.state);
                    continue;
                }
            stays[i] = node.parent >= 0 && stays[node.parent];  // it has only one, made before it
        }
        std::vector<bool> parents(count, false);
        for (int i = 0; i < count; i++)
            if (const int parent = nodes[i].parent; stays[i] && i != root && parent >= 0 && !stays[parent] && nodes[parent].level >= level) parents[parent] = true;
        int kept = 0;
        for (int i = 0; i < count; i++)
            if (stays[i] || parents[i]) to[i] = kept++;
        auto now = [&](int node) { return node < 0 ? node : to[node] == NONE ? GONE : to[node]; };

        std::vector<Node> old_nodes;
        std::vector<Edge> old_edges;
        std::vector<Link> old_links;
        old_nodes.swap(nodes), old_edges.swap(edges), old_links.swap(links);
        nodes.reserve(kept + 2 * options.visits), edges.reserve(old_edges.size());
        for (int i = 0; i < count; i++) {
            if (to[i] == NONE) continue;
            Node node = old_nodes[i];
            node.first = int(edges.size()), node.parent = now(node.parent), node.others = NONE;
            for (int e = 0; e < node.count; e++) {
                edges.push_back(old_edges[old_nodes[i].first + e]);
                edges.back().child = now(edges.back().child);
            }
            for (int l = old_nodes[i].others, last = NONE; l != NONE; l = old_links[l].next) {  // in the same order
                const int parent = now(old_links[l].parent);
                if (parent < 0) continue;
                links.push_back({parent, old_links[l].move, NONE});
                (last == NONE ? node.others : links[last].next) = int(links.size()) - 1;
                last = int(links.size()) - 1;
            }
            nodes.push_back(node);
        }
        root = to[root], moved = false;
        if constexpr (HasPositions<G>) fill_table(std::bit_ceil(nodes.size() * 4));
    }

    std::vector<Node> nodes;
    std::vector<Edge> edges;
    std::vector<Link> links;
    std::vector<int> table;  // the nodes by their positions, if the game HasPositions: a place is found by its hash
    std::vector<float> root_priors;
    int root = 0;
    bool moved = false;  // the root, since the last search
    double unit = 1;     // of the totals: this many are 1
    int64_t enough = 0;  // the change of a mean, in units, that those above it are told of
    SearchOptions options;
    int left = 0;            // visits still to make
    std::vector<Step> path;  // from the root to `leaf`
    int leaf = 0;
    std::vector<int> telling;                                // back_up()'s
    std::priority_queue<std::tuple<int, int, int>> waiting;  // the nodes queued: by level, then the last one first
    int round = 0, queued = 0;
};
