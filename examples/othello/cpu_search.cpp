// A single game's MCTS on CPU: the tree and Othello's rules, with leaves collected a batch at a time
// for the caller to evaluate (see cpu_search.py). AlphaZero's PUCT and rules as core/evaluators/mcts
// and pgx's Othello have them, with virtual loss steering a batch's traversals apart. A search can show
// the network each leaf in a random one of the board's 8 symmetries.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <new>
#include <openvino/openvino.hpp>
#include <string>
#include <sys/mman.h>
#include <thread>
#include <utility>
#include <vector>

#include "cpu_net.h"

namespace {

constexpr int PASS = 64;
constexpr float C_BASE = 19652.0f;

// how a traversal in flight counts against the edges it took
enum VirtualLoss {
    // it counts as a lost visit
    VL_LOSS = 0,
    // it counts as a visit in the exploration term only, the value untouched (Leela Chess Zero's)
    VL_VISIT = 1,
    // it counts as a drawn visit
    VL_DRAW = 2,
};

// what a fixed number of visits does once a move is decided (see `leading_edge`)
enum Descend {
    // nothing: PUCT chooses every edge
    DESCEND_OFF = 0,
    // at the root: the rest of the search goes on under the move it plays
    DESCEND_ROOT = 1,
    // at the root, and then at each of our moves below it, a turn on, whose move the visits left now
    // and every search up to it can't change
    DESCEND_RECURSIVE = 2,
};

constexpr uint64_t NOT_A = 0xfefefefefefefefeULL;  // no square in the first column
constexpr uint64_t NOT_H = 0x7f7f7f7f7f7f7f7fULL;  // no square in the last column

// squares are bits, row by row, as pgx's actions
template <int S>
inline uint64_t step(uint64_t x) {
    if constexpr (S == 1) return (x & NOT_H) << 1;
    if constexpr (S == -1) return (x & NOT_A) >> 1;
    if constexpr (S == 8) return x << 8;
    if constexpr (S == -8) return x >> 8;
    if constexpr (S == 7) return (x & NOT_A) << 7;
    if constexpr (S == -7) return (x & NOT_H) >> 7;
    if constexpr (S == 9) return (x & NOT_H) << 9;
    if constexpr (S == -9) return (x & NOT_A) >> 9;
}

template <int S>
inline uint64_t moves_along(uint64_t me, uint64_t opp) {
    uint64_t run = step<S>(me) & opp;
    for (int i = 0; i < 5; i++) run |= step<S>(run) & opp;
    return step<S>(run);
}

inline uint64_t legal_moves(uint64_t me, uint64_t opp) {
#if defined(__AVX2__)
    const uint64_t inner = opp & 0x7e7e7e7e7e7e7e7eULL;
    const __m256i vme = _mm256_set1_epi64x((int64_t)me);
    const __m256i vm = _mm256_setr_epi64x((int64_t)inner, (int64_t)opp, (int64_t)inner, (int64_t)inner);
    const __m256i vs1 = _mm256_setr_epi64x(1, 8, 7, 9);
    const __m256i vs2 = _mm256_setr_epi64x(2, 16, 14, 18);
    __m256i p = _mm256_and_si256(_mm256_sllv_epi64(vme, vs1), vm);
    p = _mm256_or_si256(p, _mm256_and_si256(_mm256_sllv_epi64(p, vs1), vm));
    __m256i mp = _mm256_and_si256(vm, _mm256_sllv_epi64(vm, vs1));
    p = _mm256_or_si256(p, _mm256_and_si256(_mm256_sllv_epi64(p, vs2), mp));
    p = _mm256_or_si256(p, _mm256_and_si256(_mm256_sllv_epi64(p, vs2), mp));
    __m256i moves = _mm256_sllv_epi64(p, vs1);
    __m256i q = _mm256_and_si256(_mm256_srlv_epi64(vme, vs1), vm);
    q = _mm256_or_si256(q, _mm256_and_si256(_mm256_srlv_epi64(q, vs1), vm));
    __m256i mq = _mm256_and_si256(vm, _mm256_srlv_epi64(vm, vs1));
    q = _mm256_or_si256(q, _mm256_and_si256(_mm256_srlv_epi64(q, vs2), mq));
    q = _mm256_or_si256(q, _mm256_and_si256(_mm256_srlv_epi64(q, vs2), mq));
    moves = _mm256_or_si256(moves, _mm256_srlv_epi64(q, vs1));
    __m128i o2 = _mm_or_si128(_mm256_castsi256_si128(moves), _mm256_extracti128_si256(moves, 1));
    uint64_t found = (uint64_t)_mm_cvtsi128_si64(o2) | (uint64_t)_mm_cvtsi128_si64(_mm_unpackhi_epi64(o2, o2));
    return found & ~(me | opp);
#else
    uint64_t found = moves_along<1>(me, opp) | moves_along<-1>(me, opp) | moves_along<8>(me, opp) |
                     moves_along<-8>(me, opp) | moves_along<7>(me, opp) | moves_along<-7>(me, opp) |
                     moves_along<9>(me, opp) | moves_along<-9>(me, opp);
    return found & ~(me | opp);
#endif
}

template <int S>
inline uint64_t flips_along(uint64_t pos, uint64_t me, uint64_t opp) {
    uint64_t run = step<S>(pos) & opp;
    for (int i = 0; i < 5; i++) run |= step<S>(run) & opp;
    return (step<S>(run) & me) ? run : 0;
}

inline uint64_t flips(uint64_t pos, uint64_t me, uint64_t opp) {
#if defined(__AVX2__)
    const uint64_t inner = opp & 0x7e7e7e7e7e7e7e7eULL;
    const __m256i vpos = _mm256_set1_epi64x((int64_t)pos);
    const __m256i vme = _mm256_set1_epi64x((int64_t)me);
    const __m256i vm = _mm256_setr_epi64x((int64_t)inner, (int64_t)opp, (int64_t)inner, (int64_t)inner);
    const __m256i vs1 = _mm256_setr_epi64x(1, 8, 7, 9);
    const __m256i vs2 = _mm256_setr_epi64x(2, 16, 14, 18);
    const __m256i vzero = _mm256_setzero_si256();
    __m256i p = _mm256_and_si256(_mm256_sllv_epi64(vpos, vs1), vm);
    p = _mm256_or_si256(p, _mm256_and_si256(_mm256_sllv_epi64(p, vs1), vm));
    __m256i mp = _mm256_and_si256(vm, _mm256_sllv_epi64(vm, vs1));
    p = _mm256_or_si256(p, _mm256_and_si256(_mm256_sllv_epi64(p, vs2), mp));
    p = _mm256_or_si256(p, _mm256_and_si256(_mm256_sllv_epi64(p, vs2), mp));
    __m256i miss_p = _mm256_cmpeq_epi64(_mm256_and_si256(_mm256_sllv_epi64(p, vs1), vme), vzero);
    __m256i flipped = _mm256_andnot_si256(miss_p, p);
    __m256i q = _mm256_and_si256(_mm256_srlv_epi64(vpos, vs1), vm);
    q = _mm256_or_si256(q, _mm256_and_si256(_mm256_srlv_epi64(q, vs1), vm));
    __m256i mq = _mm256_and_si256(vm, _mm256_srlv_epi64(vm, vs1));
    q = _mm256_or_si256(q, _mm256_and_si256(_mm256_srlv_epi64(q, vs2), mq));
    q = _mm256_or_si256(q, _mm256_and_si256(_mm256_srlv_epi64(q, vs2), mq));
    __m256i miss_q = _mm256_cmpeq_epi64(_mm256_and_si256(_mm256_srlv_epi64(q, vs1), vme), vzero);
    flipped = _mm256_or_si256(flipped, _mm256_andnot_si256(miss_q, q));
    __m128i o2 = _mm_or_si128(_mm256_castsi256_si128(flipped), _mm256_extracti128_si256(flipped, 1));
    return (uint64_t)_mm_cvtsi128_si64(o2) | (uint64_t)_mm_cvtsi128_si64(_mm_unpackhi_epi64(o2, o2));
#else
    return flips_along<1>(pos, me, opp) | flips_along<-1>(pos, me, opp) | flips_along<8>(pos, me, opp) |
           flips_along<-8>(pos, me, opp) | flips_along<7>(pos, me, opp) | flips_along<-7>(pos, me, opp) |
           flips_along<9>(pos, me, opp) | flips_along<-9>(pos, me, opp);
#endif
}

// The board's 8 symmetries, numbered by what they do in order: 1, swap rows and columns; 2, reverse the
// rows; 4, reverse the columns. 0 is the identity.
inline uint64_t transpose(uint64_t x) {
    uint64_t t = (x ^ (x << 28)) & 0x0f0f0f0f00000000ULL;
    x ^= t ^ (t >> 28);
    t = (x ^ (x << 14)) & 0x3333000033330000ULL;
    x ^= t ^ (t >> 14);
    t = (x ^ (x << 7)) & 0x5500550055005500ULL;
    x ^= t ^ (t >> 7);
    return x;
}

inline uint64_t reverse_columns(uint64_t x) {
    x = ((x >> 1) & 0x5555555555555555ULL) | ((x & 0x5555555555555555ULL) << 1);
    x = ((x >> 2) & 0x3333333333333333ULL) | ((x & 0x3333333333333333ULL) << 2);
    return ((x >> 4) & 0x0f0f0f0f0f0f0f0fULL) | ((x & 0x0f0f0f0f0f0f0f0fULL) << 4);
}

inline uint64_t symmetric_bits(uint64_t x, int symmetry) {
    if (symmetry & 1) x = transpose(x);
    if (symmetry & 2) x = __builtin_bswap64(x);
    if (symmetry & 4) x = reverse_columns(x);
    return x;
}

// where each action's square goes under each symmetry; a pass stays a pass
struct SymmetricActions {
    uint8_t to[8][PASS + 1];
};

constexpr SymmetricActions make_symmetric_actions() {
    SymmetricActions actions{};
    for (int symmetry = 0; symmetry < 8; symmetry++) {
        for (int action = 0; action < PASS; action++) {
            int row = action / 8, column = action % 8;
            if (symmetry & 1) {
                int swapped = row;
                row = column;
                column = swapped;
            }
            if (symmetry & 2) row = 7 - row;
            if (symmetry & 4) column = 7 - column;
            actions.to[symmetry][action] = (uint8_t)(row * 8 + column);
        }
        actions.to[symmetry][PASS] = PASS;
    }
    return actions;
}

constexpr SymmetricActions SYMMETRIC_ACTIONS = make_symmetric_actions();

struct Position {
    uint64_t me, opp;
    bool passed;
    bool terminated;
    // for the player to move, once it's terminated
    float reward;
};

Position play(const Position& p, int action) {
    Position next;
    uint64_t me = p.me, opp = p.opp;
    if (action != PASS) {
        uint64_t pos = 1ULL << action;
        uint64_t turned = flips(pos, me, opp);
        me ^= pos | turned;
        opp ^= turned;
    }
    next.me = opp;
    next.opp = me;
    next.passed = action == PASS;
    next.terminated = ((me | opp) == ~0ULL) || opp == 0 || (p.passed && action == PASS);
    next.reward = 0;
    if (next.terminated) {
        int mine = __builtin_popcountll(me), theirs = __builtin_popcountll(opp);
        next.reward = mine > theirs ? -1.0f : mine < theirs ? 1.0f : 0.0f;
    }
    return next;
}

// The tree is searched by several threads at once (an engine's workers, see `engine_search`) with no
// lock over it: a node's and an edge's counters change by atomic operations, read as they stand by
// the others' traversals (Leela Chess Zero's and KataGo's way). These are GCC's and Clang's builtins
// on plain fields, so the tree stays plain data that a copy of the search (`search_clone`) copies.
template <class T>
inline T relaxed(const T& x) {
    T v;
    __atomic_load(&x, &v, __ATOMIC_RELAXED);
    return v;
}

// a field another thread published (`publish`), and what it wrote before
template <class T>
inline T acquired(const T& x) {
    T v;
    __atomic_load(&x, &v, __ATOMIC_ACQUIRE);
    return v;
}

template <class T>
inline void publish(T& x, T v) {
    __atomic_store(&x, &v, __ATOMIC_RELEASE);
}

inline void bump(int32_t& x, int32_t by) { __atomic_fetch_add(&x, by, __ATOMIC_RELAXED); }

// a traversal's virtual visit taken back: released, so that a traversal claiming a leaf (`collect`)
// after it sees the leaf's evaluation, if that's why it ended
inline void land(int32_t& in_flight) { __atomic_fetch_sub(&in_flight, 1, __ATOMIC_RELEASE); }

// Fixed-point scaling for cumulative edge/root values `w`: 30 fractional bits (sub-float32 precision,
// supports up to ~8.5 billion visits without overflow) so backup updates are a single wait-free
// atomic fetch_add instead of a float CAS loop.
constexpr double W_SCALE = (double)(1LL << 30);
constexpr float INV_W_SCALE = 1.0f / (float)(1LL << 30);
inline int64_t to_fixed(float v) { return (int64_t)std::llround((double)v * W_SCALE); }
inline float from_fixed(int64_t w) { return (float)((double)w * (1.0 / W_SCALE)); }

// Mutable per-edge visit counters packed into 16 bytes (4 per cache line, never straddling a line):
// `ni` holds `n` in bits 0..31 and `in_flight` in bits 32..63 so backup increments `n` and decrements
// `in_flight` in one atomic fetch_add; `w` is the fixed-point cumulative value from the parent's side.
struct alignas(16) EdgeStats {
    uint64_t ni;
    int64_t w;
};
static_assert(sizeof(EdgeStats) == 16, "EdgeStats must be 16 bytes");

inline uint32_t ni_n(uint64_t ni) { return (uint32_t)ni; }
inline uint32_t ni_in_flight(uint64_t ni) { return (uint32_t)(ni >> 32); }

// Read-mostly per-edge metadata packed into 8 bytes (8 per cache line): keeping `child` next to
// `prior` means `select` brings the winning edge's `child` into L1 cache for free (zero extra cache
// line or TLB miss on `child_of`).
struct alignas(8) EdgeMeta {
    float prior;
    int32_t child;  // -1 until a traversal takes the edge
};
static_assert(sizeof(EdgeMeta) == 8, "EdgeMeta must be 8 bytes");

// A node's visits (`n`, `w`, `in_flight`) are those of the edge to it, from the other side, but for the
// root's, which live on `Search` (`root_ni`, `root_w`, `root_total`) so the root `Node` stays
// read-only once expanded and every `Node` fits in half a cache line (32 bytes).
// `num_edges`: 0 = unevaluated leaf, `NUM_EDGES_CLAIMED` (255) = claimed for evaluation in flight,
// 1..64 = expanded and published (overwriting 255 with release semantics removes any need for a
// separate leaf `in_flight` atomic decrement on backup or collision).
struct Node {
    static constexpr uint8_t NUM_EDGES_CLAIMED = 255;
    static constexpr uint8_t FLAG_PASSED = 1;
    static constexpr uint8_t FLAG_TERMINATED = 2;
    static constexpr uint8_t REWARD_SHIFT = 2;  // 0 -> -1.0f, 1 -> 0.0f, 2 -> +1.0f

    uint64_t me;
    uint64_t opp;
    int32_t first_edge;
    float value;        // the network's, once it's been evaluated
    uint8_t num_edges;  // 0 = unexpanded, 255 = claimed in flight, 1..64 = expanded
    uint8_t flags;
    uint16_t pad1;
    uint32_t pad2;

    inline bool passed() const { return (flags & FLAG_PASSED) != 0; }
    inline bool terminated() const { return (flags & FLAG_TERMINATED) != 0; }
    inline float reward() const { return (float)((int)(flags >> REWARD_SHIFT) - 1); }
    inline Position position() const { return Position{me, opp, passed(), terminated(), reward()}; }
    inline void set_position(const Position& p) {
        me = p.me;
        opp = p.opp;
        int rc = p.reward < 0.0f ? 0 : p.reward > 0.0f ? 2 : 1;
        flags = (uint8_t)((p.passed ? FLAG_PASSED : 0) | (p.terminated ? FLAG_TERMINATED : 0) | (rc << REWARD_SHIFT));
    }
};
static_assert(sizeof(Node) == 32, "Node must be 32 bytes");

// Asks for `bytes` from `start` to be backed by huge pages (Linux's transparent ones, where they're
// granted only to memory that asks): the tree fills its room a page at a time, and a 2 MB page is one
// fault where 4 KB pages are 512, and one TLB entry.
void prefer_huge_pages(const void* start, size_t bytes) {
#ifdef MADV_HUGEPAGE
    const uintptr_t page = 4096;
    uintptr_t from = ((uintptr_t)start + page - 1) & ~(page - 1);
    uintptr_t to = ((uintptr_t)start + bytes) & ~(page - 1);
    if (to > from) madvise((void*)from, to - from, MADV_HUGEPAGE);
#endif
}

// An array that grows a segment at a time and never moves, so that threads read it while others add to
// it: no growth copies the whole of it at once, with every worker waiting. `allocate` hands out indices
// contiguous within a segment (a node's edges are read as one run); an allocation that would cross a
// segment's end skips to the next one. A segment is a whole number of 2 MB pages, on huge pages if the
// system grants them; its memory is used only as its elements are.
template <class T>
struct Segments {
    static constexpr size_t HUGE_PAGE = size_t(1) << 21;
    static constexpr int SHIFT = std::max(16, 21 - __builtin_ctzll(sizeof(T)));
    static constexpr int64_t SIZE = int64_t(1) << SHIFT;
    static constexpr int64_t COUNT = (int64_t(1) << 31) / SIZE;
    static constexpr size_t BYTES = (SIZE * sizeof(T) + HUGE_PAGE - 1) / HUGE_PAGE * HUGE_PAGE;
    T** table;
    // indices handed out, those skipped included — on its own cache line so allocations don't
    // invalidate `table` on other cores
    alignas(64) int64_t used = 0;

    Segments() : table(static_cast<T**>(std::calloc(COUNT, sizeof(T*)))) {
        if (!table) throw std::bad_alloc();
    }
    Segments(const Segments& other) : Segments() { copy(other); }
    Segments& operator=(const Segments& other) {
        if (this != &other) {
            release();
            copy(other);
        }
        return *this;
    }
    ~Segments() {
        release();
        std::free(table);
    }

    T& operator[](int64_t i) const { return acquired(table[i >> SHIFT])[i & (SIZE - 1)]; }

    static T* fresh() {
        T* segment = static_cast<T*>(std::aligned_alloc(HUGE_PAGE, BYTES));
        if (!segment) throw std::bad_alloc();
        prefer_huge_pages(segment, BYTES);
        return segment;
    }

    // segment `k`, made now if no thread has
    void ensure(int64_t k) {
        if (acquired(table[k])) return;
        T* made = fresh();
        T* none = nullptr;
        if (!__atomic_compare_exchange_n(&table[k], &none, made, false, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE))
            std::free(made);
    }

    int32_t allocate(int count) {
        while (true) {
            int64_t first = __atomic_fetch_add(&used, (int64_t)count, __ATOMIC_RELAXED);
            int64_t segment = first >> SHIFT;
            if (segment == (first + count - 1) >> SHIFT) {
                if (first + count > (int64_t(1) << 31)) throw std::bad_alloc();
                ensure(segment);
                return (int32_t)first;
            }
        }
    }

    // the segments for `count` elements made now, rather than as they fill; false if they can't be
    // (those made kept)
    bool reserve(int64_t count) {
        if (count > (int64_t(1) << 31)) return false;
        try {
            for (int64_t k = 0; k < (count + SIZE - 1) >> SHIFT; k++) ensure(k);
        } catch (const std::bad_alloc&) {
            return false;
        }
        return true;
    }

    // the elements the segments made so far hold
    int64_t capacity() const {
        int64_t made = 0;
        for (int64_t k = 0; k < COUNT; k++) made += table[k] != nullptr;
        return made * SIZE;
    }

    // no indices handed out (the segments kept for the next)
    void clear() { used = 0; }

    void copy(const Segments& other) {
        used = other.used;
        for (int64_t k = 0; k < COUNT; k++) {
            if (!other.table[k]) continue;
            table[k] = fresh();
            int64_t filled = std::min(SIZE, std::max(int64_t(0), used - k * SIZE));
            std::memcpy(static_cast<void*>(table[k]), other.table[k], filled * sizeof(T));
        }
    }

    void release() {
        for (int64_t k = 0; k < COUNT; k++) {
            std::free(table[k]);
            table[k] = nullptr;
        }
        used = 0;
    }
};

// Structure-of-arrays segment of edges: mutable `stats` (16B/edge) are kept separate from read-mostly
// `meta` (8B: `prior` + write-once `child`) and read-only `action` (1B), so reads of priors/children
// never bounce with counter updates and `select` brings `child` into L1 for free.
struct EdgeSegment {
    static constexpr int SHIFT = 17;
    static constexpr int64_t SIZE = int64_t(1) << SHIFT;  // 131,072 edges per segment
    static inline int32_t off(int64_t i) { return (int32_t)(i & (SIZE - 1)); }
    alignas(64) EdgeStats stats[SIZE];
    alignas(64) EdgeMeta meta[SIZE];
    alignas(64) uint8_t action[SIZE];
};

struct EdgePool {
    static constexpr size_t HUGE_PAGE = size_t(1) << 21;
    static constexpr int SHIFT = EdgeSegment::SHIFT;
    static constexpr int64_t SIZE = EdgeSegment::SIZE;
    static constexpr int64_t COUNT = (int64_t(1) << 31) / SIZE;
    static constexpr size_t BYTES = (sizeof(EdgeSegment) + HUGE_PAGE - 1) / HUGE_PAGE * HUGE_PAGE;
    EdgeSegment** table;
    alignas(64) int64_t used = 0;

    EdgePool() : table(static_cast<EdgeSegment**>(std::calloc(COUNT, sizeof(EdgeSegment*)))) {
        if (!table) throw std::bad_alloc();
    }
    EdgePool(const EdgePool& other) : EdgePool() { copy(other); }
    EdgePool& operator=(const EdgePool& other) {
        if (this != &other) {
            release();
            copy(other);
        }
        return *this;
    }
    ~EdgePool() {
        release();
        std::free(table);
    }

    inline EdgeSegment* seg(int64_t i) const { return acquired(table[i >> SHIFT]); }
    static inline int32_t off(int64_t i) { return (int32_t)(i & (SIZE - 1)); }
    inline EdgeStats& stats(int64_t i) const { return seg(i)->stats[off(i)]; }
    inline EdgeMeta& meta(int64_t i) const { return seg(i)->meta[off(i)]; }
    inline uint8_t& action(int64_t i) const { return seg(i)->action[off(i)]; }

    static EdgeSegment* fresh() {
        EdgeSegment* segment = static_cast<EdgeSegment*>(std::aligned_alloc(HUGE_PAGE, BYTES));
        if (!segment) throw std::bad_alloc();
        prefer_huge_pages(segment, BYTES);
        return segment;
    }

    void ensure(int64_t k) {
        if (acquired(table[k])) return;
        EdgeSegment* made = fresh();
        EdgeSegment* none = nullptr;
        if (!__atomic_compare_exchange_n(&table[k], &none, made, false, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE))
            std::free(made);
    }

    int32_t allocate(int count) {
        while (true) {
            int64_t first = __atomic_fetch_add(&used, (int64_t)count, __ATOMIC_RELAXED);
            int64_t segment = first >> SHIFT;
            if (segment == (first + count - 1) >> SHIFT) {
                if (first + count > (int64_t(1) << 31)) throw std::bad_alloc();
                ensure(segment);
                return (int32_t)first;
            }
        }
    }

    bool reserve(int64_t count) {
        if (count > (int64_t(1) << 31)) return false;
        try {
            for (int64_t k = 0; k < (count + SIZE - 1) >> SHIFT; k++) ensure(k);
        } catch (const std::bad_alloc&) {
            return false;
        }
        return true;
    }

    int64_t capacity() const {
        int64_t made = 0;
        for (int64_t k = 0; k < COUNT; k++) made += table[k] != nullptr;
        return made * SIZE;
    }

    void clear() { used = 0; }

    void copy(const EdgePool& other) {
        used = other.used;
        for (int64_t k = 0; k < COUNT; k++) {
            if (!other.table[k]) continue;
            table[k] = fresh();
            int64_t filled = std::min(SIZE, std::max(int64_t(0), used - k * SIZE));
            if (filled > 0) {
                std::memcpy(table[k]->stats, other.table[k]->stats, filled * sizeof(EdgeStats));
                std::memcpy(table[k]->meta, other.table[k]->meta, filled * sizeof(EdgeMeta));
                std::memcpy(table[k]->action, other.table[k]->action, filled * sizeof(uint8_t));
            }
        }
    }

    void release() {
        for (int64_t k = 0; k < COUNT; k++) {
            std::free(table[k]);
            table[k] = nullptr;
        }
        used = 0;
    }
};

static inline void cpu_pause() {
#if defined(__x86_64__) || defined(__i386__)
    _mm_pause();
#elif defined(__aarch64__)
    asm volatile("yield");
#endif
}

// The nodes evaluated so far, by position: a leaf whose position the game's searches have evaluated
// before, reached by another order of moves, takes that evaluation instead of the network's
// (Leela Chess Zero's cache of network evaluations, here the tree itself).
// Flat lock-free open-addressing table with 8-byte slots ((tag32 << 32) | (node + 1)): `find` is
// completely lock-free with zero writes; `insert` uses a single wait-free-in-the-common-case 64-bit
// CAS directly on the target slot with batched `used` accounting, taking `resize_lock` only on rare
// table doublings (old tables are retired until `clear` / destruction so concurrent readers stay safe).
struct Evaluated {
    struct Table {
        size_t size;
        size_t mask;
        uint64_t* slots;  // zeroed via calloc: 0 is empty, else (tag32 << 32) | (node + 1)
        alignas(64) std::atomic<size_t> used{0};
        explicit Table(size_t n)
            : size(n), mask(n - 1), slots(static_cast<uint64_t*>(std::calloc(n, sizeof(uint64_t)))) {
            if (!slots) throw std::bad_alloc();
        }
        ~Table() { std::free(slots); }
        Table(const Table&) = delete;
        Table& operator=(const Table&) = delete;
    };
    // 32,768 slots = 256 KB (fits in L2 cache; zero resizes for large-net searches up to ~16k nodes)
    static constexpr size_t SMALLEST = 32768;

    alignas(64) std::atomic<Table*> current{nullptr};
    alignas(64) std::mutex resize_lock;
    size_t reserved = SMALLEST;
    std::vector<std::unique_ptr<Table>> owned;

    Evaluated() { reset_to(SMALLEST); }
    Evaluated(const Evaluated& other) : reserved(other.reserved) { copy_from(other); }
    Evaluated& operator=(const Evaluated& other) {
        if (this != &other) {
            reserved = other.reserved;
            copy_from(other);
        }
        return *this;
    }

    void copy_from(const Evaluated& other) {
        owned.clear();
        const Table* src = other.current.load(std::memory_order_acquire);
        auto t = std::make_unique<Table>(src->size);
        std::memcpy(t->slots, src->slots, src->size * sizeof(uint64_t));
        t->used.store(src->used.load(std::memory_order_relaxed), std::memory_order_relaxed);
        current.store(t.get(), std::memory_order_release);
        owned.push_back(std::move(t));
    }

    void reset_to(size_t sz) {
        owned.clear();
        auto t = std::make_unique<Table>(sz);
        if (sz >= 262144) prefer_huge_pages(t->slots, sz * sizeof(uint64_t));
        current.store(t.get(), std::memory_order_release);
        owned.push_back(std::move(t));
    }

    static inline uint64_t hash(uint64_t me, uint64_t opp) {
        uint64_t z = me ^ (opp * 0x9e3779b97f4a7c15ULL) ^ (opp >> 29);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }

    static inline uint32_t tag_of(uint64_t h) { return (uint32_t)(h >> 32); }

    int32_t find(uint64_t me, uint64_t opp, const Segments<Node>& nodes) const {
        uint64_t h = hash(me, opp);
        const Table* tbl = current.load(std::memory_order_acquire);
        uint32_t tag = tag_of(h);
        size_t mask = tbl->mask;
        const uint64_t* slots = tbl->slots;
        for (size_t i = h & mask;; i = (i + 1) & mask) {
            uint64_t entry = acquired(slots[i]);
            if (entry == 0) return -1;
            if ((uint32_t)(entry >> 32) == tag) {
                int32_t idx = (int32_t)(uint32_t)entry - 1;
                const Node& n = nodes[idx];
                if (n.me == me && n.opp == opp) return idx;
            }
        }
    }

    // grows table from `expected` to `new_size` (a power of 2) under `resize_lock`
    void grow(Table* expected, size_t new_size, const Segments<Node>& nodes) {
        std::lock_guard<std::mutex> held(resize_lock);
        Table* old = current.load(std::memory_order_acquire);
        if (old != expected && old->size >= new_size) return;
        size_t target = std::max(new_size, old->size * 2);
        auto fresh = std::make_unique<Table>(target);
        prefer_huge_pages(fresh->slots, target * sizeof(uint64_t));
        size_t used = 0;
        size_t mask = fresh->mask;
        uint64_t* dst = fresh->slots;
        for (size_t i = 0; i < old->size; i++) {
            uint64_t entry = acquired(old->slots[i]);
            if (!entry) continue;
            int32_t idx = (int32_t)(uint32_t)entry - 1;
            const Node& n = nodes[idx];
            uint64_t h = hash(n.me, n.opp);
            for (size_t j = h & mask;; j = (j + 1) & mask) {
                if (dst[j] == 0) {
                    dst[j] = entry;
                    used++;
                    break;
                }
            }
        }
        fresh->used.store(used, std::memory_order_relaxed);
        Table* ptr = fresh.get();
        owned.push_back(std::move(fresh));
        current.store(ptr, std::memory_order_release);
    }

    inline void prefetch_write(uint64_t h) const {
        const Table* tbl = current.load(std::memory_order_acquire);
        __builtin_prefetch(tbl->slots + (h & tbl->mask), 1, 1);
    }

    void insert_hashed(uint64_t h, uint64_t me, uint64_t opp, int32_t node, const Segments<Node>& nodes,
                       uint32_t& local_inserts, bool parallel) {
        uint32_t tag = tag_of(h);
        uint64_t packed = ((uint64_t)tag << 32) | (uint32_t)(node + 1);
        while (true) {
            Table* tbl = current.load(std::memory_order_acquire);
            size_t mask = tbl->mask;
            uint64_t* slots = tbl->slots;
            size_t probes = 0;
            for (size_t i = h & mask;; i = (i + 1) & mask, probes++) {
                uint64_t entry = parallel ? acquired(slots[i]) : slots[i];
                if (entry == 0) {
                    if (!parallel) {
                        slots[i] = packed;
                        size_t u = tbl->used.load(std::memory_order_relaxed) + 1;
                        tbl->used.store(u, std::memory_order_relaxed);
                        if (2 * (u + 1) > tbl->size)
                            grow(tbl, tbl->size < 262144 ? tbl->size * 4 : tbl->size * 2, nodes);
                        return;
                    }
                    uint64_t expected = 0;
                    if (__atomic_compare_exchange_n(&slots[i], &expected, packed, false, __ATOMIC_RELEASE,
                                                    __ATOMIC_ACQUIRE)) {
                        if (current.load(std::memory_order_acquire) != tbl) break;
                        if (++local_inserts >= 64) {
                            size_t u = tbl->used.fetch_add(local_inserts, std::memory_order_relaxed) + local_inserts;
                            local_inserts = 0;
                            if (2 * (u + 512) > tbl->size)
                                grow(tbl, tbl->size < 262144 ? tbl->size * 4 : tbl->size * 2, nodes);
                        }
                        return;
                    }
                    entry = expected;
                }
                if ((uint32_t)(entry >> 32) == tag) {
                    int32_t idx = (int32_t)(uint32_t)entry - 1;
                    const Node& n = nodes[idx];
                    if (n.me == me && n.opp == opp) return;
                }
                if (probes >= 64) {
                    grow(tbl, tbl->size * 2, nodes);
                    break;
                }
            }
        }
    }

    void insert(uint64_t me, uint64_t opp, int32_t node, const Segments<Node>& nodes, uint32_t& local_inserts,
                bool parallel) {
        insert_hashed(hash(me, opp), me, opp, node, nodes, local_inserts, parallel);
    }

    // room for about `entries` without growing
    void reserve(size_t entries, const Segments<Node>& nodes) {
        size_t size = SMALLEST;
        while (size < 2 * entries) size *= 2;
        std::lock_guard<std::mutex> held(resize_lock);
        reserved = std::max(reserved, size);
        Table* old = current.load(std::memory_order_acquire);
        if (size <= old->size) {
            prefer_huge_pages(old->slots, old->size * sizeof(uint64_t));
            return;
        }
        auto fresh = std::make_unique<Table>(size);
        prefer_huge_pages(fresh->slots, size * sizeof(uint64_t));
        size_t used = 0;
        size_t mask = fresh->mask;
        uint64_t* dst = fresh->slots;
        for (size_t i = 0; i < old->size; i++) {
            uint64_t entry = old->slots[i];
            if (!entry) continue;
            int32_t idx = (int32_t)(uint32_t)entry - 1;
            const Node& n = nodes[idx];
            uint64_t h = hash(n.me, n.opp);
            for (size_t j = h & mask;; j = (j + 1) & mask) {
                if (dst[j] == 0) {
                    dst[j] = entry;
                    used++;
                    break;
                }
            }
        }
        fresh->used.store(used, std::memory_order_relaxed);
        Table* ptr = fresh.get();
        owned.push_back(std::move(fresh));
        current.store(ptr, std::memory_order_release);
    }

    void clear() { reset_to(reserved); }
};

struct PathStep {
    int32_t node;
    int32_t edge;  // the edge taken to the node, -1 for the root
};

// what a caller's traversals came to, added to the search's totals when it's done (rather than
// as they happen, by every worker on one cache line)
struct Tally {
    long visits = 0;
    long collisions = 0;
    long reused = 0;
    long descended = 0;
    long descended_deeper = 0;
    uint32_t root_n = 0;
    int64_t root_w = 0;
};

// the paths of a batch collected, end to end, for one caller at a time: a search's own (see
// `search_collect`), or an engine worker's
struct Batch {
    static constexpr int MAX_PATH = 256;
    PathStep path[MAX_PATH];
    EdgeStats* path_stats[MAX_PATH];
    int path_len = 0;
    std::vector<PathStep> paths;
    std::vector<PathStep> collisions;
    std::vector<int32_t> leaf_ends;        // where each leaf's path ends in `paths`
    std::vector<int32_t> collision_ends;   // and each collision's, after the leaves'
    std::vector<uint8_t> leaf_symmetries;  // the symmetry each leaf was shown in
    std::vector<uint64_t> leaf_me;         // oriented bitboards for direct native net evaluation
    std::vector<uint64_t> leaf_opp;
    // per-worker bump-allocation slabs (multi-threaded engine_search only)
    bool use_slabs = false;
    int32_t node_slab_cur = 0, node_slab_end = 0;
    int32_t edge_slab_cur = 0, edge_slab_end = 0;
    uint32_t eval_inserts = 0;
    Tally tally;

    void reset_slabs() {
        node_slab_cur = node_slab_end = 0;
        edge_slab_cur = edge_slab_end = 0;
        eval_inserts = 0;
    }
};

// A flag set from another thread; a copy of it (`search_clone`) starts unset.
struct Halt {
    std::atomic<bool> on{false};
    Halt() = default;
    Halt(const Halt&) {}
    Halt& operator=(const Halt&) { return *this; }
};

// First-play urgency (core's `FPU`): an unvisited edge's q on [-1, 1], from the side of the player
// choosing: `value`, or if `relative` the node's own q less `value` x sqrt(the prior on its visited edges).
struct Fpu {
    float value = -1;
    bool relative = false;
};

struct Search {
    static constexpr int SCALE_LUT_SIZE = 2048;

    // Read-only / per-search configuration (kept on shared read-only cache lines)
    int mode;
    float weight;
    float c_init;
    // an unvisited edge's q below the root, and at it
    Fpu fpu;
    Fpu root_fpu;
    // 1 / the prior's softmax temperature (see core's `MCTS`): logits are scaled by it
    float inverse_temperature;
    int max_collisions;
    bool random_symmetry;
    // whether a leaf may take an evaluation of its position from elsewhere in the tree
    bool reuse;
    // a `Descend`: whether a fixed number of visits, once its move is decided, goes on under that
    // move only (see `leading_edge`)
    int descend;
    // the visits of this search, and so of each search to come (0 on a clock)
    int budget;
    // positions with so many empties or fewer the player solves rather than searches: their move
    // isn't the most visited, so `DESCEND_RECURSIVE` never takes it as decided
    int solved_from;
    int32_t root;
    // Precomputed `(c_init + log((v + C_BASE + 1) / C_BASE)) * sqrt(v)` for small integer visit counts
    alignas(64) float scale_lut[SCALE_LUT_SIZE];

    // Hot atomic fields, each isolated on its own cache line to prevent false sharing
    alignas(64) int remaining;
    alignas(64) int32_t decided;
    alignas(64) uint64_t rng;  // splitmix64's state, advanced atomically
    alignas(64) Halt halted;
    // Root visit counters (off the root `Node` so the root `Node` stays read-only after expansion)
    // `root_ni`: low 32 bits = root_n, high 32 bits = root_in_flight
    alignas(64) uint64_t root_ni = 0;
    alignas(64) int64_t root_w = 0;
    // When `defer_root` is active (`!watch && !root_fpu.relative && weight == 1.0f`), `root_total`
    // tracks `root_n + root_in_flight` with a single atomic fetch_add on descent and zero writes on backup.
    alignas(64) uint32_t root_total = 0;

    alignas(64) Segments<Node> nodes;
    alignas(64) EdgePool edges;
    Batch batch;
    Evaluated evaluated;
    int collisions_total;
    int visits_total;
    // leaves that took an evaluation from the tree
    long reused_total;
    // visits sent down a decided move's edge rather than chosen by PUCT: at the root, and at one
    // of our moves below it
    long descended_total;
    long descended_deeper_total;
};

// Whether an edge counts as visited, of its counters as one traversal read them: a traversal in flight
// counts unless it only lowers the exploration term (`VL_VISIT`)
inline bool edge_visited(const Search& s, int32_t n, int32_t in_flight) {
    return s.mode == VL_VISIT ? n > 0 : n + s.weight * in_flight > 0;
}

// q in [-1, 1] mapped to [0, 1], as core's `bounded_q_values`, of a visited edge's counters as one
// traversal read them (an unvisited one's is the FPU's, see `select`)
inline float edge_q(const Search& s, float w, int32_t n, int32_t in_flight) {
    if (s.mode == VL_VISIT) return (w / n + 1) / 2;
    float flying = s.weight * in_flight;
    float wins = s.mode == VL_LOSS ? w - flying : w;
    return (wins / (n + flying) + 1) / 2;
}

// Fast `log(1 + x)` for small `x >= 0`: avoids libm PLT call for typical visit counts.
static inline float puct_scale(const Search& s, uint64_t parent_ni) {
    uint32_t n = ni_n(parent_ni);
    uint32_t f = ni_in_flight(parent_ni);
    if (s.weight == 1.0f) {
        uint32_t v = n + f;
        if (v < Search::SCALE_LUT_SIZE) return s.scale_lut[v];
    }
    float visits = (float)n + s.weight * (float)f;
    float x = (visits + 1.0f) * (1.0f / C_BASE);
    float lg;
    if (x < 0.25f) {
        // Degree-6 Taylor polynomial for log(1 + x), max error < 2e-7 on [0, 0.25]
        lg = x * (1.0f + x * (-0.5f + x * (0.33333334f + x * (-0.25f + x * (0.2f - 0.16666667f * x)))));
    } else {
        lg = std::log((visits + C_BASE + 1.0f) / C_BASE);
    }
    return (s.c_init + lg) * std::sqrt(visits);
}

#if defined(__AVX512F__) && defined(__AVX512DQ__) && defined(__AVX512VL__)
static inline __m256 fast_rcp_avx512(__m256 x) {
    __m256 r = _mm256_rcp14_ps(x);
    return _mm256_fmadd_ps(_mm256_fnmadd_ps(x, r, _mm256_set1_ps(1.0f)), r, r);
}

template <int MODE, bool UNIT_WEIGHT = false>
static inline int select_edges_avx512(const EdgeStats* stats, const EdgeMeta* meta, int count,
                                      float scale, float unvisited, float weight) {
    const __m512i idx_ni = _mm512_setr_epi64(0, 2, 4, 6, 8, 10, 12, 14);
    const __m512i idx_w = _mm512_setr_epi64(1, 3, 5, 7, 9, 11, 13, 15);
    const __m512i idx_prior = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 0, 0, 0, 0, 0, 0, 0, 0);
    const __m256 vscale = _mm256_set1_ps(scale);
    const __m256 vunvis = _mm256_set1_ps(unvisited);
    const __m256 vweight = _mm256_set1_ps(weight);
    const __m256 vinvw = _mm256_set1_ps(INV_W_SCALE);
    const __m256 vhalf = _mm256_set1_ps(0.5f);
    const __m256 vone = _mm256_set1_ps(1.0f);
    const __m256 vzero = _mm256_setzero_ps();
    const __m256 vneg_inf = _mm256_set1_ps(-1e30f);

    __m256 vbest_score = vneg_inf;
    __m256i vbest_idx = _mm256_setzero_si256();
    __m256i vcur_idx = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    const __m256i veight = _mm256_set1_epi32(8);

    for (int i = 0; i < count; i += 8) {
        int rem = count - i;
        __mmask8 m8 = rem >= 8 ? (__mmask8)0xFF : (__mmask8)((1u << rem) - 1u);
        __m512i vmeta = rem >= 8 ? _mm512_loadu_si512(meta + i) : _mm512_maskz_loadu_epi64(m8, meta + i);
        __m256 vprior = _mm512_castps512_ps256(_mm512_castsi512_ps(_mm512_permutexvar_epi32(idx_prior, vmeta)));
        __m512i s0, s1;
        if (rem >= 8) {
            s0 = _mm512_loadu_si512(stats + i);
            s1 = _mm512_loadu_si512(stats + i + 4);
        } else if (rem > 4) {
            s0 = _mm512_loadu_si512(stats + i);
            __mmask8 mhi = (__mmask8)((1u << (2 * (rem - 4))) - 1u);
            s1 = _mm512_maskz_loadu_epi64(mhi, stats + i + 4);
        } else {
            __mmask8 mlo = (__mmask8)((1u << (2 * rem)) - 1u);
            s0 = _mm512_maskz_loadu_epi64(mlo, stats + i);
            s1 = _mm512_setzero_si512();
        }
        __m512i vni = _mm512_permutex2var_epi64(s0, idx_ni, s1);
        __m256 vscore_raw;
        if (_mm512_test_epi64_mask(vni, vni) == 0) {
            vscore_raw = _mm256_fmadd_ps(vscale, vprior, vunvis);
        } else {
            __m256i vn_i = _mm512_cvtepi64_epi32(vni);
            __m256i vf_i = _mm512_cvtepi64_epi32(_mm512_srli_epi64(vni, 32));
            __m256 vtot;
            __m256 vq;
            if constexpr (MODE == VL_VISIT && UNIT_WEIGHT) {
                vtot = _mm256_cvtepi32_ps(_mm256_add_epi32(vn_i, vf_i));
                __mmask8 vis = _mm256_cmpgt_epi32_mask(vn_i, _mm256_setzero_si256());
                if (vis == 0) {
                    vq = vunvis;
                } else {
                    __m512i vw64 = _mm512_permutex2var_epi64(s0, idx_w, s1);
                    __m256 vw = _mm256_mul_ps(_mm512_cvtepi64_ps(vw64), vinvw);
                    __m256 vn = _mm256_cvtepi32_ps(vn_i);
                    __m256 vn_safe = _mm256_mask_mov_ps(vone, vis, vn);
                    __m256 q_vis = _mm256_fmadd_ps(_mm256_mul_ps(vw, fast_rcp_avx512(vn_safe)), vhalf, vhalf);
                    vq = _mm256_mask_mov_ps(vunvis, vis, q_vis);
                }
            } else {
                __m256 vn = _mm256_cvtepi32_ps(vn_i);
                __m256 vf = _mm256_cvtepi32_ps(vf_i);
                __m256 vfly = UNIT_WEIGHT ? vf : _mm256_mul_ps(vweight, vf);
                vtot = _mm256_add_ps(vn, vfly);
                if constexpr (MODE == VL_VISIT) {
                    __mmask8 vis = _mm256_cmpgt_epi32_mask(vn_i, _mm256_setzero_si256());
                    if (vis == 0) {
                        vq = vunvis;
                    } else {
                        __m512i vw64 = _mm512_permutex2var_epi64(s0, idx_w, s1);
                        __m256 vw = _mm256_mul_ps(_mm512_cvtepi64_ps(vw64), vinvw);
                        __m256 vn_safe = _mm256_mask_mov_ps(vone, vis, vn);
                        __m256 q_vis = _mm256_fmadd_ps(_mm256_mul_ps(vw, fast_rcp_avx512(vn_safe)), vhalf, vhalf);
                        vq = _mm256_mask_mov_ps(vunvis, vis, q_vis);
                    }
                } else {
                    __mmask8 vis = _mm256_cmp_ps_mask(vtot, vzero, _CMP_GT_OQ);
                    if (vis == 0) {
                        vq = vunvis;
                    } else {
                        __m512i vw64 = _mm512_permutex2var_epi64(s0, idx_w, s1);
                        __m256 vw = _mm256_mul_ps(_mm512_cvtepi64_ps(vw64), vinvw);
                        __m256 vden = _mm256_mask_mov_ps(vone, vis, vtot);
                        __m256 vwins = MODE == VL_LOSS ? _mm256_sub_ps(vw, vfly) : vw;
                        __m256 q_vis = _mm256_fmadd_ps(_mm256_mul_ps(vwins, fast_rcp_avx512(vden)), vhalf, vhalf);
                        vq = _mm256_mask_mov_ps(vunvis, vis, q_vis);
                    }
                }
            }
            __m256 vu = _mm256_mul_ps(_mm256_mul_ps(vscale, vprior), fast_rcp_avx512(_mm256_add_ps(vtot, vone)));
            vscore_raw = _mm256_add_ps(vq, vu);
        }

        __m256 vscore = _mm256_mask_mov_ps(vneg_inf, m8, vscore_raw);
        __mmask8 gt = _mm256_cmp_ps_mask(vscore, vbest_score, _CMP_GT_OQ);
        vbest_score = _mm256_mask_mov_ps(vbest_score, gt, vscore);
        vbest_idx = _mm256_mask_mov_epi32(vbest_idx, gt, vcur_idx);
        vcur_idx = _mm256_add_epi32(vcur_idx, veight);
    }

    __m128 hi = _mm256_extractf128_ps(vbest_score, 1);
    __m128 lo = _mm256_castps256_ps128(vbest_score);
    __m128 m4 = _mm_max_ps(lo, hi);
    __m128 m2 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
    __m128 m1 = _mm_max_ss(m2, _mm_shuffle_ps(m2, m2, 1));
    float max_val = _mm_cvtss_f32(m1);
    int mask = _mm256_movemask_ps(_mm256_cmp_ps(vbest_score, _mm256_set1_ps(max_val), _CMP_EQ_OQ));
    if (count <= 8) return __builtin_ctz(mask);
    alignas(32) int32_t idxs[8];
    _mm256_store_si256(reinterpret_cast<__m256i*>(idxs), vbest_idx);
    int lane = __builtin_ctz(mask);
    int best_off = idxs[lane];
    mask &= mask - 1;
    while (mask) {
        int l = __builtin_ctz(mask);
        if (idxs[l] < best_off) best_off = idxs[l];
        mask &= mask - 1;
    }
    return best_off;
}
#endif

// Returns the relative offset (0..count-1) of PUCT's chosen edge within `seg` starting at `off`.
inline int select_offset(const Search& s, const Node& node, const EdgeSegment* seg, int32_t off, int count,
                         int32_t from, uint64_t parent_ni) {
    if (count == 1) return 0;
    float scale = puct_scale(s, parent_ni);
    const EdgeStats* stats = seg->stats + off;
    const EdgeMeta* meta = seg->meta + off;
    // an unvisited edge's q, mapped to [0, 1] as the others'
    const Fpu& fpu = from < 0 ? s.root_fpu : s.fpu;
    float unvisited = fpu.value;
    if (fpu.relative) {
        // the node's q from its own side, of its finished visits (its edge's are from the other side)
        int64_t w_fix = from < 0 ? relaxed(s.root_w) : -relaxed(s.edges.stats(from).w);
        int32_t n = (int32_t)ni_n(parent_ni);
        float q = n > 0 ? from_fixed(w_fix) / (float)n : node.value;
        float visited_prior = 0;
        for (int i = 0; i < count; i++) {
            uint64_t ni = relaxed(stats[i].ni);
            if (edge_visited(s, (int32_t)ni_n(ni), (int32_t)ni_in_flight(ni))) visited_prior += meta[i].prior;
        }
        unvisited = q - fpu.value * std::sqrt(visited_prior);
    }
    unvisited = (unvisited + 1.0f) * 0.5f;
#if defined(__AVX512F__) && defined(__AVX512DQ__) && defined(__AVX512VL__)
    if (s.mode == VL_VISIT) {
        if (s.weight == 1.0f) return select_edges_avx512<VL_VISIT, true>(stats, meta, count, scale, unvisited, 1.0f);
        return select_edges_avx512<VL_VISIT, false>(stats, meta, count, scale, unvisited, s.weight);
    }
    if (s.mode == VL_LOSS) return select_edges_avx512<VL_LOSS, false>(stats, meta, count, scale, unvisited, s.weight);
    return select_edges_avx512<VL_DRAW, false>(stats, meta, count, scale, unvisited, s.weight);
#else
    int best = 0;
    float best_score = -1e30f;
    for (int i = 0; i < count; i++) {
        uint64_t ni = relaxed(stats[i].ni);
        int32_t n = (int32_t)ni_n(ni), in_flight = (int32_t)ni_in_flight(ni);
        float q = edge_visited(s, n, in_flight) ? edge_q(s, from_fixed(relaxed(stats[i].w)), n, in_flight) : unvisited;
        float score = q + scale * meta[i].prior / (n + s.weight * in_flight + 1);
        if (score > best_score) {
            best_score = score;
            best = i;
        }
    }
    return best;
#endif
}

// The edge of `node` the move from it is decided on: its visits more than any other edge's could reach
// with `extra` more visits and every traversal in flight, so that it stays the most visited
// (`search_best_action`'s choice) however they go. -1 if none is. Once every traversal through the
// node takes it, no other edge gains, and the decision holds.
int leading_edge(const Search& s, const Node& node, long extra) {
    uint8_t count = acquired(node.num_edges);
    if (count == 0 || count == Node::NUM_EDGES_CLAIMED) return -1;
    const EdgeSegment* seg = s.edges.seg(node.first_edge);
    int32_t off = EdgeSegment::off(node.first_edge);
    const EdgeStats* stats = seg->stats + off;
    const EdgeMeta* meta = seg->meta + off;
    int top = 0;
    int32_t most = (int32_t)ni_n(relaxed(stats[0].ni));
    for (int i = 1; i < count; i++) {
        int32_t n = (int32_t)ni_n(relaxed(stats[i].ni));
        if (n > most || (n == most && meta[i].prior > meta[top].prior)) {
            top = i;
            most = n;
        }
    }
    for (int i = 0; i < count; i++) {
        uint64_t ni = relaxed(stats[i].ni);
        if (i != top && (long)ni_n(ni) + (long)ni_in_flight(ni) + extra >= most) return -1;
    }
    return node.first_edge + top;
}

// With `descend`, the root's edge once the search's move is decided, against the `left` visits still
// to come. The search's visits then go on under it, where the tree the next search starts from keeps
// them, rather than to moves that can't be played. -1 until then, and always without a fixed number
// of visits (`remaining` then is unbounded).
int decided_edge(Search& s, const Node& root, int left) {
    int32_t decided = relaxed(s.decided);
    if (decided < 0 && s.descend != DESCEND_OFF) {
        decided = leading_edge(s, root, left);
        int32_t none = -1;
        // the first worker's to decide it
        if (decided >= 0 && !__atomic_compare_exchange_n(&s.decided, &none, decided, false, __ATOMIC_RELAXED,
                                                          __ATOMIC_RELAXED))
            decided = none;
    }
    return decided;
}

inline int empties(uint64_t me, uint64_t opp) { return 64 - __builtin_popcountll(me | opp); }

inline int32_t alloc_node(Search& s, Batch* b) {
    if (b && b->use_slabs) {
        if (b->node_slab_cur == b->node_slab_end) {
            constexpr int SLAB = 64;  // 64 * 32B = 2048B = 32 cache lines, zero inter-worker false sharing
            b->node_slab_cur = s.nodes.allocate(SLAB);
            b->node_slab_end = b->node_slab_cur + SLAB;
        }
        return b->node_slab_cur++;
    }
    return s.nodes.allocate(1);
}

inline int32_t alloc_edges(Search& s, Batch& b, int count) {
    if (b.use_slabs) {
        if (b.edge_slab_cur + count > b.edge_slab_end) {
            constexpr int SLAB = 512;
            b.edge_slab_cur = s.edges.allocate(SLAB);
            b.edge_slab_end = b.edge_slab_cur + SLAB;
        }
        int32_t first = b.edge_slab_cur;
        b.edge_slab_cur += count;
        return first;
    }
    return s.edges.allocate(count);
}

int32_t new_node(Search& s, const Position& p, Batch* b = nullptr) {
    int32_t index = alloc_node(s, b);
    Node& node = s.nodes[index];
    node.set_position(p);
    node.first_edge = 0;
    node.value = 0.0f;
    node.num_edges = 0;
    node.pad1 = 0;
    node.pad2 = 0;
    return index;
}

// The node `edge` of `node` leads to, made now if it's the first traversal to take it. Of two at once,
// the node of the one that publishes it first; the other's is left unused.
int32_t child_of(Search& s, Batch& b, const Node& node, int32_t& child_slot, uint8_t action) {
    int32_t child = acquired(child_slot);
    if (child >= 0) return child;
    int32_t made = new_node(s, play(node.position(), action), &b);
    if (__atomic_compare_exchange_n(&child_slot, &child, made, false, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE))
        return made;
    return child;
}

// the visit of a whole path in flight, of a value for the player to move at its end
void back_up(Search& s, Batch& b, const PathStep* path, int length, float value, bool defer_root_w,
             bool defer_root_n = false, EdgeStats* const* path_stats = nullptr) {
    int64_t dw = to_fixed(value);
    constexpr uint64_t STEP_LAND = uint64_t(1) - (uint64_t(1) << 32);
    for (int i = length - 1; i >= 0; i--) {
        if (path_stats) {
            if (i > 1) __builtin_prefetch(path_stats[i - 1], 1, 3);
            if (i > 0) {
                EdgeStats* st = path_stats[i];
                __atomic_fetch_add(&st->w, -dw, __ATOMIC_RELAXED);
                __atomic_fetch_add(&st->ni, STEP_LAND, __ATOMIC_RELEASE);
            }
        } else {
            if (i > 0 && path[i - 1].edge >= 0)
                __builtin_prefetch(&s.edges.stats(path[i - 1].edge), 1, 3);
            if (path[i].edge >= 0) {
                EdgeStats& st = s.edges.stats(path[i].edge);
                __atomic_fetch_add(&st.w, -dw, __ATOMIC_RELAXED);
                __atomic_fetch_add(&st.ni, STEP_LAND, __ATOMIC_RELEASE);
            }
        }
        if (i == 0) {
            if (defer_root_n) {
                b.tally.root_n++;
                if (length == 1) __atomic_fetch_add(&s.root_total, 1u, __ATOMIC_RELAXED);
            } else if (length > 1) {
                __atomic_fetch_add(&s.root_ni, STEP_LAND, __ATOMIC_RELEASE);
            } else {
                __atomic_fetch_add(&s.root_ni, uint64_t(1), __ATOMIC_RELAXED);
            }
            if (defer_root_w)
                b.tally.root_w += dw;
            else
                __atomic_fetch_add(&s.root_w, dw, __ATOMIC_RELAXED);
        }
        dw = -dw;
    }
}

void write_observation(uint64_t me, uint64_t opp, float* out) {
    for (int i = 0; i < 64; i++) {
        out[i] = (float)((me >> i) & 1);
        out[64 + i] = (float)((opp >> i) & 1);
    }
}

// a random one of the 8, the top bits of splitmix64
inline int draw_symmetry(Search& s) {
    uint64_t z = __atomic_add_fetch(&s.rng, 0x9e3779b97f4a7c15ULL, __ATOMIC_RELAXED);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return (int)((z ^ (z >> 31)) >> 61);
}

// Expands a leaf from the evaluation of a node of the same position, if there's one. Its edges list the
// same legal moves in the same order.
bool reuse_evaluation(Search& s, Batch& b, int32_t index) {
    const Node& target = s.nodes[index];
    int32_t source = s.evaluated.find(target.me, target.opp, s.nodes);
    if (source < 0) return false;
    const Node& from = s.nodes[source];
    int count = acquired(from.num_edges);
    const EdgeSegment* fseg = s.edges.seg(from.first_edge);
    int32_t foff = EdgeSegment::off(from.first_edge);
    int32_t first = alloc_edges(s, b, count);
    EdgeSegment* dseg = s.edges.seg(first);
    int32_t doff = EdgeSegment::off(first);
    std::memset(dseg->stats + doff, 0, (size_t)count * sizeof(EdgeStats));
    for (int i = 0; i < count; i++) dseg->meta[doff + i] = EdgeMeta{fseg->meta[foff + i].prior, -1};
    std::memcpy(dseg->action + doff, fseg->action + foff, (size_t)count * sizeof(uint8_t));
    Node& node = s.nodes[index];
    node.first_edge = first;
    node.value = from.value;
    publish(node.num_edges, (uint8_t)count);
    return true;
}

// Fast exp(x) for x <= 0 (softmax exponents), accurate to < 1 ULP of float.
#if defined(__AVX512F__)
static inline __m512 fast_exp_neg_avx512(__m512 x) {
    const __m512 lo = _mm512_set1_ps(-87.33654475f);
    x = _mm512_max_ps(x, lo);
    const __m512 inv_ln2 = _mm512_set1_ps(1.44269504088896341f);
    const __m512 ln2_hi = _mm512_set1_ps(0.693359375f);
    const __m512 ln2_lo = _mm512_set1_ps(-2.12194440e-4f);
    __m512 k = _mm512_roundscale_ps(_mm512_mul_ps(x, inv_ln2), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512 r = _mm512_fnmadd_ps(k, ln2_hi, x);
    r = _mm512_fnmadd_ps(k, ln2_lo, r);
    __m512 p = _mm512_set1_ps(1.9875691500e-4f);
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.3981999507e-3f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(8.3334519073e-3f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(4.1665795894e-2f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.6666665459e-1f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(5.0000001201e-1f));
    p = _mm512_fmadd_ps(p, _mm512_mul_ps(r, r), _mm512_add_ps(r, _mm512_set1_ps(1.0f)));
    __m512i ki = _mm512_add_epi32(_mm512_cvtps_epi32(k), _mm512_set1_epi32(127));
    __m512 pow2k = _mm512_castsi512_ps(_mm512_slli_epi32(ki, 23));
    return _mm512_mul_ps(p, pow2k);
}
#elif defined(__AVX2__) && defined(__FMA__)
static inline __m256 fast_exp_neg_avx2(__m256 x) {
    const __m256 lo = _mm256_set1_ps(-87.33654475f);
    x = _mm256_max_ps(x, lo);
    const __m256 inv_ln2 = _mm256_set1_ps(1.44269504088896341f);
    const __m256 ln2_hi = _mm256_set1_ps(0.693359375f);
    const __m256 ln2_lo = _mm256_set1_ps(-2.12194440e-4f);
    __m256 k = _mm256_round_ps(_mm256_mul_ps(x, inv_ln2), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fnmadd_ps(k, ln2_hi, x);
    r = _mm256_fnmadd_ps(k, ln2_lo, r);
    __m256 p = _mm256_set1_ps(1.9875691500e-4f);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.3981999507e-3f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(8.3334519073e-3f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(4.1665795894e-2f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.6666665459e-1f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(5.0000001201e-1f));
    p = _mm256_fmadd_ps(p, _mm256_mul_ps(r, r), _mm256_add_ps(r, _mm256_set1_ps(1.0f)));
    __m256i ki = _mm256_add_epi32(_mm256_cvtps_epi32(k), _mm256_set1_epi32(127));
    __m256 pow2k = _mm256_castsi256_ps(_mm256_slli_epi32(ki, 23));
    return _mm256_mul_ps(p, pow2k);
}
#endif

static inline void compute_softmax(const float* raw, float top, float inv_temp, int count, float* priors) {
    float total = 0.0f;
#if defined(__AVX512F__)
    __m512 vtop = _mm512_set1_ps(top);
    __m512 vit = _mm512_set1_ps(inv_temp);
    __m512 vsum = _mm512_setzero_ps();
    int i = 0;
    for (; i + 16 <= count; i += 16) {
        __m512 x = _mm512_mul_ps(_mm512_sub_ps(_mm512_loadu_ps(raw + i), vtop), vit);
        __m512 e = fast_exp_neg_avx512(x);
        _mm512_storeu_ps(priors + i, e);
        vsum = _mm512_add_ps(vsum, e);
    }
    if (i < count) {
        __mmask16 m = (__mmask16)((1u << (count - i)) - 1u);
        __m512 x = _mm512_mul_ps(_mm512_sub_ps(_mm512_maskz_loadu_ps(m, raw + i), vtop), vit);
        __m512 e = _mm512_maskz_mov_ps(m, fast_exp_neg_avx512(x));
        _mm512_mask_storeu_ps(priors + i, m, e);
        vsum = _mm512_add_ps(vsum, e);
    }
    total = _mm512_reduce_add_ps(vsum);
    float inv_total = 1.0f / total;
    __m512 vinv = _mm512_set1_ps(inv_total);
    for (int j = 0; j < count; j += 16) {
        __mmask16 m = j + 16 <= count ? (__mmask16)0xFFFF : (__mmask16)((1u << (count - j)) - 1u);
        _mm512_mask_storeu_ps(priors + j, m, _mm512_mul_ps(_mm512_maskz_loadu_ps(m, priors + j), vinv));
    }
#elif defined(__AVX2__) && defined(__FMA__)
    __m256 vtop = _mm256_set1_ps(top);
    __m256 vit = _mm256_set1_ps(inv_temp);
    int i = 0;
    for (; i + 8 <= count; i += 8) {
        __m256 x = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(raw + i), vtop), vit);
        __m256 e = fast_exp_neg_avx2(x);
        _mm256_storeu_ps(priors + i, e);
        alignas(32) float tmp[8];
        _mm256_store_ps(tmp, e);
        for (int k = 0; k < 8; k++) total += tmp[k];
    }
    for (; i < count; i++) {
        float e = std::exp((raw[i] - top) * inv_temp);
        priors[i] = e;
        total += e;
    }
    float inv_total = 1.0f / total;
    for (int j = 0; j < count; j++) priors[j] *= inv_total;
#else
    for (int i = 0; i < count; i++) {
        float e = std::exp((raw[i] - top) * inv_temp);
        priors[i] = e;
        total += e;
    }
    float inv_total = 1.0f / total;
    for (int i = 0; i < count; i++) priors[i] *= inv_total;
#endif
}

// Expands `node` at `index` from `(logits, value)` and inserts into `s.evaluated` if `s.reuse`.
inline void expand_leaf(Search& s, Batch& b, int32_t index, uint8_t sym, const float* l, float value) {
    Node& node = s.nodes[index];
    uint64_t me = node.me, opp = node.opp;
    uint64_t eval_h = 0;
    if (s.reuse) {
        eval_h = Evaluated::hash(me, opp);
        s.evaluated.prefetch_write(eval_h);
    }
    uint64_t legal = legal_moves(me, opp);
    alignas(64) float raw[64];
    alignas(64) float priors[64];
    uint8_t actions[64];
    int count = 0;
    float top = -1e30f;
    if (legal) {
        if (sym == 0) {
            for (uint64_t m = legal; m; m &= m - 1) {
                int a = __builtin_ctzll(m);
                float v = l[a];
                actions[count] = (uint8_t)a;
                raw[count++] = v;
                if (v > top) top = v;
            }
        } else {
            const uint8_t* shown_at = SYMMETRIC_ACTIONS.to[sym];
            for (uint64_t m = legal; m; m &= m - 1) {
                int a = __builtin_ctzll(m);
                float v = l[shown_at[a]];
                actions[count] = (uint8_t)a;
                raw[count++] = v;
                if (v > top) top = v;
            }
        }
    } else {
        actions[0] = PASS;
        raw[0] = l[PASS];
        top = raw[0];
        count = 1;
    }
    if (count == 1) {
        priors[0] = 1.0f;
    } else {
        compute_softmax(raw, top, s.inverse_temperature, count, priors);
    }
    int32_t first = alloc_edges(s, b, count);
    EdgeSegment* dseg = s.edges.seg(first);
    int32_t doff = EdgeSegment::off(first);
    std::memset(dseg->stats + doff, 0, (size_t)count * sizeof(EdgeStats));
    for (int j = 0; j < count; j++) dseg->meta[doff + j] = EdgeMeta{priors[j], -1};
    std::memcpy(dseg->action + doff, actions, (size_t)count);
    node.first_edge = first;
    node.value = value;
    publish(node.num_edges, (uint8_t)count);
    if (s.reuse) s.evaluated.insert_hashed(eval_h, me, opp, index, s.nodes, b.eval_inserts, b.use_slabs);
}

// `search_collect`'s traversals, their paths kept in `b` until `apply`; each leaf's observation written
// to `out` as (2, 8, 8) floats when `out != nullptr`, or kept as oriented bitboards in `b.leaf_me/opp`
// for direct native evaluation. A traversal takes a visit of those left as it starts, and adds a
// virtual visit to each node and edge as it goes; reaching a leaf, it claims it (its virtual visit the
// first), or, if another traversal has, collides there.
int collect(Search& s, Batch& b, int batch, float* out, bool timed = false, bool defer_root_w = false,
            bool defer_root_n = false) {
    b.paths.clear();
    b.collisions.clear();
    b.leaf_ends.clear();
    b.collision_ends.clear();
    b.leaf_symmetries.clear();
    b.leaf_me.clear();
    b.leaf_opp.clear();
    int leaves = 0, visits = 0, collided = 0;
    while (visits < batch && collided <= s.max_collisions) {
        int left = INT_MAX;
        if (!timed) {
            // the visits left as this one is taken, it included
            left = __atomic_fetch_sub(&s.remaining, 1, __ATOMIC_RELAXED);
            if (left <= 0) {
                __atomic_fetch_add(&s.remaining, 1, __ATOMIC_RELAXED);
                break;
            }
        }
        b.path_len = 0;
        int32_t index = s.root;
        b.path[b.path_len++] = {index, -1};
        enum { LEAF, END, COLLISION } outcome;
        // whether the path so far took a decided move at each of our turns (see `Descend`); and
        // whether it did at the root, and below it
        bool chain = s.descend != DESCEND_OFF;
        bool descended = false, deeper = false;
        int depth = 0;
        uint64_t parent_ni = 0;
        while (true) {
            Node& node = s.nodes[index];
            if (node.terminated()) {
                outcome = END;
                break;
            }
            uint8_t count = acquired(node.num_edges);
            if (count == 0) {
                uint8_t expected = 0;
                if (__atomic_compare_exchange_n(&node.num_edges, &expected, Node::NUM_EDGES_CLAIMED, false,
                                                __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
                    outcome = LEAF;
                    break;
                }
                count = expected;
            }
            if (count == Node::NUM_EDGES_CLAIMED) {
                outcome = COLLISION;
                break;
            }
            int e = -1;
            if (chain && depth == 0) {
                e = decided_edge(s, node, left);
                descended = e >= 0;
                chain = descended;
            } else if (chain && depth % 2 == 0) {
                // our move `depth / 2` turns on, decided against this search's visits left and the
                // whole of each search up to it: their root rule keeps it, so visits to its other
                // moves would be lost by then
                if (s.descend == DESCEND_RECURSIVE && empties(node.me, node.opp) > s.solved_from)
                    e = leading_edge(s, node, (long)left + (long)(depth / 2) * s.budget);
                deeper = deeper || e >= 0;
                chain = e >= 0;
            }
            int32_t from_edge = b.path[b.path_len - 1].edge;
            EdgeSegment* eseg = s.edges.seg(node.first_edge);
            int32_t base_off = EdgeSegment::off(node.first_edge);
            if (depth == 0) {
                parent_ni = defer_root_n ? (uint64_t)relaxed(s.root_total) : relaxed(s.root_ni);
            }
            depth++;
            int32_t rel = e < 0 ? select_offset(s, node, eseg, base_off, count, from_edge, parent_ni)
                                : (e - node.first_edge);
            e = node.first_edge + rel;
            int32_t eoff = base_off + rel;
            int32_t known_child = acquired(eseg->meta[eoff].child);
            if (known_child >= 0) __builtin_prefetch(&s.nodes[known_child], 0, 3);
            if (b.path_len == 1) {
                if (defer_root_n)
                    __atomic_fetch_add(&s.root_total, 1u, __ATOMIC_RELAXED);
                else
                    __atomic_fetch_add(&s.root_ni, uint64_t(1) << 32, __ATOMIC_RELAXED);
            }
            EdgeStats* est = &eseg->stats[eoff];
            parent_ni = __atomic_fetch_add(&est->ni, uint64_t(1) << 32, __ATOMIC_RELAXED);
            index = known_child >= 0 ? known_child
                                     : child_of(s, b, node, eseg->meta[eoff].child, eseg->action[eoff]);
            b.path_stats[b.path_len] = est;
            b.path[b.path_len++] = {index, e};
        }
        if (outcome != COLLISION && descended) b.tally.descended++;
        if (outcome != COLLISION && deeper) b.tally.descended_deeper++;
        if (outcome == END) {
            back_up(s, b, b.path, b.path_len, s.nodes[index].reward(), defer_root_w, defer_root_n, b.path_stats);
            visits++;
        } else if (outcome == LEAF && s.reuse && reuse_evaluation(s, b, index)) {
            back_up(s, b, b.path, b.path_len, s.nodes[index].value, defer_root_w, defer_root_n, b.path_stats);
            visits++;
            b.tally.reused++;
        } else if (outcome == LEAF) {
            b.paths.insert(b.paths.end(), b.path, b.path + b.path_len);
            b.leaf_ends.push_back((int32_t)b.paths.size());
            int symmetry = s.random_symmetry ? draw_symmetry(s) : 0;
            b.leaf_symmetries.push_back((uint8_t)symmetry);
            const Node& leaf = s.nodes[index];
            uint64_t sme = symmetry ? symmetric_bits(leaf.me, symmetry) : leaf.me;
            uint64_t sopp = symmetry ? symmetric_bits(leaf.opp, symmetry) : leaf.opp;
            if (out) {
                write_observation(sme, sopp, out + (size_t)leaves * 128);
            } else {
                b.leaf_me.push_back(sme);
                b.leaf_opp.push_back(sopp);
            }
            leaves++;
            visits++;
        } else {
            // a visit of none: given back
            if (!timed) __atomic_fetch_add(&s.remaining, 1, __ATOMIC_RELAXED);
            b.collisions.insert(b.collisions.end(), b.path, b.path + b.path_len);
            b.collision_ends.push_back((int32_t)b.collisions.size());
            collided++;
        }
    }
    b.tally.visits += visits;
    b.tally.collisions += collided;
    return leaves;
}

// the evaluations of the leaves `collect` put in `b`, and its collisions undone
void apply(Search& s, Batch& b, const float* logits, const float* values, bool defer_root_w = false,
           bool defer_root_n = false) {
    int leaves = (int)b.leaf_ends.size();
    int start = 0;
    for (int i = 0; i < leaves; i++) {
        int end = b.leaf_ends[i];
        int32_t index = b.paths[end - 1].node;
        expand_leaf(s, b, index, b.leaf_symmetries[i], logits + (size_t)i * 65, values[i]);
        back_up(s, b, b.paths.data() + start, end - start, values[i], defer_root_w, defer_root_n);
        start = end;
    }
    int from = 0;
    for (int32_t end : b.collision_ends) {
        for (int i = from; i < end; i++) {
            const PathStep& step = b.collisions[i];
            if (i == from && end - from > 1) {
                if (defer_root_n)
                    __atomic_fetch_sub(&s.root_total, 1u, __ATOMIC_RELAXED);
                else
                    __atomic_fetch_add(&s.root_ni, -(uint64_t(1) << 32), __ATOMIC_RELEASE);
            }
            if (step.edge >= 0)
                __atomic_fetch_add(&s.edges.stats(step.edge).ni, -(uint64_t(1) << 32), __ATOMIC_RELEASE);
        }
        from = end;
    }
}

// a caller's traversals added to the search's totals
void count_up(Search& s, Tally& tally) {
    s.visits_total += (int)tally.visits;
    s.collisions_total += (int)tally.collisions;
    s.reused_total += tally.reused;
    s.descended_total += tally.descended;
    s.descended_deeper_total += tally.descended_deeper;
    s.root_ni += (uint64_t)tally.root_n;
    s.root_w += tally.root_w;
    tally = Tally{};
}

}  // namespace

extern "C" {

Search* search_new(int mode, float weight, float c_init, float prior_temperature, int max_collisions,
                   int random_symmetry, int reuse, int descend, uint64_t seed) {
    Search* s = new Search();
    s->mode = mode;
    s->weight = weight;
    s->c_init = c_init;
    for (int v = 0; v < Search::SCALE_LUT_SIZE; v++)
        s->scale_lut[v] = (c_init + std::log(((float)v + C_BASE + 1.0f) / C_BASE)) * std::sqrt((float)v);
    s->inverse_temperature = 1.0f / prior_temperature;
    s->max_collisions = max_collisions;
    s->random_symmetry = random_symmetry != 0;
    s->reuse = reuse != 0;
    s->descend = descend;
    s->decided = -1;
    s->budget = 0;
    s->solved_from = 0;
    s->descended_total = 0;
    s->descended_deeper_total = 0;
    s->rng = seed;
    s->root = -1;
    s->remaining = 0;
    s->collisions_total = 0;
    s->visits_total = 0;
    s->reused_total = 0;
    return s;
}

void search_free(Search* s) { delete s; }

// A position given whole, its tree cleared: `me` the discs of the player to move, `opp` the other's.
void search_set_position(Search* s, uint64_t me, uint64_t opp) {
    s->nodes.clear();
    s->edges.clear();
    s->evaluated.clear();
    Position p{};
    p.me = me;
    p.opp = opp;
    s->root = new_node(*s, p);
    s->root_ni = 0;
    s->root_w = 0;
    s->decided = -1;
}

// A copy of the search, tree and settings, that goes on by itself; with `descend` a `Descend`, that
// setting changed (-1 keeps it).
Search* search_clone(const Search* s, int descend) {
    Search* copy = new Search(*s);
    if (descend >= 0) copy->descend = descend;
    return copy;
}

// First-play urgency below the root and at it (see `Fpu`); by default -1, a loss, at both.
void search_set_fpu(Search* s, float value, int relative, float root_value, int root_relative) {
    s->fpu = Fpu{value, relative != 0};
    s->root_fpu = Fpu{root_value, root_relative != 0};
}

// Positions with `empties` or fewer the player solves rather than searches (see `Search::solved_from`).
void search_set_solved_from(Search* s, int empties) { s->solved_from = empties; }

// the game's start: black to move
void search_reset(Search* s) { search_set_position(s, (1ULL << 28) | (1ULL << 35), (1ULL << 27) | (1ULL << 36)); }

// the search for a move: `visits` more of the tree, each a leaf to evaluate or a game's end reached
void search_begin(Search* s, int visits) {
    s->remaining = visits;
    s->budget = visits;
    s->decided = -1;
}

int search_remaining(const Search* s) { return s->remaining; }

// Up to `batch` traversals, as many as are left, each ending in a leaf to evaluate (whose observation
// is written to `out`, (batch, 2, 8, 8), in the symmetry drawn for it if the search draws them, and which
// `search_apply` takes the evaluation of, in that same symmetry), or a game's
// end, which counts as a visit without one. A traversal ending in a leaf already in flight is a
// collision: it visits nothing, but counts against the edges it took until `search_apply`. After
// `max_collisions` of them the batch stops short. Returns the leaves.
int search_collect(Search* s, int batch, float* out) {
    int leaves = collect(*s, s->batch, batch, out);
    count_up(*s, s->batch.tally);
    return leaves;
}

// The evaluations of the leaves `search_collect` returned, (leaves, 65) policy logits and (leaves) values.
void search_apply(Search* s, const float* logits, const float* values) { apply(*s, s->batch, logits, values); }

int search_num_legal(const Search* s) {
    const Node& r = s->nodes[s->root];
    uint64_t legal = legal_moves(r.me, r.opp);
    return legal ? __builtin_popcountll(legal) : 1;
}

// A legal action, the first of them.
int search_first_legal(const Search* s) {
    const Node& r = s->nodes[s->root];
    uint64_t legal = legal_moves(r.me, r.opp);
    return legal ? __builtin_ctzll(legal) : PASS;
}

// Whether the root has its edges, or is the game's end and has none to have (or there's no root).
int search_expanded(const Search* s) {
    if (s->root < 0) return 1;
    const Node& root = s->nodes[s->root];
    uint8_t ne = acquired(root.num_edges);
    return (ne > 0 && ne < Node::NUM_EDGES_CLAIMED) || root.terminated();
}

// The most visited action, the higher prior of equals; with the root not yet expanded (a search
// halted before its first evaluation), the first legal one.
int search_best_action(const Search* s) {
    const Node& root = s->nodes[s->root];
    if (root.num_edges == 0 || root.num_edges == Node::NUM_EDGES_CLAIMED) return search_first_legal(s);
    const EdgeSegment* seg = s->edges.seg(root.first_edge);
    int32_t off = EdgeSegment::off(root.first_edge);
    int best = -1;
    int most = -1;
    float prior = -1;
    for (int i = 0; i < root.num_edges; i++) {
        int32_t n = (int32_t)ni_n(seg->stats[off + i].ni);
        float p = seg->meta[off + i].prior;
        if (n > most || (n == most && p > prior)) {
            most = n;
            prior = p;
            best = seg->action[off + i];
        }
    }
    return best >= 0 ? best : search_first_legal(s);
}

// `out`, (65): the root's edges' visits
void search_visits(const Search* s, int32_t* out) {
    std::memset(out, 0, 65 * sizeof(int32_t));
    const Node& root = s->nodes[s->root];
    if (root.num_edges == 0 || root.num_edges == Node::NUM_EDGES_CLAIMED) return;
    const EdgeSegment* seg = s->edges.seg(root.first_edge);
    int32_t off = EdgeSegment::off(root.first_edge);
    for (int i = 0; i < root.num_edges; i++) {
        out[seg->action[off + i]] = (int32_t)ni_n(seg->stats[off + i].ni);
    }
}

// `out`, (65): the root's edges' priors, as its search used them (at its prior temperature); 0 for
// actions it has no edge for
void search_priors(const Search* s, float* out) {
    std::memset(out, 0, 65 * sizeof(float));
    const Node& root = s->nodes[s->root];
    if (root.num_edges == 0 || root.num_edges == Node::NUM_EDGES_CLAIMED) return;
    const EdgeSegment* seg = s->edges.seg(root.first_edge);
    int32_t off = EdgeSegment::off(root.first_edge);
    for (int i = 0; i < root.num_edges; i++) {
        out[seg->action[off + i]] = seg->meta[off + i].prior;
    }
}

float search_root_q(const Search* s) {
    uint32_t n = ni_n(s->root_ni);
    return n ? (float)((double)s->root_w / (W_SCALE * (double)n)) : 0;
}

// Moves the root down the tree, keeping what it searched under the action.
void search_play(Search* s, int action) {
    s->decided = -1;
    Node& root = s->nodes[s->root];
    if (root.num_edges > 0 && root.num_edges < Node::NUM_EDGES_CLAIMED) {
        const EdgeSegment* seg = s->edges.seg(root.first_edge);
        int32_t off = EdgeSegment::off(root.first_edge);
        for (int i = 0; i < root.num_edges; i++) {
            if (seg->action[off + i] == action && seg->meta[off + i].child >= 0) {
                s->root_ni = seg->stats[off + i].ni;
                s->root_w = -seg->stats[off + i].w;
                s->root = seg->meta[off + i].child;
                return;
            }
        }
    }
    Position next = play(root.position(), action);
    s->root = new_node(*s, next);
    s->root_ni = 0;
    s->root_w = 0;
}

// Room for `nodes` nodes and `edges` edges made now, and the table of evaluated positions for
// `positions`, all kept when the tree is started afresh (`search_set_position`). The tree's storage
// never moves, so growing it holds up no one; reserved, it's on hand at once rather than a segment at a
// time. Its nodes and edges cost memory only as they're used; the table's entries land all over it (see
// `Evaluated`). Returns 0 if the memory couldn't be had, what was made kept.
int search_reserve(Search* s, long nodes, long edges, long positions) {
    if (!s->nodes.reserve(nodes) || !s->edges.reserve(edges)) return 0;
    try {
        s->evaluated.reserve((size_t)positions, s->nodes);
        return 1;
    } catch (const std::exception&) {
        return 0;
    }
}

// (nodes, edges) the tree has room for before it makes more
void search_capacity(const Search* s, long* out) {
    out[0] = (long)s->nodes.capacity();
    out[1] = (long)s->edges.capacity();
}

// the edges handed out, those an allocation skipped at a segment's end included
long search_num_edges(const Search* s) { return (long)s->edges.used; }

// Ends an engine's search of `s` under way, and any started while it's set, at once (the batches in
// flight finished); safe from any thread. 0 lets searches run again.
void search_halt(Search* s, int halted) { s->halted.on.store(halted != 0); }

// (me, opp, passed, terminated) of the root
void search_position(const Search* s, uint64_t* me, uint64_t* opp, int* passed, int* terminated) {
    const Node& r = s->nodes[s->root];
    *me = r.me;
    *opp = r.opp;
    *passed = r.passed();
    *terminated = r.terminated();
}

// The result at the root, a game's end, for the player to move.
float search_reward(const Search* s) { return s->nodes[s->root].reward(); }

long search_collisions(const Search* s) { return s->collisions_total; }

long search_total_visits(const Search* s) { return s->visits_total; }

// leaves that took an evaluation from the tree rather than the network
long search_reused(const Search* s) { return s->reused_total; }

// visits a decided move took at the root (see `decided_edge`), and visits one took below it
long search_descended(const Search* s) { return s->descended_total; }
long search_descended_deeper(const Search* s) { return s->descended_deeper_total; }

long search_num_nodes(const Search* s) { return (long)s->nodes.used; }

// the nodes of the tree under the root, the root's own included: what a search from it starts with
long search_subtree_nodes(const Search* s) {
    long count = 0;
    std::vector<int32_t> stack{s->root};
    while (!stack.empty()) {
        const Node& node = s->nodes[stack.back()];
        stack.pop_back();
        count++;
        if (node.num_edges == 0 || node.num_edges == Node::NUM_EDGES_CLAIMED) continue;
        const EdgeSegment* seg = s->edges.seg(node.first_edge);
        int32_t off = EdgeSegment::off(node.first_edge);
        for (int i = 0; i < node.num_edges; i++)
            if (seg->meta[off + i].child >= 0) stack.push_back(seg->meta[off + i].child);
    }
    return count;
}

// Checks the tree under the root against what its visits imply, for tests of searches with several
// workers: an evaluated node's visits are its evaluation's and its edges' (each visit to it but the
// first goes on down one), and so are its values; a game's end's are its result each; nothing is in
// flight once a search is done; and every node an edge leads to has been evaluated or ends the game.
// `out`: nodes checked, those whose visits don't add up, counters still in flight, nodes linked but
// not evaluated, and the largest gap between a node's sum of values and its parts' (float rounding
// apart, 0).
void search_audit(const Search* s, double* out) {
    long checked = 0, uneven = 0, flying = 0, unevaluated = 0;
    double gap = 0;
    // (node, the edge to it, -1 for the root)
    std::vector<std::pair<int32_t, int32_t>> stack{{s->root, -1}};
    while (!stack.empty()) {
        auto [index, from] = stack.back();
        stack.pop_back();
        const Node& node = s->nodes[index];
        checked++;
        uint64_t ni = from < 0 ? s->root_ni : s->edges.stats(from).ni;
        long n = (long)ni_n(ni);
        double w = (from < 0 ? (double)s->root_w : -(double)s->edges.stats(from).w) / W_SCALE;
        bool claimed = node.num_edges == Node::NUM_EDGES_CLAIMED;
        if (claimed || ni_in_flight(ni)) flying++;
        if (node.terminated()) {
            gap = std::max(gap, std::fabs(w - (double)n * node.reward()));
            continue;
        }
        if (node.num_edges == 0 || claimed) {
            if (from >= 0 || n > 0 || claimed) unevaluated++;
            continue;
        }
        long below = 0;
        double parts = node.value;
        const EdgeSegment* seg = s->edges.seg(node.first_edge);
        int32_t off = EdgeSegment::off(node.first_edge);
        for (int i = 0; i < node.num_edges; i++) {
            const EdgeStats& st = seg->stats[off + i];
            uint32_t en = ni_n(st.ni), ef = ni_in_flight(st.ni);
            below += en;
            parts += (double)st.w / W_SCALE;
            if (seg->meta[off + i].child >= 0) stack.push_back({seg->meta[off + i].child, node.first_edge + i});
            else if (en || ef) uneven++;
        }
        if (n != 1 + below) uneven++;
        gap = std::max(gap, std::fabs(w - parts));
    }
    out[0] = (double)checked;
    out[1] = (double)uneven;
    out[2] = (double)flying;
    out[3] = (double)unevaluated;
    out[4] = gap;
}

void search_legal(const Search* s, int32_t* out) {
    const Node& r = s->nodes[s->root];
    std::memset(out, 0, 65 * sizeof(int32_t));
    uint64_t legal = legal_moves(r.me, r.opp);
    if (!legal) out[PASS] = 1;
    for (uint64_t m = legal; m; m &= m - 1) out[__builtin_ctzll(m)] = 1;
}

uint64_t search_symmetric_bits(uint64_t x, int symmetry) { return symmetric_bits(x, symmetry); }

int search_symmetric_action(int action, int symmetry) { return SYMMETRIC_ACTIONS.to[symmetry][action]; }

// An engine: a network compiled by OpenVINO for `threads` workers, each with its own requests on a core,
// which search a tree together, each collecting up to `batch` leaves, evaluating them while the others
// go on, and backing them up. The tree is shared with no lock over it (see `relaxed`); its virtual
// visits keep their traversals apart, as a batch's are. Python only starts a move's search and reads its result.
struct alignas(64) Worker {
    std::vector<float> observations;  // (batch, 2, 8, 8)
    // a request for each number of leaves, 1 to batch, their input `observations`, with OpenVINO
    std::vector<ov::InferRequest> requests;
    // or the native network's buffers, and its outputs
    std::unique_ptr<net::Scratch> scratch;
    std::vector<float> logits, values;
    Batch batch;
};

struct Engine {
    ov::Core core;
    std::vector<ov::CompiledModel> models;
    // the native network, if it has one rather than OpenVINO's
    const net::Net* network = nullptr;
    std::vector<Worker> workers;
    int batch;
    long calls = 0;
    long leaves = 0;
    double infer_seconds = 0;
};

Engine* engine_new(const char* model_path, const char* precision, int threads, int batch) {
    try {
        Engine* engine = new Engine();
        engine->batch = batch;
        engine->workers.resize(threads);
        auto network = engine->core.read_model(model_path);
        ov::element::Type type = std::string(precision) == "bf16" ? ov::element::bf16 : ov::element::f32;
        std::vector<std::shared_ptr<ov::Model>> sized;
        for (int k = 1; k <= batch; k++) {
            auto copy = network->clone();
            copy->reshape({{copy->input().get_any_name(), ov::PartialShape{k, 2, 8, 8}}});
            sized.push_back(copy);
        }
        // a model of each size for each worker, one thread and one stream each, compiled in parallel
        engine->models.resize((size_t)threads * batch);
        std::vector<std::thread> compiling;
        for (int t = 0; t < threads; t++) {
            compiling.emplace_back([engine, &sized, type, t, batch] {
                Worker& w = engine->workers[t];
                w.observations.assign((size_t)batch * 128, 0.0f);
                for (int k = 1; k <= batch; k++) {
                    ov::CompiledModel& m = engine->models[(size_t)t * batch + k - 1];
                    m = engine->core.compile_model(sized[k - 1], "CPU", ov::inference_num_threads(1),
                                                   ov::num_streams(1), ov::hint::inference_precision(type),
                                                   ov::hint::enable_cpu_pinning(false));
                    ov::InferRequest request = m.create_infer_request();
                    request.set_input_tensor(
                        ov::Tensor(ov::element::f32, ov::Shape{(size_t)k, 2, 8, 8}, w.observations.data()));
                    request.infer();
                    w.requests.push_back(request);
                }
            });
        }
        for (auto& c : compiling) c.join();
        return engine;
    } catch (const std::exception& e) {
        fprintf(stderr, "engine_new: %s\n", e.what());
        return nullptr;
    }
}

// An engine of the native network `n` (see `cpu_net.h`), which must outlive it.
Engine* engine_new_net(const net::Net* n, int threads, int batch) {
    if (!NET_NATIVE) return nullptr;
    Engine* engine = new Engine();
    engine->network = n;
    engine->batch = batch;
    engine->workers.resize(threads);
    for (Worker& w : engine->workers) {
        w.observations.assign((size_t)batch * 128, 0.0f);
        w.scratch = std::make_unique<net::Scratch>(*n);
        w.logits.assign((size_t)batch * 65, 0.0f);
        w.values.assign(batch, 0.0f);
    }
    return engine;
}

void engine_free(Engine* engine) { delete engine; }

// Waits until a leaf the batch collided on is evaluated (the traversal in flight to it applied),
// the search stops, or 2 ms pass: tried again at once, the same traversal would likely collide again.
// Spins with pause in userspace first (avoiding sched_yield / sleep_for timer-slack stalls of 1-2 ms),
// then yields/sleeps only if the wait is genuinely long.
void await_collided(const Search& s, const Batch& b, const std::atomic<bool>& stop) {
    using clock = std::chrono::steady_clock;
    auto ready = [&]() {
        for (int32_t end : b.collision_ends) {
            uint8_t ne = acquired(s.nodes[b.collisions[end - 1].node].num_edges);
            if (ne > 0 && ne < Node::NUM_EDGES_CLAIMED) return true;
        }
        return false;
    };
    if (ready()) return;
    auto start = clock::now();
    while (!stop.load(std::memory_order_relaxed)) {
        for (int k = 0; k < 32; k++) {
            cpu_pause();
            if (ready()) return;
        }
        auto waited = clock::now() - start;
        if (waited >= std::chrono::milliseconds(2)) return;
        if (waited >= std::chrono::microseconds(150))
            std::this_thread::sleep_for(std::chrono::microseconds(20));
        else if (waited >= std::chrono::microseconds(50))
            std::this_thread::yield();
    }
}

// A search on a clock with `stop_decided` ends once its move can't change: the root's most visited
// edge leads every other by more than the visits the time left would bring at the rate it has gone
// so far (`leading_edge`). Each worker checks every so many of its backups, once the rate means
// something.
constexpr long DECIDED_CHECK_EVERY = 16;
constexpr long DECIDED_MIN_VISITS = 256;

static bool decided_on_clock(const Search& s, long visits_before, double elapsed, double left) {
    const Node& root = s.nodes[s.root];
    uint8_t ne = acquired(root.num_edges);
    int count = (ne == Node::NUM_EDGES_CLAIMED) ? 0 : (int)ne;
    long done = (long)ni_n(relaxed(s.root_ni)) - visits_before;
    if (count < 2 || done < DECIDED_MIN_VISITS || elapsed <= 0) return count == 1;
    long extra = (long)(done / elapsed * left) + 1;
    return leading_edge(s, root, extra) >= 0;
}

static inline uint64_t read_tsc() {
#if defined(__x86_64__)
    return __builtin_ia32_rdtsc();
#elif defined(__aarch64__)
    uint64_t v;
    asm volatile("mrs %0, cntvct_el0" : "=r"(v));
    return v;
#else
    return 0;
#endif
}

#if defined(__x86_64__)
static constexpr bool HAS_FAST_TSC = true;
// ~10-15 us at typical 2.5-4 GHz invariant TSC: above this, check the wall clock every iteration.
static constexpr uint64_t SLOW_EVAL_TICKS = 40000;
#elif defined(__aarch64__)
static constexpr bool HAS_FAST_TSC = true;
// ~4-15 us at typical 24-100 MHz cntvct_el0.
static constexpr uint64_t SLOW_EVAL_TICKS = 360;
#else
static constexpr bool HAS_FAST_TSC = false;
static constexpr uint64_t SLOW_EVAL_TICKS = 0;
#endif

// Non-atomic backup for single-threaded `engine_search` (`threads == 1, batch == 1`): avoids `LOCK`
// instructions when no other worker exists.
static inline void back_up_single(Search& s, Batch& b, int length, float value, bool defer_root_w, bool defer_root_n) {
    int64_t dw = to_fixed(value);
    constexpr uint64_t STEP_LAND = uint64_t(1) - (uint64_t(1) << 32);
    for (int i = length - 1; i >= 1; i--) {
        EdgeStats* st = b.path_stats[i];
        st->w -= dw;
        st->ni += STEP_LAND;
        dw = -dw;
    }
    if (defer_root_n) {
        b.tally.root_n++;
        if (length == 1) s.root_total++;
    } else if (length > 1) {
        s.root_ni += STEP_LAND;
    } else {
        s.root_ni += 1;
    }
    if (defer_root_w)
        b.tally.root_w += dw;
    else
        s.root_w += dw;
}

// Searches `s`'s tree with all the engine's workers: `visits` visits, or with none, until `seconds`
// pass and the root is expanded (or, with `stop_decided`, its move is decided: `decided_on_clock`), or
// either way until halted (`search_halt`). Batches in flight then are finished. Returns the leaves
// evaluated.
long engine_search(Engine* engine, Search* s, int visits, double seconds, int stop_decided) {
    using clock = std::chrono::steady_clock;
    auto start = clock::now();
    uint64_t tsc_start = read_tsc();
    auto deadline = start + std::chrono::duration_cast<clock::duration>(std::chrono::duration<double>(seconds));
    bool timed = visits <= 0;
    bool tight_clock = timed && seconds <= 0.005;
    s->remaining = timed ? INT_MAX : visits;
    s->budget = timed ? 0 : visits;
    s->decided = -1;
    bool watch = timed && stop_decided && s->root >= 0;
    long visits_before = watch ? (long)ni_n(s->root_ni) : 0;
    bool defer_root_w = !s->root_fpu.relative;
    bool defer_root_n = !watch && !s->root_fpu.relative && s->weight == 1.0f;
    if (defer_root_n) s->root_total = ni_n(s->root_ni) + ni_in_flight(s->root_ni);
    bool parallel = engine->workers.size() > 1;
    bool fast_one = engine->network != nullptr && engine->batch == 1 && s->descend == DESCEND_OFF;
    std::atomic<bool> stop{false};
    struct alignas(64) Done {
        long calls = 0, leaves = 0;
        double inferring = 0;
        uint64_t infer_ticks = 0;
    };
    std::vector<Done> done(engine->workers.size());
    auto work = [&](size_t t) {
        Worker& w = engine->workers[t];
        w.batch.use_slabs = parallel;
        w.batch.reset_slabs();
        Done& mine = done[t];
        long iters = 0;
        bool slow_eval = false;
        uint32_t root_delta = 0;
        while (true) {
            bool check_clock = timed && (tight_clock || slow_eval || (iters & 7) == 0);
            bool check = watch && mine.calls % DECIDED_CHECK_EVERY == 0;
            if (stop.load(std::memory_order_relaxed) || s->halted.on.load(std::memory_order_relaxed)) {
                stop.store(true, std::memory_order_relaxed);
                break;
            }
            if (check_clock || check) {
                auto now = clock::now();
                if ((timed && now >= deadline && search_expanded(s)) ||
                    (check && decided_on_clock(*s, visits_before, std::chrono::duration<double>(now - start).count(),
                                               std::chrono::duration<double>(deadline - now).count()))) {
                    stop.store(true, std::memory_order_relaxed);
                    break;
                }
            }
            iters++;
            if (!timed && (parallel ? relaxed(s->remaining) : s->remaining) <= 0) break;

            if (fast_one && !parallel) {
                Batch& b = w.batch;
                if (!timed) {
                    if (s->remaining <= 0) break;
                    s->remaining--;
                }
                b.path_len = 0;
                int32_t index = s->root;
                b.path[b.path_len++] = {index, -1};
                enum { LEAF, END } outcome;
                uint64_t parent_ni = 0;
                int depth = 0;
                while (true) {
                    Node& node = s->nodes[index];
                    if (node.terminated()) {
                        outcome = END;
                        break;
                    }
                    uint8_t count = node.num_edges;
                    if (count == 0) {
                        outcome = LEAF;
                        break;
                    }
                    int32_t from_edge = b.path[b.path_len - 1].edge;
                    if (depth == 0) {
                        if (defer_root_n)
                            parent_ni = (uint64_t)(s->root_total++);
                        else
                            parent_ni = s->root_ni;
                    }
                    depth++;
                    EdgeSegment* eseg = s->edges.seg(node.first_edge);
                    int32_t base_off = EdgeSegment::off(node.first_edge);
                    int32_t rel = select_offset(*s, node, eseg, base_off, count, from_edge, parent_ni);
                    int32_t e = node.first_edge + rel;
                    int32_t eoff = base_off + rel;
                    if (b.path_len == 1 && !defer_root_n) s->root_ni += uint64_t(1) << 32;
                    EdgeStats* est = &eseg->stats[eoff];
                    parent_ni = est->ni;
                    est->ni = parent_ni + (uint64_t(1) << 32);
                    int32_t child = eseg->meta[eoff].child;
                    if (child < 0) {
                        child = new_node(*s, play(node.position(), eseg->action[eoff]), &b);
                        eseg->meta[eoff].child = child;
                    }
                    index = child;
                    b.path_stats[b.path_len] = est;
                    b.path[b.path_len++] = {index, e};
                }
                if (outcome == END) {
                    back_up_single(*s, b, b.path_len, s->nodes[index].reward(), defer_root_w, defer_root_n);
                    b.tally.visits++;
                } else if (s->reuse && reuse_evaluation(*s, b, index)) {
                    back_up_single(*s, b, b.path_len, s->nodes[index].value, defer_root_w, defer_root_n);
                    b.tally.visits++;
                    b.tally.reused++;
                } else {
                    int sym = s->random_symmetry ? draw_symmetry(*s) : 0;
                    const Node& leaf = s->nodes[index];
                    uint64_t sme = sym ? symmetric_bits(leaf.me, sym) : leaf.me;
                    uint64_t sopp = sym ? symmetric_bits(leaf.opp, sym) : leaf.opp;
                    b.tally.visits++;
                    if constexpr (HAS_FAST_TSC) {
                        uint64_t c0 = read_tsc();
                        net::forward_bits(*engine->network, *w.scratch, sme, sopp, w.logits.data(), w.values.data());
                        uint64_t dt_ticks = read_tsc() - c0;
                        mine.infer_ticks += dt_ticks;
                        slow_eval = dt_ticks > SLOW_EVAL_TICKS;
                    } else {
                        auto t0 = clock::now();
                        net::forward_bits(*engine->network, *w.scratch, sme, sopp, w.logits.data(), w.values.data());
                        double dt_s = std::chrono::duration<double>(clock::now() - t0).count();
                        mine.inferring += dt_s;
                        slow_eval = dt_s > 15e-6;
                    }
                    expand_leaf(*s, b, index, (uint8_t)sym, w.logits.data(), w.values[0]);
                    back_up_single(*s, b, b.path_len, w.values[0], defer_root_w, defer_root_n);
                    mine.calls++;
                    mine.leaves++;
                }
                continue;
            }

            if (fast_one) {
                Batch& b = w.batch;
                int collided = 0;
                bool got_leaf = false, got_visit = false;
                uint8_t leaf_sym = 0;
                uint64_t leaf_me = 0, leaf_opp = 0;
                int32_t leaf_idx = -1;
                while (collided <= s->max_collisions) {
                    if (!timed) {
                        int left = __atomic_fetch_sub(&s->remaining, 1, __ATOMIC_RELAXED);
                        if (left <= 0) {
                            __atomic_fetch_add(&s->remaining, 1, __ATOMIC_RELAXED);
                            break;
                        }
                    }
                    b.path_len = 0;
                    int32_t index = s->root;
                    b.path[b.path_len++] = {index, -1};
                    enum { LEAF, END, COLLISION } outcome;
                    uint64_t parent_ni = 0;
                    int depth = 0;
                    while (true) {
                        Node& node = s->nodes[index];
                        if (node.terminated()) {
                            outcome = END;
                            break;
                        }
                        uint8_t count = acquired(node.num_edges);
                        if (count == 0) {
                            uint8_t expected = 0;
                            if (__atomic_compare_exchange_n(&node.num_edges, &expected, Node::NUM_EDGES_CLAIMED, false,
                                                            __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
                                outcome = LEAF;
                                break;
                            }
                            count = expected;
                        }
                        if (count == Node::NUM_EDGES_CLAIMED) {
                            outcome = COLLISION;
                            break;
                        }
                        int32_t from_edge = b.path[b.path_len - 1].edge;
                        EdgeSegment* eseg = s->edges.seg(node.first_edge);
                        int32_t base_off = EdgeSegment::off(node.first_edge);
                        uint32_t rt_val = 0;
                        if (depth == 0) {
                            if (defer_root_n) {
                                rt_val = relaxed(s->root_total);
                                parent_ni = (uint64_t)(rt_val + root_delta);
                            } else {
                                parent_ni = relaxed(s->root_ni);
                            }
                        }
                        depth++;
                        int32_t rel = select_offset(*s, node, eseg, base_off, count, from_edge, parent_ni);
                        int32_t e = node.first_edge + rel;
                        int32_t eoff = base_off + rel;
                        // Overlap next node's cache-line fetch with the serializing atomic RMWs below
                        int32_t known_child = acquired(eseg->meta[eoff].child);
                        if (known_child >= 0) __builtin_prefetch(&s->nodes[known_child], 0, 3);
                        if (b.path_len == 1) {
                            if (defer_root_n) {
                                root_delta++;
                                if (rt_val < 64 || root_delta >= 8) {
                                    __atomic_fetch_add(&s->root_total, root_delta, __ATOMIC_RELAXED);
                                    root_delta = 0;
                                }
                            } else {
                                __atomic_fetch_add(&s->root_ni, uint64_t(1) << 32, __ATOMIC_RELAXED);
                            }
                        }
                        EdgeStats* est = &eseg->stats[eoff];
                        parent_ni = __atomic_fetch_add(&est->ni, uint64_t(1) << 32, __ATOMIC_RELAXED);
                        index = known_child >= 0 ? known_child
                                                 : child_of(*s, b, node, eseg->meta[eoff].child, eseg->action[eoff]);
                        b.path_stats[b.path_len] = est;
                        b.path[b.path_len++] = {index, e};
                    }
                    if (outcome == END) {
                        back_up(*s, b, b.path, b.path_len, s->nodes[index].reward(), defer_root_w, defer_root_n,
                                b.path_stats);
                        b.tally.visits++;
                        got_visit = true;
                        break;
                    } else if (outcome == LEAF && s->reuse && reuse_evaluation(*s, b, index)) {
                        back_up(*s, b, b.path, b.path_len, s->nodes[index].value, defer_root_w, defer_root_n,
                                b.path_stats);
                        b.tally.visits++;
                        b.tally.reused++;
                        got_visit = true;
                        break;
                    } else if (outcome == LEAF) {
                        int sym = s->random_symmetry ? draw_symmetry(*s) : 0;
                        const Node& leaf = s->nodes[index];
                        leaf_sym = (uint8_t)sym;
                        leaf_me = sym ? symmetric_bits(leaf.me, sym) : leaf.me;
                        leaf_opp = sym ? symmetric_bits(leaf.opp, sym) : leaf.opp;
                        leaf_idx = index;
                        b.tally.visits++;
                        got_leaf = true;
                        got_visit = true;
                        break;
                    } else {
                        if (!timed) __atomic_fetch_add(&s->remaining, 1, __ATOMIC_RELAXED);
                        if (collided == 0) {
                            b.collisions.clear();
                            b.collision_ends.clear();
                        }
                        b.collisions.insert(b.collisions.end(), b.path, b.path + b.path_len);
                        b.collision_ends.push_back((int32_t)b.collisions.size());
                        collided++;
                    }
                }
                b.tally.collisions += collided;
                if (got_leaf) {
                    if constexpr (HAS_FAST_TSC) {
                        uint64_t c0 = read_tsc();
                        net::forward_bits(*engine->network, *w.scratch, leaf_me, leaf_opp, w.logits.data(),
                                          w.values.data());
                        uint64_t dt_ticks = read_tsc() - c0;
                        mine.infer_ticks += dt_ticks;
                        slow_eval = dt_ticks > SLOW_EVAL_TICKS;
                    } else {
                        auto t0 = clock::now();
                        net::forward_bits(*engine->network, *w.scratch, leaf_me, leaf_opp, w.logits.data(),
                                          w.values.data());
                        double dt_s = std::chrono::duration<double>(clock::now() - t0).count();
                        mine.inferring += dt_s;
                        slow_eval = dt_s > 15e-6;
                    }
                    expand_leaf(*s, b, leaf_idx, leaf_sym, w.logits.data(), w.values[0]);
                    back_up(*s, b, b.path, b.path_len, w.values[0], defer_root_w, defer_root_n, b.path_stats);
                    mine.calls++;
                    mine.leaves++;
                }
                if (collided > 0) {
                    int from = 0;
                    for (int32_t end : b.collision_ends) {
                        for (int i = from; i < end; i++) {
                            const PathStep& step = b.collisions[i];
                            if (i == from && end - from > 1) {
                                if (defer_root_n) {
                                    if (root_delta > 0)
                                        root_delta--;
                                    else
                                        __atomic_fetch_sub(&s->root_total, 1u, __ATOMIC_RELAXED);
                                } else {
                                    __atomic_fetch_add(&s->root_ni, -(uint64_t(1) << 32), __ATOMIC_RELEASE);
                                }
                            }
                            if (step.edge >= 0)
                                __atomic_fetch_add(&s->edges.stats(step.edge).ni, -(uint64_t(1) << 32),
                                                   __ATOMIC_RELEASE);
                        }
                        from = end;
                    }
                    if (!got_visit) await_collided(*s, b, stop);
                }
                continue;
            }

            float* obs_out = engine->network ? nullptr : w.observations.data();
            int n = collect(*s, w.batch, engine->batch, obs_out, timed, defer_root_w, defer_root_n);
            if (n == 0) {
                bool collided = !w.batch.collisions.empty();
                apply(*s, w.batch, nullptr, nullptr, defer_root_w, defer_root_n);
                // every leaf it found is another's in flight: wait for one of them
                if (collided) await_collided(*s, w.batch, stop);
                continue;
            }
            const float *logits, *values;
            if constexpr (HAS_FAST_TSC) {
                uint64_t c0 = read_tsc();
                if (engine->network) {
                    for (int i = 0; i < n; i++)
                        net::forward_bits(*engine->network, *w.scratch, w.batch.leaf_me[i], w.batch.leaf_opp[i],
                                          w.logits.data() + (size_t)i * 65, w.values.data() + i);
                    logits = w.logits.data();
                    values = w.values.data();
                } else {
                    ov::InferRequest& request = w.requests[n - 1];
                    request.infer();
                    logits = request.get_output_tensor(0).data<float>();
                    values = request.get_output_tensor(1).data<float>();
                }
                uint64_t dt_ticks = read_tsc() - c0;
                mine.infer_ticks += dt_ticks;
                slow_eval = dt_ticks > SLOW_EVAL_TICKS;
            } else {
                auto t0 = clock::now();
                if (engine->network) {
                    for (int i = 0; i < n; i++)
                        net::forward_bits(*engine->network, *w.scratch, w.batch.leaf_me[i], w.batch.leaf_opp[i],
                                          w.logits.data() + (size_t)i * 65, w.values.data() + i);
                    logits = w.logits.data();
                    values = w.values.data();
                } else {
                    ov::InferRequest& request = w.requests[n - 1];
                    request.infer();
                    logits = request.get_output_tensor(0).data<float>();
                    values = request.get_output_tensor(1).data<float>();
                }
                double dt_s = std::chrono::duration<double>(clock::now() - t0).count();
                mine.inferring += dt_s;
                slow_eval = dt_s > 15e-6;
            }
            apply(*s, w.batch, logits, values, defer_root_w, defer_root_n);
            mine.calls++;
            mine.leaves += n;
        }
    };
    std::vector<std::thread> threads;
    for (size_t t = 1; t < engine->workers.size(); t++) threads.emplace_back(work, t);
    work(0);
    for (auto& t : threads) t.join();
    auto end = clock::now();
    uint64_t tsc_end = read_tsc();
    double sec_per_tick =
        (HAS_FAST_TSC && tsc_end > tsc_start)
            ? std::chrono::duration<double>(end - start).count() / (double)(tsc_end - tsc_start)
            : 0.0;
    s->remaining = 0;
    long leaves = 0;
    for (size_t t = 0; t < engine->workers.size(); t++) {
        count_up(*s, engine->workers[t].batch.tally);
        leaves += done[t].leaves;
        engine->calls += done[t].calls;
        engine->infer_seconds += HAS_FAST_TSC ? (double)done[t].infer_ticks * sec_per_tick : done[t].inferring;
    }
    engine->leaves += leaves;
    return leaves;
}

// (calls, leaves, seconds in inference summed over workers) since the engine was made
void engine_stats(const Engine* engine, double* out) {
    out[0] = (double)engine->calls;
    out[1] = (double)engine->leaves;
    out[2] = engine->infer_seconds;
}

// whether this build has the native network (see `cpu_net.h`)
int net_supported() { return NET_NATIVE; }

// The native network, built a part at a time by `cpu_net.py`.
net::Net* net_new(int channels, int pre, int head_channels) {
    net::Net* n = new net::Net();
    n->channels = channels;
    n->pre = pre != 0;
    n->head_channels = head_channels;
    return n;
}

void net_free(net::Net* n) { delete n; }

void net_add_block(net::Net* n, int pool_channels) {
    n->blocks.emplace_back();
    n->blocks.back().pool_channels = pool_channels;
}

// A convolution: "head" (the heads' three 1x1 convolutions in one), or a block's "conv1", "conv2",
// "expand" or "project" (the stem's is `net_set_stem`). `q`, (cout, cin, k, k), its weights; `scale`
// and `bias`, of each output, what its integer sums are multiplied by and then added to; `inverse`,
// of each input channel, and `zero_point`, how its input is quantized: round(x * inverse) + zero_point.
int net_set_conv(net::Net* n, const char* where, int block, int cin, int cout, int k, const int8_t* q,
                 const float* scale, const float* bias, const float* inverse, int zero_point) {
    std::string name(where);
    net::Conv* c = name == "head"    ? &n->head
                   : name == "conv1" ? &n->blocks.at(block).conv1
                   : name == "conv2" ? &n->blocks.at(block).conv2
                   : name == "expand" ? &n->blocks.at(block).expand
                   : name == "project" ? &n->blocks.at(block).project
                                     : nullptr;
    if (!c || cin % 4 || cout % 16 || (k != 1 && k != 3)) return -1;
    c->cin = cin;
    c->cout = cout;
    c->k = k;
    if (name != "expand" && name != "project") {
        net::pack(*c, q);
    } else if (k != 1 || cin % 16 || (name == "project" && zero_point != 0)) {
        // (a project's input is ReLU's, from 0: AVX2's kernels take its zero point as 0)
        return -1;
    }
    c->scale.assign(scale, scale + cout);
    c->bias.assign(bias, bias + cout);
    c->inverse.assign(inverse, inverse + cin);
    c->zero_point = zero_point;
    if (name == "expand" || name == "project") {
#ifdef NET_SEVEN_BIT
        net::seven_bit(*c, q);
#endif
        net::pack1x1(*c, q, name == "expand");
    }
    return 0;
}

// The stem's convolution: `q`, (cout, 4, 3, 3), its 16-bit weights, the last 2 input channels padding
// (see `net::stem_table`); `scale` and `bias` as `net_set_conv`'s. Its input, the discs, is 0 or 1.
int net_set_stem(net::Net* n, int cout, const int16_t* q, const float* scale, const float* bias) {
    if (cout % 16) return -1;
    net::Conv& c = n->stem;
    c.cin = 4;
    c.cout = cout;
    c.k = 3;
    net::stem_table(c, q);
    c.scale.assign(scale, scale + cout);
    c.bias.assign(bias, bias + cout);
    net::update_stem_bias(*n);
    return 0;
}

// Per-channel stem bias scaled by disc-count parity (-1 even, +1 odd), (channels).
void net_set_parity_bias(net::Net* n, const float* bias) {
    n->parity_bias.assign(bias, bias + n->channels);
    net::update_stem_bias(*n);
}

// The stem's bias by each square's orbit under the board's symmetries (`net::ORBIT`), (orbits,
// channels), added after the parity's; not under a normalization of the stem.
int net_set_orbit_bias(net::Net* n, int orbits, const float* bias) {
    if (orbits != net::ORBITS || n->stem_norm.type != net::NORM_NONE) return -1;
    n->orbit_bias.assign(bias, bias + (size_t)orbits * n->channels);
    net::update_stem_bias(*n);
    return 0;
}

// A normalization (see `net::Norm`): "stem", "final", a block's "norm1" or "norm2", or the heads'
// "policy", "pool" or "value".
int net_set_norm(net::Net* n, const char* where, int block, int type, int channels, const float* a,
                 const float* c, float eps) {
    std::string name(where);
    net::Norm* norm = name == "stem"     ? &n->stem_norm
                      : name == "final"  ? &n->final_norm
                      : name == "norm1"  ? &n->blocks.at(block).norm1
                      : name == "norm2"  ? &n->blocks.at(block).norm2
                      : name == "policy" ? &n->policy_norm
                      : name == "pool"   ? &n->pool_norm
                      : name == "value"  ? &n->value_norm
                                         : nullptr;
    if (!norm) return -1;
    norm->type = type;
    norm->channels = channels;
    if (type != net::NORM_NONE) {
        norm->a.assign(a, a + channels);
        norm->c.assign(c, c + channels);
    }
    norm->eps = eps;
    if (name == "stem") net::update_stem_bias(*n);
    return 0;
}

// A linear layer, `w` (out, in): a block's "pool" or "pool_gamma" (FiLM), or the heads' "pool", "pass",
// "value_hidden" or "value_out".
int net_set_linear(net::Net* n, const char* where, int block, int in, int out, const float* w, const float* b) {
    std::string name(where);
    net::Linear* l = block >= 0 && name == "pool" ? &n->blocks.at(block).pool
                     : block >= 0 && name == "pool_gamma" ? &n->blocks.at(block).pool_gamma
                     : name == "pool"             ? &n->pool_linear
                     : name == "pass"             ? &n->pass_linear
                     : name == "value_hidden"     ? &n->value_hidden
                     : name == "value_out"        ? &n->value_out
                                                  : nullptr;
    if (!l) return -1;
    net::set_linear(*l, in, out, w, b);
    return 0;
}

// Makes block `block` ConvNeXt's (pre layout only), its depthwise filter of `taps` taps, `at`, (taps, 2),
// each one's (dy, dx) in order of dy then dx, within 7 squares; `w`, (taps, channels), BatchNorm's
// scale folded in, and `bias`, (channels), its offset. Its 1x1s are its "expand" and "project".
int net_set_depthwise(net::Net* n, int block, int taps, const int* at, const float* w, const float* bias) {
    if (!n->pre || taps < 1) return -1;
    net::Block& b = n->blocks.at(block);
    b.convnext = true;
    b.dw.dy.clear();
    b.dw.dx.clear();
    for (int t = 0; t < taps; t++) {
        const int dy = at[2 * t], dx = at[2 * t + 1];
        if (std::abs(dy) > 7 || std::abs(dx) > 7) return -1;
        if (t && std::make_pair(dy, dx) <= std::make_pair(b.dw.dy.back(), b.dw.dx.back())) return -1;
        b.dw.dy.push_back(dy);
        b.dw.dx.push_back(dx);
    }
    b.dw.w.assign(w, w + (size_t)taps * n->channels);
    b.dw.bias.assign(bias, bias + n->channels);
    net::prepare(b.dw);
    return 0;
}

// Makes block `block` ConvNeXt's with a gated scan in place of its depthwise filter (see
// `net::Depthwise::scan`): `length` steps along each of the 8 directions, `gates` gate channels;
// `w`, (channels, 1 + 8 length), its BatchNorm's scale folded in, `bias`, (channels), its offset;
// `gate_w`, (gates, channels), and `gate_b`, (gates), the gates' 1x1 convolution with their
// BatchNorm and offset folded in.
int net_set_scan(net::Net* n, int block, int length, int gates, const float* w, const float* bias, const float* gate_w,
                 const float* gate_b) {
    const bool power = gates == 1 || gates == 2 || gates == 4 || gates == 8 || gates == 16;
    if (!n->pre || !net::scan_length_compiled(length) || !power || n->channels % gates || n->channels / gates < 4) return -1;
    net::Block& b = n->blocks.at(block);
    b.convnext = true;
    net::prepare_scan(b.dw, n->channels, length, gates, w, bias, gate_w, gate_b);
    net::fold_disc_gates(*n);
    return 0;
}

// What a draw is worth to a win/draw/loss value head (see `net::head_value`).
void net_set_draw_value(net::Net* n, float draw_value) { n->draw_value = draw_value; }

// The policy's last 1x1 convolution, `square_w` (head_channels).
void net_set_heads(net::Net* n, const float* square_w) {
    n->square_w.assign(square_w, square_w + n->head_channels);
    net::prepare_fast(*n);
}

// Optional calibrated per-channel trunk absmax, `x_absmax` (rows, channels), where rows == blocks + 1.
int net_set_x_absmax(net::Net* n, int rows, const float* x_absmax) {
    if (rows != (int)n->blocks.size() + 1 || n->channels <= 0) return -1;
    n->x_absmax.assign(x_absmax, x_absmax + (size_t)rows * n->channels);
    net::prepare_fast(*n);
    return 0;
}

// Optional calibrated per-channel largest partial sum of each block's gated scan, `scan_absmax`
// (blocks, channels).
int net_set_scan_absmax(net::Net* n, int rows, const float* scan_absmax) {
    if (rows != (int)n->blocks.size() || n->channels <= 0) return -1;
    n->scan_absmax.assign(scan_absmax, scan_absmax + (size_t)rows * n->channels);
    net::prepare_fast(*n);
    return 0;
}

// What of the network is too big for the native forward's buffers, or null if none is (`net::too_big`).
const char* net_check(const net::Net* n) { return net::too_big(*n); }

// `count` positions, (count, 2, 8, 8), to (count, 65) logits and (count) values, split over `threads`.
void net_forward(const net::Net* n, int count, const float* obs, float* logits, float* values, int threads) {
    auto part = [&](int t) {
        net::Scratch scratch(*n);
        for (int i = t; i < count; i += threads)
            net::forward(*n, scratch, obs + (size_t)i * 128, logits + (size_t)i * 65, values + i);
    };
    std::vector<std::thread> others;
    for (int t = 1; t < threads; t++) others.emplace_back(part, t);
    part(0);
    for (auto& t : others) t.join();
}
}
