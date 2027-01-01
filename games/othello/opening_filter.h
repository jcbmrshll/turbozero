// Which positions of 12 discs Othello::start() can give, by GGS's rule, so that opening()'s others can be told apart.
// The same as flipsight_eval/reachability.py, where the reasoning is: the tests compare the two.
#pragma once
#include <array>
#include <bit>
#include <stdexcept>
#include <vector>

#include "game.h"

namespace othello {
enum class OpeningClass : uint8_t {
    IN_DIST,   // start() can give it
    SOFT_OOD,  // it can't, though no single disc or count says so
    HARD_OOD,  // a disc on a corner or beside one, or 3 or fewer of one side
};

// The least of a position's 8 symmetries, by me, then opp. All have the same class
inline Othello::Input canonical_board(uint64_t me, uint64_t opp) {
    Othello::Input best{me, opp};
    for (int i = 1; i < Othello::SYMMETRIES; i++) {
        const Othello::Input t = Othello::turn(Othello::Input{me, opp}, i);
        if (t.me < best.me || (t.me == best.me && t.opp < best.opp)) best = t;
    }
    return best;
}

namespace openings {
constexpr uint64_t NEAR_CORNERS = 0xC3C300000000C3C3ull, CENTRE = 0x0000001818000000ull, AROUND = 0x00003C24243C0000ull;
constexpr uint64_t CENTRAL_BOX = CENTRE | AROUND;

struct Ray {  // the squares in one direction from another, the nearest first
    uint8_t length = 0;
    std::array<uint8_t, 7> squares{};
};
// those of each square that are long enough for a move to turn a disc
constexpr auto RAYS = [] {
    constexpr int BY[8][2] = {{0, 1}, {0, -1}, {1, 0}, {-1, 0}, {1, 1}, {1, -1}, {-1, 1}, {-1, -1}};
    std::array<std::array<Ray, 8>, 64> rays{};
    for (int square = 0; square < 64; square++)
        for (int d = 0; d < 8; d++) {
            Ray ray;
            for (int r = square / 8 + BY[d][0], c = square % 8 + BY[d][1]; r >= 0 && r < 8 && c >= 0 && c < 8; r += BY[d][0], c += BY[d][1])
                ray.squares[ray.length++] = uint8_t(8 * r + c);
            if (ray.length >= 2) rays[square][d] = ray;
        }
    return rays;
}();

inline bool has_move(uint64_t me, uint64_t opp) { return Othello::position(me, opp, 0).moves; }
inline int fewest(uint64_t me, uint64_t opp) { return std::min(std::popcount(me), std::popcount(opp)); }

// A number for each position. None has no discs at all, which marks an empty slot
class BoardMap {
  public:
    // The position's number, and whether it is new. Good until the next one is added
    std::pair<uint8_t*, bool> add(uint64_t me, uint64_t opp) {
        if (2 * (count + 1) > slots.size()) grow();
        Slot& slot = find(me, opp);
        const bool is_new = !(slot.me | slot.opp);
        if (is_new) slot = {me, opp, 0}, count++;
        return {&slot.value, is_new};
    }
    bool has(uint64_t me, uint64_t opp) const {
        if (!count) return false;
        uint64_t h = (me ^ std::rotl(opp, 29) * 0x9e3779b97f4a7c15) * 0xbf58476d1ce4e5b9;
        for (size_t i = h ^ h >> 32;; i++) {
            const Slot& slot = slots[i & (slots.size() - 1)];
            if (slot.me == me && slot.opp == opp) return true;
            if (!(slot.me | slot.opp)) return false;
        }
    }
    void clear() {
        if (count) std::fill(slots.begin(), slots.end(), Slot{}), count = 0;
    }
    size_t size() const { return count; }

  private:
    struct Slot {
        uint64_t me = 0, opp = 0;
        uint8_t value = 0;
    };
    Slot& find(uint64_t me, uint64_t opp) {
        uint64_t h = (me ^ std::rotl(opp, 29) * 0x9e3779b97f4a7c15) * 0xbf58476d1ce4e5b9;
        for (size_t i = h ^ h >> 32;; i++) {
            Slot& slot = slots[i & (slots.size() - 1)];
            if ((slot.me == me && slot.opp == opp) || !(slot.me | slot.opp)) return slot;
        }
    }
    void grow() {
        std::vector<Slot> old(2 * slots.size());
        old.swap(slots);
        for (const Slot& slot : old)
            if (slot.me | slot.opp) find(slot.me, slot.opp) = slot;
    }
    std::vector<Slot> slots = std::vector<Slot>(256);
    size_t count = 0;
};
}  // namespace openings

inline bool is_hard_ood(uint64_t me, uint64_t opp) {
    return ((me | opp) & openings::NEAR_CORNERS) || openings::fewest(me, opp) <= 3;
}
// Whether 12 discs scattered around the centre can be this
inline bool is_scattered12_reachable(uint64_t me, uint64_t opp) {
    using namespace openings;
    const uint64_t all = me | opp;
    return !(me & opp) && std::popcount(all) == 12 && (all & CENTRE) == CENTRE && !(all & ~CENTRAL_BOX) && fewest(me, opp) >= 4 &&
           has_move(me, opp);
}

// Keeps what it has found, so one is for one thread. opening() gives 67,245 positions up to symmetry, so for those it
// stays below 4 MB
class OpeningClassifier {
  public:
    OpeningClass operator()(uint64_t me, uint64_t opp) {
        using namespace openings;
        if (is_hard_ood(me, opp)) return OpeningClass::HARD_OOD;
        if (is_scattered12_reachable(me, opp)) return OpeningClass::IN_DIST;
        if ((me & opp) || std::popcount(me | opp) != 12 || !has_move(me, opp)) return OpeningClass::SOFT_OOD;
        const Othello::Input board = canonical_board(me, opp);
        const auto [found, is_new] = known.add(board.me, board.opp);
        if (is_new) {
            // start() gives the move to the other player if the one whose turn it is has none
            const bool reachable = find_played_witness(board.me, board.opp) ||
                                   (!has_move(board.opp, board.me) && find_played_witness(board.opp, board.me));
            *found = uint8_t(reachable ? OpeningClass::IN_DIST : OpeningClass::SOFT_OOD);
        }
        return OpeningClass(*found);
    }
    // Whether 7 moves, none on a corner or beside one, lead here from 5 scattered discs
    bool find_played_witness(uint64_t me, uint64_t opp) {
        using namespace openings;
        const uint64_t all = me | opp;
        if ((me & opp) || std::popcount(all) != 12 || (all & CENTRE) != CENTRE || is_hard_ood(me, opp) || !(all & AROUND)) return false;
        seen.clear();
        return unplay(me, opp, 7);
    }
    size_t remembered() const { return known.size(); }

  private:
    // Takes back the last of `left` moves, which `opp` made, in every way there is
    bool unplay(uint64_t me, uint64_t opp, int left) {
        using namespace openings;
        const uint64_t all = me | opp, outside = all & ~CENTRAL_BOX;
        if (!left) return !outside && std::popcount(me) >= 2 && std::popcount(me) <= 4;
        const int out = std::popcount(outside);
        if (out > left || !seen.add(me, opp).second) return false;  // seen before: in vain, or this would be over
        uint64_t last = opp & (out == left ? outside : ~CENTRE);
        if (out < left && std::popcount(all & AROUND) == 1) last &= ~AROUND;  // the fifth disc is there
        for (; last; last &= last - 1)
            if (unplay(me, opp, left, std::countr_zero(last))) return true;
        return false;
    }
    bool unplay(uint64_t me, uint64_t opp, int left, int square) {
        using namespace openings;
        // By direction: how many of `opp`'s discs in a row could have been turned, the one behind them having been there
        int rows = 0, most[8];
        const Ray* row[8];
        for (const Ray& ray : RAYS[square]) {
            if (!ray.length) continue;
            const uint64_t near = me >> ray.squares[0] & 1 ? me : opp;
            int n = 0;
            while (n < ray.length && near >> ray.squares[n] & 1) n++;
            if (near == me) {
                if (n < ray.length && opp >> ray.squares[n] & 1) return false;  // the move would have turned these
            } else if (n >= 2) {
                row[rows] = &ray, most[rows++] = n - 1;
            }
        }
        return rows && turn_back(me, opp, left, square, 0, rows, row, most);
    }
    // each choice of how many were turned in each direction, at least one in all
    bool turn_back(uint64_t me, uint64_t opp, int left, int square, uint64_t turned, int rows, const openings::Ray* const* row,
                   const int* most) {
        if (!rows) return turned && unplay(opp ^ 1ull << square ^ turned, me | turned, left - 1);
        for (int n = 0;; n++) {
            if (turn_back(me, opp, left, square, turned, rows - 1, row + 1, most + 1)) return true;
            if (n == *most) return false;
            turned |= 1ull << (*row)->squares[n];
        }
    }
    openings::BoardMap known, seen;  // classes; positions on the way back in this search
};

inline OpeningClass classify_opening(uint64_t me, uint64_t opp) {
    static thread_local OpeningClassifier classifier;
    return classifier(me, opp);
}
inline bool is_ggs_reachable(uint64_t me, uint64_t opp) { return classify_opening(me, opp) == OpeningClass::IN_DIST; }

// Exact set of all 67,245 canonical 12-disc positions reachable by 8 legal moves from the standard 4-disc start
// (Othello::opening()). Built once on first use (~25 ms), read-only and thread-safe thereafter.
inline const openings::BoardMap& flipsight_opening_set() {
    static const openings::BoardMap set = [] {
        std::vector<Othello::Input> cur = {canonical_board(0x0000000810000000ull, 0x0000001008000000ull)};
        for (int ply = 0; ply < 8; ply++) {
            openings::BoardMap seen;
            std::vector<Othello::Input> next;
            for (const Othello::Input& b : cur) {
                Othello::State s = Othello::position(b.me, b.opp, 0);
                if (!s.moves) s = Othello::position(b.opp, b.me, 0);
                for (uint64_t m = s.moves; m; m &= m - 1) {
                    Othello::State ns = s;
                    Othello::play(ns, std::countr_zero(m));
                    const Othello::Input c = canonical_board(ns.me, ns.opp);
                    if (seen.add(c.me, c.opp).second) next.push_back(c);
                }
            }
            cur.swap(next);
        }
        openings::BoardMap out;
        for (const Othello::Input& b : cur) {
            const bool swap = !openings::has_move(b.me, b.opp) && openings::has_move(b.opp, b.me);
            const Othello::Input c = canonical_board(swap ? b.opp : b.me, swap ? b.me : b.opp);
            out.add(c.me, c.opp);
        }
        return out;
    }();
    return set;
}

inline bool is_flipsight_opening(uint64_t me, uint64_t opp) {
    if ((me & opp) || std::popcount(me | opp) != 12) return false;
    const Othello::Input c = canonical_board(me, opp);
    return flipsight_opening_set().has(c.me, c.opp);
}
}  // namespace othello

// One of opening()'s that start() can't give, each as likely as it is there. About half are, so this takes 2 tries
inline Othello::State sample_ood_opening(Random& random) {
    for (int tries = 0; tries < 1024; tries++) {
        const Othello::State s = Othello::opening(random);
        if (!othello::is_ggs_reachable(s.me, s.opp)) return s;
    }
    throw std::runtime_error("no opening outside start()'s in 1024 tries");
}

// One of start()'s (GGS) that opening() (FlipSight) can't give. ~95.7% pass, so this takes ~1.045 tries
inline Othello::State sample_non_flipsight_start(Random& random) {
    for (int tries = 0; tries < 1024; tries++) {
        const Othello::State s = Othello::start(random);
        if (!othello::is_flipsight_opening(s.me, s.opp)) return s;
    }
    throw std::runtime_error("no GGS start outside FlipSight's in 1024 tries");
}
