// Othello on bitboards: square 8 * row + column, row by row from a1 to h8.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>

#include "../../core/game.h"
#include "../../core/setting.h"

struct Othello {
    static constexpr int PASS = 64, ACTIONS = 65;  // a square, or a pass when no square is legal
    static constexpr int MAX_MOVES = 120;          // 60 discs, and no more passes than that
    static constexpr int SYMMETRIES = 8, LABELS = 1;

    struct State {
        uint64_t me, opp, moves;  // discs of the player to move and the other's; the legal squares
        uint8_t player;
        bool passed, over;  // the last move was a pass
    };
    struct Input {
        uint64_t me, opp;
    };

    static State position(uint64_t me, uint64_t opp, int player) {
        return {me, opp, moves(me, opp), uint8_t(player), false, false};
    }
    // A random position of 12 discs, made as the Othello server GGS makes them: half the time discs
    // scattered around the centre, half the time moves drawn from 5 such discs. Player 0 is to move,
    // unless only the other can
    static State start(Random& random) {
        for (;;) {
            const Discs discs = random.below(2) ? scattered(12, random) : played(random);
            State s = position(discs.me, discs.opp, 0);
            if (!s.moves) s = position(discs.opp, discs.me, 1);
            if (s.moves) return s;
        }
    }
    // 8 random moves from the usual first position, each legal one as likely, as games on FlipSight begin. That is 12
    // discs too, but only 67,245 positions up to symmetry, against 865,238 that start() can give. Half are among those
    static State opening(Random& random) {
        State s = position(1ull << 28 | 1ull << 35, 1ull << 27 | 1ull << 36, 0);
        for (int i = 0; i < 8; i++) play(s, __builtin_ctzll(draw(s.moves, random)));  // nobody has to pass so early
        return s.moves ? s : position(s.opp, s.me, 1);  // once in 1,300 the next one has to, and that is done here
    }
    struct Starts;  // of self-play's games: some of them from a file, or by opening()
    static bool over(const State& s) { return s.over; }
    static int player(const State& s) { return s.player; }
    static bool legal(const State& s, int a) { return a == PASS ? !s.moves : s.moves >> a & 1; }
    static void play(State& s, int a) {
        const uint64_t flipped = a == PASS ? 0 : flips(s.me, s.opp, 1ull << a);
        const uint64_t mine = a == PASS ? s.me : s.me | flipped | 1ull << a, theirs = s.opp & ~flipped;
        const bool ends = !~(mine | theirs) || !theirs || (s.passed && a == PASS);
        s = {theirs, mine, moves(theirs, mine), uint8_t(s.player ^ 1), a == PASS, ends};
    }
    static float result(const State& s, int player) {
        const int m = margin(s, player);
        return (m > 0) - (m < 0);
    }
    static Input input(const State& s) { return {s.me, s.opp}; }

    // for the search (HasPositions)
    struct Position {
        uint64_t me, opp, rest;  // the player; and whether a pass came before where another one is due, as that ends it
        bool operator==(const Position&) const = default;
    };
    static Position position(const State& s) { return {s.me, s.opp, uint64_t(s.player | (s.passed && !s.moves) << 1)}; }
    static int level(const State& s) {
        return 3 * __builtin_popcountll(s.me | s.opp) + (s.over ? 2 : s.passed || s.moves ? 1 : 0);
    }
    static bool may_follow(const State& s, const State& later) { return !((s.me | s.opp) & ~(later.me | later.opp)); }

    static bool possible(const Sample<Othello>& s) {
        const uint64_t me = s.input.me, opp = s.input.opp, squares = me & opp ? 0 : moves(me, opp);
        const float margin = s.labels[0];
        return !(me & opp) && !memcmp(s.legal, &squares, 8) && s.legal[8] == !squares && fabsf(margin) <= 64 &&
               margin == floorf(margin) && s.result == (margin > 0) - (margin < 0);
    }
    // the final disc margin
    static void labels(const State& at, const State& end, float* out) { *out = margin(end, at.player); }

    // Symmetry i is a transpose if i is 4 or more, then i % 4 quarter turns counterclockwise.
    // A quarter turn is a transpose, then the rows reversed
    HD static Input turn(const Input& x, int i) { return {turn(x.me, i), turn(x.opp, i)}; }
    HD static constexpr int turn_action(int a, int i) {
        if (a == PASS) return a;
        int row = i / 4 ? a % 8 : a / 8, col = i / 4 ? a / 8 : a % 8;
        for (int t = 0; t < i % 4; t++) {
            const int r = row;
            row = 7 - col, col = r;
        }
        return row * 8 + col;
    }
    HD static void turn_labels(const float* in, int, float* out) { *out = *in; }

    // The JAX runs' groups of self-play's positions, by the empty squares. Not those of the engine_ metrics,
    // whose phases are others there too. The last two are who is to move, unless an odd number of passes
    // came before, which the input doesn't tell
    static constexpr const char* GROUPS[] = {"opening", "midgame", "late", "endgame", "black", "white"};
    static bool in_group(const Input& x, int group) {
        constexpr int FEWEST[] = {40, 30, 21, 0}, MOST[] = {60, 39, 29, 20};
        const int empty = 64 - __builtin_popcountll(x.me | x.opp);
        return group < 4 ? empty >= FEWEST[group] && empty <= MOST[group] : empty % 2 == group - 4;
    }

    // player's discs less the other's, the empty squares going to the one ahead
    static int margin(const State& s, int player) {
        const int me = __builtin_popcountll(s.me), opp = __builtin_popcountll(s.opp), lead = me - opp;
        const int m = lead + ((lead > 0) - (lead < 0)) * (64 - me - opp);
        return player == s.player ? m : -m;
    }

  private:
    using Discs = Input;
    static constexpr uint64_t CENTRE = 0x0000001818000000, AROUND = 0x00003c24243c0000;  // the 4 squares, the next 12
    static constexpr uint64_t NEAR_CORNERS = 0xc3c300000000c3c3;                          // and the corners
    static uint64_t draw(uint64_t set, Random& random) {  // one of its squares
        for (int i = random.below(__builtin_popcountll(set)); i > 0; i--) set &= set - 1;
        return set & -set;
    }
    // n discs, 4 to 16: on the centre, then around it. Player 1, `opp`, has half, give or take a third of that
    static Discs scattered(int n, Random& random) {
        uint64_t all = CENTRE, opp = 0;
        for (int i = 4; i < n; i++) all |= draw(AROUND & ~all, random);
        int others = n / 2 + (n % 2 ? random.below(2) : 0);
        const int third = others / 3;
        others += int(random.below(2 * third + 1)) - third;
        for (int i = 0; i < others; i++) opp |= draw(all & ~opp, random);
        return {all & ~opp, opp};
    }
    // 7 random moves from 5 scattered discs, player 1 first, none on a corner or beside one.
    // Tried again if a player has no such move or ends with 3 discs or fewer, 5 times at most
    static Discs played(Random& random) {
        for (int tries = 0; tries < 5; tries++) {
            const Discs five = scattered(5, random);
            State s = position(five.opp, five.me, 1);
            int moves = 0;
            for (uint64_t open; moves < 7 && (open = s.moves & ~NEAR_CORNERS); moves++)
                play(s, __builtin_ctzll(draw(open, random)));
            if (moves == 7 && std::min(__builtin_popcountll(s.me), __builtin_popcountll(s.opp)) > 3) return input(s);
        }
        return scattered(12, random);
    }

    // the squares a step from b's in direction d, 0 to 7, none past the board's edge
    static uint64_t step(uint64_t b, int d) {
        static constexpr int BY[] = {1, 7, 8, 9};
        static constexpr uint64_t NOT_A = 0xfefefefefefefefe, NOT_H = 0x7f7f7f7f7f7f7f7f;
        static constexpr uint64_t KEPT[] = {NOT_A, NOT_H, ~0ull, NOT_A, NOT_H, NOT_A, ~0ull, NOT_H};
        return (d < 4 ? b << BY[d] : b >> BY[d - 4]) & KEPT[d];
    }
    // the unbroken lines of `discs` that start a step from b's squares
    static uint64_t line(uint64_t b, uint64_t discs, int d) {
        uint64_t l = step(b, d) & discs;
        for (int i = 0; i < 5; i++) l |= step(l, d) & discs;
        return l;
    }
    static uint64_t moves(uint64_t me, uint64_t opp) {
        uint64_t m = 0;
        for (int d = 0; d < 8; d++) m |= step(line(me, opp, d), d);
        return m & ~(me | opp);
    }
    static uint64_t flips(uint64_t me, uint64_t opp, uint64_t square) {
        uint64_t f = 0;
        for (int d = 0; d < 8; d++)
            if (const uint64_t l = line(square, opp, d); step(l, d) & me) f |= l;
        return f;
    }

    HD static uint64_t transpose(uint64_t b) {
        uint64_t t = (b ^ b >> 7) & 0x00aa00aa00aa00aa;
        b ^= t ^ t << 7;
        t = (b ^ b >> 14) & 0x0000cccc0000cccc;
        b ^= t ^ t << 14;
        t = (b ^ b >> 28) & 0x00000000f0f0f0f0;
        return b ^ t ^ t << 28;
    }
    HD static uint64_t reverse_rows(uint64_t b) {
        b = b >> 32 | b << 32;
        b = (b >> 16 & 0x0000ffff0000ffff) | (b & 0x0000ffff0000ffff) << 16;
        return (b >> 8 & 0x00ff00ff00ff00ff) | (b & 0x00ff00ff00ff00ff) << 8;
    }
    HD static uint64_t turn(uint64_t b, int i) {
        if (i / 4) b = transpose(b);
        for (int t = 0; t < i % 4; t++) b = reverse_rows(transpose(b));
        return b;
    }
};

inline Othello::State sample_ood_opening(Random& random);          // opening_filter.h
inline Othello::State sample_non_flipsight_start(Random& random);  // opening_filter.h

// Of self-play's games, `start_file_share` begin at a position from `start_file`, each as likely. Of the others
// `opening_share` begin as opening() says, and the rest as start() says. With `ggs_exclude_flipsight`, the start()
// games reject the ~4.3% that opening() can also give so FlipSight stays untouched and overlap is zero.
struct Othello::Starts {
    std::string file;  // none if empty
    float share = 0.15f;
    float openings = 0.5f;  // FlipSight's kind of game is what networks are judged by
    int opening_ood_only = 0;  // or 1
    int ggs_exclude_flipsight = 0;  // or 1

    std::vector<Setting> list() {
        return {{"start_file", &file},
                {"start_file_share", &share, 0, 1, true},
                {"opening_share", &openings, 0, 1, true},
                {"opening_ood_only", &opening_ood_only, 0, 1, true},
                {"ggs_exclude_flipsight", &ggs_exclude_flipsight, 0, 1, true}};
    }
    void load() {
        if (file == loaded) return;
        if (file.empty()) return positions = nullptr, loaded.clear();
        const std::string bytes = read_file(file);
        if (bytes.empty()) throw std::runtime_error("start_file: there are no positions in " + file + ", if it is there at all");
        if (bytes.size() % sizeof(Input))
            throw std::runtime_error("start_file: " + file + " isn't what start_file.py writes: its size, " +
                                     std::to_string(bytes.size()) + " bytes, isn't a multiple of 16");
        std::vector<Input> all(bytes.size() / sizeof(Input));
        memcpy(all.data(), bytes.data(), bytes.size());
        for (size_t row = 0; row < all.size(); row++) {
            const char* wrong = all[row].me & all[row].opp                ? "two discs on one square"
                                : !Othello::moves(all[row].me, all[row].opp) ? "no move for the player to move"
                                                                          : nullptr;
            if (wrong) throw std::runtime_error("start_file: row " + std::to_string(row) + " of " + file + " has " + wrong);
        }
        positions = std::make_shared<const std::vector<Input>>(std::move(all)), loaded = file;
    }
    State start(Random& random) const {
        if (!positions || random.uniform() >= share) {
            if (!openings || random.uniform() >= openings)
                return ggs_exclude_flipsight ? sample_non_flipsight_start(random) : Othello::start(random);
            return opening_ood_only ? sample_ood_opening(random) : opening(random);
        }
        const Input& at = (*positions)[random.below(positions->size())];
        return position(at.me, at.opp, 0);
    }

  private:
    std::string loaded;
    std::shared_ptr<const std::vector<Input>> positions;
};
static_assert(GameLike<Othello> && HasGroups<Othello> && HasPositions<Othello>);

#include "opening_filter.h"  // needs Othello whole
