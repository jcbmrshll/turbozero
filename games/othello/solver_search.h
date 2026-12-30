// The search of solver.h, which includes this once for each kind of processor. `me` always moves next.
//
// Every search asks one question: is the margin above `alpha`? It answers with a bound on the margin
// that lies on the same side of alpha as the margin itself. The deeper the search, the more it pays to
// try good moves first, so each range of empty squares has a search of its own:
//
// - 1: the discs a move turns are counted line by line, without making it.
// - 2 to 4: the squares are tried in place, those of quarters with an odd number of empty squares
//   first, as whoever moves into one of those is likely to get its last move too.
// - 5: the same, but over the legal moves, with a small table.
// - 6 to 11: moves in order of the replies they leave, the fewest first.
// - 12 and more: in order of the network's values, with a table that also keeps the best move.
//
// There, first passes narrow down where the margin is. They take a value far enough from alpha for the
// answer, which is mostly right and far quicker. The last pass is certain, and has only to confirm it.
#define INLINE __attribute__((always_inline)) inline

typedef uint64_t Lines __attribute__((vector_size(32)));  // one for each direction

INLINE uint64_t any(const Lines& x) {
    typedef uint64_t Half __attribute__((vector_size(16)));
    const Half half = __builtin_shufflevector(x, x, 0, 1) | __builtin_shufflevector(x, x, 2, 3);
    return half[0] | half[1];
}

INLINE uint64_t legal_moves(uint64_t me, uint64_t opp) {
    constexpr uint64_t INNER = NOT_A & NOT_H;  // a line along a row or diagonal can't go on past the edge
    const Lines one = {1, 8, 7, 9}, two = one + one, inner = {INNER, ~0ull, INNER, INNER};
    const Lines mine = Lines{} + me, theirs = (Lines{} + opp) & inner;
    Lines up = theirs & mine << one, down = theirs & mine >> one;
    up |= theirs & up << one, down |= theirs & down >> one;
    const Lines up_two = theirs & theirs << one, down_two = up_two >> one;
    for (int i = 0; i < 2; i++) up |= up_two & up << two, down |= down_two & down >> two;
    return any(up << one | down >> one) & ~(me | opp);
}

// The discs a move on square s turns: along each ray the other's, up to the first square that isn't,
// if that one is mine
INLINE uint64_t flips(int s, uint64_t me, uint64_t opp) {
#ifdef SOLVER_AVX512
    const __m256i up = _mm256_load_si256((const __m256i*)RAYS.up[s]);
    const __m256i down = _mm256_load_si256((const __m256i*)RAYS.down[s]);
    const __m256i mine = _mm256_set1_epi64x(me), others = _mm256_set1_epi64x(~opp), zero = _mm256_setzero_si256();
    const __m256i x = _mm256_and_si256(others, up);
    const __m256i end = _mm256_ternarylogic_epi64(x, _mm256_sub_epi64(zero, x), mine, 0x80);
    // the end and above; or all
    const __m256i past = _mm256_min_epi64(_mm256_sub_epi64(zero, end), _mm256_set1_epi64x(-1));
    const __m256i above_top = _mm256_lzcnt_epi64(_mm256_and_si256(others, down));
    const __m256i top = _mm256_srlv_epi64(_mm256_set1_epi64x(1ll << 63), above_top);
    const __m256i low = _mm256_and_si256(top, mine);
    const __m256i turned = _mm256_ternarylogic_epi64(_mm256_sub_epi64(zero, low), low, down, 0x28);
    return any((Lines)_mm256_ternarylogic_epi64(turned, past, up, 0xf2));
#else
    typedef int64_t Signed __attribute__((vector_size(32)));
    const Lines up = *(const Lines*)RAYS.up[s], down = *(const Lines*)RAYS.down[s];
    const Lines mine = Lines{} + me, others = Lines{} + ~opp;
    const Lines x = others & up, end = x & -x;
    const Lines above = up & (end - 1) & (Lines)((end & mine) != 0);
    const Lines low = mine & down, step = {1, 8, 7, 9};
    Lines spread = low | low >> step;
    spread |= spread >> 2 * step, spread |= spread >> 4 * step;
    const Lines empty = (others & down) ^ low;
    return any(above | (down & ~spread & (Lines)((Signed)low > (Signed)empty)));
#endif
}
INLINE uint64_t flips_near(int s, uint64_t me, uint64_t opp) { return NEIGHBOURS[s] & opp ? flips(s, me, opp) : 0; }

// Two squares' at once, which AVX-512 has the width for
struct Two {
    uint64_t a, b;
};
INLINE Two flips(int a, int b, uint64_t me, uint64_t opp) {
#ifdef SOLVER_AVX512
    const auto rays = [](const uint64_t (*of)[4], int a, int b) {
        const __m512i first = _mm512_castsi256_si512(_mm256_load_si256((const __m256i*)of[a]));
        return _mm512_inserti64x4(first, _mm256_load_si256((const __m256i*)of[b]), 1);
    };
    const __m512i up = rays(RAYS.up, a, b), down = rays(RAYS.down, a, b);
    const __m512i mine = _mm512_set1_epi64(me), others = _mm512_set1_epi64(~opp), zero = _mm512_setzero_si512();
    const __m512i x = _mm512_and_si512(others, up);
    const __m512i end = _mm512_ternarylogic_epi64(x, _mm512_sub_epi64(zero, x), mine, 0x80);
    const __m512i past = _mm512_min_epi64(_mm512_sub_epi64(zero, end), _mm512_set1_epi64(-1));
    const __m512i above_top = _mm512_lzcnt_epi64(_mm512_and_si512(others, down));
    const __m512i top = _mm512_srlv_epi64(_mm512_set1_epi64(1ll << 63), above_top);
    const __m512i low = _mm512_and_si512(top, mine);
    __m512i turned = _mm512_ternarylogic_epi64(_mm512_sub_epi64(zero, low), low, down, 0x28);
    turned = _mm512_ternarylogic_epi64(turned, past, up, 0xf2);
    turned = _mm512_or_si512(turned, _mm512_shuffle_epi32(turned, _MM_PERM_BADC));
    turned = _mm512_or_si512(turned, _mm512_shuffle_i64x2(turned, turned, 0xb1));
    return {uint64_t(_mm_cvtsi128_si64(_mm512_castsi512_si128(turned))),
            uint64_t(_mm_cvtsi128_si64(_mm512_extracti64x2_epi64(turned, 2)))};
#else
    return {flips_near(a, me, opp), flips_near(b, me, opp)};
#endif
}

// What a move on s turns, the only empty square, by the discs of the player who makes it
INLINE int last_flips(int s, uint64_t mine) {
    const auto in = [mine](const Line& line) -> int {
#ifdef SOLVER_AVX512  // others may have the instruction too, but some take it bit by bit
        return FLIPS_IN_LINE[line.packed | _pext_u64(mine, line.squares)];
#else
        return FLIPS_IN_LINE[line.at | (mine & line.squares) * line.gather >> 56];
#endif
    };
    const auto& [row, column, a, b] = LINES[s];
    return in(row) + in(column) + in(a) + in(b);
}
// The margin if I can't move there: the opponent may, or it stays empty
static __attribute__((noinline)) int last_pass(uint64_t mine, int s) {
    const int lead = 2 * count(mine) - 63;
    if (const int turned = last_flips(s, ~mine)) return lead - 1 - 2 * turned;
    return lead > 0 ? lead + 1 : lead - 1;
}
// me with `mine`, one empty square s, and all others the opponent's
INLINE int last1(uint64_t mine, int s) {
    const int turned = last_flips(s, mine);
    return turned ? 2 * (count(mine) + turned) - 62 : last_pass(mine, s);
}

static __attribute__((noinline)) int last2(Tables& t, uint64_t me, uint64_t opp, int alpha, int a, int b) {
    t.nodes++;
    const auto [fa, fb] = flips(a, b, me, opp);
    if (fa) {
        const int v = -last1(opp ^ fa, b);
        return v > alpha || !fb ? v : std::max(v, -last1(opp ^ fb, a));
    }
    if (fb) return -last1(opp ^ fb, a);
    const auto [ga, gb] = flips(a, b, opp, me);
    if (ga) {
        const int v = last1(me ^ ga, b);
        return v <= alpha || !gb ? v : std::min(v, last1(me ^ gb, a));
    }
    return gb ? last1(me ^ gb, a) : final_margin(me, opp);
}

// 3 or 4 empty squares, a byte each in `squares`, in the order to try them
template <int N>
static __attribute__((noinline)) int last(Tables& t, uint64_t me, uint64_t opp, int alpha, uint32_t squares,
                                          bool passed = false) {
    t.nodes++;
    int best = -INF;
    uint64_t f, next = 0;  // found two at a time: the next move's are then ready when the first doesn't do
#pragma GCC unroll 4
    for (int i = 0; i < N; i++) {
        const int s = squares >> 8 * i & 255;
        f = i % 2 ? next : flips_near(s, me, opp);
        if (i % 2 == 0 && i + 1 < N) next = flips_near(squares >> 8 * (i + 1) & 255, me, opp);
        if (!f) continue;
        const uint32_t below = (1u << 8 * i) - 1, rest = (squares & below) | (squares >> 8 & ~below);
        int v;
        if constexpr (N == 3) v = -last2(t, opp ^ f, me ^ f ^ 1ull << s, -alpha - 1, rest & 255, rest >> 8 & 255);
        else v = -last<N - 1>(t, opp ^ f, me ^ f ^ 1ull << s, -alpha - 1, rest);
        if (v > alpha) return v;
        best = std::max(best, v);
    }
    if (best > -INF) return best;
    return passed ? final_margin(me, opp) : -last<N>(t, opp, me, -alpha - 1, squares, true);
}

INLINE uint64_t around(uint64_t x) {
    const uint64_t row = x | (x << 1 & NOT_A) | (x >> 1 & NOT_H);
    return (row ^ x) | row << 8 | row >> 8;
}
// the quarters of the board with an odd number of empty squares
INLINE uint64_t odd_quarters(uint64_t empty) {
    uint64_t odd = 0;
    for (int shift : {0, 4, 32, 36}) odd |= -uint64_t(count(empty & QUARTER << shift) & 1) & QUARTER << shift;
    return odd;
}
// The empty squares, 4 at most, a byte each in the order to try them: one on its own first, then those
// in odd quarters, corners first in each
INLINE uint32_t in_order(uint64_t empty, uint64_t odd) {
    const uint64_t alone = empty & ~around(empty);
    uint32_t key[4] = {~0u, ~0u, ~0u, ~0u};
    for (int i = 0; empty; i++, empty &= empty - 1) {
        const int s = __builtin_ctzll(empty);
        key[i] = (7 - ((alone >> s & 1) << 2 | (odd >> s & 1) << 1 | (CORNERS >> s & 1))) << 6 | s;
    }
    for (auto [i, j] : {std::pair{0, 1}, {2, 3}, {0, 2}, {1, 3}, {1, 2}}) {  // sorts any four, without a branch
        const uint32_t low = std::min(key[i], key[j]), high = std::max(key[i], key[j]);
        key[i] = low, key[j] = high;
    }
    return (key[0] & 63) | (key[1] & 63) << 8 | (key[2] & 63) << 16 | (key[3] & 63) << 24;
}

// a square's column of x, its row r to bit r
INLINE int column(uint64_t x, int c) { return (x >> c & COLUMN_A) * 0x0102040810204080 >> 56; }

// The most the opponent's stable discs leave me, which no move can ever turn. A disc is one if along
// each axis its line is full, or has the edge or another such disc next to it. The edges come from a table
static __attribute__((noinline)) int most_left_by_stable(uint64_t me, uint64_t opp) {
    const Lines one = {1, 8, 7, 9};
    const Lines up = {NOT_A, ~0ull, NOT_H, NOT_A}, down = {NOT_H, ~0ull, NOT_A, NOT_H};  // where a step can end
    Lines open = Lines{} + ~(me | opp), step = one, ups = up, downs = down;  // the lines with an empty square
    for (int i = 0; i < 3; i++) {  // 1, 2 and 4 steps
        open |= open << step & ups, open |= open >> step & downs;
        ups &= ups << step, downs &= downs >> step, step += step;
    }
    const Lines settled = ~open | Lines{COLUMN_A | COLUMN_A << 7, 0xff000000000000ff, BORDER, BORDER};
    const auto edge = [](int mine, int others) { return uint64_t(EDGES[mine << 8 | others]); };
    const auto side = [&](int c) {
        const uint64_t x = edge(column(opp, c), column(me, c));
        return (((x & 127) * 0x0002040810204081 & COLUMN_A) | (x >> 7) << 56) << c;  // bit r to row r
    };
    uint64_t stable = edge(opp & 255, me & 255) | edge(opp >> 56, me >> 56) << 56 | side(0) | side(7);
    for (uint64_t before = ~stable; before != stable;) {
        before = stable;
        const Lines all = Lines{} + stable;
        stable |= opp & ~any(~(settled | (all << one & up) | (all >> one & down)));
    }
    return 64 - 2 * count(stable);
}
// Whether those discs alone keep me at alpha or below: then that bound is in `most`. Looked at only
// where alpha is high enough for that to be likely
INLINE bool held_down(uint64_t me, uint64_t opp, int n, int alpha, int& most) {
    if (alpha < std::min(64, 2 * n - 2) || alpha < 64 - 2 * count(opp)) return false;
    most = most_left_by_stable(me, opp);
    return most <= alpha;
}

INLINE Slot& slot(Tables& t, uint64_t me, uint64_t opp, int n) {
    const uint64_t h = (me ^ opp * 0x9e3779b97f4a7c15) * 0xbf58476d1ce4e5b9;
    return n <= SMALL ? t.small[h >> (64 - SMALL_BITS)] : t.mid[h >> (64 - MID_BITS)];
}
INLINE bool known(const Slot& s, uint64_t me, uint64_t opp, int alpha, int& margin) {
    if (!s.is(me, opp)) return false;
    margin = s.lower > alpha ? s.lower : s.upper;
    return s.lower > alpha || s.upper <= alpha;
}
INLINE int learn(Slot& s, uint64_t me, uint64_t opp, int alpha, int margin) {
    if (!s.is(me, opp)) s = {me, opp, -64, 64};
    if (margin > alpha) s.lower = std::max<int>(s.lower, margin);
    else s.upper = std::min<int>(s.upper, margin);
    return margin;
}

static int search5(Tables& t, uint64_t me, uint64_t opp, int alpha, uint64_t legal) {
    t.nodes++;
    if (!legal) {
        const uint64_t replies = legal_moves(opp, me);
        return replies ? -search5(t, opp, me, -alpha - 1, replies) : final_margin(me, opp);
    }
    Slot& s = slot(t, me, opp, 5);
    int margin;
    if (known(s, me, opp, alpha, margin) || held_down(me, opp, 5, alpha, margin)) return margin;
    const uint64_t empty = ~(me | opp), odd = odd_quarters(empty), alone = ~around(empty);
    int best = -INF;
    while (legal && best <= alpha) {
        uint64_t next = legal & alone;
        if (!next) next = legal & odd & CORNERS;
        if (!next) next = legal & odd;
        if (!next) next = legal & CORNERS;
        if (!next) next = legal;
        const int sq = __builtin_ctzll(next);
        const uint64_t f = flips(sq, me, opp), bit = 1ull << sq;
        legal ^= bit;
        const uint32_t squares = in_order(empty ^ bit, odd ^ quarter_of(sq));
        best = std::max(best, -last<4>(t, opp ^ f, me ^ f ^ bit, -alpha - 1, squares));
    }
    return learn(s, me, opp, alpha, best);
}

struct Child {  // a move made: the position after it, for the other player
    uint64_t me, opp, replies;
    int square;
};
// The moves made; false if one takes all the opponent's discs
INLINE bool make(uint64_t me, uint64_t opp, uint64_t legal, Child* list) {
    for (; legal; legal &= legal - 1, list++) {
        const int s = __builtin_ctzll(legal);
        const uint64_t f = flips(s, me, opp);
        if (f == opp) return false;
        *list = {opp ^ f, me ^ f ^ 1ull << s, 0, s};
    }
    return true;
}
// The mover's discs in the corners and beside those on the edges: nothing can turn them
INLINE int safe_by_corners(uint64_t x) {
    const uint64_t beside = (x & 0x0100000000000001) << 1 | (x & 0x8000000000000080) >> 1;
    return count(x & (CORNERS | beside | (x & 0x81) << 8 | (x & 0x8100000000000000) >> 8));
}
INLINE int moves_and_corners(uint64_t x) { return count(x) + count(x & CORNERS); }

// The order to try moves in: first those that leave few replies, are in a quarter with an odd number
// of empty squares or have none beside them. The numbers are those that took the fewest positions
struct Order {
    int keys[MAX_MOVES];  // a move's worth, then its place, the first highest
    int top = INT32_MIN;  // the highest, or this if it's to be found
    const int moves;
    const uint64_t odd, alone;

    INLINE Order(uint64_t me, uint64_t opp, int moves)
        : moves(moves), odd(odd_quarters(~(me | opp))), alone(~around(~(me | opp))) {}
    INLINE int worth(const Child& m) const {
        return SQUARE_VALUE[m.square] + 160 * safe_by_corners(m.opp) - 512 * moves_and_corners(m.replies) +
               256 * int(odd >> m.square & 1) + 160 * int(alone >> m.square & 1);
    }
    INLINE void add(int i, int worth) { top = std::max(top, keys[i] = worth * 64 + 63 - i); }
    INLINE int next() {  // the place of the best move left
        if (top == INT32_MIN)
            for (int i = 0; i < moves; i++) {
                top = std::max(top, keys[i]);
                asm("" : "+r"(top));  // one by one: they are too few to be worth gcc's vectors
            }
        const int i = 63 - (top & 63);
        top = keys[i] = INT32_MIN;
        return i;
    }
};

static int search_mid(Tables& t, uint64_t me, uint64_t opp, int alpha, int n, uint64_t legal) {
    t.nodes++;
    if (!legal) {
        const uint64_t replies = legal_moves(opp, me);
        return replies ? -search_mid(t, opp, me, -alpha - 1, n, replies) : final_margin(me, opp);
    }
    Slot& s = slot(t, me, opp, n);
    int margin;
    if (known(s, me, opp, alpha, margin) || held_down(me, opp, n, alpha, margin)) return margin;
    Child list[MID];
    if (!make(me, opp, legal, list)) return 64;
    const int moves = count(legal);
    if (n - 1 > SMALL)
        for (int i = 0; i < moves; i++) __builtin_prefetch(&slot(t, list[i].me, list[i].opp, n - 1));
    if (n >= 9)  // a move known to be good enough settles it
        for (int i = 0; i < moves; i++) {
            const Slot& child = slot(t, list[i].me, list[i].opp, n - 1);
            if (child.is(list[i].me, list[i].opp) && -child.upper > alpha)
                return learn(s, me, opp, alpha, -child.upper);
        }
    Order order(me, opp, moves);
    for (int i = 0; i < moves; i++) {
        list[i].replies = legal_moves(list[i].me, list[i].opp);
        order.add(i, order.worth(list[i]));
    }
    int best = -INF;
    for (int i = 0; i < moves && best <= alpha; i++) {
        const Child& m = list[order.next()];
        best = std::max(best, n - 1 == SHALLOW ? -search5(t, m.me, m.opp, -alpha - 1, m.replies)
                                               : -search_mid(t, m.me, m.opp, -alpha - 1, n - 1, m.replies));
    }
    return learn(s, me, opp, alpha, best);
}

// The most empty squares search_mid is for. The first passes trust values of one less
INLINE int mid(const Tables& t) { return t.pass ? MID - 1 : MID; }
INLINE Entry* pair(Tables& t, uint64_t me, uint64_t opp) {
    const uint64_t h = (me ^ opp * 0x9e3779b97f4a7c15) * 0xbf58476d1ce4e5b9;
    return &t.deep[h >> (64 - DEEP_BITS) & ~1ull];
}
INLINE const Entry* find(Tables& t, uint64_t me, uint64_t opp) {
    for (const Entry *e = pair(t, me, opp), *end = e + 2; e < end; e++)
        if (e->me == me && e->opp == opp) return e;
    return nullptr;
}
// Whether its bounds count now: they are certain, or from a pass that trusted values as far
INLINE bool holds(const Tables& t, const Entry& e) { return !e.pass || e.pass == t.pass; }

static int store(Tables& t, uint64_t me, uint64_t opp, int alpha, int n, int margin, int move) {
    Entry *a = pair(t, me, opp), *b = a + 1, *e;
    if (a->me == me && a->opp == opp) e = a;
    else if (b->me == me && b->opp == opp) e = b;
    else {  // in place of one from an earlier solve, or else of the one with less work behind it
        const auto worth = [&](const Entry* e) { return e->solve == t.solve ? e->empties : -1; };
        e = worth(a) <= worth(b) ? a : b;
        *e = {me, opp, -64, 64, NONE, uint8_t(n), uint8_t(t.pass), t.solve};
    }
    if (!holds(t, *e)) e->lower = -64, e->upper = 64, e->pass = t.pass;
    e->solve = t.solve;
    if (margin > alpha) e->move = move;
    if (e->pass != t.pass) return margin;  // it has certain bounds, and this one isn't
    if (margin > alpha) e->lower = std::max<int>(e->lower, margin);
    else e->upper = std::min<int>(e->upper, margin);
    return margin;
}

typedef uint16_t Codes __attribute__((vector_size(64)));  // of each place, which of its rows: 26, and 6 unused
INLINE const Codes& digits(int square) { return *(const Codes*)PLACE.digit[square]; }

typedef int16_t Part __attribute__((vector_size(64)));  // half a row's numbers, and as they are in the file
typedef int8_t FilePart __attribute__((vector_size(32)));
struct Sum {  // of rows
    Part parts[2];

    INLINE static Part part(const int8_t* row, int i) {
        return __builtin_convertvector(((const FilePart*)row)[i], Part);
    }
    INLINE void add(const int8_t* row) {
        for (int i : {0, 1}) parts[i] += part(row, i);
    }
    INLINE void change(const int8_t* from, const int8_t* to) {
        for (int i : {0, 1}) parts[i] += part(to, i) - part(from, i);
    }
};
struct Reading {  // of a position's places
    Codes codes;
    Sum sum;
};
static __attribute__((noinline)) void read(Reading& r, const Network& network, uint64_t me, uint64_t opp) {
    r.codes = Codes{};
    for (uint64_t x = me; x; x &= x - 1) r.codes += digits(__builtin_ctzll(x));
    for (uint64_t x = opp; x; x &= x - 1) r.codes += 2 * digits(__builtin_ctzll(x));
    memcpy(&r.sum, network.start, sizeof r.sum);
    for (int i = 0; i < PLACES; i++) r.sum.add(network.rows[PLACE.row[i] + r.codes[i]]);
}
// The value for the player to move, from both players' moves and the sum of the places' rows, to which
// this adds the counts'
INLINE int value(const Network& network, Sum& sum, uint64_t me, uint64_t opp, uint64_t moves, uint64_t theirs, int n) {
    const uint64_t empty = ~(me | opp);
    const int counts[COUNTS] = {count(moves), count(theirs), count(around(opp) & empty), count(around(me) & empty)};
    for (int i = 0; i < COUNTS; i++)
        sum.add(network.rows[COUNT_ROWS + i * (MOST_COUNTED + 1) + std::min(counts[i], MOST_COUNTED)]);
    const int16_t* numbers = (const int16_t*)sum.parts;
    int all = 0;
    n = std::min(n, MOST_EMPTY);
    for (int i = 0; i < WIDTH; i++) all += std::clamp<int16_t>(numbers[i], 0, 96) * network.last[n][i];
    return network.add[n] + (all >> 10);
}
static __attribute__((noinline)) int value(const Network& network, uint64_t me, uint64_t opp, int n) {
    Reading r;
    read(r, network, me, opp);
    return value(network, r.sum, me, opp, legal_moves(me, opp), legal_moves(opp, me), n);
}
// The same after a move, for the player who moves next: only the places with a disc it set or turned
// have another row than in `before`, the position it was made in, read for that same player
INLINE int value_after(const Network& network, const Reading& before, const Child& m, uint64_t turned, int n) {
    Codes codes = before.codes + 2 * digits(m.square);
    uint32_t changed = PLACE.with[m.square];
    for (; turned; turned &= turned - 1) {
        const int s = __builtin_ctzll(turned);
        codes += digits(s), changed |= PLACE.with[s];
    }
    Sum sum = before.sum;
    for (; changed; changed &= changed - 1) {
        const int i = __builtin_ctz(changed);
        const auto* rows = network.rows + PLACE.row[i];
        sum.change(rows[before.codes[i]], rows[codes[i]]);
    }
    return value(network, sum, m.me, m.opp, m.replies, legal_moves(m.opp, m.me), n);
}

// `at`: the position's value for the player to move, if known
static int search(Tables& t, uint64_t me, uint64_t opp, int alpha, int n, uint64_t legal, int at = UNKNOWN) {
    if (n <= mid(t)) return search_mid(t, me, opp, alpha, n, legal);
    t.nodes++;
    if (!legal) {
        const uint64_t replies = legal_moves(opp, me);
        return replies ? -search(t, opp, me, -alpha - 1, n, replies) : final_margin(me, opp);
    }
    int margin, first = NONE;
    if (held_down(me, opp, n, alpha, margin)) return margin;
    if (const Entry* e = find(t, me, opp)) {
        if (holds(t, *e) && e->lower > alpha) return e->lower;
        if (holds(t, *e) && e->upper <= alpha) return e->upper;
        first = e->move;
    }
    if (t.pass) {
        if (at == UNKNOWN) at = value(*t.network, me, opp, n);
        if (at >= VALUE_OF_DISC * (alpha + 1 + t.margin)) return alpha + 1;
        if (at <= VALUE_OF_DISC * (alpha - t.margin)) return alpha;
    }
    Child list[MAX_MOVES];
    if (!make(me, opp, legal, list)) return 64;
    int moves = count(legal);
    for (int i = 0; i < moves; i++)
        if (n - 1 > mid(t)) __builtin_prefetch(pair(t, list[i].me, list[i].opp));
        else __builtin_prefetch(&slot(t, list[i].me, list[i].opp, n - 1));
    for (int i = 0; i < moves; i++) {  // a move known to be good enough settles it
        const Child& m = list[i];
        int upper = 64;
        if (n - 1 > mid(t)) {
            if (const Entry* e = find(t, m.me, m.opp); e && holds(t, *e)) upper = e->upper;
        } else if (const Slot& s = slot(t, m.me, m.opp, n - 1); s.is(m.me, m.opp)) upper = s.upper;
        if (-upper > alpha) return store(t, me, opp, alpha, n, -upper, m.square);
    }
    int best = -INF, move = NONE;
    if (first != NONE) {  // the best known goes before the others are even looked at
        int i = 0;
        while (list[i].square != first) i++;
        const Child m = list[i];
        list[i] = list[--moves];
        best = -search(t, m.me, m.opp, -alpha - 1, n - 1, legal_moves(m.me, m.opp)), move = first;
        if (best > alpha || !moves) return store(t, me, opp, alpha, n, best, move);
    }
    Order order(me, opp, moves);
    int values[MAX_MOVES];
    // more than 6 discs too low, no move is likely to do: their order matters less than the time to find it
    const bool valued = t.network && moves > 1 && (at == UNKNOWN || at >= VALUE_OF_DISC * (alpha - 5));
    Reading before;
    if (valued) read(before, *t.network, opp, me);
    for (int i = 0; i < moves; i++) {  // the best leave little to win, few replies and few squares to open up
        Child& m = list[i];
        m.replies = legal_moves(m.me, m.opp), values[i] = UNKNOWN;
        const int open = moves_and_corners(around(m.opp) & ~(m.me | m.opp));
        if (valued) {
            values[i] = value_after(*t.network, before, m, me ^ m.opp ^ 1ull << m.square, n - 1);
            order.add(i, 64 * safe_by_corners(m.opp) - 180 * moves_and_corners(m.replies) - 64 * open - values[i]);
        } else order.add(i, order.worth(m) - 128 * open);
    }
    for (int i = 0; i < moves && best <= alpha; i++) {
        const int next = order.next();
        const Child& m = list[next];
        const int v = -search(t, m.me, m.opp, -alpha - 1, n - 1, m.replies, values[next]);
        if (v > best) best = v, move = m.square;
    }
    return store(t, me, opp, alpha, n, best, move);
}

// The answer for any position, by the search for its number of empty squares
static int bound(Tables& t, uint64_t me, uint64_t opp, int alpha) {
    const uint64_t empty = ~(me | opp);
    const int n = count(empty);
    if (n > SHALLOW) return search(t, me, opp, alpha, n, legal_moves(me, opp), VALUE_OF_DISC * alpha);  // no pass ends at its start
    if (n == SHALLOW) return search5(t, me, opp, alpha, legal_moves(me, opp));
    const uint32_t squares = in_order(empty, odd_quarters(empty));
    if (n == 4) return last<4>(t, me, opp, alpha, squares);
    if (n == 3) return last<3>(t, me, opp, alpha, squares);
    if (n == 2) return last2(t, me, opp, alpha, squares & 255, squares >> 8 & 255);
    return n ? last1(me, squares & 255) : final_margin(me, opp);
}

inline int solve(Tables& t, uint64_t me, uint64_t opp, int guess) {
    t.nodes = 0, t.solve++;
    const int n = 64 - count(me | opp);
    // a guess that is right takes two searches: is the margin that much, and is it more?
    const auto settle = [&](int guess) {
        int lower = -64, upper = 64;
        for (int alpha = std::clamp(guess, -63, 64) - 1; lower < upper;) {
            const int v = bound(t, me, opp, alpha);
            if (v > alpha) lower = v, alpha = v;
            else upper = v, alpha = v - 1;
        }
        return lower;
    };
    if (guess == UNKNOWN)  // the network's values are half as far again from 0 as the margins
        guess = t.network && n >= 10 ? value(*t.network, me, opp, n) * 2 / 3 / VALUE_OF_DISC & ~1 : 0;
    if (t.network && n > MID)
        for (int margin : {6, 10, 14}) t.margin = margin, t.pass++, guess = settle(guess);
    t.pass = 0;
    return settle(guess);
}

// Perfect play from a position whose margin is `margin`, until nobody can move: its moves, NONE for a pass, and
// how many. Of a position's best moves it takes the first in an order that follows from the position alone, not
// from what the tables hold, so that the same position always gets the same line
inline int line(Tables& t, uint64_t me, uint64_t opp, int margin, uint8_t* moves) {
    int made = 0;
    for (;; std::swap(me, opp), margin = -margin, made++) {
        const uint64_t legal = legal_moves(me, opp);
        if (!legal && !legal_moves(opp, me)) return made;
        moves[made] = NONE;
        if (!legal) continue;
        const int n = 64 - count(me | opp);
        std::pair<int, int> order[MAX_MOVES];  // the worst for the other player first
        int found = 0;
        for (uint64_t left = legal; left; left &= left - 1) {
            const int s = __builtin_ctzll(left);
            const uint64_t f = flips(s, me, opp), mine = me ^ f ^ 1ull << s, theirs = opp ^ f;
            const int worth = t.network && n > MID ? value(*t.network, theirs, mine, n - 1)
                                                   : 64 * moves_and_corners(legal_moves(theirs, mine)) - SQUARE_VALUE[s];
            order[found++] = {worth, s};
        }
        std::sort(order, order + found);
        for (int i = 0;; i++) {
            const int s = order[i].second;
            const uint64_t f = flips(s, me, opp), mine = me ^ f ^ 1ull << s, theirs = opp ^ f;
            // the last one left has to be it, and nothing is worse than losing by every disc
            if (i + 1 < found && margin > -64 && -bound(t, theirs, mine, -margin) < margin) continue;
            moves[made] = s, me = mine, opp = theirs;
            break;
        }
    }
}
#undef INLINE
