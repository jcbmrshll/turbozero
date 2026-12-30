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
// - 6 to 12: moves in order of the replies they leave, the fewest first.
// - 13 and more: a table that also keeps the best move.
#define INLINE __attribute__((always_inline)) inline

typedef uint64_t Lines __attribute__((vector_size(32)));  // one for each direction

INLINE uint64_t any(const Lines& x) {
    return x[0] | x[1] | x[2] | x[3];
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

// a square's column of x, its row r to bit r
INLINE int column(uint64_t x, int c) { return (x >> c & COLUMN_A) * 0x0102040810204080 >> 56; }

// me with `mine`, one empty square s, and all others the opponent's
INLINE int last1(uint64_t mine, int s) {
    const Diagonals& d = DIAGONALS[s];
    const int c = s % 8, r = s / 8, row = mine >> (s & 56) & 255, col = column(mine, c);
    const int a = (mine & d.a) * COLUMN_A >> 56, b = (mine & d.b) * COLUMN_A >> 56, had = count(mine);
    if (const int n = FLIPS_IN_LINE[c][row] + FLIPS_IN_LINE[r][col] + FLIPS_IN_LINE[c][a] + FLIPS_IN_LINE[c][b])
        return 2 * (had + 1 + n) - 64;
    const int n = FLIPS_IN_LINE[c][~row & 255 & ~(1 << c)] + FLIPS_IN_LINE[r][~col & 255 & ~(1 << r)] +
                  FLIPS_IN_LINE[c][~a & d.in_a] + FLIPS_IN_LINE[c][~b & d.in_b];
    if (n) return 2 * (had - n) - 64;
    return 2 * had - 63 > 0 ? 2 * had - 62 : 2 * had - 64;
}

static __attribute__((noinline)) int last2(Tables& t, uint64_t me, uint64_t opp, int alpha, int a, int b) {
    t.nodes++;
    const uint64_t fa = flips_near(a, me, opp), fb = flips_near(b, me, opp);
    if (fa) {
        const int v = -last1(opp ^ fa, b);
        return v > alpha || !fb ? v : std::max(v, -last1(opp ^ fb, a));
    }
    if (fb) return -last1(opp ^ fb, a);
    const uint64_t ga = flips_near(a, opp, me), gb = flips_near(b, opp, me);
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

// The most the opponent's stable discs leave me, which no move can ever turn. A disc is one if along
// each axis its line is full, or has the edge or another such disc next to it. The edges come from a table
static __attribute__((noinline)) int most_left_by_stable(uint64_t me, uint64_t opp) {
    const uint64_t full = me | opp;
    uint64_t rows = full & full >> 1, columns = full & full >> 8;
    rows &= rows >> 2, rows &= rows >> 4, rows = (rows & COLUMN_A) * 255;
    columns &= columns >> 16, columns &= columns >> 32, columns = (columns & 255) * COLUMN_A;
    // an empty square rules out its diagonals: spread by 1, 2 and 4 steps
    uint64_t a = ~full, b = ~full, edge_a = NOT_A, edge_h = NOT_H;
    for (int step : {1, 2, 4}) {
        a |= (a << 9 * step & edge_a), a |= (a >> 9 * step & edge_h);
        b |= (b << 7 * step & edge_h), b |= (b >> 7 * step & edge_a);
        edge_a &= edge_a << step, edge_h &= edge_h >> step;
    }
    a = ~a, b = ~b;
    const auto edge = [](int mine, int others) { return uint64_t(EDGES[mine << 8 | others]); };
    const auto to_column = [](uint64_t x) { return (x * 0x0002040810204081) & COLUMN_A; };  // bit r to row r
    uint64_t stable = opp & rows & columns & a & b;
    stable |= edge(opp & 255, me & 255) | edge(opp >> 56, me >> 56) << 56;
    const auto side = [&](int c) {
        const uint64_t x = edge(column(opp, c), column(me, c));
        return (to_column(x & 127) | (x >> 7) << 56) << c;
    };
    stable |= side(0) | side(7);
    rows |= COLUMN_A | COLUMN_A << 7, columns |= 0xff000000000000ff, a |= BORDER, b |= BORDER;
    for (uint64_t before = 0; before != stable;) {
        before = stable;
        stable |= opp & (rows | (stable << 1 & NOT_A) | (stable >> 1 & NOT_H)) & (columns | stable << 8 | stable >> 8) &
                  (a | (stable << 9 & NOT_A) | (stable >> 9 & NOT_H)) &
                  (b | (stable << 7 & NOT_H) | (stable >> 7 & NOT_A));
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
    const uint64_t empty = ~(me | opp), odd = odd_quarters(empty);
    const uint64_t alone = legal & ~around(empty), first = legal & odd & ~alone, rest = legal & ~odd & ~alone;
    int best = -INF;
    for (uint64_t group : {alone, first & CORNERS, first & ~CORNERS, rest & CORNERS, rest & ~CORNERS})
        for (; group; group &= group - 1) {
            const int sq = __builtin_ctzll(group);
            const uint64_t f = flips(sq, me, opp), bit = 1ull << sq;
            const int v = -last<4>(t, opp ^ f, me ^ f ^ bit, -alpha - 1, in_order(empty ^ bit, odd ^ quarter_of(sq)));
            if (v > alpha) return learn(s, me, opp, alpha, v);
            best = std::max(best, v);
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
    const int moves;
    const uint64_t odd, alone;

    INLINE Order(uint64_t me, uint64_t opp, int moves)
        : moves(moves), odd(odd_quarters(~(me | opp))), alone(~around(~(me | opp))) {}
    INLINE void add(int i, const Child& m, int more) {
        const int worth = SQUARE_VALUE[m.square] + 160 * safe_by_corners(m.opp) - 512 * moves_and_corners(m.replies) +
                          256 * int(odd >> m.square & 1) + 160 * int(alone >> m.square & 1);
        keys[i] = (worth + more) * 64 + 63 - i;
    }
    INLINE int next() {  // the place of the best move left
        int best = keys[0];
        for (int i = 1; i < moves; i++) best = std::max(best, keys[i]);
        const int i = 63 - (best & 63);
        keys[i] = INT32_MIN;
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
    if (n >= MID - 1)
        for (int i = 0; i < moves; i++) {
            const Slot& child = slot(t, list[i].me, list[i].opp, n - 1);
            if (child.is(list[i].me, list[i].opp) && -child.upper > alpha)
                return learn(s, me, opp, alpha, -child.upper);
        }
    Order order(me, opp, moves);
    for (int i = 0; i < moves; i++) {
        list[i].replies = legal_moves(list[i].me, list[i].opp);
        order.add(i, list[i], 0);
    }
    int best = -INF;
    for (int i = 0; i < moves && best <= alpha; i++) {
        const Child& m = list[order.next()];
        best = std::max(best, n - 1 == SHALLOW ? -search5(t, m.me, m.opp, -alpha - 1, m.replies)
                                               : -search_mid(t, m.me, m.opp, -alpha - 1, n - 1, m.replies));
    }
    return learn(s, me, opp, alpha, best);
}

INLINE Entry* pair(Tables& t, uint64_t me, uint64_t opp) {
    const uint64_t h = (me ^ opp * 0x9e3779b97f4a7c15) * 0xbf58476d1ce4e5b9;
    return &t.deep[h >> (64 - DEEP_BITS) & ~1ull];
}
INLINE const Entry* find(Tables& t, uint64_t me, uint64_t opp) {
    for (const Entry *e = pair(t, me, opp), *end = e + 2; e < end; e++)
        if (e->me == me && e->opp == opp) return e;
    return nullptr;
}
static int store(Tables& t, uint64_t me, uint64_t opp, int alpha, int n, int margin, int move) {
    Entry *a = pair(t, me, opp), *b = a + 1, *e;
    if (a->me == me && a->opp == opp) e = a;
    else if (b->me == me && b->opp == opp) e = b;
    else {  // in place of one from an earlier solve, or else of the one with less work behind it
        const auto worth = [&](const Entry* e) { return e->solve == t.solve ? e->empties : -1; };
        e = worth(a) <= worth(b) ? a : b;
        *e = {me, opp, -64, 64, NONE, uint8_t(n), 0};
    }
    e->solve = t.solve;
    if (margin > alpha) e->lower = std::max<int>(e->lower, margin), e->move = move;
    else e->upper = std::min<int>(e->upper, margin);
    return margin;
}

static int search(Tables& t, uint64_t me, uint64_t opp, int alpha, int n, uint64_t legal) {
    if (n <= MID) return search_mid(t, me, opp, alpha, n, legal);
    t.nodes++;
    if (!legal) {
        const uint64_t replies = legal_moves(opp, me);
        return replies ? -search(t, opp, me, -alpha - 1, n, replies) : final_margin(me, opp);
    }
    int margin, first = NONE;
    if (held_down(me, opp, n, alpha, margin)) return margin;
    if (const Entry* e = find(t, me, opp)) {
        if (e->lower > alpha) return e->lower;
        if (e->upper <= alpha) return e->upper;
        first = e->move;
    }
    Child list[MAX_MOVES];
    if (!make(me, opp, legal, list)) return 64;
    const int moves = count(legal);
    for (int i = 0; i < moves; i++)
        if (n - 1 > MID) __builtin_prefetch(pair(t, list[i].me, list[i].opp));
        else __builtin_prefetch(&slot(t, list[i].me, list[i].opp, n - 1));
    for (int i = 0; i < moves; i++) {  // a move known to be good enough settles it
        const Child& m = list[i];
        int upper = 64;
        if (n - 1 > MID) {
            if (const Entry* e = find(t, m.me, m.opp)) upper = e->upper;
        } else if (const Slot& s = slot(t, m.me, m.opp, n - 1); s.is(m.me, m.opp)) upper = s.upper;
        if (-upper > alpha) return store(t, me, opp, alpha, n, -upper, m.square);
    }
    Order order(me, opp, moves);
    for (int i = 0; i < moves; i++) {  // the known best first; else also those that leave few squares to open up
        Child& m = list[i];
        m.replies = legal_moves(m.me, m.opp);
        order.add(i, m, m.square == first ? 1 << 24 : -128 * moves_and_corners(around(m.opp) & ~(m.me | m.opp)));
    }
    int best = -INF, move = NONE;
    for (int i = 0; i < moves && best <= alpha; i++) {
        const Child& m = list[order.next()];
        const int v = -search(t, m.me, m.opp, -alpha - 1, n - 1, m.replies);
        if (v > best) best = v, move = m.square;
    }
    return store(t, me, opp, alpha, n, best, move);
}

inline int solve(Tables& t, uint64_t me, uint64_t opp, int guess) {
    t.nodes = 0, t.solve++;
    const uint64_t empty = ~(me | opp), legal = legal_moves(me, opp);
    const int n = count(empty);
    int lower = -64, upper = 64;
    // a guess that is right takes two searches: is the margin that much, and is it more?
    for (int alpha = std::clamp(guess, -63, 64) - 1; lower < upper;) {
        int v;
        const uint32_t squares = n <= 4 ? in_order(empty, odd_quarters(empty)) : 0;
        if (n == 0) v = final_margin(me, opp);
        else if (n == 1) v = last1(me, squares & 255);
        else if (n == 2) v = last2(t, me, opp, alpha, squares & 255, squares >> 8 & 255);
        else if (n == 3) v = last<3>(t, me, opp, alpha, squares);
        else if (n == 4) v = last<4>(t, me, opp, alpha, squares);
        else if (n == 5) v = search5(t, me, opp, alpha, legal);
        else v = search(t, me, opp, alpha, n, legal);
        if (v > alpha) lower = v, alpha = v;
        else upper = v, alpha = v - 1;
    }
    return lower;
}
#undef INLINE
