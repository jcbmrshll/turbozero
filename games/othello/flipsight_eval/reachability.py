"""Exact GGS s8r12 reachability and FlipSight opening classifier.

Bitboard layout matches ``games/othello/game.h`` and ``games/othello/board.py``:
bit ``8 * row + col`` corresponds to ``a1`` (0) .. ``h8`` (63).

A 12-disc FlipSight opening ``(me, opp)`` (where ``me`` is to move and has at least
one legal move) is classified into:

- ``hard_ood``: any disc on corners / C-squares / X-squares (``NEAR_CORNERS``) or
  ``min(popcount(me), popcount(opp)) <= 3``. Neither ``Othello::scattered(12)`` nor
  ``Othello::played()`` in ``games/othello/game.h`` can ever produce such a board.
- ``in_dist`` (``is_ggs_reachable=True``): mathematically reachable from
  ``Othello::start()`` (GGS ``s8r12``), either directly via ``scattered(12)`` or via
  7 non-``NEAR_CORNERS`` legal moves from a valid ``scattered(5)`` position
  (``played()``), accounting for ``start()``'s turn-swap when the mover has no legal
  move.
- ``soft_ood`` (``not is_ggs_reachable and not is_hard_ood``): avoids ``NEAR_CORNERS``
  and has ``>= 4`` discs per side, yet cannot be produced by ``Othello::start()``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import cache

import numpy as np

MASK64 = (1 << 64) - 1
START_BLACK = (1 << 28) | (1 << 35)  # e4, d5
START_WHITE = (1 << 27) | (1 << 36)  # d4, e5
CENTRE = 0x0000001818000000  # d4, e4, d5, e5
AROUND = 0x00003C24243C0000  # 12 squares surrounding CENTRE in central 4x4
CENTRAL_BOX = CENTRE | AROUND  # 0x00003c3c3c3c0000 (c3..f6)
NEAR_CORNERS = 0xC3C300000000C3C3  # 4 corners + 8 C-squares + 4 X-squares

_INNER = 0x7E7E7E7E7E7E7E7E
_LINES = ((1, _INNER), (8, MASK64), (9, _INNER), (7, _INNER))
_DIRS = ((0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1))


def _build_rays() -> tuple[tuple[tuple[int, ...], ...], ...]:
    rays_by_sq: list[tuple[tuple[int, ...], ...]] = []
    for sq in range(64):
        r0, c0 = divmod(sq, 8)
        sq_rays: list[tuple[int, ...]] = []
        for dr, dc in _DIRS:
            ray: list[int] = []
            r, c = r0 + dr, c0 + dc
            while 0 <= r < 8 and 0 <= c < 8:
                ray.append(r * 8 + c)
                r += dr
                c += dc
            if len(ray) >= 2:
                sq_rays.append(tuple(ray))
        rays_by_sq.append(tuple(sq_rays))
    return tuple(rays_by_sq)


_RAYS = _build_rays()


def legal_moves_mask(me: int, opp: int) -> int:
    """Bitmask of legal squares for ``me`` against ``opp``."""
    moves = 0
    for step, between in _LINES:
        turned = opp & between
        up = turned & ((me << step) & MASK64)
        down = turned & (me >> step)
        for _ in range(5):
            up |= turned & ((up << step) & MASK64)
            down |= turned & (down >> step)
        moves |= ((up << step) & MASK64) | (down >> step)
    return moves & ~(me | opp) & MASK64


def legal_moves(me: int, opp: int) -> list[int]:
    """Sorted list of legal square indices (0..63) for ``me``."""
    mask = legal_moves_mask(me, opp)
    out: list[int] = []
    while mask:
        lsb = mask & -mask
        out.append(lsb.bit_length() - 1)
        mask ^= lsb
    return out


def flips_mask(me: int, opp: int, sq: int) -> int:
    """Bitmask of opponent discs flipped by placing ``me`` at ``sq``."""
    if not (0 <= sq < 64) or ((me | opp) >> sq) & 1:
        return 0
    flipped = 0
    for ray in _RAYS[sq]:
        run = 0
        for s in ray:
            if (opp >> s) & 1:
                run |= 1 << s
            elif (me >> s) & 1:
                flipped |= run
                break
            else:
                break
    return flipped


def apply_move(me: int, opp: int, sq: int) -> tuple[int, int]:
    """Play ``sq`` for ``me`` and return ``(next_me, next_opp)`` after turn swap."""
    turned = flips_mask(me, opp, sq)
    if not turned:
        raise ValueError(f"illegal move {sq} for ({me:#x}, {opp:#x})")
    next_opp = me | turned | (1 << sq)
    next_me = opp & ~turned
    return next_me, next_opp


def with_a_move(me: int, opp: int) -> tuple[int, int]:
    """Swap to ``(opp, me)`` if ``me`` has no legal move and ``opp`` does."""
    if not legal_moves_mask(me, opp) and legal_moves_mask(opp, me):
        return opp, me
    return me, opp


def _transpose(b: int) -> int:
    t = (b ^ (b >> 7)) & 0x00AA00AA00AA00AA
    b ^= t ^ ((t << 7) & MASK64)
    t = (b ^ (b >> 14)) & 0x0000CCCC0000CCCC
    b ^= t ^ ((t << 14) & MASK64)
    t = (b ^ (b >> 28)) & 0x00000000F0F0F0F0
    return (b ^ t ^ ((t << 28) & MASK64)) & MASK64


def _reverse_rows(b: int) -> int:
    b = ((b >> 32) | (b << 32)) & MASK64
    b = ((b >> 16) & 0x0000FFFF0000FFFF) | (((b & 0x0000FFFF0000FFFF) << 16) & MASK64)
    return ((b >> 8) & 0x00FF00FF00FF00FF) | (((b & 0x00FF00FF00FF00FF) << 8) & MASK64)


def turn_bits(b: int, sym: int) -> int:
    """Apply symmetry ``sym`` (0..7) matching ``Othello::turn`` in ``game.h``."""
    if sym // 4:
        b = _transpose(b)
    for _ in range(sym % 4):
        b = _reverse_rows(_transpose(b))
    return b


def canonical_board(me: int, opp: int) -> tuple[int, int]:
    """Canonical symmetry representative ``(me, opp)`` across all 8 dihedral turns."""
    best = (me, opp)
    for flip in range(2):
        a, b = (_transpose(me), _transpose(opp)) if flip else (me, opp)
        for _ in range(4):
            best = min(best, (a, b))
            a, b = _reverse_rows(_transpose(a)), _reverse_rows(_transpose(b))
    return best


def sample_flipsight_opening(rng: np.random.Generator) -> tuple[int, int]:
    """Draw a 12-disc FlipSight ``random12`` opening matching ``Othello::opening()``."""
    me, opp = START_BLACK, START_WHITE
    for _ in range(8):
        moves = legal_moves(me, opp)
        sq = moves[int(rng.integers(len(moves)))]
        me, opp = apply_move(me, opp, sq)
    return with_a_move(me, opp)


def replay_flipsight_opening(opening_squares: Sequence[int]) -> tuple[int, int]:
    """Replay ``opening_squares`` from standard 4 discs into ``(me, opp)`` to move.

    Handles explicit passes (``sq < 0``) as well as the rare trailing pass when the
    player to move after 8 moves has no legal reply.
    """
    me, opp = START_BLACK, START_WHITE
    for sq in opening_squares:
        if sq < 0:
            if legal_moves_mask(me, opp):
                raise ValueError("pass recorded when legal moves exist")
            me, opp = opp, me
            continue
        if not legal_moves_mask(me, opp):
            me, opp = opp, me
        me, opp = apply_move(me, opp, int(sq))
    me, opp = with_a_move(me, opp)
    if (me | opp).bit_count() != 12 or not legal_moves_mask(me, opp):
        raise ValueError(
            f"opening did not reach a valid 12-disc position with legal moves: "
            f"discs={(me | opp).bit_count()}"
        )
    return me, opp


def is_hard_ood(me: int, opp: int) -> bool:
    """True if the opening has a disc on corners/C/X squares or ``<= 3`` discs for a side."""
    return bool((me | opp) & NEAR_CORNERS) or min(me.bit_count(), opp.bit_count()) <= 3


def is_scattered12_reachable(me: int, opp: int) -> bool:
    """Exact check for whether ``Othello::scattered(12)`` can produce ``(me, opp)``."""
    all_d = me | opp
    return (
        (me & opp) == 0
        and all_d.bit_count() == 12
        and (all_d & CENTRE) == CENTRE
        and (all_d & ~CENTRAL_BOX) == 0
        and min(me.bit_count(), opp.bit_count()) >= 4
        and legal_moves_mask(me, opp) != 0
    )


def find_played_witness(me: int, opp: int) -> tuple[tuple[int, int], list[int]] | None:
    """Exact backward solver checking whether ``Othello::played()`` can reach ``(me, opp)``.

    Returns ``((start_me, start_opp), [sq0, ..., sq6])`` where ``(start_me, start_opp)``
    is a valid ``scattered(5)`` starting state (``five.opp`` to move with 2, 3, or 4
    discs) and ``sq0..sq6`` are 7 legal non-``NEAR_CORNERS`` moves leading to
    ``(me, opp)``. Returns ``None`` if no such sequence exists.
    """
    all_d = me | opp
    if (me & opp) != 0 or all_d.bit_count() != 12:
        return None
    if (all_d & CENTRE) != CENTRE or (all_d & NEAR_CORNERS) != 0:
        return None
    if min(me.bit_count(), opp.bit_count()) <= 3:
        return None
    if (all_d & AROUND) == 0:
        return None

    dead: set[tuple[int, int, int]] = set()

    def dfs(
        cur_me: int, cur_opp: int, rem: int
    ) -> tuple[tuple[int, int], list[int]] | None:
        if rem == 0:
            # In Othello::played(), five = scattered(5), State s = position(five.opp, five.me, 1).
            # For n=5: others = 5//2 + {0,1} = 2 or 3; with +/- others//3 -> {2, 3, 4}.
            if (
                cur_me.bit_count() in (2, 3, 4)
                and ((cur_me | cur_opp) & ~CENTRAL_BOX) == 0
            ):
                return (cur_me, cur_opp), []
            return None

        key = (cur_me, cur_opp, rem)
        if key in dead:
            return None

        all_now = cur_me | cur_opp
        outside = all_now & ~CENTRAL_BOX
        out_cnt = outside.bit_count()
        if out_cnt > rem:
            dead.add(key)
            return None

        # The previous move was played by cur_opp, never on CENTRE or NEAR_CORNERS.
        # Every disc outside CENTRAL_BOX must be removed within `rem` unplays,
        # and at least one disc must remain in AROUND for scattered(5).
        if out_cnt == rem:
            cands = cur_opp & outside
        else:
            cands = cur_opp & ~CENTRE
            if (all_now & AROUND).bit_count() == 1:
                cands &= ~AROUND

        while cands:
            lsb = cands & -cands
            sq = lsb.bit_length() - 1
            cands ^= lsb

            ray_opts: list[list[int]] = []
            impossible = False
            for ray in _RAYS[sq]:
                first = ray[0]
                if (cur_me >> first) & 1:
                    # If ray[0..j-1] are cur_me and ray[j] is cur_opp, playing sq
                    # in the unplayed position would have flipped ray[0..j-1],
                    # contradicting that they are still cur_me now.
                    j = 1
                    while j < len(ray) and ((cur_me >> ray[j]) & 1):
                        j += 1
                    if j < len(ray) and ((cur_opp >> ray[j]) & 1):
                        impossible = True
                        break
                elif (cur_opp >> first) & 1:
                    # If k >= 1 discs were flipped along this ray, ray[0..k-1] were
                    # cur_me (opponent) and ray[k] was cur_opp (anchor).
                    j = 1
                    opts = [0]
                    mask = 0
                    while j < len(ray) and ((cur_opp >> ray[j]) & 1):
                        mask |= 1 << ray[j - 1]
                        opts.append(mask)
                        j += 1
                    if len(opts) > 1:
                        ray_opts.append(opts)

            if impossible or not ray_opts:
                continue

            masks = [0]
            for opts in ray_opts:
                masks = [m | o for m in masks for o in opts]

            for fmask in masks:
                if fmask == 0:
                    continue
                prev_me = (cur_opp ^ lsb) ^ fmask
                prev_opp = cur_me | fmask
                res = dfs(prev_me, prev_opp, rem - 1)
                if res is not None:
                    return res[0], [*res[1], sq]

        dead.add(key)
        return None

    return dfs(me, opp, 7)


@cache
def _is_ggs_reachable_canonical(me: int, opp: int) -> tuple[bool, bool]:
    """Return ``(is_ggs_reachable, via_scattered12)`` for a canonical 12-disc board."""
    if (me & opp) != 0 or (me | opp).bit_count() != 12:
        return False, False
    if not legal_moves_mask(me, opp):
        return False, False
    if is_hard_ood(me, opp):
        return False, False
    if is_scattered12_reachable(me, opp):
        return True, True
    if find_played_witness(me, opp) is not None:
        return True, False
    if not legal_moves_mask(opp, me) and find_played_witness(opp, me) is not None:
        return True, False
    return False, False


def is_ggs_reachable(me: int, opp: int) -> bool:
    """Exact deterministic check of whether ``Othello::start()`` can produce ``(me, opp)``."""
    c_me, c_opp = canonical_board(me, opp)
    reachable, _ = _is_ggs_reachable_canonical(c_me, c_opp)
    return reachable


@dataclass(frozen=True)
class OpeningClassification:
    """Classification of a 12-disc opening board ``(me, opp)``."""

    is_ggs_reachable: bool
    is_hard_ood: bool
    is_soft_ood: bool
    via_scattered12: bool
    category: str  # "in_dist" | "soft_ood" | "hard_ood"


def classify_opening(me: int, opp: int) -> OpeningClassification:
    """Classify a 12-disc opening into ``in_dist``, ``soft_ood``, or ``hard_ood``."""
    hard = is_hard_ood(me, opp)
    if hard:
        return OpeningClassification(
            is_ggs_reachable=False,
            is_hard_ood=True,
            is_soft_ood=False,
            via_scattered12=False,
            category="hard_ood",
        )
    c_me, c_opp = canonical_board(me, opp)
    reachable, via_scattered = _is_ggs_reachable_canonical(c_me, c_opp)
    if reachable:
        return OpeningClassification(
            is_ggs_reachable=True,
            is_hard_ood=False,
            is_soft_ood=False,
            via_scattered12=via_scattered,
            category="in_dist",
        )
    return OpeningClassification(
        is_ggs_reachable=False,
        is_hard_ood=False,
        is_soft_ood=True,
        via_scattered12=False,
        category="soft_ood",
    )


@cache
def flipsight_opening_set() -> frozenset[tuple[int, int]]:
    """Exact set of all 67,245 canonical 12-disc boards reachable in 8 legal moves from start."""
    cur: set[tuple[int, int]] = {canonical_board(START_BLACK, START_WHITE)}
    for _ in range(8):
        nxt: set[tuple[int, int]] = set()
        for me, opp in cur:
            m_me, m_opp = with_a_move(me, opp)
            mask = legal_moves_mask(m_me, m_opp)
            while mask:
                lsb = mask & -mask
                sq = lsb.bit_length() - 1
                mask ^= lsb
                nme, nopp = apply_move(m_me, m_opp, sq)
                nxt.add(canonical_board(nme, nopp))
        cur = nxt
    out: set[tuple[int, int]] = set()
    for me, opp in cur:
        m_me, m_opp = with_a_move(me, opp)
        out.add(canonical_board(m_me, m_opp))
    return frozenset(out)


def is_flipsight_opening(me: int, opp: int) -> bool:
    """Return True iff ``(me, opp)`` is a 12-disc board reachable by 8 legal moves from start."""
    if (me & opp) != 0 or (me | opp).bit_count() != 12:
        return False
    return canonical_board(me, opp) in flipsight_opening_set()
