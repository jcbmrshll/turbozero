"""Othello's rules, for the programs beside this one that make engine-labelled positions. Boards are
64-bit numbers: bit 0 is a1, bit 7 h1, bit 63 h8."""

import numpy as np

DIRECTIONS = (1, -1, 8, -8, 9, -9, 7, -7)
# along a row, a column and the diagonals: the step, and the squares that a turned disc can be on
_INNER = 0x7E7E7E7E7E7E7E7E
LINES = ((1, _INNER), (8, 2**64 - 1), (9, _INNER), (7, _INNER))
_SQUARES = np.arange(64).reshape(8, 8)
# (8, 64): for each of the board's symmetries, the square that ends up on each. The first changes nothing
SYMMETRIES = np.array(
    [np.rot90(b, k).ravel() for b in (_SQUARES, _SQUARES.T) for k in range(4)]
)


def square(name: str) -> int:
    """ "d3" (or "D3") -> 19."""
    return (int(name[1]) - 1) * 8 + "abcdefgh".index(name[0].lower())


def flips(mine: int, theirs: int, move: int) -> int:
    """The discs that `move` turns."""
    result = 0
    for step in DIRECTIONS:
        run, at = 0, move
        while True:
            column = at % 8
            at += step
            # off the board, or wrapped around from one edge to the other
            if not 0 <= at < 64 or abs(at % 8 - column) > 1:
                break
            if theirs >> at & 1:
                run |= 1 << at
                continue
            if mine >> at & 1:
                result |= run
            break
    return result


def legal_moves(mine: int, theirs: int) -> list[int]:
    moves = 0
    for step, between in LINES:
        turned = theirs & between
        up, down = turned & mine << step, turned & mine >> step
        for _ in range(5):
            up |= turned & up << step
            down |= turned & down >> step
        moves |= up << step | down >> step
    moves &= ~(mine | theirs)
    return [m for m in range(64) if moves >> m & 1]


def play(mine: int, theirs: int, move: int) -> tuple[int, int]:
    """(the mover's discs, the opponent's) after a legal `move`."""
    turned = flips(mine, theirs, move)
    if not turned or (mine | theirs) >> move & 1:
        raise ValueError(f"illegal move {move}")
    return mine | turned | 1 << move, theirs & ~turned
