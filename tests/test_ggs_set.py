"""ggs_set.py's keys of positions."""

from example_modules import load_example

ggs_set, engines, game = load_example("othello", "ggs_set", "engines", "game")


def turned(discs: int) -> int:
    """The discs with the board turned a quarter clockwise: (row, column) to (column, 7 - row)."""
    return sum(1 << (i % 8 * 8 + 7 - i // 8) for i in range(64) if discs >> i & 1)


def test_a_position_shares_its_key_with_its_images_and_no_other():
    board = engines.Board()
    for move in ("f5", "d6"):
        board.play(game.action(move))
    me, opp = board.discs
    key = ggs_set.canonical_key(me, opp)
    quarter = turned(me), turned(opp)
    assert ggs_set.canonical_key(*quarter) == key
    assert ggs_set.canonical_key(*map(turned, quarter)) == key
    assert ggs_set.canonical_key(opp, me) != key
    assert ggs_set.canonical_key(me | 1, opp) != key


def test_the_central_box_holds_the_start_and_not_the_corners():
    start = engines.Board().discs
    assert not (start[0] | start[1]) & ~ggs_set.CENTRAL_BOX4
    assert ggs_set.CENTRAL_BOX4.bit_count() == 16
