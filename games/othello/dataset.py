"""Reads and checks a dataset that generate.cuh made: whole games of a network against itself, with all that
their searches found. COLUMNS says what there is.

    uv run games/othello/dataset.py data/a              checks every file, then says what is in them
    uv run games/othello/dataset.py data/a --positions 20000000      and how large so many would be

    file = Games("data/a/000012.games")
    file["me"], file.ply, file.deep         a row a position; which of them were searched in full
    file.dense("visits", rows)              (rows, 65), 0 for moves that aren't legal
"""

import argparse
import sys
from itertools import pairwise
from pathlib import Path

import numpy as np

PASS, NO_MOVE = 64, 255
# generate.cuh has the same
FULL, NOISY, PROVEN, AFTER_SOLVE, PERFECT, NEXT_PERFECT = 1, 2, 4, 8, 16, 32
MARGINS = 2 * np.arange(65) - 64  # what margin_logits are of

# What a column has a row for
GAME, SOLVE, LINE = "game", "solve", "move of a solve's line"
POSITION, MOVE = "position", "legal move of a position"
DEEP, DEEP_MOVE = "deep position", "legal move of a deep position"
# Boards are 64-bit numbers, a1 in the lowest bit, h1 the 8th. Values are discs, for the player to move unless it
# says otherwise. A deep position is one searched in full. The rows are in the games' order, a position's moves by
# their squares; where none is legal the pass is the one move
COLUMNS: dict[str, tuple[str, str, str]] = {
    "start_me": ("u8", GAME, "the first position: discs of the player to move"),
    "start_opp": ("u8", GAME, "and the other's"),
    "start_player": ("u1", GAME, "who is to move there, 0 or 1"),
    "game_moves": ("u1", GAME, "how many positions it has"),
    "game_solves": ("u1", GAME, "how many of its positions were solved, 0 to 2"),
    "solve_ply": ("u1", SOLVE, "which one, counted from the game's first"),
    "solve_margin": ("i1", SOLVE, "its exact final margin, for the player to move there"),
    "solve_moves": ("u1", SOLVE, "how long its line is"),
    "solve_line": ("u1", LINE, "perfect play from there until nobody can move"),
    "me": ("u8", POSITION, "discs of the player to move"),
    "opp": ("u8", POSITION, "and the other's"),
    "legal": ("u8", POSITION, "the legal squares, none if it is a pass"),
    "player": ("u1", POSITION, "who is to move, 0 or 1"),
    "flags": ("u1", POSITION, ("FULL: a deep one. NOISY: with root noise. PROVEN: the search"
              " proved its value. AFTER_SOLVE: after the game's first solve. PERFECT and NEXT_PERFECT: the action or"
              " the next one is from a solve's line, as the game had stopped")),
    "action": ("u1", POSITION, "the move played, 64 a pass"),
    "next_action": ("u1", POSITION, "the other player's answer, 255 if the game was over"),
    "margin": ("i1", POSITION, "the outcome: the exact margin of the next solve, or the game's own"),
    "moves_to_outcome": ("u1", POSITION, "how many moves later that position comes"),
    "end_me": ("u8", POSITION, "the final board there: discs of the player to move now"),
    "end_opp": ("u8", POSITION, "and the other's"),
    "raw_value": ("f4", POSITION, "the network's own margin"),
    "raw_top_action": ("u1", POSITION, "its likeliest move"),
    "search_value": ("f4", POSITION, "the margin the search found"),
    "search_loss": ("f2", POSITION, "how much better the most visited move is than raw_top_action"),
    "search_shift": ("f2", POSITION, "how far search_value is from raw_value"),
    "policy_kl": ("f2", POSITION, "of the visits from the prior, by the prior's temperature"),
    "top_action": ("u1", POSITION, "the most visited move"),
    "logit": ("f2", MOVE, "the network's policy, not divided by a temperature"),
    "visits": ("u2", MOVE, "the search's, those kept from the moves before too"),
    "q": ("f2", MOVE, "the value of the move, NaN without visits"),
    "early_search_value": ("f4", DEEP, "search_value after the first early_visits of the search"),
    "early_search_loss": ("f2", DEEP, "search_loss then"),
    "early_search_shift": ("f2", DEEP, "search_shift then"),
    "early_policy_kl": ("f2", DEEP, "policy_kl then"),
    "early_top_action": ("u1", DEEP, "top_action then"),
    "margin_logits": ("f2", DEEP, "the network's 65 logits of the margin, for MARGINS"),
    "early_visits": ("u2", DEEP_MOVE, "visits then"),
    "early_q": ("f2", DEEP_MOVE, "q then"),
    "noisy_prior": ("f2", DEEP_MOVE, "the prior the search went by, noise and temperature in it"),
}  # fmt: skip


def shifted(boards: np.ndarray, step: int) -> np.ndarray:
    """One step on: 1 right, 8 down, 9 and 7 the diagonals, and back if below 0. None goes around an edge."""
    left, right = np.uint64(0xFEFEFEFEFEFEFEFE), np.uint64(0x7F7F7F7F7F7F7F7F)
    by = np.uint64(abs(step))
    moved = boards << by if step > 0 else boards >> by
    if step in (1, 9, -7):
        return moved & left
    return moved & right if step in (-1, -9, 7) else moved


STEPS = (1, -1, 8, -8, 9, -9, 7, -7)


def lines(boards: np.ndarray, discs: np.ndarray, step: int) -> np.ndarray:
    """The unbroken runs of `discs` that begin a step from `boards`."""
    run = shifted(boards, step) & discs
    for _ in range(5):
        run |= shifted(run, step) & discs
    return run


def legal_moves(me: np.ndarray, opp: np.ndarray) -> np.ndarray:
    found = np.zeros_like(me)
    for step in STEPS:
        found |= shifted(lines(me, opp, step), step)
    return found & ~(me | opp)


def play(me: np.ndarray, opp: np.ndarray, action: np.ndarray) -> tuple[np.ndarray, ...]:
    """The boards after the moves, for the player whose turn it is then."""
    square = np.where(
        action < PASS, np.uint64(1) << (action.astype("u8") & np.uint64(63)), 0
    ).astype("u8")
    turned = np.zeros_like(me)
    for step in STEPS:
        run = lines(square, opp, step)
        turned |= np.where(shifted(run, step) & me, run, np.uint64(0))
    return opp & ~turned, me | turned | square


def final_margin(me: np.ndarray, opp: np.ndarray) -> np.ndarray:
    mine, theirs = np.bitwise_count(me).astype(int), np.bitwise_count(opp).astype(int)
    return mine - theirs + np.sign(mine - theirs) * (64 - mine - theirs)


def starts_of(counts: np.ndarray) -> np.ndarray:
    return np.cumsum(counts, dtype="i8") - counts


class Games:
    """A file."""

    def __init__(self, path: Path | str):
        self.path = Path(path)
        with open(path, "rb") as file:
            settings = iter(lambda: file.readline().decode().split(), [])
            self.settings = {name: value for name, value in settings}
            rows = [line for line in iter(lambda: file.readline().decode().split(), [])]
            at = -(-file.tell() // 64) * 64
        data = np.memmap(path, "u1", "r")
        self.columns: dict[str, np.ndarray] = {}
        for name, kind, count, width in rows:
            shape = (int(count), int(width))
            size = np.dtype("<" + kind).itemsize * shape[0] * shape[1]
            if at + size > len(data):
                raise ValueError(f"{path} is cut short")
            column = data[at : at + size].view("<" + kind)
            self.columns[name] = column.reshape(shape) if shape[1] > 1 else column
            at += -(-size // 64) * 64
        if at != len(data):
            raise ValueError(f"{path} is longer than its columns")
        self.first = starts_of(self["game_moves"])  # each game's first position
        self.game = np.repeat(np.arange(len(self.first)), self["game_moves"])
        # each position's place in its game, and which are deep
        self.ply = np.arange(len(self.game)) - self.first[self.game]
        self.deep = np.flatnonzero(self["flags"] & FULL)
        # how many moves are legal, and where a position's are in the columns that have a row for each
        self.moves = np.maximum(np.bitwise_count(self["legal"]), 1).astype("i8")
        self.move_at = starts_of(self.moves)
        self.deep_move_at = starts_of(self.moves[self.deep])

    def __getitem__(self, name: str) -> np.ndarray:
        return self.columns[name]

    @property
    def game_ids(self) -> np.ndarray:
        """The games' numbers in the whole dataset, by which their random numbers were drawn."""
        count = int(self.settings["file_games"])
        return int(self.path.stem) * count + np.arange(count)

    def move_actions(self, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """For each legal move of these positions, in the columns' order: its position's place in `rows`,
        and the action."""
        legal = np.asarray(self["legal"][rows], "<u8")
        bits = np.unpackbits(legal.view("u1").reshape(-1, 8), axis=1, bitorder="little")
        with_pass = np.concatenate([bits, (legal == 0)[:, None]], 1)
        at, action = np.nonzero(with_pass)
        return at, action

    def dense(self, name: str, rows: np.ndarray) -> np.ndarray:
        """A column of moves as (rows, 65), 0 for those that aren't legal. For one of the deep positions' moves,
        `rows` count these alone: self.deep[rows] are the positions."""
        is_deep = COLUMNS[name][1] == DEEP_MOVE
        at, action = self.move_actions(self.deep[rows] if is_deep else rows)
        first = (self.deep_move_at if is_deep else self.move_at)[rows]
        order = np.arange(len(at)) - starts_of(np.bincount(at, minlength=len(rows)))[at]
        out = np.zeros((len(rows), PASS + 1), self[name].dtype)
        out[at, action] = self[name][first[at] + order]
        return out


def check(file: Games) -> None:
    """Raises ValueError with what is wrong. The games are replayed by the rules above, not by the program's
    that made them, and what follows from other columns is worked out again."""

    def must(ok: np.ndarray | bool, what: str) -> None:
        if not np.all(ok):
            count = np.size(ok) - np.count_nonzero(ok)
            raise ValueError(
                f"{file.path}: {what}: not so for {count} of {np.size(ok)}"
            )

    rows = {
        GAME: int(file.settings["file_games"]), SOLVE: file["game_solves"].sum(), LINE: file["solve_moves"].sum(),
        POSITION: file["game_moves"].sum(), MOVE: file.moves.sum(), DEEP: len(file.deep),
        DEEP_MOVE: file.moves[file.deep].sum(),
    }  # fmt: skip
    must(set(file.columns) == set(COLUMNS), "the columns are those of COLUMNS")
    for name, (kind, per, _) in COLUMNS.items():
        shape = (rows[per], 65) if name == "margin_logits" else (rows[per],)
        must(
            file[name].shape == shape and file[name].dtype == np.dtype("<" + kind),
            f"{name} has a row a {per}",
        )
        if kind[0] == "f" and name not in ("q", "early_q"):
            must(np.isfinite(file[name]), f"{name} is a number")

    # the games
    me, opp, player, action = (file[n] for n in ("me", "opp", "player", "action"))
    flags, last = file["flags"], file.first + file["game_moves"] - 1
    must(me[file.first] == file["start_me"], "a game begins at its start")
    must(opp[file.first] == file["start_opp"], "a game begins at its start")
    must(player[file.first] == file["start_player"], "a game begins at its start")
    must(np.bitwise_count(me | opp)[file.first] == 12, "a game begins with 12 discs")
    must((me & opp) == 0, "a square has one disc")
    must(file["legal"] == legal_moves(me, opp), "the legal moves are the rules'")
    one = np.uint64(1)
    for name in ("action", "top_action", "raw_top_action", "early_top_action"):
        at = file.deep if name.startswith("early") else slice(None)
        legal, move = file["legal"][at], file[name]
        is_legal = np.where(
            move < PASS, legal >> (move.astype("u8") & np.uint64(63)) & one, legal == 0
        )
        must(is_legal.astype(bool), f"{name} is legal")
    after_me, after_opp = play(me, opp, action)
    goes_on = np.ones(len(me), bool)
    goes_on[last] = False
    before, after = np.flatnonzero(goes_on), np.flatnonzero(goes_on) + 1
    must(
        (after_me[before] == me[after]) & (after_opp[before] == opp[after]),
        "a move leads to the next position",
    )
    must(player[before] != player[after], "players take turns")
    must(
        file["next_action"][before] == action[after],
        "next_action is the next position's",
    )
    perfect, next_perfect = (flags & PERFECT) > 0, (flags & NEXT_PERFECT) > 0
    must(next_perfect[before] == perfect[after], "flags know the next move's")

    # the solves, and the lines of play from there
    owner = np.repeat(np.arange(rows[GAME]), file["game_solves"])
    at = file.first[owner] + file["solve_ply"]
    beyond = at > last[owner]  # the position that the last move led to
    within = np.minimum(at, last[owner])
    now_me = np.where(beyond, after_me[within], me[within])
    now_opp = np.where(beyond, after_opp[within], opp[within])
    mover = np.where(beyond, 1 - player[within], player[within])
    length, line_at = file["solve_moves"].astype(int), starts_of(file["solve_moves"])
    for i in range(length.max(initial=0)):
        on = np.flatnonzero(length > i)
        move = file["solve_line"][line_at[on] + i]
        legal = legal_moves(now_me[on], now_opp[on])
        must(
            np.where(
                move < PASS,
                legal >> (move.astype("u8") & np.uint64(63)) & one,
                legal == 0,
            ).astype(bool),
            "a line's moves are legal",
        )
        now_me[on], now_opp[on] = play(now_me[on], now_opp[on], move)
    over = (legal_moves(now_me, now_opp) | legal_moves(now_opp, now_me)) == 0
    must(over, "a line ends where nobody can move")
    # from here on for player 0
    flipped = (mover + length) % 2 == 1
    ends = np.where(flipped, now_opp, now_me), np.where(flipped, now_me, now_opp)
    must(
        final_margin(*ends) * (1 - 2 * mover.astype(int)) == file["solve_margin"],
        "a line has the solve's margin",
    )

    # a game that stopped goes on by its last solve's line: its last position has the first move, and the second for
    # the answer
    stopped = np.zeros(rows[GAME], bool)
    answer = np.full(rows[GAME], NO_MOVE)
    for i in np.flatnonzero((at == last[owner]) & (length > 0)):
        begins, game = line_at[i], owner[i]
        stopped[game] = perfect[last[game]]
        must(
            not stopped[game] or file["solve_line"][begins] == action[last[game]],
            "a game that stopped goes on by its line",
        )
        if stopped[game] and length[i] > 1:
            answer[game] = file["solve_line"][begins + 1]
    must(file["next_action"][last] == answer, "the last next_action is the line's")
    must(next_perfect[last] == (answer != NO_MOVE), "flags know the next move's")
    left = legal_moves(after_me[last], after_opp[last]) | legal_moves(
        after_opp[last], after_me[last]
    )
    must(stopped | (left == 0), "a game stops at a solve or is over")

    # the outcomes: of the position moves_to_outcome later, if that was solved, or of the game's end
    target = np.arange(len(me)) + file["moves_to_outcome"]
    order = np.searchsorted(at, target)
    solved = order < len(at)
    solved[solved] = (at[order[solved]] == target[solved]) & (
        owner[order[solved]] == file.game[solved]
    )
    own = last[file.game]
    must(
        solved | (target == own + 1),
        "an outcome is that of a solve or of the game's end",
    )
    second = player[own] == 0  # after the last move it is the other's turn
    end = [
        np.where(second, after_opp[own], after_me[own]),
        np.where(second, after_me[own], after_opp[own]),
    ]
    # the board after the last move, by players 0 and 1
    for side in (0, 1):
        end[side][solved] = ends[side][order[solved]]
    must(
        np.where(player == 0, end[0], end[1]) == file["end_me"],
        "end_me is the final board's",
    )
    must(
        np.where(player == 0, end[1], end[0]) == file["end_opp"],
        "end_opp is the final board's",
    )
    must(
        final_margin(file["end_me"], file["end_opp"]) == file["margin"],
        "margin is the final board's",
    )
    ended = (
        legal_moves(file["end_me"], file["end_opp"])
        | legal_moves(file["end_opp"], file["end_me"])
    ) == 0
    must(ended, "nobody can move on a final board")

    # the searches
    full, early = int(file.settings["full_visits"]), int(file.settings["early_visits"])
    is_deep = (flags & FULL) > 0
    visits = np.add.reduceat(file["visits"].astype(int), file.move_at)
    must(
        visits >= np.where(is_deep, full, int(file.settings["fast_visits"])),
        "a search has all its visits",
    )
    must(
        (file["visits"] == 0) == np.isnan(file["q"]),
        "a move has a value if it has visits",
    )
    if rows[DEEP]:
        firsts = np.add.reduceat(file["early_visits"].astype(int), file.deep_move_at)
        must(
            visits[file.deep] - firsts == full - early,
            "the first part of a search lacks the visits of the rest",
        )
        at = np.repeat(
            file.move_at[file.deep] - file.deep_move_at, file.moves[file.deep]
        ) + np.arange(rows[DEEP_MOVE])
        must(
            file["early_visits"] <= file["visits"][at],
            "a move had no more visits before",
        )
        must(
            (file["early_visits"] == 0) == np.isnan(file["early_q"]),
            "a move has a value if it has visits",
        )
        priors = np.add.reduceat(file["noisy_prior"].astype("f8"), file.deep_move_at)
        must(np.abs(priors - 1) < 0.01, "noisy priors add up to 1")
        logits = file["margin_logits"].astype("f8")
        shares = np.exp(logits - logits.max(1, keepdims=True))
        mean = (shares * MARGINS).sum(1) / shares.sum(1)
        must(
            np.abs(mean - file["raw_value"][file.deep]) < 0.1,
            "margin_logits have raw_value as their mean",
        )
    for kind, at, size, temperature in (
        ("", slice(None), file.move_at, np.where(is_deep, *(float(file.settings[f"{k}_prior_temperature"]) for k in ("full", "fast")))),
        ("early_", file.deep, file.deep_move_at, np.full(rows[DEEP], float(file.settings["full_prior_temperature"]))),
    ):  # fmt: skip
        for name, value in summary(file, kind, at, size, temperature).items():
            if name == "search_value":
                # where a move is proven to be worth so much, or every move at most that, it is that and no average
                have, best = file[kind + name], np.fmax.reduceat(file[kind + "q"], size)
                backed = np.where(have > value, best > have - 0.05, best < have + 0.05)
                value = np.where(backed & (have % 2 == 0), have, value)
            # a loss is the difference of two values, which f2 has in steps of up to 1/32
            slack = 0.035 if name == "search_loss" else 0.02
            near = np.abs(value - file[kind + name]) < slack + 0.002 * np.abs(value)
            must(
                near, f"{kind}{name} follows from the moves' visits, values and logits"
            )


def summary(
    file: Games,
    kind: str,
    at: slice | np.ndarray,
    starts: np.ndarray,
    temperature: np.ndarray,
) -> dict[str, np.ndarray]:
    """What the search changed, worked out again from what is known of each move."""
    if not len(starts):
        return {}
    counts = file.moves[at]
    row = np.repeat(np.arange(len(counts)), counts)
    visits, q = file[kind + "visits"].astype("f8"), file[kind + "q"].astype("f8")
    logit = file["logit"].astype("f8")
    if kind:
        logit = logit[
            np.repeat(file.move_at[at] - starts, counts) + np.arange(len(row))
        ]
    logit = logit / temperature[row]
    share = np.exp(logit - np.maximum.reduceat(logit, starts)[row])
    prior = share / np.add.reduceat(share, starts)[row]
    part = visits / np.add.reduceat(visits, starts)[row]
    spread = 0.999 * prior + 0.001 / counts[row]
    kl = np.add.reduceat(
        part * np.log(np.where(part > 0, part, 1) / spread) * (part > 0), starts
    )
    action = file.move_actions(np.arange(len(file.game))[at])[1]
    top = q[action == file[kind + "top_action"][row]]
    raw_top = q[action == file["raw_top_action"][at][row]]
    loss = np.where(np.isnan(raw_top), 0, np.maximum(top - raw_top, 0))
    shift = np.abs(file[kind + "search_value"] - file["raw_value"][at])
    # the network's own value counts as a visit
    total = np.add.reduceat(visits * np.nan_to_num(q), starts) + file["raw_value"][at]
    value = total / (np.add.reduceat(visits, starts) + 1)
    top_action = first_highest(visits, row, action, starts)
    # as f2 two logits may be equal that weren't: then either may have been the higher
    said = file["raw_top_action"][at]
    is_highest = logit[action == said[row]] == np.maximum.reduceat(logit, starts)
    raw_top_action = np.where(is_highest, said, NO_MOVE)
    return {
        "policy_kl": np.maximum(kl, 0), "search_loss": loss, "search_shift": shift, "search_value": value,
        "top_action": top_action,
    } | ({} if kind else {"raw_top_action": raw_top_action})  # fmt: skip


def first_highest(
    of: np.ndarray, row: np.ndarray, action: np.ndarray, starts: np.ndarray
) -> np.ndarray:
    """Each position's move that has the most, the first of equals."""
    highest = np.flatnonzero(of == np.maximum.reduceat(of, starts)[row])
    return action[highest[np.unique(row[highest], return_index=True)[1]]]


def bytes_of(file: Games) -> dict[str, int]:
    return {name: column.nbytes for name, column in file.columns.items()}


def describe(files: list[Games], positions: int) -> str:
    """What is in them, and each column's size for so many deep positions."""

    def of(name: str) -> np.ndarray:
        return np.concatenate([file[name] for file in files])

    flags, margin = of("flags"), of("margin").astype(int)
    deep = (flags & FULL) > 0
    games, count = sum(len(f.first) for f in files), max(1, int(deep.sum()))
    empties = 64 - np.bitwise_count(of("me") | of("opp")).astype(int)
    text = [
        f"{len(files)} files, {games} games, {len(flags)} positions, {deep.sum()} of them deep",
        f"a game: {len(flags) / games:.1f} positions, {count / games:.2f} deep; legal moves: {np.mean(np.concatenate([f.moves for f in files])):.2f}",
        "shares: " + ", ".join(
            f"{name} {np.mean((flags & bit) > 0):.1%}"
            for name, bit in (("noisy", NOISY), ("proven", PROVEN), ("after a solve", AFTER_SOLVE))),
        "", f"{'':18}{'all':>9}{'deep':>9}{'deep, early':>13}",
    ]  # fmt: skip
    for name in ("search_value", "raw_value"):
        off = np.abs(of(name) - margin)
        early = (
            f"{np.abs(of('early_search_value') - margin[deep]).mean():13.3f}"
            if name[0] == "s" and deep.any()
            else ""
        )
        text.append(
            f"|{name[:-6]} - margin|".ljust(18)
            + f"{off.mean():9.3f}{off[deep].mean() if deep.any() else 0:9.3f}{early}"
        )
    for name in ("search_loss", "search_shift", "policy_kl"):
        x = of(name).astype("f8")
        text.append(
            f"{name:18}{x.mean():9.3f}{x[deep].mean() if deep.any() else 0:9.3f}{of('early_' + name).astype('f8').mean() if deep.any() else 0:13.3f}"
        )
    changed = of("top_action") != of("raw_top_action")
    text.append(f"{'top move changed':18}{changed.mean():9.1%}{changed[deep].mean() if deep.any() else 0:9.1%}"
                f"{(of('early_top_action') != of('raw_top_action')[deep]).mean() if deep.any() else 0:13.1%}")  # fmt: skip
    text.append("")
    for what, values, edges in (
        ("empty squares", empties, (0, 15, 20, 30, 40, 53)),
        ("|margin|", np.abs(margin), (0, 3, 9, 17, 33, 65)),
    ):
        parts = [
            f"{a} to {b - 1}: {np.mean((values[deep] >= a) & (values[deep] < b)):.1%}"
            for a, b in pairwise(edges)
        ]
        text.append(f"deep positions by {what}: " + ", ".join(parts))
    boards = np.stack([of("me")[deep], of("opp")[deep]], 1)
    text += [
        f"deep positions that come once: {len(np.unique(boards, axis=0)) / count:.2%} different ones",
        "",
    ]
    text.append(
        f"{'column':20}{'type':6}{'a row for each':32}{'bytes a deep position':>22}{f'GB for {positions / 1e6:g}M':>14}"
    )
    total = 0.0
    for name, (kind, per, _) in COLUMNS.items():
        each = sum(bytes_of(f)[name] for f in files) / count
        total += each
        text.append(
            f"{name:20}{kind:6}{per:32}{each:22.1f}{each * positions / 1e9:14.2f}"
        )
    text.append(f"{'in all':58}{total:22.1f}{total * positions / 1e9:14.2f}")
    return "\n".join(text)


def main(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(
        description="Checks a dataset and says what is in it"
    )
    parser.add_argument("folder", type=Path)
    parser.add_argument(
        "--positions", type=int, default=20_000_000, help="deep ones, to size it for"
    )
    args = parser.parse_args(argv)
    paths = sorted(args.folder.glob("*.games"))
    if not paths:
        raise SystemExit(f"there are no files in {args.folder}")
    files = []
    for i, path in enumerate(paths):
        files.append(Games(path))
        check(files[-1])
        print(f"{i + 1}/{len(paths)} right", flush=True)
    settings = {tuple(file.settings.items()) for file in files}
    if len(settings) > 1:
        raise SystemExit("the files were made by different settings")
    print(describe(files, args.positions))


if __name__ == "__main__":
    main(sys.argv[1:])
