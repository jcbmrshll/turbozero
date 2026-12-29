import argparse
import dataclasses
import json
import random
import sqlite3
import sys
from pathlib import Path
from typing import ClassVar

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "examples" / "othello"))

import engine_set
import label_positions
from engine_set import ILLEGAL, EngineSet, selectable
from engines import Board, MoveScores


def board_obs(n_discs: int, rng: np.random.Generator) -> np.ndarray:
    """An (8, 8, 2) observation with `n_discs` discs, at random, of either player."""
    obs = np.zeros((64, 2), bool)
    squares = rng.choice(64, n_discs, replace=False)
    obs[squares, rng.integers(0, 2, n_discs)] = True
    return obs.reshape(8, 8, 2)


def legal_mask(moves) -> np.ndarray:
    mask = np.zeros(65, bool)
    mask[list(moves)] = True
    return mask


def tiny_set(rng: np.random.Generator, n: int = 4) -> EngineSet:
    obs = np.stack([board_obs(20 + i, rng) for i in range(n)])
    legal = np.stack([legal_mask([i, i + 1, i + 7]) for i in range(n)])
    scores = np.where(legal, rng.integers(-20, 20, (n, 65)), ILLEGAL).astype(np.int16)
    empties = (64 - obs.sum(axis=(1, 2, 3))).astype(np.int8)
    return EngineSet(
        obs=obs,
        legal=legal,
        scores=scores,
        depth=np.minimum(empties, 26).astype(np.int8),
        exact=empties <= 26,
        labeller=np.zeros(n, np.int8),
        labeller_names=["neural-reversi level 26"],
        source=np.array([0, 0, 1, 1], np.int8)[:n],
        source_names=["vs-engines", "head_to_head"],
        source_descriptions=["evals.db games: a", "evals.db games: b"],
        game=np.array([7, 7, 9, 12], np.int64)[:n],
        empties=empties,
    )


def test_a_set_saves_and_loads_unchanged(tmp_path):
    s = tiny_set(np.random.default_rng(0))

    s.save(tmp_path / "sets" / "set.npz")
    loaded = EngineSet.load(tmp_path / "sets" / "set.npz")

    for field in ("obs", "legal", "scores", "depth", "exact", "labeller", "source"):
        np.testing.assert_array_equal(getattr(loaded, field), getattr(s, field))
    np.testing.assert_array_equal(loaded.game, s.game)
    np.testing.assert_array_equal(loaded.empties, s.empties)
    for names in ("labeller_names", "source_names", "source_descriptions"):
        assert getattr(loaded, names) == getattr(s, names)
    assert loaded.describe() == {
        "labellers": {"neural-reversi level 26": 4},
        "exact": int(s.exact.sum()),
        "sources": {
            "vs-engines": {"positions": 2, "description": "evals.db games: a"},
            "head_to_head": {"positions": 2, "description": "evals.db games: b"},
        },
    }
    assert not list((tmp_path / "sets").glob("*.tmp*"))


def test_child_positions_are_each_legal_move_played():
    # Black to move: at the standard start, then where either move leaves White none but to pass
    start, passes = np.zeros((2, 8, 8, 2), bool)
    start[3, 4, 0] = start[4, 3, 0] = start[3, 3, 1] = start[4, 4, 1] = True
    passes[0, 0, 0] = passes[0, 1, 1] = passes[7, 0, 0] = passes[7, 1, 1] = True
    s = tiny_set(np.random.default_rng(0), 2)
    legal = np.stack([legal_mask([19, 26, 37, 44]), legal_mask([2, 58])])
    s = dataclasses.replace(
        s,
        obs=np.stack([start, passes]),
        legal=legal,
        scores=np.where(legal, 3, ILLEGAL).astype(np.int16),
    )

    children = s.child_positions(symmetrize=False)

    assert children.pos_index.tolist() == [0, 0, 0, 0, 1, 1]
    assert children.act_index.tolist() == [19, 26, 37, 44, 2, 58]
    # after d3 White is to move, with 1 disc against Black's 4
    assert children.sign[0] == -1
    assert children.observations[0].sum(axis=(0, 1)).tolist() == [1, 4]
    # after c1 one white disc is left; the pass is a move of its own, so it's White's turn
    assert children.sign[4] == -1
    assert children.observations[4].sum(axis=(0, 1)).tolist() == [1, 4]
    np.testing.assert_array_equal(children.legal, legal)
    np.testing.assert_array_equal(children.scores, s.scores)


def test_a_subset_keeps_its_positions_with_every_source():
    s = tiny_set(np.random.default_rng(0))

    sub = s.subset(np.array([False, True, False, True]))

    np.testing.assert_array_equal(sub.game, [7, 12])
    np.testing.assert_array_equal(sub.obs, s.obs[[1, 3]])
    assert sub.source_names == s.source_names and len(sub) == 2


def test_a_set_reports_its_phases_and_on_request_its_sources():
    s = tiny_set(np.random.default_rng(0))
    # a 12-disc random start (52 empty squares) is an opening position too
    s = EngineSet(**{**s.__dict__, "empties": np.array([45, 30, 10, 52], np.int8)})

    groups = s.groups()
    by_source = s.groups(by_source=True)

    # metrics by game phase and by balance; by source only when asked (for checking a set)
    names = ["opening", "midgame", "endgame", "even", "moderate", "lopsided"]
    assert list(groups) == names
    assert list(by_source) == ["vs-engines", "head_to_head", *names]
    np.testing.assert_array_equal(by_source["head_to_head"], [False, False, True, True])
    np.testing.assert_array_equal(groups["opening"], [True, False, False, True])
    np.testing.assert_array_equal(groups["endgame"], [False, False, True, False])
    positions = s.scored_positions()
    assert positions.scores.dtype == np.float32
    assert positions.observations.shape == (4, 8, 8, 2)
    assert list(positions.groups) == names
    # standard errors resample games whole
    np.testing.assert_array_equal(positions.clusters, s.game)
    assert list(s.scored_positions(by_source=True).groups)[:2] == [
        "vs-engines",
        "head_to_head",
    ]


def test_filtered_positions_are_those_the_network_decides_in_halves():
    s = tiny_set(np.random.default_rng(0))
    # positions with 20 empty squares or fewer are the solver's
    s = EngineSet(**{**s.__dict__, "empties": np.array([45, 30, 20, 21], np.int8)})

    filtered = s.scored_positions(filtered=True)

    assert filtered.scores.dtype == np.float32
    # each in its symmetry, as every position is
    seen = s.symmetrized()
    np.testing.assert_array_equal(filtered.observations, seen.obs[[0, 1, 3]])
    np.testing.assert_array_equal(filtered.scores, seen.scores[[0, 1, 3]])
    np.testing.assert_array_equal(filtered.legal, seen.legal[[0, 1, 3]])
    np.testing.assert_array_equal(filtered.clusters, s.game[[0, 1, 3]])
    groups = {k: v.tolist() for k, v in filtered.groups.items()}
    assert list(groups) == ["opening", "midgame", "even", "moderate", "lopsided"]
    assert groups["opening"] == [True, False, False]
    assert groups["midgame"] == [False, True, True]
    assert list(s.scored_positions(by_source=True, filtered=True).groups)[:4] == [
        "vs-engines",
        "head_to_head",
        "opening",
        "midgame",
    ]


def test_balance_groups_go_by_the_best_scores_size():
    s = tiny_set(np.random.default_rng(0))
    best = [-2, 3, -9, 8]
    scores = np.where(s.legal, -64, ILLEGAL).astype(np.int16)
    for i, b in enumerate(best):
        scores[i, np.nonzero(s.legal[i])[0][0]] = b
    s = EngineSet(**{**s.__dict__, "scores": scores})

    groups = s.groups()

    assert groups["even"].tolist() == [True, False, False, False]
    assert groups["moderate"].tolist() == [False, True, False, True]
    assert groups["lopsided"].tolist() == [False, False, True, False]


def real_set(seed: int = 0, games: int = 6) -> EngineSet:
    """A set of the positions of random games, each legal move scored at random, with a position
    whose only move is a pass."""
    rng = random.Random(seed)
    positions = [
        p
        for _ in range(games)
        for p in label_positions.game_positions(random_game(rng))
    ]
    # neither player has a move: a1 against c3
    stuck = np.zeros((8, 8, 2), bool)
    stuck[0, 0, 0] = stuck[2, 2, 1] = True
    positions.append((stuck, legal_mask([engine_set.PASS])))
    obs = np.stack([o for o, _ in positions])
    legal = np.stack([m for _, m in positions])
    n = len(obs)
    scores = np.where(
        legal, np.random.default_rng(seed).integers(-64, 65, (n, 65)), ILLEGAL
    )
    empties = (64 - obs.sum(axis=(1, 2, 3))).astype(np.int8)
    return EngineSet(
        obs=obs,
        legal=legal,
        scores=scores.astype(np.int16),
        depth=empties,
        exact=np.ones(n, bool),
        labeller=np.zeros(n, np.int8),
        labeller_names=["random"],
        source=np.zeros(n, np.int8),
        source_names=["random"],
        source_descriptions=["random games"],
        game=np.arange(n, dtype=np.int64) // 61,
        empties=empties,
    )


def board_legal(obs: np.ndarray) -> np.ndarray:
    """(65,) the legal actions of an (8, 8, 2) observation by the rules: a pass when there's no
    move."""
    bits = 1 << np.arange(64, dtype=object)
    me, opp = (int((obs[..., i].reshape(64) * bits).sum()) for i in (0, 1))
    moves = Board.at(me, opp, "b").legal()
    return legal_mask(moves or [engine_set.PASS])


@pytest.mark.parametrize("index", range(8))
def test_each_symmetry_keeps_positions_legal_with_their_scores(monkeypatch, index):
    s = real_set()
    for o, m in zip(s.obs, s.legal, strict=True):
        np.testing.assert_array_equal(board_legal(o), m)
    monkeypatch.setattr(
        engine_set, "symmetry_indices", lambda obs: np.full(len(obs), index)
    )

    seen = s.symmetrized()
    positions = s.scored_positions()

    np.testing.assert_array_equal(positions.observations, seen.obs)
    np.testing.assert_array_equal(positions.legal, seen.legal)
    np.testing.assert_array_equal(positions.scores, seen.scores)
    if index:
        assert (seen.obs != s.obs).any()
    for o, m in zip(seen.obs, seen.legal, strict=True):
        np.testing.assert_array_equal(board_legal(o), m)
    np.testing.assert_array_equal(seen.scores != ILLEGAL, seen.legal)
    # pass stays pass, with its score
    np.testing.assert_array_equal(
        seen.legal[:, engine_set.PASS], s.legal[:, engine_set.PASS]
    )
    np.testing.assert_array_equal(
        seen.scores[:, engine_set.PASS], s.scores[:, engine_set.PASS]
    )
    # the same position, so the same discs, empty squares and scores, moved with their squares
    np.testing.assert_array_equal(seen.obs.sum(axis=(1, 2)), s.obs.sum(axis=(1, 2)))
    np.testing.assert_array_equal(64 - seen.obs.sum(axis=(1, 2, 3)), s.empties)
    np.testing.assert_array_equal(
        np.sort(seen.scores, axis=1), np.sort(s.scores, axis=1)
    )
    best = np.sort(np.where(s.legal, s.scores, -1000), axis=1)
    seen_best = np.sort(np.where(seen.legal, seen.scores, -1000), axis=1)
    np.testing.assert_array_equal(seen_best[:, -1], best[:, -1])
    np.testing.assert_array_equal(seen_best[:, -2], best[:, -2])
    for field in ("depth", "exact", "labeller", "source", "game", "empties"):
        np.testing.assert_array_equal(getattr(seen, field), getattr(s, field))
    # a square's disc and its action's score land on the same square
    actions = engine_set.SYMMETRY_ACTIONS[index]
    flat, seen_flat = s.obs.reshape(len(s), 64, 2), seen.obs.reshape(len(s), 64, 2)
    np.testing.assert_array_equal(seen_flat, flat[:, actions[:64]])
    np.testing.assert_array_equal(seen.scores, s.scores[:, actions])


def test_symmetries_are_trainings():
    import jax.numpy as jnp
    from game import make_symmetry_transform_fn

    from core.memory.replay_memory import BaseExperience

    s = real_set(games=2)
    for index, (turns, transpose) in enumerate(engine_set.SYMMETRIES):
        image = make_symmetry_transform_fn(turns, transpose)(
            BaseExperience(
                reward=jnp.zeros((len(s), 2)),
                policy_weights=jnp.asarray(s.scores, jnp.float32),
                policy_mask=jnp.asarray(s.legal),
                observation_nn=jnp.asarray(s.obs),
                cur_player_id=jnp.zeros(len(s), jnp.int32),
                search_value=jnp.zeros(len(s)),
            )
        )
        actions = engine_set.SYMMETRY_ACTIONS[index]
        np.testing.assert_array_equal(
            image.observation_nn.reshape(len(s), 64, 2),
            s.obs.reshape(len(s), 64, 2)[:, actions[:64]],
        )
        np.testing.assert_array_equal(image.policy_mask, s.legal[:, actions])
        np.testing.assert_array_equal(image.policy_weights, s.scores[:, actions])
    assert engine_set.SYMMETRIES[0] == (0, False)
    assert len({tuple(a) for a in engine_set.SYMMETRY_ACTIONS}) == 8


def test_a_position_keeps_its_symmetry_wherever_it_is():
    s = real_set()
    indices = engine_set.symmetry_indices(s.obs)
    order = np.random.default_rng(1).permutation(len(s))
    keep = np.random.default_rng(2).random(len(s)) < 0.3

    np.testing.assert_array_equal(
        engine_set.symmetry_indices(s.obs[order]), indices[order]
    )
    np.testing.assert_array_equal(
        engine_set.symmetry_indices(s.obs[keep]), indices[keep]
    )
    np.testing.assert_array_equal(
        s.subset(keep).symmetrized().obs, s.symmetrized().obs[keep]
    )
    filtered = s.scored_positions(filtered=True)
    in_phase = s.scored_positions(symmetrize=False, filtered=True)
    np.testing.assert_array_equal(
        engine_set.symmetry_indices(in_phase.observations),
        indices[np.isin(s.empties, range(21, 53))],
    )
    np.testing.assert_array_equal(
        filtered.observations,
        s.symmetrized().obs[(s.empties >= 21) & (s.empties <= 52)],
    )
    # a hash of the discs, the same on every machine: the start position's is pinned
    start = label_positions.game_positions([19])[0][0][None]
    assert engine_set.symmetry_indices(start).tolist() == [START_SYMMETRY]


# the standard start position's symmetry (blake2b of its packed discs)
START_SYMMETRY = 2


def test_symmetries_come_about_equally_often():
    rng = np.random.default_rng(0)
    obs = np.stack([board_obs(int(n), rng) for n in rng.integers(8, 60, 8000)])

    counts = np.bincount(engine_set.symmetry_indices(obs), minlength=8)

    # 1000 each, give or take about 30
    assert counts.min() > 880 and counts.max() < 1120


def test_scoring_leaves_the_set_as_stored(tmp_path):
    s = real_set(games=2)
    stored = {k: v.copy() for k, v in s.__dict__.items() if isinstance(v, np.ndarray)}

    s.scored_positions()
    unchanged = s.scored_positions(symmetrize=False)
    s.save(tmp_path / "set.npz")
    EngineSet.load(tmp_path / "set.npz").save(tmp_path / "again.npz")

    for k, v in stored.items():
        np.testing.assert_array_equal(getattr(s, k), v)
    np.testing.assert_array_equal(unchanged.observations, s.obs)
    np.testing.assert_array_equal(unchanged.legal, s.legal)
    with np.load(tmp_path / "set.npz") as a, np.load(tmp_path / "again.npz") as b:
        assert set(a.files) == set(b.files)
        for k in a.files:
            np.testing.assert_array_equal(a[k], b[k])


@pytest.mark.parametrize(
    "change, error",
    [
        ({"source_names": ["a b", "c"]}, "letters, digits"),
        ({"scores": np.zeros((4, 65), np.int16)}, "every legal action needs a score"),
        ({"source_descriptions": ["a"]}, "every source needs its description"),
    ],
)
def test_a_set_refuses_bad_names_and_missing_scores(change, error):
    s = tiny_set(np.random.default_rng(0))
    with pytest.raises(ValueError, match=error):
        EngineSet(**{**s.__dict__, **change})


def test_only_positions_past_the_opening_with_a_choice_are_selectable_once():
    rng = np.random.default_rng(0)
    opening = board_obs(12, rng)  # 52 empty: an XOT opening's
    midgame = board_obs(30, rng)
    other = board_obs(40, rng)
    obs = np.stack([opening, midgame, midgame, other, other])
    legal = np.stack(
        [
            legal_mask([1, 2]),
            legal_mask([1, 2]),
            legal_mask([1, 2]),
            legal_mask([3, 64]),
            legal_mask([3, 4]),
        ]
    )

    # the repeat of the midgame position isn't selectable, nor is a single move (and a pass);
    # the second `other`, with two moves, is a different position only in its moves, so it's
    # a repeat too
    np.testing.assert_array_equal(
        selectable(obs, legal), [False, True, False, False, False]
    )


def random_game(rng: random.Random, plies: int = 60) -> list[int]:
    """A game of random legal moves from the standard start, as the evals store keeps one."""
    board, moves = Board(), []
    while len(moves) < plies and board.legal():
        move = rng.choice(board.legal())
        moves.append(move)
        board.play(move)
    return moves


def test_game_positions_put_the_player_to_move_first():
    # the standard start, black (d5, e4) to move, then white's turn after d3
    positions = label_positions.game_positions([19, 18])

    obs, legal = positions[0]
    assert obs[4, 3, 0] and obs[3, 4, 0] and obs[3, 3, 1] and obs[4, 4, 1]
    np.testing.assert_array_equal(np.nonzero(legal)[0], [19, 26, 37, 44])
    # white to move: its discs (now just e5) first
    obs, legal = positions[1]
    assert obs[4, 4, 0] and obs.sum() == 5 and obs[:, :, 0].sum() == 1
    assert legal[18]


def test_sample_spreads_over_bands_and_caps_each_game():
    rng = random.Random(0)
    games = [(gid, random_game(rng)) for gid in range(60)]
    taken: set[bytes] = set()

    obs, legal, game = label_positions.sample(
        games, 100, random.Random(1), taken, per_game=3
    )

    empties = 64 - obs.sum(axis=(1, 2, 3))
    assert len(obs) == 100 and (empties >= 21).all() and (empties <= 51).all()
    assert max(np.unique(game, return_counts=True)[1]) <= 3
    assert len({o.tobytes() for o in obs}) == 100 and len(taken) == 100
    assert (legal[:, :64].sum(axis=1) >= 2).all()
    # about the default shares of 21-27, 28-35, 36-43, 44-51 empties
    counts = [
        ((empties >= lo) & (empties <= hi)).sum() for lo, hi in label_positions.BANDS
    ]
    assert counts == [20, 35, 30, 15]
    # none twice across sources, and too few games is an error
    again, _, _ = label_positions.sample(games, 20, random.Random(2), taken, per_game=3)
    assert not {o.tobytes() for o in again} & {o.tobytes() for o in obs}
    with pytest.raises(ValueError, match="not 400"):
        label_positions.sample(games[:10], 400, random.Random(3), set(), per_game=3)


def write_store(
    path: Path, games: dict[tuple[str, str], list[list[int]]], start: str
) -> None:
    """An evals store with just what `source_games` reads: players and their games, each from
    `start`."""
    db = sqlite3.connect(path)
    db.execute("CREATE TABLE players (id TEXT, label TEXT, kind TEXT, config TEXT)")
    db.execute(
        "CREATE TABLE games (id INTEGER, black_id TEXT, white_id TEXT, start TEXT, moves TEXT)"
    )
    clock = {"budget": {"clock": {"ext": None, "inc": 0.0, "ini": 30.0}}}
    players = [
        ("n1", "ray11x64-r1 30s", "net", {}),
        ("n2", "ray9x64n-r2", "net", {}),
        ("e1", "edax 30s", "engine", clock),
        ("e2", "egaroucid 30s", "engine", clock),
        ("e3", "edax level 4", "engine", {"budget": {"level": 4}}),
    ]
    for pid, label, kind, config in players:
        db.execute(
            "INSERT INTO players VALUES (?, ?, ?, ?)",
            (pid, label, kind, json.dumps(config)),
        )
    gid = 0
    for (black, white), lists in games.items():
        for moves in lists:
            gid += 1
            db.execute(
                "INSERT INTO games VALUES (?, ?, ?, ?, ?)",
                (gid, black, white, start, json.dumps(moves)),
            )
    db.commit()
    db.close()


def test_sources_take_their_kind_of_games_from_the_store(tmp_path):
    from xot import held_out_openings, set_openings

    allowed = f"xot:{set_openings()[0]}"
    write_store(
        tmp_path / "evals.db",
        {
            ("n1", "e1"): [[19]],
            ("e2", "n1"): [[19, 18]],
            ("n1", "e3"): [[37]],  # an engine at a level, not on the clock
            ("e1", "e2"): [[26]],
            ("n2", "n1"): [[44]],
        },
        start=allowed,
    )
    # a game from an opening evaluation matches draw: never a set's
    db = sqlite3.connect(tmp_path / "evals.db")
    db.execute(
        "INSERT INTO games VALUES (?, ?, ?, ?, ?)",
        (6, "n1", "e1", f"xot:{held_out_openings()[0]}", "[19]"),
    )
    db.commit()
    db.close()
    sources = [
        label_positions.parse_source("vs=5:net-engine:ray11x64"),
        label_positions.parse_source("engines=5:engine-engine"),
        label_positions.parse_source("h2h=5:net-net:ray11x64/ray9x64n"),
    ]

    games = label_positions.source_games(tmp_path / "evals.db", sources, clock=30.0)

    assert games == {
        "vs": [(1, [19]), (2, [19, 18])],
        "engines": [(4, [26])],
        "h2h": [(5, [44])],
    }
    assert "30 s" in sources[0].description(30.0)
    with pytest.raises(argparse.ArgumentTypeError):
        label_positions.parse_source("vs=5:self-play")


class FakeAnalyst:
    """Scores each legal move by its square, exact from 26 empty squares down; counts the
    positions it saw and whether it was closed."""

    made: ClassVar[list["FakeAnalyst"]] = []

    def __init__(self) -> None:
        self.seen = 0
        self.closed = False
        FakeAnalyst.made.append(self)

    def analyse(self, me: int, opp: int) -> MoveScores:
        board = Board.at(me, opp, "b")
        self.seen += 1
        empties = 64 - (me | opp).bit_count()
        return MoveScores(
            {m: m - 30 for m in board.legal()}, min(empties, 26), empties <= 26
        )

    def close(self) -> None:
        self.closed = True


def test_labels_score_every_legal_move_with_several_analysts():
    rng = random.Random(0)
    games = [(gid, random_game(rng)) for gid in range(30)]
    obs, legal, _ = label_positions.sample(
        games, 40, random.Random(1), set(), per_game=3
    )
    FakeAnalyst.made = []

    scores, depth, exact = label_positions.label(obs, workers=3, analyst=FakeAnalyst)

    assert len(FakeAnalyst.made) == 3 and all(a.closed for a in FakeAnalyst.made)
    assert sum(a.seen for a in FakeAnalyst.made) == 40
    np.testing.assert_array_equal(scores != ILLEGAL, legal)
    np.testing.assert_array_equal(scores[legal], (np.nonzero(legal)[1] - 30))
    empties = 64 - obs.sum(axis=(1, 2, 3))
    np.testing.assert_array_equal(exact, empties <= 26)
    np.testing.assert_array_equal(depth, np.minimum(empties, 26))


def test_assemble_needs_every_position_labelled_once(tmp_path):
    rng = random.Random(0)
    games = [(gid, random_game(rng)) for gid in range(20)]
    obs, legal, game = label_positions.sample(
        games, 10, random.Random(1), set(), per_game=3
    )
    path = tmp_path / "positions.npz"
    label_positions.save_positions(
        path, obs, legal, game, np.zeros(10, np.int8), ["random"], ["random games"]
    )
    positions = label_positions.load_positions(path)
    scores, depth, exact = label_positions.label(obs, workers=1, analyst=FakeAnalyst)
    for name, index in (
        ("labels-0.npz", np.arange(0, 6)),
        ("labels-1.npz", np.arange(6, 10)),
    ):
        np.savez(
            tmp_path / name,
            index=index,
            scores=scores[index],
            depth=depth[index],
            exact=exact[index],
        )

    built = label_positions.assemble(
        positions, [tmp_path / "labels-0.npz", tmp_path / "labels-1.npz"], 26
    )

    np.testing.assert_array_equal(built.obs, obs)
    np.testing.assert_array_equal(built.scores, scores)
    np.testing.assert_array_equal(built.game, game)
    assert built.labeller_names == ["neural-reversi level 26"] and len(built) == 10
    with pytest.raises(ValueError, match="no labels"):
        label_positions.assemble(positions, [tmp_path / "labels-0.npz"], 26)
    some = label_positions.assemble(
        positions, [tmp_path / "labels-0.npz"], 26, partial=True
    )
    np.testing.assert_array_equal(some.obs, obs[:6])
    with pytest.raises(ValueError, match="already labelled"):
        label_positions.assemble(positions, [tmp_path / "labels-0.npz"] * 2, 26)


def test_training_skips_a_missing_default_set_but_not_a_missing_given_one(
    tmp_path, monkeypatch
):
    import train

    parser = argparse.ArgumentParser()
    monkeypatch.setattr(train, "DEFAULT_ENGINE_SET", tmp_path / "none.npz")
    args = argparse.Namespace(engine_set=None, validate_every=1)
    with pytest.warns(UserWarning, match="no engine-labelled set"):
        assert train.load_engine_set(parser, args) is None

    with pytest.raises(SystemExit):
        train.load_engine_set(
            parser,
            argparse.Namespace(engine_set=str(tmp_path / "x.npz"), validate_every=1),
        )

    tiny_set(np.random.default_rng(0)).save(tmp_path / "given.npz")
    given = train.load_engine_set(
        parser,
        argparse.Namespace(engine_set=str(tmp_path / "given.npz"), validate_every=1),
    )
    assert given is not None and len(given) == 4
    off = argparse.Namespace(engine_set=str(tmp_path / "x.npz"), validate_every=0)
    assert train.load_engine_set(parser, off) is None
    assert engine_set.DEFAULT_PATH.name.endswith(".npz")
