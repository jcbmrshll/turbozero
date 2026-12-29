"""evaluate.py's players, matches, games and store, with fake players and engine builds."""

import json
import sys
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "examples" / "othello"))

import eval_games
import evaluate
from engines import Board
from eval_games import (
    EngineSide,
    MatchSpec,
    NetworkSide,
    numbers_of,
    play_batched,
    play_games,
    replay,
)
from eval_players import PlayerSpec, resolve
from game import PASS
from xot import XOT_PATH, load_xot

from core.evals import hardware
from core.evals.store import GameRecord, Store, player_id


class FakeEngine:
    """Plays its first or last legal move on its own board, which refuses a move told as the
    wrong color's."""

    def __init__(self, pick: int = 0):
        self.pick = pick
        self.board = Board()
        self.asked = 0

    def play(self, color, move):
        if move != PASS:
            assert color == self.board.color
            self.board.play(move)

    def genmove(self, color):
        assert color == self.board.color
        self.asked += 1
        move = self.board.legal()[self.pick]
        self.board.play(move)
        return move

    def discs(self):
        return self.board.discs[0].bit_count(), self.board.discs[1].bit_count()

    def close(self):
        pass


class FakeSearch:
    """A search whose tree is a count of the moves it saw, plus its network's parameter for each
    move it searched; it plays the first legal move."""

    def init(self, states):
        return jnp.zeros((len(states.current_player), PASS + 1))

    def evaluate(self, keys, trees, states, params):
        action = jnp.argmax(states.legal_action_mask, axis=1)
        return SimpleNamespace(eval_state=trees + params, action=action)

    def advance(self, trees, actions):
        return trees + jax.nn.one_hot(actions, PASS + 1)


@pytest.fixture
def engine_dir(tmp_path):
    """A fake Edax build: its runtime files, which are all its digest is of."""
    root = tmp_path / "edax"
    (root / "bin").mkdir(parents=True)
    (root / "data").mkdir()
    (root / "bin" / "lEdax-x64").write_bytes(b"binary")
    (root / "data" / "eval.dat").write_bytes(b"weights")
    return root


def fake(label: str, budget: dict, kind: str = "engine", **config) -> PlayerSpec:
    return PlayerSpec(
        {"kind": kind, "budget": budget, "name": label, **config}, {}, label, ()
    )


NET = fake("net", {"visits": 10}, kind="net", search={"dtype": "x"})
ENGINE = fake("engine", {"level": 1}, threads=1)


def record(match: str, number: int, **changes) -> GameRecord:
    from dataclasses import replace

    game = GameRecord(
        match=match,
        number=number,
        black="p-a" if number % 2 == 0 else "p-b",
        white="p-b" if number % 2 == 0 else "p-a",
        start="xot:1",
        moves=[37, 43],
        opening_moves=1,
        move_seconds=[0.5],
        ending="end",
        margin=10,
        result=10,
        black_seconds=0.5,
        white_seconds=0.0,
        host={"cpu": "fake"},
    )
    return replace(game, **changes)


# --- players ---------------------------------------------------------------------------------


def test_an_engine_is_the_same_player_with_its_defaults_said_or_not(engine_dir):
    plain = resolve(f"edax:level=8,dir={engine_dir}")
    said = resolve(f"edax:level=8,threads=1,dir={engine_dir}")
    assert plain.id == said.id
    assert plain.config["threads"] == 1 and plain.label == "edax L8 t1"


def test_any_change_to_how_a_player_plays_is_a_new_player(engine_dir):
    base = resolve(f"edax:level=8,dir={engine_dir}")
    others = [
        resolve(f"edax:level=9,dir={engine_dir}"),
        resolve(f"edax:level=8,threads=4,dir={engine_dir}"),
        resolve(f"edax:level=8,args=-h 22,dir={engine_dir}"),
    ]
    assert len({base.id, *(o.id for o in others)}) == 4
    # a rebuild that changes a file
    (engine_dir / "data" / "eval.dat").write_bytes(b"other weights")
    assert resolve(f"edax:level=8,dir={engine_dir}").id != base.id


def test_where_an_engine_is_built_is_not_who_it_is(engine_dir, tmp_path):
    copy = tmp_path / "copy"
    import shutil

    shutil.copytree(engine_dir, copy)
    assert (
        resolve(f"edax:level=8,dir={engine_dir}").id
        == resolve(f"edax:level=8,dir={copy}").id
    )


def test_a_player_needs_its_budget(engine_dir, tmp_path):
    with pytest.raises(ValueError, match="level=N"):
        resolve(f"edax:dir={engine_dir}")
    checkpoint = tmp_path / "1.eqx"
    checkpoint.write_bytes(b"params")
    with pytest.raises(ValueError, match="visits=N"):
        resolve(f"net:checkpoint={checkpoint},spec=s,device=gpu-batched")


def test_unknown_options_are_refused(engine_dir, tmp_path):
    with pytest.raises(ValueError, match="unknown options"):
        resolve(f"edax:level=8,depth=3,dir={engine_dir}")
    checkpoint = tmp_path / "1.eqx"
    checkpoint.write_bytes(b"params")
    with pytest.raises(ValueError, match="unknown options"):
        resolve(
            f"net:checkpoint={checkpoint},spec=resnet:2x8,device=gpu-batched,visits=10,"
            "sims=3",
        )


def test_a_network_is_its_checkpoint_by_content_and_its_search(tmp_path):
    one, two = tmp_path / "a" / "1.eqx", tmp_path / "b" / "1.eqx"
    for path in (one, two):
        path.parent.mkdir()
        path.write_bytes(b"params")
    spec = "spec=resnet:2x8,device=gpu-batched,visits=100"
    a = resolve(f"net:checkpoint={one},{spec}")
    b = resolve(f"net:checkpoint={two},{spec}")
    assert a.id == b.id
    assert resolve(f"net:checkpoint={one},{spec},tree_factor=4").id == a.id
    assert resolve(f"net:checkpoint={one},{spec},tree_factor=8").id != a.id
    two.write_bytes(b"other params")
    assert resolve(f"net:checkpoint={two},{spec}").id != a.id


def test_a_network_plays_only_batched_on_the_gpu(tmp_path):
    checkpoint = tmp_path / "1.eqx"
    checkpoint.write_bytes(b"params")
    for device in ("", ",device=cpu"):
        with pytest.raises(ValueError, match="one of gpu-batched"):
            resolve(f"net:checkpoint={checkpoint},spec=s,visits=100{device}")


def test_a_batched_networks_prior_temperature_makes_it_another_player(tmp_path):
    checkpoint = tmp_path / "1.eqx"
    checkpoint.write_bytes(b"params")
    base = f"net:checkpoint={checkpoint},spec=s,device=gpu-batched,visits=100"
    flat = resolve(f"{base},prior_temperature=1.6")
    assert resolve(base).config["search"]["prior_temperature"] == 2
    assert flat.config["search"]["prior_temperature"] == 1.6
    assert flat.id != resolve(base).id
    assert flat.label.endswith(" T1.6") and " T" not in resolve(base).label


def test_a_batched_networks_c_init_is_recorded_only_when_set(tmp_path):
    checkpoint = tmp_path / "1.eqx"
    checkpoint.write_bytes(b"params")
    base = f"net:checkpoint={checkpoint},spec=s,device=gpu-batched,visits=100"
    plain = resolve(base)
    explore = resolve(f"{base},c_init=1.14")
    # players from before c_init was an option keep their ids
    assert "c_init" not in plain.config["search"] and " c" not in plain.label
    assert explore.config["search"]["c_init"] == 1.14
    assert explore.id != plain.id and explore.label.endswith(" c1.14")


def test_a_league_network_is_found_by_name(tmp_path):
    import sqlite3

    store = tmp_path / "league.db"
    checkpoint = tmp_path / "abc.eqx"
    checkpoint.write_bytes(b"params")
    db = sqlite3.connect(store)
    db.execute("CREATE TABLE networks (name TEXT, path TEXT, net TEXT, sha256 TEXT)")
    db.execute(
        "INSERT INTO networks VALUES (?, ?, ?, ?)",
        ("4x64-x", str(checkpoint), "resnet:4x64", "abc"),
    )
    db.commit()
    db.close()
    player = resolve("net:net=4x64-x,device=gpu-batched,visits=10", store=store)
    assert player.config["network"] == {"sha256": "abc", "net": "resnet:4x64"}
    assert player.runtime["network"]["name"] == "4x64-x"
    with pytest.raises(ValueError, match="no network"):
        resolve("net:net=nope,device=gpu-batched,visits=10", store=store)


def test_a_table_is_a_player_as_its_string_is(engine_dir):
    table = {"kind": "edax", "level": 8, "dir": str(engine_dir)}
    assert resolve(table).id == resolve(f"edax:level=8,dir={engine_dir}").id


# --- matches ---------------------------------------------------------------------------------


def test_a_cloud_host_gets_the_solver_only_for_games_stopped_at_a_depth():
    a = PlayerSpec(NET.config, {}, "a", ("nets/a.eqx",))
    b = PlayerSpec(ENGINE.config, {}, "b", ("engines/b/bin",))
    assert evaluate.job_files(MatchSpec(a, b, openings=1)) == [
        "engines/b/bin",
        "nets/a.eqx",
    ]
    files = evaluate.job_files(MatchSpec(a, b, openings=1, solve_at=28))
    assert set(files) == {"nets/a.eqx", "engines/b/bin", *evaluate.referee_files()}
    assert any(f.endswith("target/release/cli") for f in evaluate.referee_files())


def test_a_matchs_id_is_its_setup_and_where_its_played():
    a, b = NET, ENGINE
    spec = MatchSpec(a, b, openings=4)
    assert spec.id("local") == MatchSpec(a, b, openings=4).id("local")
    assert spec.id("local") != spec.id("modal:L40S:8c")
    assert spec.id("local") != MatchSpec(a, b, openings=4, tag="again").id("local")
    assert spec.id("local") != MatchSpec(a, b, openings=4, solve_at=24).id("local")
    assert MatchSpec.from_dict(json.loads(json.dumps(spec.to_dict()))) == spec


def test_a_match_has_a_network_and_an_engine_plays_a_game_a_thread():
    with pytest.raises(ValueError, match="needs a network"):
        MatchSpec(ENGINE, ENGINE, openings=1)
    with pytest.raises(ValueError, match="a thread"):
        MatchSpec(NET, fake("e", {"level": 1}, threads=8), openings=1)
    with pytest.raises(ValueError, match="unknown starts"):
        MatchSpec(NET, ENGINE, openings=1, starts="random:14")


def test_jobs_share_a_matchs_starts_each_with_both_colors():
    shares = [numbers_of(5, (k, 3)) for k in range(3)]
    assert sorted(n for share in shares for n in share) == list(range(10))
    assert shares[1] == [2, 3, 8, 9]


def test_the_same_seed_draws_the_same_openings():
    a, b = NET, ENGINE
    first = MatchSpec(a, b, openings=3, seed=7).choose_openings()
    assert first == MatchSpec(a, b, openings=3, seed=7).choose_openings()
    assert first != MatchSpec(a, b, openings=3, seed=8).choose_openings()
    assert all(len(o.moves) == 8 for o in first)


def test_matches_leave_out_the_openings_engine_sets_use_unless_asked():
    from xot import set_openings

    a, b = NET, ENGINE
    used = {int(i) for i in set_openings()}
    held_out = MatchSpec(a, b, openings=400, seed=1).choose_openings()
    assert not {o.index for o in held_out} & used
    # the old draw, every XOT opening, is still there for matches started before
    old = MatchSpec(a, b, openings=400, seed=1, starts="xot").choose_openings()
    assert {o.index for o in old} <= used  # seed 1's 400 were played for the set


def test_balanced_starts_are_held_out_openings_valued_nearest_even(tmp_path):
    from xot import BALANCED_DISCS, balanced_openings, held_out_openings, opening_values

    values = tmp_path / "values.txt"
    values.write_text("# index value\n3 0\n5 -2\n8 1\n13 -1\n")
    assert list(balanced_openings(0, values)) == [3]
    assert list(balanced_openings(1, values)) == [3, 8, 13]
    index, value = opening_values()
    assert set(index) == set(held_out_openings())
    a, b = NET, ENGINE
    picked = MatchSpec(a, b, openings=50, starts="xot-balanced").choose_openings()
    by_index = dict(zip(index, value))
    assert all(abs(by_index[o.index]) <= BALANCED_DISCS for o in picked)


# --- games -----------------------------------------------------------------------------------


def engine_side(pick=0):
    """Starts an engine's side, of fakes that play their first legal move or, at -1, their last."""
    return lambda states, _key, color: EngineSide(
        lambda: FakeEngine(pick),  # pyright: ignore[reportArgumentType]
        len(states.current_player),
        color,
    )


def network_side(params, sides):
    """Starts a network's side, kept in `sides` with its trees as they were at the end."""

    class Kept(NetworkSide):
        def close(self, results):
            pass

    def make(states, key, color):
        sides[color] = Kept(FakeSearch(), params, key, states)  # pyright: ignore[reportArgumentType]
        return sides[color]

    return make


def picks_of(moves, opening_moves):
    """How each color picked its moves after the opening: which of its legal ones, 0 the first
    and -1 the last."""
    board = Board()
    picks: dict[str, set[int]] = {"b": set(), "w": set()}
    for ply, move in enumerate(moves):
        legal = board.legal()
        if ply >= opening_moves and len(legal) > 1:
            picks[board.color].add({0: 0, len(legal) - 1: -1}[legal.index(move)])
        board.play(move)
    return picks


def test_a_network_and_an_engine_play_whole_games_passes_among_them():
    rows = load_xot(XOT_PATH)[:16]
    # the engines' boards refuse a move out of turn, and disagree on a wrong result
    for black, white in (
        (network_side(0.0, {}), engine_side(-1)),
        (engine_side(-1), network_side(0.0, {})),
    ):
        moves, clocks = play_games(black, white, rows, jax.random.PRNGKey(0))
        assert [m[: rows.shape[1]] for m in moves] == rows.tolist()
        assert any(PASS in m for m in moves)
        assert sum(count for _, count in clocks.values()) == sum(
            len(m) - rows.shape[1] for m in moves
        )


def test_each_network_has_its_own_tree_of_all_the_games_moves():
    sides: dict[str, Any] = {}
    rows = load_xot(XOT_PATH)[:2]
    moves, _ = play_games(
        network_side(0.25, sides), network_side(100.0, sides), rows,
        jax.random.PRNGKey(0),
    )  # fmt: skip
    for color, params in (("b", 0.25), ("w", 100.0)):
        for game, tree in zip(moves, np.asarray(sides[color].trees)):
            mine = len(range(rows.shape[1] + (color == "w"), len(game), 2))
            seen = np.bincount(game, minlength=PASS + 1)
            np.testing.assert_allclose(tree - params * mine, seen, atol=1e-3)


def test_an_engine_that_disagrees_on_the_result_ends_the_match():
    states = SimpleNamespace(current_player=np.zeros(1))
    side = engine_side()(states, None, "b")
    side.processes[0].play("b", 37)
    with pytest.raises(RuntimeError, match="disagrees"):
        side.close(np.array([-1]))
    side = engine_side()(states, None, "b")
    side.processes[0].play("b", 37)
    side.close(np.array([1]))


def test_an_engine_with_no_move_passes_without_being_asked():
    mask = np.zeros((2, PASS + 1), dtype=bool)
    mask[0, PASS] = mask[1, 19] = True
    states: Any = SimpleNamespace(current_player=np.zeros(2), legal_action_mask=mask)
    side = engine_side()(states, None, "b")
    assert side.move(states, np.array([True, True])).tolist() == [PASS, 19]
    processes: Any = side.processes
    assert [p.asked for p in processes] == [0, 1]
    side.close(None)


def test_a_match_plays_its_numbers_each_start_both_ways(monkeypatch):
    monkeypatch.setattr(
        eval_games, "side_makers", lambda players: [engine_side(0), engine_side(-1)]
    )
    spec = MatchSpec(NET, ENGINE, openings=3, seed=1, solve_at=10)
    solved = []

    def solve(me, opp):
        solved.append(64 - (me | opp).bit_count())
        return 6

    records: list[GameRecord] = []
    runs = []
    play_batched(
        spec, "m-x", [0, 1, 5], records.append, lambda info, host: runs.append(info),
        games_at_once=2, solve=solve,
    )  # fmt: skip
    assert [r.number for r in records] == [0, 1, 5]
    assert [r.black for r in records] == [NET.id, ENGINE.id, ENGINE.id]
    assert [run["batch_starts"] for run in runs] == [2]
    openings = spec.choose_openings()
    for r in records:
        opening = openings[r.number // 2]
        assert r.start == f"xot:{opening.index}"
        assert r.moves[: r.opening_moves] == list(opening.moves)
        # a plays its first legal move, b its last
        assert picks_of(r.moves, r.opening_moves) == (
            {"b": {0}, "w": {-1}} if r.number % 2 == 0 else {"b": {-1}, "w": {0}}
        )
        assert r.ending == "solved" and abs(r.margin) == 6
        assert r.host["cpu"] == hardware.describe()["cpu"]
    assert solved == [r.solved_at for r in records]


def test_a_game_stops_at_its_solve_depth_for_the_solvers_result():
    board, moves = Board(), []
    while legal := board.legal():
        moves.append(legal[0])
        board.play(legal[0])
    game = replay(moves, 0, 40, lambda me, opp: 6)
    # 24 discs on the board after 20 moves from the standard start; the mover's +6 is black's
    # when black is to move
    assert game.solved_at == 40 and game.moves == moves[:20]
    board = Board()
    for move in game.moves:
        board.play(move)
    assert game.margin == game.result == (6 if board.black_to_move else -6)
    # a game already past that depth at the end of its opening is solved there
    assert len(replay(moves, 25, 40, lambda me, opp: 6).moves) == 25


# --- the store -------------------------------------------------------------------------------


def test_the_store_keeps_a_player_once_by_its_config(tmp_path):
    store = Store(tmp_path / "e.db")
    config = {"kind": "engine", "engine": "edax", "budget": {"level": 8}}
    assert store.add_player(config, "x") == store.add_player(dict(config), "y")
    assert store.add_player(config, "x") == player_id(config)
    assert [p.label for p in store.players()] == ["x"]


def test_a_game_is_kept_once_however_often_its_recorded(tmp_path):
    store = Store(tmp_path / "e.db")
    for p in ("p-a", "p-b"):
        store.add_player({"kind": "engine", "id": p}, p)
    store.db.execute("UPDATE players SET id = label")
    store.db.commit()
    store.start_match("m-1", "p-a", "p-b", {}, "local", "abc", 4)
    assert store.record_games([record("m-1", 0), record("m-1", 1)]) == 2
    assert (
        store.import_records(
            [record("m-1", 1).to_json(), "", record("m-1", 2).to_json()]
        )
        == 1
    )
    assert store.numbers("m-1") == {0, 1, 2}
    back = store.games("m-1")[0]
    assert back == record("m-1", 0, finished=back.finished, load=None)
    # a host is kept once
    assert store.db.execute("SELECT COUNT(*) FROM hosts").fetchone()[0] == 1
    # a match started again is left as it was
    store.start_match("m-1", "p-a", "p-b", {"other": 1}, "modal", "def", 9)
    match = store.match("m-1")
    assert match is not None and (match.planned, match.played) == (4, 3)


def test_a_hosts_description_is_the_same_each_time():
    assert hardware.describe() == hardware.describe()
    assert {"cpu", "isa", "affinity", "physical_cores", "placement"} <= set(
        hardware.describe()
    )


GVISOR_CPUINFO = """processor\t: 0
vendor_id\t: GenuineIntel
cpu family\t: 6
model\t\t: 173
model name\t: unknown
flags\t\t: fpu avx2 avx512f avx512_vnni

processor\t: 1
vendor_id\t: GenuineIntel
cpu family\t: 6
model\t\t: 173
model name\t: unknown
"""


def test_a_cpu_whose_name_is_hidden_is_named_by_its_vendor_family_and_model():
    assert hardware.cpu_id(GVISOR_CPUINFO) == "GenuineIntel-6-173"
    model, flags = hardware._cpuinfo(GVISOR_CPUINFO)
    assert model == "GenuineIntel-6-173"
    assert {"avx512f", "avx512_vnni"} <= flags
    named = GVISOR_CPUINFO.replace("unknown", "AMD EPYC 9B45")
    assert hardware._cpuinfo(named)[0] == "AMD EPYC 9B45"
    assert hardware.cpu_id("Features\t: neon\n") is None


def test_a_cpu_fits_avx512_vnni_by_its_flags_or_a_model_by_its_id():
    assert hardware.fits("GenuineIntel-6-173", GVISOR_CPUINFO)
    assert not hardware.fits("AuthenticAMD-25-17", GVISOR_CPUINFO)
    assert not hardware.fits(hardware.AVX512_VNNI, GVISOR_CPUINFO)
    v4 = " ".join(sorted(hardware.AVX512_VNNI_FLAGS))
    full = GVISOR_CPUINFO.replace("fpu avx2 avx512f avx512_vnni", f"fpu avx2 {v4}")
    assert hardware.fits(hardware.AVX512_VNNI, full)


def test_a_modal_match_is_placed_on_its_cpu_model():
    args = evaluate.build_parser().parse_args(["run", "--on", "modal"])
    assert evaluate.placement_of(args) == "modal:CPU:8c:avx512-vnni"
    args = evaluate.build_parser().parse_args(
        ["run", "--on", "modal", "--modal-cpu-model", "GenuineIntel-6-173"]
    )
    assert evaluate.placement_of(args) == "modal:CPU:8c:GenuineIntel-6-173"
    args = evaluate.build_parser().parse_args(
        ["run", "--on", "modal", "--modal-cpu-model", "any"]
    )
    assert evaluate.placement_of(args) == "modal:CPU:8c"


def test_a_modal_match_has_a_host_every_ten_games_left_unless_told():
    parse = evaluate.build_parser().parse_args
    assert evaluate.cloud_hosts(parse(["run", "--on", "modal"]), 300) == 30
    assert evaluate.cloud_hosts(parse(["run", "--on", "modal"]), 41) == 5
    assert (
        evaluate.cloud_hosts(parse(["run", "--on", "modal", "--jobs", "75"]), 300) == 75
    )


# --- the CLI ---------------------------------------------------------------------------------


def test_a_summary_scores_player_a_whichever_color(tmp_path):
    store = Store(tmp_path / "e.db")
    for p in ("p-a", "p-b"):
        store.add_player({"kind": "engine", "id": p}, p)
    store.db.execute("UPDATE players SET id = label")
    store.db.commit()
    store.start_match("m-1", "p-a", "p-b", {}, "local", "abc", 4)
    # a wins as black by 10, loses as white by 4 (black's +4), draws, and wins on b's timeout
    store.record_games(
        [
            record("m-1", 0, margin=10, result=10),
            record("m-1", 1, margin=4, result=4),
            record("m-1", 2, margin=0, result=0),
            record("m-1", 3, margin=6, result=-1, flagged="b"),
        ]
    )
    summary = evaluate.summary(store, "m-1")
    assert (summary["wins"], summary["draws"], summary["losses"]) == (2, 1, 1)
    assert summary["board_score"] == 0.375
    assert summary["timeouts"] == {"a": 0, "b": 1}
    assert summary["margins"] == [10, -4, 0, -6]
    assert summary["pairs"]["pairs"] == 2
    assert summary["a"]["seconds_a_game"] == 0.25


@pytest.mark.parametrize(
    "result, a_black, expected",
    [(10, True, 1), (10, False, 0), (0, True, 0.5), (-2, True, 0), (-2, False, 1)],
)
def test_points_are_for_player_a(result, a_black, expected):
    assert evaluate.points(result, a_black) == expected


def test_pairs_are_scored_by_points_and_by_summed_discs():
    # a pair a wins 1-1 on points but by discs; one it wins 2-0; one it loses 0-2; one even
    results = [(10, -2), (4, 6), (-2, -8), (0, 0)]
    blacks, a_black = [], []
    for first, second in results:
        # a is black in a pair's first game, white in its second (results are black's)
        blacks += [first, -second]
        a_black += [True, False]
    pairs = evaluate.pair_summary(blacks, a_black)
    assert (pairs["split"], pairs["won"], pairs["lost"]) == (2, 1, 1)
    assert (pairs["ggs_won"], pairs["ggs_drawn"], pairs["ggs_lost"]) == (2, 1, 1)
    assert pairs["disc_sums"] == [8, 10, -10, 0]
    assert pairs["disc_sum"] == 2
    assert pairs["disc_sum_ci95"][0] < 2 < pairs["disc_sum_ci95"][1]
    assert pairs["decisive_elo"] == 0
    assert pairs["game_elo"] == 0


def test_a_single_pair_has_no_intervals_and_writes_as_strict_json():
    pairs = evaluate.pair_summary([4, 4], [True, False])
    assert pairs["disc_sum_ci95"] is None and pairs["game_elo_ci95"] is None
    assert pairs["decisive_elo"] is None and pairs["decisive_elo_ci95"] is None
    json.dumps(pairs, allow_nan=False)


def test_cloud_jobs_play_shares_of_the_match_and_send_their_games():
    spec = MatchSpec(NET, ENGINE, openings=4)
    jobs = evaluate.cloud_jobs(spec, "m-1", "modal:x", 2, {3})
    assert [j["name"] for j in jobs] == ["m-1-0", "m-1-1"]
    cmd = jobs[1]["cmd"]
    assert (
        cmd[cmd.index("--slice") + 1] == "1/2" and cmd[cmd.index("--skip") + 1] == "3"
    )
    assert jobs[1]["outputs"] == [cmd[cmd.index("--out") + 1]]
    match = json.loads(cmd[cmd.index("--match") + 1])
    assert MatchSpec.from_dict(match["spec"]) == spec


def test_a_hosts_lines_come_into_the_store(tmp_path):
    store = Store(tmp_path / "e.db")
    for p in ("p-a", "p-b"):
        store.add_player({"kind": "engine", "id": p}, p)
    store.db.execute("UPDATE players SET id = label")
    store.db.commit()
    store.start_match("m-1", "p-a", "p-b", {}, "modal", "abc", 4)
    lines = [
        record("m-1", 0).to_json(),
        json.dumps({"match": "m-1", "run": {"seconds": 3}, "host": {"cpu": "x"}}),
        "not json",
        record("m-1", 1).to_json(),
    ]
    assert evaluate.sync_lines(store, lines) == 2
    assert evaluate.sync_lines(store, lines) == 0
    assert store.db.execute("SELECT COUNT(*) FROM match_runs").fetchone()[0] == 2


def test_a_host_plays_its_share_and_picks_up_where_it_stopped(monkeypatch, tmp_path):
    a, b = NET, ENGINE
    spec = MatchSpec(a, b, openings=3)
    played = []

    def play(spec_, match_id, numbers, emit, record_run):
        played.append(list(numbers))
        for n in numbers:
            emit(record(match_id, n))

    monkeypatch.setattr(evaluate, "play", play)
    monkeypatch.setattr(evaluate, "check_devices", lambda: None)
    out = tmp_path / "out.jsonl"
    args = Namespace(
        match=json.dumps({"id": "m-1", "spec": spec.to_dict()}),
        out=str(out),
        skip="1",
        slice="0/1",
    )
    evaluate.host_play(args)
    evaluate.host_play(args)
    assert played == [[0, 2, 3, 4, 5], []]
    assert [json.loads(line)["number"] for line in out.read_text().splitlines()] == [
        0,
        2,
        3,
        4,
        5,
    ]


def test_replay_leaves_a_whole_game_whole():
    moves = [37, 43, 34]
    game = replay(moves, 1, None, None)
    assert game.moves == moves and game.solved_at is None


def test_jax_stays_off_the_gpu_unless_a_player_is_on_it(tmp_path):
    config = tmp_path / "match.toml"
    config.write_text('a = "net:net=x,visits=10"\nb = "edax:level=8"\n')
    assert not evaluate.wants_gpu(["run", "--config", str(config)])
    assert not evaluate.wants_gpu(["run", "--a", "net:net=x,device=cpu,visits=1"])
    assert evaluate.wants_gpu(["run", "--a", "net:net=x,device=gpu-batched,visits=1"])
    config.write_text('[a]\nkind = "net"\ndevice = "gpu-batched"\n')
    assert evaluate.wants_gpu(["run", "--config", str(config)])
    match = tmp_path / "match.json"
    match.write_text(json.dumps({"spec": {"a": {"config": {"device": "gpu-batched"}}}}))
    assert evaluate.wants_gpu(["play", "--match", f"@{match}"])
    assert evaluate.wants_gpu(["play", "--match", match.read_text()])


class FakeSolver:
    def __init__(self, solve_at):
        self.solve_at = solve_at
        self.closed = False

    def __call__(self, me, opp):
        return 0

    def close(self):
        self.closed = True


def test_a_match_scores_its_stopped_games_by_one_solver_closed_after(monkeypatch):
    solvers: list[FakeSolver] = []

    def endgame_solve(solve_at):
        solvers.append(FakeSolver(solve_at))
        return solvers[-1]

    given = []

    def playing(spec, match_id, numbers, emit, record_run, batch_starts, solve):
        given.append(solve)
        raise RuntimeError("a player crashed")

    monkeypatch.setattr(eval_games, "endgame_solve", endgame_solve)
    monkeypatch.setattr(eval_games, "play_batched", playing)
    a, b = NET, ENGINE
    with pytest.raises(RuntimeError, match="crashed"):
        eval_games.play(
            MatchSpec(a, b, openings=2, solve_at=24), "m-x", [0, 1, 2], print
        )
    (solver,) = solvers
    assert given == [solver] and solver.solve_at == 24 and solver.closed
    with pytest.raises(RuntimeError):
        eval_games.play(MatchSpec(a, b, openings=2), "m-x", [0], print)
    assert len(solvers) == 1 and given[-1] is None


def test_every_command_formats_its_help(capsys):
    # argparse %-formats help strings, so a stray % (say from an f-string's :.0%) crashes --help
    parser = evaluate.build_parser()
    (commands,) = [a for a in parser._actions if isinstance(a.choices, dict)]
    assert commands.choices
    for command in [[]] + [[c] for c in commands.choices]:
        with pytest.raises(SystemExit) as raised:
            parser.parse_args([*command, "--help"])
        assert raised.value.code == 0
    assert "--solve-at" in capsys.readouterr().out
