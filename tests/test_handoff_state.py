"""games/othello/handoff_state.py, and a run that starts from what it makes."""

import json
import shutil
import subprocess
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from board import legal_moves
from convert_state import SAMPLE, in_order
from dataset import FULL, Games
from flipsight_eval import reachability
from handoff_state import main, parse_data, read_weights

ROOT = Path(__file__).parents[1]
GAMES = ROOT / "tests/data/000000.games"
DEEP = 67  # positions of it
# The network of games/othello/tests/handoff_run.cu, in the order of its files
VARIANT = {
    "stem.w": (3, 10, 3, 3), "pass.b": (1,), "patterns.edge8.table": (2, 4, 3),
    "stem.a": (3,), "b0.rays.pooled.a": (2,), "stem.b": (3,), "b0.rays.pooled.b": (2,),
    "stem.mean": (3,), "stem.var": (3,), "b0.rays.pooled.mean": (2,), "b0.rays.pooled.var": (2,),
}  # fmt: skip


def shapes_12x128() -> dict[str, tuple[int, ...]]:
    """A network with the 12x128's tensors, in its order, but of 2 blocks and small ones."""
    parts = ("gates", "rays", "rays.pooled", "expand", "project")
    norms = ["stem", *(f"b{b}.{part}" for b in range(2) for part in parts), "final"]
    norms += ["policy", "pool", "value", "features", "patterns", "patterns.grid"]
    statistics = [f"{norm}.{kind}" for norm in norms for kind in ("mean", "var")]
    needed = dict.fromkeys(["b0.rays.w", "b1.rays.w", "b0.gates.w"], 0)
    names = in_order({name: np.zeros(1) for name in needed})[0]
    channels = {norm: 1 + i % 4 for i, norm in enumerate(norms)}
    return {
        name: (channels[name.rpartition(".")[0]],)
        if name.endswith((".a", ".b", ".mean", ".var")) and name.rpartition(".")[0] in channels
        else (2, 3)
        for name in names + statistics
    }  # fmt: skip


def weights_file(path: Path, shapes: dict[str, tuple[int, ...]]) -> dict:
    rng = np.random.default_rng(7)
    tensors = {n: rng.normal(size=shape).astype("<f4") for n, shape in shapes.items()}
    head = "".join(f"{n} {' '.join(map(str, t.shape))}\n" for n, t in tensors.items())
    data = b"".join(t.tobytes() for t in tensors.values())
    path.write_bytes(head.encode() + b"\n" + data)
    return tensors


def games_file(path: Path, games: list[list[tuple[int, int]]]) -> None:
    """Games of these positions, all deep but for the last of each, with the columns that are read."""
    boards = np.array([board for game in games for board in game], "<u8")
    legal = [legal_moves(me, opp) for me, opp in boards.tolist()]
    lasts = np.cumsum([len(game) for game in games]) - 1
    flags = np.full(len(boards), FULL, "u1")
    flags[lasts] = 0
    columns = {
        "flags": flags,
        "game_moves": np.array([len(game) for game in games], "u1"),
        "legal": np.array([sum(1 << m for m in moves) for moves in legal], "<u8"),
        "margin": np.arange(len(boards)).astype("i1") % 5 * 2 - 4,
        "me": boards[:, 0],
        "opp": boards[:, 1],
        "search_value": np.arange(len(boards), dtype="<f4"),
        "visits": np.concatenate([np.arange(1, max(1, len(moves)) + 1, dtype="<u2") for moves in legal]),
    }  # fmt: skip
    head = f"file_games {len(games)}\n\n" + "".join(
        f"{n} {c.dtype.kind}{c.dtype.itemsize} {len(c)} 1\n" for n, c in columns.items()
    )
    data = (head + "\n").encode()
    for column in columns.values():
        data = data.ljust(-(-len(data) // 64) * 64, b"\0") + column.tobytes()
    path.write_bytes(data.ljust(-(-len(data) // 64) * 64, b"\0"))


def read_state(path: Path) -> dict[str, bytes]:
    """As StateFile does; the buffer's pieces are put together."""
    data, at, fields = path.read_bytes(), 0, {}
    while at < len(data):
        label = data[at : at + 64].rstrip(b"\0").decode()
        name, size = label.rsplit(", ", 1)
        at += 64 + int(size.removesuffix(" bytes"))
        fields[name] = fields.get(name, b"") if name == "some of them" else b""
        fields[name] += data[at - int(size.removesuffix(" bytes")) : at]
    return fields


def made(tmp_path: Path, *flags: str | float | Path) -> dict[str, bytes]:
    out = tmp_path / "handoff"
    main(["--out", str(out), *map(str, flags)])
    assert [file.name for file in out.iterdir()] == ["state"]
    return read_state(out / "state")


def buffer(fields: dict[str, bytes]) -> np.ndarray:
    samples = np.frombuffer(fields.get("some of them", b""), SAMPLE)
    assert int.from_bytes(fields["positions"], "little") == len(samples)
    return samples


def boards(samples: np.ndarray) -> list[tuple[int, int]]:
    return list(zip(samples["me"].tolist(), samples["opp"].tolist()))


@pytest.mark.parametrize("network", ["12x128", "variant"])
def test_the_network_and_the_buffer(tmp_path, network):
    shapes = VARIANT if network == "variant" else shapes_12x128()
    tensors = weights_file(tmp_path / "x.weights", shapes)
    flags = ["--weights", tmp_path / "x.weights", "--data", GAMES, "--buffer", DEEP]
    fields = made(tmp_path, *flags, "--holdout-shards", 0, "--seed", 3)

    # each tensor is where the list says, and the list is in the file's order
    places = [
        (name, int(at), tuple(map(int, shape)))
        for name, at, *shape in map(
            str.split, fields["the network's tensors"].decode().splitlines()
        )
    ]
    assert {name: shape for name, _, shape in places} == shapes
    assert [name for name, *_ in places] == [*shapes]
    fields_of = ("average", "average's means", "average's variances")
    kept = np.frombuffer(b"".join(fields[name] for name in fields_of), "<f4")
    assert len(kept) == sum(t.size for t in tensors.values())
    for name, at, shape in places:
        values = kept[at : at + tensors[name].size].reshape(shape)
        assert np.array_equal(values, tensors[name]), name
    assert fields["weights"] == fields["average"]
    for name in ("mean gradients", "mean squares"):
        assert fields[name] == bytes(len(fields["weights"]))
    for name in ("running means", "running variances"):
        assert len(fields[name]) == len(fields["average's means"])
        assert not np.frombuffer(fields[name], "<f4").any()
    assert np.frombuffer(fields["epoch"], "<i4") == 100
    # or AdamW wouldn't make up for the zeros
    assert np.frombuffer(fields["trainer's steps"], "<i8") == 0

    # every deep position once, in another order
    samples, file = buffer(fields), Games(GAMES)
    there = {board: row for row, board in zip(file.deep, boards_of(file, file.deep))}
    assert len(samples) == len(there) == DEEP
    assert sorted(boards(samples)) == sorted(there) and boards(samples) != [*there]
    for sample, board in zip(samples, boards(samples)):
        row = there[board]
        legal = np.unpackbits(sample["legal"], bitorder="little")[:65]
        assert np.flatnonzero(legal).tolist() == sorted(legal_moves(*board))
        assert abs(sample["policy"].sum() - 1) < 1e-6
        assert (sample["policy"][legal == 0] == 0).all()
        visits = file.dense("visits", np.array([row]))[0].astype(float)
        np.testing.assert_allclose(sample["policy"], visits / visits.sum(), rtol=1e-6)
        assert sample["margin"] == file["margin"][row]
        assert sample["result"] == np.sign(file["margin"][row])
        assert sample["search_value"] == file["search_value"][row]


def boards_of(file: Games, rows: np.ndarray) -> list[tuple[int, int]]:
    return list(zip(file["me"][rows].tolist(), file["opp"][rows].tolist()))


def test_what_is_drawn_follows_from_the_seed(tmp_path):
    weights_file(tmp_path / "x.weights", VARIANT)
    flags = ["--weights", tmp_path / "x.weights", "--data", GAMES, "--buffer", 40]
    flags += ["--holdout-shards", 0, "--seed"]
    first, again, other = (
        boards(buffer(made(tmp_path, *flags, seed))) for seed in (1, 1, 2)
    )
    assert first == again and sorted(first) != sorted(other)
    assert len(set(first)) == 40


def test_an_empty_buffer_and_the_settings(tmp_path):
    weights_file(tmp_path / "x.weights", VARIANT)
    flags = ["--weights", tmp_path / "x.weights", "--buffer", 0, "--epoch", 40]
    fields = made(tmp_path, *flags, "--weight-decay", 0.0125, "--average-epochs", 12)
    assert len(buffer(fields)) == 0 and np.frombuffer(fields["epoch"], "<i4") == 40
    settings = dict(map(str.split, fields["the settings"].decode().splitlines()))
    wanted = {"weight_decay": "0.0125", "average_epochs": "12", "epochs": "40"}
    wanted |= {"buffer": "2211840", "learning_rate": "0.00005", "full_visits": "1024"}
    assert settings.items() >= wanted.items()


def test_the_auxiliary_heads(tmp_path):
    """From the file beside the weights, or another, or none."""
    weights_file(tmp_path / "x.weights", VARIANT)
    flags = ["--weights", tmp_path / "x.weights", "--buffer", 0]
    assert not any("auxiliary" in name for name in made(tmp_path, *flags))
    heads = {"aux.soft_policy.w_sq": (1, 5), "aux.soft_policy.b_pass": (1,), "aux.wdl.w": (3, 2)}  # fmt: skip
    kinds = {"weights": "", "mean gradients": ".mean_gradient", "mean squares": ".mean_square"}  # fmt: skip
    shapes = {name + kind: shape for kind in kinds.values() for name, shape in heads.items()}  # fmt: skip

    def file(path: Path, steps: float) -> dict:
        tensors = {"aux.steps": np.full(6, steps, "<f4"), **weights_file(path, shapes)}
        head = "".join(f"{n} {' '.join(map(str, t.shape))}\n" for n, t in tensors.items())  # fmt: skip
        data = b"".join(t.tobytes() for t in tensors.values())
        path.write_bytes(head.encode() + b"\n" + data)
        return tensors

    tensors = file(tmp_path / "x.aux", 5000)
    fields = made(tmp_path, *flags)
    # where Run::keep and Auxiliary::keep read them, by these names and in this order
    assert [*fields][-6:] == [
        "auxiliary heads' steps", "auxiliary weights", "auxiliary mean gradients",
        "auxiliary mean squares", "steps of this epoch", "their losses' sums",
    ]  # fmt: skip
    assert np.frombuffer(fields["auxiliary heads' steps"], "<i8").tolist() == [5000] * 6
    for what, kind in kinds.items():
        want = b"".join(tensors[name + kind].tobytes() for name in heads)
        assert fields[f"auxiliary {what}"] == want
    assert fields["steps of this epoch"] == bytes(4)
    assert fields["their losses' sums"] == bytes(80)
    file(tmp_path / "y.aux", 7)
    fields = made(tmp_path, *flags, "--aux", tmp_path / "y.aux")
    assert np.frombuffer(fields["auxiliary heads' steps"], "<i8").tolist() == [7] * 6
    with pytest.raises(SystemExit, match="isn't a file of auxiliary heads"):
        made(tmp_path, *flags, "--aux", tmp_path / "x.weights")


def test_a_pass(tmp_path):
    """Where no move is legal the policy is all on the pass."""
    weights_file(tmp_path / "x.weights", VARIANT)
    passes = [(1 << 63, 1), (1 << 7, 1), (1 << 56, 1)]  # two discs far apart
    assert not any(legal_moves(*board) for board in passes)
    games_file(tmp_path / "000000.games", [[*passes, (1 << 28, 1 << 27)]])
    flags = ["--weights", tmp_path / "x.weights", "--data", tmp_path / "000000.games"]
    samples = buffer(made(tmp_path, *flags, "--buffer", 3, "--holdout-shards", 0))
    assert sorted(boards(samples)) == sorted(passes)
    assert (samples["policy"] == np.eye(65)[64]).all()
    assert (samples["legal"] == [0] * 8 + [1]).all()


@pytest.fixture
def openings(tmp_path):
    """Two folders of 6 files, each of 6 games of 3 positions: two openings of each class and what follows."""
    rng = np.random.default_rng(3)
    left = {(f, kind): 24 for f in range(2) for kind in ("in_dist", "soft_ood", "hard_ood")}  # fmt: skip
    groups: dict[tuple[int, str], list] = {key: [] for key in left}
    seen = set()
    while any(left.values()):
        board = reachability.sample_flipsight_opening(rng)
        kind = reachability.classify_opening(*board).category
        folder = next((f for f in range(2) if left[f, kind]), None)
        if folder is None or reachability.canonical_board(*board) in seen:
            continue
        seen.add(reachability.canonical_board(*board))
        game = [board]
        for _ in range(2):
            game.append(
                reachability.apply_move(
                    *game[-1], reachability.legal_moves(*game[-1])[0]
                )
            )
            if not reachability.legal_moves(*game[-1]):
                break
        if len(game) == 3 and reachability.legal_moves(*game[-1]):
            groups[folder, kind].append(game)
            left[folder, kind] -= 1
    where = {}  # of a deep position: its folder, its file and the class of its game's opening
    for folder in range(2):
        (tmp_path / f"d{folder}").mkdir()
        for file in range(6):
            games = []
            for kind in ("in_dist", "soft_ood", "hard_ood"):
                own = groups[folder, kind][4 * file : 4 * file + 4]
                games += own
                where |= {b: (folder, file, kind) for game in own for b in game[:2]}
            games_file(tmp_path / f"d{folder}/{file:06d}.games", games)
    weights_file(tmp_path / "x.weights", VARIANT)
    return where


def drawn(tmp_path, where, spec: str, *flags) -> Counter:
    flags = ["--weights", tmp_path / "x.weights", "--data", spec, *flags]
    found = boards(buffer(made(tmp_path, *flags)))
    assert len(set(found)) == len(found)
    return Counter(where[board] for board in found)


def test_the_last_files_stay_out(tmp_path, openings):
    spec = f"{tmp_path}/d0:0.5,{tmp_path}/d1:0.5"
    found = drawn(tmp_path, openings, spec, "--buffer", 96)  # all there is
    assert {(folder, file) for folder, file, _ in found} == {(0, 0), (0, 1), (1, 0), (1, 1)}  # fmt: skip
    found = drawn(tmp_path, openings, spec, "--buffer", 240, "--holdout-shards", 1)
    assert {file for _, file, _ in found} == set(range(5))
    with pytest.raises(SystemExit, match="6 files, and 6 are to stay out"):
        drawn(tmp_path, openings, spec, "--buffer", 10, "--holdout-shards", 6)
    with pytest.raises(SystemExit, match="has 48 deep positions, and its share is 49"):
        drawn(tmp_path, openings, spec, "--buffer", 98)


@pytest.mark.parametrize(
    "kind, kept",
    {
        "ood": {"soft_ood", "hard_ood"},
        "hard_ood": {"hard_ood"},
        "soft_ood": {"soft_ood"},
        "in_dist": {"in_dist"},
        "all": {"in_dist", "soft_ood", "hard_ood"},
    }.items(),
)
def test_filters(tmp_path, openings, kind, kept):
    """Of one folder only some games, by their opening. The other has all of its own, and its share."""
    spec = f"{tmp_path}/d0:0.25:{kind},{tmp_path}/d1:0.75"
    found = drawn(tmp_path, openings, spec, "--buffer", 64, "--holdout-shards", 2)
    shares = Counter()
    for (folder, _, _), count in found.items():
        shares[folder] += count
    assert shares == {0: 16, 1: 48}
    assert {k for folder, _, k in found if folder == 0} <= kept
    assert len({k for folder, _, k in found if folder == 1}) == 3
    # and all of them: 4 files have 8 deep positions of each class
    spec = f"{tmp_path}/d0:{kind}"
    size = 32 * len(kept)
    found = drawn(tmp_path, openings, spec, "--buffer", size, "--holdout-shards", 2)
    assert {k for _, _, k in found} == kept


def test_data_specs():
    def parsed(spec: str) -> list[tuple[str, float, str]]:
        return [(str(s.path), round(s.share, 9), s.filter) for s in parse_data(spec)]

    assert parsed("a:0.45:ood,b:0.55") == [("a", 0.45, "ood"), ("b", 0.55, "all")]
    assert parsed("a:ood") == [("a", 1, "ood")]
    assert parsed("a:3,x:b/c,d:e:1") == [("a", 0.6, "all"), ("x:b/c", 0.2, "all"), ("d:e", 0.2, "all")]  # fmt: skip
    assert parsed("~/a") == [(str(Path.home() / "a"), 1, "all")]
    for spec, why in {
        "a:0.45:odd": 'unknown opening filter "odd"',
        "a:0": "must be over 0",
        ",": "names no dataset",
    }.items():
        with pytest.raises(ValueError, match=why):
            parse_data(spec)


def test_weights_that_it_refuses(tmp_path):
    path = tmp_path / "x.weights"
    weights_file(path, dict(reversed(VARIANT.items())))
    with pytest.raises(ValueError, match="another order"):
        read_weights(path)
    weights_file(path, VARIANT)
    whole = path.read_bytes()
    path.write_bytes(whole[:-4])
    with pytest.raises(ValueError, match="cut short"):
        read_weights(path)
    path.write_bytes(whole[:-4] + np.array(np.nan, "<f4").tobytes())
    with pytest.raises(ValueError, match=r"b0\.rays\.pooled\.var has a number that"):
        read_weights(path)


def test_a_run_starts_from_it(tmp_path):
    """The core's own --from, and an epoch at a learning rate of 0."""
    if not shutil.which("g++"):
        pytest.skip("no g++")
    program = tmp_path / "program"
    source = "games/othello/tests/handoff_run.cu"
    subprocess.run(
        ["bash", "-c", f". ./toolchain.sh && compile {source} {program} cpu -O0"],
        cwd=ROOT,
        env={"CPU": "1", "PATH": "/usr/bin:/bin"},
        check=True,
    )
    weights_file(tmp_path / "x.weights", VARIANT)
    flags = ["--weights", tmp_path / "x.weights", "--data", GAMES, "--buffer", 60]
    before = made(tmp_path, *flags, "--holdout-shards", 0)

    def start(*more: str) -> subprocess.CompletedProcess:
        command = [program, "--dir", tmp_path / "run", "--from", tmp_path / "handoff"]
        command += ["--positions", "64", "--batch", "64", "--passes", "1"]
        command += ["--learning-rate", "0", *more]
        return subprocess.run(command, capture_output=True, text=True, check=False)

    refused = start()
    assert refused.returncode == 1 and "epochs must be over 100" in refused.stderr
    shutil.rmtree(tmp_path / "run")
    ran = start("--epochs", "101")
    assert ran.returncode == 0, ran.stderr
    after = read_state(tmp_path / "run/state")
    assert np.frombuffer(after["epoch"], "<i4") == 101
    assert after["weights"] == before["weights"]
    average, was = (np.frombuffer(s["average"], "<f4") for s in (after, before))
    np.testing.assert_allclose(average, was, rtol=1e-6)
    # its own positions come after those it was given
    assert len(buffer(after)) == 60 + 64
    assert buffer(after)[:60].tobytes() == buffer(before).tobytes()
    config = json.loads((tmp_path / "run/config.json").read_text())
    assert config["weight_decay"] == 0.025 and config["average_epochs"] == 8
    assert config["full_visits"] == 1024 and config["buffer"] == 2_211_840


def test_non_flipsight_filter(tmp_path):
    from flipsight_eval.reachability import (
        START_BLACK,
        START_WHITE,
        apply_move,
        flipsight_opening_set,
        legal_moves,
        with_a_move,
    )

    assert len(flipsight_opening_set()) == 67_245
    # Play 8 legal moves from start -> guaranteed FlipSight opening
    me, opp = START_BLACK, START_WHITE
    for _ in range(8):
        me, opp = with_a_move(me, opp)
        me, opp = apply_move(me, opp, legal_moves(me, opp)[0])
    me, opp = with_a_move(me, opp)
    fs_board = (me, opp)
    # 12-disc scattered board with a corner disc -> guaranteed non-FlipSight
    non_fs_board = (
        (1 << 0) | (1 << 27) | (1 << 28) | (1 << 35) | (1 << 36) | (1 << 19),
        (1 << 20) | (1 << 26) | (1 << 29) | (1 << 34) | (1 << 37) | (1 << 44),
    )
    weights_file(tmp_path / "x.weights", VARIANT)
    games_file(
        tmp_path / "000000.games", [[fs_board, fs_board], [non_fs_board, non_fs_board]]
    )
    flags = [
        "--weights",
        tmp_path / "x.weights",
        "--data",
        f"{tmp_path / '000000.games'}:1.0:non_flipsight",
        "--buffer",
        1,
        "--holdout-shards",
        0,
    ]
    samples = buffer(made(tmp_path, *flags))
    assert boards(samples) == [non_fs_board]
