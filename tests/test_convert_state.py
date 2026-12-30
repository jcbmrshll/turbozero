"""games/othello/convert_state.py, on a made-up state of a small network."""

import io
import json

import numpy as np
import pytest
from board import legal_moves
from convert_state import SAMPLE, convert_state
from test_convert_checkpoint import ALL, BATCHES, checkpoint
from test_othello_positions import random_positions

CAPACITY = 12  # rows
NEXT = 5  # where the next position goes
EMPTY = 2  # rows never filled


def made_up() -> tuple[dict[str, np.ndarray], list[np.ndarray]]:
    """A state's arrays by their names in the file, and the averaged network's."""
    rng = np.random.default_rng(1)
    network = checkpoint(1, 32, ALL)
    weights = [n for n in network if not n.endswith((" batches", " mean", " var"))]
    trees: dict[str, dict[str, np.ndarray]] = {}
    trees["train_state"] = {
        **{f".params.{n}": network[n] for n in weights},
        **{f".nn_state.{n}": a for n, a in network.items() if n not in weights},
        ".opt_state.inner_state[0].count": np.array(BATCHES),
        **{f".opt_state.inner_state[0].mu.{n}": 2 * network[n] for n in weights},
        **{f".opt_state.inner_state[0].nu.{n}": 3 * network[n] for n in weights},
        ".step": np.array(BATCHES),
    }
    trees["average"] = {f".{n}": 4 * network[n] for n in weights}

    positions = random_positions(2)[: CAPACITY - EMPTY]
    legal, policy = np.zeros((CAPACITY, 65), bool), np.zeros((CAPACITY, 65), "f4")
    planes = np.zeros((CAPACITY, 8, 8, 2), bool)
    for i, position in enumerate(positions):
        moves = legal_moves(*position)
        legal[i, moves] = True
        policy[i, moves] = rng.dirichlet(np.ones(len(moves)))
        for side in range(2):
            squares = [position[side] >> s & 1 for s in range(64)]
            planes[i, :, :, side] = np.reshape(squares, (8, 8))
    player = np.arange(CAPACITY, dtype="i4") % 2
    black = 2.0 * np.arange(-3, CAPACITY - 3, dtype="f4")  # its margin
    value = np.tanh(np.arange(CAPACITY, dtype="f4") / 6.5)
    value[1] = -1
    there = np.arange(CAPACITY) < CAPACITY - EMPTY
    rows = [np.sign(np.stack([black, -black], 1)), policy, legal, planes, player]
    rows += [value, np.stack([black, -black], 1), there, there | True]
    # the ring: the oldest position is where the next one would go
    rows = [np.roll(row, NEXT, axis=0)[None] for row in rows]
    trees["buffer_state"] = {
        str(i): a for i, a in enumerate([np.array([NEXT]), np.array([NEXT]), *rows])
    }

    search = {
        "sims": 1024,
        "pcr_prob": 0.25,
        "pcr_fast_sims": 256,
        "dirichlet_alpha": 0.3,
    }
    search |= {
        "dirichlet_epsilon": 0.25,
        "sampling_moves": 0,
        "policy_target": "visits",
    }
    search |= {"move_temperature": "0.5:0.05:8:8", "prior_temperature": 1.5}
    search |= {
        "s8r12_starts": 0.85,
        "openings_file": "inputs/x.npz",
        "solve_empties": 18,
    }
    search |= {
        "solve_stop_high": 14,
        "solve_stop_low": 12,
        "solve_balance_parity": True,
    }
    search |= {"micro_solve_empties": 12, "search_value": "margin", "margin_tau": 6.0}
    meta = {
        "epoch": 31, "num_epochs": 40, "passes_per_position": 8.0, "average_epochs": 16.0,
        "long_average_epochs": 64.0, "search": search,
        "leaves": {part: [[name] for name in tree] for part, tree in trees.items()},
        "config": {
            "train_batch_size": 4096, "average_norm_batches": 64, "grad_clip": 5.0,
            "revive_dead_every": 5, "loss_fn": {"score_weight": 0.5},
            "optimizer": {"learning_rate": 1e-5, "weight_decay": 0.005},
            "distributed": {"epoch_positions": 65536.0, "buffer_positions": 2211840},
            "args": {"head_weight_decay": 0.15, "norm_weight_decay": 0.0},
        },
    }  # fmt: skip
    arrays = {"meta": np.array(json.dumps(meta))}
    for part, tree in trees.items():
        arrays |= {f"{part}.{i}": a for i, a in enumerate(tree.values())}
    average = [a if n not in weights else 4 * a for n, a in network.items()]
    return arrays, average


def written(arrays, average) -> tuple[dict[str, bytes], str]:
    file = io.BytesIO()
    said = "\n".join(convert_state(arrays.__getitem__, average, file))
    data, at, fields = file.getvalue(), 0, {}
    while at < len(data):
        name, size = data[at : at + 64].rstrip(b"\0").decode().rsplit(", ", 1)
        at += 64 + int(size.split()[0])
        fields[name] = data[at - int(size.split()[0]) : at]
    return fields, said


def test_state():
    arrays, average = made_up()
    fields, said = written(arrays, average)
    network = checkpoint(1, 32, ALL)

    # each tensor is where the list says
    places = {
        name: (int(at), [int(d) for d in shape])
        for name, at, *shape in map(
            str.split, fields["the network's tensors"].decode().splitlines()
        )
    }
    size = len(fields["weights"]) // 4
    channels = len(fields["running means"]) // 4

    def tensor(field: str, name: str, start: int = 0) -> np.ndarray:
        at, shape = places[name]
        values = np.frombuffer(fields[field], "<f4")
        return values[at - start :][: np.prod(shape)].reshape(shape)

    for field, times in {
        "weights": 1, "mean gradients": 2, "mean squares": 3, "average": 4
    }.items():  # fmt: skip
        for ours, theirs in {
            "b0.gates.w": network["blocks[0].dw.gate_conv.weight"][:, :, 0, 0],
            "margin.w": network["heads.score_linear.weight"],
            "patterns.edge8.w": network["stem_extra.proj[1]"][3].T,
            "b0.rays.pooled.a": network["blocks[0].norm.weight"][16:],
            "patterns.grid.b": network["stem_extra.grid_norm.bias"],
        }.items():
            assert np.array_equal(tensor(field, ours), times * theirs), (field, ours)
    # a sum in progress, as the program divides it by what the steps leave of it
    mean = network["blocks[0].norm mean"][16:]
    np.testing.assert_allclose(
        tensor("running means", "b0.rays.pooled.mean", size), mean, rtol=1e-6
    )
    var = network["stem_extra.grid_norm var"] / (1 - 0.9**BATCHES)
    got = tensor("average's variances", "patterns.grid.var", size + channels)
    np.testing.assert_allclose(got, var, rtol=1e-6)
    assert np.frombuffer(fields["epoch"], "<i4") == 31
    assert np.frombuffer(fields["trainer's steps"], "<i8") == BATCHES

    # the positions, oldest first
    got = np.frombuffer(fields["some of them"], SAMPLE)
    positions = random_positions(2)[: CAPACITY - EMPTY]
    assert [(int(me), int(opp)) for me, opp in zip(got["me"], got["opp"])] == positions
    legal = np.unpackbits(got["legal"], axis=1, bitorder="little")[:, :65]
    assert [np.flatnonzero(row).tolist() for row in legal] == [
        sorted(legal_moves(*position)) for position in positions
    ]
    assert ((got["policy"] > 0) == legal).all()
    margins = [2 * (i - 3) * (1 if i % 2 == 0 else -1) for i in range(len(got))]
    assert got["margin"].tolist() == margins
    assert got["result"].tolist() == np.sign(margins).tolist()
    values = got["search_value"].tolist()
    assert np.isnan(values[1]) and "of 1 of them unknown" in said
    del values[1]
    np.testing.assert_allclose(values, [0, *range(2, len(got))], atol=1e-4)

    settings = dict(map(str.split, fields["the settings"].decode().splitlines()))
    wanted = {"full_visits": "1024", "learning_rate": "0.00001", "stop_low": "13"}
    wanted |= {"stop_high": "14", "temperature_end": "0.05", "start_file_share": "0.15"}
    wanted |= {"weight_decay": "0.005", "head_weight_decay": "0.15"}
    assert settings.items() >= wanted.items()
    assert "x.npz" in said


def test_what_it_refuses():
    def refused(why: str, change) -> None:
        arrays, average = made_up()
        change(arrays, average)
        with pytest.raises(ValueError, match=why):
            written(arrays, average)

    def another_average(_, average):
        average[0] = average[0] + 1

    def margin(arrays, _):
        arrays["buffer_state.8"][0, NEXT] = np.nan

    def policy(arrays, _):
        arrays["buffer_state.3"][0, NEXT, 64] = 0.5

    refused("averaged network isn't the state's", another_average)
    refused("1 positions have a margin", margin)
    refused("1 positions have a policy that", policy)
