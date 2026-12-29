"""modal_learner.py's `learn`: train.py's flags with train.py's defaults, a branch configured like
the train.py run it continues, and a whole run through `learn` logging train.py's metrics as
files."""

import argparse
import json
import sys
from pathlib import Path

import jax
import numpy as np
import pytest
from example_modules import EXAMPLES, load_example

from core.training.train import write_state_arrays

train, modal_learner, game, engine_set = load_example(
    "othello", "train", "modal_learner", "game", "engine_set"
)

# train.py's flags the learner doesn't take: self-play on the GPU, how a train.py run starts
# and where it saves, and the search headroom probe
NOT_TAKEN = {
    "envs": "actors play the games; the learner's buffer is --buffer-positions",
    "buffer": "positions per environment; the learner has one buffer, --buffer-positions",
    "tree_factor": "the GPU search tree's size; donnager sizes its own",
    "traversal_steps": "how often the GPU search checks for its leaves",
    "advance_every": "GPU self-play's cycles between moves played",
    "selfplay_cycles": "GPU self-play's compute an epoch; the ratio paces actors instead",
    "inference_dtype": "GPU self-play's dtype; actors play int8 nets",
    "solver": "train.py's host solver; actors solve with donnager's",
    "solve_threads": "train.py's host solver's cores",
    "ckpt_dir": "the learner saves to the run's checkpoints/ on the weights volume",
    "init_from": "a learner continues a run (--branch-from), it doesn't fork one",
    "init_without_buffers": "goes with --init-from",
    "resume": "a learner resumes its newest state by itself",
    "holdout_envs": "actors' games can't be held out of training yet",
    "holdout_positions": "goes with --holdout-envs",
    "headroom_every": "searches on the learner's GPU hold up training while every actor "
    "plays on; the learner validates with forward passes only",
    "headroom_positions": "goes with --headroom-every",
    "headroom_multiples": "goes with --headroom-every",
}
# train.py's flags the learner takes with another default
OTHER_DEFAULT = {
    "save_state_every": "a learner resumes from its states and deletes the shards they "
    "cover once saved: every 10 epochs, not train.py's never",
    "micro_solve_empties": "distributed native self-play exact-solves leaves at <= 12 "
    "empties by default to match FlipSight; train.py runs GPU self-play and keeps 0",
}


@pytest.fixture(autouse=True)
def importable_example(monkeypatch):
    # modal_learner imports its siblings when it parses and runs, as its script does
    monkeypatch.setitem(sys.modules, "train", train)
    monkeypatch.setitem(sys.modules, "game", game)
    monkeypatch.setitem(sys.modules, "engine_set", engine_set)
    monkeypatch.syspath_prepend(str(EXAMPLES / "othello"))


def actions(parser):
    return {a.dest: a for a in parser._actions if a.dest != "help"}


def test_the_learner_takes_train_pys_flags_with_its_defaults_or_says_why_not():
    theirs, ours = actions(train.make_parser()), actions(modal_learner.learn_parser())
    assert set(NOT_TAKEN) | set(OTHER_DEFAULT) <= set(theirs)
    for dest, action in theirs.items():
        if dest in NOT_TAKEN:
            assert dest not in ours, f"{dest} is the learner's now: off the list"
            continue
        assert dest in ours, f"train.py's {action.option_strings} isn't the learner's"
        assert ours[dest].option_strings == action.option_strings
        if dest in OTHER_DEFAULT:
            assert ours[dest].default != action.default
        else:
            assert ours[dest].default == action.default, dest


# a train.py run's flags, many not their defaults
PARENT = [
    *("--net", "resnet:2x16,value_head=wdl", "--envs", "2048", "--buffer", "1080"),
    *("--buffer-window", "900", "--sims", "2048", "--playout-cap", "0.25:512"),
    *("--fpu", "parent-0.2", "--move-temperature", "1.0:0.15:8:8"),
    *("--solve-stop-empties", "10:4", "--solve-empties", "18", "--lr", "3e-4"),
    *("--noise-probe-every", "0", "--headroom-every", "20", "--average-epochs", "8"),
    *("--data-positions", "1024", "--epochs", "3600", "--save-state-at", "3600"),
    *("--engine-set", "/home/someone/set.npz", "--log-dir", "/home/someone/run"),
    *("--optimizer", "sgd", "--decoupled-decay", "--revive-dead-every", "0"),
]


def parent_state(path: Path, flags: list[str]) -> argparse.Namespace:
    """A train.py state's file holding only the metadata of a run with `flags`."""
    parser = train.make_parser()
    args = parser.parse_args(flags)
    train.check_args(parser, args)
    meta = {"config": {"args": train.record_args(args, skip=("branch_from",))}}
    path.parent.mkdir(parents=True, exist_ok=True)
    write_state_arrays(str(path), {"meta": np.array(json.dumps(meta))})
    return args


def test_a_branch_takes_its_parents_arguments_as_defaults(tmp_path):
    local = tmp_path / "parent" / "state-3600.npz"
    parent = parent_state(local, PARENT)
    # the argv names the state where the learner's container has it
    args = modal_learner.parse_learn_args(
        [
            *("--run-id", "r", "--branch-from", "/vol/weights/r/parent/state-3600.npz"),
            *("--lr", "1e-4", "--epochs", "3750"),
        ],
        branch_state=str(local),
    )

    # flags given win; the rest are the parent's, its types and all
    assert (args.lr, args.epochs) == (1e-4, 3750)
    for name in (
        "net",
        "sims",
        "playout_cap",
        "fpu",
        "move_temperature",
        "solve_stop_empties",
        "solve_empties",
        "average_epochs",
        "data_positions",
        "optimizer",
        "decoupled_decay",
        "revive_dead_every",
        "weight_decay",
        "noise_probe_every",
    ):
        assert getattr(args, name) == getattr(parent, name), name
    assert args.long_average_epochs is None
    # its buffer, all its environments'
    assert args.buffer_positions == 2048 * 1080
    assert args.buffer_window == 2048 * 900
    # where it logged and saved, and its length, are its own
    assert (args.engine_set, args.log_dir, args.save_state_at) == (None, None, [])
    assert args.save_state_every == 10

    # read from argv's --branch-from without branch_state
    again = modal_learner.parse_learn_args(
        ["--run-id", "r", "--branch-from", str(local.parent)]
    )
    assert again.playout_cap == parent.playout_cap


def test_a_branch_from_a_learner_state_inherits_its_arguments(tmp_path):
    parent = modal_learner.parse_learn_args(
        [
            *(
                "--run-id",
                "parent-run",
                "--net",
                "resnet:2x16,value_head=wdl,score_head=margin",
            ),
            *("--weights-volume", "tz-al-weights", "--shards-volume", "tz-al-shards"),
            *("--buffer-positions", "2211840", "--buffer-window", "1105920"),
            *(
                "--sims",
                "128",
                "--playout-cap",
                "0.25:32",
                "--prior-temperature",
                "1.5",
            ),
            *("--solve-empties", "18", "--solve-exact"),
            *("--search-value", "margin", "--margin-tau", "6.0"),
            *("--score-weight", "0.25", "--value-weight", "0.05", "--lr", "5e-4"),
            *("--epochs", "100", "--save-state-at", "100"),
        ]
    )
    local = tmp_path / "learner-parent" / "state-100.npz"
    local.parent.mkdir(parents=True, exist_ok=True)
    meta = {"config": {"args": train.record_args(parent, skip=("branch_from",))}}
    write_state_arrays(str(local), {"meta": np.array(json.dumps(meta))})

    child = modal_learner.parse_learn_args(
        [
            *(
                "--run-id",
                "child-run",
                "--branch-from",
                "/vol/weights/child/state-100.npz",
            ),
            *("--epochs", "200", "--save-state-at", "200"),
        ],
        branch_state=str(local),
    )
    assert (child.run_id, child.epochs, child.save_state_at) == (
        "child-run",
        200,
        [200],
    )
    assert (child.weights_volume, child.shards_volume) == (None, None)
    assert (child.buffer_positions, child.buffer_window) == (2211840, 1105920)
    assert (child.search_value, child.margin_tau) == ("margin", 6.0)
    assert (child.score_weight, child.value_weight, child.lr) == (0.25, 0.05, 5e-4)
    assert child.playout_cap == parent.playout_cap


def test_a_branch_needs_its_parents_arguments(tmp_path):
    path = tmp_path / "state-1.npz"
    write_state_arrays(str(path), {"meta": np.array(json.dumps({"config": {}}))})
    with pytest.raises(SystemExit):
        modal_learner.parse_learn_args(["--run-id", "r", "--branch-from", str(path)])


def tiny_engine_set(path: Path, positions: int = 16) -> None:
    """An engine-labelled set of `positions` positions of random games, their moves scored at
    random."""
    obs = modal_learner.random_positions(positions, seed=3, max_plies=30)
    states = game.position_states(obs, np.ones((positions, 65), bool))
    legal = np.asarray(jax.vmap(game.metadata)(states).action_mask)
    rng = np.random.default_rng(0)
    scores = np.where(legal, rng.integers(-64, 65, legal.shape), engine_set.ILLEGAL)
    empties = (64 - obs.sum(axis=(1, 2, 3))).astype(np.int8)
    engine_set.EngineSet(
        obs=obs,
        legal=legal,
        scores=scores.astype(np.int16),
        depth=empties,
        exact=np.ones(positions, bool),
        labeller=np.zeros(positions, np.int8),
        labeller_names=["random"],
        source=np.zeros(positions, np.int8),
        source_names=["random"],
        source_descriptions=["random games"],
        game=np.arange(positions, dtype=np.int64),
        empties=empties,
    ).save(path)


def test_learn_logs_train_pys_metrics_to_a_log_dir_and_appends_on_resume(
    tmp_path, monkeypatch
):
    from test_distributed_learner import TINY_NET, FakeActor

    from core.distributed.transport import LocalDirTransport

    monkeypatch.setattr(
        modal_learner,
        "load_exporter",
        lambda spec, network=None: lambda net, state, obs: b"fake-weights",
    )
    tiny_engine_set(tmp_path / "set.npz")
    log_dir = tmp_path / "run"
    argv = [
        *("--run-id", "r", "--net", TINY_NET, "--weights-root", str(tmp_path / "w")),
        *("--shards-root", str(tmp_path / "s"), "--log-dir", str(log_dir)),
        *("--train-batch", "32", "--train-steps", "2", "--buffer-positions", "65536"),
        *("--passes-per-position", "4", "--ingest-poll-seconds", "0.02"),
        *("--save-state-every", "2", "--calibration-positions", "64"),
        *("--average-norm-batches", "2", "--compile-cache", "off", "--sims", "4"),
        *("--solve-empties", "off", "--engine-set", str(tmp_path / "set.npz")),
        *("--noise-probe-every", "1", "--data-positions", "16"),
        *("--revive-dead-every", "1", "--long-average-epochs", "8"),
    ]
    transport = LocalDirTransport("r", tmp_path / "w", tmp_path / "s")

    def learn(epochs, seed):
        actor = FakeActor(transport, seed=seed)
        actor.seq = 1000 * seed
        actor.start()
        try:
            modal_learner.learn([*argv, "--epochs", str(epochs)])
        finally:
            actor.done.set()
            actor.join()

    learn(3, 0)
    rows = [
        json.loads(line)
        for line in (log_dir / "metrics.jsonl").read_text().splitlines()
    ]
    by_step: dict[int, dict] = {}
    for row in rows:
        by_step.setdefault(row["step"], {}).update(row)
    assert sorted(by_step) == [0, 1, 2]
    for step, metrics in by_step.items():
        for name in (
            "engine_value_mse",
            "raw_engine_value_mse",
            "dead_expand_channels",
            "revived_expand_channels" if step else "dead_expand_channels",
            "data_stored",
            "data_target_entropy",
            "moves",
            "episodes",
            "episode_draw",
            "buffer_samples",
            "buffer_distinct_fraction",
            "dropped_shards",
            "passes_per_position_run",
        ):
            assert name in metrics, (step, name)
    # forward passes only: no searches
    assert not any(k.startswith("search_") for m in by_step.values() for k in m)
    assert (log_dir / "status").read_text() == "finished"
    config = json.loads((log_dir / "config.json").read_text())
    assert config["args"]["noise_probe_every"] == 1 and "distributed" in config

    # resumed: its rows follow the first learner's in the same file
    learn(4, 1)
    steps = [
        json.loads(line)["step"]
        for line in (log_dir / "metrics.jsonl").read_text().splitlines()
    ]
    assert steps[: len(rows)] == [row["step"] for row in rows]
    assert set(steps[len(rows) :]) == {3}
    assert (log_dir / "status").read_text() == "finished"


def test_sim_schedule_flag_validation_and_not_inherited(tmp_path):
    args = modal_learner.parse_learn_args(
        [
            *("--run-id", "sched-parent", "--sims", "2048"),
            *("--playout-cap", "0.25:512"),
            *("--sim-schedule", "1780:4096:1024,1830:8192"),
        ]
    )
    assert args.sim_schedule == "1780:4096:1024,1830:8192"

    # Bad schedule fails at parse time
    with pytest.raises(SystemExit):
        modal_learner.parse_learn_args(
            ["--run-id", "bad", "--sims", "128", "--sim-schedule", "10:256:64"]
        )

    # Child branched from a scheduled run does NOT inherit its parent's sim_schedule
    state_path = tmp_path / "state-100.npz"
    meta = {"config": {"args": train.record_args(args, skip=("branch_from",))}}
    write_state_arrays(str(state_path), {"meta": np.array(json.dumps(meta))})
    child = modal_learner.parse_learn_args(
        ["--run-id", "sched-child", "--branch-from", str(state_path)]
    )
    assert child.sim_schedule == ""

    # Switching from inherited --sampling-moves to --move-temperature (and back) works cleanly
    sm_args = modal_learner.parse_learn_args(
        ["--run-id", "sm-parent", "--sampling-moves", "0"]
    )
    sm_state = tmp_path / "state-sm.npz"
    write_state_arrays(
        str(sm_state),
        {
            "meta": np.array(
                json.dumps(
                    {
                        "config": {
                            "args": train.record_args(sm_args, skip=("branch_from",))
                        }
                    }
                )
            )
        },
    )
    mt_child = modal_learner.parse_learn_args(
        [
            *("--run-id", "mt-child", "--branch-from", str(sm_state)),
            *("--move-temperature", "0.5:0.05:8:8"),
        ]
    )
    assert mt_child.sampling_moves is None
    assert modal_learner.search_config(mt_child).move_temperature == "0.5:0.05:8.0:8"


def test_micro_solve_empties_flag_and_inheritance(tmp_path):
    default_args = modal_learner.parse_learn_args(["--run-id", "ms-default"])
    assert default_args.micro_solve_empties == 12
    assert default_args.solve_stop_empties == (14, 12)
    assert (default_args.value_weight, default_args.score_weight) == (0.0, 0.5)
    assert modal_learner.search_config(default_args).micro_solve_empties == 12

    args = modal_learner.parse_learn_args(
        ["--run-id", "ms-parent", "--micro-solve-empties", "11"]
    )
    assert args.micro_solve_empties == 11
    assert modal_learner.search_config(args).micro_solve_empties == 11

    for bad in ("-1", "13"):
        with pytest.raises(SystemExit):
            modal_learner.parse_learn_args(
                ["--run-id", "ms-bad", "--micro-solve-empties", bad]
            )

    state_path = tmp_path / "state-ms.npz"
    meta = {"config": {"args": train.record_args(args, skip=("branch_from",))}}
    write_state_arrays(str(state_path), {"meta": np.array(json.dumps(meta))})
    child = modal_learner.parse_learn_args(
        ["--run-id", "ms-child", "--branch-from", str(state_path)]
    )
    assert modal_learner.search_config(child).micro_solve_empties == 11
