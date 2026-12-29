"""train.py's command line, up to the trainer it builds, with a fake trainer."""

import bisect
import functools
import sys
from types import SimpleNamespace

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from example_modules import load_example

train, game = load_example("othello", "train", "game")


class BuiltTrainer(Exception):
    """Stops main at its Trainer, holding the arguments."""

    def __init__(self, **kwargs):
        super().__init__()
        self.kwargs = kwargs


def fake_trainer(**kwargs):
    raise BuiltTrainer(**kwargs)


def fake_solve_fn(solver, threads, exact=False):
    return lambda positions: {
        "reward": np.zeros((len(positions.current_player), 2), np.float32)
    }


@pytest.fixture(autouse=True)
def keep_compile_cache_config():
    """main sets JAX's compilation cache for the process; the suite's own (conftest) comes back
    after each test."""
    settings = (
        "jax_compilation_cache_dir",
        "jax_persistent_cache_min_compile_time_secs",
    )
    before = {name: getattr(jax.config, name) for name in settings}
    yield
    for name, value in before.items():
        jax.config.update(name, value)


def run_main(monkeypatch, *args):
    monkeypatch.setattr(train, "Trainer", fake_trainer)
    monkeypatch.setattr(train, "make_solve_fn", fake_solve_fn)
    monkeypatch.setattr(
        sys,
        "argv",
        ["train.py", "--net", "resnet:1x4", "--validate-every", "0", *args],
    )
    train.main()


def test_root_noise_options_reach_self_play(monkeypatch):
    with pytest.raises(BuiltTrainer) as built:
        run_main(monkeypatch, "--dirichlet-alpha", "1.0", "--dirichlet-epsilon", "0.1")
    evaluator = built.value.kwargs["evaluator"]
    assert evaluator.dirichlet_alpha == 1.0
    assert evaluator.dirichlet_epsilon == 0.1


@pytest.mark.parametrize("options, envs", [((), 1024), (("--envs", "2048"), 2048)])
def test_envs_sets_the_self_play_environments(monkeypatch, options, envs):
    with pytest.raises(BuiltTrainer) as built:
        run_main(monkeypatch, *options)
    assert built.value.kwargs["batch_size"] == envs


@pytest.mark.parametrize(
    "option", [("--dirichlet-alpha", "0"), ("--dirichlet-epsilon", "1.5")]
)
def test_root_noise_options_out_of_range_are_refused(monkeypatch, option):
    with pytest.raises(SystemExit):
        run_main(monkeypatch, *option)


def test_playout_cap_and_selfplay_cycles_reach_self_play(monkeypatch):
    with pytest.raises(BuiltTrainer) as built:
        run_main(
            monkeypatch,
            "--sims",
            "63",
            "--playout-cap",
            "0.25:21",
            "--selfplay-cycles",
            str(128 * 65),
        )
    evaluator = built.value.kwargs["evaluator"]
    assert evaluator.playout_cap == train.PlayoutCap(0.25, 21)
    assert evaluator.num_iterations == 63
    # 130 full searches' worth, 1664 chunks of 5 cycles
    assert built.value.kwargs["collection_cycles_per_epoch"] == 8320
    # searches of varying lengths: played every few cycles rather than every full search's
    assert built.value.kwargs["advance_every"] == 5
    assert built.value.kwargs["extra_config"]["args"]["playout_cap"] == {
        "full_probability": 0.25,
        "fast_iterations": 21,
        "noisy": "full",
    }


def test_without_playout_cap_every_search_is_full(monkeypatch):
    with pytest.raises(BuiltTrainer) as built:
        run_main(monkeypatch, "--sims", "64")
    evaluator = built.value.kwargs["evaluator"]
    assert evaluator.playout_cap is None
    assert evaluator.max_nodes == 4 * 64
    # 128 full searches, a move played at the end of each
    assert built.value.kwargs["collection_cycles_per_epoch"] == 128 * 65
    assert built.value.kwargs["advance_every"] is None


@pytest.mark.parametrize(
    "options",
    [
        ("--playout-cap", "0.25"),
        ("--playout-cap", "0:21"),
        ("--playout-cap", "1.5:21"),
        ("--sims", "32", "--playout-cap", "0.25:32"),
        ("--sims", "63", "--selfplay-cycles", "100"),
    ],
)
def test_bad_playout_cap_options_are_refused(monkeypatch, options):
    with pytest.raises(SystemExit):
        run_main(monkeypatch, *options)


# 128/32 playout cap randomization, its moves played every 33 cycles (a fast search's)
PCR_128 = ("--sims", "128", "--playout-cap", "0.25:32", "--advance-every", "33")


def test_selfplay_cycles_are_whole_chunks_of_cycles_between_advances(monkeypatch):
    with pytest.raises(BuiltTrainer) as built:
        run_main(monkeypatch, *PCR_128, "--selfplay-cycles", "8250")
    # 250 chunks of 33 cycles: every epoch ends as moves are played
    assert built.value.kwargs["collection_cycles_per_epoch"] == 8250
    assert built.value.kwargs["advance_every"] == 33


@pytest.mark.parametrize(
    "options",
    [
        # 64 full searches' worth, 250 chunks of 33 and 6 cycles over
        (*PCR_128, "--selfplay-cycles", "8256"),
        ("--sims", "128", "--playout-cap", "0.25:32", "--selfplay-cycles", "8256"),
        ("--sims", "64", "--advance-every", "7", "--selfplay-cycles", "8320"),
        ("--sims", "64", "--selfplay-cycles", "0"),
        ("--advance-every", "0"),
    ],
)
def test_selfplay_cycles_with_a_partial_chunk_are_refused(monkeypatch, options):
    with pytest.raises(SystemExit):
        run_main(monkeypatch, *options)


@pytest.mark.parametrize(
    "options, cycles",
    [
        # 128 full searches' 16512 cycles, rounded down to a multiple of the cycles between
        # advances: 5 by default with a playout cap, 33 given, a whole search's without
        (PCR_128[:4], 16510),
        (PCR_128, 16500),
        (("--sims", "128"), 16512),
    ],
)
def test_default_selfplay_cycles_are_whole_chunks(monkeypatch, options, cycles):
    with pytest.raises(BuiltTrainer) as built:
        run_main(monkeypatch, *options)
    assert built.value.kwargs["collection_cycles_per_epoch"] == cycles


def test_solve_slots_count_the_epochs_cycles_as_given(monkeypatch):
    given, solve_slots = [], train.solve_slots

    def spy(*args, **kwargs):
        given.append(args)
        return solve_slots(*args, **kwargs)

    monkeypatch.setattr(train, "solve_slots", spy)
    with pytest.raises(BuiltTrainer):
        run_main(
            monkeypatch,
            *PCR_128,
            "--selfplay-cycles",
            "8250",
            "--solve-empties",
            "20",
        )
    assert given == [(8250, 33)]


def test_a_buffer_window_reaches_the_replay_buffer(monkeypatch):
    with pytest.raises(BuiltTrainer) as built:
        run_main(monkeypatch, "--buffer", "9000", "--buffer-window", "1125")
    buffer = built.value.kwargs["memory_buffer"]
    assert (buffer.capacity, buffer.window) == (9000, 1125)
    with pytest.raises(BuiltTrainer) as built:
        run_main(monkeypatch, "--buffer", "9000")
    assert built.value.kwargs["memory_buffer"].window is None


@pytest.mark.parametrize("window", ["0", "9001"])
def test_a_buffer_window_is_within_the_buffer(monkeypatch, window):
    with pytest.raises(SystemExit):
        run_main(monkeypatch, "--buffer", "9000", "--buffer-window", window)


def test_self_play_validation_and_checkpoints_use_a_4_epoch_average(monkeypatch):
    with pytest.raises(BuiltTrainer) as built:
        run_main(monkeypatch)
    kwargs = built.value.kwargs
    assert kwargs["average_epochs"] == 4.0
    assert kwargs["average_norm_batches"] == 32
    assert kwargs["save_weights_every"] == 1
    assert kwargs["save_state_every"] is None and kwargs["save_state_at"] == []
    # memorization is measured only if asked for
    assert kwargs["holdout_envs"] == 0 and kwargs["holdout_positions"] == 0


def test_average_and_save_options_reach_the_trainer(monkeypatch):
    with pytest.raises(BuiltTrainer) as built:
        run_main(
            monkeypatch,
            "--average-epochs",
            "8",
            "--average-norm-batches",
            "0",
            "--save-weights-every",
            "10",
            "--save-raw-every",
            "5",
            "--save-state-every",
            "20",
            "--save-state-at",
            "50,150",
        )
    kwargs = built.value.kwargs
    assert kwargs["average_epochs"] == 8.0
    assert kwargs["average_norm_batches"] == 0
    assert kwargs["save_weights_every"] == 10
    assert kwargs["save_raw_every"] == 5
    assert kwargs["save_state_every"] == 20
    assert kwargs["save_state_at"] == [50, 150]


def test_weight_decay_by_role_reaches_the_optimizer(monkeypatch):
    with pytest.raises(BuiltTrainer) as built:
        run_main(
            monkeypatch,
            "--weight-decay",
            "0.05",
            "--head-weight-decay",
            "0.5",
            "--norm-weight-decay",
            "0.01",
        )
    optimizer = built.value.kwargs["optimizer"]
    params = eqx.filter(built.value.kwargs["nn"], eqx.is_inexact_array)
    state = optimizer.init(params)
    assert float(state.hyperparams["weight_decay"]) == pytest.approx(0.05)
    # with no gradient, each weight decays at its role's rate, at --lr 1e-3
    updates, _ = optimizer.update(jax.tree.map(jnp.zeros_like, params), state, params)
    rates = {"normalized": 0.05, "unnormalized": 0.5, "norm_scale": 0.01, "other": 0.0}
    for u, p, role in zip(
        jax.tree.leaves(updates),
        jax.tree.leaves(params),
        jax.tree.leaves(params.weight_roles()),
        strict=True,
    ):
        np.testing.assert_allclose(u, -1e-3 * rates[role] * p, rtol=1e-5, atol=1e-12)


@pytest.mark.parametrize(
    "options",
    [
        ("--average-epochs", "0.5"),
        ("--save-weights-every", "0"),
        ("--save-raw-every", "0"),
        ("--holdout-envs", "-1"),
        ("--decoupled-decay",),
        ("--optimizer", "sgd", "--head-weight-decay", "0.5"),
        ("--optimizer", "sgd", "--norm-weight-decay", "0.05"),
        ("--init-without-buffers",),
        ("--resume",),
    ],
)
def test_bad_options_are_refused(monkeypatch, options):
    with pytest.raises(SystemExit):
        run_main(monkeypatch, *options)


def test_compiled_programs_go_where_jax_was_told_already(monkeypatch):
    # JAX reads $JAX_COMPILATION_CACHE_DIR into this setting as it's imported
    jax.config.update("jax_compilation_cache_dir", "/elsewhere/compiled")
    with pytest.raises(BuiltTrainer):
        run_main(monkeypatch)
    assert jax.config.jax_compilation_cache_dir == "/elsewhere/compiled"
    assert jax.config.jax_persistent_cache_min_compile_time_secs == 0.5


def test_without_a_cache_set_compiled_programs_go_to_the_default(monkeypatch):
    jax.config.update("jax_compilation_cache_dir", None)
    with pytest.raises(BuiltTrainer):
        run_main(monkeypatch)
    assert jax.config.jax_compilation_cache_dir == str(train.DEFAULT_COMPILE_CACHE)


def test_compile_cache_names_the_directory(monkeypatch, tmp_path):
    jax.config.update("jax_compilation_cache_dir", "/elsewhere/compiled")
    with pytest.raises(BuiltTrainer) as built:
        run_main(monkeypatch, "--compile-cache", str(tmp_path))
    assert jax.config.jax_compilation_cache_dir == str(tmp_path)
    # where programs are kept isn't one of the run's settings
    assert "compile_cache" not in built.value.kwargs["extra_config"]["args"]


@pytest.mark.parametrize("off", ["", "off"])
def test_compile_cache_off_keeps_nothing(monkeypatch, off):
    jax.config.update("jax_compilation_cache_dir", "/elsewhere/compiled")
    with pytest.raises(BuiltTrainer):
        run_main(monkeypatch, "--compile-cache", off)
    assert jax.config.jax_compilation_cache_dir is None


def test_held_out_positions_are_whole_micro_batches(monkeypatch):
    with pytest.raises(BuiltTrainer) as built:
        run_main(
            monkeypatch,
            "--holdout-envs",
            "32",
            "--holdout-positions",
            "5000",
            "--train-batch",
            "4096",
            "--grad-accum",
            "2",
        )
    assert built.value.kwargs["holdout_envs"] == 32
    assert built.value.kwargs["holdout_positions"] == 3 * 2048


def test_adamw_holds_its_learning_rate_and_weight_decay(monkeypatch):
    with pytest.raises(BuiltTrainer) as built:
        run_main(monkeypatch, "--lr", "3e-4")
    state = built.value.kwargs["optimizer"].init({"w": jnp.zeros((2, 2))})
    hyperparams = {k: float(v) for k, v in state.hyperparams.items()}
    assert hyperparams["learning_rate"] == pytest.approx(3e-4)
    assert hyperparams["weight_decay"] == train.WEIGHT_DECAY


def test_sgd_takes_its_momentum_and_its_own_weight_decay(monkeypatch):
    with pytest.raises(BuiltTrainer) as built:
        run_main(monkeypatch, "--optimizer", "sgd", "--lr", "0.2", "--momentum", "0.8")
    state = built.value.kwargs["optimizer"].init({"w": jnp.zeros((2, 2))})
    hyperparams = {k: float(v) for k, v in state.hyperparams.items()}
    assert hyperparams == pytest.approx(
        {"learning_rate": 0.2, "momentum": 0.8, "weight_decay": train.SGD_WEIGHT_DECAY}
    )


def test_the_engine_set_validates_the_average(monkeypatch, tmp_path):
    from test_engine_set import tiny_set

    tiny_set(np.random.default_rng(0)).save(tmp_path / "set.npz")
    made = []
    make_network = train.make_network

    def recording_make_network(*args, **kwargs):
        network = make_network(*args, **kwargs)
        made.append((kwargs.get("inference_dtype"), network[0]))
        return network

    monkeypatch.setattr(train, "make_network", recording_make_network)
    with pytest.raises(BuiltTrainer) as built:
        run_main(
            monkeypatch,
            "--validate-every",
            "2",
            "--engine-set",
            str(tmp_path / "set.npz"),
            "--headroom-every",
            "0",
        )
    [validator] = built.value.kwargs["validators"]
    assert validator.name == "engine"
    assert validator.prior_temperature == train.PLAY_PRIOR_TEMPERATURE
    assert validator.get_config()["path"] == str(tmp_path / "set.npz")
    assert built.value.kwargs["validate_every"] == 2
    # self-play's network computes in bfloat16, the validator's in float32
    assert [dtype for dtype, _ in made] == ["bfloat16", "float32"]


def test_the_headroom_probe_searches_the_engine_set_as_self_play_does(
    monkeypatch, tmp_path
):
    from test_engine_set import tiny_set

    tiny_set(np.random.default_rng(0)).save(tmp_path / "set.npz")
    with pytest.raises(BuiltTrainer) as built:
        run_main(
            monkeypatch,
            "--validate-every",
            "1",
            "--engine-set",
            str(tmp_path / "set.npz"),
            "--sims",
            "16",
            "--playout-cap",
            "0.25:4",
            "--dirichlet-alpha",
            "0.5",
            "--headroom-every",
            "7",
            "--headroom-positions",
            "3",
        )
    engine, headroom = built.value.kwargs["validators"]
    assert engine.name == "engine" and headroom.name == "search"
    assert headroom.every == 7
    assert headroom.num_positions == 3
    # self-play's budget and twice it, named by multiple, full searches from fresh trees,
    # with its root noise
    assert list(headroom.evaluators) == ["x1", "x2"]
    assert headroom.constants == {"search_sims": 16}
    for sims, evaluator in zip((16, 32), headroom.evaluators.values(), strict=True):
        assert evaluator.num_iterations == sims
        assert evaluator.max_nodes == sims + 1
        assert evaluator.playout_cap is None
        assert evaluator.dirichlet_alpha == 0.5
    # positions keep their phases, as the engine validator's, and their games
    assert headroom.group_names == engine.group_names
    assert headroom.num_clusters == 3
    # each in its symmetry, as the engine validator sees it, searched from that board
    seen = (
        tiny_set(np.random.default_rng(0))
        .scored_positions()
        .subset(np.array([0, 2, 3]))
    )
    np.testing.assert_array_equal(headroom.observations[:3], seen.observations)
    np.testing.assert_array_equal(headroom.legal[:3], seen.legal)
    np.testing.assert_array_equal(headroom.scores[:3], seen.scores)
    np.testing.assert_array_equal(headroom.states.observation, headroom.observations)
    np.testing.assert_array_equal(headroom.states.legal_action_mask, headroom.legal)


def headroom_probe(monkeypatch, tmp_path, *flags):
    from test_engine_set import tiny_set

    tiny_set(np.random.default_rng(0)).save(tmp_path / "set.npz")
    with pytest.raises(BuiltTrainer) as built:
        run_main(
            monkeypatch,
            "--validate-every",
            "1",
            "--engine-set",
            str(tmp_path / "set.npz"),
            *flags,
        )
    return built.value.kwargs["validators"][1]


def test_headroom_multiples_choose_the_budgets(monkeypatch, tmp_path):
    headroom = headroom_probe(
        monkeypatch, tmp_path, "--sims", "64", "--headroom-multiples", "1", "0.5", "4"
    )
    assert list(headroom.evaluators) == ["x1", "x0p5", "x4"]
    assert [e.num_iterations for e in headroom.evaluators.values()] == [64, 32, 256]


def test_headroom_metric_names_dont_change_with_sims(monkeypatch, tmp_path):
    names = []
    for sims in ("128", "256"):
        headroom = headroom_probe(monkeypatch, tmp_path, "--sims", sims)
        names.append(list(headroom.evaluators))
        assert headroom.constants == {"search_sims": int(sims)}
    assert names[0] == names[1]


@pytest.mark.parametrize("multiples", [["0", "1"], ["1", "-2"]])
def test_headroom_multiples_are_positive(monkeypatch, tmp_path, multiples):
    with pytest.raises(SystemExit):
        headroom_probe(monkeypatch, tmp_path, "--headroom-multiples", *multiples)


def test_self_play_data_is_scored_by_phase_and_side_to_move(monkeypatch):
    with pytest.raises(BuiltTrainer) as built:
        run_main(monkeypatch, "--data-positions", "2048")
    assert built.value.kwargs["data_positions"] == 2048
    assert list(built.value.kwargs["position_groups"]) == [
        "opening",
        "midgame",
        "late",
        "endgame",
        "black",
        "white",
    ]


def test_without_an_engine_set_nothing_is_validated(monkeypatch):
    with pytest.raises(BuiltTrainer) as built:
        run_main(monkeypatch)
    assert built.value.kwargs["validators"] == []


class FakeTrainer:
    """Records the Trainer's arguments, and how the run starts."""

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.calls = []
        FakeTrainer.made = self

    def resume(self):
        self.calls.append("resume")
        return "resumed"

    def branch(self, path):
        self.calls.append(("branch", path))
        return "branched"

    def train_loop(self, **kwargs):
        self.calls.append(("train_loop", kwargs))


def run_fake(monkeypatch, *args):
    monkeypatch.setattr(train, "Trainer", FakeTrainer)
    monkeypatch.setattr(train, "make_solve_fn", fake_solve_fn)
    monkeypatch.setattr(
        sys,
        "argv",
        ["train.py", "--net", "resnet:1x4", "--validate-every", "0", *args],
    )
    train.main()
    return FakeTrainer.made


def test_a_new_run_starts_from_scratch(monkeypatch):
    trainer = run_fake(monkeypatch, "--epochs", "7", "--seed", "3")
    [(called, loop)] = trainer.calls
    assert called == "train_loop"
    assert loop == {
        "seed": 3,
        "num_epochs": 7,
        "initial_state": None,
        "fork_from": None,
        "fork_replay_buffer": True,
    }


def test_a_fork_starts_from_a_saved_state(monkeypatch):
    trainer = run_fake(monkeypatch, "--init-from", "runs/a", "--init-without-buffers")
    [(called, loop)] = trainer.calls
    assert called == "train_loop"
    assert loop["fork_from"] == "runs/a" and loop["fork_replay_buffer"] is False
    # how the run starts isn't part of its config: the trainer records its parent
    assert "init_from" not in trainer.kwargs["extra_config"]["args"]


def test_resume_and_branch_continue_a_saved_run(monkeypatch):
    trainer = run_fake(monkeypatch, "--resume", "--ckpt-dir", "runs/a")
    assert trainer.calls[0] == "resume"
    assert trainer.calls[1][1]["initial_state"] == "resumed"
    trainer = run_fake(
        monkeypatch, "--branch-from", "runs/a/state-10.npz", "--lr", "1e-4"
    )
    assert trainer.calls[0] == ("branch", "runs/a/state-10.npz")
    assert trainer.calls[1][1]["initial_state"] == "branched"
    assert "branch_from" not in trainer.kwargs["extra_config"]["args"]


@pytest.mark.parametrize(
    "options",
    [
        ("--resume", "--init-from", "runs/a"),
        ("--branch-from", "runs/a", "--init-from", "runs/b"),
    ],
)
def test_a_run_starts_one_way(monkeypatch, options):
    with pytest.raises(SystemExit):
        run_fake(monkeypatch, "--ckpt-dir", "runs/c", *options)


def test_games_are_solved_at_20_empties_and_stop_at_14_to_12_by_default(monkeypatch):
    with pytest.raises(BuiltTrainer) as built:
        run_main(monkeypatch)
    solve = built.value.kwargs["endgame_solve"]
    assert solve.solve_depth == 20
    assert solve.stop_depths == (14, 12)
    assert solve.past_labels == "outcome" and solve.balance_parity is True
    # depth is empty squares: 44 discs on the board is 20
    observation = jnp.zeros(128).at[:44].set(1).reshape(8, 8, 2)
    assert int(solve.depth_fn(SimpleNamespace(observation=observation))) == 20


def test_solve_empties_off_plays_games_out(monkeypatch):
    with pytest.raises(BuiltTrainer) as built:
        run_main(monkeypatch, "--solve-empties", "off")
    assert built.value.kwargs["endgame_solve"] is None


@pytest.mark.parametrize("value", ["-1", "60", "none", "2.5"])
def test_bad_solve_empties_is_refused(monkeypatch, value):
    with pytest.raises(SystemExit):
        run_main(monkeypatch, "--solve-empties", value)


@pytest.mark.parametrize(
    "value, depths",
    [
        ("end", (0, 0)),
        ("0", (0, 0)),
        ("20", (20, 20)),
        ("12:6", (12, 6)),
        ("12:0", (12, 0)),
    ],
)
def test_stop_empties_are_high_and_low(monkeypatch, value, depths):
    with pytest.raises(BuiltTrainer) as built:
        run_main(monkeypatch, "--solve-stop-empties", value)
    assert built.value.kwargs["endgame_solve"].stop_depths == depths


@pytest.mark.parametrize(
    "value", ["-1", "6:12", "12:-1", "12:", ":6", "60", "forever", "1.5"]
)
def test_bad_stop_empties_are_refused(monkeypatch, value):
    with pytest.raises(SystemExit):
        run_main(monkeypatch, "--solve-stop-empties", value)


# self-play at 256 sims with --playout-cap 0.25:32, the default budget and --advance-every
PCR_256 = {
    "cycles": 128 * 257,
    "advance_every": 5,
    "cheapest_move": 33,
    "stored_move": 257,
}


def test_solve_slots_count_games_and_stored_searches():
    # 6579 advances an epoch; a full search takes 52 of them, a fast one 7, and a game from an
    # XOT opening reaches its solve point in its 33rd move, 231 advances at the least: 1 +
    # 6578 // 231 = 29 games an epoch, and 1 + 6578 // 52 = 127 full searches
    xot = {**PCR_256, "empties": 20, "start_empties": 52}
    # exact labels to the end: a solve point a game and a solve a full search
    assert train.solve_slots(**xot) == 2 * (29 + 127)
    # stopping at the solve point: its solve, and at most 2 more of the next 30 games
    assert train.solve_slots(**xot, stop_empties=(20, 20)) == 2 * (29 + 2 * 30)
    # outcome labels: a solve point a game, and a stop
    assert train.solve_slots(**xot, past_labels="outcome") == 2 * 29
    outcome = {"past_labels": "outcome", "stop_empties": (12, 6)}
    assert train.solve_slots(**xot, **outcome) == 2 * (2 * 29 + 1)
    # from the standard start, a game's 41st move: 287 advances
    assert train.solve_slots(**{**xot, "start_empties": 60}, **outcome) == 2 * 47


def test_solve_slots_without_a_playout_cap_store_every_move():
    # 128 moves an epoch, a move an advance
    every = {"cycles": 128 * 129, "advance_every": 129, "cheapest_move": 129}
    every |= {"stored_move": 129, "start_empties": 52}
    # 1 + 127 // 33 = 4 games an epoch
    assert train.solve_slots(**every, empties=20) == 2 * (4 + 128)
    # at 2, 1 + 127 // 51 = 3 games, each with at most 6 positions from its solve depth to its
    # end, and those of the game in progress as the epoch starts
    assert train.solve_slots(**every, empties=2) == 2 * (3 + 4 * 6)
    # stopping at 1: 4 positions
    assert train.solve_slots(**every, empties=2, stop_empties=(1, 1)) == 2 * (3 + 4 * 4)


def test_solve_slots_follow_the_flags(monkeypatch):
    def slots(*args):
        with pytest.raises(BuiltTrainer) as built:
            run_main(monkeypatch, "--sims", "256", "--solve-empties", "20", *args)
        return built.value.kwargs["endgame_solve"].slots

    cap = ("--playout-cap", "0.25:32")
    # by default outcome labels at a 12:6 stop: a solve point and a stop a game
    assert slots(*cap) == 2 * (2 * 29 + 1)
    assert slots(*cap, "--standard-starts", "1") == 2 * 47
    assert slots(*cap, "--solve-stop-empties", "end") == 2 * 29
    exact = ("--solve-past-labels", "exact")
    assert slots(*cap, *exact, "--solve-stop-empties", "end") == 2 * (29 + 127)
    assert slots(*cap, *exact, "--solve-stop-empties", "20") == 2 * (29 + 2 * 30)


def test_solve_parity_and_past_label_flags(monkeypatch):
    # default enables solve-point parity balancing, exact past-solve labels, and parity=true
    from core.networks.azresnet import AZResnetConfig
    from core.networks.spec import network_config

    default_spec, default_opts = game.network_options(
        train.make_parser().parse_args([]).net
    )
    default_cfg = network_config(default_spec, 65, **default_opts)
    assert isinstance(default_cfg, AZResnetConfig) and default_cfg.parity is True

    with pytest.raises(BuiltTrainer) as built:
        run_main(
            monkeypatch,
            "--sims",
            "16",
            "--solve-empties",
            "20",
            "--no-solve-balance-parity",
            "--solve-past-labels",
            "outcome",
            "--solve-stop-empties",
            "12:6",
        )
    es = built.value.kwargs["endgame_solve"]
    assert es.balance_parity is False
    assert es.past_labels == "outcome"
    assert es.stop_depths == (12, 6)


def most_solves(cycles, advance_every, searches, empties, start_empties, stop, labels):
    """Brute force: the most solves an environment can add in two epochs of `cycles` cycles,
    playing the moves whose searches are done every `advance_every` cycles, each move's search
    any of `searches`, (cycles, stored) pairs, and its games starting at `start_empties` empty
    squares, as `EndgameSolve.move` adds them (with free slots, balancing parity, any stop
    depth `stop` allows). As the first epoch starts, a game can be in any state, and its move's
    search anywhere."""
    advances = [
        epoch * cycles + advance_every * k
        for epoch in range(2)
        for k in range(1, cycles // advance_every + 1)
    ]
    high, low = stop
    depths = range(low + 1, high + 1) if high > low else [high]
    new_game = (start_empties, False, False, 0)

    @functools.cache
    def after(t, empty, past, passed, depth):
        """The most solves of the moves after one played at cycle `t`."""
        best = 0
        for cost, stored in searches:
            i = bisect.bisect_left(advances, t + cost)
            if i < len(advances):
                best = max(best, play(advances[i], empty, past, passed, depth, stored))
        return best

    def on(t, empty, past, passed, depth):
        """The most solves after a move that doesn't stop the game: it ends early, fills a
        square (the last one ends it), or passes."""
        moves: list[tuple[int, bool, bool, int]] = [new_game]
        if empty > 1:
            moves.append((empty - 1, past, False, depth))
        if not passed:
            moves.append((empty, past, True, depth))
        return max(after(t, *move) for move in moves)

    @functools.cache
    def play(t, empty, past, passed, depth, stored):
        """The most solves of the move played at cycle `t`, and of those after it."""
        if not past and empty > empties:
            return on(t, empty, past, passed, depth)
        best = 0
        for stop_depth in [depth] if past else depths:
            for defer in [False] if past else [False, True]:
                stops = not defer and empty <= stop_depth
                own = stored if labels == "exact" else stops
                solves = int(own) if past else 1 + int(own and (defer or not own))
                rest = (
                    after(t, *new_game)
                    if stops
                    else on(t, empty, True, passed, stop_depth)
                )
                best = max(best, solves + rest)
        return best

    return max(
        play(t, empty, past, passed, depth, stored)
        for t in advances
        for empty in range(1, start_empties + 1)
        for past in (False, True)
        if not past or empty <= empties
        for passed in (False, True)
        for depth in depths
        for _, stored in searches
    )


@pytest.mark.parametrize(
    "cycles, advance_every, cheapest, stored, empties, start_empties",
    [
        # a playout cap: fast and full searches
        (40, 1, 3, 7, 2, 6),
        (45, 4, 3, 7, 2, 6),
        (61, 3, 2, 11, 1, 8),
        # games reach their solve points faster than a full search
        (50, 2, 1, 20, 2, 4),
        # every game starts at its solve point
        (30, 2, 3, 5, 4, 3),
        # no playout cap: every search stored
        (50, 5, 5, 5, 2, 6),
    ],
)
@pytest.mark.parametrize("stop", ["solve point", "taper", "end"])
@pytest.mark.parametrize("labels", ["exact", "outcome"])
def test_solve_slots_hold_the_most_solves_two_epochs_add(
    cycles, advance_every, cheapest, stored, empties, start_empties, stop, labels
):
    stop_empties = {
        "solve point": (empties, empties),
        "taper": (empties, 0),
        "end": (0, 0),
    }[stop]
    searches = [(stored, True)]
    if cheapest < stored:
        searches.append((cheapest, False))
    most = most_solves(
        cycles, advance_every, searches, empties, start_empties, stop_empties, labels
    )
    slots = train.solve_slots(
        cycles, advance_every, cheapest, stored, empties, start_empties,
        stop_empties, labels,
    )  # fmt: skip
    assert most <= slots


def test_a_score_head_trains_on_the_games_margins(monkeypatch):
    with pytest.raises(BuiltTrainer) as built:
        run_main(
            monkeypatch,
            "--net",
            "resnet:1x4,heads=pooled,value_head=wdl,score_head=margin",
            "--score-weight",
            "0.05",
        )
    kwargs = built.value.kwargs
    assert kwargs["score_targets"] is True
    assert kwargs["score_thresholds"] == train.SCORE_THRESHOLDS
    assert kwargs["loss_fn"].keywords == {
        "value_weight": 0.5,
        "score_weight": 0.05,
        "tail_weight": 1.0,
    }
    assert kwargs["nn"].value_head == "wdl"
    assert kwargs["nn"].score_bins == tuple(float(m) for m in range(-64, 65, 2))


def test_a_value_head_alone_stores_no_scores(monkeypatch):
    with pytest.raises(BuiltTrainer) as built:
        run_main(monkeypatch)
    assert built.value.kwargs["score_targets"] is False


def test_zero_value_weight_allowed_with_score_head_and_rejected_without(monkeypatch):
    with pytest.raises(BuiltTrainer) as built:
        run_main(
            monkeypatch,
            "--net",
            "resnet:1x4,heads=pooled,value_head=wdl,score_head=margin",
            "--value-weight",
            "0",
            "--score-weight",
            "0.5",
        )
    assert built.value.kwargs["loss_fn"].keywords == {
        "value_weight": 0.0,
        "score_weight": 0.5,
        "tail_weight": 1.0,
    }
    with pytest.raises(SystemExit):
        run_main(monkeypatch, "--value-weight", "0")
    with pytest.raises(SystemExit):
        run_main(
            monkeypatch,
            "--net",
            "resnet:1x4,heads=pooled,value_head=wdl,score_head=margin",
            "--value-weight",
            "-0.1",
            "--score-weight",
            "0.5",
        )
    with pytest.raises(BuiltTrainer) as built_none:
        run_main(
            monkeypatch,
            "--net",
            "resnet:1x4,heads=pooled,value_head=none,score_head=margin",
            "--value-weight",
            "0",
            "--score-weight",
            "0.5",
        )
    assert built_none.value.kwargs["nn"].value_head == "none"
    assert built_none.value.kwargs["nn"].heads.value_linear is None
    with pytest.raises(SystemExit):
        run_main(
            monkeypatch,
            "--net",
            "resnet:1x4,heads=pooled,value_head=none,score_head=margin",
            "--value-weight",
            "0.25",
            "--score-weight",
            "0.5",
        )


def test_tail_weight_requires_score_head_and_passes_to_loss(monkeypatch):
    with pytest.raises(BuiltTrainer) as built:
        run_main(
            monkeypatch,
            "--net",
            "resnet:1x4,heads=pooled,value_head=wdl,score_head=margin",
            "--score-weight",
            "0.5",
            "--tail-weight",
            "3.0",
        )
    assert built.value.kwargs["loss_fn"].keywords == {
        "value_weight": 0.5,
        "score_weight": 0.5,
        "tail_weight": 3.0,
    }
    with pytest.raises(SystemExit):
        run_main(monkeypatch, "--tail-weight", "3.0")
    with pytest.raises(SystemExit):
        run_main(
            monkeypatch,
            "--net",
            "resnet:1x4,heads=pooled,value_head=wdl,score_head=margin",
            "--tail-weight",
            "0",
        )


@pytest.mark.parametrize("options, exact", [((), False), (("--solve-exact",), True)])
def test_solve_exact_asks_the_solver_for_margins(monkeypatch, options, exact):
    asked = []

    def solve_fn(solver, threads, exact=False):
        asked.append(exact)
        return fake_solve_fn(solver, threads, exact)

    monkeypatch.setattr(train, "Trainer", fake_trainer)
    monkeypatch.setattr(train, "make_solve_fn", solve_fn)
    monkeypatch.setattr(
        sys,
        "argv",
        ["train.py", "--net", "resnet:1x4", "--validate-every", "0", *options],
    )
    with pytest.raises(BuiltTrainer):
        train.main()
    assert asked == [exact]


def test_default_net_and_revive_dead_defaults(monkeypatch):
    from core.networks.azresnet import AZResnetConfig
    from core.networks.spec import network_config

    default_spec, default_opts = game.network_options(
        train.make_parser().parse_args([]).net
    )
    default_cfg = network_config(default_spec, 65, **default_opts)
    assert isinstance(default_cfg, AZResnetConfig)
    assert (default_cfg.num_blocks, default_cfg.num_channels) == (12, 128)
    assert default_cfg.block == "convnext" and default_cfg.layout == "pre"
    assert default_cfg.mlp == "relu_glu" and default_cfg.mlp_hidden == 128
    assert default_cfg.value_head == "none"
    assert default_cfg.score_bins == game.MARGINS
    assert default_cfg.value_attn_queries == 4 and default_cfg.value_phase == 6
    assert default_cfg.stem_extra is not None
    assert default_cfg.value_pool_norm is True
    assert default_cfg.value_pool_norm_eps == 1e-3

    # score-only default net resolves value_weight=0.0 and score_weight=0.50 automatically
    default_args = train.make_parser().parse_args([])
    train.check_args(train.make_parser(), default_args)
    assert (default_args.value_weight, default_args.score_weight) == (0.0, 0.5)
    assert default_args.solve_stop_empties == (14, 12)
    assert default_args.micro_solve_empties == 0

    # omitting value_pool_norm_eps in a spec stays at 1e-5 so older checkpoints load identically
    legacy_cfg = network_config("resnet:2x8,heads=pooled,value_pool_norm=true", 65)
    assert isinstance(legacy_cfg, AZResnetConfig)
    assert legacy_cfg.value_pool_norm_eps == 1e-5

    with pytest.raises(BuiltTrainer) as built:
        run_main(monkeypatch)
    assert built.value.kwargs["revive_dead_every"] == 5

    with pytest.raises(BuiltTrainer) as built:
        run_main(monkeypatch, "--revive-dead-every", "0")
    assert built.value.kwargs["revive_dead_every"] == 0

    with pytest.raises(BuiltTrainer) as built:
        run_main(monkeypatch, "--revive-dead-every", "10")
    assert built.value.kwargs["revive_dead_every"] == 10


def test_forced_playouts_pruned_visits_and_move_temperature_cli(monkeypatch):
    from core.evaluators.mcts.policy_targets import PrunedVisitCounts
    from core.training.exploration import MoveTemperature

    with pytest.raises(BuiltTrainer) as built:
        run_main(
            monkeypatch,
            "--prior-temperature",
            "1.5",
            "--forced-playouts",
            "2.0",
            "--policy-target",
            "pruned-visits",
            "--move-temperature",
            "1.0:0.15:8:8",
        )
    ev = built.value.kwargs["evaluator"]
    assert ev.prior_temperature == 1.5
    assert ev.action_selector.forced_playouts_k == 2.0
    assert isinstance(ev.policy_target, PrunedVisitCounts)
    assert ev.policy_target.selector is ev.action_selector
    assert ev.policy_target.prior_temperature == 1.5
    assert built.value.kwargs["exploration"].temperature == MoveTemperature(
        1.0, 0.15, 8.0, 8
    )
    assert built.value.kwargs["exploration"].num_sampling_moves is None

    # mutually exclusive with explicit --sampling-moves
    with pytest.raises(SystemExit):
        run_main(
            monkeypatch,
            "--move-temperature",
            "1.0:0.15:8:8",
            "--sampling-moves",
            "12",
        )


def test_value_gap_temperature_cli(monkeypatch):
    with pytest.raises(BuiltTrainer) as built:
        run_main(monkeypatch, "--value-gap-temperature", "0.03")
    exploration = built.value.kwargs["exploration"]
    assert exploration.value_gap_temperature == 0.03
    assert exploration.num_sampling_moves is None

    with pytest.raises(BuiltTrainer) as built:
        run_main(
            monkeypatch, "--value-gap-temperature", "0.2", "--sampling-moves", "24"
        )
    exploration = built.value.kwargs["exploration"]
    assert exploration.value_gap_temperature == 0.2
    assert exploration.num_sampling_moves == 24

    with pytest.raises(BuiltTrainer) as built:
        run_main(monkeypatch)
    assert built.value.kwargs["exploration"].num_sampling_moves == 20

    with pytest.raises(SystemExit):
        run_main(
            monkeypatch,
            "--value-gap-temperature",
            "0.03",
            "--move-temperature",
            "1.0:0.15:8:8",
        )


def test_search_value_margin_cli(monkeypatch):
    # Default: WDL search
    with pytest.raises(BuiltTrainer) as built:
        run_main(monkeypatch)
    ev = built.value.kwargs["evaluator"]
    assert ev.terminal_value == "reward"
    assert ev.action_selector.margin_tau is None
    assert ev.eval_fn.__name__ == "eval_fn"

    # Margin search with score_head=margin and --solve-exact
    margin_net = "resnet:1x4,heads=pooled,value_head=wdl,score_head=margin"
    with pytest.raises(BuiltTrainer) as built:
        run_main(
            monkeypatch,
            "--net",
            margin_net,
            "--search-value",
            "margin",
            "--margin-tau",
            "6.0",
            "--solve-exact",
        )
    ev = built.value.kwargs["evaluator"]
    assert ev.terminal_value == "score"
    assert ev.action_selector.margin_tau == 6.0
    assert ev.eval_fn.__name__ == "score_eval_fn"

    # Margin search with --solve-empties off needs no --solve-exact
    with pytest.raises(BuiltTrainer) as built:
        run_main(
            monkeypatch,
            "--net",
            margin_net,
            "--search-value",
            "margin",
            "--solve-empties",
            "off",
        )
    assert built.value.kwargs["evaluator"].terminal_value == "score"

    # Refused without score_head=margin in --net
    with pytest.raises(SystemExit):
        run_main(monkeypatch, "--search-value", "margin", "--solve-exact")

    # Refused with --solve-empties on and no --solve-exact
    with pytest.raises(SystemExit):
        run_main(monkeypatch, "--net", margin_net, "--search-value", "margin")

    # Refused with non-positive --margin-tau
    with pytest.raises(SystemExit):
        run_main(monkeypatch, "--margin-tau", "0")
