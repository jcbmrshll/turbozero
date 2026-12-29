"""The distributed learner's self-play settings are train.py's: the same flags, parsed and checked
the same way, published to actors as the `SearchConfig` and native config they mean."""

import sys

import pytest
from example_modules import load_example

from core.distributed.actor import c_config
from core.distributed.contract import SearchConfig

train, modal_learner, modal_dist = load_example(
    "othello", "train", "modal_learner", "modal_dist"
)

# run #1472's self-play, at the bigger search it continues with
SELFPLAY = [
    *("--sims", "2048", "--playout-cap", "0.25:512", "--sampling-moves", "20"),
    *("--prior-temperature", "1.5", "--dirichlet-alpha", "0.3"),
    *("--dirichlet-epsilon", "0.25", "--standard-starts", "0"),
    *("--solve-empties", "18", "--solve-balance-parity", "--solve-exact"),
]
SHARED = [
    "sims",
    "playout_cap",
    "fpu",
    "root_fpu",
    "sampling_moves",
    "value_gap_temperature",
    "move_temperature",
    "forced_playouts",
    "policy_target",
    "dirichlet_alpha",
    "dirichlet_epsilon",
    "prior_temperature",
    "search_value",
    "margin_tau",
    "standard_starts",
    "solve_empties",
    "solve_stop_empties",
    "solve_balance_parity",
    "solve_past_labels",
    "solve_exact",
]


@pytest.fixture(autouse=True)
def importable_train(monkeypatch):
    # modal_learner imports train.py when it parses (its module stays importable without JAX)
    monkeypatch.setitem(sys.modules, "train", train)


def train_args(*flags):
    parser = train.make_parser()
    args = parser.parse_args(list(flags))
    train.check_args(parser, args)
    return args


def learn_args(*flags):
    return modal_learner.parse_learn_args(
        ["--run-id", "r", "--net", "resnet:2x32", *flags]
    )


@pytest.mark.parametrize("flags", [[], SELFPLAY])
def test_the_learner_parses_train_pys_self_play_flags_as_train_py_does(flags):
    ours, theirs = learn_args(*flags), train_args(*flags)
    assert {k: getattr(ours, k) for k in SHARED} == {
        k: getattr(theirs, k) for k in SHARED
    }


def test_run_1472s_self_play_reaches_the_actors():
    search = modal_learner.search_config(learn_args(*SELFPLAY))

    assert search == SearchConfig(
        sims=2048,
        pcr_prob=0.25,
        pcr_fast_sims=512,
        dirichlet_alpha=0.3,
        dirichlet_epsilon=0.25,
        sampling_moves=20,
        move_temperature=None,
        forced_playouts=0.0,
        policy_target="visits",
        c_init=1.25,
        prior_temperature=1.5,
        fpu="-1",
        root_fpu=None,
        standard_starts=0.0,
        solve_empties=18,
        solve_stop_high=14,
        solve_stop_low=12,
        solve_balance_parity=True,
        solve_past_labels="outcome",
        solve_exact=True,
        micro_solve_empties=12,
    )
    native = c_config(search, 0, None)
    assert (native.sims, native.pcr_prob, native.pcr_fast_sims) == (2048, 0.25, 512)
    assert native.prior_temperature == 1.5
    assert (native.fpu_value, native.fpu_relative, native.has_root_fpu) == (-1.0, 0, 0)
    assert (
        native.solve_empties,
        native.solve_stop_high,
        native.solve_stop_low,
        native.micro_solve_empties,
    ) == (
        18,
        14,
        12,
        12,
    )
    assert (
        native.solve_balance_parity,
        native.solve_past_labels,
        native.solve_exact,
    ) == (
        1,
        0,
        1,
    )
    assert (
        native.has_move_temperature,
        native.forced_playouts_k,
        native.policy_target,
        native.search_value,
        native.margin_tau,
    ) == (
        0,
        0.0,
        0,
        0,
        8.0,
    )


def test_actors_sample_train_pys_default_twenty_moves():
    assert modal_learner.search_config(learn_args()).sampling_moves == 20


def test_exploration_settings_reach_the_actors():
    search = modal_learner.search_config(
        learn_args(
            *("--move-temperature", "0.75:0.15:8:8", "--forced-playouts", "2"),
            *("--policy-target", "pruned-visits", "--fpu", "parent-0.2"),
            *("--root-fpu", "parent", "--solve-empties", "off"),
            *("--search-value", "margin", "--margin-tau", "6.0"),
        )
    )
    assert search.move_temperature == "0.75:0.15:8.0:8"
    assert (search.forced_playouts, search.policy_target) == (2.0, "pruned-visits")
    assert (search.fpu, search.root_fpu) == ("parent-0.2", "parent")
    assert search.solve_empties == 0
    assert (search.search_value, search.margin_tau) == ("margin", 6.0)
    native = c_config(search, 0, None)
    assert native.has_move_temperature == 1 and native.move_temperature_start == 8
    assert (native.fpu_value, native.fpu_relative) == pytest.approx((0.2, 1))
    assert (native.root_fpu_value, native.root_fpu_relative) == (0.0, 1)
    assert (native.search_value, native.margin_tau) == (1, pytest.approx(6.0))


@pytest.mark.parametrize(
    "flags",
    [
        ["--solve-empties", "33"],
        ["--sims", "64", "--playout-cap", "0.25:64"],
        ["--move-temperature", "1:0.15:8", "--sampling-moves", "30"],
        ["--dirichlet-epsilon", "2"],
        ["--value-gap-temperature", "0.2"],
        ["--search-value", "margin", "--solve-empties", "18"],
        ["--margin-tau", "0"],
    ],
)
def test_self_play_the_actors_cant_play_is_refused(flags):
    with pytest.raises(SystemExit):
        learn_args(*flags)


def test_s8r12_starts_reaches_search_config_and_native_config():
    import ctypes

    from core.distributed.actor import CSelfplayConfig

    args = learn_args("--s8r12-starts", "1.0", "--standard-starts", "0")
    search = modal_learner.search_config(args)
    assert search.s8r12_starts == 1.0
    assert search.standard_starts == 0.0
    native = c_config(search, 0, None)
    assert native.s8r12_starts == pytest.approx(1.0)
    assert native.standard_starts == pytest.approx(0.0)
    assert native.num_xot == 0
    assert ctypes.sizeof(CSelfplayConfig) == 168


def test_branch_and_self_play_flags_reach_up():
    spec = modal_dist.RunSpec("r", learner_args=["--net", "resnet:2x32", *SELFPLAY])
    argv = modal_dist.learner_argv(spec)
    assert (
        modal_learner.search_config(modal_learner.parse_learn_args(argv)).sims == 2048
    )
