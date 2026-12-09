"""cpu_search.py's rules and search, against pgx's Othello and core's MCTS, with fake networks."""

import json
import shutil
import sys
import tempfile
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "examples" / "othello"))

pytestmark = pytest.mark.skipif(shutil.which("g++") is None, reason="needs g++")


def fake_eval(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """A network of fixed numbers, different for each position: logits by a hash of the board,
    the value by the lead in discs."""
    weights = np.sin(np.arange(128) * 1.3).astype(np.float32)
    flat = x.reshape(len(x), 128)
    mix = (flat * weights).sum(1, keepdims=True)
    logits = np.sin(mix * np.arange(1, 66, dtype=np.float32)).astype(np.float32)
    values = (flat[:, :64].sum(1) - flat[:, 64:].sum(1)) / 64
    return logits, values.astype(np.float32)


def pgx_me_opp(state) -> tuple[int, int]:
    obs = np.asarray(state.observation)
    bits = 1 << np.arange(64, dtype=np.uint64)
    return (
        int(bits[obs[..., 0].reshape(-1)].sum()),
        int(bits[obs[..., 1].reshape(-1)].sum()),
    )


def test_rules_match_pgx_over_random_games():
    from cpu_search import Search
    from game import env

    step = jax.jit(env.step)
    rng = np.random.default_rng(0)
    for seed in range(6):
        state = env.init(jax.random.PRNGKey(seed))
        search = Search()
        batch = np.empty((1, 2, 8, 8), np.float32)
        while True:
            me, opp, _, terminated = search.position()
            assert (me, opp) == pgx_me_opp(state)
            assert terminated == bool(state.terminated)
            if terminated:
                mover = int(state.current_player)
                assert search.reward() == float(state.rewards[mover])
                break
            # the observation a search evaluates, of the root: its first leaf
            search.begin(1)
            assert search.collect(batch) == 1
            assert np.array_equal(
                batch[0].astype(bool),
                np.moveaxis(np.asarray(state.observation), -1, 0),
            )
            logits, values = fake_eval(batch)
            search.apply(logits, values)
            legal = search.legal()
            assert np.array_equal(legal, np.asarray(state.legal_action_mask))
            action = int(rng.choice(np.flatnonzero(legal)))
            search.play(action)
            state = step(state, jnp.int32(action))


def core_visits(
    sims: int,
    moves: list[int],
    prior_temperature: float | None = None,
    fpu: str = "-1",
    root_fpu: str | None = None,
) -> np.ndarray:
    """The root visits of `core`'s MCTS, after `moves`, with `fake_eval` as its network, at the
    play searches' prior temperature unless given, with first-play urgency `fpu` (`root_fpu` at
    the root)."""
    from game import env, make_test_evaluator, metadata, step_fn

    from core.evaluators.mcts.action_selection import FPU
    from core.evaluators.mcts.policy_targets import VisitCounts

    def eval_callback(state, params, key):
        return jax.pure_callback(
            lambda o: tuple(
                x[0]
                for x in fake_eval(
                    np.moveaxis(np.asarray(o), -1, 0)[None].astype(np.float32)
                )
            ),
            (jnp.zeros(65, jnp.float32), jnp.zeros((), jnp.float32)),
            state.observation,
        )

    fpus = {
        "fpu": FPU.parse(fpu),
        "root_fpu": None if root_fpu is None else FPU.parse(root_fpu),
    }
    evaluator = (
        make_test_evaluator(eval_callback, sims, noise=False, **fpus)
        if prior_temperature is None
        else make_test_evaluator(
            eval_callback,
            sims,
            noise=False,
            prior_temperature=prior_temperature,
            **fpus,
        )
    )
    key = jax.random.PRNGKey(0)
    state = env.init(key)
    for action in moves:
        state = env.step(state, jnp.int32(action))
    tree = evaluator.init(template_embedding=state)
    out = evaluator.evaluate(
        key=key,
        eval_state=tree,
        env_state=state,
        root_metadata=metadata(state),
        params=None,
        env_step_fn=step_fn,
    )
    visits = np.asarray(VisitCounts()(out.eval_state, evaluator.discount))
    return np.round(visits * sims).astype(int)


def test_a_batch_of_one_visits_as_core_does():
    from cpu_search import Search

    moves = [19, 18, 26]
    search = Search()
    for action in moves:
        search.play(action)
    sims = 48
    # a visit for the root's own evaluation, which core counts apart
    search.run(sims + 1, fake_eval)
    assert np.array_equal(search.visits(), core_visits(sims, moves))


@pytest.mark.parametrize("temperature", [0.8, 1.0, 1.6])
def test_a_prior_temperature_visits_as_cores_does(temperature):
    from cpu_search import Search, SearchSettings

    moves = [19, 18, 26]
    search = Search(SearchSettings(prior_temperature=temperature))
    for action in moves:
        search.play(action)
    sims = 48
    search.run(sims + 1, fake_eval)
    visits = core_visits(sims, moves, temperature)
    assert np.array_equal(search.visits(), visits)
    # and not as at the default
    assert not np.array_equal(visits, core_visits(sims, moves))


FPUS = [("0", None), ("parent", None), ("parent-0.2", None), ("parent-0.2", "parent")]


@pytest.mark.parametrize("fpu, root_fpu", FPUS)
def test_a_first_play_urgency_visits_as_cores_does(fpu, root_fpu):
    from cpu_search import Search, SearchSettings

    # far enough in for a dozen moves, which a loss's FPU leaves some of unvisited
    moves = [37, 45, 53, 38, 46, 54, 55, 20, 21, 47]
    sims = 200
    search = Search(SearchSettings(fpu=fpu, root_fpu=root_fpu))
    for action in moves:
        search.play(action)
    search.run(sims + 1, fake_eval)
    visits = core_visits(sims, moves, fpu=fpu, root_fpu=root_fpu)
    assert np.array_equal(search.visits(), visits)
    # and not as with a loss's
    assert not np.array_equal(visits, core_visits(sims, moves))


@pytest.mark.parametrize(
    "text", ["-1", "0", "0.5", "parent", "parent-0.2", "parent+0.1"]
)
def test_fpus_parse_as_cores_do(text):
    from cpu_search import parse_fpu

    from core.evaluators.mcts.action_selection import FPU

    fpu = FPU.parse(text)
    assert parse_fpu(text) == (fpu.value, fpu.relative)


def test_a_player_parses_its_fpus():
    from cpu_match import Player

    player = Player.parse("visits=10,fpu=parent-0.2,root_fpu=parent", "n", "f32")
    assert (player.settings.fpu, player.settings.root_fpu) == ("parent-0.2", "parent")
    assert Player.parse("visits=10", "n", "f32").settings.fpu == "-1"


def test_every_play_search_defaults_to_the_same_prior_temperature():
    from cpu_search import SearchSettings
    from eval_players import OPTIONS
    from game import PLAY_PRIOR_TEMPERATURE

    assert SearchSettings().prior_temperature == PLAY_PRIOR_TEMPERATURE
    assert {o["prior_temperature"][1] for o in OPTIONS.values()} == {
        PLAY_PRIOR_TEMPERATURE
    }


def test_a_prior_temperature_is_positive():
    from cpu_search import SearchSettings

    with pytest.raises(ValueError, match="prior_temperature"):
        SearchSettings(prior_temperature=0.0)


def test_reused_evaluations_search_as_core_does():
    from cpu_search import Search, SearchSettings

    # deep enough that the searches below reach positions by more than one order of moves
    moves = [37, 45, 53, 38, 46, 54, 55, 20, 21, 47]
    sims = 400
    searches = {}
    for reuse in (True, False):
        search = Search(SearchSettings(reuse=reuse))
        for action in moves:
            search.play(action)
        search.run(sims + 1, fake_eval)
        searches[reuse] = search
    assert searches[True].reused() > 0
    assert searches[False].reused() == 0
    assert np.array_equal(searches[True].visits(), core_visits(sims, moves))
    assert np.array_equal(searches[False].visits(), searches[True].visits())


def test_a_game_searched_a_leaf_at_a_time_evaluates_no_position_twice():
    from cpu_search import Search

    seen = set()

    def recording(x):
        for row in x:
            key = row.tobytes()
            assert key not in seen
            seen.add(key)
        return fake_eval(x)

    search = Search()
    while not search.terminated() and search.total_visits() < 6000:
        search.run(300, recording)
        search.play(search.best_action())
    assert search.reused() > 0
    assert len(seen) + search.reused() <= search.total_visits()


@pytest.mark.parametrize("fpu", ["-1", "parent-0.2"])
@pytest.mark.parametrize("mode", ["loss", "draw", "visit"])
def test_batches_keep_the_tree_consistent(mode, fpu):
    from cpu_search import Search, SearchSettings

    search = Search(SearchSettings(batch=8, virtual_loss=mode, fpu=fpu))
    search.run(200, fake_eval)
    assert search.visits().sum() == 199
    assert search.total_visits() == 200
    # nothing's left in flight: a batch of one now sees only real visits
    action = search.best_action()
    assert search.legal()[action]
    search.play(action)
    search.run(40, fake_eval)
    assert search.visits().sum() >= 39


def test_a_batch_steers_apart():
    from cpu_search import Search, SearchSettings

    # the root, then 8 traversals that can't all go down one path
    search = Search(SearchSettings(batch=8))
    batch = np.empty((8, 2, 8, 8), np.float32)
    search.begin(9)
    assert search.collect(batch) == 1
    search.apply(*fake_eval(batch[:1]))
    count = search.collect(batch)
    assert count > 1
    assert len({row.tobytes() for row in batch[:count]}) == count


def test_a_short_batch_still_finishes():
    from cpu_search import Search, SearchSettings

    search = Search(SearchSettings(batch=64, max_collisions=0))
    search.run(300, fake_eval)
    assert search.total_visits() == 300
    assert search.collisions() > 0


def game_positions(count: int, seed: int) -> list[tuple[int, int]]:
    """(me, opp) of `count` positions along a random game's opening and middle game."""
    from cpu_search import Search

    rng = np.random.default_rng(seed)
    search, positions = Search(), []
    while len(positions) < count and not search.terminated():
        me, opp, _, _ = search.position()
        if search.num_legal() > 1:
            positions.append((me, opp))
        search.play(int(rng.choice(np.flatnonzero(search.legal()))))
    return positions


@pytest.mark.parametrize(("batch", "mode"), [(1, "loss"), (8, "loss"), (8, "visit")])
def test_descend_plays_the_same_move_and_spends_the_rest_under_it(batch, mode):
    from cpu_search import Search, SearchSettings

    visits, descended = 300, 0
    for me, opp in game_positions(12, seed=batch):
        searches = {}
        for descend in (0, 1):
            search = Search(
                SearchSettings(batch=batch, virtual_loss=mode, descend=descend)
            )
            search.set_position(me, opp)
            search.run(visits, fake_eval)
            searches[descend] = search
        off, on = searches[0], searches[1]
        action = off.best_action()
        assert on.best_action() == action
        assert on.total_visits() == off.total_visits() == visits
        # the two searches are the same until the move is decided; then only it gains
        others = np.arange(65) != action
        assert np.all(on.visits()[others] <= off.visits()[others])
        assert on.visits()[action] - off.visits()[action] == (
            off.visits()[others].sum() - on.visits()[others].sum()
        )
        assert off.descended() == 0
        descended += on.descended()
        # and the next search starts from more
        off.play(action)
        on.play(action)
        assert on.visits().sum() >= off.visits().sum()
    assert descended > 0


def test_descend_does_nothing_on_a_clock():
    from cpu_search import Search, SearchSettings

    search = Search(SearchSettings(batch=8, descend=2))
    batch = np.empty((8, 2, 8, 8), np.float32)
    search.begin(1 << 30)
    for _ in range(100):
        count = search.collect(batch)
        search.apply(*fake_eval(batch[:count]))
    assert search.total_visits() > 500
    assert search.descended() == search.descended_deeper() == 0


def test_a_player_parses_descend():
    from cpu_match import Player
    from cpu_search import SearchSettings

    assert Player.parse("visits=10,descend=2", "n", "f32").settings.descend == 2
    assert Player.parse("visits=10", "n", "f32").settings.descend == 0
    with pytest.raises(ValueError, match="descend"):
        SearchSettings(descend=3)


def sharp_eval(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """`fake_eval` with a sharper prior, as a trained network's: trees deep enough that our
    moves a turn on get decided."""
    logits, values = fake_eval(x)
    return 8 * logits, values


def descend_game(descend: int, visits: int, moves: int, solved_from: int = 0):
    """A game against itself from the start, `visits` a move by `sharp_eval`: each search, and
    the search before it."""
    from cpu_search import Search, SearchSettings

    search = Search(SearchSettings(descend=descend))
    search.set_solved_from(solved_from)
    for _ in range(moves):
        if search.terminated():
            break
        before = search.clone()
        search.run(visits, sharp_eval)
        yield before, search
        search.play(search.best_action())


def test_recursive_descend_decides_the_root_as_root_descend_does():
    for before, search in descend_game(2, 300, 16):
        root = before.clone(descend=1)
        root.run(300, sharp_eval)
        # the same search until the root is decided; then only what's under its move differs
        action = root.best_action()
        assert search.best_action() == action
        others = np.arange(65) != action
        assert np.array_equal(search.visits()[others], root.visits()[others])


def test_recursive_descend_takes_only_moves_the_searches_to_come_keep():
    visits, deeper = 200, 0
    for before, search in descend_game(2, visits, 30):
        deeper = search.descended_deeper()
        # a move of ours a turn on that leads by more than a whole search, as one the rule took
        # must, is the move the next search plays, whatever the opponent's reply
        action = search.best_action()
        child = search.clone()
        child.play(action)
        if child.terminated():
            continue
        for reply in np.flatnonzero(child.legal()):
            grandchild = child.clone()
            grandchild.play(int(reply))
            counts = grandchild.visits()
            if grandchild.terminated() or counts.sum() == 0:
                continue
            top = int(np.argmax(counts))
            if counts[top] - np.delete(counts, top).max() > visits:
                grandchild.run(visits, sharp_eval)
                assert grandchild.best_action() == top
    assert deeper > 0


def test_recursive_descend_leaves_positions_the_player_solves():
    *_, (_, solving) = descend_game(2, 200, 30, solved_from=60)
    *_, (_, searching) = descend_game(2, 200, 30)
    assert solving.descended() > 0 and solving.descended_deeper() == 0
    assert searching.descended_deeper() > 0


def symmetry_tables() -> dict[int, np.ndarray]:
    """For each of the search's symmetries, (65) where each action goes, worked out by hand from
    what it does: 1 swaps rows and columns, 2 reverses the rows, 4 the columns."""
    tables = {}
    for symmetry in range(8):
        table = np.arange(65)
        for action in range(64):
            row, column = action // 8, action % 8
            if symmetry & 1:
                row, column = column, row
            if symmetry & 2:
                row = 7 - row
            if symmetry & 4:
                column = 7 - column
            table[action] = row * 8 + column
        tables[symmetry] = table
    return tables


def test_each_symmetry_maps_squares_and_undoes_with_its_inverse():
    from cpu_search import LIB, PASS

    tables = symmetry_tables()
    rng = np.random.default_rng(0)
    boards = [int(x) for x in rng.integers(0, 2**63, 50, dtype=np.uint64)]
    for symmetry, table in tables.items():
        for action in range(65):
            assert LIB.search_symmetric_action(action, symmetry) == table[action]
        assert LIB.search_symmetric_action(PASS, symmetry) == PASS
        # discs go where their squares do
        for action in range(64):
            assert LIB.search_symmetric_bits(1 << action, symmetry) == (
                1 << int(table[action])
            )
        # some symmetry undoes it, on whole boards too
        inverses = [
            other
            for other, back in tables.items()
            if np.array_equal(back[table], np.arange(65))
        ]
        assert len(inverses) == 1
        for board in boards:
            shown = LIB.search_symmetric_bits(board, symmetry)
            assert LIB.search_symmetric_bits(shown, inverses[0]) == board


def test_the_symmetries_are_those_training_uses():
    from game import make_symmetry_transform_fn

    from core.memory.replay_memory import BaseExperience

    actions = jnp.arange(65)
    experience = BaseExperience(
        reward=jnp.zeros(2),
        policy_weights=actions,
        policy_mask=actions,
        observation_nn=jnp.zeros((8, 8, 2)),
        cur_player_id=jnp.zeros(1),
        search_value=jnp.zeros(1),
    )
    training = set()
    for transpose in (False, True):
        for quarter_turns in range(4):
            transform = make_symmetry_transform_fn(quarter_turns, transpose)
            training.add(np.asarray(transform(experience).policy_weights).tobytes())
    assert training == {
        table.astype(np.asarray(actions).dtype).tobytes()
        for table in symmetry_tables().values()
    }


def board_planes(me: int, opp: int) -> np.ndarray:
    bits = 1 << np.arange(64, dtype=np.uint64)
    planes = [(int(x) & bits) > 0 for x in (me, opp)]
    return np.stack(planes).reshape(2, 8, 8).astype(np.float32)


def shown_symmetry(view: np.ndarray, me: int, opp: int) -> int:
    """Which symmetry an observation is of a position with no symmetry of its own."""
    from cpu_search import LIB

    found = [
        symmetry
        for symmetry in range(8)
        if np.array_equal(
            view,
            board_planes(
                LIB.search_symmetric_bits(me, symmetry),
                LIB.search_symmetric_bits(opp, symmetry),
            ),
        )
    ]
    assert len(found) == 1
    return found[0]


# a position with no symmetry of its own and several legal moves
UNSYMMETRIC = [19, 18, 26, 34]


def unsymmetric_search(seed: int, batch: int = 1):
    from cpu_search import Search, SearchSettings

    search = Search(SearchSettings(batch=batch, random_symmetry=True), seed)
    for action in UNSYMMETRIC:
        search.play(action)
    return search


def test_the_policy_reaches_the_edges_of_the_real_squares():
    tables = symmetry_tables()
    probe = unsymmetric_search(0)
    me, opp, _, _ = probe.position()
    targets = np.flatnonzero(probe.legal())
    assert len(targets) > 1
    seen = set()

    def favouring(target: int):
        def favour_target(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            # a network that sees through the symmetry: a high logit where the target is shown
            symmetry = shown_symmetry(x[0], me, opp)
            seen.add(symmetry)
            logits = np.zeros((1, 65), np.float32)
            logits[0, tables[symmetry][target]] = 10
            return logits, np.zeros(1, np.float32)

        return favour_target

    for seed, target in enumerate(np.tile(targets, 16)):
        search = unsymmetric_search(seed)
        # the root's evaluation, then one traversal, down the edge of highest prior
        search.run(1, favouring(int(target)))
        search.run(1, fake_eval)
        visits = search.visits()
        assert visits[target] == 1 and visits.sum() == 1
    assert seen == set(range(8))


def test_a_position_with_only_a_pass_searches_under_any_symmetry():
    from cpu_search import PASS, Search, SearchSettings

    # a random game up to a position with only a pass to play
    rng = np.random.default_rng(1)
    moves: list[int] = []
    for _ in range(200):
        replay = Search()
        moves = []
        while not replay.terminated() and not replay.legal()[PASS]:
            action = int(rng.choice(np.flatnonzero(replay.legal())))
            moves.append(action)
            replay.play(action)
        if not replay.terminated():
            break
    for seed in range(16):
        search = Search(SearchSettings(random_symmetry=True), seed)
        for action in moves:
            search.play(action)
        assert search.legal()[PASS]
        search.run(2, fake_eval)
        assert search.visits()[PASS] == 1


def equivariant_eval(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """A network no symmetry changes: logits depend on each square's distance from the board's
    centre and the discs around it, the value on the lead in discs."""
    me, opp = x[:, 0], x[:, 1]
    padded = np.pad(me - 0.7 * opp, ((0, 0), (1, 1), (1, 1)))
    around = sum(
        padded[:, 1 + dr : (9 + dr), 1 + dc : (9 + dc)]
        for dr in (-1, 0, 1)
        for dc in (-1, 0, 1)
    )
    centre = np.abs(np.arange(8) - 3.5)
    distance = centre[None, :] ** 2 + centre[:, None] ** 2
    logits = 0.7 * around + 0.13 * distance[None] * (1 + me.sum((1, 2), keepdims=True))
    logits = np.concatenate([logits.reshape(len(x), 64), np.zeros((len(x), 1))], 1)
    values = np.tanh((me.sum((1, 2)) - opp.sum((1, 2))) * 0.1 + 0.02)
    return logits.astype(np.float32), values.astype(np.float32)


@pytest.mark.parametrize("batch", [1, 8])
def test_a_network_no_symmetry_changes_searches_the_same_tree(batch):
    from cpu_search import Search, SearchSettings

    plain = Search(SearchSettings(batch=batch))
    shown = Search(SearchSettings(batch=batch, random_symmetry=True), seed=3)
    for search in (plain, shown):
        for action in UNSYMMETRIC:
            search.play(action)
        search.run(400, equivariant_eval)
    assert np.array_equal(plain.visits(), shown.visits())
    assert plain.root_q() == pytest.approx(shown.root_q(), abs=1e-5)


def test_a_seed_replays_a_search_and_another_changes_it():
    def visits(seed: int) -> np.ndarray:
        search = unsymmetric_search(seed, batch=4)
        search.run(300, fake_eval)
        return search.visits()

    assert np.array_equal(visits(5), visits(5))
    assert any(not np.array_equal(visits(5), visits(seed)) for seed in (6, 7, 8))


def test_symmetries_are_drawn_evenly():
    from collections import Counter

    probe = unsymmetric_search(0)
    me, opp, _, _ = probe.position()
    counts: Counter[int] = Counter()
    batch = np.empty((1, 2, 8, 8), np.float32)
    for seed in range(800):
        search = unsymmetric_search(seed)
        search.begin(1)
        assert search.collect(batch) == 1
        counts[shown_symmetry(batch[0], me, opp)] += 1
    assert set(counts) == set(range(8))
    assert all(60 <= count <= 140 for count in counts.values())


def test_a_player_parses_random_symmetry():
    from cpu_match import Player

    def settings(spec: str):
        return Player.parse(spec, "net", "bf16").settings

    assert not settings("visits=10").random_symmetry
    assert settings("visits=10,random_symmetry=1").random_symmetry
    assert settings("visits=10").prior_temperature == 2.0
    assert settings("visits=10,prior_temperature=1.6").prior_temperature == 1.6


@pytest.mark.parametrize(
    "norm",
    [
        "batch",
        "layer",
        "group",
        "rms",
        "channel",
        "fixed",
        "ws",
        *(f"{norm},layout=pre" for norm in ("batch", "layer", "channel", "rms")),
        # ConvNeXt blocks: BatchNorm folded into the ray filters and after the stem, expand and
        # project (the default), or other normalizations after them
        "batch,layout=pre,block=convnext,dw_taps=rays",
        "layer,layout=pre,block=convnext,dw_kernel=3,expand=3",
        # and without normalizations after the stem, expand and project
        "batch,layout=pre,block=convnext,dw_kernel=3,stem_norm=false,expand_norm=false,project_norm=false",
        # gated scans along the rays, a gate to each channel or to several, of other lengths (with
        # one step there's nothing between to gate), and with another normalization
        "batch,layout=pre,block=convnext,expand=2,scan=rays",
        "batch,layout=pre,block=convnext,expand=2,scan=rays,scan_gates=1,scan_length=3",
        "batch,layout=pre,block=convnext,expand=2,scan=rays,scan_gates=2,scan_length=1",
        "layer,layout=pre,block=convnext,scan=rays,scan_gates=4,scan_length=5",
    ],
)
def test_export_matches_the_network(norm):
    import equinox as eqx
    from cpu_search import openvino_eval, ort_eval, ort_session
    from export_onnx import to_onnx
    from game import make_network

    from core.networks.utils import apply_nn

    network, state = make_network(
        "resnet:2x8,pool_every=2,heads=pooled,pool_channels=4,head_channels=4,"
        f"norm={norm},norm_groups=2"
    )
    # random scales and offsets in the normalizations, and every weight nonzero (the
    # pre-activation branches start at zero), so that they're all checked
    rng = np.random.default_rng(1)
    params, static = eqx.partition(network, eqx.is_inexact_array)
    params = jax.tree.map(
        lambda x: (
            x
            + (0.3 if x.ndim == 1 else 0.05) * rng.normal(size=x.shape).astype(x.dtype)
        ),
        params,
    )
    model = eqx.nn.inference_mode(eqx.combine(params, static))
    x = np.random.default_rng(0).random((5, 8, 8, 2)) < 0.3
    (logits, values), _ = apply_nn(model, state, jnp.asarray(x, jnp.float32))
    graph = to_onnx(model, state).SerializeToString()
    channels_first = np.moveaxis(x, -1, 1).astype(np.float32)
    for evaluate in (
        ort_eval(ort_session(graph, 1)),
        openvino_eval(graph, 1, "f32"),
        openvino_eval(graph, 2, "f32"),
    ):
        got_logits, got_values = evaluate(channels_first)
        np.testing.assert_allclose(got_logits, np.asarray(logits), atol=1e-5)
        np.testing.assert_allclose(got_values, np.asarray(values)[:, 0], atol=1e-5)


def test_export_takes_a_gated_scan_along_any_lines():
    from cpu_search import openvino_eval, ort_eval, ort_session
    from export_onnx import to_onnx
    from gated_scan import scan_mixer

    from core.networks.azresnet import AZResnetConfig
    from core.networks.spec import make_network
    from core.networks.utils import apply_nn

    # steps that jump, one leaving the board sooner than its opposite, and longer than the board
    config = AZResnetConfig(
        policy_head_out_size=65,
        num_blocks=2,
        num_channels=8,
        block="convnext",
        layout="pre",
        heads="pooled",
        head_channels=4,
        mixer=scan_mixer(((1, 2), (-3, 0), (0, 1)), length=9, gates=2),
    )
    model, state = perturbed(*make_network(config, (8, 8, 2), jax.random.PRNGKey(0)))
    x = (np.random.default_rng(0).random((5, 2, 8, 8)) < 0.3).astype(np.float32)
    (logits, values), _ = apply_nn(model, state, jnp.moveaxis(x, 1, -1))
    graph = to_onnx(model, state).SerializeToString()
    for evaluate in (ort_eval(ort_session(graph, 1)), openvino_eval(graph, 1, "f32")):
        got_logits, got_values = evaluate(x)
        np.testing.assert_allclose(got_logits, np.asarray(logits), atol=1e-5)
        np.testing.assert_allclose(got_values, np.asarray(values)[:, 0], atol=1e-5)


def test_a_gated_scans_bf16_stays_close_to_f32():
    from cpu_search import openvino_eval
    from export_onnx import to_onnx

    graph = to_onnx(
        *random_network(
            "resnet:2x8,heads=pooled,head_channels=4,layout=pre,block=convnext,scan=rays"
        )
    ).SerializeToString()
    x = (np.random.default_rng(0).random((16, 2, 8, 8)) < 0.3).astype(np.float32)
    logits, values = openvino_eval(graph, 1, "bf16")(x)
    f32_logits, f32_values = openvino_eval(graph, 1, "f32")(x)
    np.testing.assert_allclose(logits, f32_logits, atol=0.1)
    np.testing.assert_allclose(values, f32_values, atol=0.05)


def test_an_arm_names_a_quantized_model_and_a_precision():
    from cpu_match import model_and_precision

    path, precision = model_and_precision("net", "int8-a_b")
    assert isinstance(path, str) and path.endswith("net-a_b.xml")
    assert precision == "f32"
    assert model_and_precision("net", "int8-a_b-bf16")[1] == "bf16"


@pytest.mark.parametrize("norm", ["batch", "layer"])
def test_float_heads_stay_unquantized_and_follow_the_network(norm):
    import equinox as eqx
    import openvino as ov
    from cpu_search import openvino_eval
    from export_onnx import to_onnx
    from game import make_network
    from quantize import BEST, quantize_graph

    network, state = make_network(
        "resnet:2x8,pool_every=2,heads=pooled,pool_channels=4,head_channels=4,"
        f"norm={norm}"
    )
    graph = to_onnx(eqx.nn.inference_mode(network), state).SerializeToString()
    x = (np.random.default_rng(0).random((64, 2, 8, 8)) < 0.3).astype(np.float32)
    quantized = quantize_graph(graph, BEST, x)

    def fake_quantizes(model) -> int:
        return sum(op.get_type_name() == "FakeQuantize" for op in model.get_ops())

    trunk_only = fake_quantizes(quantized)
    assert (
        0
        < trunk_only
        < fake_quantizes(quantize_graph(graph, "performance_leaves_minmax", x))
    )
    with tempfile.TemporaryDirectory() as d:
        ov.save_model(quantized, f"{d}/q.xml", compress_to_fp16=False)
        logits, values = openvino_eval(f"{d}/q.xml", 1, "f32")(x)
    reference_logits, reference_values = openvino_eval(graph, 1, "f32")(x)
    assert logits.shape == reference_logits.shape
    np.testing.assert_allclose(values, reference_values, atol=0.2)


def test_legal_squares_match_the_search():
    from cpu_search import Search
    from fidelity import legal_squares

    rng = np.random.default_rng(0)
    search = Search()
    batch = np.empty((1, 2, 8, 8), np.float32)
    while not search.terminated():
        search.begin(1)
        search.collect(batch)
        search.apply(*fake_eval(batch))
        legal = search.legal()
        if not legal[64]:
            assert np.array_equal(legal_squares(batch)[0], legal[:64])
        search.play(int(rng.choice(np.flatnonzero(legal))))


def test_move_budget_shares_the_clock():
    from cpu_match import move_budget

    assert move_budget(10, 40) == pytest.approx(0.95 * 10 / 20)
    assert move_budget(10, 1) == pytest.approx(9.5)
    # a taper moves time to the moves before it
    assert move_budget(10, 40, taper=24) > move_budget(10, 40)
    assert move_budget(10, 10, taper=24) == pytest.approx(
        0.95 * 10 * 100 / (100 + 64 + 36 + 16 + 4)
    )


def test_searches_that_stop_when_decided_plan_on_what_they_use():
    from clock_match import play_game
    from cpu_match import NetPlayer, expected_use
    from cpu_search import SearchSettings
    from xot import XOT_PATH, load_xot

    assert expected_use([]) == 0.5
    assert expected_use([0.2, 0.2]) == pytest.approx(0.35)
    assert expected_use([0.0] * 20) == 0.25
    stopping = NetPlayer(SearchSettings(batch=2), fake_eval, stop_decided=True)
    plain = NetPlayer(SearchSettings(batch=2), fake_eval, seed=1)
    game = play_game(stopping, plain, load_xot(XOT_PATH)[0], 1.0)
    assert game.flagged is None and max(game.seconds) < 1.0
    assert len(stopping.used) > 5 and all(0 <= u <= 1 for u in stopping.used)


def test_a_planned_solve_takes_its_moves_and_reserve_out_of_the_budget():
    from cpu_match import Solving, move_budget

    # 40 empties to a solve from 24: 8 moves share the clock less the reserve
    assert move_budget(10, 40, solve_from=24, reserve=2) == pytest.approx(0.95 * 8 / 8)
    # at or past the solve (it gave up): the moves to the end share all that's left
    assert move_budget(10, 24, solve_from=24, reserve=2) == move_budget(10, 24)
    solving = Solving(empties=24, threads=8, cost_at_24=0.2)
    assert solving.cost(22) == pytest.approx(0.05)
    assert Solving(empties=24, threads=4, cost_at_24=0.2).cost(24) == pytest.approx(0.4)
    # the most empties whose solve fits a quarter of the game's clock, no more than asked for
    assert solving.depth(10) == 24
    assert solving.depth(0.4) == 23
    assert solving.depth(1e-9) == 0


def late_position(empties: int, seed: int = 0) -> tuple[int, int]:
    """A random game's position (the mover's discs, the other's) with at most `empties` empty
    squares, its mover with two moves or more."""
    from cpu_search import Search

    rng = np.random.default_rng(seed)
    while True:
        search = Search()
        while not search.terminated():
            me, opp, _, _ = search.position()
            if 64 - (me | opp).bit_count() <= empties and search.num_legal() > 1:
                return me, opp
            search.play(int(rng.choice(np.flatnonzero(search.legal()))))


def test_a_solve_given_up_leaves_the_rest_of_the_clock_to_search(monkeypatch):
    """Past the planned solve (it gave up), nothing is kept for it: the move is searched on the
    clock left, even one shorter than the solve's reserve."""
    import cpu_match
    from cpu_match import NetPlayer, Solving, expected_use, move_budget
    from cpu_search import Search, SearchSettings

    budgets = []
    real_timed_move = cpu_match.timed_move

    def timed_move(search, seconds, *args, **kwargs):
        budgets.append(seconds)
        return real_timed_move(search, seconds, *args, **kwargs)

    monkeypatch.setattr(cpu_match, "timed_move", timed_move)
    solving = Solving(empties=20, exact=False)
    player = NetPlayer(
        SearchSettings(batch=2), fake_eval, solving=solving, stop_decided=True
    )
    monkeypatch.setattr(player, "solve", lambda *args: None)
    me, opp = late_position(18)
    player.set_position(me, opp, "b")
    player.solve_from = 20
    empties = 64 - (me | opp).bit_count()
    # less on the clock than the solve's reserve
    assert solving.kept(20, 1.0) > 1.0
    move = player.move("b", 1.0)
    assert budgets == [
        pytest.approx(min(move_budget(1.0, empties) / expected_use([]), 0.95), rel=1e-3)
    ]
    assert player.search.total_visits() > 0
    position = Search()
    position.set_position(me, opp)
    assert position.legal()[move]


def test_net_players_play_a_game_through_the_clock_driver():
    from clock_match import play_game
    from cpu_match import NetPlayer
    from cpu_search import SearchSettings
    from xot import XOT_PATH, load_xot

    black = NetPlayer(SearchSettings(batch=4, random_symmetry=True), fake_eval, seed=1)
    white = NetPlayer(SearchSettings(batch=1), fake_eval)
    game = play_game(black, white, load_xot(XOT_PATH)[0], 1.0)
    assert game.flagged is None
    assert max(game.seconds) < 1.0


def test_a_net_player_passes_when_the_game_does():
    from cpu_match import NetPlayer
    from cpu_search import PASS, Search, SearchSettings

    # a random game up to its first pass that doesn't end it
    rng = np.random.default_rng(0)
    moves = []
    passed = False
    for _ in range(200):
        replay = Search()
        moves = []
        while not replay.terminated():
            action = int(rng.choice(np.flatnonzero(replay.legal())))
            moves.append(action)
            replay.play(action)
            if action == PASS:
                passed = not replay.terminated()
                break
        if passed:
            break
    assert passed
    player = NetPlayer(SearchSettings(), fake_eval)
    color = "b"
    for action in moves:
        if action != PASS:
            # the driver says nothing of a pass: the next mover's color shows it
            player.play(color, action)
        color = "w" if color == "b" else "b"
    # the side to move after the pass is the one that moved last
    assert player.to_move != color
    player.move(color, 0.01)
    me, opp, _, _ = player.search.position()
    assert (me | opp).bit_count() == 4 + sum(m != PASS for m in moves) + 1


def test_a_net_player_records_its_searched_roots_only_when_asked():
    from cpu_match import NetPlayer
    from cpu_search import SearchSettings

    def root(temperature: float, record: bool) -> dict:
        player = NetPlayer(
            SearchSettings(prior_temperature=temperature),
            fake_eval,
            visits=40,
            record_search=record,
        )
        legal = np.flatnonzero(player.search.legal()).tolist()
        player.move("b", 1.0)
        info = player.info()
        assert info is not None
        if record:
            assert info["actions"] == legal
        return info

    assert set(root(2.0, False)) == {"q", "visits", "added"}
    flat, sharp = root(2.0, True), root(1.0, True)
    assert sum(flat["counts"]) == flat["visits"]
    assert sum(flat["priors"]) == pytest.approx(1, abs=1e-5)
    # the priors as the search used them: the network's own, at the temperature
    tempered = np.array(sharp["priors"]) ** 0.5
    assert flat["priors"] == pytest.approx(tempered / tempered.sum(), rel=1e-4)


@pytest.fixture(scope="module")
def tiny_model(tmp_path_factory):
    """A small random network's ONNX graph, on disk, as an `Engine` reads it."""
    import equinox as eqx
    from export_onnx import to_onnx
    from game import make_network

    network, state = make_network(
        "resnet:2x8,pool_every=2,heads=pooled,pool_channels=4,head_channels=4"
    )
    params, static = eqx.partition(network, eqx.is_inexact_array)
    rng = np.random.default_rng(2)
    params = jax.tree.map(
        lambda x: x + 0.3 * rng.normal(size=x.shape).astype(x.dtype), params
    )
    model = eqx.nn.inference_mode(eqx.combine(params, static))
    path = tmp_path_factory.mktemp("engine") / "tiny.onnx"
    path.write_bytes(to_onnx(model, state).SerializeToString())
    return str(path)


def test_an_engine_of_one_worker_searches_as_a_batch_of_one(tiny_model):
    from cpu_search import Engine, Search, openvino_eval

    reference, native = Search(), Search()
    for search in (reference, native):
        for action in (19, 18, 26):
            search.play(action)
    reference.run(300, openvino_eval(tiny_model, 1, "f32"))
    Engine.openvino(tiny_model, 1, 1).search(native, visits=300)
    assert np.array_equal(native.visits(), reference.visits())
    assert native.total_visits() == reference.total_visits() == 300


@pytest.mark.parametrize("mode", ["loss", "visit"])
def test_workers_visit_exactly_and_leave_nothing_in_flight(tiny_model, mode):
    from cpu_search import Engine, Search, SearchSettings

    engine = Engine.openvino(tiny_model, 3, 4)
    search = Search(SearchSettings(batch=4, virtual_loss=mode))
    leaves = engine.search(search, visits=500)
    assert search.total_visits() == 500
    assert search.visits().sum() == 499
    assert 0 < leaves <= 500
    # the tree carries on as a sequential search would see it
    search.play(search.best_action())
    before = search.total_visits()
    engine.search(search, visits=100)
    assert search.total_visits() == before + 100
    stats = engine.stats()
    assert stats["calls"] > 0 and stats["leaves"] >= leaves


@pytest.mark.parametrize(
    "settings",
    [
        {"batch": 1, "virtual_loss": "visit"},
        {"batch": 2, "virtual_loss": "loss", "random_symmetry": True},
        {"batch": 1, "virtual_loss": "draw", "reuse": False, "descend": 2},
        {"batch": 2, "virtual_loss": "loss", "fpu": "parent-0.2", "root_fpu": "parent"},
    ],
)
def test_many_workers_lose_no_visit_and_leave_nothing_in_flight(tiny_model, settings):
    # the workers share the tree with no lock over it: whatever their interleaving, every visit is
    # counted once at each node and edge it took, and each virtual visit is taken back
    from cpu_search import Engine, Search, SearchSettings

    engine = Engine.openvino(tiny_model, 8, settings["batch"])
    search = Search(SearchSettings(**settings), seed=3)
    for move in range(4):
        before = search.total_visits()
        engine.search(search, visits=3000)
        assert search.total_visits() == before + 3000
        audit = search.audit()
        assert audit["checked"] > 1000
        assert (audit["uneven"], audit["flying"], audit["unevaluated"]) == (0, 0, 0)
        assert audit["gap"] < 1e-2
        search.play(search.best_action())
    # and on a clock, stopped with batches in flight
    engine.search(search, seconds=0.2)
    audit = search.audit()
    assert (audit["uneven"], audit["flying"], audit["unevaluated"]) == (0, 0, 0)


def test_an_audit_finds_a_tree_whose_visits_dont_add_up(tiny_model):
    from cpu_search import Search, openvino_eval

    search = Search()
    search.run(200, openvino_eval(tiny_model, 1, "f32"))
    assert search.audit()["uneven"] == 0
    # a batch collected and not applied: its leaves are in flight, not evaluated
    search.begin(4)
    search.collect(np.empty((4, 2, 8, 8), np.float32))
    audit = search.audit()
    assert audit["flying"] > 0 and audit["unevaluated"] > 0


def test_workers_descend_without_changing_the_move(tiny_model):
    from cpu_search import Engine, Search, SearchSettings

    engine = Engine.openvino(tiny_model, 3, 4)
    descended = 0
    for me, opp in game_positions(6, seed=5):
        search = Search(SearchSettings(batch=4, virtual_loss="visit", descend=2))
        search.set_position(me, opp)
        engine.search(search, visits=400)
        assert search.total_visits() == 400
        assert search.visits().sum() == 399
        descended += search.descended()
        if search.descended():
            # decided against every visit in flight: what the rest went to is the most visited
            visits = search.visits()
            action = search.best_action()
            assert visits[action] > np.delete(visits, action).max()
    assert descended > 0


def test_a_timed_search_stops_at_its_time(tiny_model):
    import time

    from cpu_search import Engine, Search, SearchSettings

    engine = Engine.openvino(tiny_model, 2, 2)
    search = Search(SearchSettings(batch=2, virtual_loss="visit"))
    start = time.perf_counter()
    engine.search(search, seconds=0.05)
    assert 0.05 <= time.perf_counter() - start < 0.5
    assert search.total_visits() > 10


@pytest.mark.parametrize("stop_decided", [False, True])
def test_a_search_of_no_time_still_expands_its_root(tiny_model, stop_decided):
    """With no time (a contest's clock run out), a search still evaluates its root, on its own
    loop or an `Engine`'s: its move is the best prior's, a legal one."""
    from cpu_match import timed_move
    from cpu_search import Engine, Search, SearchSettings

    engine = Engine.openvino(tiny_model, 2, 2)
    for run in (
        lambda s: timed_move(
            s, 0.0, np.empty((2, 2, 8, 8), np.float32), fake_eval, stop_decided
        ),
        lambda s: engine.search(s, seconds=0.0, stop_decided=stop_decided),
    ):
        search = Search(SearchSettings(batch=2, virtual_loss="visit"))
        for action in (19, 18, 26):
            search.play(action)
        assert not search.expanded()
        run(search)
        assert search.expanded()
        action = search.best_action()
        priors = search.priors()
        assert search.legal()[action] and priors[action] == priors.max()


def test_an_unexpanded_root_plays_its_first_legal_move(tiny_model):
    """A search halted before its root's evaluation has the first legal move to play."""
    from cpu_search import Engine, Search, SearchSettings

    search = Search(SearchSettings(batch=2))
    search.play(19)
    assert search.best_action() == search.first_legal()
    search.halt()
    Engine.openvino(tiny_model, 2, 2).search(search, seconds=0.0)
    assert not search.expanded() and search.best_action() == search.first_legal()


def test_a_timed_search_stops_once_its_move_is_decided(tiny_model):
    """With `stop_decided`, a search on a clock ends when no other move could catch the most
    visited in the time left at the rate it has gone, on its own loop or an `Engine`'s."""
    import time

    from cpu_match import timed_move
    from cpu_search import Engine, Search, SearchSettings

    engine = Engine.openvino(tiny_model, 2, 2)
    batch = np.empty((2, 2, 8, 8), np.float32)
    for run in (
        lambda search, stop: engine.search(search, seconds=1.0, stop_decided=stop),
        lambda search, stop: timed_move(search, 1.0, batch, fake_eval, stop),
    ):
        early = 0
        for me, opp in game_positions(8, seed=7)[4:]:
            search = Search(SearchSettings(batch=2, virtual_loss="visit"))
            search.set_position(me, opp)
            start = time.perf_counter()
            run(search, True)
            if time.perf_counter() - start < 0.9:
                early += 1
                visits = np.sort(search.visits())
                assert visits[-1] > visits[-2]
        assert early > 0
    # without it, the whole time
    search = Search(SearchSettings(batch=2, virtual_loss="visit"))
    start = time.perf_counter()
    engine.search(search, seconds=0.2)
    assert time.perf_counter() - start >= 0.2


def test_a_timed_search_takes_its_time_with_nothing_left_to_evaluate(tiny_model):
    import time

    from cpu_match import timed_move
    from cpu_search import Engine, Search, SearchSettings

    # a random game to a few empty squares: the whole tree below is soon all games' ends
    rng = np.random.default_rng(3)
    search = Search(SearchSettings(batch=2, virtual_loss="visit"))
    while True:
        me, opp, _, _ = search.position()
        if 64 - (me | opp).bit_count() <= 4 or search.terminated():
            break
        search.play(int(rng.choice(np.flatnonzero(search.legal()))))
    assert not search.terminated()
    # a search on a clock spends its time: the next moves search the same tree, which has
    # nothing to spend it on either
    start = time.perf_counter()
    Engine.openvino(tiny_model, 2, 2).search(search, seconds=0.1)
    assert time.perf_counter() - start >= 0.1
    start = time.perf_counter()
    timed_move(search, 0.1, np.empty((2, 2, 8, 8), np.float32), fake_eval)
    assert time.perf_counter() - start >= 0.1


def test_a_halted_search_stops_at_once_and_until_let_go(tiny_model):
    """`halt` from another thread ends a search under way (a ponder, when the opponent moves),
    and any started while it's set."""
    import threading
    import time

    from cpu_search import Engine, Search, SearchSettings

    engine = Engine.openvino(tiny_model, 2, 2)
    search = Search(SearchSettings(batch=2, virtual_loss="visit"))
    thread = threading.Thread(
        target=engine.search, args=(search,), kwargs={"seconds": 30.0}
    )
    thread.start()
    time.sleep(0.1)
    start = time.perf_counter()
    search.halt()
    thread.join(5.0)
    assert not thread.is_alive() and time.perf_counter() - start < 0.5
    visits = search.total_visits()
    assert visits > 10
    assert engine.search(search, seconds=5.0) == 0 and search.total_visits() == visits
    search.halt(False)
    engine.search(search, visits=50)
    assert search.total_visits() == visits + 50


def test_an_engine_player_plays_a_game_through_the_clock_driver(tiny_model):
    from clock_match import play_game
    from cpu_match import NetPlayer
    from cpu_search import Engine, SearchSettings
    from xot import XOT_PATH, load_xot

    engine = Engine.openvino(tiny_model, 2, 2)
    black = NetPlayer(SearchSettings(batch=2, virtual_loss="visit"), engine, seed=1)
    white = NetPlayer(SearchSettings(batch=1), fake_eval)
    game = play_game(black, white, load_xot(XOT_PATH)[0], 1.0)
    assert game.flagged is None
    assert max(game.seconds) < 1.1


def native_supported() -> bool:
    from cpu_search import LIB

    return bool(LIB.net_supported())


def native_levels() -> list[str]:
    """The levels with a native network that this CPU runs."""
    import native_target

    return [level for level in native_target.levels() if level not in ("v2", "arm")]


_LIBRARIES = {}


def library(level: str, monkeypatch):
    """The compiled search for `level` (`native_target.LEVELS`), whatever this CPU's own."""
    from cpu_search import load_library

    if level not in native_levels():
        pytest.skip(f"this CPU doesn't run level {level}")
    if level not in _LIBRARIES:
        monkeypatch.setenv("TURBOZERO_CPU_LEVEL", level)
        _LIBRARIES[level] = load_library()
    return _LIBRARIES[level]


def test_a_gated_scan_stays_unquantized():
    from export_onnx import SCAN_SCOPE, to_onnx
    from quantize import BEST, quantize_graph

    graph = to_onnx(
        *random_network(
            "resnet:1x8,heads=pooled,head_channels=4,layout=pre,block=convnext,scan=rays"
        )
    ).SerializeToString()
    x = (np.random.default_rng(0).random((32, 2, 8, 8)) < 0.3).astype(np.float32)
    ops = quantize_graph(graph, BEST, x).get_ops()
    # the products of gates and taps, and the gates
    scanned = [
        op
        for op in ops
        if op.get_friendly_name().startswith(SCAN_SCOPE)
        and op.get_type_name() in ("Multiply", "Sigmoid")
    ]
    assert scanned
    for op in scanned:
        for value in op.inputs():
            source = value.get_source_output().get_node()
            assert source.get_type_name() != "FakeQuantize", op.get_friendly_name()
    assert any(op.get_type_name() == "FakeQuantize" for op in ops)  # the trunk's are


def random_network(spec: str, seed: int = 1):
    """A network of `spec` in inference mode, every weight nonzero and normalizations not the
    identity, with its state."""
    from game import make_network

    return perturbed(*make_network(spec), seed)


def perturbed(network, state, seed: int = 1):
    """`network` as `random_network` makes it, with its state."""
    import equinox as eqx

    rng = np.random.default_rng(seed)
    params, static = eqx.partition(network, eqx.is_inexact_array)
    params = jax.tree.map(
        lambda x: (
            x
            + (0.3 if x.ndim == 1 else 0.05) * rng.normal(size=x.shape).astype(x.dtype)
        ),
        params,
    )
    return eqx.nn.inference_mode(eqx.combine(params, static)), state


NATIVE_SPECS = [
    "resnet:2x32,pool_every=2,heads=pooled,pool_channels=16,head_channels=16",
    "resnet:3x64,pool_every=2,heads=pooled,pool_channels=16,norm=channel,layout=pre",
    # pooled channels leaving a number of others that is no multiple of 16
    "resnet:2x48,pool_every=1,heads=pooled,pool_channels=8,head_channels=16,layout=pre",
    # and the post layout's residual normalized
    "resnet:2x48,pool_every=2,heads=pooled,pool_channels=24,head_channels=16,norm=channel",
]
# ConvNeXt blocks: Othello's ray filters without normalizations after the stem, expands and
# projects, and a square filter at a width off multiples of 32 with pooled channels off multiples
# of 16, normalized after them (the default, folded in)
CONVNEXT_SPECS = [
    (
        "resnet:3x64,pool_every=2,heads=pooled,pool_channels=16,layout=pre,block=convnext,expand=2,"
        "dw_taps=rays,stem_norm=false,expand_norm=false,project_norm=false"
    ),
    "resnet:2x48,pool_every=1,heads=pooled,pool_channels=8,head_channels=16,layout=pre,block=convnext,expand=3,dw_kernel=5",
]


# ConvNeXt blocks of gated scans along the rays (see `gated_scan.GatedScan`): at the
# widths its kernels read in place, and off them, a gate's 6 channels splitting vectors of channels
SCAN_SPECS = [
    "resnet:2x64,pool_every=2,heads=pooled,pool_channels=16,layout=pre,block=convnext,expand=2,scan=rays",
    "resnet:1x128,heads=pooled,pool_channels=16,layout=pre,block=convnext,scan=rays",
    "resnet:2x48,pool_every=1,heads=pooled,pool_channels=8,head_channels=16,layout=pre,block=convnext,scan=rays",
]


@pytest.mark.parametrize("spec", SCAN_SPECS)
def test_the_native_networks_layers_compute_a_gated_scan_network(spec):
    import cpu_net
    import jax.numpy as jnp

    from core.networks.utils import apply_nn

    # against the network itself
    model, state = random_network(spec)
    x = (np.random.default_rng(0).random((16, 2, 8, 8)) < 0.3).astype(np.float32)
    (logits, values), _ = apply_nn(model, state, jnp.moveaxis(x, 1, -1))
    got_logits, got_values = cpu_net.float_forward(cpu_net.extract(model, state), x)
    np.testing.assert_allclose(got_logits, np.asarray(logits), atol=1e-4)
    np.testing.assert_allclose(got_values, np.asarray(values).reshape(-1), atol=1e-5)


@pytest.mark.parametrize("spec", NATIVE_SPECS + CONVNEXT_SPECS)
def test_the_native_networks_layers_compute_the_network(spec):
    import cpu_net
    from cpu_search import ort_eval, ort_session
    from export_onnx import to_onnx

    # against the exported graph, which `test_export_matches_the_network` checks against the network
    model, state = random_network(spec)
    x = (np.random.default_rng(0).random((16, 2, 8, 8)) < 0.3).astype(np.float32)
    logits, values = ort_eval(
        ort_session(to_onnx(model, state).SerializeToString(), 1)
    )(x)
    got_logits, got_values = cpu_net.float_forward(cpu_net.extract(model, state), x)
    np.testing.assert_allclose(got_logits, logits, atol=1e-5)
    np.testing.assert_allclose(got_values, values, atol=1e-5)


# each convolution kernel: AVX-512 VNNI's, AVX-VNNI's, AVX2's Winograd, and NEON's with
# i8mm and with the dot product alone
@pytest.mark.parametrize("level", ["v4", "v3-vnni", "v3", "arm-i8mm", "arm-dotprod"])
@pytest.mark.parametrize("spec", NATIVE_SPECS + CONVNEXT_SPECS + SCAN_SPECS)
def test_the_native_network_computes_its_quantized_layers(
    spec, level, tmp_path, monkeypatch
):
    import cpu_net

    lib = library(level, monkeypatch)
    program = cpu_net.extract(*random_network(spec))
    x = (np.random.default_rng(0).random((48, 2, 8, 8)) < 0.3).astype(np.float32)
    program, quantized = cpu_net.quantize(program, x)
    # saved and loaded as play loads it
    cpu_net.save(tmp_path / "net.npz", program, quantized)
    program, quantized = cpu_net.load(tmp_path / "net.npz")
    want_logits, want_values = cpu_net.int8_forward(program, quantized, x)
    network = cpu_net.NativeNet(program, quantized, lib)
    for threads in (1, 3):
        logits, values = network.forward(x, threads)
        # float sums in another order can round an activation to the next step, rarely
        np.testing.assert_allclose(logits, want_logits, atol=2e-2)
        np.testing.assert_allclose(values, want_values, atol=2e-2)
        assert np.abs(logits - want_logits).mean() < 1e-3
    # and quantized, it stays close to the float network
    float_logits, _ = cpu_net.float_forward(program, x)
    assert np.abs(logits - float_logits).mean() < 0.05


PARITY_SPECS = [
    "resnet:2x64,pool_every=2,heads=pooled,pool_channels=16,layout=pre,block=convnext,expand=2,scan=rays,parity=true",
    "resnet:2x48,pool_every=2,heads=pooled,pool_channels=24,head_channels=16,norm=channel,parity=true",
    "resnet:2x32,pool_every=2,heads=pooled,pool_channels=16,head_channels=16,parity=true",
]


@pytest.mark.parametrize("spec", PARITY_SPECS)
def test_parity_bias_matches_across_jax_onnx_float_and_native(spec, tmp_path):
    import cpu_net
    from cpu_search import ort_eval, ort_session
    from export_onnx import to_onnx

    from core.networks.utils import apply_nn

    model, state = random_network(spec)
    rng = np.random.default_rng(0)
    # include both even and odd disc counts (and non-disjoint squares)
    x = (rng.random((32, 2, 8, 8)) < 0.3).astype(np.float32)
    counts = np.count_nonzero(x, axis=(1, 2, 3)) & 1
    assert (counts == 0).any() and (counts == 1).any()

    # 1. JAX vs ONNX Runtime vs NumPy float_forward
    (jax_logits, jax_values), _ = apply_nn(model, state, jnp.moveaxis(x, 1, -1))
    ort_logits, ort_values = ort_eval(
        ort_session(to_onnx(model, state).SerializeToString(), 1)
    )(x)
    program = cpu_net.extract(model, state)
    assert program.parity_bias is not None
    float_logits, float_values = cpu_net.float_forward(program, x)

    np.testing.assert_allclose(ort_logits, np.asarray(jax_logits), atol=1e-4)
    np.testing.assert_allclose(
        ort_values, np.asarray(jax_values).reshape(-1), atol=1e-5
    )
    np.testing.assert_allclose(float_logits, np.asarray(jax_logits), atol=1e-4)
    np.testing.assert_allclose(
        float_values, np.asarray(jax_values).reshape(-1), atol=1e-5
    )

    # 2. quantize + save/load + NativeNet matches int8_forward
    if not native_supported():
        pytest.skip("needs AVX2 or NEON's dot product")
    program, quantized = cpu_net.quantize(program, x)
    cpu_net.save(tmp_path / "parity.npz", program, quantized)
    loaded, loaded_q = cpu_net.load(tmp_path / "parity.npz")
    assert loaded.parity_bias is not None
    np.testing.assert_array_equal(loaded.parity_bias, program.parity_bias)

    want_logits, want_values = cpu_net.int8_forward(loaded, loaded_q, x)
    native = cpu_net.NativeNet(loaded, loaded_q)
    got_logits, got_values = native.forward(x, threads=2)
    np.testing.assert_allclose(got_logits, want_logits, atol=2e-2)
    np.testing.assert_allclose(got_values, want_values, atol=2e-2)
    assert np.abs(got_logits - want_logits).mean() < 1e-3

    # 3. flipping parity_bias actually changes native outputs on both even and odd boards
    flipped = cpu_net.NativeNet(
        cpu_net.dataclasses.replace(loaded, parity_bias=-loaded.parity_bias), loaded_q
    )
    flip_logits, _ = flipped.forward(x)
    assert np.abs(flip_logits - got_logits).mean() > 1e-2


COMBO_2X32 = (
    "resnet:2x32,pool_every=1,heads=pooled,pool_channels=8,layout=pre,block=convnext,expand=2,"
    "scan=rays,parity=true,pool_film=true,orbit_bias=true,value_pool_norm=true"
)
# the stem's orbit bias, FiLM pooling and the pooled value features' norm, each alone on a
# gated-scan net (its first block's gates folded from the discs), then all of them with parity
# (the rapid bench's 2x32), and the post layout's orbit bias, as DEFAULT_NET's, smaller
STACK_SPECS = [
    "resnet:2x32,pool_every=1,heads=pooled,pool_channels=8,layout=pre,block=convnext,expand=2,scan=rays,value_pool_norm=true",
    "resnet:2x32,pool_every=1,heads=pooled,pool_channels=8,layout=pre,block=convnext,expand=2,scan=rays,orbit_bias=true",
    "resnet:2x32,pool_every=1,heads=pooled,pool_channels=8,layout=pre,block=convnext,expand=2,scan=rays,pool_film=true",
    COMBO_2X32,
    "resnet:2x32,pool_every=1,heads=pooled,pool_channels=8,head_channels=16,parity=true,orbit_bias=true,value_pool_norm=true",
]


def stack_network(spec: str):
    """`random_network(spec)` with its value's last layer scaled down, so that the values are off
    tanh's saturation, where any two would agree."""
    import equinox as eqx

    model, state = random_network(spec)
    weight = model.heads.value_linear.weight
    return eqx.tree_at(
        lambda m: m.heads.value_linear.weight, model, 0.02 * weight
    ), state


@pytest.mark.parametrize("spec", STACK_SPECS + ["DEFAULT_NET"])
def test_the_new_stem_film_and_value_options_match_across_jax_onnx_and_float(spec):
    import cpu_net
    from cpu_search import ort_eval, ort_session
    from export_onnx import to_onnx
    from game import DEFAULT_NET

    from core.networks.azresnet import board_orbits
    from core.networks.utils import apply_nn

    assert np.array_equal(cpu_net.BOARD_ORBITS, board_orbits(8, 8).reshape(-1))
    model, state = stack_network(DEFAULT_NET if spec == "DEFAULT_NET" else spec)
    x = (np.random.default_rng(0).random((16, 2, 8, 8)) < 0.3).astype(np.float32)
    (logits, values), _ = apply_nn(model, state, jnp.moveaxis(x, 1, -1))
    logits, values = np.asarray(logits), np.asarray(values).reshape(-1)
    assert np.abs(values).max() < 0.9
    ort = ort_eval(ort_session(to_onnx(model, state).SerializeToString(), 1))(x)
    program = cpu_net.extract(model, state)
    for got_logits, got_values in (ort, cpu_net.float_forward(program, x)):
        # relative to the logits' scale (6x128's reach 30)
        tolerance = 1e-5 * max(1.0, float(np.abs(logits).max()))
        np.testing.assert_allclose(got_logits, logits, atol=tolerance)
        np.testing.assert_allclose(got_values, values, atol=1e-5)


@pytest.mark.parametrize("level", ["v4", "v3-vnni", "v3", "arm-i8mm", "arm-dotprod"])
@pytest.mark.parametrize("spec", STACK_SPECS)
def test_the_native_network_computes_the_new_stem_film_and_value_options(
    spec, level, tmp_path, monkeypatch
):
    import cpu_net

    lib = library(level, monkeypatch)
    rng = np.random.default_rng(0)
    x = (rng.random((48, 2, 8, 8)) < 0.3).astype(np.float32)
    odd = np.count_nonzero(x, axis=(1, 2, 3)) & 1
    assert odd.any() and not odd.all()
    program, quantized = cpu_net.quantize(cpu_net.extract(*stack_network(spec)), x)
    cpu_net.save(tmp_path / "net.npz", program, quantized)
    loaded, loaded_q = cpu_net.load(tmp_path / "net.npz")
    for name in ("parity_bias", "orbit_bias"):
        want, got = getattr(program, name), getattr(loaded, name)
        assert (want is None) == (got is None)
        assert want is None or np.array_equal(want, got)
    for b, got in zip(program.blocks, loaded.blocks, strict=True):
        assert isinstance(b, cpu_net.ConvNeXtBlock) == isinstance(
            got, cpu_net.ConvNeXtBlock
        )
        if isinstance(b, cpu_net.ConvNeXtBlock):
            assert isinstance(got, cpu_net.ConvNeXtBlock)
            assert (b.pool_gamma is None) == (got.pool_gamma is None)
            if b.pool_gamma is not None:
                assert got.pool_gamma is not None
                assert np.array_equal(b.pool_gamma.w, got.pool_gamma.w)
    want_logits, want_values = cpu_net.int8_forward(loaded, loaded_q, x)
    native = cpu_net.NativeNet(loaded, loaded_q, lib)
    logits, values = native.forward(x, threads=2)
    for parity in (0, 1):  # even boards and odd ones, each their own folded constants
        on = odd == parity
        np.testing.assert_allclose(logits[on], want_logits[on], atol=2e-2)
        np.testing.assert_allclose(values[on], want_values[on], atol=1e-3)
        assert np.abs(logits[on] - want_logits[on]).mean() < 1e-3
    # each option takes effect natively, as int8_forward has it: the orbit bias negated, and the
    # FiLM scales 50 times as far from 1 (with the original's quantization)
    changed = []
    if loaded.orbit_bias is not None:
        changed.append(
            cpu_net.dataclasses.replace(loaded, orbit_bias=-loaded.orbit_bias)
        )
    if any(getattr(b, "pool_gamma", None) is not None for b in loaded.blocks):
        blocks = []
        for b in loaded.blocks:
            if isinstance(b, cpu_net.ConvNeXtBlock) and b.pool_gamma is not None:
                gamma = cpu_net.Linear(50 * b.pool_gamma.w, b.pool_gamma.b)
                b = cpu_net.dataclasses.replace(b, pool_gamma=gamma)
            blocks.append(b)
        changed.append(cpu_net.dataclasses.replace(loaded, blocks=blocks))
    for other in changed:
        other_logits, _ = cpu_net.NativeNet(other, loaded_q, lib).forward(x)
        want_other, _ = cpu_net.int8_forward(other, loaded_q, x)
        moved = np.abs(other_logits - logits).mean()
        np.testing.assert_allclose(other_logits, want_other, atol=2e-2)
        assert 100 * np.abs(other_logits - want_other).mean() < moved
        assert moved > 1e-3


@pytest.mark.parametrize(
    "level", ["v4", "v3-vnni", "v3", "v3-7bit", "arm-i8mm", "arm-dotprod"]
)
def test_the_native_networks_pieces_compute_as_plainer_code_does(level, tmp_path):
    # its sums of many squares or outputs at once, bit for bit as one at a time, the stem's table as
    # its convolution, and its 3x3 convolutions as their sums taken directly (`cpu_net_checks.cpp`)
    import subprocess

    import native_target

    if level not in native_levels():
        pytest.skip(f"this CPU doesn't run level {level}")
    here = Path(__file__).parent
    binary = tmp_path / "checks"
    subprocess.run(
        ["g++", "-std=c++17", "-O3", *native_target.LEVELS[level], "-fopenmp-simd"]
        + [
            f"-I{here.parent / 'examples' / 'othello'}",
            str(here / "cpu_net_checks.cpp"),
        ]
        + ["-o", str(binary)],
        check=True,
    )
    result = subprocess.run([str(binary)], capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stdout


@pytest.mark.parametrize("spec", NATIVE_SPECS + CONVNEXT_SPECS)
def test_avx_vnni_sums_as_avx2_does(spec, monkeypatch):
    import cpu_net

    # the same integers, by AVX-VNNI's direct convolutions or AVX2's Winograd, and the same float code
    libs = [library(level, monkeypatch) for level in ("v3-vnni", "v3")]
    program = cpu_net.extract(*random_network(spec))
    x = (np.random.default_rng(0).random((48, 2, 8, 8)) < 0.3).astype(np.float32)
    program, quantized = cpu_net.quantize(program, x)
    (logits, values), (want_logits, want_values) = [
        cpu_net.NativeNet(program, quantized, lib).forward(x) for lib in libs
    ]
    assert np.array_equal(logits, want_logits) and np.array_equal(values, want_values)


@pytest.mark.parametrize("spec", NATIVE_SPECS[1:2] + CONVNEXT_SPECS)
def test_seven_bit_avx2_changes_only_convnext_blocks(spec, monkeypatch):
    import cpu_net

    # level v3-7bit: ConvNeXt blocks' 1x1 inputs on half the grid (for vpmaddubsw), close to the
    # float network still; basic blocks as v3's, bit for bit
    libs = [library(level, monkeypatch) for level in ("v3-7bit", "v3")]
    program = cpu_net.extract(*random_network(spec))
    x = (np.random.default_rng(0).random((48, 2, 8, 8)) < 0.3).astype(np.float32)
    program, quantized = cpu_net.quantize(program, x)
    (logits, values), (want_logits, want_values) = [
        cpu_net.NativeNet(program, quantized, lib).forward(x) for lib in libs
    ]
    if spec in NATIVE_SPECS:
        assert np.array_equal(logits, want_logits)
        assert np.array_equal(values, want_values)
        return
    float_logits, float_values = cpu_net.float_forward(program, x)
    eight_bit = np.abs(want_logits - float_logits).mean()
    assert np.abs(logits - float_logits).mean() < max(3 * eight_bit, 0.02)
    assert np.abs(values - float_values).mean() < 0.05


def test_a_network_too_big_for_the_native_buffers_is_refused():
    import cpu_net

    if not native_supported():
        pytest.skip("needs AVX2 or NEON's dot product")
    program = cpu_net.extract(
        *random_network("resnet:1x16,heads=pooled,head_channels=144")
    )
    x = (np.random.default_rng(0).random((16, 2, 8, 8)) < 0.3).astype(np.float32)
    with pytest.raises(ValueError, match="head_channels"):
        cpu_net.NativeNet(*cpu_net.quantize(program, x))


# and the engine's positions from bitboards (`net::forward_bits`) as `forward`'s floats, with the
# stem's parity and orbit biases folded into the first block's gates
@pytest.mark.parametrize("spec", [NATIVE_SPECS[1], COMBO_2X32])
def test_an_engine_of_the_native_network_searches_as_a_batch_of_one(spec):
    import cpu_net
    from cpu_search import Engine, Search

    if not native_supported():
        pytest.skip("needs AVX2 or NEON's dot product")
    program = cpu_net.extract(*random_network(spec))
    x = (np.random.default_rng(0).random((48, 2, 8, 8)) < 0.3).astype(np.float32)
    network = cpu_net.NativeNet(*cpu_net.quantize(program, x))
    reference, native = Search(), Search()
    for search in (reference, native):
        for action in (19, 18, 26):
            search.play(action)
    reference.run(300, network.forward)
    Engine.native(network, 1, 1).search(native, visits=300)
    assert np.array_equal(native.visits(), reference.visits())
    # and with workers in parallel, every visit is made
    parallel = Search()
    Engine.native(network, 3, 2).search(parallel, visits=400)
    assert parallel.total_visits() == 400


def test_fidelitys_leaves_export_and_comparison_run_on_a_gated_scan_network(
    tmp_path, monkeypatch
):
    import bench_cpu_backends
    import cpu_net
    import equinox as eqx
    import fidelity
    import quantize

    if not native_supported():
        pytest.skip("this CPU has no native network")
    spec = (
        "resnet:1x16,pool_every=1,heads=pooled,pool_channels=4,head_channels=16,layout=pre,"
        "block=convnext,expand=2,scan=rays,scan_gates=4,scan_length=4"
    )
    checkpoint = tmp_path / "1.eqx"
    model, state = random_network(spec)
    eqx.tree_serialise_leaves(
        checkpoint, (eqx.filter(model, eqx.is_inexact_array), state)
    )
    monkeypatch.setitem(bench_cpu_backends.NETWORKS, "tiny", (str(checkpoint), spec))
    monkeypatch.setattr(quantize, "QUANTIZED_DIR", tmp_path / "quantized")
    labelled = (np.random.default_rng(0).random((576, 2, 8, 8)) < 0.3).astype(
        np.float32
    )
    monkeypatch.setattr(fidelity, "engine_positions", lambda count: labelled)
    monkeypatch.setattr(fidelity.os, "sched_getaffinity", lambda pid: {0, 1})

    def run(main, *args) -> None:
        monkeypatch.setattr(sys, "argv", ["script", *map(str, args)])
        main()

    sampled = ("--games", 1, "--visits", 8, "--keep", 64)
    run(fidelity.main, "leaves", "--net", "tiny", "--out", tmp_path, *sampled)
    calibration = ("--positions", tmp_path / "calibration.npy")
    run(cpu_net.main, "--net", "tiny", *calibration)
    results = tmp_path / "results.jsonl"
    compared = ("--reference", "f32", "--arm", "ort", "bf16", "native")
    leaves = ("--leaves", tmp_path / "test.npy", "--results", results)
    run(fidelity.main, "compare", "--net", "tiny", *leaves, *compared)
    records = [json.loads(line) for line in results.read_text().splitlines()]
    assert {(r["arm"], r["set"]) for r in records} == {
        (arm, label)
        for arm in ("ort", "bf16", "native")
        for label in ("engine", "leaves")
    }
    for r in records:
        assert r["value_mae"] < {"ort": 1e-5, "bf16": 0.05, "native": 0.1}[r["arm"]]


def test_the_search_is_built_for_a_standard_level(monkeypatch):
    import native_target

    monkeypatch.delenv("TURBOZERO_CPU_LEVEL", raising=False)
    avx512 = {"avx512f", "avx512bw", "avx512vl", "avx512dq", "avx512cd", "avx512_vnni"}
    for architecture, flags, level in [
        ("x86", avx512 | {"avx2", "bmi2", "fma", "movbe", "avx_vnni"}, "v4"),
        ("x86", {"avx2", "bmi2", "fma", "movbe", "avx_vnni"}, "v3-vnni"),
        ("x86", {"avx2", "bmi2", "fma", "movbe", "avx512f"}, "v3"),
        ("x86", set(), "v2"),
        ("arm", {"fp", "asimd", "asimddp", "i8mm"}, "arm-i8mm"),
        ("arm", {"fp", "asimd", "asimddp"}, "arm-dotprod"),
        ("arm", {"fp", "asimd"}, "arm"),
    ]:
        monkeypatch.setattr(native_target, "architecture", lambda a=architecture: a)
        monkeypatch.setattr(native_target, "cpu_flags", lambda flags=flags: flags)
        target = native_target.target_flags()
        assert target == native_target.LEVELS[level]
        assert target[0].startswith("-march=")
        assert not any("native" in flag for flag in target)


def test_a_net_player_takes_a_board_and_plays_from_it():
    from clock_match import play_game
    from cpu_match import NetPlayer
    from cpu_search import SearchSettings
    from ggs import Start

    start = Start.parse(
        "8 -------- -------- --*O-*-- ---***-- --**OO-- --O**O-- -------- -------- O"
    ).playable()
    for color in ("b", "w"):
        player = NetPlayer(SearchSettings(batch=2), fake_eval)
        player.set_position(start.black, start.white, color)
        me, opp = (
            (start.black, start.white) if color == "b" else (start.white, start.black)
        )
        assert player.search.position() == (me, opp, False, False)
    black = NetPlayer(SearchSettings(batch=2), fake_eval, seed=1)
    white = NetPlayer(SearchSettings(batch=1), fake_eval)
    game = play_game(black, white, (), 1.0, start)
    assert game.flagged is None and game.start == start.text()
    # every move was legal from the start (the referee would have raised), to the end
    board = start.board()
    for move in game.moves:
        board.play(move)
    assert not board.legal()


def test_a_clone_searches_on_by_itself_as_the_original_would():
    from cpu_search import Search

    search = Search()
    search.run(100, fake_eval)
    copy, other = search.clone(), search.clone(descend=1)
    assert other.settings.descend == 1 and search.settings.descend == 0
    assert copy.subtree_nodes() == search.subtree_nodes() <= search.num_nodes()
    search.run(200, fake_eval)
    copy.run(200, fake_eval)
    assert np.array_equal(copy.visits(), search.visits())
    other.run(200, fake_eval)
    assert other.descended() > 0 and search.descended() == 0


def test_room_reserved_ahead_searches_the_same_tree_and_outlives_a_new_position():
    from cpu_search import Search, SearchSettings

    def game(reserve: bool) -> list:
        search = Search(SearchSettings(batch=4, random_symmetry=True), seed=3)
        if reserve:
            # less than the game makes: it outgrows the room, and grows on as before
            search.reserve(500, 2000)
        seen = []
        while not search.terminated() and len(seen) < 12:
            if reserve and len(seen) == 6:
                search.reserve(4 * search.num_nodes(), 8 * search.num_edges())
            search.run(200, fake_eval)
            seen.append((search.visits().tolist(), search.root_q(), search.reused()))
            search.play(search.best_action())
        return seen

    assert game(reserve=True) == game(reserve=False)
    search = Search()
    assert search.reserve(100_000, 1_000_000)
    # (whole segments of it)
    room = search.capacity()
    assert room[0] >= 100_000 and room[1] >= 1_000_000
    search.run(300, fake_eval)
    search.set_position(*search.position()[:2])
    assert search.num_nodes() == 1 and search.capacity() == room
    search.run(300, fake_eval)
    assert search.reused() > 0
    # more than there is: refused, the tree as it was
    assert not search.reserve(1 << 62, 1 << 62)
    assert search.capacity() == room
    search.run(300, fake_eval)


def test_a_net_player_on_a_clock_reserves_its_tree_after_its_first_search():
    from cpu_match import NetPlayer
    from cpu_search import SearchSettings

    player = NetPlayer(SearchSettings(), fake_eval, reserve_tree=1.0)
    player.move("b", 2.0)
    nodes, edges = player.search.capacity()
    # the first search's pace over the rest of the clock: far more than it made
    assert player.reserved and nodes > 4 * player.search.num_nodes()
    assert edges > nodes
    player.play("w", int(np.flatnonzero(player.search.legal())[0]))
    player.move("b", 1.9)
    assert player.search.capacity() == (nodes, edges)
    # at fixed visits or without the setting, the tree grows as it fills
    for unreserved in (
        NetPlayer(SearchSettings(), fake_eval, visits=50, reserve_tree=1.0),
        NetPlayer(SearchSettings(), fake_eval),
    ):
        unreserved.move("b", 2.0)
        assert not unreserved.reserved


def test_scan_partials_absmax_bounds_the_scan():
    import cpu_net

    spec = (
        "resnet:1x16,heads=pooled,head_channels=4,layout=pre,block=convnext,scan=rays"
    )
    program = cpu_net.extract(*random_network(spec))
    (block,) = program.blocks
    assert isinstance(block, cpu_net.ConvNeXtBlock) and block.scan is not None
    x = np.random.default_rng(3).normal(size=(8, 8, 8, 16)).astype(np.float32)
    largest = cpu_net.scan_partials_absmax(block, x)
    # the whole sum is one of the partial sums; none can pass every weight at the largest input
    total = np.abs(cpu_net.gated_scan(block, x) - block.dw_bias).max(axis=(0, 1, 2))
    assert np.all(largest >= total * (1 - 1e-5))
    assert np.all(largest <= np.abs(block.scan.w).sum(1) * np.abs(x).max() * (1 + 1e-5))


def test_fast64_scan_calibrated_and_dynamic_fallback(tmp_path, monkeypatch):
    import dataclasses

    import cpu_net
    from cpu_search import Engine, Search, SearchSettings

    spec = (
        "resnet:2x64,pool_every=1,heads=pooled,pool_channels=16,layout=pre,"
        "block=convnext,expand=2,scan=rays,parity=true,pool_film=true,"
        "orbit_bias=true,value_pool_norm=true"
    )
    lib = library("v4", monkeypatch)
    rng = np.random.default_rng(7)
    x = (rng.random((64, 2, 8, 8)) < 0.3).astype(np.float32)
    program, quantized = cpu_net.quantize(cpu_net.extract(*random_network(spec)), x)
    assert program.x_absmax is not None
    assert program.x_absmax.shape == (len(program.blocks) + 1, program.channels)
    assert program.scan_absmax is not None
    assert program.scan_absmax.shape == (len(program.blocks), program.channels)

    # Round-trip save/load preserves the calibration, and omitting it falls back cleanly.
    cpu_net.save(tmp_path / "cal.npz", program, quantized)
    loaded, loaded_q = cpu_net.load(tmp_path / "cal.npz")
    assert loaded.x_absmax is not None and loaded.scan_absmax is not None
    assert np.array_equal(loaded.x_absmax, program.x_absmax)
    assert np.array_equal(loaded.scan_absmax, program.scan_absmax)

    want_logits, want_values = cpu_net.int8_forward(loaded, loaded_q, x)
    for variant in (
        loaded,
        dataclasses.replace(loaded, scan_absmax=None),
        dataclasses.replace(loaded, x_absmax=None, scan_absmax=None),
    ):
        net = cpu_net.NativeNet(variant, loaded_q, lib)
        logits1, values1 = net.forward(x, threads=1)
        logits3, values3 = net.forward(x, threads=3)
        assert np.array_equal(logits1, logits3) and np.array_equal(values1, values3)
        np.testing.assert_allclose(logits1, want_logits, atol=2e-2)
        np.testing.assert_allclose(values1, want_values, atol=2e-2)
        assert np.abs(logits1 - want_logits).mean() < 2e-3

    # End-to-end multithreaded MCTS search via Engine.native
    net = cpu_net.NativeNet(loaded, loaded_q, lib)
    engine = Engine.native(net, threads=2, batch=1)
    search = Search(
        SearchSettings(batch=1, virtual_loss="visit", random_symmetry=True, reuse=True),
        seed=1,
    )
    engine.search(search, visits=40)
    assert search.total_visits() == 40
    assert search.best_action() in np.flatnonzero(search.legal())


def test_fast64_scan_sums_keep_headroom_past_calibration(monkeypatch):
    import dataclasses

    import cpu_net

    spec = (
        "resnet:2x64,pool_every=1,heads=pooled,pool_channels=16,layout=pre,"
        "block=convnext,expand=2,scan=rays"
    )
    lib = library("v4", monkeypatch)
    rng = np.random.default_rng(7)
    x = (rng.random((64, 2, 8, 8)) < 0.3).astype(np.float32)
    program = cpu_net.extract(*random_network(spec))
    # scan taps of one sign and gates near 1, so that the sums near their worst case (the weights'
    # L1 norm) and the calibration, not SCAN_GAIN, sets their steps
    blocks = []
    for b in program.blocks:
        assert isinstance(b, cpu_net.ConvNeXtBlock) and b.scan is not None
        scan = dataclasses.replace(b.scan, w=np.abs(b.scan.w), gate_b=b.scan.gate_b + 6)
        blocks.append(dataclasses.replace(b, scan=scan))
    program = dataclasses.replace(program, blocks=blocks)
    program, quantized = cpu_net.quantize(program, x)
    assert program.scan_absmax is not None
    want_logits, want_values = cpu_net.int8_forward(program, quantized, x)
    # sums 3.5x the calibration's largest, as positions past it reach: within SCAN_HEADROOM (4),
    # none wraps. On late scan 9x64 nets, search leaves reach 2.6x, positions of random games 2.8x
    shrunk = dataclasses.replace(program, scan_absmax=program.scan_absmax / 3.5)
    logits, values = cpu_net.NativeNet(shrunk, quantized, lib).forward(x, threads=1)
    np.testing.assert_allclose(logits, want_logits, atol=1e-2)
    np.testing.assert_allclose(values, want_values, atol=1e-2)


# the shipped arch's options with outcome heads: a win/draw/loss value head and a final margin
# head (at 64 channels, the AVX-512 fast path's shape)
OUTCOME_SPEC = (
    "resnet:2x64,pool_every=1,heads=pooled,pool_channels=16,layout=pre,block=convnext,expand=2,"
    "scan=rays,parity=true,pool_film=true,orbit_bias=true,value_pool_norm=true,"
    "value_head=wdl,score_head=margin"
)


def test_the_native_networks_layers_compute_the_outcome_heads():
    import cpu_net
    import jax.numpy as jnp

    from core.networks.utils import apply_nn_with_outputs

    model, state = random_network(OUTCOME_SPEC)
    x = (np.random.default_rng(0).random((16, 2, 8, 8)) < 0.3).astype(np.float32)
    (logits, values, outputs), _ = apply_nn_with_outputs(
        model, state, jnp.moveaxis(x, 1, -1)
    )
    program = cpu_net.extract(model, state)
    assert program.value_out.w.shape[0] == 3
    assert program.score_bins is not None and len(program.score_bins) == 65
    got_logits, got_values = cpu_net.float_forward(program, x)
    np.testing.assert_allclose(got_logits, np.asarray(logits), atol=1e-4)
    np.testing.assert_allclose(got_values, np.asarray(values).reshape(-1), atol=1e-5)
    got = cpu_net.outputs(program, x)
    np.testing.assert_allclose(got["value"], np.asarray(outputs["wdl"]), atol=1e-4)
    np.testing.assert_allclose(got["score"], np.asarray(outputs["score"]), atol=1e-4)


@pytest.mark.parametrize("draw_value", [0.0, 0.5])
@pytest.mark.parametrize("level", ["v4", "v3-vnni", "v3", "arm-i8mm", "arm-dotprod"])
def test_the_native_network_computes_a_win_draw_loss_value(
    level, draw_value, tmp_path, monkeypatch
):
    import dataclasses

    import cpu_net

    lib = library(level, monkeypatch)
    x = (np.random.default_rng(3).random((48, 2, 8, 8)) < 0.3).astype(np.float32)
    program = cpu_net.extract(*random_network(OUTCOME_SPEC))
    program = dataclasses.replace(program, draw_value=draw_value)
    program, quantized = cpu_net.quantize(program, x)
    cpu_net.save(tmp_path / "net.npz", program, quantized)
    loaded, loaded_q = cpu_net.load(tmp_path / "net.npz")
    # the outcome heads go through the file whole
    assert loaded.draw_value == draw_value
    assert loaded.score_out is not None and program.score_out is not None
    np.testing.assert_array_equal(loaded.score_out.w, program.score_out.w)
    np.testing.assert_array_equal(loaded.score_bins, program.score_bins)
    want_logits, want_values = cpu_net.int8_forward(loaded, loaded_q, x)
    logits, values = cpu_net.NativeNet(loaded, loaded_q, lib).forward(x, threads=2)
    np.testing.assert_allclose(logits, want_logits, atol=2e-2)
    np.testing.assert_allclose(values, want_values, atol=2e-2)
    # a value of the three logits, not tanh of the first: without the draw's worth, at most the
    # chance of no draw; with it, at least its worth's share less
    p = np.asarray(
        jax.nn.softmax(cpu_net.outputs(loaded, x, loaded_q)["value"], axis=-1)
    )
    np.testing.assert_allclose(
        want_values, p[:, 0] - p[:, 2] + draw_value * p[:, 1], atol=1e-5
    )
    # and the margin head's quantization stays close to its float logits
    float_score = cpu_net.outputs(program, x)["score"]
    int8_score = cpu_net.outputs(loaded, x, loaded_q)["score"]
    assert np.abs(int8_score - float_score).mean() < 0.05


def test_the_export_carries_the_outcome_heads():
    import jax.numpy as jnp
    from cpu_search import ort_session
    from export_onnx import to_onnx

    from core.networks.utils import apply_nn_with_outputs

    model, state = random_network(
        OUTCOME_SPEC.replace("2x64", "1x64") + ",draw_value=0.25"
    )
    assert model.draw_value == 0.25
    x = (np.random.default_rng(0).random((5, 8, 8, 2)) < 0.3).astype(np.float32)
    (logits, values, outputs), _ = apply_nn_with_outputs(model, state, jnp.asarray(x))
    session = ort_session(to_onnx(model, state).SerializeToString(), 1)
    names = ["policy", "value", "wdl", "score"]
    ran = session.run(names, {"input": np.moveaxis(x, -1, 1)})
    got = {name: np.asarray(out) for name, out in zip(names, ran, strict=True)}
    np.testing.assert_allclose(got["policy"], np.asarray(logits), atol=1e-4)
    np.testing.assert_allclose(got["value"], np.asarray(values), atol=1e-5)
    np.testing.assert_allclose(got["wdl"], np.asarray(outputs["wdl"]), atol=1e-4)
    np.testing.assert_allclose(got["score"], np.asarray(outputs["score"]), atol=1e-4)
