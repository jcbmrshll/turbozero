from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from core.evaluators.mcts.action_selection import (
    FPU,
    PUCTSelector,
    bounded_q_values,
    normalize_q_values,
    random_argmax,
    tie_noise,
)
from core.evaluators.mcts.mcts import MCTS
from core.evaluators.mcts.state import init_mcts_tree

EPS = 1e-8
KEY = jax.random.PRNGKey(0)


def mctx_qtransform(q, n, parent_q, eps):
    """mctx's `qtransform_by_parent_and_siblings`: unvisited children take the parent's value
    when computing the range, then map to the bottom of it."""
    safe_q = jnp.where(n > 0, q, parent_q)
    lo = jnp.minimum(parent_q, safe_q.min())
    hi = jnp.maximum(parent_q, safe_q.max())
    return (jnp.where(n > 0, q, lo) - lo) / jnp.maximum(hi - lo, eps)


def random_q_cases(num_cases, unvisited):
    rng = np.random.default_rng(0)
    for _ in range(num_cases):
        q = rng.uniform(-1, 1, size=6).astype(np.float32)
        n = rng.integers(1, 5, size=6)
        if unvisited:
            n[rng.choice(6, size=3, replace=False)] = 0
            # unvisited children read as the tree's null value
            q = np.where(n > 0, q, 0.0).astype(np.float32)
        yield jnp.array(q), jnp.array(n), jnp.float32(rng.uniform(-1, 1))


def test_normalize_q_values_matches_mctx_when_all_children_visited():
    for q, n, parent_q in random_q_cases(20, unvisited=False):
        np.testing.assert_allclose(
            normalize_q_values(q, n, parent_q, EPS),
            mctx_qtransform(q, n, parent_q, EPS),
            atol=1e-6,
        )


def test_normalize_q_values_ignores_unvisited_children():
    q, n, parent_q = jnp.array([0.6, 0.9, 0.0, 0.0]), jnp.array([3, 3, 0, 0]), 0.75
    np.testing.assert_allclose(
        normalize_q_values(q, n, parent_q, EPS), [0.0, 1.0, 0.0, 0.0], atol=1e-6
    )

    for q, n, parent_q in random_q_cases(20, unvisited=True):
        np.testing.assert_allclose(
            normalize_q_values(q, n, parent_q, EPS),
            mctx_qtransform(q, n, parent_q, EPS),
            atol=1e-6,
        )


def test_bounded_q_values_maps_the_fixed_range_unvisited_children_included():
    # an unvisited child holds the selector's first-play urgency, mapped like any other value
    q = jnp.array([-1.0, 0.0, 1.0, 0.5, -0.5])
    n = jnp.array([1, 2, 3, 4, 0])
    np.testing.assert_allclose(
        bounded_q_values(q, n, 0.9, EPS), [0.0, 0.5, 1.0, 0.75, 0.25], atol=1e-6
    )


def test_bounded_q_values_keeps_how_far_apart_values_are():
    # min-max stretches any two values to 0 and 1; fixed bounds keep their gap
    n = jnp.array([1, 1])
    for q in (jnp.array([0.5, 0.6]), jnp.array([-0.9, 0.9])):
        np.testing.assert_allclose(normalize_q_values(q, n, q[0], EPS), [0.0, 1.0])
    np.testing.assert_allclose(
        bounded_q_values(jnp.array([0.5, 0.6]), n, 0.5, EPS), [0.75, 0.8], atol=1e-6
    )


def root_only_tree(prior):
    node = MCTS.new_node(
        policy=jnp.asarray(prior, dtype=jnp.float32),
        value=0.0,
        embedding=jnp.zeros(()),
        terminated=False,
    )
    return init_mcts_tree(8, len(prior), node).set_root(node)


def test_puct_with_no_visits_picks_highest_prior():
    for prior in ([0.1, 0.2, 0.6, 0.1], [0.7, 0.1, 0.1, 0.1], [0.05, 0.05, 0.1, 0.8]):
        tree = root_only_tree(prior)
        assert PUCTSelector()(KEY, tree, tree.ROOT_INDEX, -1.0) == np.argmax(prior)


def visited_tree(prior, root_q, child_n, child_q):
    """Root with every child visited: `child_q` is from each child's perspective, the root's `n` is 1 + the children's."""
    prior, child_n, child_q = (np.asarray(x) for x in (prior, child_n, child_q))
    root = replace(
        MCTS.new_node(
            policy=jnp.asarray(prior, dtype=jnp.float32),
            value=0.0,
            embedding=jnp.zeros(()),
            terminated=False,
        ),
        n=jnp.array(1 + child_n.sum(), dtype=jnp.int32),
        q=jnp.float32(root_q),
    )
    tree = init_mcts_tree(8, len(prior), root).set_root(root)
    for action, (n, q) in enumerate(zip(child_n, child_q)):
        child = replace(
            MCTS.new_node(
                policy=jnp.zeros(len(prior)),
                value=0.0,
                embedding=jnp.zeros(()),
                terminated=False,
            ),
            n=jnp.array(n, dtype=jnp.int32),
            q=jnp.float32(q),
        )
        tree = tree.add_node(tree.ROOT_INDEX, action, child)
    return tree


@pytest.mark.parametrize(
    "selector", [PUCTSelector(), PUCTSelector(q_transform=normalize_q_values)]
)
def test_selectors_never_choose_a_move_without_prior(selector):
    # illegal moves have no prior; however bad the legal moves' values are for the player to move
    # (they're the children's, from their side), their exploration bonus keeps them ahead
    tree = visited_tree(
        prior=[0.5, 0.0, 0.5, 0.0],
        root_q=0.9,
        child_n=[20, 0, 20, 0],
        child_q=[1, 0, 1, 0],
    )

    assert int(selector(KEY, tree, tree.ROOT_INDEX, -1.0)) in (0, 2)


@pytest.mark.parametrize(
    "selector", [PUCTSelector(), PUCTSelector(q_transform=normalize_q_values)]
)
def test_selectors_break_exact_ties_at_random(selector):
    # every child has the same prior, visits and value: only the key decides
    tree = visited_tree(
        prior=[0.25] * 4, root_q=0.0, child_n=[3] * 4, child_q=[0.2] * 4
    )
    select = jax.jit(lambda key: selector(key, tree, tree.ROOT_INDEX, -1.0))

    assert {int(select(jax.random.PRNGKey(seed))) for seed in range(32)} == {0, 1, 2, 3}
    assert int(select(KEY)) == int(select(KEY))


@pytest.mark.parametrize(
    "selector", [PUCTSelector(), PUCTSelector(q_transform=normalize_q_values)]
)
def test_tie_breaking_never_overturns_a_strict_preference(selector):
    # child 2 is ahead by 1e-5 in value: far more than the noise
    tree = visited_tree(
        prior=[0.25] * 4, root_q=0.0, child_n=[3] * 4, child_q=[0.2, 0.2, 0.19999, 0.2]
    )
    select = jax.jit(lambda key: selector(key, tree, tree.ROOT_INDEX, -1.0))

    assert {int(select(jax.random.PRNGKey(seed))) for seed in range(32)} == {2}


def test_random_argmax_picks_the_highest_noise_of_the_highest_scores():
    # scores from a few levels, so most rows tie; the reference is a max, then an argmax of the
    # same noise among the tied
    keys = jax.random.split(KEY, 256)
    scores = jax.random.randint(KEY, (256, 65), 0, 4).astype(jnp.float32) / 3

    def reference(key, row):
        noise = tie_noise(key, row.shape)
        return jnp.where(row == row.max(), noise, -1.0).argmax()

    assert np.array_equal(
        jax.vmap(random_argmax)(keys, scores), jax.vmap(reference)(keys, scores)
    )


def test_ties_are_broken_evenly():
    # 4 tied of 6, over 4000 keys as a traversal makes them (folded in): each about a quarter
    scores = jnp.array([1.0, 0.5, 1.0, 1.0, 0.0, 1.0])
    keys = jax.vmap(lambda i: jax.random.fold_in(KEY, i))(jnp.arange(4000))
    picks = np.asarray(jax.vmap(random_argmax, (0, None))(keys, scores))

    counts = np.bincount(picks, minlength=6)
    assert counts[1] == counts[4] == 0
    assert np.all(np.abs(counts[[0, 2, 3, 5]] - 1000) < 100)


@pytest.mark.parametrize(
    "c1, c2, expected", [(1.25, 19652, 0), (1.25, 1.0, 3), (3.0, 19652, 3)]
)
def test_puct_with_min_max_matches_muzero_ucb_score(c1, c2, expected):
    """MuZero pseudocode `ucb_score` without known bounds (its Atari setting), with values min-max
    normalized over the parent and its children."""
    prior = np.array([0.1, 0.5, 0.15, 0.25])
    child_n = np.array([4, 10, 1, 3])
    child_q = np.array([-0.5, 0.2, 0.3, -0.1])
    root_q, discount = 0.1, -1.0
    tree = visited_tree(prior, root_q, child_n, child_q)

    parent_n = 1 + child_n.sum()
    value = discount * child_q
    lo, hi = min(root_q, value.min()), max(root_q, value.max())
    value_score = (value - lo) / (hi - lo)
    pb_c = (np.log((parent_n + c2 + 1) / c2) + c1) * np.sqrt(parent_n) / (child_n + 1)
    ucb = value_score + pb_c * prior
    assert np.argmax(ucb) == expected

    assert (
        PUCTSelector(c_init=c1, c_base=c2, q_transform=normalize_q_values)(
            KEY, tree, tree.ROOT_INDEX, discount
        )
        == expected
    )


def test_puct_matches_alphazero_and_muzero_board_game_ucb_score():
    """MuZero pseudocode `ucb_score` for board games, whose values are normalized by
    `KnownBounds(-1, 1)`: here it picks a different action than min-max normalization."""
    prior = np.array([0.1, 0.5, 0.15, 0.25])
    child_n = np.array([4, 10, 1, 3])
    child_q = np.array([-0.5, 0.2, 0.3, -0.1])
    root_q, discount, c1, c2 = 0.1, -1.0, 1.25, 19652
    tree = visited_tree(prior, root_q, child_n, child_q)

    parent_n = 1 + child_n.sum()
    value_score = (discount * child_q + 1) / 2
    pb_c = (np.log((parent_n + c2 + 1) / c2) + c1) * np.sqrt(parent_n) / (child_n + 1)
    ucb = value_score + pb_c * prior
    assert np.argmax(ucb) == 3

    assert PUCTSelector()(KEY, tree, tree.ROOT_INDEX, discount) == 3
    min_max = PUCTSelector(q_transform=normalize_q_values)
    assert min_max(KEY, tree, tree.ROOT_INDEX, discount) == 0


# first-play urgency


def node_with_children(prior, q, child_n, child_q, at_root=True):
    """A tree with a node of prior `prior` and value `q` (its own side's), its children's visits
    `child_n` and values `child_q` (theirs), and its own visits 1 + theirs: the root, or with
    `at_root` False the root's only child. Returns the tree and the node's index."""
    prior, child_n, child_q = (np.asarray(x) for x in (prior, child_n, child_q))

    def node(policy, n, value):
        return replace(
            MCTS.new_node(
                policy=jnp.asarray(policy, dtype=jnp.float32),
                value=0.0,
                embedding=jnp.zeros(()),
                terminated=False,
            ),
            n=jnp.array(n, dtype=jnp.int32),
            q=jnp.float32(value),
        )

    parent = node(prior, 1 + child_n.sum(), q)
    tree = init_mcts_tree(16, len(prior), parent)
    if at_root:
        tree, index = tree.set_root(parent), tree.ROOT_INDEX
    else:
        top = node(np.eye(len(prior))[0], 2 + child_n.sum(), -q)
        tree = tree.set_root(top).add_node(tree.ROOT_INDEX, 0, parent)
        index = 1
    for action, (n, value) in enumerate(zip(child_n, child_q)):
        if n > 0:
            tree = tree.add_node(index, action, node(np.zeros(len(prior)), n, value))
    return tree, index


def reference_puct(prior, q, child_n, child_q, fpu, c_init=1.25, c_base=19652):
    """PUCT's scores over the legal moves (positive prior), -inf elsewhere: an unvisited child's
    value is the FPU's (Leela Zero's, Lc0's, KataGo's reduction by the visited prior's square
    root when relative), every value mapped from [-1, 1] to [0, 1]."""
    prior, child_n, child_q = (
        np.asarray(x, dtype=np.float64) for x in (prior, child_n, child_q)
    )
    visited = child_n > 0
    if fpu.relative:
        unvisited = q - fpu.value * np.sqrt(prior[visited].sum())
    else:
        unvisited = fpu.value
    value = np.where(visited, -child_q, unvisited)
    parent_n = 1 + child_n.sum()
    c = c_init + np.log((parent_n + c_base + 1) / c_base)
    score = (value + 1) / 2 + c * prior * np.sqrt(parent_n) / (child_n + 1)
    return np.where(prior > 0, score, -np.inf)


FPUS = [
    FPU(),
    FPU(0.0),
    FPU(1.0),
    FPU(0.0, relative=True),
    FPU(0.2, relative=True),
    FPU(0.6, relative=True),
    FPU(-0.3, relative=True),
]


@pytest.mark.parametrize(
    "text, fpu",
    [
        ("-1", FPU(-1.0)),
        ("0", FPU(0.0)),
        ("0.5", FPU(0.5)),
        ("parent", FPU(0.0, relative=True)),
        ("parent-0.2", FPU(0.2, relative=True)),
        ("parent+0.1", FPU(-0.1, relative=True)),
    ],
)
def test_fpu_parses_and_prints_its_forms(text, fpu):
    assert FPU.parse(text) == fpu
    assert str(fpu) == text


@pytest.mark.parametrize("text", ["parent0.2", "parents", "loss", ""])
def test_fpu_rejects_other_forms(text):
    with pytest.raises(ValueError):
        FPU.parse(text)


def test_the_default_fpu_is_a_loss():
    assert PUCTSelector().fpu == PUCTSelector().root_fpu == FPU(-1.0)


@pytest.mark.parametrize("fpu", FPUS, ids=str)
@pytest.mark.parametrize("at_root", [True, False], ids=["root", "below"])
def test_puct_with_an_fpu_matches_the_reference(fpu, at_root):
    rng = np.random.default_rng(0)
    selector = PUCTSelector(fpu=fpu)
    for _ in range(40):
        prior = rng.dirichlet(np.ones(6)) * (rng.random(6) < 0.8)
        prior = (prior / max(prior.sum(), 1e-9)).astype(np.float32)
        if not (prior > 0).any():
            continue
        child_n = rng.integers(0, 4, size=6) * (prior > 0)
        child_q = rng.uniform(-1, 1, size=6).astype(np.float32)
        q = np.float32(rng.uniform(-1, 1))
        tree, index = node_with_children(prior, q, child_n, child_q, at_root)

        score = reference_puct(prior, q, child_n, child_q, fpu)
        best = np.flatnonzero(score >= score.max() - 1e-6)
        assert int(selector(KEY, tree, index, -1.0)) in best


@pytest.mark.parametrize(
    "fpu, expected",
    [(FPU(-1.0), -1.0), (FPU(0.0), 0.0), (FPU(0.0, relative=True), 0.3)]
    + [(FPU(0.2, relative=True), 0.3 - 0.2 * np.sqrt(0.6))],
    ids=str,
)
def test_unvisited_children_take_the_fpus_value(fpu, expected):
    # children 0 and 2 visited: 0.6 of the prior
    prior = np.array([0.4, 0.3, 0.2, 0.1], dtype=np.float32)
    tree, index = node_with_children(prior, 0.3, [5, 0, 3, 0], [0.1, 0, -0.2, 0])
    node = tree.data_at(index)
    visited = tree.get_child_data("n", index) > 0

    q = PUCTSelector(fpu=fpu).unvisited_q(node, True, visited)

    assert float(q) == pytest.approx(expected, abs=1e-6)


def test_a_higher_fpu_tries_an_unvisited_move_sooner():
    # move 1 is unvisited, with a low prior; move 0's value is good for the player to move. A loss
    # FPU keeps going down move 0, a parent FPU tries move 1
    prior, q, child_n, child_q = [0.9, 0.1], 0.6, [8, 0], [-0.6, 0.0]
    tree, index = node_with_children(prior, q, child_n, child_q)

    assert int(PUCTSelector(fpu=FPU(-1.0))(KEY, tree, index, -1.0)) == 0
    assert int(PUCTSelector(fpu=FPU(0.0, relative=True))(KEY, tree, index, -1.0)) == 1


@pytest.mark.parametrize("at_root", [True, False], ids=["root", "below"])
def test_the_root_takes_its_own_fpu(at_root):
    prior, q, child_n, child_q = [0.9, 0.1], 0.6, [8, 0], [-0.6, 0.0]
    tree, index = node_with_children(prior, q, child_n, child_q, at_root)
    selector = PUCTSelector(fpu=FPU(-1.0), root_fpu=FPU(0.0, relative=True))

    assert int(selector(KEY, tree, index, -1.0)) == (1 if at_root else 0)


# legal actions: a positive prior


ILLEGAL_CASES = {
    # every legal move visited and lost for the player to move: an FPU above -1 rates the illegal,
    # unvisited moves higher
    "all-lost": ([0.5, 0.0, 0.5, 0.0], 0.0, [10, 0, 10, 0], [1.0, 0.0, 1.0, 0.0]),
    # legal priors that underflowed to the smallest normal float, beside a near-certain move
    "underflowed": (
        [1.0, np.finfo(np.float32).tiny, 0.0, np.finfo(np.float32).tiny],
        0.0,
        [6, 0, 0, 0],
        [1.0, 0.0, 0.0, 0.0],
    ),
    # no visits at all, so no exploration bonus anywhere
    "unvisited-node": ([0.25, 0.0, 0.75, 0.0], 0.0, [0, 0, 0, 0], [0.0] * 4),
}


@pytest.mark.parametrize("q_transform", [bounded_q_values, normalize_q_values])
@pytest.mark.parametrize("fpu", FPUS + [FPU(-1.0, relative=True)], ids=str)
@pytest.mark.parametrize("case", ILLEGAL_CASES, ids=str)
def test_illegal_moves_are_never_chosen(case, fpu, q_transform):
    prior, q, child_n, child_q = ILLEGAL_CASES[case]
    tree, index = node_with_children(prior, q, child_n, child_q)
    if case == "unvisited-node":
        tree = tree.update_node(index, replace(tree.data_at(index), n=jnp.int32(0)))
    selector = PUCTSelector(fpu=fpu, q_transform=q_transform)
    select = jax.jit(jax.vmap(lambda key: selector(key, tree, index, -1.0)))

    picks = np.asarray(select(jax.random.split(KEY, 64)))

    assert (np.asarray(prior)[picks] > 0).all()


def test_an_underflowed_legal_move_is_still_tried():
    # a winning FPU tries every unvisited legal move before revisiting a lost one, however low its
    # prior
    tiny = np.finfo(np.float32).tiny
    prior = [1.0, tiny, 0.0, 0.0]
    tree, index = node_with_children(prior, 0.0, [6, 0, 0, 0], [1.0, 0.0, 0.0, 0.0])

    assert int(PUCTSelector(fpu=FPU(1.0))(KEY, tree, index, -1.0)) == 1


# KataGo forced playouts


def test_forced_playouts_overrides_puct_for_visited_root_children():
    # total child visits = 100; child 1 has prior 0.16 => n_forced = floor(sqrt(2 * 0.16 * 100)) = 5.
    # child 2 is unvisited with prior 0.05 => n_forced = 3, U = 1.25 * 0.05 * 10 = 0.625 < Q0+U0 ~ 0.99.
    # Even though child 1 has terrible Q (-0.9 for root, stored as +0.9 for child) and child 0 has
    # great Q (+0.8 for root, stored as -0.8 for child), forced playouts picks child 1 while n < 5.
    prior = [0.79, 0.16, 0.05]
    tree, index = node_with_children(
        prior, 0.7, [98, 2, 0], [-0.8, 0.9, 0.0], at_root=True
    )
    selector = PUCTSelector(forced_playouts_k=2.0)

    # Child 1 (n=2 < 5) is forced; child 2 (n=0, unvisited) is NOT forced.
    assert int(selector(KEY, tree, index, -1.0)) == 1
    assert int(PUCTSelector()(KEY, tree, index, -1.0)) == 0

    # Once child 1 reaches n=5, normal PUCT resumes and picks child 0.
    tree_done, _ = node_with_children(
        prior, 0.7, [95, 5, 0], [-0.8, 0.9, 0.0], at_root=True
    )
    assert int(selector(KEY, tree_done, index, -1.0)) == 0


def test_forced_playouts_inactive_below_root_and_on_fast_searches():
    prior = [0.79, 0.16, 0.05]
    selector = PUCTSelector(forced_playouts_k=2.0)

    # Below the root: never forced
    tree_below, idx_below = node_with_children(
        prior, 0.7, [98, 2, 0], [-0.8, 0.9, 0.0], at_root=False
    )
    assert int(selector(KEY, tree_below, idx_below, -1.0)) == 0

    # Fast PCR search at the root: never forced
    tree_root, idx_root = node_with_children(
        prior, 0.7, [98, 2, 0], [-0.8, 0.9, 0.0], at_root=True
    )
    tree_fast = replace(tree_root, fast=jnp.array(True))
    assert int(selector(KEY, tree_fast, idx_root, -1.0)) == 0


def test_forced_playouts_config_recorded():
    assert PUCTSelector().get_config()["forced_playouts_k"] == 0.0
    assert PUCTSelector(forced_playouts_k=2.0).get_config()["forced_playouts_k"] == 2.0


# Parent-centered margin PUCT (donnager SynchroMargin parity)


@pytest.mark.parametrize("parent_m", [-30.0, 0.0, 30.0])
def test_margin_puct_centers_visited_children_around_parent_margin(parent_m):
    # Children's stored Q values are from the child's side (negated by discount=-1).
    # Child 0 is +4 discs above parent_m, child 1 is -4 discs below parent_m, child 2 is unvisited.
    tau = 8.0
    child_from_parent = [parent_m + 4.0, parent_m - 4.0, 0.0]
    stored_child_q = [-q for q in child_from_parent]
    prior = [0.45, 0.45, 0.10]
    tree, index = node_with_children(prior, parent_m, [10, 10, 0], stored_child_q)
    selector = PUCTSelector(fpu=FPU(-1.0), margin_tau=tau)

    node = tree.data_at(index)
    q = selector.child_q(
        node,
        tree.get_child_data("q", index) * -1.0,
        tree.get_child_data("n", index),
        True,
    )
    # Visited: sigmoid(2 * (±4) / 8) = sigmoid(±1); unvisited with FPU(-1.0): (-1 + 1)/2 = 0.0
    expected = [
        float(jax.nn.sigmoid(1.0)),
        float(jax.nn.sigmoid(-1.0)),
        0.0,
    ]
    np.testing.assert_allclose(np.asarray(q), expected, rtol=1e-6, atol=1e-6)
    # Selection prefers child 0 regardless of parent_m (-30, 0, or +30)
    assert int(selector(KEY, tree, index, -1.0)) == 0


def test_margin_puct_applies_relative_fpu_on_centered_unit_scale():
    # Matches donnager/src/search.rs:2336-2338: unvisited = (clamp(0 - R * sqrt(visited_prior), -1, 1) + 1) / 2
    prior = [0.64, 0.36]
    # Child 0 visited at +20 discs (stored -20), parent at +20 discs, child 1 unvisited.
    tree, index = node_with_children(prior, 20.0, [5, 0], [-20.0, 0.0])
    selector = PUCTSelector(fpu=FPU.parse("parent-0.25"), margin_tau=8.0)

    node = tree.data_at(index)
    q = selector.child_q(
        node,
        tree.get_child_data("q", index) * -1.0,
        tree.get_child_data("n", index),
        False,
    )
    # visited_prior = 0.64 => sqrt = 0.8 => unit fpu = -0.25 * 0.8 = -0.2 => [0, 1] value = 0.4
    np.testing.assert_allclose(np.asarray(q), [0.5, 0.4], rtol=1e-6, atol=1e-6)


def test_margin_tau_validation_and_config():
    assert PUCTSelector().get_config()["margin_tau"] is None
    assert PUCTSelector(margin_tau=8.0).get_config()["margin_tau"] == 8.0
    with pytest.raises(ValueError, match="margin_tau"):
        PUCTSelector(margin_tau=0.0)
    with pytest.raises(ValueError, match="margin_tau"):
        PUCTSelector(margin_tau=-4.0)
