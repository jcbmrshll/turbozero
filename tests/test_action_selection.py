from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from turbozero.evaluators.mcts.action_selection import FPU, PUCTSelector, random_argmax
from turbozero.evaluators.mcts.state import MCTSNode, init_mcts_tree

KEY = jax.random.PRNGKey(0)


def new_node(policy, value, embedding, terminated):
    """An evaluated node, visited once."""
    return MCTSNode(
        n=jnp.array(1, dtype=jnp.int32),
        p=policy,
        q=jnp.array(value, dtype=jnp.float32),
        terminated=jnp.array(terminated, dtype=jnp.bool_),
        embedding=embedding,
    )


def root_only_tree(prior):
    node = new_node(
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
    """A root whose children have `child_n` visits (unvisited ones aren't in the tree) and values
    `child_q`, from each child's perspective; the root's `n` is 1 + the children's."""
    prior, child_n, child_q = (np.asarray(x) for x in (prior, child_n, child_q))
    root = replace(
        new_node(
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
        if n == 0:
            continue
        child = replace(
            new_node(
                policy=jnp.zeros(len(prior)),
                value=0.0,
                embedding=jnp.zeros(()),
                terminated=False,
            ),
            n=jnp.array(n, dtype=jnp.int32),
            q=jnp.float32(q),
        )
        tree = tree.set_child(tree.ROOT_INDEX, action, child)
    return tree


def test_puct_never_chooses_a_move_without_prior():
    selector = PUCTSelector()
    # illegal moves have no prior; however bad the legal moves' values are for the player to move
    # (they're the children's, from their side), their exploration bonus keeps them ahead
    tree = visited_tree(
        prior=[0.5, 0.0, 0.5, 0.0],
        root_q=0.9,
        child_n=[20, 0, 20, 0],
        child_q=[1, 0, 1, 0],
    )

    assert int(selector(KEY, tree, tree.ROOT_INDEX, -1.0)) in (0, 2)


def test_puct_breaks_exact_ties_at_random():
    selector = PUCTSelector()
    # every child has the same prior, visits and value: only the key decides
    tree = visited_tree(
        prior=[0.25] * 4, root_q=0.0, child_n=[3] * 4, child_q=[0.2] * 4
    )
    select = jax.jit(lambda key: selector(key, tree, tree.ROOT_INDEX, -1.0))

    assert {int(select(jax.random.PRNGKey(seed))) for seed in range(32)} == {0, 1, 2, 3}
    assert int(select(KEY)) == int(select(KEY))


def test_tie_breaking_never_overturns_a_strict_preference():
    selector = PUCTSelector()
    # child 2 is ahead by 1e-5 in value: far more than the noise
    tree = visited_tree(
        prior=[0.25] * 4, root_q=0.0, child_n=[3] * 4, child_q=[0.2, 0.2, 0.19999, 0.2]
    )
    select = jax.jit(lambda key: selector(key, tree, tree.ROOT_INDEX, -1.0))

    assert {int(select(jax.random.PRNGKey(seed))) for seed in range(32)} == {2}


def tie_noise(key, shape):
    """`random_argmax`'s noise: murmur3's finalizer of the key and each index."""
    bits = jax.random.key_data(key).astype(jnp.uint32)
    index = jax.lax.broadcasted_iota(jnp.uint32, shape, len(shape) - 1)
    x = bits[0] ^ (index * jnp.uint32(0x9E3779B1)) ^ (bits[1] * jnp.uint32(0x85EBCA77))
    x = (x ^ (x >> 16)) * jnp.uint32(0x85EBCA6B)
    x = (x ^ (x >> 13)) * jnp.uint32(0xC2B2AE35)
    x = x ^ (x >> 16)
    return (x >> 8).astype(jnp.float32) / (1 << 24)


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


ALL_VISITED = [4, 10, 1, 3]
ONE_UNVISITED = [4, 10, 0, 3]


@pytest.mark.parametrize(
    "child_n, discount, c1, c2, expected",
    [
        (ALL_VISITED, -1.0, 1.25, 19652, 3),
        (ALL_VISITED, -1.0, 1.25, 1.0, 2),
        (ALL_VISITED, -1.0, 0.1, 19652, 0),
        # a positive discount (single-player): the children's values are the root's
        (ALL_VISITED, 1.0, 1.25, 19652, 2),
        # an unvisited child scores 0 for its value, a loss; at 0.5 it would win
        # each of these
        (ONE_UNVISITED, -1.0, 1.25, 19652, 3),
        (ONE_UNVISITED, -1.0, 0.5, 19652, 0),
        (ONE_UNVISITED, 1.0, 1.25, 19652, 1),
    ],
)
def test_puct_matches_alphazero_and_muzero_ucb_score(
    child_n, discount, c1, c2, expected
):
    """MuZero pseudocode `ucb_score` for board games, whose values are normalized by
    `KnownBounds(-1, 1)`; an unvisited child's value score is 0."""
    prior = np.array([0.1, 0.5, 0.15, 0.25])
    child_n = np.array(child_n)
    child_q = np.array([-0.5, 0.2, 0.3, -0.1])
    root_q = 0.1
    tree = visited_tree(prior, root_q, child_n, child_q)

    parent_n = 1 + child_n.sum()
    value_score = np.where(child_n > 0, (discount * child_q + 1) / 2, 0.0)
    pb_c = (np.log((parent_n + c2 + 1) / c2) + c1) * np.sqrt(parent_n) / (child_n + 1)
    ucb = value_score + pb_c * prior
    assert np.argmax(ucb) == expected

    selector = PUCTSelector(c_init=c1, c_base=c2)
    assert selector(KEY, tree, tree.ROOT_INDEX, discount) == expected


# first-play urgency


def node_with_children(prior, q, child_n, child_q, at_root=True):
    """A tree with a node of prior `prior` and value `q` (its own side's), its children's visits
    `child_n` and values `child_q` (theirs), and its own visits 1 + theirs: the root, or with
    `at_root` False the root's only child. Returns the tree and the node's index."""
    prior, child_n, child_q = (np.asarray(x) for x in (prior, child_n, child_q))

    def node(policy, n, value):
        return replace(
            new_node(
                policy=jnp.asarray(policy, dtype=jnp.float32),
                value=value,
                embedding=jnp.zeros(()),
                terminated=False,
            ),
            n=jnp.array(n, dtype=jnp.int32),
        )

    parent = node(prior, 1 + child_n.sum(), q)
    tree = init_mcts_tree(16, len(prior), parent)
    if at_root:
        tree, index = tree.set_root(parent), tree.ROOT_INDEX
    else:
        top = node(np.eye(len(prior))[0], 2 + child_n.sum(), -q)
        tree = tree.set_root(top).set_child(tree.ROOT_INDEX, 0, parent)
        index = 1
    for action, (n, value) in enumerate(zip(child_n, child_q)):
        if n > 0:
            tree = tree.set_child(index, action, node(np.zeros(len(prior)), n, value))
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


@pytest.mark.parametrize("fpu", FPUS + [FPU(-1.0, relative=True)], ids=str)
@pytest.mark.parametrize("case", ILLEGAL_CASES, ids=str)
def test_illegal_moves_are_never_chosen(case, fpu):
    prior, q, child_n, child_q = ILLEGAL_CASES[case]
    tree, index = node_with_children(prior, q, child_n, child_q)
    if case == "unvisited-node":
        tree = tree.update_node(index, replace(tree.data_at(index), n=jnp.int32(0)))
    selector = PUCTSelector(fpu=fpu)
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
