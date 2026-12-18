"""MCTS: each step of a search (root update, traversal, expansion, backpropagation, eviction,
action choice, tree reuse) called on small hand-built trees of a fixed-length environment, and a
few whole searches on tic-tac-toe for what only a search shows: tactics, and its bookkeeping over
many iterations, in a tree with room to spare and in one too small for it."""

import re
from dataclasses import replace
from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from core.evaluators.alphazero import AlphaZero
from core.evaluators.mcts.action_selection import FPU, MCTSActionSelector, PUCTSelector
from core.evaluators.mcts.mcts import MARGIN_VALUE_SCALE, MCTS, PlayoutCap
from core.evaluators.mcts.policy_targets import CompletedQ, PrunedVisitCounts
from core.evaluators.mcts.weighted_mcts import WeightedMCTS, WeightedMCTSNode

AZ_MCTS = AlphaZero(MCTS)
AZ_WEIGHTED = AlphaZero(WeightedMCTS)

# the two ways of backing values up
BACKUPS = [pytest.param(MCTS, id="MCTS"), pytest.param(WeightedMCTS, id="WeightedMCTS")]

NULL = -1


@pytest.fixture(scope="module")
def env(fixed_length_env):
    """A two-player environment with 3 actions, whose games last longer than any test's tree."""
    return fixed_length_env(length=10, num_actions=3)


def fixed_eval_fn(logits, value=0.0):
    """An evaluation function giving every state `logits` and `value`."""
    logits = jnp.asarray(logits, dtype=jnp.float32)

    def eval_fn(state, params, key):  # pylint: disable=unused-argument
        return logits, jnp.array(value, dtype=jnp.float32)

    return eval_fn


def varying_eval_fn(state, params, key):  # pylint: disable=unused-argument
    """An evaluation function whose value differs from one move to the next."""
    return jnp.array([0.5, 0.0, -0.5]), jnp.sin(state.step.astype(jnp.float32))


def state_eval_fn(state, params, key):  # pylint: disable=unused-argument
    """An evaluation function whose policy and value both differ from one move to the next (none
    of its arithmetic is constant, for XLA to fold where it would compute it at runtime)."""
    step = state.step.astype(jnp.float32)
    return jnp.array([0.5, 0.0, -0.5]) * jnp.cos(step), jnp.sin(step)


class FirstAction(MCTSActionSelector):
    """Always chooses action 0, so that a test decides where a traversal goes."""

    def __call__(self, key, tree, index, discount):
        return jnp.array(0, dtype=jnp.int32)


def make_mcts(
    cls=MCTS,
    num_actions=3,
    max_nodes=8,
    eval_fn=None,
    logits=None,
    value=0.0,
    selector=None,
    num_iterations=1,
    **kwargs,
):
    """An MCTS evaluator (of class `cls`) whose evaluation function gives every state `logits`
    (uniform by default) and `value`, unless it's `eval_fn`."""
    if eval_fn is None:
        eval_fn = fixed_eval_fn(
            logits if logits is not None else jnp.zeros(num_actions), value
        )
    return cls(
        eval_fn=eval_fn,
        action_selector=selector if selector is not None else PUCTSelector(),
        branching_factor=num_actions,
        max_nodes=max_nodes,
        num_iterations=num_iterations,
        **kwargs,
    )


def build_tree(search, env, nodes):
    """A tree of `search` holding `env`'s positions: `nodes` are (parent, action, n, q) for each node
    in the order they're added, the root's (None, None, n, q). Each node holds the position its moves
    lead to, and a uniform policy over its legal moves."""
    root_state, root_meta = env.init_fn(jax.random.PRNGKey(0))
    tree = search.init(template_embedding=root_state)
    states = []
    for parent, action, n, q in nodes:
        if parent is None:
            state, meta = root_state, root_meta
        else:
            state, meta = env.step_fn(states[parent], action)
        states.append(state)
        node = replace(
            search.new_node(
                policy=meta.action_mask / meta.action_mask.sum(),
                value=q,
                embedding=state,
                terminated=meta.terminated,
            ),
            n=jnp.array(n, dtype=jnp.int32),
        )
        tree = (
            tree.set_root(node)
            if parent is None
            else tree.add_node(parent, action, node)
        )
    return tree


# a full tree of 6 nodes: the root (10 visits) has children 1 (4 visits) along action 0 and 2 (5
# visits) along action 1; 1 has leaves 3 (1 visit) and 4 (2 visits), and 2 has leaf 5 (1 visit)
FULL = [
    (None, None, 10, 0.0),
    (0, 0, 4, 0.0),
    (0, 1, 5, 0.0),
    (1, 0, 1, 0.0),
    (1, 1, 2, 0.0),
    (2, 0, 1, 0.0),
]
# a single path of 4 nodes along action 0
CHAIN = [(None, None, 4, 0.0), (0, 0, 3, 0.0), (1, 0, 2, 0.0), (2, 0, 1, 0.0)]


def root(tree):
    return tree.data_at(tree.ROOT_INDEX)


def root_child_visits(tree):
    return tree.get_child_data("n", tree.ROOT_INDEX)


def masked_softmax(logits, mask):
    return jax.nn.softmax(jnp.where(jnp.asarray(mask), jnp.asarray(logits), -jnp.inf))


def assert_consistent(tree):
    """Parents and edges agree, and every node has at least one visit more than its children
    (exactly one more, but for the visits of evicted leaves)."""
    parents, edge_map, n = map(np.asarray, (tree.parents, tree.edge_map, tree.data.n))
    used = int(tree.next_free_idx)
    for i in range(used):
        children = edge_map[i][edge_map[i] != tree.NULL_INDEX]
        assert (children < used).all() and (parents[children] == i).all()
        assert n[i] >= 1 + n[children].sum()
        if i != tree.ROOT_INDEX:
            assert (edge_map[parents[i]] == i).sum() == 1


def assert_trees_equal(a, b):
    jax.tree.map(np.testing.assert_array_equal, a, b)


# the root


@pytest.mark.parametrize("cls", BACKUPS)
def test_update_root_evaluates_an_empty_root_with_a_masked_prior(fixed_length_env, cls):
    env = fixed_length_env(length=10, num_actions=3, action_mask=(True, False, True))
    search = make_mcts(cls, logits=[1.0, 5.0, 0.0], value=0.3)
    state, meta = env.init_fn(jax.random.PRNGKey(0))
    tree = search.init(template_embedding=state)

    tree = search.update_root(jax.random.PRNGKey(0), tree, state, None, meta)

    node = root(tree)
    np.testing.assert_allclose(
        node.p, masked_softmax([1.0, 5.0, 0.0], meta.action_mask), rtol=1e-6
    )
    assert int(node.n) == 1 and float(node.q) == pytest.approx(0.3)
    assert int(tree.next_free_idx) == 1
    # the network's evaluation is kept for the policy target
    np.testing.assert_allclose(
        jax.nn.softmax(tree.root_logits), node.p, rtol=1e-6, atol=1e-30
    )
    assert float(tree.root_value) == pytest.approx(0.3)


@pytest.mark.parametrize("cls", BACKUPS)
def test_update_root_keeps_a_reused_roots_visits_and_value(env, cls):
    search = make_mcts(cls, logits=[0.0, 1.0, 2.0], value=0.9)
    tree = build_tree(search, env, [(None, None, 5, -0.2), (0, 1, 4, 0.1)])
    state, meta = env.init_fn(jax.random.PRNGKey(0))

    tree = search.update_root(jax.random.PRNGKey(0), tree, state, None, meta)

    node = root(tree)
    assert int(node.n) == 5 and float(node.q) == pytest.approx(-0.2)
    # while the network's value kept for the policy target is the new evaluation's
    assert float(tree.root_value) == pytest.approx(0.9)
    if isinstance(node, WeightedMCTSNode):
        # the network's value too
        assert float(node.r) == pytest.approx(-0.2)
    # the prior is the new evaluation's
    np.testing.assert_allclose(node.p, jax.nn.softmax(jnp.array([0.0, 1.0, 2.0])))


@pytest.mark.parametrize(
    # a small alpha's Gamma draws underflow to 0 outside log space
    "alpha",
    [0.03, 0.3, 2.0],
)
def test_dirichlet_noise_is_mixed_into_the_root_prior_over_legal_moves_only(
    fixed_length_env, alpha
):
    mask = np.array([True, True, False, True, False, True])
    env = fixed_length_env(length=10, num_actions=6, action_mask=mask)
    logits = jnp.array([2.0, -1.0, 0.5, 0.0, 3.0, -2.0])
    epsilon = 0.25
    search = make_mcts(
        AZ_MCTS,
        num_actions=6,
        logits=logits,
        dirichlet_alpha=alpha,
        dirichlet_epsilon=epsilon,
    )
    state, meta = env.init_fn(jax.random.PRNGKey(0))
    tree = search.init(template_embedding=state)
    keys = jax.random.split(jax.random.PRNGKey(0), 1024)

    priors = jax.jit(
        jax.vmap(
            lambda key: (
                root(
                    search.update_root(
                        key, search.start_search(key, tree), state, None, meta
                    )
                ).p
            )
        )
    )(keys)

    np.testing.assert_allclose(priors.sum(axis=-1), 1.0, rtol=1e-5)
    np.testing.assert_array_equal(priors[:, ~mask], 0.0)
    # the noise differs from key to key
    assert not np.allclose(priors[0], priors[1])
    # what's left after taking out the network's share is the noise: a distribution
    # over the legal moves, carrying exactly `epsilon` of the root prior
    noise = (priors - (1 - epsilon) * masked_softmax(logits, mask)) / epsilon
    assert (noise > -1e-5).all()
    np.testing.assert_allclose(noise.sum(axis=-1), 1.0, rtol=1e-5)
    np.testing.assert_allclose(noise[:, ~mask], 0.0, atol=1e-6)
    # a symmetric Dirichlet: each legal move gets an equal share on average, spread as
    # Dirichlet(alpha)'s, (1/k)(1 - 1/k) / (k alpha + 1) over k legal moves
    k = mask.sum()
    np.testing.assert_allclose(noise[:, mask].mean(axis=0), 1 / k, atol=0.06)
    np.testing.assert_allclose(
        noise[:, mask].var(), (1 / k) * (1 - 1 / k) / (k * alpha + 1), rtol=0.15
    )


def test_drawing_the_root_noise_has_no_open_loops():
    # on GPU, each trip of a loop whose trip count XLA doesn't know waits on the host: self-play
    # starts searches (and draws their noise) for every environment at every check
    search = make_mcts(AZ_MCTS, num_actions=6, logits=jnp.zeros(6))
    keys = jax.random.split(jax.random.PRNGKey(0), 5)

    hlo = (
        jax.jit(jax.vmap(lambda key: search.root_noise(key, (6,))))
        .lower(keys)
        .compile()
        .as_text()
    )

    assert hlo is not None
    # (the random bits' hash rounds may stay a loop, of a known trip count)
    loops = [line for line in hlo.splitlines() if " while(" in line]
    assert all("known_trip_count" in line for line in loops)


def test_the_root_keeps_the_networks_policy_without_the_noise(fixed_length_env):
    mask = np.array([True, False, True, True])
    env = fixed_length_env(length=10, num_actions=4, action_mask=mask)
    logits = jnp.array([2.0, 1.0, 0.5, -1.0])
    search = make_mcts(AZ_MCTS, num_actions=4, logits=logits, dirichlet_epsilon=0.5)
    state, meta = env.init_fn(jax.random.PRNGKey(0))

    key = jax.random.PRNGKey(0)
    tree = search.start_search(key, search.init(template_embedding=state))
    tree = search.update_root(key, tree, state, None, meta)

    assert not np.allclose(root(tree).p, masked_softmax(logits, mask))
    np.testing.assert_allclose(
        jax.nn.softmax(tree.root_logits), masked_softmax(logits, mask), rtol=1e-6
    )


@pytest.mark.parametrize("cls", BACKUPS)
@pytest.mark.parametrize("temperature", [0.5, 2.0])
def test_the_prior_is_the_policys_softmax_at_its_temperature_at_every_node(
    fixed_length_env, cls, temperature
):
    mask = (True, False, True)
    env = fixed_length_env(length=10, num_actions=3, action_mask=mask)
    logits = jnp.array([1.0, 5.0, 0.0])
    search = make_mcts(
        cls, logits=logits, selector=FirstAction(), prior_temperature=temperature
    )
    state, meta = env.init_fn(jax.random.PRNGKey(0))
    tree = search.update_root(
        jax.random.PRNGKey(0), search.init(template_embedding=state), state, None, meta
    )

    tree = iterate(search, env)(jax.random.PRNGKey(0), tree)

    flattened = masked_softmax(logits / temperature, mask)
    np.testing.assert_allclose(root(tree).p, flattened, rtol=1e-6)
    np.testing.assert_allclose(tree.data_at(1).p, flattened, rtol=1e-6)
    # the policy target's logits are still the network's own
    np.testing.assert_allclose(
        jax.nn.softmax(tree.root_logits), masked_softmax(logits, mask), rtol=1e-6
    )


def test_the_prior_temperature_is_positive():
    with pytest.raises(ValueError, match="prior_temperature"):
        make_mcts(prior_temperature=0.0)


# choosing the move to play


def root_with_child_visits(search, env, visits):
    """A tree whose root has a child along action i visited `visits[i]` times (none for 0)."""
    return build_tree(
        search,
        env,
        [(None, None, 1 + sum(visits), 0.0)]
        + [(0, action, n, 0.0) for action, n in enumerate(visits) if n > 0],
    )


def test_temperature_zero_plays_a_most_visited_move(fixed_length_env):
    env = fixed_length_env(length=10, num_actions=4)
    search = make_mcts(num_actions=4, temperature=0.0)
    tree = root_with_child_visits(search, env, [3, 0, 5, 5])
    keys = jax.random.split(jax.random.PRNGKey(0), 64)

    actions, weights = jax.vmap(search.sample_root_action, in_axes=(0, None))(
        keys, tree
    )

    # ties are broken at random
    assert set(np.asarray(actions).tolist()) == {2, 3}
    np.testing.assert_allclose(weights[0], np.array([3, 0, 5, 5]) / 13, rtol=1e-6)


@pytest.mark.parametrize(
    "temperature, expected", [(1.0, [3, 0, 5, 5]), (0.5, [9, 0, 25, 25])]
)
def test_moves_are_sampled_by_their_visits_to_the_power_of_one_over_the_temperature(
    fixed_length_env, temperature, expected
):
    env = fixed_length_env(length=10, num_actions=4)
    search = make_mcts(num_actions=4, temperature=temperature)
    tree = root_with_child_visits(search, env, [3, 0, 5, 5])
    keys = jax.random.split(jax.random.PRNGKey(0), 4000)

    actions, weights = jax.jit(jax.vmap(search.sample_root_action, in_axes=(0, None)))(
        keys, tree
    )

    frequencies = np.bincount(np.asarray(actions), minlength=4) / len(keys)
    np.testing.assert_allclose(
        frequencies, np.array(expected) / sum(expected), atol=0.03
    )
    # the policy target is the visits, without the temperature
    np.testing.assert_allclose(weights[0], np.array([3, 0, 5, 5]) / 13, rtol=1e-6)


def test_the_move_is_chosen_by_visits_whatever_the_policy_target(fixed_length_env):
    env = fixed_length_env(length=10, num_actions=3)
    search = make_mcts(temperature=0.0, policy_target=CompletedQ())
    # action 0 is the most visited, but action 1 is worth more to the root's player
    tree = build_tree(
        search, env, [(None, None, 9, 0.0), (0, 0, 5, 0.5), (0, 1, 3, -0.5)]
    )

    action, weights = search.sample_root_action(jax.random.PRNGKey(0), tree)

    assert int(action) == 0
    np.testing.assert_allclose(weights, CompletedQ()(tree, search.discount))
    assert weights[1] > weights[0]


def test_the_action_values_are_the_root_childrens_values_for_the_root_player(
    fixed_length_env,
):
    env = fixed_length_env(length=10, num_actions=3)
    search = make_mcts()
    # children store their values for the player to move there, the root's opponent
    tree = build_tree(
        search, env, [(None, None, 9, 0.0), (0, 0, 5, 0.5), (0, 1, 3, -0.5)]
    )

    np.testing.assert_allclose(search.root_action_values(tree), [-0.5, 0.5, 0.0])


def test_a_root_without_visited_children_has_a_uniform_policy(fixed_length_env):
    env = fixed_length_env(length=10, num_actions=4)
    search = make_mcts(num_actions=4)
    tree = root_with_child_visits(search, env, [0, 0, 0, 0])

    _, weights = search.sample_root_action(jax.random.PRNGKey(0), tree)

    np.testing.assert_allclose(weights, 0.25)


# traversal, expansion and backpropagation


def test_traversal_follows_the_selector_to_an_unexpanded_edge(env):
    search = make_mcts(selector=FirstAction())
    tree = build_tree(search, env, CHAIN[:3])

    traversal = search.traverse(jax.random.PRNGKey(0), tree)

    assert np.asarray([traversal.parent, traversal.action]).tolist() == [2, 0]


def test_traversal_breaks_ties_with_its_key(env):
    # a root with no visited children and a uniform prior: every action scores the same
    search = make_mcts()
    tree = build_tree(search, env, CHAIN[:1])
    traverse = jax.jit(search.traverse)

    actions = {
        int(traverse(jax.random.PRNGKey(seed), tree).action) for seed in range(16)
    }

    assert actions == {0, 1, 2}


def test_traversal_stops_at_a_terminal_child(fixed_length_env):
    # node 2, two moves in, ends the game
    env = fixed_length_env(length=2, num_actions=3)
    search = make_mcts(selector=FirstAction())
    tree = build_tree(search, env, CHAIN[:3])
    assert bool(tree.data_at(2).terminated)

    traversal = search.traverse(jax.random.PRNGKey(0), tree)

    assert np.asarray([traversal.parent, traversal.action]).tolist() == [1, 0]


def iterate(search, env):
    """`search`'s compiled iteration on `env`'s trees, with no params."""
    return jax.jit(lambda key, tree: search.iterate(key, tree, None, env.step_fn))


def test_an_iteration_expands_a_leaf_and_backs_its_value_up(fixed_length_env):
    env = fixed_length_env(length=10, num_actions=3, action_mask=(True, False, True))
    search = make_mcts(logits=[1.0, 5.0, 0.0], value=0.3, selector=FirstAction())
    tree = build_tree(search, env, [(None, None, 1, 0.5)])

    tree = iterate(search, env)(jax.random.PRNGKey(0), tree)

    assert int(tree.edge_map[tree.ROOT_INDEX, 0]) == 1 and int(tree.parents[1]) == 0
    child = tree.data_at(1)
    assert int(child.n) == 1 and float(child.q) == pytest.approx(0.3)
    # the position after the move, and its evaluation's prior over its own legal moves
    assert int(child.embedding.step) == 1
    np.testing.assert_allclose(
        child.p, masked_softmax([1.0, 5.0, 0.0], [True, False, True]), rtol=1e-6
    )
    # the root gets the child's value from the other player's side
    assert int(root(tree).n) == 2
    assert float(root(tree).q) == pytest.approx((0.5 - 0.3) / 2)


def test_an_iteration_revisits_a_terminal_child_with_its_outcome(fixed_length_env):
    # the root's child along action 0 ends the game, won by player 0: it's worth -1 to player 1,
    # who would be to move there
    env = fixed_length_env(length=1, num_actions=3)
    search = make_mcts(value=0.3, selector=FirstAction())
    tree = build_tree(search, env, [(None, None, 2, 1.0), (0, 0, 1, -1.0)])

    tree = iterate(search, env)(jax.random.PRNGKey(0), tree)

    # no new node: the child is visited again, with the outcome rather than the network's value
    assert int(tree.next_free_idx) == 2
    assert int(tree.data_at(1).n) == 2 and float(tree.data_at(1).q) == pytest.approx(-1)
    assert int(root(tree).n) == 3 and float(root(tree).q) == pytest.approx(1)


def test_an_iteration_in_a_full_tree_takes_an_evicted_leafs_place(env):
    search = make_mcts(max_nodes=6, selector=FirstAction())
    tree = build_tree(search, env, FULL)

    # it reaches leaf 3 (along action 0 from the root, then from 1), and expands it in place of
    # leaf 5 (see test_eviction_candidate)
    tree = iterate(search, env)(jax.random.PRNGKey(0), tree)

    assert int(tree.edge_map[3, 0]) == 5 and int(tree.parents[5]) == 3
    assert (np.asarray(tree.edge_map[2]) == NULL).all()
    assert int(tree.data.n[5]) == 1 and int(root(tree).n) == 11
    assert_consistent(tree)


def test_an_iteration_in_a_full_tree_with_nothing_to_evict_changes_nothing(env):
    # the only leaf is the one the iteration expands under. Backing its value up anyway would
    # reach the root but no child of it, and PUCT would choose the same leaf again and again
    search = make_mcts(max_nodes=4, selector=FirstAction())
    tree = build_tree(search, env, CHAIN)

    assert_trees_equal(iterate(search, env)(jax.random.PRNGKey(0), tree), tree)


@pytest.mark.parametrize(
    "nodes, parent, evicted",
    [
        # the least-visited leaf below the root's children: of 3 and 5, the one whose parent has
        # fewer visits
        (FULL, 1, 3),
        # never the node the new leaf goes under
        (FULL, 3, 5),
        # a child of the root only when every leaf is one: the least visited
        ([(None, None, 7, 0.0), (0, 0, 3, 0.0), (0, 1, 1, 0.0), (0, 2, 2, 0.0)], 0, 2),
        # none, when the only leaf is the node the new leaf goes under
        (CHAIN, 3, NULL),
    ],
)
def test_eviction_candidate(env, nodes, parent, evicted):
    search = make_mcts(max_nodes=len(nodes))
    tree = build_tree(search, env, nodes)

    assert int(search.eviction_candidate(tree, parent)) == evicted


@pytest.mark.parametrize(
    "discount, values",
    [
        # the value each node gets, from node 2 up to the root
        # two players: the sign flips at each level up
        (-1.0, [-0.8, 0.8, -0.8]),
        # one player: discounted once more at each level up
        (0.5, [0.4, 0.2, 0.1]),
    ],
)
def test_backpropagation_visits_every_node_up_to_the_root(env, discount, values):
    search = make_mcts(discount=discount)
    # q of 0.3 at the root, 0.2 at node 1, and 0.1 at node 2
    tree = build_tree(
        search, env, [(None, None, 3, 0.3), (0, 0, 2, 0.2), (1, 0, 1, 0.1)]
    )

    # the value 0.8 of a new leaf under node 2
    backed_up = search.backpropagate(jax.random.PRNGKey(0), tree, 2, 0.8)

    np.testing.assert_array_equal(backed_up.data.n[:3], [4, 3, 2])
    old_q, old_n = np.array([0.3, 0.2, 0.1]), np.array([3, 2, 1])
    np.testing.assert_allclose(
        backed_up.data.q[:3],
        (old_q * old_n + np.array(values[::-1])) / (old_n + 1),
        rtol=1e-6,
    )
    # nothing, from NULL_INDEX
    assert_trees_equal(
        search.backpropagate(jax.random.PRNGKey(0), tree, NULL, 0.8), tree
    )


@pytest.mark.parametrize("persist_tree", [True, False])
def test_step_keeps_the_played_moves_subtree_or_starts_over(env, persist_tree):
    search = make_mcts(persist_tree=persist_tree)
    tree = build_tree(search, env, FULL)

    stepped = search.step(tree, jnp.array(1))

    if persist_tree:
        # node 2 and its child 5
        assert int(stepped.next_free_idx) == 2
        assert_trees_equal(root(stepped), tree.data_at(2))
        assert_trees_equal(stepped.data_at(stepped.edge_map[0, 0]), tree.data_at(5))
    else:
        assert int(stepped.next_free_idx) == 0


class KeyRecordingMCTS(MCTS):
    """MCTS whose root update, iterations and action sampling only record the key each one receives."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.recorded = []

    def record(self, name, key):
        jax.debug.callback(lambda k: self.recorded.append((name, np.asarray(k))), key)

    def update_root(self, key, tree, root_embedding, params, root_metadata, **kwargs):
        self.record("update_root", key)
        return tree

    def iterate(self, key, tree, params, env_step_fn, write=True):
        self.record("iterate", key)
        return tree

    def sample_root_action(self, key, tree):
        self.record("sample_root_action", key)
        return jnp.array(0), jnp.zeros((self.branching_factor,))


def test_evaluate_gives_every_consumer_an_independent_key(env):
    search = KeyRecordingMCTS(
        eval_fn=fixed_eval_fn(jnp.zeros(3)),
        action_selector=PUCTSelector(),
        branching_factor=3,
        max_nodes=8,
        num_iterations=4,
    )
    state, meta = env.init_fn(jax.random.PRNGKey(0))
    tree = search.init(template_embedding=state)
    key = jax.random.PRNGKey(0)

    search.evaluate(key, tree, state, meta, params=None, env_step_fn=env.step_fn)
    jax.effects_barrier()

    names = [name for name, _ in search.recorded]
    assert sorted(names) == sorted(
        ["update_root", "sample_root_action"] + ["iterate"] * search.num_iterations
    )
    keys = [tuple(k.tolist()) for _, k in search.recorded]
    assert tuple(np.asarray(key).tolist()) not in keys
    assert len(set(keys)) == len(keys)
    # no consumer's key is a split of another consumer's key
    # (the search used to split the action-sampling key into the iteration keys)
    for _, k in search.recorded:
        children = {
            tuple(c.tolist())
            for n in range(2, search.num_iterations + 1)
            for c in np.asarray(jax.random.split(k, n))
        }
        assert not children & set(keys)


@pytest.mark.parametrize("max_depth, same", [(4, True), (3, False)])
def test_a_search_capped_at_its_games_depth_is_the_same(
    fixed_length_env, max_depth, same
):
    # games of 4 moves: no node is deeper than 4, and with room for 30 iterations some are
    short = fixed_length_env(length=4, num_actions=3)
    state, meta = short.init_fn(jax.random.PRNGKey(0))

    def search(**kwargs):
        mcts = make_mcts(
            max_nodes=32, eval_fn=state_eval_fn, num_iterations=30, **kwargs
        )
        tree = mcts.init(template_embedding=state)
        return jax.jit(mcts.evaluate, static_argnames="env_step_fn")(
            jax.random.PRNGKey(0), tree, state, meta, None, env_step_fn=short.step_fn
        ).eval_state

    capped, uncapped = search(max_depth=max_depth), search()

    assert int(uncapped.next_free_idx) > 4
    equal = jax.tree.map(lambda a, b: bool((a == b).all()), capped, uncapped)
    assert all(jax.tree.leaves(equal)) == same


def test_search_record_matches_the_tree(env):
    # room for nodes the search didn't use
    search = make_mcts(max_nodes=8)
    tree = build_tree(search, env, FULL)

    record = jax.device_get(search.search_record(tree))

    tree = jax.device_get(tree)
    k = int(record.num_nodes)
    assert k == len(FULL)
    assert (record.parents[0], record.actions[0]) == (NULL, NULL)
    for i, (parent, action, _, _) in enumerate(FULL[1:], start=1):
        # each node hangs off its parent by its action, with its parent's prior for it
        assert (record.parents[i], record.actions[i]) == (parent, action)
        assert record.prior[i] == tree.data.p[parent, action]
    np.testing.assert_array_equal(record.n[:k], tree.data.n[:k])
    np.testing.assert_array_equal(record.q[:k], tree.data.q[:k])
    np.testing.assert_array_equal(record.policy, tree.data.p[tree.ROOT_INDEX])
    # unused nodes have no parent or action
    assert (record.parents[k:] == NULL).all() and (record.actions[k:] == NULL).all()


# iterations must be exact: the same whether trees are batched, and whatever their capacity

# trees of different depths
SHAPES = [
    [(None, None, 1, 0.0)],
    [(None, None, 3, 0.1), (0, 0, 2, -0.2), (1, 0, 1, 0.3)],
    [
        (None, None, 6, 0.2),
        (0, 0, 2, -0.1),
        (0, 1, 3, 0.4),
        (2, 2, 2, -0.3),
        (3, 1, 1, 0.5),
    ],
]


def iterations(search, env, num):
    """`num` iterations of `search`, one after another."""

    def run(key, tree):
        return jax.lax.scan(
            lambda t, k: (search.iterate(k, t, None, env.step_fn), None),
            tree,
            jax.random.split(key, num),
        )[0]

    return run


@pytest.mark.parametrize("cls", BACKUPS)
def test_batched_iterations_match_iterating_each_tree_alone(env, cls):
    # under vmap, WeightedMCTS's backpropagation loops until the longest path in the batch is done,
    # and the trees on shorter paths must come out exactly as if iterated alone
    search = make_mcts(cls, max_nodes=16, eval_fn=varying_eval_fn)
    trees = [build_tree(search, env, nodes) for nodes in SHAPES]
    keys = jax.random.split(jax.random.PRNGKey(0), len(trees))
    run = iterations(search, env, 4)

    batched = jax.jit(jax.vmap(run))(
        keys, jax.tree.map(lambda *x: jnp.stack(x), *trees)
    )

    alone = jax.jit(run)
    for i, tree in enumerate(trees):
        assert_trees_equal(
            jax.tree.map(lambda x, i=i: x[i], batched), alone(keys[i], tree)
        )


@pytest.mark.parametrize("traversal_steps", [2, 3])
def test_iterations_do_not_depend_on_the_traversals_steps_between_checks(
    env, traversal_steps
):
    # batched, the trees' traversals end at different depths, and steps past a traversal's leaf
    # (to the next check, or until the deepest in the batch is done) must change nothing
    trees = [build_tree(make_mcts(max_nodes=16), env, nodes) for nodes in SHAPES]
    trees = jax.tree.map(lambda *x: jnp.stack(x), *trees)
    keys = jax.random.split(jax.random.PRNGKey(0), len(SHAPES))

    def run(search):
        return jax.jit(jax.vmap(iterations(search, env, 6)))(keys, trees)

    assert_trees_equal(
        run(
            make_mcts(
                max_nodes=16, eval_fn=varying_eval_fn, traversal_steps=traversal_steps
            )
        ),
        run(make_mcts(max_nodes=16, eval_fn=varying_eval_fn)),
    )


def test_traversal_steps_is_at_least_1():
    with pytest.raises(ValueError, match="traversal_steps"):
        make_mcts(traversal_steps=0)


@pytest.mark.parametrize("cls", BACKUPS)
def test_iterations_do_not_depend_on_the_trees_capacity(env, cls):
    # with room to spare, a larger tree changes nothing: arrays of the tree's capacity (e.g. the path
    # to the root) mustn't change the results, e.g. by XLA fusing the arithmetic differently
    small, large = (
        make_mcts(cls, max_nodes=m, eval_fn=varying_eval_fn) for m in (24, 40)
    )

    def search_step_search(search):
        run = iterations(search, env, 6)

        @jax.jit
        def go(key, tree):
            first_key, second_key = jax.random.split(key)
            searched = run(first_key, tree)
            stepped = search.step(searched, jnp.array(0))
            return searched, stepped, run(second_key, stepped)

        return go(jax.random.PRNGKey(0), build_tree(search, env, SHAPES[2]))

    for a, b in zip(search_step_search(small), search_step_search(large), strict=True):
        assert int(a.next_free_idx) < a.capacity
        np.testing.assert_array_equal(a.next_free_idx, b.next_free_idx)
        for x, y in zip(
            jax.tree.leaves((a.parents, a.edge_map, a.data)),
            jax.tree.leaves((b.parents, b.edge_map, b.data)),
            strict=True,
        ):
            np.testing.assert_array_equal(x, y[: a.capacity])


# a search a cycle at a time, as self-play runs it


def search_cycles(search, env, cycles):
    """`search`'s cycles `cycles`, one after another, of the search for a move with key `key` of
    the position in the tree's root, after its `start_search`. In a loop: unrolled, XLA could compile each cycle for its
    number, and round differently."""
    root_state, root_meta = env.init_fn(jax.random.PRNGKey(0))

    def run(key, tree):
        def cycle(tree, c):
            tree = search.search_cycle(
                key, tree, c, root_state, root_meta, None, env.step_fn
            )
            return tree, None

        tree = search.start_search(key, tree)
        return jax.lax.scan(cycle, tree, jnp.asarray(cycles, dtype=jnp.int32))[0]

    return run


def search_until_done(search, env):
    """The search for a move with key `key` of the position in the tree's root: `start_search`,
    then its cycles until it's done."""
    root_state, root_meta = env.init_fn(jax.random.PRNGKey(0))

    def run(key, tree):
        def cycle(carry):
            tree, c = carry
            tree = search.search_cycle(
                key, tree, c, root_state, root_meta, None, env.step_fn
            )
            return tree, c + 1

        return jax.lax.while_loop(
            lambda carry: ~search.search_done(*carry),
            cycle,
            (search.start_search(key, tree), jnp.array(0, dtype=jnp.int32)),
        )[0]

    return run


@pytest.mark.parametrize(
    "cls",
    [
        pytest.param(AZ_MCTS, id="AlphaZero(MCTS)"),
        pytest.param(AZ_WEIGHTED, id="AlphaZero(WeightedMCTS)"),
    ],
)
@pytest.mark.parametrize("reused", [False, True], ids=["empty", "reused"])
@pytest.mark.parametrize(
    "budget",
    [
        {},
        {"count_reused_visits": True},
        {"count_reused_visits": True, "min_iterations": 2},
        # key 3 draws a full search, key 10 a fast one
        {"playout_cap": PlayoutCap(0.5, 2)},
        {"playout_cap": PlayoutCap(0.5, 2), "key": 10},
        {"playout_cap": PlayoutCap(0.5, 2), "count_reused_visits": True, "key": 10},
    ],
    ids=[
        "iterations",
        "visits",
        "visits-min-2",
        "playout-cap-full",
        "playout-cap-fast",
        "playout-cap-fast-visits",
    ],
)
def test_a_search_a_cycle_at_a_time_is_evaluate(env, cls, reused, budget):
    # with the root's evaluation first, the same keys, a tree too small for every iteration, and
    # searches that stop early
    budget = dict(budget)
    key = jax.random.PRNGKey(budget.pop("key", 3))
    search = make_mcts(
        cls, max_nodes=8, eval_fn=state_eval_fn, num_iterations=6, **budget
    )
    root_state, root_meta = env.init_fn(jax.random.PRNGKey(0))
    tree = (
        build_tree(search, env, SHAPES[2])
        if reused
        else search.init(template_embedding=root_state)
    )
    assert search.search_cycles() == 7
    if "playout_cap" in budget:
        # the key draws the kind of search the test is named for
        fast = bool(search.start_search(key, tree).fast)
        assert fast == (key[-1] == 10)

    @jax.jit
    def by_cycles(key, tree):
        tree = search_until_done(search, env)(key, tree)
        return search.search_output(key, tree, root_state, root_meta, None, env.step_fn)

    expected = jax.jit(search.evaluate, static_argnames="env_step_fn")(
        key, tree, root_state, root_meta, None, env_step_fn=env.step_fn
    )

    assert_trees_equal(by_cycles(key, tree), expected)


def test_a_search_is_done_after_the_roots_evaluation_and_its_iterations(env):
    search = make_mcts(num_iterations=3)
    tree = build_tree(search, env, SHAPES[2])

    done = [bool(search.search_done(tree, jnp.array(c))) for c in range(6)]

    assert done == [False, False, False, False, True, True]


@pytest.mark.parametrize(
    "nodes, min_iterations, done_from",
    [
        # the root has 1 visit: done after its evaluation and 4 iterations, as without
        (SHAPES[0], 0, 5),
        # 6 visits: done once evaluated
        (SHAPES[2], 0, 1),
        # but for 2 iterations more
        (SHAPES[2], 2, 3),
    ],
)
def test_a_search_counting_reused_visits_is_done_with_the_roots_visits(
    env, nodes, min_iterations, done_from
):
    search = make_mcts(
        num_iterations=4, count_reused_visits=True, min_iterations=min_iterations
    )
    tree = build_tree(search, env, nodes)

    done = [bool(search.search_done(tree, jnp.array(c))) for c in range(7)]

    assert done == [c >= done_from for c in range(7)]


@pytest.mark.parametrize(
    "nodes, min_iterations, visits",
    [(SHAPES[0], 0, 9), (SHAPES[2], 0, 9), (SHAPES[2], 2, 9), (SHAPES[2], 5, 11)],
)
def test_a_search_counting_reused_visits_ends_with_as_many_root_visits(
    env, nodes, min_iterations, visits
):
    # 8 iterations of a search from scratch: 9 visits, from the root's 1 or the reused 6; with
    # 5 iterations at least, 11
    search = make_mcts(
        max_nodes=16,
        eval_fn=state_eval_fn,
        num_iterations=8,
        count_reused_visits=True,
        min_iterations=min_iterations,
    )
    tree = build_tree(search, env, nodes)
    state, meta = env.init_fn(jax.random.PRNGKey(0))

    searched = search.evaluate(
        jax.random.PRNGKey(0), tree, state, meta, None, env_step_fn=env.step_fn
    ).eval_state

    assert int(root(searched).n) == visits
    assert_consistent(searched)


def test_min_iterations_is_at_most_num_iterations():
    with pytest.raises(ValueError, match="min_iterations"):
        make_mcts(num_iterations=2, count_reused_visits=True, min_iterations=3)


@pytest.mark.parametrize("cls", BACKUPS)
def test_a_search_past_its_iterations_goes_on_iterating(env, cls):
    # as self-play's does, until its move is played: each cycle past the 4th iteration visits
    # the tree once more
    search = make_mcts(cls, max_nodes=12, eval_fn=state_eval_fn, num_iterations=4)
    root_state, _ = env.init_fn(jax.random.PRNGKey(0))
    tree = search.init(template_embedding=root_state)
    run = jax.jit(
        lambda key, tree, cycles: search_cycles(search, env, cycles)(key, tree)
    )
    key = jax.random.PRNGKey(0)

    done = run(key, tree, list(range(5)))
    on = run(key, tree, list(range(8)))

    assert int(root(done).n) == 5
    assert int(root(on).n) == 8
    assert_consistent(on)


@pytest.mark.parametrize("cls", BACKUPS)
def test_batched_cycles_match_each_trees_cycle_alone(env, cls):
    # under vmap the root's evaluation and the iteration are both computed, and each tree must
    # take only its own; past its iterations, a search goes on
    search = make_mcts(cls, max_nodes=8, eval_fn=state_eval_fn, num_iterations=4)
    trees = [build_tree(search, env, nodes) for nodes in SHAPES]
    cycles = jnp.array([0, 1, 6])
    keys = jax.random.split(jax.random.PRNGKey(0), len(trees))
    root_state, root_meta = env.init_fn(jax.random.PRNGKey(0))

    def run(key, tree, cycle):
        return search.search_cycle(
            key, tree, cycle, root_state, root_meta, None, env.step_fn
        )

    batched = jax.jit(jax.vmap(run))(
        keys, jax.tree.map(lambda *x: jnp.stack(x), *trees), cycles
    )

    alone = jax.jit(run)
    for i, tree in enumerate(trees):
        assert_trees_equal(
            jax.tree.map(lambda x, i=i: x[i], batched),
            alone(keys[i], tree, cycles[i]),
        )


def outer_loop_bodies(hlo: str) -> list[str]:
    """The bodies of the outermost while loops of compiled `hlo` with a known trip count (e.g. a
    scan; not the loops within them)."""
    computations = re.split(r"\n(?=\S)", hlo)
    (entry,) = [c for c in computations if c.startswith("ENTRY")]
    bodies = {
        body
        for line in entry.splitlines()
        if " while(" in line and "known_trip_count" in line
        for body in re.findall(r"body=%?([\w.-]+)", line)
    }
    return [c for c in computations if c.split(" ", 1)[0].lstrip("%") in bodies]


def copies_in_loop(hlo: str, shape: str) -> list[str]:
    """The copies of arrays whose shape starts with `shape` (e.g. "5,24") in `outer_loop_bodies`."""
    return [
        copy
        for body in outer_loop_bodies(hlo)
        for copy in re.findall(rf"= \w+\[{shape}[,\]]\S* copy\(.*", body)
    ]


def open_loops_in_loop(hlo: str) -> int:
    """The while loops in `outer_loop_bodies` whose trip count XLA doesn't know: on GPU, each of
    their trips waits on the host for their condition."""
    return sum(
        "known_trip_count" not in line
        for body in outer_loop_bodies(hlo)
        for line in body.splitlines()
        if " while(" in line
    )


@pytest.mark.parametrize(
    "cls",
    [
        pytest.param(AZ_MCTS, id="AlphaZero(MCTS)"),
        pytest.param(AZ_WEIGHTED, id="AlphaZero(WeightedMCTS)"),
    ],
)
def test_search_cycles_write_the_trees_in_place(env, cls):
    # a copy of an array of the trees' nodes in a cycle makes each cycle's cost grow with the
    # trees' capacity: e.g. where the root's update reads what the iteration writes (or the other
    # way round) and XLA doesn't order the reads first, it copies the arrays to read from.
    # (WeightedMCTS's backpropagation is a loop within the cycle's, which under vmap selects its
    # statistics every step, see `backprop_stats`)
    batch, capacity = 5, 24
    search = make_mcts(cls, max_nodes=capacity, eval_fn=state_eval_fn, num_iterations=6)
    trees = jax.vmap(lambda _: search.init(template_embedding=env.init_fn(None)[0]))(
        jnp.arange(batch)
    )
    run = jax.vmap(search_cycles(search, env, jnp.arange(search.search_cycles())))
    keys = jax.random.split(jax.random.PRNGKey(0), batch)

    hlo = jax.jit(run).lower(keys, trees).compile().as_text()

    assert hlo is not None
    assert copies_in_loop(hlo, f"{batch},{capacity}") == []


@pytest.mark.parametrize(
    "cls, loops",
    [
        pytest.param(AZ_MCTS, 1, id="AlphaZero(MCTS)"),
        # and its backpropagation
        pytest.param(AZ_WEIGHTED, 2, id="AlphaZero(WeightedMCTS)"),
    ],
)
def test_a_search_cycle_loops_only_to_traverse(env, cls, loops):
    # the root's noise is drawn once, before the cycles
    search = make_mcts(cls, max_nodes=24, eval_fn=state_eval_fn, num_iterations=6)
    trees = jax.vmap(lambda _: search.init(template_embedding=env.init_fn(None)[0]))(
        jnp.arange(5)
    )
    run = jax.vmap(search_cycles(search, env, jnp.arange(search.search_cycles())))
    keys = jax.random.split(jax.random.PRNGKey(0), 5)

    hlo = jax.jit(run).lower(keys, trees).compile().as_text()

    assert hlo is not None
    assert open_loops_in_loop(hlo) == loops


# whole searches, on tic-tac-toe

# X: 0, 1   O: 4, 8   -> X to move, wins at 2
WIN_MOVES, WINNING_ACTION = [0, 4, 1, 8], 2
# X: 0, 8   O: 4, 2   -> X to move, must block at 6
BLOCK_MOVES, BLOCKING_ACTION = [0, 4, 8, 2], 6
# a few moves in, so some actions are illegal
MIDGAME_MOVES = [4, 0, 8, 2]

# one instance, so that its searches share a compiled function
COMPLETED_Q = CompletedQ()

SEARCHES = [
    pytest.param(AZ_MCTS, id="AlphaZero(MCTS)"),
    pytest.param(AZ_WEIGHTED, id="AlphaZero(WeightedMCTS)"),
]


def run_search(search, key, moves, ttt, key_init=None):
    state, meta = ttt.play(moves, key_init)
    return search.evaluate(key, search.init(), state, meta), meta


@pytest.mark.parametrize("cls", SEARCHES)
def test_a_search_and_the_next_one_from_its_subtree(make_search, ttt, cls):
    search = make_search(cls)
    k = search.evaluator.num_iterations
    state, meta = ttt.play(MIDGAME_MOVES)

    out = search.evaluate(jax.random.PRNGKey(0), search.init(), state, meta)

    tree = out.eval_state
    # every iteration is counted at the root, and in its children
    assert root(tree).n == 1 + k == 1 + root_child_visits(tree).sum()
    assert_consistent(tree)
    # the policy target is over the legal moves, and so is the move played
    np.testing.assert_allclose(out.policy_weights.sum(), 1.0, rtol=1e-6)
    np.testing.assert_array_equal(out.policy_weights[~meta.action_mask], 0.0)
    assert meta.action_mask[out.action]
    # no node has a child along an illegal move (pgx marks every action legal in terminal states,
    # and terminal nodes are never expanded)
    legal = np.asarray(tree.data.embedding.legal_action_mask)
    has_child = np.asarray(tree.edge_map != tree.NULL_INDEX)
    assert not (has_child & ~legal).any()

    # the next search goes on from the subtree of the move played
    child_n = tree.data_at(tree.edge_map[tree.ROOT_INDEX, out.action]).n
    state, meta = ttt.step_fn(state, out.action)
    out = search.evaluate(
        jax.random.PRNGKey(1), search.step(tree, out.action), state, meta
    )

    assert root(out.eval_state).n == child_n + k
    assert_consistent(out.eval_state)


@pytest.mark.parametrize("first_player", [0, 1])
@pytest.mark.parametrize("cls", SEARCHES)
def test_finds_forced_win(make_search, ttt, cls, first_player):
    out, _ = run_search(
        make_search(cls),
        jax.random.PRNGKey(0),
        WIN_MOVES,
        ttt,
        key_init=ttt.first_player_keys[first_player],
    )

    assert out.action == WINNING_ACTION
    # a won position is worth more than a draw to the player to move
    assert root(out.eval_state).q > 0


@pytest.mark.parametrize("first_player", [0, 1])
def test_the_completed_q_target_finds_forced_win(make_search, ttt, first_player):
    out, meta = run_search(
        make_search(AZ_MCTS, policy_target=COMPLETED_Q),
        jax.random.PRNGKey(0),
        WIN_MOVES,
        ttt,
        key_init=ttt.first_player_keys[first_player],
    )

    np.testing.assert_allclose(out.policy_weights.sum(), 1.0, rtol=1e-6)
    np.testing.assert_array_equal(out.policy_weights[~meta.action_mask], 0.0)
    assert int(out.policy_weights.argmax()) == WINNING_ACTION


@pytest.mark.parametrize("first_player", [0, 1])
@pytest.mark.parametrize("cls", SEARCHES)
def test_blocks_forced_loss(make_search, ttt, cls, first_player):
    out, _ = run_search(
        make_search(cls),
        jax.random.PRNGKey(0),
        BLOCK_MOVES,
        ttt,
        key_init=ttt.first_player_keys[first_player],
    )

    assert out.action == BLOCKING_ACTION


@pytest.mark.parametrize("cls", SEARCHES)
def test_searches_in_a_tree_too_small_for_them(make_search, ttt, cls):
    # 10 nodes for 32 iterations: room for the root's 5 children and deeper leaves to evict
    search = make_search(cls, max_nodes=10)
    k = search.evaluator.num_iterations
    state, meta = ttt.play(MIDGAME_MOVES)

    out = search.evaluate(jax.random.PRNGKey(0), search.init(), state, meta)

    tree = out.eval_state
    assert tree.next_free_idx == tree.capacity
    # every iteration lands on a node, and is counted in the policy target
    assert root(tree).n == 1 + k
    assert root_child_visits(tree).sum() == k
    assert jnp.isfinite(tree.data.q).all()
    assert_consistent(tree)
    # the next search, from the subtree of the move played, fills the tree again
    state, meta = ttt.step_fn(state, out.action)
    out = search.evaluate(
        jax.random.PRNGKey(1), search.step(tree, out.action), state, meta
    )
    assert_consistent(out.eval_state)
    # and values still reach the root
    out, _ = run_search(search, jax.random.PRNGKey(0), WIN_MOVES, ttt)
    assert out.action == WINNING_ACTION and root(out.eval_state).q > 0


# legal moves under any first-play urgency

TINY = np.finfo(np.float32).tiny


def test_a_legal_moves_prior_stays_positive_however_low_its_logit(fixed_length_env):
    # logits 300 apart: the softmax underflows to 0 for moves 1 and 3
    mask = np.array([True, True, False, True])
    env = fixed_length_env(length=10, num_actions=4, action_mask=mask)
    logits = jnp.array([0.0, -300.0, 5.0, -300.0])
    search = make_mcts(num_actions=4, logits=logits)
    state, meta = env.init_fn(jax.random.PRNGKey(0))
    tree = search.update_root(
        jax.random.PRNGKey(0), search.init(template_embedding=state), state, None, meta
    )

    tree = iterate(search, env)(jax.random.PRNGKey(0), tree)

    for index in (tree.ROOT_INDEX, 1):
        p = np.asarray(tree.data_at(index).p)
        np.testing.assert_array_equal(p > 0, mask)
        np.testing.assert_array_equal(p, [1.0, TINY, 0.0, TINY])


@pytest.mark.parametrize("alpha", [0.03, 0.3])
def test_a_noisy_roots_legal_priors_stay_positive(fixed_length_env, alpha):
    # the noise's Gamma draws underflow for small alphas, and its mix scales the policy's floor down
    mask = np.array([True, True, False, True, True, False])
    env = fixed_length_env(length=10, num_actions=6, action_mask=mask)
    logits = jnp.array([0.0, -300.0, 0.0, -300.0, -200.0, 0.0])
    search = make_mcts(
        AZ_MCTS,
        num_actions=6,
        logits=logits,
        dirichlet_alpha=alpha,
        dirichlet_epsilon=0.25,
    )
    state, meta = env.init_fn(jax.random.PRNGKey(0))
    tree = search.init(template_embedding=state)

    priors = jax.jit(
        jax.vmap(
            lambda key: (
                root(
                    search.update_root(
                        key, search.start_search(key, tree), state, None, meta
                    )
                ).p
            )
        )
    )(jax.random.split(jax.random.PRNGKey(0), 256))

    np.testing.assert_array_equal(
        np.asarray(priors) > 0, np.broadcast_to(mask, priors.shape)
    )


def sparse_lost_eval_fn(state, params, key):  # pylint: disable=unused-argument
    """Every position looks won for its player to move (so every child lost for the parent), and
    half the moves' priors underflow."""
    logits = jnp.where(jnp.arange(9) % 2 == 0, 0.0, -300.0)
    return logits, jnp.array(0.9, dtype=jnp.float32)


# one instance each, so that their searches share a compiled function
SELECTORS = {
    str(fpu): PUCTSelector(fpu=fpu)
    for fpu in (
        FPU(-1.0),
        FPU(0.0),
        FPU(1.0),
        FPU(0.2, relative=True),
        FPU(-1.0, relative=True),
    )
}
SELECTORS["parent-0.2 root parent"] = PUCTSelector(
    fpu=FPU(0.2, relative=True), root_fpu=FPU(0.0, relative=True)
)


@pytest.mark.parametrize("selector", SELECTORS, ids=str)
@pytest.mark.parametrize("eval_fn", ["uniform", "sparse-lost"])
@pytest.mark.parametrize("cls", SEARCHES)
def test_searches_never_visit_illegal_moves(make_search, ttt, cls, eval_fn, selector):
    kwargs = {} if eval_fn == "uniform" else {"eval_fn": sparse_lost_eval_fn}
    search = make_search(cls, action_selector=SELECTORS[selector], **kwargs)
    state, meta = ttt.play(MIDGAME_MOVES)

    out = search.evaluate(jax.random.PRNGKey(0), search.init(), state, meta)

    tree = out.eval_state
    assert root(tree).n == 1 + search.evaluator.num_iterations
    assert_consistent(tree)
    np.testing.assert_array_equal(root_child_visits(tree)[~meta.action_mask], 0)
    assert meta.action_mask[out.action]
    # pgx marks every action legal in terminal states, which are never expanded
    legal = np.asarray(tree.data.embedding.legal_action_mask)
    has_child = np.asarray(tree.edge_map != tree.NULL_INDEX)
    assert not (has_child & ~legal).any()
    # and no move's reward is the illegal move's loss
    assert jnp.isfinite(tree.data.q).all()


# playout cap randomization


def capped(
    cls=AZ_MCTS,
    full_probability=0.25,
    fast_iterations=2,
    noisy: Literal["full", "fast"] = "full",
    **kwargs,
):
    return make_mcts(
        cls,
        num_iterations=kwargs.pop("num_iterations", 5),
        playout_cap=PlayoutCap(full_probability, fast_iterations, noisy),
        **kwargs,
    )


def test_a_playout_cap_draws_a_full_search_with_its_probability(env):
    search = capped(full_probability=0.25)
    root_state, _ = env.init_fn(jax.random.PRNGKey(0))
    tree = search.init(template_embedding=root_state)
    keys = jax.random.split(jax.random.PRNGKey(0), 4000)

    fast = jax.vmap(lambda k: search.start_search(k, tree).fast)(keys)
    kept = jax.vmap(lambda k: search.start_search(k, tree, active=False).fast)(keys)

    assert np.mean(fast) == pytest.approx(0.75, abs=0.03)
    # a search that doesn't start keeps its draw
    assert not np.asarray(kept).any()


def test_without_a_playout_cap_starting_a_search_draws_the_same_noise(env):
    # the cap's draw takes a key of its own: searches without one are as before it
    search = make_mcts(AZ_MCTS, dirichlet_alpha=0.3)
    root_state, _ = env.init_fn(jax.random.PRNGKey(0))
    tree = search.init(template_embedding=root_state)
    key = jax.random.PRNGKey(7)

    started = search.start_search(key, tree)

    root_key, _, _ = jax.random.split(key, 3)
    _, noise_key = jax.random.split(root_key)
    np.testing.assert_array_equal(
        started.root_noise, search.root_noise(noise_key, tree.root_noise.shape)
    )
    assert not bool(started.fast)


@pytest.mark.parametrize("fast, done_from", [(False, 6), (True, 3)])
def test_a_fast_search_is_done_after_its_own_iterations(env, fast, done_from):
    search = capped(num_iterations=5, fast_iterations=2)
    tree = replace(build_tree(search, env, SHAPES[0]), fast=jnp.array(fast))

    done = [bool(search.search_done(tree, jnp.array(c))) for c in range(8)]

    assert done == [c >= done_from for c in range(8)]
    assert search.search_cycles() == 6


def test_a_fast_search_counting_reused_visits_stops_at_its_own_visits(env):
    # 6 reused visits: past a fast search's 2 + 1, done once the root is evaluated
    search = capped(num_iterations=8, fast_iterations=2, count_reused_visits=True)
    tree = build_tree(search, env, SHAPES[2])

    fast = replace(tree, fast=jnp.array(True))
    full = replace(tree, fast=jnp.array(False))

    assert bool(search.search_done(fast, jnp.array(1)))
    assert not bool(search.search_done(full, jnp.array(1)))


@pytest.mark.parametrize("noisy", ["full", "fast"])
def test_only_the_noisy_searches_roots_take_noise(
    fixed_length_env, noisy: Literal["full", "fast"]
):
    mask = np.array([True, False, True, True])
    env = fixed_length_env(length=10, num_actions=4, action_mask=mask)
    logits = jnp.array([2.0, 1.0, 0.5, -1.0])
    search = capped(
        num_actions=4,
        logits=logits,
        dirichlet_epsilon=0.5,
        full_probability=0.5,
        noisy=noisy,
    )
    state, meta = env.init_fn(jax.random.PRNGKey(0))
    tree = search.start_search(
        jax.random.PRNGKey(0), search.init(template_embedding=state)
    )

    def prior(fast):
        searched = replace(tree, fast=jnp.array(fast))
        return root(
            search.update_root(jax.random.PRNGKey(0), searched, state, None, meta)
        ).p

    quiet, loud = (True, False) if noisy == "full" else (False, True)
    np.testing.assert_allclose(prior(quiet), masked_softmax(logits, mask), rtol=1e-6)
    assert not np.allclose(prior(loud), masked_softmax(logits, mask))


def test_a_playout_caps_noisy_searches_are_full_or_fast():
    with pytest.raises(ValueError, match="noisy"):
        PlayoutCap(0.5, 2, "both")  # type: ignore[arg-type]


def test_only_full_searches_make_training_positions(env):
    root_state, _ = env.init_fn(jax.random.PRNGKey(0))
    search = capped()
    tree = search.init(template_embedding=root_state)

    assert bool(search.trains_on(tree))
    assert not bool(search.trains_on(replace(tree, fast=jnp.array(True))))
    # without a cap, every search
    plain = make_mcts()
    assert bool(plain.trains_on(plain.init(template_embedding=root_state)))


def test_without_a_playout_cap_a_saved_fast_flag_is_a_full_search(env):
    # a search state saved by a run with a playout cap, mid fast search, searched by one
    # without: e.g. a branch to full searches with trees of the same size
    root_state, _ = env.init_fn(jax.random.PRNGKey(0))
    plain = make_mcts(num_iterations=5)
    trees = jax.vmap(lambda _: plain.init(template_embedding=root_state))(jnp.arange(4))
    stale = replace(trees, fast=jnp.array([True, False, True, True]))

    # it trains on every search, and searches all its iterations
    np.testing.assert_array_equal(plain.trains_on(stale), [True] * 4)
    assert jax.vmap(plain.trains_on)(stale).dtype == jnp.bool_
    np.testing.assert_array_equal(jax.vmap(plain.iterations)(stale), [5] * 4)
    # and starting a search clears the flag, whether or not it starts
    keys = jax.random.split(jax.random.PRNGKey(0), 4)
    for active in (True, False):
        started = jax.vmap(lambda k, t, a=active: plain.start_search(k, t, a))(
            keys, stale
        )
        assert not np.asarray(started.fast).any()


def test_mean_iterations_mixes_full_and_fast_searches():
    assert capped(
        num_iterations=127, full_probability=0.25, fast_iterations=43
    ).mean_iterations() == pytest.approx(64.0)
    assert make_mcts(num_iterations=64).mean_iterations() == 64.0


@pytest.mark.parametrize(
    "cap",
    [PlayoutCap(0.0, 2), PlayoutCap(1.5, 2), PlayoutCap(0.5, 0), PlayoutCap(0.5, 5)],
)
def test_a_playout_cap_must_be_a_probability_and_fewer_iterations(cap):
    with pytest.raises(ValueError, match="playout cap"):
        make_mcts(num_iterations=5, playout_cap=cap)


# Expected-margin MCTS (terminal_value="score" + PUCTSelector(margin_tau=...))


def test_score_terminal_value_backs_up_exact_margins_and_squashes_get_value(
    fixed_length_env,
):
    # 1-move game: player 0 moves, terminal state has player 0 winning by +20 discs.
    # StepMetadata.scores holds [20.0, -20.0] (for player 0, player 1).
    # At the terminal state cur_player_id is 1, so terminal value from player 1's view is -20.0,
    # which backs up with discount=-1.0 as +20.0 at the root (player 0's view).
    score_env = fixed_length_env(
        length=1, num_actions=2, rewards=(1.0, -1.0), scores=(20.0, -20.0)
    )
    state, meta = score_env.init_fn(jax.random.PRNGKey(0))
    selector = PUCTSelector(margin_tau=8.0)
    search = make_mcts(
        num_actions=2,
        max_nodes=8,
        value=0.0,
        selector=selector,
        num_iterations=4,
        terminal_value="score",
    )
    assert search.get_config()["terminal_value"] == "score"

    out = search.evaluate(
        jax.random.PRNGKey(0),
        search.init(template_embedding=state),
        state,
        meta,
        None,
        score_env.step_fn,
    )
    # Root started at q=0 (1 visit), plus 4 backups of +20 => mean root q = 80 / 5 = 16.0 discs
    root_q = float(out.eval_state.data_at(out.eval_state.ROOT_INDEX).q)
    assert root_q == pytest.approx(16.0, rel=1e-5)
    # get_value maps raw discs onto [-1, 1] via tanh(q / MARGIN_VALUE_SCALE)
    assert float(search.get_value(out.eval_state)) == pytest.approx(
        float(jnp.tanh(root_q / MARGIN_VALUE_SCALE)), rel=1e-5
    )
    # root_action_values centers visited children at root_q on [-1, 1]: tanh((20 - 16) / 8)
    assert out.action_values is not None
    np.testing.assert_allclose(
        np.asarray(out.action_values),
        [float(jnp.tanh((20.0 - 16.0) / 8.0))] * 2,
        rtol=1e-5,
    )


def test_margin_mcts_prefers_higher_disc_advantage_among_winning_moves(
    fixed_length_env,
):
    # 1-move game where action 0 wins by +24 discs and action 1 wins by +2 discs.
    # Both have WDL reward (+1, -1), so WDL MCTS splits visits evenly while margin MCTS
    # concentrates policy target weight on action 0.
    base_env = fixed_length_env(length=1, num_actions=2, rewards=(1.0, -1.0))

    def step_fn(state, action):
        next_state, meta = base_env.step_fn(state, action)
        p0_margin = jnp.where(action == 0, 24.0, 2.0)
        scores = jnp.array([p0_margin, -p0_margin], dtype=jnp.float32)
        return next_state, replace(meta, scores=scores)

    state, meta = base_env.init_fn(jax.random.PRNGKey(0))
    wdl_search = make_mcts(num_actions=2, max_nodes=64, num_iterations=40)
    margin_search = make_mcts(
        num_actions=2,
        max_nodes=64,
        num_iterations=40,
        selector=PUCTSelector(margin_tau=8.0),
        terminal_value="score",
    )

    wdl_out = wdl_search.evaluate(
        jax.random.PRNGKey(0),
        wdl_search.init(template_embedding=state),
        state,
        meta,
        None,
        step_fn,
    )
    margin_out = margin_search.evaluate(
        jax.random.PRNGKey(0),
        margin_search.init(template_embedding=state),
        state,
        meta,
        None,
        step_fn,
    )
    # WDL cannot tell +24 from +2: visits split ~50/50
    assert abs(float(wdl_out.policy_weights[0]) - 0.5) < 0.1
    # Margin MCTS puts the vast majority of visits on the +24-disc move
    assert float(margin_out.policy_weights[0]) > 0.85


def test_pruned_visit_counts_works_with_margin_tau(fixed_length_env):
    base_env = fixed_length_env(length=1, num_actions=2, rewards=(1.0, -1.0))

    def step_fn(state, action):
        next_state, meta = base_env.step_fn(state, action)
        p0_margin = jnp.where(action == 0, 24.0, -24.0)
        return next_state, replace(
            meta, scores=jnp.array([p0_margin, -p0_margin], dtype=jnp.float32)
        )

    state, meta = base_env.init_fn(jax.random.PRNGKey(0))
    selector = PUCTSelector(margin_tau=8.0, forced_playouts_k=2.0)
    search = make_mcts(
        num_actions=2,
        max_nodes=64,
        num_iterations=32,
        selector=selector,
        policy_target=PrunedVisitCounts(selector),
        terminal_value="score",
    )
    out = search.evaluate(
        jax.random.PRNGKey(0),
        search.init(template_embedding=state),
        state,
        meta,
        None,
        step_fn,
    )
    assert float(out.policy_weights.sum()) == pytest.approx(1.0, abs=1e-6)
    assert float(out.policy_weights[0]) > 0.9


def test_score_terminal_value_validation(env):
    with pytest.raises(ValueError, match="terminal_value"):
        make_mcts(terminal_value="other")  # type: ignore[arg-type]
    # `env` has no scores on StepMetadata
    state, meta = env.init_fn(jax.random.PRNGKey(0))
    search = make_mcts(terminal_value="score")
    with pytest.raises(ValueError, match="scores"):
        search.evaluate(
            jax.random.PRNGKey(0),
            search.init(template_embedding=state),
            state,
            meta,
            None,
            env.step_fn,
        )
