from dataclasses import replace
from functools import partial
from typing import Any, Literal

import jax
import jax.numpy as jnp
from jax.typing import ArrayLike

from turbozero.evaluators.evaluator import EvalOutput, Evaluator
from turbozero.evaluators.mcts.action_selection import MCTSActionSelector
from turbozero.evaluators.mcts.state import MCTSNode, MCTSTree, init_mcts_tree
from turbozero.types import EnvStepFn, LeafEvalFn, StepMetadata


class MCTS(Evaluator):
    """Monte Carlo tree search.

    As in AlphaZero, leaves are evaluated with `leaf_eval_fn` (policy logits
    and a value, e.g. from a network) instead of rollouts, and the root's prior
    takes Dirichlet noise, so that self-play tries moves the network rates
    low. The search's state is an `MCTSTree`, which methods take and return
    rather than store, so searches can be jitted and vmapped.

    Terms, each defined by the ones before it:
        iteration: a walk down the tree from the root to a new leaf (the
            traversal), choosing an action at each node with
            `action_selector`, then the new leaf's evaluation with
            `leaf_eval_fn` and is backpropagated up to the root
        search: the work for one move: the root's evaluation with
            `leaf_eval_fn`, then `num_iterations` iterations
            (`pcr_fast_iterations` for a fast search, see `pcr_fast_prob`),
            then sampling the move from the root's visit counts
        cycle: one call of `leaf_eval_fn` in a search: the root's evaluation
            or an iteration's. Self-play runs a batch of searches, each at its
            own point, one cycle of each at a time, so the batch shares one
            batched evaluation each time
    """

    def __init__(
        self,
        leaf_eval_fn: LeafEvalFn,
        action_selector: MCTSActionSelector,
        branching_factor: int,
        max_nodes: int,
        num_iterations: int,
        discount: float = -1.0,
        temperature: float = 1.0,
        persist_tree: bool = True,
        dirichlet_alpha: float = 0.3,
        dirichlet_epsilon: float = 0.25,
        dirichlet_sampler: Literal["approximate", "exact"] = "approximate",
        pcr_fast_prob: float = 0.0,
        pcr_fast_iterations: int | None = None,
        traversal_unroll: int = 8,
        prior_temperature: float = 1.0,
        max_depth: int | None = None,
    ):
        """
        Args:
            branching_factor: the number of actions
            max_nodes: the tree's size, by convention 4 * `num_iterations`. A
                search needing a new node in a full tree evicts a leaf, so it
                runs all its iterations whatever the size, but forgets part of
                the tree, and with `persist_tree` the reused subtree takes room
                too. Smaller trees (e.g. 2 * `num_iterations`) have been
                observed to cost strength in some settings
            num_iterations: iterations per search, after the root's evaluation
            discount: see `Evaluator`
            temperature: each move is played with probability proportional to
                its root visits to the power of 1 / temperature; at 0, the most
                visited move is played, ties broken at random
            persist_tree: whether the next move's search starts from the
                subtree of the move played, rather than an empty tree
            dirichlet_alpha: the concentration of the root's Dirichlet noise, a
                draw over the legal actions: the lower, the more of each draw
                goes to a few actions. AlphaZero scaled it inversely to the
                number of legal moves in a typical position: 0.3 in chess,
                0.03 in Go
            dirichlet_epsilon: the share of the root's prior that is the noise,
                by default AlphaZero's 0.25; 0 for none, e.g. when evaluating
                a network rather than generating self-play games
            dirichlet_sampler: JAX's log-Gamma sampler the noise is drawn
                with. "exact" is rejection sampling: a loop until every draw in
                the batch is accepted, and on GPU each trip waits on the host.
                "approximate" is loop-free, and its draws have been observed to
                be as close to the exact sampler's as two sets of exact draws
            pcr_fast_prob: KataGo's playout cap randomization
                (https://arxiv.org/abs/1902.10565, section 3.1): the share of
                searches that are fast ones, of `pcr_fast_iterations` rather
                than `num_iterations` iterations, whose roots take no noise and
                whose positions don't get trained on. For the same
                compute self-play then plays more moves, producing less
                correlated value targets, while the policy learns only from
                full searches. 0 for none (KataGo: 0.75)
            pcr_fast_iterations: the iterations of a fast search, by default
                `num_iterations` // 4
            traversal_unroll: how many times a traversal descends a level of
                the tree between checks for its leaf (the traversal loop's
                unroll). The search is bit-identical whatever the number, but
                on GPU each check waits on the host, and under vmap every
                traversal goes on until the deepest in the batch is done: a
                larger unroll waits less and computes more. The best value
                needs tuning run to run
            prior_temperature: every node's prior is the softmax of
                `leaf_eval_fn`'s policy logits divided by this (Leela Chess
                Zero's policy softmax temperature). Above 1 flattens the prior,
                so the search tries more of the actions the network rates low;
                root noise is mixed into the flattened prior
            max_depth: the deepest a node can be below the root, e.g. the most
                steps an episode can have left (None: any depth the tree has
                room for). Backpropagation then updates paths of `max_depth`
                nodes rather than `max_nodes` (see `Tree.path_to_root`), which
                has been observed to save 1-5% of a search cycle on GPU. The
                search is the same as long as no node is deeper (up to rounding
                with a discount other than 1 or -1); a deeper node's value
                reaches only its `max_depth` nearest ancestors, not the root
        """
        if pcr_fast_iterations is None:
            pcr_fast_iterations = num_iterations // 4
        assert 0 <= pcr_fast_prob < 1
        if pcr_fast_prob > 0:
            assert 0 < pcr_fast_iterations < num_iterations
        assert traversal_unroll >= 1
        assert prior_temperature > 0
        assert max_depth is None or max_depth >= 1
        super().__init__(discount=discount)
        self.leaf_eval_fn = leaf_eval_fn
        self.num_iterations = num_iterations
        self.branching_factor = branching_factor
        self.max_nodes = max_nodes
        self.action_selector = action_selector
        self.temperature = temperature
        self.persist_tree = persist_tree
        self.dirichlet_alpha = dirichlet_alpha
        self.dirichlet_epsilon = dirichlet_epsilon
        self.dirichlet_sampler = dirichlet_sampler
        self.pcr_fast_prob = pcr_fast_prob
        self.pcr_fast_iterations = pcr_fast_iterations
        self.traversal_unroll = traversal_unroll
        self.prior_temperature = prior_temperature
        self.max_depth = max_depth

    def get_config(self) -> dict:
        return {
            "leaf_eval_fn": self.leaf_eval_fn.__name__,
            "num_iterations": self.num_iterations,
            "branching_factor": self.branching_factor,
            "max_nodes": self.max_nodes,
            "action_selection_config": self.action_selector.get_config(),
            "discount": self.discount,
            "temperature": self.temperature,
            "persist_tree": self.persist_tree,
            "dirichlet_alpha": self.dirichlet_alpha,
            "dirichlet_epsilon": self.dirichlet_epsilon,
            "dirichlet_sampler": self.dirichlet_sampler,
            "pcr_fast_prob": self.pcr_fast_prob,
            "pcr_fast_iterations": self.pcr_fast_iterations,
            "traversal_unroll": self.traversal_unroll,
            "prior_temperature": self.prior_temperature,
            "max_depth": self.max_depth,
        }

    def evaluate(
        self,
        key: jax.Array,
        eval_state: MCTSTree,
        env_state: Any,
        root_metadata: StepMetadata,
        params: Any,
        env_step_fn: EnvStepFn,
    ) -> EvalOutput:
        """Runs a search and selects a move."""
        tree = self.start_search(key, eval_state)
        root_key, iterate_key, _ = jax.random.split(key, 3)
        eval_key, _ = jax.random.split(root_key)
        policy_logits, value = self.leaf_eval_fn(env_state, params, eval_key)
        tree = self.expand_root(tree, env_state, root_metadata, policy_logits, value)

        def iterate(tree: MCTSTree, i: jax.Array) -> tuple[MCTSTree, None]:
            key = jax.random.fold_in(iterate_key, i)
            traverse_key, eval_key, _ = jax.random.split(key, 3)
            leaf = self.find_leaf(traverse_key, tree, env_step_fn)
            policy_logits, value = self.leaf_eval_fn(leaf[2], params, eval_key)
            # a fast search's iterations past its own change nothing (it has
            # run the root's evaluation and `i` iterations, `i` + 1 cycles)
            write = True
            if self.pcr_fast_prob > 0:
                write = ~self.search_done(tree, i + 1)
            return self.expand(tree, leaf, policy_logits, value, write=write), None

        tree, _ = jax.lax.scan(iterate, tree, jnp.arange(self.num_iterations))
        return self.search_output(
            key, tree, env_state, root_metadata, params, env_step_fn
        )

    def search_cycles(self) -> int:
        """The number of cycles in a full search: one to evaluate the root,
        then one per iteration.
        """
        return self.num_iterations + 1

    def search_done(self, state: MCTSTree, cycles: jax.Array) -> jax.Array:
        """Returns whether the search in `state` is done after `cycles` cycles:
        once it has evaluated the root and run `num_iterations` iterations, or
        `pcr_fast_iterations` if it's a fast one (see
        `pcr_fast_prob`).
        """
        iterations = jnp.where(
            state.fast, self.pcr_fast_iterations, self.num_iterations
        )
        return cycles >= iterations + 1

    def trains_on(self, state: MCTSTree) -> jax.Array:
        """Returns whether self-play trains on the position searched in `state`:
        unless the search is a fast one (see `pcr_fast_prob`).
        """
        return ~state.fast

    def start_search(
        self, key: jax.Array, state: MCTSTree, active: ArrayLike = True
    ) -> MCTSTree:
        """Draws the root's noise for a new search and stores it in the tree:
        log-Gamma(`dirichlet_alpha`) draws, one per action, which `expand_root`
        turns into a Dirichlet sample over the legal actions (zeros without
        noise). With `pcr_fast_prob` above 0, also draws whether the
        search is a fast one.

        Done once per search, before its cycles, rather than in `search_cycle`:
        under vmap every cycle computes the root's update, so the draw would be
        repeated every cycle. Trees where `active` is False are left unchanged.
        """
        # the first 3 keys are those `evaluate` splits off: the i-th key of a
        # split doesn't depend on how many it makes
        root_key, _, _, fast_key = jax.random.split(key, 4)
        _, noise_key = jax.random.split(root_key)
        shape = state.root_noise.shape
        noise = jnp.zeros(shape, dtype=jnp.float32)
        if self.dirichlet_epsilon:
            noise = jax.random.loggamma(
                noise_key, self.dirichlet_alpha, shape, method=self.dirichlet_sampler
            )
        state = replace(state, root_noise=jnp.where(active, noise, state.root_noise))
        if self.pcr_fast_prob == 0:
            return state
        fast = jax.random.bernoulli(fast_key, self.pcr_fast_prob)
        return replace(state, fast=jnp.where(active, fast, state.fast))

    def search_cycle(
        self,
        key: jax.Array,
        state: MCTSTree,
        cycle: jax.Array,
        env_state: Any,
        root_metadata: StepMetadata,
        params: Any,
        env_step_fn: EnvStepFn,
    ) -> MCTSTree:
        """Runs one cycle of a search: cycle 0 evaluates the root, every later
        cycle runs one iteration, with the same keys as `evaluate`.

        Every cycle calls `leaf_eval_fn` exactly once, so a batch of searches at
        different cycles shares one batched evaluation. Cycles past
        `search_done` keep iterating (self-play runs them while it waits to
        play its moves), each with a key of its own.
        """
        root_key, iterate_key, _ = jax.random.split(key, 3)
        # the same key `evaluate` gives this iteration. Folded in rather than
        # split off: under vmap, indexing a split by each tree's iteration would
        # compute all `num_iterations` keys in every tree, every cycle
        iteration_key = jax.random.fold_in(iterate_key, jnp.maximum(cycle - 1, 0))
        traverse_key, leaf_eval_key, _ = jax.random.split(iteration_key, 3)
        root_eval_key, _ = jax.random.split(root_key)
        at_root = cycle == 0
        # evaluate either the root (cycle 0) or the leaf, then apply either the
        # root's update or the leaf's. Both updates are computed, as under vmap
        # a lax.cond would anyway, but each writes only what it changes, where a
        # cond would select between two whole trees
        leaf = self.find_leaf(traverse_key, state, env_step_fn)
        policy_logits, value = self.leaf_eval_fn(
            jax.tree.map(lambda r, l: jnp.where(at_root, r, l), env_state, leaf[2]),
            params,
            jnp.where(at_root, root_eval_key, leaf_eval_key),
        )
        # the leaf's update goes first. The root's update writes the root's
        # state, which doesn't depend on what the traversal read from the tree,
        # so if it came first XLA would copy the arrays the traversal reads
        # (whole trees of states, every cycle) instead of ordering the reads
        # before the write. Only one of the two updates writes anything
        state = self.expand(state, leaf, policy_logits, value, write=~at_root)
        return self.expand_root(
            state, env_state, root_metadata, policy_logits, value, write=at_root
        )

    def search_output(
        self,
        key: jax.Array,
        state: MCTSTree,
        env_state: Any,
        root_metadata: StepMetadata,
        params: Any,
        env_step_fn: EnvStepFn,
    ) -> EvalOutput:
        """Picks the move once a search is done, and returns it with the
        policy weights.

        The weights are the root's children's visit counts, normalized (uniform
        if none has been visited). The move is sampled in proportion to the
        weights to the power of 1 / `temperature`; at temperature 0 it's the
        most visited action, ties broken at random.
        """
        _, _, sample_key = jax.random.split(key, 3)
        n = state.get_child_data("n", state.ROOT_INDEX)
        total = n.sum(axis=-1)
        weights = jnp.where(total > 0, n / jnp.maximum(total, 1), 1 / n.shape[-1])
        if self.temperature == 0:
            # pick one of the most visited actions at random (equal visits give
            # exactly equal weights)
            noise = jax.random.uniform(sample_key, shape=weights.shape)
            action = jnp.argmax(jnp.where(weights == weights.max(), noise, -1.0))
            return EvalOutput(state, action, weights)
        tempered = weights ** (1 / self.temperature)
        tempered /= tempered.sum()
        action = jax.random.choice(sample_key, tempered.shape[-1], p=tempered)
        return EvalOutput(state, action, weights)

    def get_value(self, state: MCTSTree) -> jax.Array:
        """Returns the root's value estimate: the mean of the values
        backpropagated to it.
        """
        return state.data_at(state.ROOT_INDEX).q

    def expand_root(
        self,
        tree: MCTSTree,
        root_embedding: Any,
        root_metadata: StepMetadata,
        policy_logits: jax.Array,
        value: ArrayLike,
        write: ArrayLike = True,
    ) -> MCTSTree:
        """Writes the evaluation of the root into the tree.

        The root gets the `prior` of `policy_logits`, with the search's
        Dirichlet noise mixed in and floored by `legal_prior`, as its prior,
        and `root_embedding` as its state. A new root also gets `value` and one
        visit; a root kept from the previous move keeps its visits and value.
        Does nothing if `write` is False (see `Tree.set_root`).
        """
        mask = root_metadata.action_mask
        prior = self.prior(policy_logits, mask)
        if self.dirichlet_epsilon:
            # the softmax of log-Gamma(alpha) draws is a Dirichlet(alpha) sample,
            # here over the legal actions only, as in AlphaZero. Both are
            # distributions over the legal actions, so their mix is too
            lowest = jnp.finfo(policy_logits).min
            noise = jax.nn.softmax(jnp.where(mask, tree.root_noise, lowest))
            epsilon = self.dirichlet_epsilon
            mixed = (1 - epsilon) * prior + epsilon * noise
            # fast searches' roots take no noise. The barrier keeps XLA from
            # fusing the mix into the select, which it does differently in
            # `evaluate` and in a search a cycle at a time, rounding differently
            if self.pcr_fast_prob > 0:
                mixed = jnp.where(tree.fast, prior, jax.lax.optimization_barrier(mixed))
            prior = mixed
        # positive for every legal action, where the softmax or the noise underflowed
        prior = self.legal_prior(prior, mask)
        node = tree.data_at(tree.ROOT_INDEX)
        visited = node.n > 0
        node = replace(
            node,
            p=prior,
            q=jnp.where(visited, node.q, value),
            n=jnp.where(visited, node.n, 1),
            embedding=root_embedding,
        )
        return tree.set_root(node, write=write)

    @staticmethod
    def legal_prior(prior: jax.Array, action_mask: jax.Array) -> jax.Array:
        """Floors each legal action's prior at the dtype's smallest normal
        number and sets each illegal one's to 0, so a node's prior is positive
        exactly where its action is legal: `PUCTSelector` reads the legal actions
        from it, and the tree stores no mask.

        A softmax underflows to 0 for a legal action whose logit is about 87
        below the highest (float32), as can the root noise's share, and GPUs
        flush subnormals to 0. The floor changes a prior by at most 1.2e-38.
        """
        tiny = jnp.finfo(prior.dtype).tiny
        return jnp.where(action_mask, jnp.maximum(prior, tiny), 0.0)

    def prior(self, policy_logits: jax.Array, action_mask: jax.Array) -> jax.Array:
        """Computes a node's prior: the softmax of `policy_logits` divided by
        `prior_temperature`, over the legal actions (0 for the others).
        """
        # divided before masking: the lowest float divided by a temperature
        # below 1 would overflow
        logits = policy_logits / self.prior_temperature
        return jax.nn.softmax(jnp.where(action_mask, logits, jnp.finfo(logits).min))

    def find_leaf(
        self, key: jax.Array, tree: MCTSTree, env_step_fn: EnvStepFn
    ) -> tuple[jax.Array, jax.Array, Any, StepMetadata]:
        """Walks down from the root to the leaf the next iteration evaluates.

        At each node it chooses an action with `action_selector`, and moves on
        to that child if it exists and isn't terminal. It stops at the first
        action without a child (or with a terminal one) and steps the
        environment along it. Returns the parent's index, the action, and the
        resulting environment state and metadata.
        """

        # keep going while the chosen action leads to an existing child that
        # isn't terminal
        def can_descend(state: tuple[jax.Array, jax.Array]) -> jax.Array:
            parent, action = state
            child = tree.edge_map[parent, action]
            return tree.is_edge(parent, action) & ~tree.data_at(child).terminated

        # a traversal visits each node at most once, so folding the node's index
        # into the key gives each selection its own key
        def select(index: ArrayLike) -> jax.Array:
            node_key = jax.random.fold_in(key, index)
            return self.action_selector(node_key, tree, index, self.discount)

        def descend_once(
            state: tuple[jax.Array, jax.Array],
        ) -> tuple[jax.Array, jax.Array]:
            child = tree.edge_map[state[0], state[1]]
            return child, select(child)

        # one trip of the loop descends `traversal_unroll` levels. The loop's
        # check of `can_descend` covers the first level; each later level leaves
        # the state unchanged once the traversal has reached its leaf
        def unrolled(state: tuple[jax.Array, jax.Array]) -> tuple[jax.Array, jax.Array]:
            state = descend_once(state)
            for _ in range(self.traversal_unroll - 1):
                down = can_descend(state)
                state = jax.tree.map(
                    partial(jnp.where, down), descend_once(state), state
                )
            return state

        root = jnp.asarray(tree.ROOT_INDEX)
        parent, action = jax.lax.while_loop(can_descend, unrolled, (root, select(root)))
        embedding, metadata = env_step_fn(tree.data_at(parent).embedding, action)
        return parent, action, embedding, metadata

    def expand(
        self,
        tree: MCTSTree,
        leaf: tuple[ArrayLike, ArrayLike, Any, StepMetadata],
        policy_logits: jax.Array,
        value: ArrayLike,
        write: ArrayLike = True,
    ) -> MCTSTree:
        """Adds `leaf` (from `find_leaf`) to the tree and backpropagates its
        value up to the root.

        The new node's prior is the `prior` of `policy_logits`, floored by
        `legal_prior`, and its value is `value`, or the reward if the leaf is
        terminal. If the action leads to a terminal node already in the tree, no
        node is added: that node gets one more visit, valued at the game's
        outcome. In a full tree the new node replaces an evicted leaf; if
        there's none to evict, nothing changes. Then every node from the parent
        up to the root gets one more visit and the value, negated (or
        discounted) once per level. Does nothing if `write` is False.
        """
        parent, action, embedding, metadata = leaf
        player_reward = metadata.rewards[metadata.cur_player_id]
        value = jnp.where(metadata.terminated, player_reward, value)
        # compute both the new node and the revisited one and pick field by
        # field: under vmap a lax.cond on `exists` would compute both anyway, as
        # a select between whole trees (see `Tree.set_child`)
        exists = tree.is_edge(parent, action)
        node = tree.data_at(tree.edge_map[parent, action])
        node = MCTSNode(
            n=jnp.where(exists, node.n + 1, 1),
            q=jnp.where(exists, (node.q * node.n + value) / (node.n + 1), value),
            p=self.legal_prior(
                self.prior(policy_logits, metadata.action_mask), metadata.action_mask
            ),
            terminated=metadata.terminated,
            embedding=embedding,
        )
        # choose the leaf to evict if the tree is full: the least visited leaf
        # other than the root and `parent`, avoiding the root's children unless
        # every leaf is one (their visits make the policy weights). Ties go to
        # the leaf whose parent has the fewest visits, which the search is least
        # likely to come back to. The evicted leaf's visits stay counted in its
        # ancestors, as if it had never been expanded, and it can be expanded
        # again later
        index = jnp.arange(tree.capacity)
        leaves = tree.leaves() & (index != tree.ROOT_INDEX) & (index != parent)
        deep = leaves & (tree.parents != tree.ROOT_INDEX)
        candidates = jnp.where(deep.any(), deep, leaves)
        most = jnp.iinfo(tree.data.n.dtype).max
        n = jnp.where(candidates, tree.data.n, most)
        # (only the root's parent is NULL_INDEX, and the root isn't a candidate)
        parent_n = tree.data.n[jnp.maximum(tree.parents, 0)]
        evict = jnp.argmin(jnp.where(n == n.min(), parent_n, most))
        tree = tree.set_child(
            parent,
            action,
            node,
            evict=jnp.where(candidates.any(), evict, tree.NULL_INDEX),
            write=write,
        )
        # backpropagate only if the leaf made it into the tree. Otherwise (a
        # full tree with nothing to evict) the value would reach the root but no
        # child of it, and the selector would choose the same leaf again and
        # again. Every later iteration then does nothing
        landed = write & tree.is_edge(parent, action)
        # update every node from `parent` up to the root at once, rather than in
        # a loop up the path (see `Tree.path_to_root`)
        path = tree.path_to_root(
            jnp.where(landed, parent, tree.NULL_INDEX), self.max_depth
        )
        # the value each node on the path gets: discounted once per level up
        if abs(self.discount) == 1:
            # flip signs rather than multiply: the same values a loop up the
            # path computes, and no product for XLA to fuse into the update below
            # (an FMA rounds differently)
            levels = jnp.arange(1, path.shape[0] + 1)
            values = jnp.where(
                (self.discount == -1) & (levels % 2 == 1), jnp.negative(value), value
            )
        else:
            values = value * jnp.cumprod(jnp.full(path.shape, self.discount))
        # entries past the root point out of bounds, so their writes are dropped
        index = jnp.where(path == tree.NULL_INDEX, tree.capacity, path)
        # one more visit, and the value averaged in. Only n and q are read and
        # written: the rest of the node data (the states above all) doesn't
        # change
        n, q = tree.data.n[index], tree.data.q[index]
        return replace(
            tree,
            data=replace(
                tree.data,
                n=tree.data.n.at[index].set(n + 1, mode="drop"),
                q=tree.data.q.at[index].set((q * n + values) / (n + 1), mode="drop"),
            ),
        )

    def reset(self, state: MCTSTree) -> MCTSTree:
        """Empties the tree."""
        return state.reset()

    def step(self, state: MCTSTree, action: jax.Array) -> MCTSTree:
        """Moves the tree on after `action` is played: keeps the action's
        subtree, or empties the tree if `persist_tree` is off.
        """
        if self.persist_tree:
            return state.get_subtree(action)
        return state.reset()

    def next_state(
        self,
        state: MCTSTree,
        action: jax.Array,
        reset: ArrayLike,
        active: ArrayLike = True,
    ) -> MCTSTree:
        """Does `step`, or `reset` if `reset` is True, in a single pass over the
        tree (see `Tree.get_subtree`). Trees where `active` is False are left
        unchanged.
        """
        return state.get_subtree(
            action, reset=jnp.logical_or(reset, not self.persist_tree), active=active
        )

    def init(self, template_embedding: Any) -> MCTSTree:
        """Creates an empty tree for environment states shaped like
        `template_embedding`.
        """
        return init_mcts_tree(
            self.max_nodes,
            self.branching_factor,
            MCTSNode(
                n=jnp.array(0, dtype=jnp.int32),
                p=jnp.zeros((self.branching_factor,), dtype=jnp.float32),
                q=jnp.array(0.0, dtype=jnp.float32),
                terminated=jnp.array(False),
                embedding=template_embedding,
            ),
        )
