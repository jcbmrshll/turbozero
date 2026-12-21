from dataclasses import dataclass, replace
from functools import partial
from typing import Any, Literal

import jax
import jax.numpy as jnp
from jax.typing import ArrayLike

from core.evaluators.evaluator import Evaluator
from core.evaluators.mcts.action_selection import MCTSActionSelector
from core.evaluators.mcts.policy_targets import PolicyTarget, VisitCounts
from core.evaluators.mcts.state import (
    Leaf,
    MCTSNode,
    MCTSOutput,
    MCTSTree,
    SearchRecord,
    TraversalState,
    backprop_stats,
    init_mcts_tree,
    search_record,
    with_backprop_stats,
)
from core.types import EnvStepFn, EvalFn, StepMetadata


@dataclass(frozen=True)
class PlayoutCap:
    """Playout cap randomization (KataGo, https://arxiv.org/abs/1902.10565, section 3.1): each
    move's search is a full one, with probability `full_probability`, or else a fast one of
    `fast_iterations` iterations. Only full searches make training positions (see
    `MCTS.trains_on`); by default fast ones play their move without the root's noise (e.g.
    AlphaZero's Dirichlet noise), for strength. More moves for the same compute means more games,
    each with one outcome for the value to learn from, while the policy learns from full searches
    only.

    Attributes:
        full_probability: the share of moves searched in full, `num_iterations` iterations
        fast_iterations: the iterations of a fast search
        noisy: which searches' roots take the noise: "full" (KataGo's), or "fast", so that the
            fast searches explore and the full ones, which train, search the network's own prior
    """

    full_probability: float
    fast_iterations: int
    noisy: Literal["full", "fast"] = "full"

    def __post_init__(self):
        if self.noisy not in ("full", "fast"):
            raise ValueError(f'noisy must be "full" or "fast", got {self.noisy!r}')

    def get_config(self) -> dict:
        return {
            "full_probability": self.full_probability,
            "fast_iterations": self.fast_iterations,
            "noisy": self.noisy,
        }


# Disc scale for converting expected disc margins into [-1, 1] values in `MCTS.get_value`,
# matching donnager's `Search::root_value()` (`tanh(root_margin / 6.5)`).
MARGIN_VALUE_SCALE = 6.5


class MCTS(Evaluator):
    """Batched implementation of Monte Carlo Tree Search (MCTS).

    Not stateful. This class operates on 'MCTSTree' state objects.

    Compatible with `jax.vmap`, `jax.pmap`, `jax.jit`, etc.
    """

    def __init__(
        self,
        eval_fn: EvalFn,
        action_selector: MCTSActionSelector,
        branching_factor: int,
        max_nodes: int,
        num_iterations: int,
        discount: float = -1.0,
        temperature: float = 1.0,
        persist_tree: bool = True,
        count_reused_visits: bool = False,
        min_iterations: int = 0,
        policy_target: PolicyTarget | None = None,
        traversal_steps: int = 1,
        playout_cap: PlayoutCap | None = None,
        prior_temperature: float = 1.0,
        max_depth: int | None = None,
        terminal_value: Literal["reward", "score"] = "reward",
    ):
        """Initializes an MCTS evaluator.

        Args:
            eval_fn: leaf node evaluation function (env_state -> (policy_logits, value))
            action_selector: action selection function (eval_state -> action)
            branching_factor: max number of actions (== children per node)
            max_nodes: allocated size of MCTS tree. A search that needs a new node when the tree is
                full makes room by evicting a leaf (see `eviction_candidate`), so it searches all its
                iterations whatever the size; but evictions forget part of the tree, and with
                `persist_tree` the tree a search starts from can fill most of it, so allow for
                `num_iterations` on top of the subtree a search typically keeps
            num_iterations: number of MCTS iterations to perform per evaluate call
            discount: discount factor for MCTS (default: -1.0)
                - use a negative discount in two-player games (e.g. -1.0)
                - use a positive discount in single-player games (e.g. 1.0)
            temperature: temperature for root action selection (default: 1.0); at 0, the most visited
                action, ties broken at random
            persist_tree: whether to persist search tree state between calls to `evaluate` (default: True)
            count_reused_visits: (optional) with `persist_tree`, stop a search once its root has
                `num_iterations + 1` visits, those of the subtree it reused from the last search
                counted, rather than after `num_iterations` iterations (default: False). A search from
                a well-explored subtree then takes fewer iterations, and every root ends with the visits
                of a search from scratch. The tree then never holds more than
                `num_iterations + 1 + min_iterations` nodes, so `max_nodes` needs no more
            min_iterations: (optional) with `count_reused_visits`, the fewest iterations a search
                takes, however many visits it reused: the root's noise (e.g. AlphaZero's) only steers
                the visits of its own search (default: 0). At most `num_iterations`
            policy_target: (optional) what the policy trains towards, from the root of a finished
                search (default: `VisitCounts`, its visit distribution)
            traversal_steps: (optional) steps down the tree a traversal takes between checks for
                having reached its leaf (default: 1). Steps past it change nothing, so the search is
                the same whatever the number; but on GPU each check waits on the host, and under
                vmap a traversal goes on until the deepest in the batch is done: more steps a check
                wait less and compute more, and which is fastest depends on the trees' depth
            playout_cap: (optional) search each move in full (`num_iterations` iterations) only
                some of the time, and otherwise with fewer, see `PlayoutCap`. With
                `count_reused_visits`, a fast search stops at `fast_iterations + 1` root visits
            prior_temperature: (optional) the softmax temperature of the prior, at every node: the
                network's policy logits are divided by it before the softmax (default: 1.0, the
                policy itself). Above 1 flattens the prior, so the search tries more of the moves
                the network rates low (Leela Chess Zero's policy softmax temperature). The root's
                noise is mixed into the flattened prior; `root_logits` stay the network's
            max_depth: (optional) the deepest a node can be below the root, e.g. the most moves
                a game has left from any position (default: None, any depth the tree has room
                for). Backpropagation then works over paths of at most `max_depth` nodes rather
                than `max_nodes` (see `Tree.path_to_root`), which on GPU is most of its cost: 1%
                of a scan 9x64 Othello search cycle at 512 nodes, 5% of a 2x32's. It doesn't change
                the search, as long as no node is deeper; one that is would back its value up to
                only some of its ancestors, the root not among them
            terminal_value: (optional) which `StepMetadata` field supplies a terminal leaf's
                value: "reward" (default, `metadata.rewards[cur_player_id]` on [-1, 1]) or
                "score" (`metadata.scores[cur_player_id]`, e.g. Othello's exact final disc
                margin in [-64, 64] for expected-margin MCTS). With "score", `get_value` maps
                the backed-up root score onto [-1, 1] via `tanh(q / MARGIN_VALUE_SCALE)` so
                callers expecting [-1, 1] values (self-play metrics, validators, resignation)
                remain on a comparable scale.
        """
        if terminal_value not in ("reward", "score"):
            raise ValueError(
                f'terminal_value must be "reward" or "score", got {terminal_value!r}'
            )
        if max_depth is not None and max_depth < 1:
            raise ValueError(f"max_depth must be at least 1, got {max_depth}")
        if prior_temperature <= 0:
            raise ValueError(
                f"prior_temperature must be positive, got {prior_temperature}"
            )
        if traversal_steps < 1:
            raise ValueError(
                f"traversal_steps must be at least 1, got {traversal_steps}"
            )
        if min_iterations < 0 or min_iterations > num_iterations:
            raise ValueError(
                f"min_iterations must be 0 to num_iterations ({num_iterations}), "
                f"got {min_iterations}"
            )
        if playout_cap is not None and not (
            0 < playout_cap.full_probability <= 1
            and 0 < playout_cap.fast_iterations < num_iterations
        ):
            raise ValueError(
                "a playout cap's full_probability must be in (0, 1] and its fast_iterations "
                f"between 1 and num_iterations ({num_iterations}) - 1, got {playout_cap}"
            )
        super().__init__(discount=discount)
        self.playout_cap = playout_cap
        self.count_reused_visits = count_reused_visits
        self.min_iterations = min_iterations
        self.eval_fn = eval_fn
        self.num_iterations = num_iterations
        self.branching_factor = branching_factor
        self.max_nodes = max_nodes
        self.action_selector = action_selector
        self.temperature = temperature
        self.persist_tree = persist_tree
        self.policy_target = policy_target or VisitCounts()
        self.traversal_steps = traversal_steps
        self.prior_temperature = prior_temperature
        self.max_depth = max_depth
        self.terminal_value = terminal_value

    def get_config(self) -> dict:
        """Returns a config object for checkpoints."""
        return {
            "eval_fn": self.eval_fn.__name__,
            "num_iterations": self.num_iterations,
            "branching_factor": self.branching_factor,
            "max_nodes": self.max_nodes,
            "action_selection_config": self.action_selector.get_config(),
            "discount": self.discount,
            "temperature": self.temperature,
            "persist_tree": self.persist_tree,
            "count_reused_visits": self.count_reused_visits,
            "min_iterations": self.min_iterations,
            "policy_target_config": self.policy_target.get_config(),
            "traversal_steps": self.traversal_steps,
            "playout_cap": self.playout_cap.get_config()
            if self.playout_cap is not None
            else None,
            "prior_temperature": self.prior_temperature,
            "max_depth": self.max_depth,
            "terminal_value": self.terminal_value,
        }

    def evaluate(
        self,  # pylint: disable=arguments-differ
        key: jax.Array,
        eval_state: MCTSTree,
        env_state: Any,
        root_metadata: StepMetadata,
        params: Any,
        env_step_fn: EnvStepFn,
        **kwargs,
    ) -> MCTSOutput:
        """Performs `self.num_iterations` MCTS iterations on an `MCTSTree` (fewer with
        `count_reused_visits`, see `search_done`).

        Samples an action to take from the root node after search is completed.

        Args:
            key: rng
            eval_state: `MCTSTree` to evaluate, could be empty or partially complete
            env_state: current environment state
            root_metadata: metadata for the root node of the tree
            params: parameters to pass to the the leaf evaluation function
            env_step_fn: env step fn: (env_state, action) -> (new_env_state, metadata)

        Returns:
            MCTSOutput: contains new tree state, selected action, root value, and policy weights
        """
        eval_state = self.start_search(key, eval_state)
        # store current state metadata in the root node
        root_key, iterate_key, sample_key = jax.random.split(key, 3)
        eval_state = self.update_root(
            root_key, eval_state, env_state, params, root_metadata=root_metadata
        )
        # perform 'num_iterations' iterations of MCTS
        iterate = partial(self.iterate, params=params, env_step_fn=env_step_fn)

        def iteration(state: MCTSTree, i: jax.Array) -> tuple[MCTSTree, None]:
            # the i-th iteration's key, as `search_cycle` makes it
            k = jax.random.fold_in(iterate_key, i)
            if not self.count_reused_visits and self.playout_cap is None:
                return iterate(k, state), None
            # after the root's evaluation and `i` iterations, as `search_cycle` counts them
            return iterate(k, state, write=~self.search_done(state, i + 1)), None

        eval_state, _ = jax.lax.scan(
            iteration, eval_state, jnp.arange(self.num_iterations)
        )
        # sample action based on root visit counts
        # (also get normalized policy weights for training purposes)
        action, policy_weights = self.sample_root_action(sample_key, eval_state)
        return MCTSOutput(
            eval_state=eval_state,
            action=action,
            policy_weights=policy_weights,
            action_values=self.root_action_values(eval_state),
        )

    def search_cycles(self) -> int:
        """The root's evaluation, then `num_iterations` iterations."""
        return self.num_iterations + 1

    def mean_iterations(self) -> float:
        """The iterations a search runs on average: `num_iterations`, or with a `playout_cap`,
        its mix of full and fast searches' (counting reused visits, at most these)."""
        cap = self.playout_cap
        if cap is None:
            return float(self.num_iterations)
        return (
            cap.full_probability * self.num_iterations
            + (1 - cap.full_probability) * cap.fast_iterations
        )

    def iterations(self, state: MCTSTree) -> jax.Array:
        """The iterations of the search in `state`: `num_iterations`, or a fast search's (see
        `PlayoutCap`)."""
        if self.playout_cap is None:
            return jnp.array(self.num_iterations)
        return jnp.where(
            state.fast, self.playout_cap.fast_iterations, self.num_iterations
        )

    def search_done(self, state: MCTSTree, cycles: jax.Array) -> jax.Array:
        """Done after the root's evaluation and its `iterations`; with `count_reused_visits`,
        also once the root has `iterations + 1` visits, after its evaluation and
        `min_iterations` iterations."""
        iterations = self.iterations(state)
        done = cycles >= iterations + 1
        if not self.count_reused_visits:
            return done
        visited = state.data.n[state.ROOT_INDEX] > iterations
        return done | (visited & (cycles >= 1 + self.min_iterations))

    def trains_on(self, state: MCTSTree) -> jax.Array:
        """Whether the search in `state` makes a training position: unless it's a fast one
        (see `PlayoutCap`). Without a `playout_cap`, every search does, whatever `state.fast`
        holds (e.g. a search state saved by a run with one)."""
        if self.playout_cap is None:
            return jnp.ones_like(state.fast)
        return ~state.fast

    def start_search(
        self, key: jax.Array, state: MCTSTree, active: ArrayLike = True
    ) -> MCTSTree:
        """Draws the root's noise (see `root_noise`) for the search for a move with key `key`, as
        `evaluate` does first: a search a cycle at a time draws it once, rather than in every
        cycle (under vmap, the root's update is computed in every cycle, see `search_cycle`).
        With a `playout_cap`, also draws whether the search is a fast one; without one, every
        search is a full one.

        Args: see `Evaluator.start_search`.

        Returns:
            MCTSTree: the tree, with its `root_noise` (and `fast`)
        """
        # the 4th key of the split: the first 3 are those `evaluate` splits off (the split's i-th
        # key doesn't depend on how many it makes)
        root_key, _, _, cap_key = jax.random.split(key, 4)
        _, noise_key = jax.random.split(root_key)
        noise = self.root_noise(noise_key, state.root_noise.shape)
        state = replace(state, root_noise=jnp.where(active, noise, state.root_noise))
        if self.playout_cap is None:
            return replace(state, fast=jnp.zeros_like(state.fast))
        fast = ~jax.random.bernoulli(cap_key, self.playout_cap.full_probability)
        return replace(state, fast=jnp.where(active, fast, state.fast))

    def root_noise(self, key: jax.Array, shape: tuple[int, ...]) -> jax.Array:  # pylint: disable=unused-argument
        """The noise the root's prior takes (see `root_prior`): none.

        Args:
            key: rng
            shape: (F,)

        Returns:
            jax.Array: the noise, float32
        """
        return jnp.zeros(shape, dtype=jnp.float32)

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
        """The root's evaluation (cycle 0), or an iteration: what `evaluate` does after
        `start_search`, a step at a time, with the same keys. Either way, one network evaluation, so that a batch of searches
        at different points evaluates the network once a cycle. Past `search_done`, more
        iterations, each with a key of its own.

        Args: see `Evaluator.search_cycle`.

        Returns:
            MCTSTree: updated MCTSTree
        """
        root_key, iterate_key, _ = jax.random.split(key, 3)
        # the iteration's key, as `evaluate` makes it: folded in rather than split off, so that
        # a cycle derives only its own (under vmap, indexing a split by each tree's iteration
        # would compute all `num_iterations` keys in every tree, every cycle)
        iteration_key = jax.random.fold_in(iterate_key, jnp.maximum(cycle - 1, 0))
        traverse_key, leaf_eval_key, expand_key = jax.random.split(iteration_key, 3)
        root_eval_key, _ = jax.random.split(root_key)
        at_root = cycle == 0
        # the network evaluates the root or the leaf; then the tree takes one of the two updates.
        # Both are computed, as under vmap a lax.cond would, but they write only what they change,
        # where a cond would select between two whole trees
        leaf = self.find_leaf(traverse_key, state, env_step_fn)
        policy_logits, value = self.eval_fn(
            jax.tree.map(
                lambda r, l: jnp.where(at_root, r, l), env_state, leaf.embedding
            ),
            params,
            jnp.where(at_root, root_eval_key, leaf_eval_key),
        )
        # the leaf's update first: the root's writes the root's state, which doesn't depend on
        # the traversal's reads of the tree, so XLA would copy the arrays they read (whole trees
        # of states, every cycle) rather than order them before it. Either way round, only one
        # of the two writes anything
        state = self.expand(
            expand_key, state, leaf, policy_logits, value, write=~at_root
        )
        return self.expand_root(
            root_key,
            state,
            env_state,
            root_metadata,
            policy_logits,
            value,
            write=at_root,
        )

    def search_output(
        self,
        key: jax.Array,
        state: MCTSTree,
        env_state: Any,
        root_metadata: StepMetadata,
        params: Any,
        env_step_fn: EnvStepFn,
    ) -> MCTSOutput:
        """Samples the action to take from the root, as `evaluate` does after its iterations.

        Args: see `Evaluator.search_output`.

        Returns:
            MCTSOutput: as `evaluate`'s
        """
        _, _, sample_key = jax.random.split(key, 3)
        action, policy_weights = self.sample_root_action(sample_key, state)
        return MCTSOutput(
            eval_state=state,
            action=action,
            policy_weights=policy_weights,
            action_values=self.root_action_values(state),
        )

    def root_action_values(self, tree: MCTSTree) -> jax.Array:
        """The root children's mean values, from the root player's perspective; 0 for
        unvisited children. Under parent-centered margin PUCT (`margin_tau` set on the selector),
        maps each visited child's margin difference into [-1, 1] via
        `tanh((child_q - root_q) / margin_tau)` so downstream value-gap sampling stays on the
        same scale as PUCT."""
        n = tree.get_child_data("n", tree.ROOT_INDEX)
        q = tree.get_child_data("q", tree.ROOT_INDEX) * self.discount
        tau = getattr(self.action_selector, "margin_tau", None)
        if tau is not None:
            root_q = tree.data_at(tree.ROOT_INDEX).q
            q = jnp.tanh((q - root_q) / tau)
        return jnp.where(n > 0, q, 0.0)

    def get_value(self, state: MCTSTree) -> jax.Array:
        """Returns value estimate of the environment state stored in the root node of the tree.

        When `terminal_value == "score"`, maps the backed-up expected score onto [-1, 1] via
        `tanh(q / MARGIN_VALUE_SCALE)` (matching donnager's `Search::root_value`).

        Args:
            state: MCTSTree to evaluate

        Returns:
            jax.Array: value estimate of the environment state stored in the root node of the tree
        """
        q = state.data_at(state.ROOT_INDEX).q
        if self.terminal_value == "score":
            return jnp.tanh(q / MARGIN_VALUE_SCALE)
        return q

    def search_record(self, state: MCTSTree) -> SearchRecord:
        """The record of what the search in `state` explored, see `SearchRecord`."""
        return search_record(state)

    def update_root(
        self,
        key: jax.Array,
        tree: MCTSTree,
        root_embedding: Any,
        params: Any,
        root_metadata: StepMetadata,
        **kwargs,
    ) -> MCTSTree:  # pylint: disable=unused-argument
        """Populates the root node of an MCTSTree.

        Args:
            key: rng
            tree: MCTSTree to update
            root_embedding: root environment state
            params: nn parameters
            root_metadata: metadata of the root environment state

        Returns:
            MCTSTree: updated MCTSTree
        """
        eval_key, _ = jax.random.split(key)
        policy_logits, value = self.eval_fn(root_embedding, params, eval_key)
        return self.expand_root(
            key, tree, root_embedding, root_metadata, policy_logits, value
        )

    def expand_root(
        self,
        key: jax.Array,
        tree: MCTSTree,
        root_embedding: Any,
        root_metadata: StepMetadata,
        policy_logits: jax.Array,
        value: ArrayLike,
        write: ArrayLike = True,
    ) -> MCTSTree:
        """Populates the root node of an MCTSTree with the network's evaluation of it.

        Args:
            key: rng, `update_root`'s (the root's noise is `start_search`'s)
            tree: MCTSTree to update
            root_embedding: root environment state
            root_metadata: metadata of the root environment state
            policy_logits: the root's policy logits
            value: the root's value
            write: (optional) whether to; if not, the tree is left as it is (see `Tree.set_root`)

        Returns:
            MCTSTree: updated MCTSTree
        """
        policy = self.prior(policy_logits, root_metadata.action_mask)
        prior = self.root_prior(tree.root_noise, policy, root_metadata.action_mask)
        if self.playout_cap is not None:
            # only the `noisy` searches' roots take the noise. The barrier keeps XLA from fusing the
            # noise's mix into the select, which it does differently in `evaluate` and in a search
            # a cycle at a time, rounding the prior differently
            noiseless = tree.fast if self.playout_cap.noisy == "full" else ~tree.fast
            prior = jnp.where(noiseless, policy, jax.lax.optimization_barrier(prior))
        # every legal action's positive, where the softmax or the noise underflowed too
        prior = self.legal_prior(prior, root_metadata.action_mask)
        policy_logits = jnp.where(
            root_metadata.action_mask, policy_logits, jnp.finfo(policy_logits).min
        )
        root_node = self.update_root_node(
            tree.data_at(tree.ROOT_INDEX), prior, value, root_embedding
        )
        # the network's evaluation, before the prior's noise and the search's averaging
        tree = replace(
            tree,
            root_logits=jnp.where(write, policy_logits, tree.root_logits),
            root_value=jnp.where(write, value, tree.root_value),
        )
        return tree.set_root(root_node, write=write)

    def prior(self, policy_logits: jax.Array, action_mask: jax.Array) -> jax.Array:
        """A node's prior over its legal actions: the softmax of the network's policy logits
        at `prior_temperature`, 0 for illegal actions.

        Args:
            policy_logits: the network's policy logits
            action_mask: the legal actions

        Returns:
            jax.Array: the prior
        """
        # divided before masking, so the masked logits stay finite: dividing the lowest float by a
        # temperature below 1 would overflow it
        return jax.nn.softmax(
            jnp.where(
                action_mask,
                policy_logits / self.prior_temperature,
                jnp.finfo(policy_logits).min,
            )
        )

    @staticmethod
    def legal_prior(prior: jax.Array, action_mask: jax.Array) -> jax.Array:
        """`prior` with every legal action's at least the dtype's smallest normal number and every
        illegal one's 0: positive exactly where the action is legal, so the prior a node keeps is
        its legal-action mask too (see `PUCTSelector`). A softmax underflows to 0 for a legal
        action whose logit is about 87 below the highest (float32's range; GPUs flush
        subnormals to 0); the floor changes the prior by less than 1e-36."""
        tiny = jnp.finfo(prior.dtype).tiny
        return jnp.where(action_mask, jnp.maximum(prior, tiny), 0.0).astype(prior.dtype)

    def root_prior(
        self, noise: jax.Array, policy: jax.Array, action_mask: jax.Array
    ) -> jax.Array:  # pylint: disable=unused-argument
        """The root's prior, from the network's policy over the legal actions: the policy itself.

        Args:
            noise: the search's `root_noise`
            policy: the network's policy, 0 for illegal actions
            action_mask: the legal actions

        Returns:
            jax.Array: the prior
        """
        return policy

    def iterate(
        self,
        key: jax.Array,
        tree: MCTSTree,
        params: Any,
        env_step_fn: EnvStepFn,
        write: ArrayLike = True,
    ) -> MCTSTree:
        """Performs one iteration of MCTS.

        1. Traverse to leaf node.
        2. Evaluate Leaf Node
        3. Expand Leaf Node (add to tree)
        4. Backpropagate

        Args:
            key: rng
            tree: MCTSTree to evaluate
            params: parameters to pass to the the leaf evaluation function
            env_step_fn: env step fn: (env_state, action) -> (new_env_state, metadata)
            write: (optional) whether to; if not, the tree is left as it is (see `expand`)

        Returns:
            MCTSTree: updated MCTSTree
        """
        traverse_key, eval_key, key = jax.random.split(key, 3)
        leaf = self.find_leaf(traverse_key, tree, env_step_fn)
        policy_logits, value = self.eval_fn(leaf.embedding, params, eval_key)
        return self.expand(key, tree, leaf, policy_logits, value, write=write)

    def find_leaf(self, key: jax.Array, tree: MCTSTree, env_step_fn: EnvStepFn) -> Leaf:
        """Traverses from the root to the leaf an iteration evaluates, and steps to its state.

        Args:
            key: rng, for the traversal
            tree: MCTSTree to search
            env_step_fn: env step fn: (env_state, action) -> (new_env_state, metadata)

        Returns:
            Leaf: the leaf
        """
        traversal_state = self.traverse(key, tree)
        parent, action = traversal_state.parent, traversal_state.action
        embedding, metadata = env_step_fn(tree.data_at(parent).embedding, action)
        return Leaf(
            parent=parent, action=action, embedding=embedding, metadata=metadata
        )

    def expand(
        self,
        key: jax.Array,
        tree: MCTSTree,
        leaf: Leaf,
        policy_logits: jax.Array,
        value: ArrayLike,
        write: ArrayLike = True,
    ) -> MCTSTree:
        """Adds a leaf with the network's evaluation of it to the tree, and backpropagates its value.

        Args:
            key: rng, for backpropagation
            tree: MCTSTree to update
            leaf: the leaf (see `find_leaf`)
            policy_logits: the leaf's policy logits
            value: the leaf's value
            write: (optional) whether to; if not, the tree is left as it is (see `Tree.set_child`)

        Returns:
            MCTSTree: updated MCTSTree
        """
        parent, action = leaf.parent, leaf.action
        new_embedding, metadata = leaf.embedding, leaf.metadata
        if self.terminal_value == "score":
            if metadata.scores is None:
                raise ValueError(
                    'terminal_value="score" requires an environment whose StepMetadata '
                    "populates `scores`"
                )
            player_terminal = metadata.scores[metadata.cur_player_id]
        else:
            player_terminal = metadata.rewards[metadata.cur_player_id]
        policy = self.legal_prior(
            self.prior(policy_logits, metadata.action_mask), metadata.action_mask
        )
        value = jnp.where(metadata.terminated, player_terminal, value)
        # add leaf node to tree, or update it if it's already there (e.g. a terminal node)
        node_exists = tree.is_edge(parent, action)
        node_idx = tree.edge_map[parent, action]
        # both are computed and one picked node by node: under vmap a lax.cond on `node_exists`
        # would run both anyway, as a select between whole trees (see `Tree.set_child`)
        visited = self.visit_node(
            node=tree.data_at(node_idx),
            value=value,
            p=policy,
            terminated=metadata.terminated,
            embedding=new_embedding,
        )
        new = self.new_node(
            policy=policy,
            value=value,
            embedding=new_embedding,
            terminated=metadata.terminated,
        )
        node_data = jax.tree.map(
            lambda v, n: jnp.where(node_exists, v, n), visited, new
        )
        # when the tree is full, a new leaf takes the slot of the least-visited leaf
        tree = tree.set_child(
            parent,
            action,
            node_data,
            evict=self.eviction_candidate(tree, parent),
            write=write,
        )
        # backpropagate, only if the leaf is in the tree: otherwise (a full tree with nothing to
        # evict) its value would reach the root but no child of it, and PUCT would choose the same
        # leaf again and again. Every later iteration then does nothing, and the search ends early
        landed = write & tree.is_edge(parent, action)
        return self.backpropagate(
            key, tree, jnp.where(landed, parent, tree.NULL_INDEX), value
        )

    def eviction_candidate(self, tree: MCTSTree, parent: ArrayLike) -> jax.Array:
        """The leaf to evict if the tree is full and an iteration needs a new node under `parent`:
        the least-visited leaf, other than the root and `parent`, and not a child of the root unless
        every leaf is (the root's children hold the policy target); of those, the one whose parent
        has the fewest visits, which the search is least likely to come back to. The evicted leaf's
        visits stay counted in its ancestors, as if it had never been expanded; PUCT can expand it
        again.

        Args:
            tree: MCTSTree, full
            parent: index of the node the new leaf goes under

        Returns:
            jax.Array: the leaf's index, or NULL_INDEX if there is none
        """
        index = jnp.arange(tree.capacity)
        leaves = tree.leaves() & (index != tree.ROOT_INDEX) & (index != parent)
        deep = leaves & (tree.parents != tree.ROOT_INDEX)
        candidates = jnp.where(deep.any(), deep, leaves)
        most = jnp.iinfo(tree.data.n.dtype).max
        n = jnp.where(candidates, tree.data.n, most)
        # (only the root's parent is NULL_INDEX, and the root isn't a candidate)
        parent_n = tree.data.n[jnp.maximum(tree.parents, 0)]
        # of the least visited, the first with the least visited parent
        leaf = jnp.argmin(jnp.where(n == n.min(), parent_n, most))
        return jnp.where(candidates.any(), leaf, tree.NULL_INDEX)

    def traverse(self, key: jax.Array, tree: MCTSTree) -> TraversalState:
        """Traverse from the root node until an unvisited leaf node is reached.

        Args:
            key: rng, for the action selector
            tree: MCTSTree to evaluate

        Returns:
            TraversalState: state of the traversal
                - parent: index of the parent node
                - action: action to take from the parent node
        """

        # continue while:
        # - there is an existing edge corresponding to the chosen action
        # - AND the child node connected to that edge is not terminal
        def cond_fn(state: TraversalState) -> jax.Array:
            return jnp.logical_and(
                tree.is_edge(state.parent, state.action),
                ~(tree.data_at(tree.edge_map[state.parent, state.action]).terminated),
                # TODO: maximum depth
            )

        # a traversal visits each node at most once, so each selection gets its own key
        def select(node_idx: ArrayLike) -> jax.Array:
            node_key = jax.random.fold_in(key, node_idx)
            return self.action_selector(node_key, tree, node_idx, self.discount)

        # each step, unless the traversal is already at its leaf:
        # - get the index of the child node connected to the chosen action
        # - choose the action to take from the child node
        def step(state: TraversalState) -> TraversalState:
            descend = cond_fn(state)
            node_idx = tree.edge_map[state.parent, state.action]
            action = select(node_idx)
            return TraversalState(
                parent=jnp.where(descend, node_idx, state.parent),
                action=jnp.where(descend, action, state.action),
            )

        # `traversal_steps` steps between checks of the loop's condition: on GPU each check waits
        # on the host, and under vmap the loop runs until the deepest traversal in the batch is done
        def body_fn(state: TraversalState) -> TraversalState:
            for _ in range(self.traversal_steps):
                state = step(state)
            return state

        # choose the action to take from the root
        root_action = select(tree.ROOT_INDEX)
        # traverse from root to leaf
        return jax.lax.while_loop(
            cond_fn, body_fn, TraversalState(parent=tree.ROOT_INDEX, action=root_action)
        )

    def backpropagate(
        self, key: jax.Array, tree: MCTSTree, parent: ArrayLike, value: ArrayLike
    ) -> MCTSTree:  # pylint: disable=unused-argument
        """Backpropagate the value estimate from the leaf node to the root node and update visit counts.

        Args:
            key: rng
            tree: MCTSTree to evaluate
            parent: index of the parent node (in most cases, this is the new node added to the tree this iteration),
                or NULL_INDEX to back up nothing
            value: value estimate of the leaf node

        Returns:
            MCTSTree: updated search tree
        """

        # every node from `parent` up to the root is visited once, all at the same time (rather than
        # in a loop up the path, see `Tree.path_to_root`)
        # `parent` is at most `max_depth - 1` deep, below a new leaf
        path = tree.path_to_root(parent, self.max_depth)
        # the value is discounted once more at each level up
        if abs(self.discount) == 1:
            # flip signs rather than multiply: exactly the values a loop up the path computes, and
            # without a product XLA could fuse into the update below (an FMA rounds differently)
            levels = jnp.arange(1, path.shape[0] + 1)
            values = jnp.where(
                (self.discount == -1) & (levels % 2 == 1), jnp.negative(value), value
            )
        else:
            values = value * jnp.cumprod(jnp.full(path.shape, self.discount))
        # entries past the root point out of bounds, so their writes are dropped
        index = jnp.where(path == tree.NULL_INDEX, tree.capacity, path)
        stats = backprop_stats(tree)
        nodes = jax.tree.map(lambda x: x[index], stats)
        # increment visit counts and update value estimates
        visited = self.visit_node(nodes, values)
        stats = jax.tree.map(
            lambda x, y: x.at[index].set(y, mode="drop"), stats, visited
        )
        return with_backprop_stats(tree, stats)

    def sample_root_action(
        self, key: jax.Array, tree: MCTSTree
    ) -> tuple[jax.Array, jax.Array]:
        """Sample an action based on the root visit counts.

        Args:
            key: rng
            tree: MCTSTree to evaluate

        Returns:
            Tuple[jax.Array, jax.Array]: sampled action, the policy target (see `policy_target`)
        """
        target = self.policy_target(tree, self.discount)
        policy_weights = VisitCounts()(tree, self.discount)

        # zero temperature == argmax
        if self.temperature == 0:
            # of the most visited actions, one at random: equal visits give exactly equal weights
            noise = jax.random.uniform(key, shape=policy_weights.shape)
            action = jnp.argmax(
                jnp.where(policy_weights == policy_weights.max(), noise, -1.0)
            )
            return action, target

        # apply temperature
        policy_weights_t = policy_weights ** (1 / self.temperature)
        # re-normalize
        policy_weights_t /= policy_weights_t.sum()
        # sample action
        action = jax.random.choice(key, policy_weights_t.shape[-1], p=policy_weights_t)
        return action, target

    @staticmethod
    def visit_node(
        node: MCTSNode,
        value: ArrayLike,
        p: jax.Array | None = None,
        terminated: ArrayLike | None = None,
        embedding: Any | None = None,
    ) -> MCTSNode:
        """Update the visit counts and value estimate of a node.

        Args:
            node: MCTSNode to update
            value: value estimate to update the node with
            p: (optional) policy weights to overwrite the node's policy with
            terminated: (optional) whether the node is terminal
            embedding: (optional) embedding to overwrite the node's embedding with

        Returns:
            MCTSNode: updated MCTSNode
        """
        # update running value estimate
        q_value = ((node.q * node.n) + value) / (node.n + 1)
        # update other node attributes
        if p is None:
            p = node.p
        if terminated is None:
            terminated = node.terminated
        if embedding is None:
            embedding = node.embedding
        return replace(
            node,
            n=node.n + 1,  # increment visit count
            q=q_value,
            p=p,
            terminated=terminated,
            embedding=embedding,
        )

    @staticmethod
    def new_node(
        policy: jax.Array, value: ArrayLike, embedding: Any, terminated: ArrayLike
    ) -> MCTSNode:
        """Create a new MCTSNode.

        Args:
            policy: policy weights
            value: value estimate
            embedding: environment state embedding
                - 'embedding' because in some MCTS use-cases, e.g. MuZero, we store an embedding of the state
                  rather than the state itself. In AlphaZero, this is just the entire environment state.
            terminated: whether the state is terminal

        Returns:
            MCTSNode: initialized MCTSNode
        """
        return MCTSNode(
            n=jnp.array(1, dtype=jnp.int32),  # init visit count to 1
            p=policy,
            q=jnp.array(value, dtype=jnp.float32),
            terminated=jnp.array(terminated, dtype=jnp.bool_),
            embedding=embedding,
        )

    @staticmethod
    def update_root_node(
        root_node: MCTSNode,
        root_policy: jax.Array,
        root_value: ArrayLike,
        root_embedding: Any,
    ) -> MCTSNode:
        """Update the root node of the search tree.

        Args:
            root_node: node to update
            root_policy: policy weights
            root_value: value estimate
            root_embedding: environment state embedding

        Returns:
            MCTSNode: updated root node
        """
        visited = root_node.n > 0
        return replace(
            root_node,
            p=root_policy,
            # keep old value estimate if the node has already been visited
            q=jnp.where(visited, root_node.q, root_value),
            # keep old visit count if the node has already been visited
            n=jnp.where(visited, root_node.n, 1),
            embedding=root_embedding,
        )

    def reset(self, state: MCTSTree) -> MCTSTree:
        """Resets the internal state of MCTS.

        Args:
            state: evaluator state

        Returns:
            MCTSTree: reset evaluator state
        """
        return state.reset()

    def step(self, state: MCTSTree, action: jax.Array) -> MCTSTree:
        """Update the internal state of MCTS after taking an action in the environment.

        Args:
            state: evaluator state
            action: action taken in the environment

        Returns:
            MCTSTree: updated evaluator state
        """

        if self.persist_tree:
            # get subtree corresponding to action taken if persist_tree is True
            return state.get_subtree(action)
        # just reset to an empty tree if persist_tree is False
        return state.reset()

    def next_state(
        self,
        state: MCTSTree,
        action: jax.Array,
        reset: ArrayLike,
        active: ArrayLike = True,
    ) -> MCTSTree:
        """`step` or `reset`, in a single pass over the tree (see `Tree.get_subtree`).

        Args: see `Evaluator.next_state`.

        Returns:
            MCTSTree: the tree for the next move
        """
        return state.get_subtree(
            action, reset=jnp.logical_or(reset, not self.persist_tree), active=active
        )

    def init(self, template_embedding: Any, *args, **kwargs) -> MCTSTree:  # pylint: disable=arguments-differ
        """Initializes the internal state of the MCTS evaluator.

        Args:
            template_embedding: template environment state embedding
                - not stored, just used to initialize data structures to the correct shape

        Returns:
            MCTSTree: initialized MCTSTree
        """
        return init_mcts_tree(
            self.max_nodes,
            self.branching_factor,
            self.new_node(
                policy=jnp.zeros((self.branching_factor,)),
                value=0.0,
                embedding=template_embedding,
                terminated=False,
            ),
        )
