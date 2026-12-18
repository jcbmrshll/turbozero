from dataclasses import dataclass

import jax
import jax.numpy as jnp
from jax.typing import ArrayLike

from core.evaluators.mcts.state import MCTSNode, MCTSTree


def normalize_q_values(
    q_values: jax.Array,
    child_n_values: jax.Array,
    parent_q_value: ArrayLike,
    epsilon: ArrayLike,
) -> jax.Array:
    """Normalize Q-values to be in the range [0, 1].

    Args:
        q_values: Q-values to normalize
        child_n_values: visit counts of child nodes
        parent_q_value: Q-value of the parent node
        epsilon: small value to avoid division by zero

    Returns:
        jax.Array: normalized Q-values
    """
    # unvisited children take the parent's value so they don't affect the range
    safe_q_values = jnp.where(child_n_values > 0, q_values, parent_q_value)
    min_value = jnp.minimum(parent_q_value, jnp.min(safe_q_values, axis=-1))
    max_value = jnp.maximum(parent_q_value, jnp.max(safe_q_values, axis=-1))
    completed_by_min = jnp.where(child_n_values > 0, q_values, min_value)
    normalized = (completed_by_min - min_value) / (
        jnp.maximum(max_value - min_value, epsilon)
    )
    return normalized


def tie_noise(key: jax.Array, shape: tuple[int, ...]) -> jax.Array:
    """Uniform floats in [0, 1), 24 bits each, for breaking ties: a hash (murmur3's finalizer) of
    the key's bits and each entry's index along the last axis.

    Not `jax.random.uniform`: XLA compiles threefry's draw into a GPU kernel of its own, where these
    few integer ops fuse into the reduce that uses them (`random_argmax`, at every step of every
    traversal). Different keys give unrelated noise, which is all a tie-break needs.

    Args:
        key: rng
        shape: the noise's shape

    Returns:
        jax.Array: the noise, float32
    """
    if jnp.issubdtype(key.dtype, jax.dtypes.prng_key):
        key = jax.random.key_data(key)
    bits = key.astype(jnp.uint32)
    index = jax.lax.broadcasted_iota(jnp.uint32, shape, len(shape) - 1)
    x = bits[0] ^ (index * jnp.uint32(0x9E3779B1)) ^ (bits[1] * jnp.uint32(0x85EBCA77))
    x = (x ^ (x >> 16)) * jnp.uint32(0x85EBCA6B)
    x = (x ^ (x >> 13)) * jnp.uint32(0xC2B2AE35)
    x = x ^ (x >> 16)
    return (x >> 8).astype(jnp.float32) / (1 << 24)


def random_argmax(key: jax.Array, scores: jax.Array) -> jax.Array:
    """Index of the highest score, exact ties broken at random rather than to the lowest index
    (as mctx does, though its tiny noise is only a few float32 ulps at scores near 1).

    Of the highest scores, the one with the highest `tie_noise`, in a single reduce over
    (score, noise, index) taken in that order: on a GPU one kernel, where a max and then an argmax
    among the tied are two.

    Args:
        key: rng
        scores: scores to maximize over the last axis

    Returns:
        jax.Array: index of a highest score
    """
    noise = tie_noise(key, scores.shape)
    axis = scores.ndim - 1
    index = jax.lax.broadcasted_iota(jnp.int32, scores.shape, axis)

    def higher(a, b):
        (score_a, noise_a, index_a), (score_b, noise_b, index_b) = a, b
        # equal noise (never, in practice) goes to the lower index, as argmax's ties do
        take_a = (score_a > score_b) | (
            (score_a == score_b)
            & ((noise_a > noise_b) | ((noise_a == noise_b) & (index_a < index_b)))
        )
        return (
            jnp.where(take_a, score_a, score_b),
            jnp.where(take_a, noise_a, noise_b),
            jnp.where(take_a, index_a, index_b),
        )

    lowest = (
        jnp.array(-jnp.inf, scores.dtype),
        jnp.array(-jnp.inf, noise.dtype),
        jnp.array(jnp.iinfo(jnp.int32).max, jnp.int32),
    )
    return jax.lax.reduce((scores, noise, index), lowest, higher, (axis,))[2]


def bounded_q_values(
    q_values: jax.Array,
    child_n_values: jax.Array,
    parent_q_value: ArrayLike,
    epsilon: ArrayLike,
) -> jax.Array:
    """Map Q-values from the fixed range [-1, 1] to [0, 1], unvisited children's included: they
    hold `PUCTSelector`'s first-play urgency (see `FPU`).

    AlphaZero's and MuZero's board-game normalization (MuZero's `KnownBounds(-1, 1)`):
    unlike `normalize_q_values`, how far apart the children's values are matters, so
    the search explores more where they're close or the position is lost.

    Args:
        q_values: Q-values to normalize, in [-1, 1]
        child_n_values: unused, for the `q_transform` signature
        parent_q_value: unused, for the `q_transform` signature
        epsilon: unused, for the `q_transform` signature

    Returns:
        jax.Array: normalized Q-values
    """
    del child_n_values, parent_q_value, epsilon
    return (q_values + 1) / 2


@dataclass(frozen=True)
class FPU:
    """First-play urgency: the Q, on [-1, 1] from the side of the player choosing, that PUCT
    gives a child it hasn't visited yet.

    - Absolute (`relative` False): `value` itself. -1, a loss, is the published AlphaZero and
      MuZero pseudocode's (an unvisited child's value is 0 on their [0, 1] scale): the search
      widens where the position is bad and narrows where it's good, since there the visited
      children's values are far above an unvisited one's. 0, a draw.
    - Relative (`relative` True): the parent's Q less `value * sqrt(visited prior)`, where
      visited prior is the prior's mass on the children visited so far: Leela Zero's, Leela
      Chess Zero's and KataGo's (their defaults are a few tenths on this scale). Before
      any child is visited it's the parent's Q; the more of the prior the search has tried,
      the further below. A negative `value` puts it above.

    `value` is on the Q scale, [-1, 1]: a reduction of 0.2 is 0.1 of a win probability.

    `str` gives the form `parse` takes: "-1", "0", "parent", "parent-0.2", "parent+0.1".

    Attributes:
        value: the Q, or with `relative` how far below the parent's
        relative: whether `value` is a reduction from the parent's Q
    """

    value: float = -1.0
    relative: bool = False

    @classmethod
    def parse(cls, text: str) -> "FPU":
        """An FPU from its `str`: a number, absolute; "parent", or "parent" then a signed
        number, relative (e.g. "parent-0.2" for a reduction of 0.2)."""
        text = text.strip()
        if not text.startswith("parent"):
            return cls(float(text), relative=False)
        rest = text[len("parent") :]
        if not rest:
            return cls(0.0, relative=True)
        if rest[0] not in "+-":
            raise ValueError(f"FPU {text!r}: parent, parent-R or parent+R")
        # "parent-0.2" is the parent's Q less 0.2: a reduction of 0.2
        return cls(-float(rest), relative=True)

    def __str__(self) -> str:
        if not self.relative:
            return f"{self.value:g}"
        if self.value == 0:
            return "parent"
        return f"parent{-self.value:+g}"

    def q(self, parent_q: ArrayLike, visited_prior: ArrayLike) -> jax.Array:
        """The Q of an unvisited child.

        Args:
            parent_q: the parent's Q, from the side of the player choosing
            visited_prior: the prior's mass on the parent's visited children

        Returns:
            jax.Array: the Q, ()
        """
        if not self.relative:
            return jnp.asarray(self.value, dtype=jnp.float32)
        return jnp.asarray(parent_q) - self.value * jnp.sqrt(visited_prior)


# a loss, PUCTSelector's default
LOSS_FPU = FPU(-1.0)


def forced_playouts(prior: jax.Array, total_visits: ArrayLike, k: float) -> jax.Array:
    """KataGo's minimum root visits for each already-visited child (Wu 2019,
    https://arxiv.org/abs/1902.10565, section 3.2): `floor(sqrt(k * P(c) * sum N))`, where `P` is
    the root's (noised) prior and `total_visits` is the sum of its children's visits.

    Args:
        prior: (F) the root's prior over actions
        total_visits: () sum of the root's children's visit counts
        k: scaling coefficient (KataGo uses 2.0)

    Returns:
        jax.Array: (F) integer-valued float32 minimum visits per action
    """
    return jnp.floor(jnp.sqrt(k * prior * total_visits))


class MCTSActionSelector:
    """Base class for action selection in MCTS.

    Is callable, selects an action given a search tree state.
    """

    def __init__(self, epsilon: float = 1e-8):
        """Initializes an MCTSActionSelector.

        Args:
            epsilon: small value to avoid division by zero
        """
        self.epsilon = epsilon

    def __call__(
        self, key: jax.Array, tree: MCTSTree, index: ArrayLike, discount: float
    ) -> jax.Array:
        """Selects an action given a search tree state. Implemented by subclasses."""
        raise NotImplementedError()

    def get_config(self) -> dict:
        """Returns the configuration of the action selector. Used for logging."""
        return {"epsilon": self.epsilon}


class PUCTSelector(MCTSActionSelector):
    """PUCT (Polynomial Upper Confidence Trees) action selector, as in AlphaZero.

    Picks the legal action maximizing `Q + c * P * sqrt(N) / (1 + n)`, with
    `c = c_init + log((N + c_base + 1) / c_base)`: AlphaZero's (and MuZero's) rule. By default Q is
    on the fixed range [-1, 1] (`bounded_q_values`), as in AlphaZero and MuZero's board games; use
    `normalize_q_values` (mctx's default, MuZero's Atari setting) for values without known bounds.
    An unvisited child's Q is the first-play urgency, `fpu` (`root_fpu` at the root); with
    `normalize_q_values` unvisited children take the bottom of the range instead, as in mctx.

    The legal actions are those with a positive prior (`MCTSNode.p`): the rest are never chosen,
    whatever their Q, so an FPU above a legal child's value can't send the search off the board.
    """

    def __init__(
        self,
        c_init: float = 1.25,
        c_base: float = 19652,
        epsilon: float = 1e-8,
        q_transform=bounded_q_values,
        fpu: FPU = LOSS_FPU,
        root_fpu: FPU | None = None,
        forced_playouts_k: float = 0.0,
        margin_tau: float | None = None,
    ):
        """Initializes a PUCTSelector.

        Args:
            c_init: exploration constant (larger values encourage exploration)
            c_base: visit count over which the exploration constant grows (by log(2) at N = c_base)
            epsilon: small value to avoid division by zero
            q_transform: function mapping q-values to [0, 1] before selection (ignored when
                `margin_tau` is set)
            fpu: first-play urgency, an unvisited child's Q (default -1, a loss)
            root_fpu: (optional) the root's, if not `fpu`: e.g. KataGo's and Leela Zero's
                self-play take no reduction at the root, whose noise already spreads the search
            forced_playouts_k: (optional) KataGo forced-playouts coefficient at the root of full
                searches (default 0, disabled; KataGo uses 2.0). Any already-visited root child
                with fewer than `floor(sqrt(k * P(c) * sum N))` visits is selected ahead of
                non-forced children, regardless of Q, so exploratory moves get enough depth to
                prove themselves; pair with `PrunedVisitCounts` so failed tests are stripped from
                the policy target. Inactive on fast PCR searches (`tree.fast`).
            margin_tau: (optional) parent-centered logistic scaling temperature (in score units,
                e.g. 8.0 discs, matching donnager's `ValueMode::SynchroMargin`) when the tree
                backs up expected scores/margins instead of values on [-1, 1]. Visited children
                take `sigmoid(2 * (child_q - parent_q) / margin_tau) == (tanh((child_q -
                parent_q) / margin_tau) + 1) / 2` in (0, 1), and unvisited children apply FPU on
                the centered [-1, 1] scale (where the parent sits at 0) before mapping to [0, 1].
        """
        if forced_playouts_k < 0:
            raise ValueError(
                f"forced_playouts_k must be non-negative, got {forced_playouts_k}"
            )
        if margin_tau is not None and margin_tau <= 0:
            raise ValueError(f"margin_tau must be positive, got {margin_tau}")
        super().__init__(epsilon=epsilon)
        self.c_init = c_init
        self.c_base = c_base
        self.q_transform = q_transform
        self.fpu = fpu
        self.root_fpu = fpu if root_fpu is None else root_fpu
        self.forced_playouts_k = float(forced_playouts_k)
        self.margin_tau = None if margin_tau is None else float(margin_tau)

    def get_config(self) -> dict:
        """Returns the configuration of the PUCT action selector. Used for logging."""
        return {
            "c_init": self.c_init,
            "c_base": self.c_base,
            "q_transform": self.q_transform.__name__,
            "fpu": str(self.fpu),
            "root_fpu": str(self.root_fpu),
            "forced_playouts_k": self.forced_playouts_k,
            "margin_tau": self.margin_tau,
            **super().get_config(),
        }

    def unvisited_q(
        self,
        node: MCTSNode,
        is_root: ArrayLike,
        visited: jax.Array,
        parent_q: ArrayLike | None = None,
    ) -> jax.Array:
        """The Q an unvisited child of `node` takes (see `FPU`): `root_fpu`'s at the root.

        Args:
            node: the node choosing
            is_root: whether it's the root
            visited: (F) which of its children are visited
            parent_q: (optional) override for the parent's Q used by relative FPU (defaults to
                `node.q`; margin mode passes `0.0` so relative FPU is applied on the centered
                [-1, 1] scale)

        Returns:
            jax.Array: the Q, ()
        """
        visited_prior = jnp.sum(jnp.where(visited, node.p, 0.0))
        base_q = node.q if parent_q is None else parent_q
        q = self.fpu.q(base_q, visited_prior)
        if self.root_fpu != self.fpu:
            q = jnp.where(is_root, self.root_fpu.q(base_q, visited_prior), q)
        return q

    def child_q(
        self,
        node: MCTSNode,
        q_values: jax.Array,
        n_values: jax.Array,
        is_root: ArrayLike,
    ) -> jax.Array:
        """Children's Q-values on [0, 1] as PUCT scores them, unvisited children taking FPU.

        Shared by `__call__` and `PrunedVisitCounts` so pruning evaluates the exact PUCT rule
        selection used.
        """
        visited = n_values > 0
        if self.margin_tau is not None:
            visited_q = jax.nn.sigmoid(2.0 * (q_values - node.q) / self.margin_tau)
            unvisited_unit = jnp.clip(
                self.unvisited_q(node, is_root, visited, parent_q=0.0), -1.0, 1.0
            )
            return jnp.where(visited, visited_q, (unvisited_unit + 1.0) / 2.0)
        q = jnp.where(visited, q_values, self.unvisited_q(node, is_root, visited))
        return self.q_transform(q, n_values, node.q, self.epsilon)

    def __call__(
        self, key: jax.Array, tree: MCTSTree, index: ArrayLike, discount: float
    ) -> jax.Array:
        """Selects an action given a search tree state.

        Args:
            key: rng, to break ties
            tree: search tree
            index: index of the node in the search tree to select an action to take from
            discount: discount factor

        Returns:
            jax.Array: id of action to take
        """
        node = tree.data_at(index)
        # the children's values, from this node's side
        q_values = tree.get_child_data("q", index) * discount
        n_values = tree.get_child_data("n", index)
        visited = n_values > 0
        is_root = index == tree.ROOT_INDEX
        # unvisited children take FPU, and Q-values map to [0, 1]
        q_values = self.child_q(node, q_values, n_values, is_root)
        # calculate U-values
        c = self.c_init + jnp.log((node.n + self.c_base + 1) / self.c_base)
        u_values = c * node.p * jnp.sqrt(node.n) / (n_values + 1)
        # PUCT = Q-value + U-value, over the legal actions only: a legal action's prior is
        # positive, however low its logit (see `MCTS.prior`)
        puct_values = jnp.where(node.p > 0, q_values + u_values, -jnp.inf)
        if self.forced_playouts_k > 0:
            total_visits = n_values.sum(axis=-1)
            n_forced = forced_playouts(node.p, total_visits, self.forced_playouts_k)
            force = is_root & (~tree.fast) & visited & (n_values < n_forced)
            puct_values = jnp.where(force, puct_values + 1e6, puct_values)
        # select action with highest PUCT value, ties broken at random
        return random_argmax(key, puct_values)
