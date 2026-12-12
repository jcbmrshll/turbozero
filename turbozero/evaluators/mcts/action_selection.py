from dataclasses import dataclass

import jax
import jax.numpy as jnp
from jax.typing import ArrayLike

from turbozero.evaluators.mcts.state import MCTSNode, MCTSTree


def random_argmax(key: jax.Array, scores: jax.Array) -> jax.Array:
    """Returns the index of the highest score over the last axis, breaking
    exact ties at random rather than to the lowest index.

    Of the highest scores, takes the one with the highest noise, a hash
    (murmur3's finalizer) of the key and each index, in a single reduce over
    (score, noise, index). On GPU that is one kernel: `jax.random.uniform`
    would compile into a kernel of its own, and a max, then an argmax among the
    tied, into two more. Different keys give unrelated noise, all a tie-break
    needs.
    """
    bits = jax.random.key_data(key).astype(jnp.uint32)
    axis = scores.ndim - 1
    index = jax.lax.broadcasted_iota(jnp.uint32, scores.shape, axis)
    x = bits[0] ^ (index * jnp.uint32(0x9E3779B1)) ^ (bits[1] * jnp.uint32(0x85EBCA77))
    x = (x ^ (x >> 16)) * jnp.uint32(0x85EBCA6B)
    x = (x ^ (x >> 13)) * jnp.uint32(0xC2B2AE35)
    x = x ^ (x >> 16)
    noise = (x >> 8).astype(jnp.float32) / (1 << 24)

    def higher(a, b):
        (score_a, noise_a, index_a), (score_b, noise_b, index_b) = a, b
        # equal noise (never, in practice) goes to the lower index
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
    operands = (scores, noise, index.astype(jnp.int32))
    return jax.lax.reduce(operands, lowest, higher, (axis,))[2]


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


class MCTSActionSelector:
    """Picks the action to traverse from a node of the search tree."""

    def __call__(
        self, key: jax.Array, tree: MCTSTree, index: ArrayLike, discount: float
    ) -> jax.Array:
        """Chooses the action to traverse from node `index`, breaking ties with
        `key`. `discount` turns the children's values, each for the player to
        move at that child, into values for the player to move at `index`.
        """
        raise NotImplementedError()

    def get_config(self) -> dict:
        """The selector's settings, as checkpoints record them."""
        return {}


class PUCTSelector(MCTSActionSelector):
    """AlphaZero's (and MuZero's) PUCT rule: the legal action maximizing
    `Q + c * P * sqrt(N) / (1 + n)`, with `c = c_init + log((N + c_base + 1) /
    c_base)` and Q mapped from [-1, 1] to [0, 1], as in AlphaZero's and MuZero's
    pseudocode for board games. `c_base` is the visit count at which `c` has
    grown by log(2). An unvisited child's Q is the first-play urgency, `fpu`
    (`root_fpu` at the root).

    The legal actions are those with a positive prior (`MCTSNode.p`): the rest are never chosen,
    whatever their Q, so an FPU above a legal child's value can't send the search off the board.
    """

    def __init__(
        self,
        c_init: float = 1.25,
        c_base: float = 19652,
        fpu: FPU = LOSS_FPU,
        root_fpu: FPU | None = None,
    ):
        """
        Args:
            fpu: first-play urgency, an unvisited child's Q (default -1, a loss)
            root_fpu: (optional) the root's, if not `fpu`: e.g. KataGo's and Leela Zero's
                self-play take no reduction at the root, whose noise already spreads the search
        """
        self.c_init = c_init
        self.c_base = c_base
        self.fpu = fpu
        self.root_fpu = fpu if root_fpu is None else root_fpu

    def get_config(self) -> dict:
        return {
            "c_init": self.c_init,
            "c_base": self.c_base,
            "fpu": str(self.fpu),
            "root_fpu": str(self.root_fpu),
        }

    def unvisited_q(
        self, node: MCTSNode, is_root: ArrayLike, visited: jax.Array
    ) -> jax.Array:
        """The Q an unvisited child of `node` takes (see `FPU`): `root_fpu`'s at the root.

        Args:
            node: the node choosing
            is_root: whether it's the root
            visited: (F) which of its children are visited

        Returns:
            jax.Array: the Q, ()
        """
        visited_prior = jnp.sum(jnp.where(visited, node.p, 0.0))
        q = self.fpu.q(node.q, visited_prior)
        if self.root_fpu != self.fpu:
            q = jnp.where(is_root, self.root_fpu.q(node.q, visited_prior), q)
        return q

    def __call__(
        self, key: jax.Array, tree: MCTSTree, index: ArrayLike, discount: float
    ) -> jax.Array:
        node = tree.data_at(index)
        # the children's values are for the player to move at each of them
        q_values = tree.get_child_data("q", index) * discount
        n_values = tree.get_child_data("n", index)
        visited = n_values > 0
        # unvisited children take the first-play urgency
        q_values = jnp.where(
            visited, q_values, self.unvisited_q(node, index == tree.ROOT_INDEX, visited)
        )
        q_values = (q_values + 1) / 2
        c = self.c_init + jnp.log((node.n + self.c_base + 1) / self.c_base)
        u_values = c * node.p * jnp.sqrt(node.n) / (n_values + 1)
        # PUCT = Q-value + U-value, over the legal actions only: a legal action's prior is
        # positive, however low its logit (see `MCTS.legal_prior`)
        puct_values = jnp.where(node.p > 0, q_values + u_values, -jnp.inf)
        return random_argmax(key, puct_values)
