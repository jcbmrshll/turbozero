import jax
import jax.numpy as jnp
from jax.typing import ArrayLike

from turbozero.evaluators.mcts.state import MCTSTree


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
    """AlphaZero's (and MuZero's) PUCT rule: the action maximizing
    `Q + c * P * sqrt(N) / (1 + n)`, with `c = c_init + log((N + c_base + 1) /
    c_base)` and Q mapped from [-1, 1] to [0, 1], unvisited children at 0, a
    loss, as in AlphaZero's and MuZero's pseudocode for board games. `c_base` is
    the visit count at which `c` has grown by log(2).
    """

    def __init__(self, c_init: float = 1.25, c_base: float = 19652):
        self.c_init = c_init
        self.c_base = c_base

    def get_config(self) -> dict:
        return {"c_init": self.c_init, "c_base": self.c_base}

    def __call__(
        self, key: jax.Array, tree: MCTSTree, index: ArrayLike, discount: float
    ) -> jax.Array:
        node = tree.data_at(index)
        # the children's values are for the player to move at each of them
        q_values = tree.get_child_data("q", index) * discount
        n_values = tree.get_child_data("n", index)
        q_values = jnp.where(n_values > 0, (q_values + 1) / 2, 0.0)
        c = self.c_init + jnp.log((node.n + self.c_base + 1) / self.c_base)
        u_values = c * node.p * jnp.sqrt(node.n) / (n_values + 1)
        return random_argmax(key, q_values + u_values)
