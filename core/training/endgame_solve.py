"""Exact endgame labels for self-play (see `Trainer`'s `endgame_solve`): once a game reaches a
position an exact solver can solve (e.g. Othello's with 20 or fewer empty squares), the positions
before it get a solved result as their value target, instead of the result their players went on
to get. The game then plays on to a stop depth drawn for it, and the positions it stores from
there are labelled by solves too: each with its own result, or all with the result at the stop.
Self-play skips the searches for whatever of the game is left past its stop, and the labels lose
the noise of its endgame mistakes.

The solver runs on the host, a batch at a time, while the device trains and plays: the solves
waiting at the end of an epoch's self-play are solved through its training and the next epoch's
self-play, and their positions are labelled after it (see `Trainer._train_loop`). Until then, the
positions are in the replay buffer, unpopulated so that training doesn't sample them, and the
positions to solve are kept in an environment's `PendingSolves`.
"""

import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

PAST_LABELS = ("exact", "outcome")


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class PendingSolves:
    """One environment's solves waiting for their results (see `EndgameSolve`), in a ring of
    slots: the `added`-th solve is in slot `added % slots`. A solve is a position to solve and the
    replay buffer entries its result labels.

    Attributes:
        positions: the positions to solve, environment states with a leading slot dimension
        whole: (slots,) whether each solve is a game's solve point's (it labels the positions
            before the game reached `solve_depth`, and the game counts as an episode with its
            result)
        added: solves added so far
        labelled: solves labelled so far: those from `labelled` to `added` are waiting
        entry_solve: (replay buffer capacity,) for each buffer entry, the number of the solve
            (counting from 0, as `added` does) whose result it waits for; -1 for none
        stops: whether the game in progress stops for solves: not once its solve point found
            every slot full
        past: whether the game in progress has reached its solve point
        stop_depth: the game in progress' stop depth, once it is past its solve point
        missed: solves that found every slot full (see `EndgameSolve.slots`)
    """

    positions: Any
    whole: jax.Array
    added: jax.Array
    labelled: jax.Array
    entry_solve: jax.Array
    stops: jax.Array
    past: jax.Array
    stop_depth: jax.Array
    missed: jax.Array


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class Move:
    """What `EndgameSolve.move` decided for a move about to be played (an environment's).

    Attributes:
        first: the game reaches its solve point: the positions it stored before this one get
            the solve point's result (the game's solve, see `PendingSolves.whole`)
        split: that solve is a solve of its own, set aside before this position is stored, which
            the solve point's result doesn't label; otherwise it is `solve`'s
        defer: the solve point is the position after this move, not this one (see
            `EndgameSolve.balance_parity`)
        solve: this position is solved once it is stored, its result labelling the game's stored
            positions not yet set aside for a solve (this one, if it's stored, included)
        end: the game ends before the move
        drop: the game's positions not yet set aside are discarded, unlabelled (a solve past the
            solve point found every slot full)
        unsolved: the game's solve point found every slot full: it plays to its end unsolved
        missed: solves that found every slot full
        stop_depth: the game's stop depth (drawn as it reaches its solve point)
    """

    first: jax.Array
    split: jax.Array
    defer: jax.Array
    solve: jax.Array
    end: jax.Array
    drop: jax.Array
    unsolved: jax.Array
    missed: jax.Array
    stop_depth: jax.Array


@dataclass(frozen=True)
class Solved:
    """Solves done on the host (see `EndgameSolve.solve`).

    Attributes:
        results: the targets the solves give (see `EndgameSolve.solve_fn`), each (environments,
            slots, players) by the slots the solves are in (zeros in the others)
        counts: (environments,) how many solves each environment had waiting: its oldest, those
            `EndgameSolve.label` labels with these results
        solves: the same targets, each (solves, players), a solve at a time
        whole: (solves,) whether each is a game's, at its solve point
        seconds: the solve's wall time
    """

    results: dict[str, np.ndarray]
    counts: np.ndarray
    solves: dict[str, np.ndarray]
    whole: np.ndarray
    seconds: float = 0.0

    def __len__(self) -> int:
        """The number of solves."""
        return len(self.whole)


@dataclass(frozen=True)
class EndgameSolve:
    """Exact endgame labels for self-play's games (see the module's docstring).

    A game's depth (`depth_fn`, e.g. Othello's empty squares) falls as it goes on. Its solve point
    is its first position at `solve_depth` or less (or the position after it, see
    `balance_parity`): solved, its result labels every position the game stored before it reached
    `solve_depth`. The positions from there on are past the solve point. The game then plays on
    until its first position past the solve point at its stop depth or less, drawn for it as it
    reaches the solve point (see `stop_depths`), and ends there, before its move: that position is
    searched and stored like any other. The positions past the solve point are labelled as
    `past_labels` says.

    The environment starts a new game as one ends, so self-play's compute per epoch stays the same
    and goes into more games. Games count as episodes, and in `episode_metrics_fn`'s metrics,
    when their solve point is labelled, with its result.

    Attributes:
        depth_fn: (environment state) -> its depth, an integer that falls as the game goes on,
            0 at its end at the latest; compatible with `jax.jit`
        solve_depth: the depth of solve points
        solve_fn: on the host, a batch of positions, environment states as a pytree of numpy
            arrays with a leading batch dimension -> the targets their solves give, by the replay
            buffer's field (see `BaseExperience`), each (batch, players): "reward", each one's
            exact result for each player, as the environment's rewards for the game's end would
            be; and optionally "score", the final scores of the game played on perfectly (see
            `Trainer`'s `score_targets`; without them a solved position's scores are unknown)
        slots: solves each environment can hold while they wait for their results. Results come
            once an epoch, for the solves added before its self-play, so this needs two epochs'
            worth. A game whose solve point finds every slot full is played to the end instead,
            unsolved; one past it ends there, its unsolved positions dropped (both counted in
            `solve_missed`, see `Trainer.collection_metrics`)
        stop_depths: (high, low): a game's stop depth is drawn uniformly from low + 1 to high (high
            when they're equal), so the share of games still playing at a depth falls linearly
            from all at high to none at low. Equal stops every game at that depth: 0 plays every
            game to its end, `solve_depth` or more stops it at its solve point. With high - low
            even, as many games stop at even depths as at odd ones
        balance_parity: with probability 0.5, a game's solve point is the position after the one
            that reaches `solve_depth` (so in Othello, solve points fall as often on Black's turn
            as on White's, and the positions before them are as often an odd number of moves from
            the solved one as an even number, rather than always one parity). Positions past the
            solve point, from the one that reached `solve_depth` on, are labelled as `past_labels`
            says either way
        past_labels: how the positions past the solve point are labelled. `exact`: each stored
            one is solved, and labelled with its own result. `outcome`: with the game's outcome,
            the result of its stop position's solve, or the game's result if it ends before its
            stop; two solves a game at most. Unlike `exact`'s, these labels are like those of the
            positions before the solve point: results after the game's own moves, mistakes
            included, rather than the minimax values of positions often reached by a mistake
    """

    depth_fn: Callable[[Any], jax.Array]
    solve_depth: int
    solve_fn: Callable[[Any], dict[str, np.ndarray]]
    slots: int
    stop_depths: tuple[int, int] = (0, 0)
    balance_parity: bool = False
    past_labels: str = "exact"

    def __post_init__(self):
        if self.slots < 1:
            raise ValueError(f"slots must be positive, got {self.slots}")
        high, low = self.stop_depths
        if not 0 <= low <= high:
            raise ValueError(
                f"stop_depths must be (high, low) with 0 <= low <= high, got {self.stop_depths}"
            )
        if self.past_labels not in PAST_LABELS:
            raise ValueError(
                f"past_labels must be one of {PAST_LABELS}, got {self.past_labels!r}"
            )

    def get_config(self) -> dict:
        return {
            "slots": self.slots,
            "solve_depth": self.solve_depth,
            "stop_depths": list(self.stop_depths),
            "balance_parity": self.balance_parity,
            "past_labels": self.past_labels,
        }

    def init(self, env_state: Any, capacity: int) -> PendingSolves:
        """An environment's `PendingSolves`, with nothing waiting.

        Args:
            env_state: an environment state (one environment's), for the positions' shapes
            capacity: the replay buffer's capacity, entries per environment
        """
        return PendingSolves(
            positions=jax.tree.map(
                lambda x: jnp.zeros((self.slots, *jnp.shape(x)), jnp.asarray(x).dtype),
                env_state,
            ),
            whole=jnp.zeros((self.slots,), dtype=jnp.bool_),
            added=jnp.array(0, dtype=jnp.int32),
            labelled=jnp.array(0, dtype=jnp.int32),
            entry_solve=jnp.full((capacity,), -1, dtype=jnp.int32),
            stops=jnp.array(True),
            past=jnp.array(False),
            stop_depth=jnp.array(0, dtype=jnp.int32),
            missed=jnp.array(0, dtype=jnp.int32),
        )

    def draw_stop_depth(self, key: jax.Array) -> jax.Array:
        """A game's stop depth (see `stop_depths`)."""
        high, low = self.stop_depths
        return high - jax.random.randint(key, (), 0, max(high - low, 1))

    def move(
        self,
        key: jax.Array,
        pending: PendingSolves,
        env_state: Any,
        moving: jax.Array,
        stored: jax.Array,
    ) -> Move:
        """Decides what a move about to be played does (an environment's).

        Args:
            key: rng, for the stop depth and `balance_parity`'s deferral of a game reaching its
                solve point
            pending: the environment's pending solves
            env_state: the position the move is played from
            moving: whether a move is played (if not, nothing happens)
            stored: whether its position is stored in the replay buffer
        """
        stop_key, defer_key = jax.random.split(key)
        depth = self.depth_fn(env_state)
        reach = moving & pending.stops & ~pending.past & (depth <= self.solve_depth)
        past = moving & pending.past
        stop_depth = jnp.where(
            pending.past, pending.stop_depth, self.draw_stop_depth(stop_key)
        )
        defer = (
            reach & jax.random.bernoulli(defer_key, 0.5)
            if self.balance_parity
            else jnp.array(False)
        )
        # the game stops at its first position at its stop depth from its solve point on
        stop = (past | (reach & ~defer)) & (depth <= stop_depth)
        if self.past_labels == "exact":
            own = (reach | past) & stored
        else:
            own = stop
        # the solve point's solve labels this position too only if it is this one's own
        split = defer | ~own
        room = self.slots - (pending.added - pending.labelled)
        first = reach & (room >= 1)
        unsolved = reach & ~first
        solve = own & ~unsolved & (room >= 1 + (first & split))
        late = own & ~unsolved & ~solve
        return Move(
            first=first,
            split=first & split,
            defer=first & defer,
            solve=solve,
            end=(stop & ~unsolved) | late,
            drop=late,
            unsolved=unsolved,
            missed=unsolved.astype(jnp.int32) + late,
            stop_depth=stop_depth,
        )

    def add_solve(
        self,
        pending: PendingSolves,
        position: Any,
        entries: jax.Array,
        solve: jax.Array,
        whole: jax.Array,
    ) -> PendingSolves:
        """Adds a solve of `position` labelling the buffer's `entries`, if `solve`."""
        slot = jnp.where(solve, pending.added % self.slots, self.slots)
        return replace(
            pending,
            positions=jax.tree.map(
                lambda p, x: p.at[slot].set(x, mode="drop"), pending.positions, position
            ),
            whole=pending.whole.at[slot].set(whole, mode="drop"),
            entry_solve=jnp.where(solve & entries, pending.added, pending.entry_solve),
            added=pending.added + solve,
        )

    def add(
        self,
        pending: PendingSolves,
        move: Move,
        solve_point: Any,
        before: jax.Array,
        env_state: Any,
        entries: jax.Array,
    ) -> PendingSolves:
        """Records `move`'s solves (an environment's): with `move.split`, the solve point's, of
        `solve_point` labelling the buffer's entries `before`; then with `move.solve`, that of
        the position `env_state` labelling the buffer's `entries`."""
        pending = self.add_solve(
            pending, solve_point, before, move.split, jnp.array(True)
        )
        pending = self.add_solve(
            pending, env_state, entries, move.solve, move.first & ~move.split
        )
        return replace(
            pending,
            stops=pending.stops & ~move.unsolved,
            past=pending.past | move.first,
            stop_depth=jnp.where(move.first, move.stop_depth, pending.stop_depth),
            missed=pending.missed + move.missed,
        )

    def next_game(self, pending: PendingSolves, ended: jax.Array) -> PendingSolves:
        """Starts the next game's state, if the game in progress `ended` (an environment's):
        it stops for solves, and hasn't reached its solve point."""
        return replace(pending, stops=pending.stops | ended, past=pending.past & ~ended)

    def waiting(
        self, pending: PendingSolves
    ) -> tuple[Any, np.ndarray, np.ndarray, np.ndarray]:
        """On the host: the positions waiting for their solves, across environments.

        Args:
            pending: every environment's pending solves (a leading environment dimension)

        Returns:
            Tuple[Any, np.ndarray, np.ndarray, np.ndarray]: the positions, a pytree of numpy
                arrays with a leading dimension of one per solve; each one's environment, slot,
                and whether it's a game's at its solve point
        """
        labelled = np.asarray(pending.labelled)
        counts = np.asarray(pending.added) - labelled
        env = np.repeat(np.arange(len(counts)), counts)
        # each environment's solves from its oldest
        first = np.cumsum(counts) - counts
        nth = np.arange(counts.sum()) - first[env]
        slot = (labelled[env] + nth) % self.slots
        positions = jax.tree.map(lambda x: np.asarray(x)[env, slot], pending.positions)
        return positions, env, slot, np.asarray(pending.whole)[env, slot]

    def solve(self, pending: PendingSolves) -> Solved:
        """On the host: solves every environment's waiting positions (see `waiting`)."""
        started = time.perf_counter()
        positions, env, slot, whole = self.waiting(pending)
        counts = np.asarray(pending.added) - np.asarray(pending.labelled)
        solves = (
            {
                name: np.asarray(x, np.float32)
                for name, x in self.solve_fn(positions).items()
            }
            if len(env)
            else {}
        )
        results = {}
        for name, x in solves.items():
            results[name] = np.zeros(
                (len(counts), self.slots, *x.shape[1:]), np.float32
            )
            results[name][env, slot] = x
        return Solved(
            results,
            counts.astype(np.int32),
            solves,
            whole,
            time.perf_counter() - started,
        )

    def label(
        self,
        pending: PendingSolves,
        targets: dict[str, jax.Array],
        populated: jax.Array,
        results: dict[str, jax.Array],
        count: jax.Array,
    ) -> tuple[PendingSolves, dict[str, jax.Array], jax.Array, jax.Array]:
        """Labels the oldest `count` waiting solves' entries with their `results` (an
        environment's).

        Args:
            pending: the environment's pending solves
            targets: its replay buffer's targets the solves give, each (capacity, players), by
                name (see `solve_fn`)
            populated: (capacity,) its replay buffer's populated mask
            results: the solves' targets, each (slots, players) by slot, by the same names
            count: how many of the oldest waiting solves to label

        Returns:
            Tuple[PendingSolves, dict, jax.Array, jax.Array]: the pending solves, the buffer's
                targets and populated mask with the solves' entries labelled and populated, and
                (slots,) the slots labelled that are games' solves at their solve points
        """
        nth = (jnp.arange(self.slots) - pending.labelled) % self.slots
        labelled_slots = nth < count
        # solve n waits in slot n % slots: each entry's result is a gather, not a (slots, capacity)
        # match, which takes gigabytes at PCR's slot counts
        solve = pending.entry_solve
        hit = (solve >= pending.labelled) & (solve < pending.labelled + count)
        slot = jnp.where(hit, solve, 0) % self.slots
        return (
            replace(
                pending,
                labelled=pending.labelled + count,
                entry_solve=jnp.where(hit, -1, pending.entry_solve),
            ),
            {
                name: jnp.where(
                    hit[:, None], results[name][slot].astype(stored.dtype), stored
                )
                for name, stored in targets.items()
            },
            populated | hit,
            labelled_slots & pending.whole,
        )
