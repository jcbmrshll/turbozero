"""A single game's MCTS for playing on CPU: the tree and Othello's rules in C++ (`cpu_search.cpp`,
compiled on first use), the network in ONNX Runtime (see `export_onnx.py`).

A search visits the tree a batch of traversals at a time, each steered away from those still in
flight by virtual loss, and evaluates their leaves together: a batch of 1 is the sequential search
of `core/evaluators/mcts`. Only for play: self-play and training use `core`'s batched search.

With `random_symmetry`, the network sees each leaf in a random one of the board's 8 symmetries, and
its policy is mapped back to the real squares: whatever it gets wrong about one orientation doesn't
repeat across the tree.
"""

import ctypes
import hashlib
import os
import subprocess
import tempfile
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from native_target import target_flags

SOURCE = Path(__file__).parent / "cpu_search.cpp"
# what it includes of its own
HEADERS = [Path(__file__).parent / "cpu_net.h"]
CACHE_DIR = Path(
    os.environ.get("TURBOZERO_CACHE", Path.home() / ".cache" / "turbozero" / "othello")
)
PASS = 64

VL_LOSS, VL_VISIT, VL_DRAW = 0, 1, 2
VIRTUAL_LOSS = {"loss": VL_LOSS, "visit": VL_VISIT, "draw": VL_DRAW}

# (batch, 2, 8, 8) observations -> (batch, 65) policy logits, (batch, 1) values
Eval = Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]]


def openvino_paths() -> tuple[Path, Path]:
    """OpenVINO's headers and its runtime library, from the installed Python package."""
    import openvino

    root = Path(openvino.__file__).parent
    # libopenvino.so.<version> on Linux, libopenvino.<version>.dylib on macOS
    (library,) = [
        *(root / "libs").glob("libopenvino.so.*"),
        *(root / "libs").glob("libopenvino.*.dylib"),
    ]
    return root / "include", library


def library_path() -> Path:
    """The compiled search, built for this machine's level (`native_target`), named after its source, its
    target and the OpenVINO it links."""
    include, openvino = openvino_paths()
    target = target_flags()
    source = (
        b"".join(p.read_bytes() for p in [SOURCE, *HEADERS])
        + str([openvino, target]).encode()
    )
    digest = hashlib.sha256(source).hexdigest()[:16]
    path = CACHE_DIR / "cpu-search" / f"cpu_search_{digest}.so"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        # named per process: several may be compiling at once
        partial = path.with_suffix(f".{os.getpid()}.tmp")
        subprocess.run(
            ["g++", "-std=c++17", "-O3", *target, "-fopenmp-simd", "-shared", "-fPIC"]
            + [str(SOURCE), "-o", str(partial), f"-I{include}", str(openvino)]
            + [f"-Wl,-rpath,{openvino.parent}", "-lpthread"],
            check=True,
        )
        partial.replace(path)
    return path


def load_library() -> ctypes.CDLL:
    lib = ctypes.CDLL(str(library_path()))
    Search = ctypes.c_void_p
    ints = np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS")
    u64 = ctypes.POINTER(ctypes.c_uint64)
    c_int = ctypes.POINTER(ctypes.c_int)
    floats = ctypes.POINTER(ctypes.c_float)
    signatures = {
        "search_new": (
            Search,
            [
                ctypes.c_int,
                ctypes.c_float,
                ctypes.c_float,
                ctypes.c_float,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_uint64,
            ],
        ),
        "search_free": (None, [Search]),
        "search_reset": (None, [Search]),
        "search_set_position": (None, [Search, ctypes.c_uint64, ctypes.c_uint64]),
        "search_begin": (None, [Search, ctypes.c_int]),
        "search_remaining": (ctypes.c_int, [Search]),
        "search_collect": (ctypes.c_int, [Search, ctypes.c_int, ctypes.c_void_p]),
        "search_apply": (None, [Search, ctypes.c_void_p, ctypes.c_void_p]),
        "search_num_legal": (ctypes.c_int, [Search]),
        "search_first_legal": (ctypes.c_int, [Search]),
        "search_best_action": (ctypes.c_int, [Search]),
        "search_expanded": (ctypes.c_int, [Search]),
        "search_visits": (None, [Search, ints]),
        "search_legal": (None, [Search, ints]),
        "search_priors": (
            None,
            [Search, np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS")],
        ),
        "search_root_q": (ctypes.c_float, [Search]),
        "search_play": (None, [Search, ctypes.c_int]),
        "search_halt": (None, [Search, ctypes.c_int]),
        "search_position": (None, [Search, u64, u64, c_int, c_int]),
        "search_reward": (ctypes.c_float, [Search]),
        "search_collisions": (ctypes.c_long, [Search]),
        "search_total_visits": (ctypes.c_long, [Search]),
        "search_num_nodes": (ctypes.c_long, [Search]),
        "search_num_edges": (ctypes.c_long, [Search]),
        "search_reserve": (
            ctypes.c_int,
            [Search, ctypes.c_long, ctypes.c_long, ctypes.c_long],
        ),
        "search_capacity": (None, [Search, ctypes.POINTER(ctypes.c_long)]),
        "search_subtree_nodes": (ctypes.c_long, [Search]),
        "search_audit": (None, [Search, ctypes.POINTER(ctypes.c_double)]),
        "search_clone": (Search, [Search, ctypes.c_int]),
        "search_reused": (ctypes.c_long, [Search]),
        "search_descended": (ctypes.c_long, [Search]),
        "search_descended_deeper": (ctypes.c_long, [Search]),
        "search_set_solved_from": (None, [Search, ctypes.c_int]),
        "search_set_fpu": (
            None,
            [Search, ctypes.c_float, ctypes.c_int, ctypes.c_float, ctypes.c_int],
        ),
        "search_symmetric_bits": (ctypes.c_uint64, [ctypes.c_uint64, ctypes.c_int]),
        "search_symmetric_action": (ctypes.c_int, [ctypes.c_int, ctypes.c_int]),
        "engine_new": (
            ctypes.c_void_p,
            [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_int],
        ),
        "engine_new_net": (
            ctypes.c_void_p,
            [ctypes.c_void_p, ctypes.c_int, ctypes.c_int],
        ),
        "engine_free": (None, [ctypes.c_void_p]),
        "net_supported": (ctypes.c_int, []),
        "net_new": (ctypes.c_void_p, [ctypes.c_int, ctypes.c_int, ctypes.c_int]),
        "net_free": (None, [ctypes.c_void_p]),
        "net_add_block": (None, [ctypes.c_void_p, ctypes.c_int]),
        "net_set_conv": (
            ctypes.c_int,
            [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_int]
            + [ctypes.c_int, ctypes.POINTER(ctypes.c_int8), floats, floats]
            + [floats, ctypes.c_int],
        ),
        "net_set_stem": (
            ctypes.c_int,
            [
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.POINTER(ctypes.c_int16),
                floats,
                floats,
            ],
        ),
        "net_set_parity_bias": (None, [ctypes.c_void_p, floats]),
        "net_set_draw_value": (None, [ctypes.c_void_p, ctypes.c_float]),
        "net_set_orbit_bias": (ctypes.c_int, [ctypes.c_void_p, ctypes.c_int, floats]),
        "net_set_norm": (
            ctypes.c_int,
            [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_int]
            + [floats, floats, ctypes.c_float],
        ),
        "net_set_linear": (
            ctypes.c_int,
            [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_int]
            + [floats, floats],
        ),
        "net_set_heads": (None, [ctypes.c_void_p, floats]),
        "net_set_x_absmax": (ctypes.c_int, [ctypes.c_void_p, ctypes.c_int, floats]),
        "net_set_scan_absmax": (ctypes.c_int, [ctypes.c_void_p, ctypes.c_int, floats]),
        "net_check": (ctypes.c_char_p, [ctypes.c_void_p]),
        "net_set_depthwise": (
            ctypes.c_int,
            [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int)]
            + [floats, floats],
        ),
        "net_set_scan": (
            ctypes.c_int,
            [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int]
            + [floats, floats, floats, floats],
        ),
        "net_forward": (
            None,
            [ctypes.c_void_p, ctypes.c_int, floats, floats, floats, ctypes.c_int],
        ),
        "engine_search": (
            ctypes.c_long,
            [ctypes.c_void_p, Search, ctypes.c_int, ctypes.c_double, ctypes.c_int],
        ),
        "engine_stats": (None, [ctypes.c_void_p, ctypes.POINTER(ctypes.c_double)]),
    }
    for name, (restype, argtypes) in signatures.items():
        fn = getattr(lib, name)
        fn.restype = restype
        fn.argtypes = argtypes
    return lib


LIB = load_library()


def parse_fpu(text: str) -> tuple[float, bool]:
    """A first-play urgency as core's `FPU.parse` reads it, as (value, relative): "-1", a loss;
    "0", a draw; "parent", the node's own value; "parent-0.2", that less 0.2 x sqrt(the prior on
    its visited moves)."""
    text = text.strip()
    if not text.startswith("parent"):
        return float(text), False
    rest = text[len("parent") :]
    if not rest:
        return 0.0, True
    if rest[0] not in "+-":
        raise ValueError(f"fpu {text!r}: parent, parent-R or parent+R")
    return -float(rest), True


@dataclass(frozen=True)
class SearchSettings:
    """How a player searches.

    Attributes:
        batch: traversals a batch
        virtual_loss: how a traversal in flight counts against its edges: "loss", a lost visit;
            "draw", a drawn one; "visit", a visit in the exploration term only (Leela Chess Zero's)
        weight: visits a traversal in flight counts as
        c_init: PUCT's exploration constant (see `core`'s `PUCTSelector`)
        prior_temperature: the softmax temperature of every node's prior, the network's logits
            divided by it: above 1 flattens the prior (see `core`'s `MCTS`)
        max_collisions: traversals of a batch allowed to find a leaf already in flight before it
            stops short; None for the batch's size
        random_symmetry: show the network each leaf in a random one of the board's 8 symmetries,
            drawn from the search's seed
        reuse: give a leaf whose position the game's searches have evaluated before, reached by
            another order of moves, that evaluation rather than the network's (Leela Chess Zero's
            cache of evaluations, here the tree itself): about 14-17% of leaves at 1000-4000
            visits, more near the end. Without `random_symmetry` the search is the same, only
            cheaper.
        fpu: first-play urgency, an unvisited move's value on [-1, 1] below the root (see
            `parse_fpu` and core's `FPU`): "-1", a loss, as core's default
        root_fpu: the root's, if not `fpu`'s
        descend: with a fixed number of visits a move: 1, once the move is decided (its visits
            more than any other's could reach with the visits left), spend the rest under it:
            the next search keeps them, where visits to moves that can't be played are lost.
            The move played is the same. 2, that, and on down the tree: under a decided move,
            at each of our moves a turn on (after the opponent's reply), take its decided move
            too, against the visits left now and every search's up to it, as long as each of
            ours on the way is decided; never in a position the player solves rather than
            searches (`solved_from`). This one changes the values PUCT sees between the opponent's
            replies, so not only where visits go. 0, neither. No effect on a clock. Off here,
            so the search is core's; evaluation players take 2 at fixed visits (`eval_players`).
    """

    batch: int = 1
    virtual_loss: str = "loss"
    weight: float = 1.0
    c_init: float = 1.25
    # game.PLAY_PRIOR_TEMPERATURE: this search only plays, it doesn't make training data
    prior_temperature: float = 2.0
    max_collisions: int | None = None
    random_symmetry: bool = False
    reuse: bool = True
    descend: int = 0
    fpu: str = "-1"
    root_fpu: str | None = None

    def __post_init__(self) -> None:
        parse_fpu(self.fpu)
        if self.root_fpu is not None:
            parse_fpu(self.root_fpu)
        if self.descend not in (0, 1, 2):
            raise ValueError(f"descend must be 0, 1 or 2, got {self.descend}")
        if self.prior_temperature <= 0:
            raise ValueError(
                f"prior_temperature must be positive, got {self.prior_temperature}"
            )


class Search:
    """A game's tree, from its start: the root follows the game (`play`), keeping what it searched.
    `seed` starts its draws of symmetries, the only randomness it has."""

    def __init__(self, settings: SearchSettings | None = None, seed: int = 0):
        settings = settings or SearchSettings()
        self.settings = settings
        collisions = settings.max_collisions
        self.handle = LIB.search_new(
            VIRTUAL_LOSS[settings.virtual_loss],
            settings.weight,
            settings.c_init,
            settings.prior_temperature,
            settings.batch if collisions is None else collisions,
            settings.random_symmetry,
            settings.reuse,
            settings.descend,
            seed,
        )
        fpu = parse_fpu(settings.fpu)
        root_fpu = fpu if settings.root_fpu is None else parse_fpu(settings.root_fpu)
        LIB.search_set_fpu(self.handle, *fpu, *root_fpu)
        LIB.search_reset(self.handle)

    def __del__(self) -> None:
        LIB.search_free(self.handle)

    def begin(self, visits: int) -> None:
        """Starts the search for a move, of `visits` visits of the tree."""
        LIB.search_begin(self.handle, visits)

    @property
    def remaining(self) -> int:
        return LIB.search_remaining(self.handle)

    def collect(self, out: np.ndarray) -> int:
        """Up to a batch of leaves to evaluate, their observations written to `out`, (at least
        batch, 2, 8, 8), float32. Returns how many; `apply` takes their evaluation, and must be
        called, even with none, before the next `collect`."""
        return LIB.search_collect(
            self.handle, self.settings.batch, out.ctypes.data_as(ctypes.c_void_p)
        )

    def apply(self, logits: np.ndarray, values: np.ndarray) -> None:
        """The leaves' (leaves, 65) policy logits and (leaves) values, float32."""
        LIB.search_apply(
            self.handle,
            logits.ctypes.data_as(ctypes.c_void_p),
            values.ctypes.data_as(ctypes.c_void_p),
        )

    def run(self, visits: int, evaluate: Eval) -> None:
        """A whole search: `visits` visits, evaluating their leaves with `evaluate`."""
        self.begin(visits)
        batch = np.empty((self.settings.batch, 2, 8, 8), np.float32)
        while self.remaining > 0:
            count = self.collect(batch)
            logits, values = evaluate(batch[:count])
            self.apply(logits, values)

    def best_action(self) -> int:
        """The most visited action; the first legal one if the root isn't expanded."""
        return LIB.search_best_action(self.handle)

    def expanded(self) -> bool:
        """Whether the root has its edges (or is the game's end, with none)."""
        return bool(LIB.search_expanded(self.handle))

    def num_legal(self) -> int:
        return LIB.search_num_legal(self.handle)

    def first_legal(self) -> int:
        return LIB.search_first_legal(self.handle)

    def visits(self) -> np.ndarray:
        """(65) the visits of each of the root's actions."""
        out = np.zeros(65, np.int32)
        LIB.search_visits(self.handle, out)
        return out

    def priors(self) -> np.ndarray:
        """(65) the prior of each of the root's actions as the search uses it, the network's policy
        at the prior temperature; 0 for an action the root has no edge for (illegal, or the root
        not yet expanded)."""
        out = np.zeros(65, np.float32)
        LIB.search_priors(self.handle, out)
        return out

    def legal(self) -> np.ndarray:
        """(65) whether each action is legal at the root."""
        out = np.zeros(65, np.int32)
        LIB.search_legal(self.handle, out)
        return out.astype(bool)

    def root_q(self) -> float:
        return LIB.search_root_q(self.handle)

    def play(self, action: int) -> None:
        LIB.search_play(self.handle, action)

    def halt(self, halted: bool = True) -> None:
        """Ends an `Engine`'s search of this tree under way, from another thread, and any
        started until `halt(False)`; it finishes the batches in flight first."""
        LIB.search_halt(self.handle, int(halted))

    def set_position(self, me: int, opp: int) -> None:
        """Starts the tree afresh from a position given whole: the discs of the player to move,
        and the opponent's, as bits (bit 0 is a1)."""
        LIB.search_set_position(self.handle, me, opp)

    def position(self) -> tuple[int, int, bool, bool]:
        """(the discs of the player to move, the opponent's, as bits row by row; whether the last
        move was a pass; whether the game's over)."""
        me, opp = ctypes.c_uint64(), ctypes.c_uint64()
        passed, terminated = ctypes.c_int(), ctypes.c_int()
        LIB.search_position(
            self.handle,
            ctypes.byref(me),
            ctypes.byref(opp),
            ctypes.byref(passed),
            ctypes.byref(terminated),
        )
        return me.value, opp.value, bool(passed.value), bool(terminated.value)

    def terminated(self) -> bool:
        return self.position()[3]

    def reward(self) -> float:
        """The result for the player to move, once the game's over."""
        return LIB.search_reward(self.handle)

    def collisions(self) -> int:
        return LIB.search_collisions(self.handle)

    def total_visits(self) -> int:
        return LIB.search_total_visits(self.handle)

    def num_nodes(self) -> int:
        return LIB.search_num_nodes(self.handle)

    def num_edges(self) -> int:
        return LIB.search_num_edges(self.handle)

    def reserve(self, nodes: int, edges: int, positions: int | None = None) -> bool:
        """Room for `nodes` nodes and `edges` edges, and the table of evaluated positions for
        `positions` (by default `nodes`), made now and kept through `set_position`, rather than a
        segment at a time as the tree fills (its storage never moves, so growing holds up no
        worker). The nodes and edges cost no memory until they're used; the table, 48-96 bytes a
        position, costs it as it fills, its entries spread all over it. False if the memory
        couldn't be had: the tree grows as it would have."""
        positions = nodes if positions is None else positions
        return bool(LIB.search_reserve(self.handle, nodes, edges, positions))

    def capacity(self) -> tuple[int, int]:
        """(nodes, edges) the tree has room for before it makes more: whole segments."""
        out = (ctypes.c_long * 2)()
        LIB.search_capacity(self.handle, out)
        return out[0], out[1]

    def subtree_nodes(self) -> int:
        """The nodes under the root, its own included: what the next search starts with."""
        return LIB.search_subtree_nodes(self.handle)

    def audit(self) -> dict[str, float]:
        """The tree under the root checked against what its visits imply (see `search_audit`):
        `checked` nodes; `uneven`, those whose visits don't add up; `flying`, counters still in
        flight; `unevaluated`, nodes linked but never evaluated; and `gap`, the largest difference
        between a node's sum of values and its parts' (float rounding only). All but `checked`
        are 0 for a consistent tree with no search under way."""
        out = (ctypes.c_double * 5)()
        LIB.search_audit(self.handle, out)
        return dict(zip(("checked", "uneven", "flying", "unevaluated", "gap"), out))

    def clone(self, descend: int | None = None) -> "Search":
        """A copy, tree and all, that goes on by itself; with `descend`, that setting changed."""
        settings = (
            self.settings
            if descend is None
            else replace(self.settings, descend=descend)
        )
        copy = Search.__new__(Search)
        copy.settings = settings
        copy.handle = LIB.search_clone(
            self.handle, -1 if descend is None else int(descend)
        )
        return copy

    def reused(self) -> int:
        """Leaves that took an evaluation from elsewhere in the tree, of the same position reached
        by another order of moves, rather than the network's."""
        return LIB.search_reused(self.handle)

    def descended(self) -> int:
        """Visits, over the game, that went under a move already decided at the root
        (`descend`)."""
        return LIB.search_descended(self.handle)

    def descended_deeper(self) -> int:
        """Visits, over the game, that also took a decided move of ours below the root
        (`descend` 2)."""
        return LIB.search_descended_deeper(self.handle)

    def set_solved_from(self, empties: int) -> None:
        """Positions with `empties` or fewer are solved rather than searched: `descend` 2 never
        takes their move as decided."""
        LIB.search_set_solved_from(self.handle, empties)


class Engine:
    """A network on `threads` cores, searching one tree at a time with a worker thread to a core
    (see `engine_search` in `cpu_search.cpp`): each collects up to `batch` leaves, evaluates them on
    its own core while the others go on, and backs them up, all in C++. Made by `openvino` or
    `native`."""

    def __init__(self, handle: int, threads: int, batch: int, network=None):
        self.handle = handle
        self.threads = threads
        self.batch = batch
        # what the engine's C++ evaluates with, which must outlive it
        self.network = network

    @classmethod
    def openvino(
        cls, model: str, threads: int, batch: int, precision: str = "f32"
    ) -> "Engine":
        """`model`, a saved OpenVINO model or ONNX graph's path, compiled by OpenVINO for each
        worker and number of leaves, computing what isn't quantized in `precision`."""
        handle = LIB.engine_new(str(model).encode(), precision.encode(), threads, batch)
        if not handle:
            raise RuntimeError(f"couldn't compile {model}")
        return cls(handle, threads, batch)

    @classmethod
    def native(cls, network, threads: int, batch: int) -> "Engine":
        """A `cpu_net.NativeNet`, its workers each evaluating their leaves one at a time."""
        handle = LIB.engine_new_net(network.handle, threads, batch)
        if not handle:
            raise RuntimeError("the native network needs AVX2 or AVX-512 VNNI")
        return cls(handle, threads, batch, network)

    def __del__(self) -> None:
        if getattr(self, "handle", None):
            LIB.engine_free(self.handle)

    def search(
        self,
        search: "Search",
        visits: int = 0,
        seconds: float = 0.0,
        stop_decided: bool = False,
    ) -> int:
        """`visits` visits of `search`'s tree, or with none, as many as `seconds` allow, all of
        them: on a clock, time a search leaves is worth little to the moves after it, as a tree
        with nothing left to evaluate is theirs too. With `stop_decided`, a search on a clock ends once its move can't
        change in the time left at the rate it has searched (its most visited move leads every
        other by more than the visits still to come), leaving the rest of the time unspent.
        Either way it searches at least until the root is expanded, so that there's a move to
        choose. Returns the leaves evaluated."""
        return LIB.engine_search(
            self.handle, search.handle, visits, seconds, int(stop_decided)
        )

    def stats(self) -> dict[str, float]:
        """Calls of the network, leaves and seconds inferring summed over workers, so far."""
        out = (ctypes.c_double * 3)()
        LIB.engine_stats(self.handle, out)
        return {"calls": out[0], "leaves": out[1], "infer_seconds": out[2]}


def compile_model(model: bytes | str, precision: str, cores: int, streams: int, core):
    """An ONNX graph or a saved model, compiled by OpenVINO to compute in `precision` over `streams`
    requests in flight at once, sharing `cores`."""
    if isinstance(model, bytes):
        with tempfile.NamedTemporaryFile(suffix=".onnx") as f:
            f.write(model)
            f.flush()
            network = core.read_model(f.name)
    else:
        network = core.read_model(model)
    network.reshape({"input": [-1, 2, 8, 8]})
    return core.compile_model(
        network,
        "CPU",
        {
            "INFERENCE_NUM_THREADS": cores,
            "NUM_STREAMS": streams,
            "INFERENCE_PRECISION_HINT": precision,
        },
    )


def openvino_eval(
    model: bytes | str, cores: int, precision: str = "bf16", streams: int | None = None
) -> Eval:
    """The network of an ONNX graph or a saved model in OpenVINO, computing in `precision`: a batch
    is split over up to `streams` requests in flight at once, sharing `cores`. One to a core (the
    default) is the fastest way found at batches of 8 and up, one in all at a batch of 1. bf16 runs
    on AVX512_BF16 where the CPU has it."""
    import openvino as ov

    streams = streams or cores
    compiled = compile_model(model, precision, cores, streams, ov.Core())
    requests = [compiled.create_infer_request() for _ in range(streams)]

    def evaluate(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if len(x) == 0:
            return np.empty((0, 65), np.float32), np.empty((0,), np.float32)
        parts = np.array_split(x, min(streams, len(x)))
        used = requests[: len(parts)]
        for request, part in zip(used, parts):
            request.set_input_tensor(ov.Tensor(part))
            request.start_async()
        for request in used:
            request.wait()
        policy = np.concatenate([np.array(r.get_output_tensor(0).data) for r in used])
        value = np.concatenate([np.array(r.get_output_tensor(1).data) for r in used])
        return policy, value[:, 0]

    return evaluate


def ort_session(model: bytes | str, threads: int):
    """An ONNX Runtime session on the CPU, computing on `threads` threads within each call."""
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    return ort.InferenceSession(model, options, providers=["CPUExecutionProvider"])


def ort_eval(session) -> Eval:
    """The network of an `ort_session`, as `Search.run` takes it."""

    def evaluate(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if len(x) == 0:
            return np.empty((0, 65), np.float32), np.empty((0,), np.float32)
        policy, value = session.run(["policy", "value"], {"input": x})
        return policy, value[:, 0]  # type: ignore[index]

    return evaluate
