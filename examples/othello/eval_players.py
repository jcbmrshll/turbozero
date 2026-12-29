"""The players of evaluation games (`evaluate.py`), each from its `kind:key=value,...`:

    net:net=4x64-...,device=gpu-batched,visits=1000
    net:checkpoint=runs/othello/199.eqx,spec=resnet:8x128,device=gpu-batched,visits=1000
    edax:level=24

Every player has a budget: a network `visits` a move, an engine a `level`.

A network is one of the Elo league's old store, by `net`, or any checkpoint, by `checkpoint` and
its `spec` (`net` then just names it). It plays on `device=gpu-batched`: core's MCTS, many games
at once on the GPU (`eval_games.play_batched`).
`prior_temperature` (default 2, `game.PLAY_PRIOR_TEMPERATURE`) is the softmax temperature of the
search's prior: above 1 flatter than the network's policy. (A network's single-game CPU play is
donnager's.)

Everything that decides how a player plays is in its config, defaults filled in, and its id is the
config's digest (`core.evals.store.player_id`): a network's checkpoint by its sha256; an engine's
build by its files' (`engines.build_digest`). Where the files are isn't part of it, nor what it
runs on: that's each game's host.
"""

import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from engines import (
    CACHE_DIR,
    ENGINES,
    RUNTIME,
    build_digest,
    default_dir,
    file_sha256,
)

from core.evals.store import player_id

LEAGUE_STORE = CACHE_DIR / "league" / "league.db"
DEVICES = ("gpu-batched",)

# a network's options: (type, default). They're all in its config, so a changed default here is
# a new player, never the same one playing differently. A tree of 4 x visits nodes, no root
# noise, temperature 0, the prior the policy's softmax at `prior_temperature`
OPTIONS: dict[str, tuple[type, Any]] = {
    "tree_factor": (int, 4),
    "dtype": (str, "bfloat16"),
    "prior_temperature": (float, 2.0),
}
# what names a network and where it is: not options of its search
NETWORK_KEYS = ("net", "checkpoint", "spec", "device")


@dataclass(frozen=True)
class PlayerSpec:
    """A player resolved: who it is and what builds it.

    Attributes:
        config: everything that decides how it plays; its id is this's digest
        runtime: where its network or its build is on a host, from `CACHE_DIR`
        label: a name for people
        files: what a host needs of `CACHE_DIR` to play it
    """

    config: dict[str, Any]
    runtime: dict[str, Any]
    label: str
    files: tuple[str, ...]

    @property
    def id(self) -> str:
        return player_id(self.config)


def _typed(name: str, value: Any, kind: type) -> Any:
    if value is None:
        return None
    if isinstance(value, str) and kind is not str:
        value = value.strip()
    try:
        return kind(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name}={value!r}: not a {kind.__name__}") from error


def _relative(path: Path) -> str | None:
    """`path` from `CACHE_DIR`, if it's under it: only those go to cloud hosts."""
    try:
        return str(path.resolve().relative_to(CACHE_DIR.resolve()))
    except ValueError:
        return None


def league_network(name: str, store: Path = LEAGUE_STORE) -> tuple[Path, str, str]:
    """The league store's network `name`: (checkpoint, net spec, sha256)."""
    if not store.exists():
        raise ValueError(f"no league store at {store}, to find {name}: use checkpoint=")
    db = sqlite3.connect(f"file:{store}?mode=ro", uri=True)
    try:
        row = db.execute(
            "SELECT path, net, sha256 FROM networks WHERE name = ?", (name,)
        ).fetchone()
    finally:
        db.close()
    if row is None:
        raise ValueError(f"no network {name} in the league's store")
    return Path(row[0]), row[1], row[2]


def resolve_net(options: dict[str, Any], store: Path = LEAGUE_STORE) -> PlayerSpec:
    options = dict(options)
    device = options.pop("device", None)
    if device not in DEVICES:
        raise ValueError(f"device={device}: one of {', '.join(DEVICES)}")
    checkpoint_option = options.pop("checkpoint", None)
    spec_option = options.pop("spec", None)
    name = options.pop("net", None)
    if checkpoint_option is not None:
        if spec_option is None:
            raise ValueError("checkpoint= needs its network's spec=")
        checkpoint = Path(checkpoint_option).expanduser()
        net, sha = spec_option, file_sha256(checkpoint)
        name = name or f"{checkpoint.parent.name}-{checkpoint.stem}"
    elif name is not None:
        checkpoint, net, sha = league_network(name, store)
    else:
        raise ValueError("a network needs net=NAME (the league's) or checkpoint=PATH")
    budget = {"visits": _typed("visits", options.pop("visits", None), int)}
    if budget["visits"] is None:
        raise ValueError("a network needs its visits=N")
    search: dict[str, Any] = {
        key: _typed(key, options.pop(key, default), kind)
        for key, (kind, default) in OPTIONS.items()
    }
    # the exploration constant: recorded only when set, so every player from before it was an
    # option keeps its id
    if "c_init" in options:
        search["c_init"] = _typed("c_init", options.pop("c_init"), float)
    if options:
        raise ValueError(f"unknown options for a {device} network: {sorted(options)}")
    config: dict[str, Any] = {
        "kind": "net",
        "network": {"sha256": sha, "net": net},
        "device": device,
        "budget": budget,
        "search": search,
    }
    temperature = search["prior_temperature"]
    prior = (
        f" T{temperature:g}" if temperature != OPTIONS["prior_temperature"][1] else ""
    )
    if "c_init" in search:
        prior += f" c{search['c_init']:g}"
    relative = _relative(checkpoint)
    runtime = {
        "network": {
            "name": name,
            "checkpoint": relative if relative is not None else str(checkpoint),
            "net": net,
        },
    }
    return PlayerSpec(
        config,
        runtime,
        f"{name} {budget['visits']}v {device}{prior}",
        (_relative(checkpoint) or str(checkpoint),),
    )


def resolve_engine(name: str, options: dict[str, Any]) -> PlayerSpec:
    options = dict(options)
    engine_dir = Path(options.pop("dir")).expanduser() if "dir" in options else None
    budget = {"level": _typed("level", options.pop("level", None), int)}
    if budget["level"] is None:
        raise ValueError(f"{name} needs its level=N")
    # a process a game, many games at once
    threads = _typed("threads", options.pop("threads", 1), int)
    args = options.pop("args", [])
    args = args.split() if isinstance(args, str) else [str(a) for a in args]
    if options:
        raise ValueError(f"unknown options for {name}: {sorted(options)}")
    root = engine_dir if engine_dir is not None else default_dir(name)
    config = {
        "kind": "engine",
        "engine": name,
        "build": build_digest(name, root),
        "threads": threads,
        "args": args,
        "budget": budget,
    }
    relative = _relative(root)
    runtime = {"dir": relative if relative is not None else str(root)}
    extra = f" {' '.join(args)}" if args else ""
    files = tuple(
        f"{relative}/{part}" if relative is not None else str(root / part)
        for part in RUNTIME[name]
    )
    return PlayerSpec(
        config, runtime, f"{name} L{budget['level']} t{threads}{extra}", files
    )


def parse(spec: str | dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """A player's kind and options, from `kind:key=value,...` or a table of a config file with
    its `kind`."""
    if isinstance(spec, dict):
        options = dict(spec)
        kind = options.pop("kind", None)
        if kind is None:
            raise ValueError(f"a player's table needs its kind: {spec}")
        return str(kind), options
    kind, _, rest = spec.partition(":")
    options = {}
    for item in rest.split(","):
        if item:
            key, sep, value = item.partition("=")
            if not sep:
                raise ValueError(f"{item!r} in {spec!r}: options are key=value")
            options[key.strip()] = value
    return kind.strip(), options


def resolve(spec: str | dict[str, Any], store: Path = LEAGUE_STORE) -> PlayerSpec:
    """The player of `spec`, its options' defaults filled in."""
    kind, options = parse(spec)
    if kind == "net":
        return resolve_net(options, store)
    if kind not in ENGINES:
        raise ValueError(f"unknown player {kind!r}: net, or one of {sorted(ENGINES)}")
    return resolve_engine(kind, options)
