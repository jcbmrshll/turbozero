"""Runs the C++ learner and the JAX one the same way: with donnager's real actor, or to time
them, on shards one recorded.

    PY="uv run --frozen --extra cuda python examples/othello/cuda_learner/compare.py"
    $PY play --side cuda --lib libdonnager_selfplay.so --out DIR --keep SHARDS --epochs 30
    $PY speed --shards SHARDS --out DIR --rounds 3 --epochs 14

`play` starts a learner and one actor process on local directories, and prints the learner's
losses. `speed` alternates the learners, each fed exactly an epoch's shards each time it
publishes, so that neither waits for positions nor takes in more than the other. An epoch's time
is that between two published versions, seen from here in control.json, the same for both.
"""

import argparse
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE.parent), str(ROOT)]

import numpy as np

from core.distributed.contract import (
    Control,
    SearchConfig,
    ShardMeta,
    decode_shard,
    encode_shard,
)

NET = "resnet:4x64,block=convnext,layout=pre,expand=2,dw_taps=rays,heads=pooled"
RUN = "compare"


def learner_command(side: str, out: Path, args: argparse.Namespace) -> list[str]:
    """Either learner with the same settings; the JAX one without the validation, metrics
    and upkeep (reviving dead channels) that the C++ one doesn't have."""
    common = {
        "--run-id": RUN,
        "--weights-root": out / "weights",
        "--shards-root": out / "shards",
        "--epochs": args.epochs,
        "--train-batch": 4096,
        "--train-steps": args.steps,
        "--passes-per-position": 8,
        "--ingest-poll-seconds": args.poll,
    }
    if side == "cuda":
        search = out / "search.json"
        search.write_text(json.dumps(SearchConfig(sims=args.sims).to_dict()))
        command = [HERE / "build" / "learner"]
        common["--search"] = search
    else:
        command = [sys.executable, HERE.parent / "modal_learner.py", "learn"]
        common |= {
            "--net": NET,
            "--exporter": "cuda_learner.native_adapter:export",
            "--sims": args.sims,
            "--weight-decay": 0.5,
            "--log-dir": out / "log",
            "--revive-dead-every": 0,
            "--validate-every": 0,
            "--noise-probe-every": 0,
            "--data-positions": 0,
        }
    return [str(x) for x in (*command, *(y for flag in common.items() for y in flag))]


def metrics(side: str, out: Path) -> list[dict[str, Any]]:
    """The learner's logged epochs."""
    checkpoints = out / "weights" / RUN / "checkpoints"
    path = (checkpoints if side == "cuda" else out / "log") / "metrics.jsonl"
    if not path.exists():
        return []
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    return [r for r in rows if "loss" in r]


def start(side: str, out: Path, args: argparse.Namespace, **env: str):
    out.mkdir(parents=True, exist_ok=True)
    # the child keeps the file open
    with open(out / "learner.log", "a") as log:
        return subprocess.Popen(
            learner_command(side, out, args),
            stdout=log,
            stderr=subprocess.STDOUT,
            env={**os.environ, **env},
            cwd=ROOT,
        )


def play(args: argparse.Namespace) -> None:
    out = Path(args.out)
    learner = start(args.side, out, args)
    actor = subprocess.Popen(
        [sys.executable, __file__, "actor", "--out", args.out, "--lib", args.lib]
        + ["--threads", str(args.threads)],
        env={**os.environ, "JAX_PLATFORMS": "cpu"},
    )
    shards = out / "shards" / RUN / "shards"
    shown = 0
    try:
        while True:
            ended = learner.poll() is not None
            if args.keep and shards.is_dir():
                # the learner deletes shards once a saved state covers them
                Path(args.keep).mkdir(parents=True, exist_ok=True)
                for shard in shards.glob("*/*.tzs.zst"):
                    kept = Path(args.keep) / f"{shard.parent.name}-{shard.name}"
                    if not kept.exists():
                        shutil.copy2(shard, kept)
            rows = metrics(args.side, out)
            for r in rows[shown:]:
                names = ("loss", "policy_loss", "value_loss", "positions_taken")
                line = {"step": shown, **{k: r[k] for k in names if k in r}}
                print(json.dumps(line), flush=True)
                if run_dir := os.environ.get("METRICS_DIR"):
                    with open(Path(run_dir) / "metrics.jsonl", "a") as f:
                        f.write(json.dumps({**line, "time": time.time()}) + "\n")
                shown += 1
            if ended:
                break
            time.sleep(0.5)
        actor.wait(60)
    finally:
        for process in (learner, actor):
            if process.poll() is None:
                process.terminate()
    print((out / "learner.log").read_text()[-600:])
    if learner.returncode or actor.returncode:
        sys.exit(f"learner exit {learner.returncode}, actor exit {actor.returncode}")


def run_actor(args: argparse.Namespace) -> None:
    from modal_actor import xot_openings

    from core.distributed.actor import ActorSettings, ActorWorker, CtypesSelfplayEngine
    from core.distributed.transport import LocalDirTransport

    out = Path(args.out)
    openings = xot_openings(HERE.parent / "xot-openings.txt")
    result = ActorWorker(
        LocalDirTransport(RUN, out / "weights", out / "shards"),
        lambda config: CtypesSelfplayEngine(Path(args.lib), config, openings, seed=1),
        ActorSettings(
            worker_id=f"w{os.getpid()}",
            threads=args.threads,
            poll_seconds=0.5,
            drain_seconds=0.2,
            flush_seconds=1.0,
            tmp_dir=out / "actor",
        ),
    ).run()
    print(result, flush=True)
    if result.failed_loads or not result.samples:
        sys.exit("the actor didn't load every version, or played nothing")


class Feeder(threading.Thread):
    """Gives a run an epoch's shards whenever it publishes, 3 epochs' at first, and records when
    each version was published. The recorded shards go round again and again under new names."""

    def __init__(self, out: Path, shards: list[bytes]):
        super().__init__(daemon=True)
        self.control = out / "weights" / RUN / "control.json"
        self.directory = out / "shards" / RUN / "shards" / "w0"
        self.directory.mkdir(parents=True, exist_ok=True)
        self.shards = shards
        self.fed = 0
        self.published: dict[int, float] = {}
        self.done = False

    def give(self, epochs: int) -> None:
        for _ in range(8 * epochs):
            path = self.directory / f"{self.fed:06d}.tzs.zst"
            hidden = path.with_name("." + path.name)
            hidden.write_bytes(self.shards[self.fed % len(self.shards)])
            hidden.rename(path)
            self.fed += 1

    def run(self) -> None:
        self.give(3)
        version = 0
        while not self.done:
            time.sleep(0.002)
            try:
                control = Control.from_bytes(self.control.read_bytes())
            except FileNotFoundError:
                continue
            if control.version > version:
                version = control.version
                self.published[version] = time.time()
                if version > 1:
                    self.give(1)


def gpu_memory(pid: int) -> int:
    """MiB of the GPU's memory `pid` holds."""
    query = ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv"]
    found = re.findall(
        rf"^{pid}, (\d+)", subprocess.check_output(query, text=True), re.MULTILINE
    )
    return int(found[0]) if found else 0


def timed(side: str, out: Path, args: argparse.Namespace, shards, **env) -> dict:
    launched = time.time()
    learner = start(side, out, args, **env)
    feeder = Feeder(out, shards)
    peak = 0
    try:
        feeder.start()
        while learner.poll() is None:
            if env:  # a run for its memory, not its times
                peak = max(peak, gpu_memory(learner.pid))
            time.sleep(0.2)
    finally:
        feeder.done = True
        if learner.poll() is None:
            learner.terminate()
    if learner.returncode:
        sys.exit((out / "learner.log").read_text()[-3000:])
    at = feeder.published
    rows = metrics(side, out)
    extra = [k for k in rows[-1] if k.startswith("engine_")]
    assert not extra, f"the learner also spent time on {extra}"
    # epochs from the 4th: the first ones take in the shards given at the start
    epochs = [at[v] - at[v - 1] for v in range(5, args.epochs + 2)]
    step = [
        1000 / r["train_steps_per_s"]
        if side == "jax"
        else 1000 * r["train_seconds"] / args.steps
        for r in rows[3:]
    ]
    return {
        "side": side,
        "step_ms": statistics.median(step),
        "step_ms_range": [min(step), max(step)],
        "epoch_s": statistics.mean(epochs),
        "epoch_s_range": [min(epochs), max(epochs)],
        "first_weights_s": at[1] - launched,
        "first_trained_weights_s": at[2] - launched,
        "intake_s": statistics.mean(r["learner_wait_seconds"] for r in rows[3:]),
        "publish_s": statistics.mean(r["publish_seconds"] for r in rows[3:]),
        "positions_an_epoch": statistics.mean(r["positions_taken"] for r in rows[3:]),
        "peak_mib": peak,
        "loss": rows[-1]["loss"],
    }


def speed(args: argparse.Namespace) -> None:
    paths = sorted(Path(args.shards).glob("*.tzs.zst"))
    # cut again into equal shards, 8 to an epoch
    samples = np.concatenate([decode_shard(p.read_bytes())[1] for p in paths])
    size = args.steps * 4096 // 8 // 8
    shards = [
        encode_shard(ShardMeta("w0", i, size, 0, size, 0, 1.0), part)
        for i, part in enumerate(
            np.split(samples[: len(samples) // size * size], len(samples) // size)
        )
    ]
    print(f"{len(shards)} shards of {size} positions", flush=True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    def one(name: str, side: str, **env: str) -> None:
        load = os.getloadavg()[0]
        r = timed(side, out / name, args, shards, **env)
        line = json.dumps({"run": name, "load_before": load, **r})
        print(line, flush=True)
        with open(out / "results.jsonl", "a") as results:
            results.write(line + "\n")
        shutil.rmtree(out / name / "shards", ignore_errors=True)

    for i in range(args.rounds):
        for side in ("cuda", "jax") if i % 2 == 0 else ("jax", "cuda"):
            one(f"{side}-{i}", side)
    if args.memory:
        # JAX takes most of the GPU at once unless told not to; it then grows as it needs.
        # This one starts with nothing compiled before, too
        env = {"XLA_PYTHON_CLIENT_PREALLOCATE": "false"}
        env["JAX_COMPILATION_CACHE_DIR"] = str(out / "empty-cache")
        for side in ("cuda", "jax"):
            one(f"{side}-memory", side, **env)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("play", "speed", "actor"):
        p = commands.add_parser(name)
        p.add_argument("--out", required=True)
        p.add_argument("--threads", type=int, default=8, help="the actor's")
        p.add_argument("--epochs", type=int, default=14)
        p.add_argument("--steps", type=int, default=256, help="training steps an epoch")
        p.add_argument("--sims", type=int, default=32)
        p.add_argument("--poll", type=float, default=0.5)
        p.add_argument("--side", choices=("cuda", "jax"), default="cuda")
        p.add_argument("--lib", help="donnager's libdonnager_selfplay.so")
        p.add_argument("--keep", help="copy the actor's shards here")
        p.add_argument("--shards", help="recorded shards")
        p.add_argument("--rounds", type=int, default=3)
        p.add_argument("--memory", action="store_true", help="then measure GPU memory")
    args = parser.parse_args()
    if args.command != "actor":
        env = {**os.environ, "VENV": sys.prefix}
        subprocess.run([HERE / "build.sh"], env=env, check=True)
    {"play": play, "speed": speed, "actor": run_actor}[args.command](args)


if __name__ == "__main__":
    main()
