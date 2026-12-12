"""Train on Modal's GPUs, with the results ending up here as if the runs had been local.

    uv run examples/othello/modal_jobs.py launch --name r2-G --gpu L40S --hours 6 --commit 7b52872 \\
        --step 'examples/othello/train.py --epochs 93 ... --ckpt-dir ~/.cache/turbozero/... > ~/.cache/turbozero/....log' \\
        --step 'examples/othello/train.py --init-from ... > ...'
    uv run examples/othello/modal_jobs.py list
    uv run examples/othello/modal_jobs.py stop r2-G    (or --all)
    uv run examples/othello/modal_jobs.py sync         (once; --watch 60 keeps going)
    uv run examples/othello/modal_jobs.py run --name arm-12 ...   (launch's flags: armada's way)

A job is steps in order, each a train.py command as written here, on one GPU, at one commit of
this repo, which the image is built from (a local commit will do: it needn't be on GitHub). It
runs without this machine. Its checkpoints, states and logs go to the bucket as they're
written, and `sync` brings them to the same paths here; `launch` keeps a sync running in tmux
session modal-sync. If Modal preempts a job it continues from its newest state (every
--resume-every epochs): see modal_run.py. --hours limits its whole time.

`run` is an armada run's command (the shipyard's modal-train template): it launches the job,
copies its run files (metrics.jsonl, status, config.json) into $ARM_RUN_DIR as they arrive,
and exits when the job ends, 0 if it's done; a SIGTERM or SIGHUP (the run cancelled) stops the
job at once. It doesn't start the sync: checkpoints and logs still come here through that.

Setup, once, with a Modal login (`uvx modal setup`) and a service account's key for the bucket:

    uv run examples/othello/modal_jobs.py setup --bucket BUCKET --key ~/.config/turbozero/gcs-modal.json

See README.md's "Training on Modal" for what a job costs and which chip to pick.
"""

import argparse
import contextlib
import fcntl
import json
import os
import shlex
import signal
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

from modal_run import engine_set_path
from modal_run import main as run_job
from modal_spec import (
    GPU_PER_SECOND,
    Job,
    Step,
    flag,
    job_key,
    parse_step,
    start_states,
)
from modal_store import GcsStore, Store, get_json, put_json
from modal_sync import TERMINAL, Sync, jobs_in

from core.monitoring import armlog

SECRET = "turbozero-gcs"
SYNC_SESSION = "modal-sync"
CONFIG = Path.home() / ".config" / "turbozero" / "modal-jobs.json"
SYNC_STATE = Path.home() / ".local" / "state" / "turbozero-modal" / "sync.json"
SYNC_LOCK = Path.home() / ".local" / "state" / "turbozero-modal" / "sync.lock"
SYNC_LOG = Path.home() / ".local" / "state" / "turbozero-modal" / "sync.log"
# Modal's limit on one attempt
MAX_ATTEMPT_HOURS = 24
# how often `run` copies the job's run files here
FOLLOW_SECONDS = 30.0
# how long a stop with --now keeps saying stopped over a dying container's last heartbeats
STOP_SETTLE_SECONDS = 60.0
STOP_SETTLE_EVERY = 3.0


def open_store() -> tuple[Store, dict[str, str]]:
    if not CONFIG.exists():
        raise SystemExit(f"no {CONFIG}: run `{Path(__file__).name} setup` first")
    config = json.loads(CONFIG.read_text())
    return GcsStore(config["bucket"], Path(config["key"]).read_text()), config


def setup(args: argparse.Namespace) -> None:
    import modal

    key = Path(args.key).expanduser()
    GcsStore(args.bucket, key.read_text()).sizes(
        "jobs/"
    )  # the key can reach the bucket
    modal.Secret.objects.create(
        SECRET,
        {"GCS_KEY_JSON": key.read_text(), "TZ_MODAL_BUCKET": args.bucket},
        allow_existing=True,
    )
    CONFIG.parent.mkdir(parents=True, exist_ok=True)
    CONFIG.write_text(json.dumps({"bucket": args.bucket, "key": str(key)}))
    print(f"bucket {args.bucket} reachable, Modal secret {SECRET} set")


def git(*argv: str) -> bytes:
    """A git command at this repo's root (`git archive` takes the directory it's run in); its
    output."""
    root = Path(__file__).resolve().parents[2]
    return subprocess.run(
        ["git", "-C", str(root), *argv], capture_output=True, check=True
    ).stdout


def resolve_commit(commit: str) -> str:
    """The commit's full hash: the image is built from this repo's copy of it."""
    return git("rev-parse", "--verify", f"{commit}^{{commit}}").decode().strip()


def inputs_to_upload(job: Job) -> list[str]:
    """Files of this machine a job reads: those no earlier step of it makes. The engine set
    always (train.py's default), and whichever states and sets its flags name."""
    out = [engine_set_path(job.home)]
    made = {step.ckpt_dir for step in job.steps}
    for step in job.steps:
        paths = [flag(step.argv, "--engine-set")]
        for path in [*paths, *(path for _, path in start_states(step.argv))]:
            if path is not None and os.path.dirname(path) not in made:
                out.append(path)
    return out


def check_claims(store: Store, job: Job) -> None:
    """A job's files would land on these paths here: they must be free for it."""
    for step in job.steps:
        ckpt = Path(step.ckpt_dir)
        if ckpt.is_dir() and any(ckpt.iterdir()):
            raise SystemExit(
                f"{ckpt} already has files here: a job would mix with them"
            )
        if store.sizes(job.key_of(step.ckpt_dir) + "/"):
            raise SystemExit(f"{ckpt} already has files in the bucket")
        if Path(step.log).exists():
            raise SystemExit(f"{step.log} is already here")


def build_job(args: argparse.Namespace) -> Job:
    if args.gpu not in GPU_PER_SECOND:
        raise SystemExit(f"--gpu is one of {', '.join(GPU_PER_SECOND)}")
    home = str(Path.home())
    steps = []
    for text in args.step:
        try:
            steps.append(parse_step(text, home))
        except ValueError as e:
            raise SystemExit(str(e)) from None
    return Job(
        name=args.name,
        commit=resolve_commit(args.commit),
        gpu=args.gpu,
        hours=args.hours,
        home=home,
        steps=steps,
        cpu=args.cpu,
        memory_gb=args.memory,
        resume_every=args.resume_every,
        follow_minutes=args.follow,
        states_in_bucket=args.states_in_bucket,
        created=time.time(),
        launched_from={
            "cwd": os.getcwd(),
            "task": os.environ.get("ARM_TASK") or os.environ.get("SLICK_TASK"),
            "arm_run": os.environ.get("ARM_RUN"),
        },
    )


def job_image(commit: str, workdir: Path) -> Any:
    """The image a job runs in: this repo at `commit`, sent from here (`git archive`), with its
    environment, and modal_run and the modules it imports as that commit has them. The
    dependencies are a layer of their own, built from the commit's lock alone, so commits with
    the same lock share it. `workdir` holds what's sent until the image is built."""
    import modal

    for name in ("pyproject.toml", "uv.lock"):
        (workdir / name).write_bytes(git("show", f"{commit}:{name}"))
    source = workdir / "src.tar"
    git("archive", "--format=tar", "-o", str(source), commit)
    modules = " ".join(
        f"examples/othello/{module}.py"
        for module in ("modal_run", "modal_spec", "modal_store")
    )
    return (
        modal.Image.debian_slim(python_version="3.12")
        # g++ builds the endgame solver (endgame.py) on first use
        .apt_install("git", "g++")
        .pip_install("uv", "google-cloud-storage")
        .add_local_file(workdir / "pyproject.toml", "/src/pyproject.toml", copy=True)
        .add_local_file(workdir / "uv.lock", "/src/uv.lock", copy=True)
        .run_commands("cd /src && uv sync --frozen --extra cuda --no-install-project")
        .add_local_file(source, "/tmp/src.tar", copy=True)
        .run_commands(
            "tar -xf /tmp/src.tar -C /src && rm /tmp/src.tar",
            "cd /src && uv sync --frozen --extra cuda",
            f"cd /src && cp {modules} /root/",
        )
    )


def spawn(job: Job, store: Store) -> None:
    """Starts the job's own Modal app, which keeps going without this process."""
    import modal

    workdir = tempfile.TemporaryDirectory(prefix="modal-job-")
    image = job_image(job.commit, Path(workdir.name))
    app = modal.App(f"tz-{job.name}")
    # modal_run's own entry point: the image has that module, so the function goes by
    # reference to it, whichever script launches the job
    function = app.function(
        image=image,
        gpu=None if job.gpu == "CPU" else job.gpu,
        cpu=job.cpu,
        memory=job.memory_gb * 1024,
        secrets=[modal.Secret.from_name(SECRET)],
        # each attempt's limit; the job's own, across attempts, is modal_run's
        timeout=int(min(job.hours + 0.25, MAX_ATTEMPT_HOURS) * 3600),
        retries=modal.Retries(max_retries=2, initial_delay=30.0),
        # by default a finished job's GPU stays up, billed, for a minute in case of more work
        scaledown_window=2,
        serialized=True,
    )(run_job)
    # the image build and the launch, in this process's output
    with workdir, modal.enable_output(), app.run(detach=True):
        call = function.spawn(job.name)
    put_json(
        store,
        job_key(job.name, "app.json"),
        {"app_id": app.app_id, "call_id": call.object_id},
    )


def sync_running() -> bool:
    return (
        subprocess.run(
            ["tmux", "has-session", "-t", f"={SYNC_SESSION}"],
            capture_output=True,
            check=False,
        ).returncode
        == 0
    )


def ensure_sync() -> None:
    if sync_running():
        return
    me = shlex.quote(str(Path(__file__).resolve()))
    SYNC_LOG.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "tmux",
            "new-session",
            "-d",
            "-s",
            SYNC_SESSION,
            f"uv run {me} sync --watch 60 2>&1 | tee -a {shlex.quote(str(SYNC_LOG))}",
        ],
        check=True,
    )
    print(f"started the sync, in tmux session {SYNC_SESSION}")


def upload_inputs(store: Store, job: Job) -> None:
    """Sends the bucket the files of this machine the job reads that it hasn't already."""
    for path in inputs_to_upload(job):
        if not store.sizes(job.key_of(path)):
            if not os.path.exists(path):
                raise SystemExit(f"{path} isn't here, nor in the bucket")
            print(f"uploading {path}")
            store.put_file(job.key_of(path), path)


def launch_job(store: Store, job: Job, start=None) -> None:
    """Checks a new job, sends what it reads, and starts it (`start`, by default `spawn`)."""
    if get_json(store, job_key(job.name, "job.json")) is not None:
        raise SystemExit(
            f"there's already a job {job.name}: `resume` it or use another name"
        )
    check_claims(store, job)
    upload_inputs(store, job)
    put_json(store, job_key(job.name, "job.json"), job.to_dict())
    (start or spawn)(job, store)


def launch(args: argparse.Namespace) -> None:
    job = build_job(args)
    store, _ = open_store()
    launch_job(store, job)
    print(
        f"launched {job.name}: {len(job.steps)} steps on {job.gpu} at {job.commit[:8]}, "
        f"at most {job.hours} h, about ${job.dollars_per_hour():.2f}/h "
        f"(at most ${job.dollars_per_hour() * job.hours:.2f})"
    )
    ensure_sync()


def extend_job(
    store: Store, name: str, steps: list[Step], hours: float | None = None
) -> Job:
    """Appends steps to a job, which runs them after its others: while it's running, or
    waiting for more (`Job.follow_minutes`), or once it's resumed. With `hours`, its new
    limit over all attempts. Returns the job as it is now."""
    data = get_json(store, job_key(name, "job.json"))
    if data is None:
        raise SystemExit(f"no job {name}")
    job = Job.from_dict(data)
    taken = {step.ckpt_dir for step in job.steps}
    for step in steps:
        if step.ckpt_dir in taken:
            raise SystemExit(f"{step.ckpt_dir} is already a step's of {name}")
    check_claims(store, replace(job, steps=steps))
    job = replace(
        job,
        steps=[*job.steps, *steps],
        hours=job.hours if hours is None else hours,
    )
    # what the new steps read that no step of the job makes
    upload_inputs(store, job)
    put_json(store, job_key(name, "job.json"), job.to_dict())
    return job


def extend(args: argparse.Namespace) -> None:
    store, _ = open_store()
    home = str(Path.home())
    try:
        steps = [parse_step(text, home) for text in args.step]
    except ValueError as e:
        raise SystemExit(str(e)) from None
    job = extend_job(store, args.name, steps, args.hours)
    status = get_json(store, job_key(args.name, "status.json")) or {}
    print(f"{args.name}: {len(job.steps)} steps, at most {job.hours} h")
    if status.get("state") in TERMINAL:
        print(
            f"it has ended ({status['state']}): `resume {args.name}` runs the new steps"
        )


def resume(args: argparse.Namespace) -> None:
    """Runs a job again after it ended short, for more time if asked."""
    store, _ = open_store()
    data = get_json(store, job_key(args.name, "job.json"))
    if data is None:
        raise SystemExit(f"no job {args.name}")
    job = Job.from_dict(data)
    if args.hours is not None:
        job = Job.from_dict({**job.to_dict(), "hours": args.hours})
        put_json(store, job_key(job.name, "job.json"), job.to_dict())
    put_json(store, job_key(job.name, "stop.json"), {"stop": False})
    spawn(job, store)
    ensure_sync()
    print(f"resumed {job.name}")


def describe(store: Store, name: str, now: float) -> dict[str, Any]:
    """A job's line in `list`, and what it has cost so far at list prices."""
    job = Job.from_dict(get_json(store, job_key(name, "job.json")))
    status = get_json(store, job_key(name, "status.json")) or {}
    attempts = status.get("attempts", [])
    seconds = sum(attempt["seconds"] for attempt in attempts)
    state = status.get("state", "queued")
    heartbeat = status.get("heartbeat")
    if state == "running" and heartbeat and now - heartbeat > 300:
        state = f"silent {int(now - heartbeat) // 60} min"
    return {
        "job": name,
        "state": state,
        "step": f"{status.get('step', 0) + 1}/{len(job.steps)}",
        "gpu": job.gpu,
        "chip": attempts[-1].get("chip") if attempts else None,
        "attempts": len(attempts),
        "minutes": round(seconds / 60, 1),
        "limit_hours": job.hours,
        "dollars": round(seconds / 3600 * job.dollars_per_hour(), 2),
    }


def billed_dollars(period: str) -> dict[str, float]:
    """What Modal has billed per app in `period`: its report lags the job by a little."""
    out = subprocess.run(
        ["modal", "billing", "report", "--for", period, "--json"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    billed: dict[str, float] = {}
    for row in json.loads(out):
        name = row["description"]
        billed[name] = billed.get(name, 0.0) + float(row["cost"])
    return billed


def list_jobs(args: argparse.Namespace) -> None:
    store, _config = open_store()
    now, total = time.time(), 0.0
    billed = billed_dollars(args.billed) if args.billed else {}
    for name in jobs_in(store):
        line = describe(store, name, now)
        total += line["dollars"]
        if args.billed:
            line["billed"] = round(billed.get(f"tz-{name}", 0.0), 2)
        print(json.dumps(line))
    print(f"about ${total:.2f} in all at list prices, without start-up time")
    if args.billed:
        print(
            f"${sum(billed.values()):.2f} billed by Modal for {args.billed}, all apps"
        )


def stop_app(app: dict[str, str]) -> None:
    """Stops a job's app now: its call first, in this process (a cancelled armada run's
    directory, this environment with it, is being deleted), then the app, as the CLI does."""
    import modal

    try:
        modal.FunctionCall.from_id(app["call_id"]).cancel(terminate_containers=True)
    except Exception as e:  # noqa: BLE001
        print(f"modal-jobs: can't cancel {app['call_id']}: {e!r}", file=sys.stderr)
    try:
        subprocess.run(
            [sys.executable, "-m", "modal", "app", "stop", "--yes", app["app_id"]],
            capture_output=True,
            check=False,
        )
    except OSError:
        pass


def stop_job(
    store: Store,
    name: str,
    now: bool,
    settle: float | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> bool:
    """Asks a job to stop: the runner sees it within a minute, and its run ends as stopped.
    With `now`, its app stops at once too, and the job's status says stopped: for `settle`
    seconds (STOP_SETTLE_SECONDS) that's said again over whatever the dying container's heartbeat writes. Whether it
    hadn't already ended."""
    status = get_json(store, job_key(name, "status.json")) or {}
    if status.get("state") in TERMINAL:
        return False
    # also stops a job whose app comes up after this: its runner asks before its first step
    put_json(store, job_key(name, "stop.json"), {"stop": True})
    app = get_json(store, job_key(name, "app.json"))
    if now and app:
        stop_app(app)
        # its runner, killed, may not get to say so (it says the same if it does)
        key = job_key(name, "status.json")
        put_json(store, key, {**status, "state": "stopped"})
        settle = STOP_SETTLE_SECONDS if settle is None else settle
        for _ in range(int(settle / STOP_SETTLE_EVERY)):
            sleep(STOP_SETTLE_EVERY)
            status = get_json(store, key) or {}
            if status.get("state") != "stopped":
                put_json(store, key, {**status, "state": "stopped"})
    return True


def stop(args: argparse.Namespace) -> None:
    store, _ = open_store()
    names = jobs_in(store) if args.all else args.names
    if not names:
        raise SystemExit("name a job, or --all")
    for name in names:
        if stop_job(store, name, args.now):
            print(f"stopping {name}")


def call_outcome(store: Store, name: str) -> str | None:
    """What Modal says of the job's call: None while it runs (or before it has one), else the
    runner's outcome, or how the call failed for good, all its retries spent."""
    import modal
    from modal.exception import FunctionTimeoutError
    from modal.exception import TimeoutError as StillRunning

    app = get_json(store, job_key(name, "app.json"))
    if app is None:
        return None
    try:
        return modal.FunctionCall.from_id(app["call_id"]).get(timeout=0)
    except FunctionTimeoutError:
        return "timeout"
    except (StillRunning, TimeoutError):  # get's own wait is the builtin one
        return None
    except Exception as e:  # noqa: BLE001
        # the container lost (the runner raises for Modal to try again) or interrupted
        print(f"modal-jobs: {name}'s call ended: {e!r}", flush=True)
        return "lost"


def status_line(line: dict[str, Any], job_status: str | None, over: bool) -> str:
    """The armada run's status: the job's state (`describe`'s line), and while it runs, what
    train.py says. `over`: Modal won't try it again."""
    where = "" if line["step"].endswith("/1") else f"step {line['step']}"
    spent = f"{line['minutes']} min on {line['chip'] or line['gpu']}, ${line['dollars']:.2f}"
    if line["attempts"] > 1:
        spent += f", attempt {line['attempts']}"
    state = line["state"]
    if state == "running" and job_status:
        return ", ".join(x for x in (where, job_status) if x) + f" ({spent})"
    if state == "queued":
        return f"modal job {line['job']}: starting"
    if state in ("lost", "interrupted") and not over:
        state += ", waiting for Modal to try again"
    return f"modal job {line['job']}: {state} ({spent})"


def follow(
    store: Store,
    name: str,
    every: float = FOLLOW_SECONDS,
    outcome: Callable[[], str | None] | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> str:
    """Copies the job's run files into $ARM_RUN_DIR until it ends, the status line its own
    (`status_line`); the job's final state. `outcome` is Modal's word on the call
    (`call_outcome`): a job whose runner died for good never writes a final state of its own."""
    prefix = job_key(name, "arm") + "/"
    outcome = outcome or (lambda: call_outcome(store, name))

    def read(file: str, start: int) -> bytes | None:
        return store.get_bytes(prefix + file, start)

    while True:
        try:
            # read first: if it says the job is over, its files are all there
            line = describe(store, name, time.time())
            # a "lost" status is the runner asking Modal for another attempt: only the call's
            # end says there won't be one
            over = line["state"] in TERMINAL
            if not over and (ended := outcome()) is not None:
                over = True
                # its last word may be in since
                line = describe(store, name, time.time())
                if line["state"] not in TERMINAL:
                    line["state"] = ended if ended in TERMINAL else "lost"
            armlog.status(status_line(line, armlog.copy_remote(read), over))
            if over:
                return line["state"]
        except Exception as e:  # noqa: BLE001
            # the bucket or Modal away: the next pass tries again
            print(f"modal-jobs: following {name} failed, will retry: {e!r}", flush=True)
        sleep(every)


def hard_exit(code: int) -> None:
    os._exit(code)


def keep_ca_bundle() -> None:
    """Points the bucket's and Modal's clients at a copy of the CA bundle outside this
    environment: a cancelled armada run's directory, this venv in it, is deleted while its
    follower stops the job, and each new TLS connection reads the bundle."""
    import certifi

    fd, path = tempfile.mkstemp(prefix="modal-jobs-ca-", suffix=".pem")
    with os.fdopen(fd, "wb") as f:
        f.write(Path(certifi.where()).read_bytes())
    os.environ["REQUESTS_CA_BUNDLE"] = os.environ["SSL_CERT_FILE"] = path


def run(args: argparse.Namespace) -> None:
    """Launches a job and follows it to its end (`follow`). A signal stops the job at once and
    ends this process: in the handler itself, as it may come while Modal's client is waiting
    on its own threads, which wouldn't pass an exception through."""
    keep_ca_bundle()
    job = build_job(args)
    store, _ = open_store()
    signals = (signal.SIGTERM, signal.SIGHUP, signal.SIGINT)

    def cancel(signum: int, _frame: Any) -> None:
        for sig in signals:
            signal.signal(sig, signal.SIG_IGN)
        name = signal.Signals(signum).name
        try:
            stop_job(store, job.name, now=True)
            armlog.status(f"modal job {job.name}: stopped ({name})")
        except Exception as e:  # noqa: BLE001
            with contextlib.suppress(OSError):  # the terminal may be gone
                print(f"modal-jobs: stopping {job.name}: {e!r}", file=sys.stderr)
        finally:
            hard_exit(128 + signum)

    before = {sig: signal.signal(sig, cancel) for sig in signals}
    try:
        armlog.status(f"modal job {job.name}: launching on {job.gpu}")
        launch_job(store, job)
        print(
            f"launched {job.name} at {job.commit[:8]} on {job.gpu}, at most {job.hours} h, "
            f"about ${job.dollars_per_hour():.2f}/h",
            flush=True,
        )
        state = follow(store, job.name, args.every)
    finally:
        for sig, handler in before.items():
            signal.signal(sig, handler)
    if state != "done":
        raise SystemExit(f"{job.name} ended {state}")


def sync(args: argparse.Namespace) -> None:
    store, _ = open_store()
    SYNC_LOCK.parent.mkdir(parents=True, exist_ok=True)
    with open(SYNC_LOCK, "w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("another sync is running") from None
        syncer = Sync(store, str(Path.home()), SYNC_STATE)
        while True:
            try:
                for line in syncer.run():
                    print(line, flush=True)
            except Exception as e:
                # the bucket is away: all this is still there for the next time
                print(f"sync failed, will retry: {e!r}", file=sys.stderr, flush=True)
                if args.watch is None:
                    raise
            if args.watch is None:
                if syncer.failed:
                    raise SystemExit(f"sync failed for {', '.join(syncer.failed)}")
                return
            time.sleep(args.watch)


def add_launch_flags(p: argparse.ArgumentParser) -> None:
    p.add_argument("--name", required=True, help="the job's name, unique")
    p.add_argument(
        "--gpu", required=True, help=f"Modal's GPU: {', '.join(GPU_PER_SECOND)}"
    )
    p.add_argument(
        "--hours", type=float, required=True, help="the job's limit, over all attempts"
    )
    p.add_argument(
        "--step",
        action="append",
        required=True,
        help="a train.py command, with `> LOG`; repeat for steps to run in order",
    )
    p.add_argument(
        "--commit", default="HEAD", help="what to run, a commit of this repo (HEAD)"
    )
    p.add_argument("--cpu", type=float, default=Job.cpu, help="physical cores")
    p.add_argument("--memory", type=int, default=Job.memory_gb, help="GiB")
    p.add_argument(
        "--resume-every",
        type=int,
        default=Job.resume_every,
        help="epochs between saved states to continue from",
    )
    p.add_argument(
        "--follow",
        type=float,
        default=0.0,
        metavar="MINUTES",
        help="after its last step, wait this long for steps `extend` adds before ending",
    )
    p.add_argument(
        "--states-in-bucket",
        action="store_true",
        help="saved states stay in the bucket, for later steps and jobs, not synced here",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train on Modal's GPUs.")
    commands = parser.add_subparsers(dest="command", required=True)

    p = commands.add_parser("setup", help="point this at the bucket; once")
    p.add_argument("--bucket", required=True)
    p.add_argument(
        "--key", required=True, help="a service account's key, as a JSON file"
    )
    p.set_defaults(fn=setup)

    p = commands.add_parser("launch", help="start a job")
    add_launch_flags(p)
    p.set_defaults(fn=launch)

    # the same flags, then following the job into $ARM_RUN_DIR
    p = commands.add_parser(
        "run", help="launch a job and follow it: an armada run's command"
    )
    add_launch_flags(p)
    p.add_argument(
        "--every",
        type=float,
        default=FOLLOW_SECONDS,
        metavar="SECONDS",
        help="how often to copy the job's run files here",
    )
    p.set_defaults(fn=run)

    p = commands.add_parser("extend", help="add steps to a job, after its others")
    p.add_argument("name")
    p.add_argument("--step", action="append", required=True, help="as launch's")
    p.add_argument("--hours", type=float, default=None, help="a new limit")
    p.set_defaults(fn=extend)

    p = commands.add_parser("resume", help="run a job that ended short again")
    p.add_argument("name")
    p.add_argument("--hours", type=float, default=None, help="a new limit")
    p.set_defaults(fn=resume)

    p = commands.add_parser("list", help="every job, what it has cost")
    p.add_argument(
        "--billed",
        metavar="PERIOD",
        help="also what Modal billed, for its report's --for: today, this month...",
    )
    p.set_defaults(fn=list_jobs)

    p = commands.add_parser("stop", help="stop jobs")
    p.add_argument("names", nargs="*")
    p.add_argument("--all", action="store_true")
    p.add_argument(
        "--now",
        action="store_true",
        help="stop the app too, without waiting for the run to end as stopped",
    )
    p.set_defaults(fn=stop)

    p = commands.add_parser("sync", help="bring results here")
    p.add_argument("--watch", type=float, default=None, metavar="SECONDS")
    p.set_defaults(fn=sync)

    args = parser.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
