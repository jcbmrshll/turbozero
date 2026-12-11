"""Cross-repo local E2E test: donnager libdonnager_selfplay.so + ActorWorker + JAX NativeExporter + Learner.

Runs when DONNAGER_SELFPLAY_LIB points to a built `libdonnager_selfplay.so` (e.g.
`DONNAGER_SELFPLAY_LIB=/path/to/donnager/build/v4/libdonnager_selfplay.so JAX_PLATFORMS=cpu uv run pytest tests/test_distributed_e2e.py`).
"""

from __future__ import annotations

import os
import sys
import threading
from pathlib import Path

import equinox as eqx
import pytest

from core.distributed.actor import ActorSettings, ActorWorker, CtypesSelfplayEngine
from core.distributed.contract import SearchConfig
from core.distributed.learner import Learner, LearnerSettings, learner_trainer
from core.distributed.transport import LocalDirTransport
from core.training.loss_fns import az_default_loss_fn

OTHELLO_DIR = Path(__file__).resolve().parents[1] / "examples" / "othello"

NET_2X64 = (
    "resnet:2x64,pool_every=1,heads=pooled,pool_channels=16,layout=pre,"
    "block=convnext,expand=2,scan=rays,parity=true,pool_film=true,"
    "orbit_bias=true,value_pool_norm=true,value_head=wdl,score_head=margin"
)


def _lib_path() -> Path:
    raw = os.environ.get("DONNAGER_SELFPLAY_LIB")
    if not raw:
        pytest.skip("set DONNAGER_SELFPLAY_LIB to a built libdonnager_selfplay.so")
    path = Path(raw).expanduser()
    if not path.is_file():
        pytest.skip(f"DONNAGER_SELFPLAY_LIB not found: {path}")
    return path


def test_local_e2e_donnager_actor_and_jax_learner(tmp_path: Path):
    lib_path = _lib_path()
    if str(OTHELLO_DIR) not in sys.path:
        sys.path.insert(0, str(OTHELLO_DIR))

    from export_native import NativeExporter
    from game import (
        SCORE_THRESHOLDS,
        SYMMETRY_TRANSFORM_FNS,
        make_network,
        make_optimizer,
    )
    from modal_actor import xot_openings
    from modal_learner import random_positions

    transport = LocalDirTransport("e2e-2x64", tmp_path / "weights", tmp_path / "shards")
    network, nn_state = make_network(NET_2X64, seed=0, train_dtype="float32")
    exporter = NativeExporter(network, search_every=10)

    def export_fn(net, state, cal_obs):
        return exporter.export_bytes(
            eqx.filter(net, eqx.is_inexact_array), state, cal_obs
        )

    trainer = learner_trainer(
        network,
        nn_state,
        az_default_loss_fn,
        make_optimizer(1e-3, 0.5),
        train_batch_size=64,
        train_steps_per_epoch=4,
        buffer_positions=2048,
        score_targets=True,
        data_transform_fns=SYMMETRY_TRANSFORM_FNS,
        ckpt_dir=str(transport.weights_local_path("checkpoints")),
        average_epochs=2.0,
        average_norm_batches=4,
        score_thresholds=SCORE_THRESHOLDS,
    )
    settings = LearnerSettings(
        num_epochs=3,
        passes_per_position=4.0,
        max_backlog_positions=512,
        min_buffer_positions=128,
        ingest_poll_seconds=0.5,
        publish_early_epochs=3,
        publish_every_epochs=1,
        calibration_positions=128,
        save_weights_every=1,
        save_state_every=2,
        idle_timeout_s=60.0,
    )
    search = SearchConfig(
        sims=32,
        pcr_prob=0.5,
        pcr_fast_sims=8,
        dirichlet_alpha=0.3,
        dirichlet_epsilon=0.25,
        sampling_moves=20,
    )
    openings = xot_openings(OTHELLO_DIR / "xot-openings.txt")
    actor_out: dict = {}

    def run_actor() -> None:
        worker = ActorWorker(
            transport,
            lambda cfg: CtypesSelfplayEngine(lib_path, cfg, openings, seed=42),
            ActorSettings(
                worker_id="local-w0",
                threads=4,
                poll_seconds=0.5,
                drain_seconds=0.2,
                flush_seconds=1.0,
                target_shard_samples=256,
                tmp_dir=tmp_path / "actor-tmp",
            ),
        )
        actor_out["res"] = worker.run()

    t_actor = threading.Thread(target=run_actor, daemon=True)
    t_actor.start()

    Learner(
        trainer,
        transport,
        export_fn,
        settings,
        search=search,
        initial_calibration=random_positions(128, seed=0),
    ).run()
    t_actor.join(timeout=15.0)
    assert not t_actor.is_alive()

    ctrl = transport.get_control()
    assert ctrl is not None
    assert ctrl.stop is True
    assert ctrl.version >= 4

    res = actor_out["res"]
    assert res.reason == "stop"
    assert res.shards >= 1
    assert res.samples > 0
    assert res.games > 0
    assert res.failed_loads == 0
    assert res.weight_version >= 2
    assert exporter.traces <= 2
