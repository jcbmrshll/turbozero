"""Saves JAX's answers for the C++ tests (tests.cpp) to testdata/, once: they compare against
these files, and never run JAX. Run again only if the JAX training step or export changes:

    uv run --frozen --extra cuda python examples/othello/cuda_learner/reference.py

reference-bf16.npz and reference-f32.npz, one a training dtype, start from the same weights,
those of 30 JAX training steps, so that no part of the network is still at its initial zero.
Each holds the losses, every gradient, the statistics and outputs of one step, then five
steps in a row, and the statistics the weight average is given. common.npz holds what they
share: the starting state, the batches, a weight average moved, and an export's calibration
boards; native.npz the export."""

import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parents[2])]

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from cuda_learner.native_adapter import NET, _norms, export
from game import make_network, make_optimizer, symmetry_actions
from modal_learner import random_positions

from core.distributed.contract import (
    SAMPLE_DTYPE,
    ShardMeta,
    decode_shard,
    encode_shard,
    unpack_samples,
)
from core.distributed.learner import learner_trainer
from core.memory.replay_memory import BaseExperience
from core.networks.utils import apply_nn
from core.training.loss_fns import az_default_loss_fn
from core.training.train import _move_average

BATCH = 64
STEPS = 5


def leaves(net: Any) -> list[Any]:
    """`net`'s arrays (or those of a tree of its structure, e.g. its gradients) in layout.h's
    order; each head's part of the convolution they share together."""
    h = net.heads
    out = [net.stem_conv.weight, net.stem_norm.weight, net.stem_norm.bias]
    for b in net.blocks:
        out += [b.dw.weight, b.norm.weight, b.norm.bias]
        out += [b.expand.weight, b.expand_norm.weight, b.expand_norm.bias]
        out += [b.project.weight, b.project_norm.weight, b.project_norm.bias]
    out += [net.final_norm.weight, net.final_norm.bias]
    out += [h.policy_conv.weight, h.policy_pool_conv.weight, h.value_conv.weight]
    norms = (h.policy_norm, h.policy_pool_norm, h.value_norm)
    out += [n.weight for n in norms] + [n.bias for n in norms]
    out += [h.policy_pool_linear.weight, h.policy_square_conv.weight]
    out += [h.pass_linear.weight, h.pass_linear.bias]
    out += [h.value_hidden.weight, h.value_hidden.bias]
    return out + [h.value_linear.weight, h.value_linear.bias]


def flat(net: Any) -> np.ndarray:
    return np.concatenate([np.asarray(x, np.float32).reshape(-1) for x in leaves(net)])


def running(net: Any, state: Any) -> tuple[np.ndarray, np.ndarray, int]:
    """The normalizations' running means and variances, one after another, and the steps."""
    pairs = [state.get(n.batch_state_index) for n in _norms(net)]  # type: ignore[arg-type]
    mean, var = (np.concatenate([np.asarray(p[i]) for p in pairs]) for i in (0, 1))
    return mean, var, int(state.get(_norms(net)[0].batch_counter))  # type: ignore[arg-type]


def pack(squares: np.ndarray) -> np.ndarray:
    """(n, 64) bools as (n) 64-bit boards."""
    return (squares.astype(np.uint64) << np.arange(64, dtype=np.uint64)).sum(1)


def positions(n: int, seed: int) -> dict[str, np.ndarray]:
    """`n` positions of random games with made-up targets: a sparse policy over random "legal"
    squares (or a pass), as a search's, and a result."""
    rng = np.random.default_rng(seed)
    boards = np.asarray(random_positions(n, seed)).reshape(n, 64, 2)
    legal = rng.random((n, 65)) < 0.2
    legal[:, :64] &= ~boards.any(-1)
    legal[:, 64] = ~legal[:, :64].any(1)
    visits = rng.integers(0, 60, (n, 65)) * legal * (rng.random((n, 65)) < 0.7)
    visits += legal * (visits.sum(1, keepdims=True) == 0)
    return {
        "me": pack(boards[..., 0]),
        "opp": pack(boards[..., 1]),
        "legal": pack(legal[:, :64]),
        "pass": legal[:, 64].astype(np.uint8),
        "policy": (visits / visits.sum(1, keepdims=True)).astype(np.float32),
        "value": rng.integers(-1, 2, n).astype(np.float32),
    }


def experience(p: dict[str, np.ndarray]) -> BaseExperience:
    def bits(x: np.ndarray) -> np.ndarray:
        return (x[:, None] >> np.arange(64, dtype=np.uint64) & np.uint64(1)) != 0

    n = len(p["me"])
    boards = np.stack([bits(p["me"]), bits(p["opp"])], -1).reshape(n, 8, 8, 2)
    mask = np.concatenate([bits(p["legal"]), p["pass"][:, None] != 0], 1)
    return BaseExperience(
        reward=jnp.stack([p["value"], -p["value"]], -1),
        policy_weights=jnp.asarray(p["policy"]),
        policy_mask=jnp.asarray(mask),
        observation_nn=jnp.asarray(boards),
        cur_player_id=jnp.zeros(n, jnp.int32),
        search_value=jnp.zeros(n, jnp.float32),
    )


def adam(opt_state: Any) -> Any:
    return next(s for s in opt_state.inner_state if hasattr(s, "mu"))


def shard(out: Path) -> None:
    """A shard of made-up samples as an actor writes it, and its arrays as JAX's learner takes
    them; one sample has no visits, and one some on an illegal move."""
    p = positions(100, 99)
    samples = np.zeros(100, SAMPLE_DTYPE)
    for field, name in (
        ("me_bits", "me"),
        ("opp_bits", "opp"),
        ("legal_squares", "legal"),
    ):
        samples[field] = p[name]
    samples["legal_pass"], samples["outcome"] = p["pass"], p["value"]
    rng = np.random.default_rng(99)
    samples["visits"] = (p["policy"] > 0) * rng.integers(1, 200, (100, 65))
    samples["visits"][0] = 0
    samples["visits"][1] = 7
    samples["cur_player"] = rng.integers(0, 2, 100)
    meta = ShardMeta(
        "w0", 0, num_samples=100, num_games=9, num_moves=100, num_evals=0, elapsed_s=1.0
    )
    data = encode_shard(meta, samples)
    (out / "shard.tzs.zst").write_bytes(data)
    u = unpack_samples(decode_shard(data)[1])
    squares = u.observation_nn.reshape(100, 64, 2)
    arrays: dict[str, Any] = {"pass": u.policy_mask[:, 64].astype(np.uint8)}
    np.savez_compressed(
        out / "shard.npz",
        **arrays,
        me=pack(squares[..., 0]),
        opp=pack(squares[..., 1]),
        legal=pack(u.policy_mask[:, :64]),
        policy=u.policy_weights,
        value=np.take_along_axis(u.reward, u.cur_player_id[:, None], 1)[:, 0],
    )


def main() -> None:
    out = HERE / "testdata"
    out.mkdir(exist_ok=True)

    def trainer(dtype: str):
        net, state = make_network(NET, seed=0, train_dtype=dtype)
        return learner_trainer(
            net,
            state,
            az_default_loss_fn,
            make_optimizer(1e-3),
            train_batch_size=BATCH,
            train_steps_per_epoch=1,
            buffer_positions=BATCH,
            ckpt_dir="/tmp/unused",
        )

    # the start: 30 steps from initialization, in bf16
    warm = trainer("bfloat16")
    step = jax.jit(warm.train_step)
    ts = warm.init_train_state()
    for i in range(30):
        ts, _ = step(ts, experience(positions(BATCH, 1000 + i)))
    batches = [positions(BATCH, i) for i in range(STEPS)]
    mean, var, bn_steps = running(ts.params, ts.nn_state)
    common: dict[str, Any] = {
        "start.params": flat(ts.params),
        "start.mu": flat(adam(ts.opt_state).mu),
        "start.nu": flat(adam(ts.opt_state).nu),
        "start.mean": mean,
        "start.var": var,
        "start.steps": np.int64(bn_steps),
        "symmetry": np.stack(
            [symmetry_actions(k, t) for t in (False, True) for k in range(4)]
        ).astype(np.int32),
    }
    for name in batches[0]:
        common[f"batch.{name}"] = np.concatenate([b[name] for b in batches])

    last = t = None
    for dtype, short in (("bfloat16", "bf16"), ("float32", "f32")):
        # training's own precision for bf16, where JAX runs the heads' float32 products in
        # TF32 (10-bit mantissas); true float32 for f32, to compare tightly
        jax.config.update(
            "jax_default_matmul_precision", "highest" if short == "f32" else None
        )
        t = trainer(dtype)
        # the same arrays in this dtype's trees: the dtype is part of their structure
        ts = jax.tree.unflatten(
            jax.tree.structure(t.init_train_state()), jax.tree.leaves(ts)
        )
        nn = eqx.combine(ts.params, t.nn_static)
        exp = experience(batches[0])
        (loss, (metrics, state)), grads = eqx.filter_jit(
            eqx.filter_value_and_grad(az_default_loss_fn, has_aux=True)
        )(nn, ts.nn_state, exp)
        (logits, value), _ = eqx.filter_jit(apply_nn)(
            nn, ts.nn_state, exp.observation_nn
        )
        saved: dict[str, Any] = {
            "loss": np.array(
                [loss, metrics["policy_loss"], metrics["value_loss"]], np.float32
            ),
            "logits": np.asarray(logits, np.float32),
            "values": np.asarray(value, np.float32).reshape(-1),
            "grads": flat(grads),
        }
        saved["mean"], saved["var"], _ = running(nn, state)
        # consecutive steps
        step = jax.jit(t.train_step)
        now, losses = ts, []
        for b in batches:
            now, m = step(now, experience(b))
            losses.append(
                [m[k] for k in ("loss", "policy_loss", "value_loss", "grad_norm")]
            )
        saved["steps.losses"] = np.array(losses, np.float32)
        saved["steps.params"] = flat(now.params)
        saved["steps.mean"], saved["steps.var"], _ = running(nn, now.nn_state)
        # the average's statistics: each batch's own, then all the batches' samples together
        stats = []
        for b in batches:
            _, (_, s) = eqx.filter_jit(az_default_loss_fn)(
                nn, ts.nn_state, experience(b)
            )
            m1, v1, _ = running(nn, s)
            stats.append(((m1 - 0.9 * mean) / 0.1, (v1 - 0.9 * var) / 0.1))
        means, variances = (np.stack([s[i] for s in stats]) for i in (0, 1))
        saved["norm.mean"] = means.mean(0)
        saved["norm.var"] = variances.mean(0) + means.var(0)
        np.savez_compressed(out / f"reference-{short}.npz", **saved)
        last = now
    assert last is not None and t is not None
    common["average"] = flat(_move_average(ts.params, last.params, jnp.float32(0.3)))
    common["average.to"] = flat(last.params)

    shard(out)
    boards = np.asarray(random_positions(256, 7))
    common["calibration.me"] = pack(boards.reshape(-1, 64, 2)[..., 0])
    common["calibration.opp"] = pack(boards.reshape(-1, 64, 2)[..., 1])
    np.savez_compressed(out / "common.npz", **common)
    network = eqx.nn.inference_mode(eqx.combine(ts.params, t.nn_static))
    (out / "native.npz").write_bytes(export(network, ts.nn_state, boards))
    (logits, value), _ = apply_nn(network, ts.nn_state, jnp.asarray(boards))
    np.savez_compressed(
        out / "inference.npz",
        logits=np.asarray(logits),
        values=np.asarray(value).reshape(-1),
    )


if __name__ == "__main__":
    main()
