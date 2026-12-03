"""A seaglass run of made-up data for the "Value by margin" view (core/monitoring/views/
value_by_margin.js), to try the view before any training run logs its stream.

    uv run python examples/othello/mock_value_by_margin.py [--steps 400] [--every 10]

It makes up 512 scored positions, each with the engine's margin between its best and
second-best move and the true result z = sign(best), and a network whose values and
first choices improve over training. On positions with a wide margin, the net's mean value
drifts to the wrong side mid-run, as the brainstorm saw on sharp positions: the clear
ones (7-12) recover late on and the sharp ones (13+) never do, so the latest step shows a
flipped bucket and a bucket's history shows one come and go. Every evaluation logs the
`value_by_margin` stream row the view reads: sums per integer margin bin.
"""

import argparse

import numpy as np
import seaglass

from core.monitoring import Monitor

# margin bins: 0..MAX_MARGIN discs, the last holding every margin above it
MAX_MARGIN = 64


def positions(rng: np.random.Generator, n: int) -> dict[str, np.ndarray]:
    """Made-up scored positions: their margin, true result, and how hard each is to read."""
    # mostly even margins (disc scores are), most of them close
    margin = np.minimum(
        2 * rng.geometric(0.22, n) - 2 + (rng.random(n) < 0.1), MAX_MARGIN
    )
    # close positions lean to the side to move losing, wide ones to winning
    p_win = np.where(margin <= 2, 0.42, np.where(margin >= 7, 0.6, 0.53))
    u = rng.random(n)
    z = np.where(u < 0.05, 0, np.where(u < 0.05 + 0.95 * p_win, 1, -1))
    return {
        "margin": margin,
        "z": z.astype(np.float64),
        "hard": rng.normal(size=n),
        "noise": rng.normal(size=n),
    }


def evaluate(
    pos: dict[str, np.ndarray], t: float, rng: np.random.Generator
) -> dict[str, np.ndarray]:
    """The made-up net at training progress t (0..1, by steps): its value and whether its
    policy's first choice is the engine's best, on each position."""
    margin, z = pos["margin"], pos["z"]
    skill = 1 - np.exp(-3 * t)
    # on wide positions the net's mean value drifts to the wrong side from a third of the
    # way in: the clear ones (7-12) come back late on, the sharp ones (13+) never do
    rise = 1 / (1 + np.exp(-(t - 0.3) / 0.06))
    recover = 1 / (1 + np.exp(-(t - 0.72) / 0.06))
    drift = (
        -0.75
        * rise
        * np.where(margin >= 13, 1.0, np.where(margin >= 7, 1 - recover, 0.0))
    )
    logit = (
        0.8 * skill * z
        + 0.3 * (margin <= 2)
        + drift
        + 1.1 * (1 - 0.3 * skill) * pos["noise"]
        + 0.3 * rng.normal(size=len(z))
    )
    v = np.tanh(logit)
    p_top1 = 1 / (1 + np.exp(-(-0.6 + 2.4 * skill + 0.22 * margin - 0.6 * pos["hard"])))
    top1 = rng.random(len(z)) < p_top1
    return {"v": v, "top1": top1}


def stream_row(
    margin: np.ndarray, z: np.ndarray, v: np.ndarray, top1: np.ndarray
) -> seaglass.Row:
    """The `value_by_margin` row value_by_margin.js reads: sums per integer margin bin."""
    bins = np.arange(MAX_MARGIN + 1)
    idx = np.minimum(margin, MAX_MARGIN).astype(int)

    def per_bin(x: np.ndarray) -> list[float]:
        return np.bincount(
            idx, weights=np.asarray(x, np.float64), minlength=len(bins)
        ).tolist()

    se = (v - z) ** 2
    decided = z != 0
    return seaglass.Row(
        margin=bins.tolist(),
        n=np.bincount(idx, minlength=len(bins)).tolist(),
        sum_v=per_bin(v),
        sum_v2=per_bin(v**2),
        sum_z=per_bin(z),
        sum_z2=per_bin(z**2),
        sum_se=per_bin(se),
        sum_se2=per_bin(se**2),
        top1=per_bin(top1),
        decided=per_bin(decided),
        sign_ok=per_bin(decided & (np.sign(v) == z)),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--every", type=int, default=10)
    parser.add_argument("--positions", type=int, default=512)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    pos = positions(rng, args.positions)
    monitor = Monitor(
        project="widget-mock",
        name="value-by-margin-mock",
        notes="made-up data for the Value by margin view; not a training run",
    )
    monitor.start(config={"mock": True, **vars(args)}, total=args.steps)
    for step in range(0, args.steps + 1, args.every):
        net = evaluate(pos, step / args.steps, rng)
        monitor.log(
            step,
            {
                "value_by_margin": stream_row(
                    pos["margin"], pos["z"], net["v"], net["top1"]
                ),
                "engine_value_mse": float(np.mean((net["v"] - pos["z"]) ** 2)),
                "engine_top1": float(np.mean(net["top1"])),
            },
        )
    monitor.finish()


if __name__ == "__main__":
    main()
