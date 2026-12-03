"""A seaglass run of made-up data for the "By best square" view (core/monitoring/views/
best_square.js), to try the view before any training run logs its stream.

    uv run python examples/othello/mock_best_square.py [--steps 400] [--every 10]

It makes up an engine-labelled set like the real one (29k positions, each legal move scored,
some best moves tied) and a network whose first choices and values improve over training,
unevenly over the board: corners are easy from the start, X-squares hard until late,
C-squares' values go bad mid-run and come back, and the A-squares' top1 dips for a while.
Every evaluation logs the `best_square` stream row the view reads, through
`core.training.validation.best_action_sums`, as a training run would.
"""

import argparse

import numpy as np
import seaglass

from core.monitoring import Monitor
from core.training.validation import best_action_sums

SIZE = 8
PASS = SIZE * SIZE


def kinds() -> dict[str, np.ndarray]:
    """(64,) bool masks of Othello's kinds of square."""
    r, c = np.divmod(np.arange(PASS), SIZE)
    edge_r = np.minimum(r, SIZE - 1 - r)
    edge_c = np.minimum(c, SIZE - 1 - c)
    near, far = np.minimum(edge_r, edge_c), np.maximum(edge_r, edge_c)
    return {
        "corner": (near == 0) & (far == 0),
        "c": (near == 0) & (far == 1),
        "a": (near == 0) & (far == 2),
        "b": (near == 0) & (far == 3),
        "x": (near == 1) & (far == 1),
        "inner": near >= 1,
        "center": (near == 3) & (far == 3),
    }


def positions(rng: np.random.Generator, n: int) -> dict[str, np.ndarray]:
    """Made-up scored positions: legal moves and the engine's scores of them."""
    k = kinds()
    # how often each square is a legal move, and how often the best one when it is
    weight = np.ones(PASS)
    weight[k["corner"]] = 3.0
    weight[k["a"] | k["b"]] = 2.2
    weight[k["c"]] = 1.2
    weight[k["x"]] = 0.6
    weight[k["center"]] = 0.0
    legal = np.zeros((n, PASS + 1), bool)
    scores = np.zeros((n, PASS + 1), np.float32)
    p = weight / weight.sum()
    moves = rng.integers(3, 14, n)
    for i in range(n):
        squares = rng.choice(PASS, size=moves[i], replace=False, p=p)
        legal[i, squares] = True
        # a square's score: the engine's view of the position, less a loss that's
        # smaller on the squares more often best
        base = np.round(rng.normal(0, 12))
        loss = np.round(rng.exponential(6 / weight[squares]))
        # one in ten positions has a second best move as good as the best
        if rng.random() < 0.1 and moves[i] > 1:
            loss[np.argsort(loss)[:2]] = 0
        else:
            loss[np.argmin(loss)] = 0
        scores[i, squares] = base - loss
    return {"legal": legal, "scores": scores, "noise": rng.normal(size=n)}


def evaluate(
    pos: dict[str, np.ndarray], t: float, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """The made-up net at training progress t (0..1): on each position, whether its first
    choice is one of the best, and its value's squared error."""
    k = kinds()
    legal, scores = pos["legal"], pos["scores"]
    n = len(legal)
    masked = np.where(legal, scores, -np.inf)
    best_score = masked.max(1)
    best = masked == best_score[:, None]
    # the position's best square (the first of any tie), its kind of square
    square = np.argmax(best, axis=1)
    skill = 1 - np.exp(-3 * t)

    def bump(center: float, width: float) -> float:
        return float(np.exp(-(((t - center) / width) ** 2)))

    # how much easier than average each square's best move is to find, as training goes
    ease = np.zeros(PASS)
    ease[k["corner"]] = 1.2
    ease[k["x"]] = -1.6 + 1.5 * (1 / (1 + np.exp(-(t - 0.7) / 0.07)))
    ease[k["c"]] = -0.4
    ease[k["a"]] = 0.3 - 1.0 * bump(0.45, 0.1)
    ease[k["b"]] = 0.2 + 0.3 * skill
    ease += 0.25 * np.random.default_rng(1).normal(size=PASS)
    logit = -0.6 + 1.6 * skill + ease[square] - 0.5 * np.log(legal.sum(1) / 6)
    top1 = rng.random(n) < 1 / (1 + np.exp(-logit))
    # how hard each square's positions are to value
    murk = np.full(PASS, 1.0)
    murk[k["corner"]] = 0.75
    murk[k["c"]] = 1.0 + 0.7 * bump(0.5, 0.12)
    murk[k["x"]] = 1.25
    z = np.sign(best_score)
    v = np.tanh(
        (0.3 + 0.9 * skill) * z
        + murk[square] * (1.3 - 0.3 * skill) * pos["noise"]
        + 0.3 * rng.normal(size=n)
    )
    return top1, (v - z) ** 2


def stream_row(
    legal: np.ndarray, scores: np.ndarray, top1: np.ndarray, sq_err: np.ndarray
) -> seaglass.Row:
    """The `best_square` row best_square.js reads: sums per square, the pass left out."""
    sums = best_action_sums(legal, scores, top1, sq_err)
    return seaglass.Row(size=[SIZE, SIZE], **{k: v[:PASS] for k, v in sums.items()})


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--every", type=int, default=10)
    parser.add_argument("--positions", type=int, default=29000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    pos = positions(rng, args.positions)
    monitor = Monitor(
        project="widget-mock",
        name="best-square-mock",
        notes="made-up data for the By best square view; not a training run",
    )
    monitor.start(config={"mock": True, **vars(args)}, total=args.steps)
    for step in range(0, args.steps + 1, args.every):
        top1, sq_err = evaluate(pos, step / args.steps, rng)
        monitor.log(
            step,
            {
                "best_square": stream_row(pos["legal"], pos["scores"], top1, sq_err),
                "engine_value_mse": float(sq_err.mean()),
                "engine_top1": float(top1.mean()),
            },
        )
    monitor.finish()


if __name__ == "__main__":
    main()
