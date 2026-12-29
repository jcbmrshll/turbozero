"""Scores train.py checkpoints on an engine-labelled set (see engine_set.py): the raw network, no
search, against an engine's scores of every legal move.

    uv run examples/othello/score_engine_set.py runs/othello/49.eqx runs/othello/99.eqx \\
        --net resnet:10x128,pool_every=3,heads=pooled

Prints each checkpoint's metrics: engine_*, over all the positions, as training validates them,
and filtered_engine_*, over those between the XOT opening and the exact solver; each overall and by game
phase (and with --by-source, by where the positions came from; see
`core.training.validation.scored_position_metrics`); with --out, also appends them to a
.jsonl file.
"""

import argparse
import json
from pathlib import Path

from engine_set import DEFAULT_PATH, MARGIN_BUCKETS, EngineSet
from game import (
    DEFAULT_NET,
    PLAY_PRIOR_TEMPERATURE,
    SCORE_THRESHOLDS,
    load_checkpoint,
)

from core.training.validation import METRICS, ScoredPositionsValidator


def main():
    parser = argparse.ArgumentParser(
        description="Scores checkpoints on an engine-labelled set of positions."
    )
    parser.add_argument("checkpoints", nargs="+", help="checkpoints saved by train.py")
    parser.add_argument(
        "--net",
        default=DEFAULT_NET,
        help="the checkpoints' network, as train.py's --net"
        " (resnet:6x128 for a run trained with the old default)",
    )
    parser.add_argument(
        "--set", default=str(DEFAULT_PATH), help="the engine-labelled set"
    )
    parser.add_argument(
        "--dtype", default="float32", help="dtype the network computes in"
    )
    parser.add_argument(
        "--by-source",
        action="store_true",
        help="also report each source of the set's positions",
    )
    parser.add_argument("--out", default=None, help="append the results to this .jsonl")
    args = parser.parse_args()

    if not Path(args.set).exists():
        parser.error(
            f"no engine-labelled set at {args.set}: build one with label_positions.py"
        )
    engine_set = EngineSet.load(args.set)
    validators = None
    for path in args.checkpoints:
        network, params = load_checkpoint(path, args.net, args.dtype)
        if validators is None:
            has_score = getattr(network, "score_bins", None) is not None
            validators = [
                ScoredPositionsValidator(
                    engine_set.scored_positions(args.by_source, filtered),
                    network,
                    name=name,
                    prior_temperature=PLAY_PRIOR_TEMPERATURE,
                    score_thresholds=SCORE_THRESHOLDS,
                    child_positions=(
                        engine_set.child_positions(args.by_source, filtered)
                        if has_score
                        else None
                    ),
                    margin_buckets=MARGIN_BUCKETS,
                )
                for name, filtered in (("engine", False), ("filtered_engine", True))
            ]
        print(
            f"{path} ({len(engine_set)} positions, scored by "
            f"{', '.join(engine_set.labeller_names)})"
        )
        metrics = {}
        for validator in validators:
            scored = {k: float(v) for k, v in validator(params).items()}
            metrics.update(scored)
            print(f"  {validator.name} ({validator.num_positions} positions)")
            for group in validator.group_names:
                suffix = "" if group == "all" else f"_{group}"
                values = "  ".join(
                    f"{m} {scored[f'{validator.name}_{m}{suffix}']:.4f}"
                    for m in METRICS
                )
                print(f"  {group:>24}: {values}")
            for name in sorted(
                k for k in scored if "_exact_" in k or "margin_mae" in k
            ):
                print(f"  {name}: {scored[name]:.4f}")
        if args.out:
            with open(args.out, "a") as f:
                f.write(
                    json.dumps({"checkpoint": path, "net": args.net, **metrics}) + "\n"
                )


if __name__ == "__main__":
    main()
