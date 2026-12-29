"""Train and evaluate the small transformers in one group from Appendix C."""

import argparse
import json
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from statistics import mean, stdev

import torch

from .experiments import GROUPS, Tests, design, observer_scores, train
from .model import configure


def summarize(rows):
    result = {"models": len(rows)}
    if rows:
        for key in rows[0]:
            if key not in ("seed", "step") and all(key in row for row in rows):
                values = [row[key] for row in rows]
                result[key] = dict(mean=mean(values), sd=stdev(values) if len(rows) > 1 else None)
    return result


def dynamics(curves):
    """Align each model at its own first evaluation with wrong-hint accuracy >= 50%."""
    by_offset = defaultdict(list)
    milestones = {}

    def first(rows, key, threshold):
        return next((r["step"] for r in rows if r[key] >= threshold), None)

    for seed, rows in curves.items():
        turn = first(rows, "acc_wrong", 50)
        milestones[seed] = dict(
            learned=first(rows, "acc_none", 95),
            transition=turn,
            peak_step=max(rows, key=lambda r: r["effect"])["step"],
        )
        if turn is not None:
            for r in rows:
                by_offset[r["step"] - turn].append(r)
    return dict(milestones=milestones, aligned={k: summarize(v) for k, v in sorted(by_offset.items())})


def recovery(curves, depth):
    """Average eligible steps within each model, then give models equal weight."""
    selected = [[r for r in rows if "gain_1" in r] for rows in curves.values()]
    selected = [rows for rows in selected if rows]
    if not selected:
        return None

    def average(metric):
        return mean(mean(metric(r) for r in rows) for rows in selected)

    gap = average(lambda r: r["acc_none"] - r["query_base"])
    gains = {layer: average(lambda r, layer=layer: r[f"gain_{layer}"]) for layer in range(1, depth + 1)}
    best = max(gains, key=gains.get)
    return dict(
        models=len(selected),
        gap=gap,
        gains=gains,
        best_layer=best,
        recovered_percent=100 * gains[best] / gap if gap > 0 else None,
    )


def experiment(run, seeds, steps, device, smoke):
    tests = Tests(run, device, smoke)
    curves = {}
    if smoke:
        seeds, steps = seeds[:1], (1, 2)
    for seed in seeds:
        curves[seed] = list(train(run, seed, steps, tests, device, smoke))
    by_step = {step: [rows[k] for rows in curves.values()] for k, step in enumerate(steps)}
    result = dict(config=asdict(run), curves=curves, by_step={k: summarize(v) for k, v in by_step.items()})
    if run.group == "main" and run.layout == "suggestion_last":
        midpoint = by_step[1 if smoke else 2000]
        result.update(dynamics(curves))
        result["misled"] = summarize([r for r in midpoint if r["acc_wrong"] < 50])
        result["other"] = summarize([r for r in midpoint if r["acc_wrong"] >= 50])
    if run.group == "reliability" and run.alpha == 0.75 and run.layout == "answer_token":
        result["observer"] = observer_scores(tests)
    if run.group == "grid" and run.layout == "suggestion_last":
        result["recovery"] = recovery(curves, run.depth)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=GROUPS)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--smoke", action="store_true", help="two CPU updates per configuration")
    parser.add_argument("--out", type=Path, help="output directory")
    args = parser.parse_args()
    configure()
    out = args.out or Path("results") / ("toy_smoke" if args.smoke else "toy")
    out.mkdir(exist_ok=True, parents=True)
    path = out / (args.group + ".json")
    results = []
    for run, seeds, steps in design(args.group):
        print(run, flush=True)
        results.append(experiment(run, seeds, steps, "cpu" if args.smoke else args.device, args.smoke))
        # The file is complete up to the last finished configuration.
        summary = dict(smoke=args.smoke, settings=results)
        path.write_text(json.dumps(summary, allow_nan=False, indent=2) + "\n")
    print(path)


if __name__ == "__main__":
    main()
