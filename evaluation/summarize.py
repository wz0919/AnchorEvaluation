"""Summarize matched canonical/oracle runs without rounding intermediate scores."""

import argparse
import math
from statistics import mean

from aeval.core import correlations, digest, load_json, save_json


def compatibility(run):
    config = dict(run["metric_config"])
    config.pop("device", None)
    return digest({"task": run["task"], "protocol": run["protocol"], "reference_variant": run["reference_variant"],
                   "metrics": config, "targets": sorted((s["sample"], s["target_signature"]) for s in run["samples"])})


def summarize(runs, external=None, metric="score"):
    indexed, task_protocols = {}, {}
    for run in runs:
        if run.get("status") != "complete":
            raise ValueError("Incomplete/failed results cannot be summarized")
        key = run["model"], run["task"], run["setting"]
        if key in indexed:
            raise ValueError(f"Duplicate run: {key}")
        if metric not in run["summary"]:
            raise ValueError(f"Metric {metric} missing from {key}")
        sig = compatibility(run)
        if run["task"] in task_protocols and task_protocols[run["task"]] != sig:
            raise ValueError(f"Incompatible samples, targets, protocols, reference variants or metric configuration for {run['task']}")
        task_protocols[run["task"]] = sig
        indexed[key] = run
    models = sorted({k[0] for k in indexed})
    tasks = sorted({k[1] for k in indexed})
    if not models:
        raise ValueError("No results")
    rows = []
    for model in models:
        row = {"model": model, "tasks": {}}
        for task in tasks:
            pair = []
            for setting in ("canonical", "oracle"):
                key = model, task, setting
                if key not in indexed:
                    raise ValueError(f"Missing matched run: {key}")
                pair.append(indexed[key]["summary"][metric])
            can, ora = map(float, pair)
            if not all(math.isfinite(v) for v in (can, ora)):
                raise ValueError("Non-finite scores cannot be ranked or correlated")
            row["tasks"][task] = {"canonical": can, "oracle": ora, "copying_gain": ora - can}
        for field in ("canonical", "oracle", "copying_gain"):
            row[field] = mean(row["tasks"][t][field] for t in tasks)
        rows.append(row)
    result = {"metric": metric, "tasks": tasks, "task_weighting": "equal", "models": rows,
              "rankings": {field: [r["model"] for r in sorted(rows, key=lambda r: (-r[field], r["model"]))]
                           for field in ("canonical", "oracle", "copying_gain")}}
    if external is not None:
        if set(external) != set(models):
            raise ValueError("External scores must contain exactly the same model IDs")
        x = [float(external[m]) for m in models]
        result["external_correlations"] = {field: correlations(x, [r[field] for r in rows])
                                           for field in ("canonical", "oracle", "copying_gain")}
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("results", nargs="+")
    p.add_argument("--metric", choices=["score", "dino", "gme", "clip", "psnr"], default="score")
    p.add_argument("--external-scores", help="JSON mapping exact model IDs to conventional or Nexus scores")
    p.add_argument("--output", required=True)
    args = p.parse_args()
    result = summarize([load_json(f) for f in args.results], load_json(args.external_scores) if args.external_scores else None, args.metric)
    save_json(args.output, result)
    for row in result["models"]:
        print(f"{row['model']}: canonical={row['canonical']:.6f} oracle={row['oracle']:.6f} gain={row['copying_gain']:.6f}")


if __name__ == "__main__":
    main()
