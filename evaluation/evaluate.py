"""Score generated videos against an explicit, checked evaluation manifest."""

import argparse
import sys
from pathlib import Path

from aeval.core import crop_pair, digest, file_hash, load_json, save_json, score_mean, temporal_score
from aeval.media import image, read_frames


def validate(manifest):
    if manifest.get("schema_version") != 1 or manifest.get("task") not in ("dr", "vc"):
        raise ValueError("Unsupported manifest")
    allowed = {"dr": ["dr-bbox"], "vc": ["vc-center480", "vc-object5pct"]}
    if manifest["protocol"] not in allowed[manifest["task"]]:
        raise ValueError("Task/protocol mismatch")
    if manifest.get("setting") not in ("canonical", "oracle") or not manifest.get("model") or not manifest.get("reference_variant"):
        raise ValueError("Missing model, setting or reference variant")
    records = manifest["records"]
    if not records or len({r["sample"] for r in records}) != len(records):
        raise ValueError("Empty manifest or duplicate sample IDs")
    for r in records:
        units = [(f["frame_idx"], f["bbox_idx"]) for f in r["frames"]]
        if not units or len(set(units)) != len(units):
            raise ValueError(f"Empty or duplicate scoring units: {r['sample']}")
        for index, _ in units:
            if type(index) is not int or not 0 <= index < manifest["expected_frames"]:
                raise ValueError(f"Invalid frame: {index}")
        paths = [r["prediction"]] + ([r["gt_video"]] if any("gt_image" not in f for f in r["frames"]) else [])
        paths += [f["gt_image"] for f in r["frames"] if "gt_image" in f]
        for path in paths:
            if not Path(path).is_file():
                raise FileNotFoundError(path)


def run(manifest, metrics):
    validate(manifest)
    samples = []
    for i, r in enumerate(manifest["records"]):
        pred = read_frames(r["prediction"], [f["frame_idx"] for f in r["frames"]], manifest["expected_frames"])
        gt_indices = [f["frame_idx"] for f in r["frames"] if "gt_image" not in f]
        gt = read_frames(r["gt_video"], gt_indices, manifest["expected_frames"]) if gt_indices else {}
        targets = {p: file_hash(p) for p in set([f["gt_image"] for f in r["frames"] if "gt_image" in f])}
        gt_hash = file_hash(r["gt_video"]) if gt_indices else None
        units = []
        target_units = []
        for frame in r["frames"]:
            idx = frame["frame_idx"]
            target = image(frame["gt_image"]) if "gt_image" in frame else gt[idx]
            a, b = crop_pair(pred[idx], target, frame, manifest["protocol"])
            values = metrics.score(a, b, manifest["protocol"])
            units.append({"frame_idx": idx, "bbox_idx": frame["bbox_idx"], "metrics": values})
            target_units.append({k: v for k, v in frame.items() if k != "gt_image"} |
                                {"target_sha256": targets[frame["gt_image"]] if "gt_image" in frame else gt_hash})
        sample_scores = {key: score_mean([u["metrics"][key] for u in units]) for key in units[0]["metrics"]}
        samples.append({"sample": r["sample"], "target_signature": digest(target_units),
                        "prediction_sha256": file_hash(r["prediction"]), "units": units, "metrics": sample_scores})
        print(f"[{i + 1}/{len(manifest['records'])}] {r['sample']}: {sample_scores}", flush=True)
    summary = {key: score_mean([s["metrics"][key] for s in samples]) for key in samples[0]["metrics"]}
    result = {"schema_version": 1, "status": "complete", "manifest_sha256": digest(manifest),
            "task": manifest["task"], "model": manifest["model"], "setting": manifest["setting"],
            "protocol": manifest["protocol"], "reference_variant": manifest["reference_variant"],
            "metric_config": metrics.info, "n_samples": len(samples), "samples": samples, "summary": summary,
            "aggregation": "equal bbox/keyframe cells within each sample; equal samples within each task"}
    if manifest["task"] == "vc" and "score" in summary:
        frame_sets = [{u["frame_idx"] for u in s["units"]} for s in samples]
        if all({20, 32, 48}.issubset(frames) for frames in frame_sets):
            per_frame = {i: score_mean([score_mean([u["metrics"]["score"] for u in s["units"] if u["frame_idx"] == i])
                                       for s in samples]) for i in (20, 32, 48)}
            result["temporal"] = temporal_score(per_frame)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--output", type=Path)
    p.add_argument("--check-only", action="store_true", help="Decode and validate all selected frames/crops without loading metric models")
    p.add_argument("--metrics", nargs="+", choices=["dino", "gme", "clip", "psnr"], default=["dino", "gme", "psnr"])
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--dino-repo", type=Path)
    p.add_argument("--dino-weights", type=Path)
    p.add_argument("--gme-path", type=Path)
    p.add_argument("--clip-path", type=Path)
    args = p.parse_args()
    if not args.check_only and not args.output:
        p.error("--output is required")
    if args.output and args.output.exists():
        p.error("Output already exists; choose a new result path")
    if len(set(args.metrics)) != len(args.metrics):
        p.error("Duplicate metrics")
    manifest = load_json(args.manifest)
    try:
        validate(manifest)
        from aeval.metrics import Metrics
        metrics = Metrics(["psnr"] if args.check_only else args.metrics, args.device,
                          args.dino_repo, args.dino_weights, args.gme_path, args.clip_path)
        result = run(manifest, metrics)
        if args.check_only:
            print(f"Validated {result['n_samples']} complete samples; no embedding metrics evaluated.")
        else:
            save_json(args.output, result)
    except Exception as error:
        print(f"Evaluation failed: {error}", file=sys.stderr)
        if args.output and not args.output.exists():
            save_json(args.output, {"status": "failed", "error": str(error), "manifest_sha256": digest(manifest)})
        raise SystemExit(1)


if __name__ == "__main__":
    main()
