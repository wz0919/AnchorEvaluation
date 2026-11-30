"""Run real embedding metrics on a small DR/VC subset and a nonidentical-image control."""

import argparse
import copy
from pathlib import Path
import sys

from PIL import ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aeval.core import crop_pair, load_json, save_json
from aeval.media import read_frames
from aeval.metrics import Metrics
from evaluate import run
from summarize import summarize


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dr-manifest", required=True)
    p.add_argument("--vc-manifest", required=True)
    p.add_argument("--dino-repo", required=True)
    p.add_argument("--dino-weights", required=True)
    p.add_argument("--gme-path", required=True)
    p.add_argument("--clip-path", required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--vc-prediction", help="Optional real generated video for the selected VC sample")
    p.add_argument("--output", required=True)
    args = p.parse_args()
    if Path(args.output).exists():
        p.error("Output already exists")
    metrics = Metrics(["dino", "gme", "clip", "psnr"], args.device, args.dino_repo,
                      args.dino_weights, args.gme_path, args.clip_path)
    report, runs = {"status": "passed", "metric_config": metrics.info, "cases": []}, []
    for path in (args.dr_manifest, args.vc_manifest):
        manifest = load_json(path)
        manifest["records"] = manifest["records"][:1]
        if manifest["task"] == "dr":
            manifest["records"][0]["frames"] = manifest["records"][0]["frames"][:2]
        result = run(manifest, metrics)
        for name in ("dino", "gme", "clip"):
            if abs(result["summary"][name] - 1) > .002:
                raise AssertionError(f"Identity test failed: {name}")
        r = manifest["records"][0]
        frame = r["frames"][0]
        idx = frame["frame_idx"]
        gt = read_frames(r["gt_video"], [idx])[idx]
        a, b = crop_pair(ImageOps.invert(gt), gt, frame, manifest["protocol"])
        different = metrics.score(a, b, manifest["protocol"])
        if abs(different["score"] - result["summary"]["score"]) < .001:
            raise AssertionError("Nonidentical control did not change the main score")
        report["cases"].append({"task": manifest["task"], "identity": result, "inverted_image_control": different})
        if manifest["task"] == "vc" and args.vc_prediction:
            generated = copy.deepcopy(manifest)
            generated["model"] = "generated-video-smoke-test"
            generated["records"][0]["prediction"] = str(Path(args.vc_prediction).resolve())
            report["generated_video"] = run(generated, metrics)
        runs.append(result)
        oracle = copy.deepcopy(result)
        oracle["setting"] = "oracle"
        runs.append(oracle)
    report["identity_summary"] = summarize(runs)
    if abs(report["identity_summary"]["models"][0]["copying_gain"]) > 1e-12:
        raise AssertionError("Identical canonical/oracle inputs must have zero gain")
    report["scope"] = "Real pretrained models; identity/inverted-image controls, not a benchmark rerun. Oracle result is cloned only to test summary arithmetic."
    save_json(args.output, report)


if __name__ == "__main__":
    main()
