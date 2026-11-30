"""Build an explicit evaluation manifest from the released DR or VC data."""

import argparse
from pathlib import Path

from aeval.core import load_json, save_json


def build(args):
    root = args.data_root.resolve()
    records = []
    if args.task == "dr":
        data = load_json(root / "manifest.json")["records"]
        protocol = "dr-bbox"
        for sample in data:
            rows = [{"frame_idx": k["frame_idx"], "bbox_idx": i, "box": box}
                    for k in sample["bbox_annotations"] for i, box in enumerate(k["bboxes"])]
            records.append({"sample": sample["sample"], "content_id": sample["content_id"],
                            "gt_video": str(root / "processed" / sample["sample"] / "tgt_video.mp4"), "frames": rows})
    else:
        protocol = args.vc_protocol
        with (root / "evaluation_manifest.jsonl").open() as f:
            import json
            data = [json.loads(line) for line in f if line.strip()]
        selected_frames = args.frames or [20, 32, 48]
        if len(set(selected_frames)) != len(selected_frames):
            raise ValueError("Duplicate frame indices")
        for sample in data:
            available = {f["frame_idx"]: f for f in sample["frames"]}
            if set(selected_frames) - set(available):
                raise ValueError(f"Frames unavailable for {sample['category']}")
            rows = [{"frame_idx": i, "bbox_idx": 0,
                     "box_xyxy": available[i]["bbox_xyxy_5pct_padding"]} for i in selected_frames]
            records.append({"sample": sample["category"], "gt_video": str(root / sample["gt_video"]), "frames": rows})
    if args.samples:
        missing = set(args.samples) - {r["sample"] for r in records}
        if missing:
            raise ValueError(f"Unknown samples: {sorted(missing)}")
        records = [r for r in records if r["sample"] in args.samples]
    for r in records:
        r["prediction"] = str(args.pred_root.resolve() / args.pattern.format(sample=r["sample"], model=args.model, setting=args.setting))
        if args.gt_frames:
            for frame in r["frames"]:
                frame["gt_image"] = str(Path(args.gt_frames.format(sample=r["sample"], frame=frame["frame_idx"])).resolve())
    return {"schema_version": 1, "task": args.task, "model": args.model, "setting": args.setting,
            "protocol": protocol, "expected_frames": 49,
            "reference_variant": args.reference_variant, "records": records}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", choices=["dr", "vc"], required=True)
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--pred-root", type=Path, required=True)
    p.add_argument("--pattern", default="{sample}.mp4", help="Relative prediction path; fields: sample, model, setting")
    p.add_argument("--model", required=True)
    p.add_argument("--setting", choices=["canonical", "oracle"], required=True)
    p.add_argument("--reference-variant", required=True, help="E.g. paper, legacy, or another explicit conditioning label")
    p.add_argument("--vc-protocol", choices=["vc-center480", "vc-object5pct"], default="vc-center480")
    p.add_argument("--frames", nargs="+", type=int, help="Zero-based VC frames; default: 20 32 48")
    p.add_argument("--samples", nargs="+")
    p.add_argument("--gt-frames", help="Optional frozen GT image path template, e.g. /data/{sample}/gt_frames/frame_{frame:02d}.jpg")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.task == "dr" and args.frames:
        p.error("DR evaluates annotated keyframes, not --frames")
    manifest = build(args)
    save_json(args.output, manifest)
    print(f"Wrote {len(manifest['records'])} samples to {args.output}")


if __name__ == "__main__":
    main()
