"""Compare native/free sampling, then exercise DR and VC on one sample each."""

import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [
    str(ROOT),
    str(ROOT / "Phantom"),
    str(ROOT / "VACE"),
    str(ROOT / "Wan2.1"),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["phantom", "vace"], required=True)
    parser.add_argument(
        "--phantom_task", choices=["s2v-1.3B", "s2v-14B"], default="s2v-1.3B"
    )
    parser.add_argument("--ckpt_dir", type=Path, required=True)
    parser.add_argument("--phantom_ckpt", type=Path)
    parser.add_argument("--dr_sample", type=Path, required=True)
    parser.add_argument("--vc_sample", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device_id", type=int, default=0)
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--dit_dtype", choices=["native", "bfloat16"], default="native")
    args = parser.parse_args()
    import torch
    from anchored.media import load_references, load_video, load_warps

    torch.set_num_threads(4)
    torch.manual_seed(42)
    args.output.mkdir(parents=True, exist_ok=True)
    refs = [args.dr_sample / f"main_{i}.jpg" for i in range(3)]
    metadata = json.loads((args.dr_sample / "metadata.json").read_text())
    prompt = metadata["caption"]
    target = load_video(args.dr_sample / "tgt_video.mp4", 49, (832, 480))
    warps, masks = load_warps(
        args.vc_sample / "warp", args.vc_sample / "mask", 49, (832, 480)
    )
    started = time.time()
    if args.model == "phantom":
        if args.phantom_ckpt is None:
            parser.error("--phantom_ckpt is required for Phantom")
        from phantom_wan.anchored_s2v import PhantomAnchored
        from phantom_wan.subject2video import Phantom_Wan_S2V
        from phantom_wan.configs import WAN_CONFIGS
        from phantom_wan.utils.utils import cache_video

        model = PhantomAnchored(
            WAN_CONFIGS[args.phantom_task],
            str(args.ckpt_dir),
            str(args.phantom_ckpt),
            device_id=args.device_id,
            t5_cpu=True,
            weight_dtype=torch.bfloat16 if args.dit_dtype == "bfloat16" else None,
        )
        prepared = load_references(refs, (832, 480))

        def native():
            return Phantom_Wan_S2V.generate(
                model,
                prompt,
                prepared,
                size=(832, 480),
                frame_num=49,
                sampling_steps=args.steps,
                seed=42,
                shift=5.0,
            )

        def generate(**kwargs):
            return model.generate(
                prompt,
                prepared,
                size=(832, 480),
                frame_num=49,
                sampling_steps=args.steps,
                seed=42,
                **kwargs,
            )

    else:
        from vace.models.wan.anchored_vace import WanVaceAnchored
        from vace.models.wan.wan_vace import WanVace
        from vace.models.wan.configs import WAN_CONFIGS
        from wan.utils.utils import cache_video

        model = WanVaceAnchored(
            WAN_CONFIGS["vace-14B"],
            str(args.ckpt_dir),
            device_id=args.device_id,
            t5_cpu=True,
            weight_dtype=torch.bfloat16 if args.dit_dtype == "bfloat16" else None,
        )

        def native():
            frames, mask, images = model.prepare_source(
                [None], [None], [[str(p) for p in refs]], 49, (832, 480), model.device
            )
            return WanVace.generate(
                model,
                prompt,
                frames,
                mask,
                images,
                size=(832, 480),
                frame_num=49,
                sampling_steps=args.steps,
                seed=42,
                shift=16.0,
            )

        def generate(**kwargs):
            return model.generate(
                prompt,
                refs,
                size=(832, 480),
                frame_num=49,
                sampling_steps=args.steps,
                seed=42,
                **kwargs,
            )

    result = dict(
        model=args.model,
        torch=torch.__version__,
        cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(args.device_id),
        steps=args.steps,
        frame_count=49,
        size=[832, 480],
        checks={},
        publication_quality=False,
        dit_dtype=args.dit_dtype,
        phantom_task=args.phantom_task if args.model == "phantom" else None,
    )

    def save(name, video):
        if list(video.shape) != [3, 49, 480, 832] or not bool(
            torch.isfinite(video).all()
        ):
            raise ValueError((name, video.shape))
        stats = dict(
            shape=list(video.shape),
            min=float(video.min()),
            max=float(video.max()),
            std=float(video.float().std()),
        )
        if stats["std"] < 1e-3:
            raise ValueError(f"Degenerate output: {name}")
        saved = cache_video(
            video[None],
            str(args.output / f"{name}.mp4"),
            fps=16,
            nrow=1,
            normalize=True,
            value_range=(-1, 1),
        )
        if saved is None:
            raise RuntimeError("Video encoding failed")
        result["checks"][name] = stats
        (args.output / "partial_results.json").write_text(
            json.dumps(result, indent=2) + "\n"
        )
        print(name, stats, flush=True)

    baseline = native().cpu()
    save("native_free", baseline)
    new = generate().cpu()
    save("new_free", new)
    error = (baseline - new).abs()
    result["native_equivalence"] = dict(
        maximum_absolute_error=float(error.max()),
        mean_absolute_error=float(error.float().mean()),
    )
    if error.max() > 1e-4:
        raise ValueError(f'Native sampler mismatch: {result["native_equivalence"]}')
    del baseline, new, error
    save("dr", generate(target_video=target).cpu())
    result["dr_sampling"] = model.last_sampling_info
    vc_refs = [
        args.vc_sample / "refs" / name
        for name in ["main_near_0.png", "main_near_1.png", "main_far.png"]
    ]
    if args.model == "phantom":
        prepared = load_references(vc_refs, (832, 480))
    else:
        refs = vc_refs
    vc_metadata = json.loads((args.vc_sample / "meta.json").read_text())
    prompt = (
        f'A {vc_metadata["category"].replace("_", " ")} in a pure white background.'
    )
    save(
        "vc", generate(warp_video=warps, warp_mask=masks, guide_steps=args.steps).cpu()
    )
    result["vc_sampling"] = model.last_sampling_info
    result["elapsed_seconds"] = time.time() - started
    result["peak_memory_bytes"] = torch.cuda.max_memory_allocated(args.device_id)
    result["status"] = "passed"
    (args.output / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    print("PASS", json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
