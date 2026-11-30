"""Phantom free generation, degradation-recovery, and viewpoint control."""

import argparse
import json
import logging
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=["s2v-1.3B", "s2v-14B"], default="s2v-1.3B")
    parser.add_argument("--ckpt_dir", type=Path, required=True)
    parser.add_argument("--phantom_ckpt", type=Path, required=True)
    parser.add_argument("--ref_images", nargs="+", type=Path, required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--save_file", type=Path, required=True)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--target_video", type=Path)
    group.add_argument("--warp_dir", type=Path)
    parser.add_argument("--mask_dir", type=Path)
    parser.add_argument("--size", default="832*480")
    parser.add_argument("--frame_num", type=int, default=49)
    parser.add_argument("--sample_steps", type=int, default=50)
    parser.add_argument("--sample_shift", type=float, default=5.0)
    parser.add_argument("--guide_scale_img", type=float, default=5.0)
    parser.add_argument("--guide_scale_text", type=float, default=7.5)
    parser.add_argument("--noise_level", type=float, default=0.972)
    parser.add_argument(
        "--start_step",
        type=int,
        help="Use the legacy discrete scheduler step instead of exact noise_level",
    )
    parser.add_argument("--guide_steps", type=int)
    parser.add_argument("--dsg_omega", type=float, default=1.8)
    parser.add_argument("--dsg_norm", choices=["global", "channel"], default="global")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device_id", type=int, default=0)
    parser.add_argument("--t5_cpu", action="store_true")
    parser.add_argument(
        "--dit_dtype",
        choices=["native", "bfloat16"],
        default="native",
        help="Optional BF16 DiT weights; native preserves the original loading dtype",
    )
    parser.add_argument("--no_offload", action="store_true")
    parser.add_argument("--check_inputs", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    from anchored.media import (
        load_references,
        load_video,
        load_warps,
        validate_sampling,
    )

    size = tuple(map(int, args.size.split("*")))
    if len(size) != 2:
        raise ValueError("size must be WIDTH*HEIGHT")
    validate_sampling(args.frame_num, size, args.sample_steps, args.guide_steps)
    if args.seed < 0 or not args.sample_shift > 0:
        raise ValueError("Use a nonnegative seed and a positive sample_shift")
    if args.start_step is not None and not args.target_video:
        raise ValueError("--start_step is only used with --target_video")
    if args.target_video and args.guide_steps is not None:
        raise ValueError(
            "--guide_steps is VC-only; DR uses --noise_level or --start_step"
        )
    if args.target_video and args.start_step is None and not 0 < args.noise_level < 1:
        raise ValueError("--noise_level must be strictly between zero and one")
    for path in [args.ckpt_dir, args.phantom_ckpt, *args.ref_images]:
        if not path.exists():
            raise FileNotFoundError(path)
    if args.task == "s2v-14B":
        index_file = args.phantom_ckpt / "Phantom_Wan_14B.safetensors.index.json"
        index = json.loads(index_file.read_text())
        for name in set(index["weight_map"].values()):
            if not (args.phantom_ckpt / name).is_file():
                raise FileNotFoundError(args.phantom_ckpt / name)
    elif not args.phantom_ckpt.is_file() or args.phantom_ckpt.suffix != ".pth":
        raise ValueError("s2v-1.3B expects the native Phantom-Wan-1.3B .pth checkpoint")
    if (
        args.save_file.exists() or args.save_file.with_suffix(".json").exists()
    ) and not args.overwrite:
        raise FileExistsError(args.save_file)
    if args.warp_dir and not args.mask_dir:
        raise ValueError("--warp_dir requires --mask_dir")
    if args.mask_dir and not args.warp_dir:
        raise ValueError("--mask_dir requires --warp_dir")
    refs = load_references(args.ref_images, size)
    target = (
        load_video(args.target_video, args.frame_num, size)
        if args.target_video
        else None
    )
    warps, masks = (
        load_warps(args.warp_dir, args.mask_dir, args.frame_num, size)
        if args.warp_dir
        else (None, None)
    )
    if args.check_inputs:
        print(
            json.dumps(
                {
                    "references": len(refs),
                    "target_shape": list(target.shape) if target is not None else None,
                    "warp_shape": list(warps.shape) if warps is not None else None,
                }
            )
        )
        return
    import torch
    from phantom_wan.anchored_s2v import PhantomAnchored
    from phantom_wan.configs import WAN_CONFIGS
    from phantom_wan.utils.utils import cache_video

    torch.manual_seed(args.seed)
    model = PhantomAnchored(
        WAN_CONFIGS[args.task],
        str(args.ckpt_dir),
        str(args.phantom_ckpt),
        device_id=args.device_id,
        t5_cpu=args.t5_cpu,
        weight_dtype=torch.bfloat16 if args.dit_dtype == "bfloat16" else None,
    )
    video = model.generate(
        args.prompt,
        refs,
        size=size,
        frame_num=args.frame_num,
        sampling_steps=args.sample_steps,
        shift=args.sample_shift,
        seed=args.seed,
        guide_scale_img=args.guide_scale_img,
        guide_scale_text=args.guide_scale_text,
        target_video=target,
        warp_video=warps,
        warp_mask=masks,
        noise_level=args.noise_level,
        start_step=args.start_step,
        guide_steps=args.guide_steps,
        dsg_omega=args.dsg_omega,
        dsg_norm=args.dsg_norm,
        offload_model=not args.no_offload,
    )
    args.save_file.parent.mkdir(parents=True, exist_ok=True)
    saved = cache_video(
        video[None],
        save_file=str(args.save_file),
        fps=WAN_CONFIGS[args.task].sample_fps,
        nrow=1,
        normalize=True,
        value_range=(-1, 1),
    )
    if (
        saved is None
        or not args.save_file.is_file()
        or args.save_file.stat().st_size == 0
    ):
        raise RuntimeError(f"Video encoding failed: {args.save_file}")
    metadata = {
        "arguments": {
            k: (
                str(v)
                if isinstance(v, Path)
                else [str(x) for x in v] if isinstance(v, list) else v
            )
            for k, v in vars(args).items()
        },
        "sampling": model.last_sampling_info,
        "output_shape": list(video.shape),
    }
    args.save_file.with_suffix(".json").write_text(
        json.dumps(metadata, indent=2) + "\n"
    )
    logging.info("Saved %s", args.save_file)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    main()
