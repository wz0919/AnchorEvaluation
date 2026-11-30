from pathlib import Path
import numpy as np
from PIL import Image, ImageOps


def load_references(paths, size):
    images = []
    for path in paths:
        with Image.open(path) as image:
            images.append(
                ImageOps.pad(
                    image.convert("RGB"),
                    size,
                    method=Image.Resampling.LANCZOS,
                    color="white",
                )
            )
    if not images:
        raise ValueError("At least one reference image is required")
    return images


def load_video(path, frame_num, size):
    import cv2
    import torch

    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    cap.release()
    if not frames:
        raise ValueError(f"Empty or unreadable video: {path}")
    indices = np.rint(np.linspace(0, len(frames) - 1, frame_num)).astype(int)
    pixels = np.stack(
        [
            np.array(Image.fromarray(frames[i]).resize(size, Image.Resampling.BICUBIC))
            for i in indices
        ]
    )
    return torch.from_numpy(pixels).permute(3, 0, 1, 2).float().div_(127.5).sub_(1)


def load_warps(warp_dir, mask_dir, frame_num, size, mask_cap=0.95, edge_width=15):
    import torch
    from scipy.ndimage import distance_transform_edt
    import torch.nn.functional as F

    if not 0 < mask_cap <= 1 or edge_width < 0:
        raise ValueError("Invalid mask parameters")
    images = []
    masks = []
    for i in range(frame_num):
        with Image.open(Path(warp_dir) / f"{i:03d}.png") as image:
            images.append(np.array(image.convert("RGB")))
        with Image.open(Path(mask_dir) / f"{i:03d}.png") as image:
            mask = np.array(image.convert("L")) > 127
        soft = mask.astype(np.float32)
        if edge_width:
            distance = distance_transform_edt(mask)
            boundary = mask & (distance <= edge_width)
            soft[boundary] = np.sin(
                np.pi / 2 * np.clip(distance[boundary] / edge_width, 0, 1)
            )
        masks.append(np.clip(soft, 0, mask_cap))
    pixels = (
        torch.from_numpy(np.stack(images))
        .permute(0, 3, 1, 2)
        .float()
        .div_(127.5)
        .sub_(1)
    )
    mask_tensor = torch.from_numpy(np.stack(masks))[:, None].float()
    target = (size[1], size[0])
    pixels = F.interpolate(
        pixels, size=target, mode="bilinear", align_corners=False
    ).permute(1, 0, 2, 3)
    mask_tensor = F.interpolate(
        mask_tensor, size=target, mode="bilinear", align_corners=False
    ).permute(1, 0, 2, 3)
    return pixels, mask_tensor


def validate_sampling(frame_num, size, steps, guide_steps):
    if frame_num < 1 or (frame_num - 1) % 4:
        raise ValueError("frame_num must be 4n+1")
    if steps < 1:
        raise ValueError("sample_steps must be positive")
    if any(n < 16 or n % 16 for n in size):
        raise ValueError("Image dimensions must be positive multiples of 16")
    if guide_steps is not None and not 0 <= guide_steps <= steps:
        raise ValueError("guide_steps must be in [0,sample_steps]")
