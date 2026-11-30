import hashlib
import json
import math
from pathlib import Path
from statistics import mean

import numpy as np
from PIL import Image


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write("\n")


def load_json(path):
    with open(path) as f:
        return json.load(f)


def center_crop(image, size=480):
    w, h = image.size
    side = min(size, w, h)
    left, top = (w - side) // 2, (h - side) // 2
    return image.crop((left, top, left + side, top + side))


def bbox_crop(image, box):
    x, y, w, h = (float(box[k]) for k in ("x", "y", "w", "h"))
    if not all(math.isfinite(v) for v in (x, y, w, h)):
        raise ValueError("Non-finite bbox")
    if x < 0 or y < 0 or w <= 0 or h <= 0 or x + w > 1.000001 or y + h > 1.000001:
        raise ValueError(f"Invalid normalized bbox: {box}")
    width, height = image.size
    x1, y1 = round(x * width), round(y * height)
    x2, y2 = round((x + w) * width), round((y + h) * height)
    x1, y1 = min(width - 1, x1), min(height - 1, y1)
    return image.crop((x1, y1, max(x1 + 1, min(width, x2)), max(y1 + 1, min(height, y2))))


def letterbox(image, size=224):
    w, h = image.size
    scale = size / max(w, h)
    resized = image.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.Resampling.BICUBIC)
    canvas = Image.new("RGB", (size, size), (128, 128, 128))
    canvas.paste(resized, ((size - resized.width) // 2, (size - resized.height) // 2))
    return canvas


def crop_pair(pred, target, frame, protocol):
    if protocol == "dr-bbox":
        return bbox_crop(pred, frame["box"]), bbox_crop(target, frame["box"])
    if pred.size != target.size:
        pred = pred.resize(target.size, Image.Resampling.BICUBIC)
    if protocol == "vc-center480":
        return center_crop(pred), center_crop(target)
    if protocol == "vc-object5pct":
        x1, y1, x2, y2 = frame["box_xyxy"]
        if not (0 <= x1 < x2 <= target.width and 0 <= y1 < y2 <= target.height):
            raise ValueError("Object bbox outside target image")
        return pred.crop((x1, y1, x2, y2)), target.crop((x1, y1, x2, y2))
    raise ValueError(f"Unknown protocol: {protocol}")


def psnr(a, b):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    height, width = min(a.shape[0], b.shape[0]), min(a.shape[1], b.shape[1])
    mse = float(np.mean((a[:height, :width] - b[:height, :width]) ** 2))
    return "+inf" if mse <= 1e-12 else 20 * math.log10(255) - 10 * math.log10(mse)


def score_mean(values):
    if not values:
        raise ValueError("Cannot average an empty score list")
    return "+inf" if "+inf" in values else mean(values)


def average_ranks(values):
    order = sorted(range(len(values)), key=values.__getitem__)
    ranks = [0.0] * len(values)
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and values[order[end]] == values[order[start]]:
            end += 1
        for index in order[start:end]:
            ranks[index] = (start + 1 + end) / 2
        start = end
    return ranks


def pearson(x, y):
    if len(x) != len(y) or len(x) < 2:
        raise ValueError("Correlation requires at least two matched observations")
    a, b = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Correlation requires finite scores")
    a, b = a - a.mean(), b - b.mean()
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    return None if denom == 0 else float(np.clip(a @ b / denom, -1, 1))


def correlations(x, y):
    return {"pearson": pearson(x, y), "spearman": pearson(average_ranks(x), average_ranks(y)), "n": len(x)}


def temporal_score(scores):
    first, middle, last = (float(scores[i]) for i in (20, 32, 48))
    penalty = max(0.0, (first + last) / 2 - middle)
    average = mean([first, middle, last])
    return {"s21": first, "s33": middle, "s49": last, "mean": average,
            "penalty": penalty, "temporal_score": average - penalty}
