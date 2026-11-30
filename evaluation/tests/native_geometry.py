"""Compare preprocessing against original experiment helpers without importing their models."""

import argparse
import ast
import math
from pathlib import Path
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aeval.core import bbox_crop, center_crop, file_hash, letterbox, save_json


def functions(path, names):
    tree = ast.parse(path.read_text())
    selected = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    if {n.name for n in selected} != set(names):
        raise ValueError("Expected original helper functions not found")
    scope = {"np": np, "Image": Image, "math": math}
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(path), "exec"), scope)
    return scope


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--analysis-root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    dr_path = args.analysis_root / "compute_invctrl_bbox_sim.py"
    vc_path = args.analysis_root / "compute_perframe_metrics.py"
    dr = functions(dr_path, ["crop_bbox", "letterbox_pad"])
    vc = functions(vc_path, ["center_crop"])
    rng = np.random.default_rng(42)
    checks = 0
    for h, w in [(480, 832), (240, 416), (128, 79), (15, 15)]:
        array = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
        im = Image.fromarray(array)
        np.testing.assert_array_equal(vc["center_crop"](array, 480), center_crop(im))
        for box in [dict(x=0, y=0, w=1, h=1), dict(x=.13, y=.17, w=.4, h=.7)]:
            expected = dr["crop_bbox"](array, box)
            actual = bbox_crop(im, box)
            np.testing.assert_array_equal(expected, actual)
            np.testing.assert_array_equal(dr["letterbox_pad"](Image.fromarray(expected)), letterbox(actual))
            checks += 2
        checks += 1
    save_json(args.output, {"status": "passed", "exact_pixel_comparisons": checks,
                           "original_sha256": {str(p.name): file_hash(p) for p in (dr_path, vc_path)}})


if __name__ == "__main__":
    main()
