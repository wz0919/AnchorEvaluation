import copy
import math
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path

import numpy as np
from PIL import Image

from aeval.core import average_ranks, bbox_crop, center_crop, correlations, crop_pair, digest, letterbox, psnr, save_json, temporal_score
from evaluate import validate
from prepare import build
from summarize import summarize


def result(model="a", task="dr", setting="canonical", value=0.5):
    return {"status": "complete", "model": model, "task": task, "setting": setting,
            "protocol": "dr-bbox" if task == "dr" else "vc-center480", "reference_variant": "paper",
            "metric_config": {"metrics": ["dino", "gme"], "device": "cpu"},
            "samples": [{"sample": "s", "target_signature": "same"}], "summary": {"score": value}}


class GeometryTests(unittest.TestCase):
    def setUp(self):
        self.image = Image.fromarray(np.arange(480 * 832 * 3, dtype=np.uint8).reshape(480, 832, 3))

    def test_center(self):
        got = center_crop(self.image)
        self.assertEqual(got.size, (480, 480))
        np.testing.assert_array_equal(got, np.asarray(self.image)[:, 176:656])

    def test_small_center(self):
        self.assertEqual(center_crop(Image.new("RGB", (30, 20))).size, (20, 20))

    def test_bbox(self):
        box = {"x": .1, "y": .2, "w": .3, "h": .4}
        np.testing.assert_array_equal(bbox_crop(self.image, box), np.asarray(self.image)[96:288, 83:333])

    def test_invalid_bbox(self):
        for box in [dict(x=0, y=0, w=0, h=1), dict(x=-.1, y=0, w=.2, h=1), dict(x=0, y=0, w=float("nan"), h=1)]:
            with self.assertRaises(ValueError):
                bbox_crop(self.image, box)

    def test_bbox_edge(self):
        self.assertEqual(bbox_crop(self.image, dict(x=.9999, y=.9999, w=.0001, h=.0001)).size, (1, 1))

    def test_letterbox(self):
        out = letterbox(Image.new("RGB", (200, 100), "red"))
        self.assertEqual(out.size, (224, 224))
        self.assertEqual(out.getpixel((0, 0)), (128, 128, 128))
        self.assertEqual(out.getpixel((112, 112)), (255, 0, 0))

    def test_vc_resize_before_crop(self):
        a, b = crop_pair(Image.new("RGB", (416, 240)), self.image, {}, "vc-center480")
        self.assertEqual(a.size, b.size)
        self.assertEqual(a.size, (480, 480))

    def test_dr_independent_bbox(self):
        a, b = crop_pair(Image.new("RGB", (416, 240)), self.image, {"box": dict(x=0, y=0, w=.5, h=.5)}, "dr-bbox")
        self.assertEqual(a.size, (208, 120))
        self.assertEqual(b.size, (416, 240))

    def test_object_crop(self):
        a, b = crop_pair(self.image, self.image, {"box_xyxy": [100, 20, 180, 40]}, "vc-object5pct")
        self.assertEqual(a.size, (80, 20))
        np.testing.assert_array_equal(a, b)

    def test_object_crop_invalid(self):
        with self.assertRaises(ValueError):
            crop_pair(self.image, self.image, {"box_xyxy": [100, 20, 900, 40]}, "vc-object5pct")

    def test_psnr(self):
        self.assertEqual(psnr(self.image, self.image), "+inf")
        self.assertAlmostEqual(psnr(Image.new("RGB", (5, 5)), Image.new("RGB", (5, 5), "white")), 0)


class SummaryTests(unittest.TestCase):
    def test_temporal_dip(self):
        out = temporal_score({20: .9, 32: .7, 48: .9})
        self.assertAlmostEqual(out["penalty"], .2)
        self.assertAlmostEqual(out["temporal_score"], 2.5 / 3 - .2)

    def test_temporal_peak(self):
        self.assertEqual(temporal_score({20: .8, 32: .9, 48: .8})["penalty"], 0)

    def test_tied_ranks(self):
        self.assertEqual(average_ranks([4, 2, 2, 1]), [4, 2.5, 2.5, 1])

    def test_correlations(self):
        self.assertAlmostEqual(correlations([1, 2, 3], [3, 2, 1])["spearman"], -1)
        self.assertIsNone(correlations([1, 1], [2, 3])["pearson"])

    def test_nan_rejected(self):
        with self.assertRaises(ValueError):
            correlations([1, float("nan")], [1, 2])

    def test_gain_and_task_weight(self):
        rows = [result(task="dr", value=.3), result(task="dr", setting="oracle", value=.7),
                result(task="vc", value=.8), result(task="vc", setting="oracle", value=.9)]
        out = summarize(rows)["models"][0]
        self.assertAlmostEqual(out["copying_gain"], .25)
        self.assertAlmostEqual(out["canonical"], .55)

    def test_missing_pair(self):
        with self.assertRaises(ValueError):
            summarize([result()])

    def test_failed_rejected(self):
        with self.assertRaises(ValueError):
            summarize([{"status": "failed"}])

    def test_duplicate_rejected(self):
        with self.assertRaises(ValueError):
            summarize([result(), result()])

    def test_protocol_mismatch(self):
        b = result(setting="oracle")
        b["protocol"] = "vc-object5pct"
        with self.assertRaises(ValueError):
            summarize([result(), b])

    def test_sample_mismatch(self):
        b = result(setting="oracle")
        b["samples"][0]["target_signature"] = "different"
        with self.assertRaises(ValueError):
            summarize([result(), b])

    def test_external_ids(self):
        with self.assertRaises(ValueError):
            summarize([result(), result(setting="oracle")], {"wrong": .8})

    def test_external_correlation(self):
        runs = [result("a", value=.4), result("a", setting="oracle", value=.5),
                result("b", value=.5), result("b", setting="oracle", value=.8)]
        out = summarize(runs, {"a": 1, "b": 2})
        self.assertAlmostEqual(out["external_correlations"]["copying_gain"]["pearson"], 1)

    def test_output_protected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "result.json"
            save_json(path, {"a": 1})
            with self.assertRaises(FileExistsError):
                save_json(path, {"a": 2})

    def test_digest_stable(self):
        self.assertEqual(digest({"b": 2, "a": 1}), digest({"a": 1, "b": 2}))


if __name__ == "__main__":
    unittest.main()
