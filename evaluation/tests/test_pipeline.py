import copy
import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np

from aeval.metrics import Metrics
from evaluate import run, validate


@unittest.skipUnless(importlib.util.find_spec("av"), "PyAV is required for video integration tests")
class PipelineTests(unittest.TestCase):
    def setUp(self):
        import av
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        for name, count, level in [("gt", 49, 0), ("pred", 49, 255), ("short", 48, 0)]:
            with av.open(str(self.root / f"{name}.mp4"), mode="w") as out:
                stream = out.add_stream("libx264", rate=16)
                stream.width, stream.height, stream.pix_fmt = 32, 32, "yuv420p"
                for _ in range(count):
                    frame = av.VideoFrame.from_ndarray(np.full((32, 32, 3), level, np.uint8), format="rgb24")
                    for packet in stream.encode(frame):
                        out.mux(packet)
                for packet in stream.encode():
                    out.mux(packet)
        self.manifest = {"schema_version": 1, "task": "dr", "model": "fixture", "setting": "canonical",
                         "protocol": "dr-bbox", "reference_variant": "test", "expected_frames": 49,
                         "records": [{"sample": "fixture", "prediction": str(self.root / "pred.mp4"),
                                      "gt_video": str(self.root / "gt.mp4"),
                                      "frames": [{"frame_idx": 20, "bbox_idx": 0, "box": dict(x=0, y=0, w=1, h=1)}]}]}

    def tearDown(self):
        self.tmp.cleanup()

    def test_psnr_cli_path(self):
        result = run(self.manifest, Metrics(["psnr"], "cpu"))
        self.assertEqual(result["status"], "complete")
        self.assertAlmostEqual(result["summary"]["psnr"], 0, places=2)
        self.assertNotIn("score", result["summary"])

    def test_identity_psnr(self):
        self.manifest["records"][0]["prediction"] = self.manifest["records"][0]["gt_video"]
        self.assertEqual(run(self.manifest, Metrics(["psnr"], "cpu"))["summary"]["psnr"], "+inf")

    def test_short_video_rejected(self):
        self.manifest["records"][0]["prediction"] = str(self.root / "short.mp4")
        with self.assertRaisesRegex(ValueError, "expected 49"):
            run(self.manifest, Metrics(["psnr"], "cpu"))

    def test_missing_rejected(self):
        self.manifest["records"][0]["prediction"] = str(self.root / "missing.mp4")
        with self.assertRaises(FileNotFoundError):
            validate(self.manifest)

    def test_duplicate_units_rejected(self):
        self.manifest["records"][0]["frames"] *= 2
        with self.assertRaisesRegex(ValueError, "duplicate scoring"):
            validate(self.manifest)

    def test_negative_index_rejected(self):
        self.manifest["records"][0]["frames"][0]["frame_idx"] = -1
        with self.assertRaisesRegex(ValueError, "Invalid frame"):
            validate(self.manifest)

    def test_sample_weighting(self):
        class FixtureMetric:
            info = {"metrics": ["fixture"], "device": "cpu"}

            def score(self, pred, target, protocol):
                return {"fixture": float(np.asarray(pred).mean() / 255)}

        second = copy.deepcopy(self.manifest["records"][0])
        second["sample"] = "second"
        second["prediction"] = second["gt_video"]
        second["frames"].append(dict(frame_idx=32, bbox_idx=0, box=dict(x=0, y=0, w=1, h=1)))
        self.manifest["records"].append(second)
        result = run(self.manifest, FixtureMetric())
        self.assertAlmostEqual(result["summary"]["fixture"], .5, places=2)


if __name__ == "__main__":
    unittest.main()
