"""CPU checks for guidance arithmetic and the native UniPC schedules."""

import ast
import importlib.util
from pathlib import Path
import sys
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from anchored.guidance import directional_guidance, fuse_content, make_scheduler
from anchored.media import validate_sampling


def scheduler_class(path):
    spec = importlib.util.spec_from_file_location("native_schedule", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.FlowUniPCMultistepScheduler


class GuidanceTests(unittest.TestCase):
    def test_legacy_directional_guidance(self):
        torch.manual_seed(1)
        good = torch.randn(4, 3, 5, 6)
        worse = torch.randn_like(good)
        for mode, dims in [("global", (0, 1, 2, 3)), ("channel", (1, 2, 3))]:
            dot = (good * worse).sum(dim=dims, keepdim=True)
            ng = good.square().sum(dim=dims, keepdim=True).sqrt()
            nw = worse.square().sum(dim=dims, keepdim=True).sqrt()
            cosine = dot / (ng * nw + 1e-8)
            expected = good + 1.8 * torch.sin(torch.acos(cosine.clamp(-1, 1))) * (
                good - (ng / (nw + 1e-8) * cosine) * worse
            )
            torch.testing.assert_close(
                directional_guidance(good, worse, norm=mode), expected
            )
        self.assertTrue(torch.equal(directional_guidance(good, worse, omega=0), good))
        self.assertFalse(
            torch.allclose(
                directional_guidance(good, worse, norm="global"),
                directional_guidance(good, worse, norm="channel"),
            )
        )

    def test_pixel_fusion(self):
        class IdentityVAE:
            def encode(self, values):
                return values

            def decode(self, values):
                return values

        video = torch.randn(3, 5, 8, 8)
        warp = torch.randn_like(video)
        mask = torch.full((1, 5, 8, 8), 0.95)
        torch.testing.assert_close(
            fuse_content(IdentityVAE(), video, warp, mask), 0.95 * warp + 0.05 * video
        )
        with self.assertRaises(ValueError):
            fuse_content(IdentityVAE(), video, warp[:, :1], mask)

    def test_both_native_schedulers(self):
        paths = [
            ROOT / "Phantom/phantom_wan/utils/fm_solvers_unipc.py",
            ROOT / "Wan2.1/wan/utils/fm_solvers_unipc.py",
        ]
        for path, shift in zip(paths, [5.0, 16.0]):
            cls = scheduler_class(path)
            full, start, sigma = make_scheduler(cls, 1000, 50, shift, "cpu")
            self.assertEqual(start, 0)
            self.assertIsNone(sigma)
            self.assertEqual(len(full.timesteps), 50)
            exact, start, sigma = make_scheduler(cls, 1000, 50, shift, "cpu", 0.972)
            self.assertAlmostEqual(sigma, 0.972, places=6)
            self.assertEqual(start, 0)
            self.assertTrue(bool(torch.all(exact.sigmas[:-1] >= exact.sigmas[1:])))
            legacy, start, sigma = make_scheduler(cls, 1000, 50, shift, "cpu", 0.972, 6)
            self.assertEqual(start, 6)
            self.assertEqual(sigma, float(full.sigmas[6]))
            sample = torch.randn(1, 4, 3, 4, 4)
            for t in exact.timesteps:
                sample = exact.step(
                    torch.zeros_like(sample), t, sample, return_dict=False
                )[0]
            self.assertTrue(bool(torch.isfinite(sample).all()))

    def test_invalid_sampling(self):
        for frames, size, steps, guided in [
            (48, (832, 480), 50, None),
            (49, (831, 480), 50, None),
            (49, (832, 480), 0, None),
            (49, (832, 480), 2, 3),
        ]:
            with self.assertRaises(ValueError):
                validate_sampling(frames, size, steps, guided)

    def test_reference_latents_are_not_pixel_fused(self):
        # The only VAE guidance call in either sampler receives a sliced content
        # tensor; prefix/tail reference latents are concatenated back unchanged.
        files = [
            ROOT / "Phantom/phantom_wan/anchored_s2v.py",
            ROOT / "VACE/vace/models/wan/anchored_vace.py",
        ]
        for path in files:
            tree = ast.parse(path.read_text())
            calls = [
                n
                for n in ast.walk(tree)
                if isinstance(n, ast.Call)
                and isinstance(n.func, ast.Name)
                and n.func.id == "fuse_content"
            ]
            self.assertEqual(len(calls), 1)
            self.assertIsInstance(calls[0].args[1], ast.Subscript)


if __name__ == "__main__":
    unittest.main(verbosity=2)
