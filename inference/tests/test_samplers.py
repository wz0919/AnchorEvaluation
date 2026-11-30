"""Small CPU samplers check indexing, noisy initialization, and offload flow.

Real model classes and native UniPC schedules are used with tiny fake networks.
This complements, rather than replaces, checkpoint-backed GPU integration tests.
"""

from contextlib import nullcontext
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [
    str(ROOT),
    str(ROOT / "Phantom"),
    str(ROOT / "VACE"),
    str(ROOT / "Wan2.1"),
]
import phantom_wan.anchored_s2v as phantom
import vace.models.wan.anchored_vace as vace


class TinyVAE:
    model = SimpleNamespace(z_dim=3)

    def __init__(self):
        self.decoded_times = []

    def encode(self, videos):
        return [v[:, ::4, ::8, ::8].clone() for v in videos]

    def decode(self, latents):
        self.decoded_times.extend(z.shape[1] for z in latents)
        return [
            F.interpolate(
                z[None],
                size=((z.shape[1] - 1) * 4 + 1, z.shape[2] * 8, z.shape[3] * 8),
                mode="trilinear",
                align_corners=False,
            )[0]
            for z in latents
        ]


class TinyNetwork(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.inputs = []
        self.cpu_calls = 0

    def forward(self, inputs, **kwargs):
        self.inputs.append(inputs[0].clone())
        return [torch.zeros_like(inputs[0])]

    def cpu(self):
        self.cpu_calls += 1
        return self


class TinyText:
    model = torch.nn.Identity()

    def __call__(self, prompts, device):
        return [torch.zeros(2, 4, device=device) for _ in prompts]


def model_fixture(kind):
    module = phantom if kind == "phantom" else vace
    cls = phantom.PhantomAnchored if kind == "phantom" else vace.WanVaceAnchored
    model = cls.__new__(cls)
    model.device = torch.device("cpu")
    model.param_dtype = torch.bfloat16
    model.vae_stride = (4, 8, 8)
    model.patch_size = (1, 2, 2)
    model.sp_size = 1
    model.t5_cpu = True
    model.num_train_timesteps = 1000
    model.sample_neg_prompt = "negative"
    model.text_encoder = TinyText()
    model.model = TinyNetwork()
    model.vae = TinyVAE()
    if kind == "phantom":
        model.get_vae_latents = lambda refs, device: torch.ones(3, len(refs), 4, 4)
    else:
        model.prepare_source = lambda **kwargs: (
            [torch.zeros(3, 5, 32, 32)],
            [torch.ones(3, 5, 32, 32)],
            [[None, None]],
        )
        model.vace_encode_frames = lambda *args, **kwargs: [torch.zeros(6, 4, 4, 4)]
        model.vace_encode_masks = lambda *args, **kwargs: [torch.zeros(64, 4, 4, 4)]
    return module, model


class SamplerTests(unittest.TestCase):
    def test_phantom_bfloat16_rope(self):
        from phantom_wan.modules.model import rope_apply, rope_params

        value = torch.randn(1, 10, 2, 8).bfloat16()
        grids = torch.tensor([[2, 2, 2]])
        frequencies = rope_params(16, 8)
        actual = rope_apply(value, grids, frequencies)
        expected = rope_apply(value.float(), grids, frequencies)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        self.assertEqual(actual.dtype, torch.float32)

    def sample(self, kind, **kwargs):
        module, model = model_fixture(kind)
        cls = module.FlowUniPCMultistepScheduler
        original_step = cls.step
        initial = []

        def record_step(scheduler, prediction, t, sample, **options):
            initial.append(sample.clone())
            return original_step(scheduler, prediction, t, sample, **options)

        with patch.object(
            module.torch, "autocast", lambda *a, **k: nullcontext()
        ), patch.object(cls, "step", record_step):
            result = model.generate(
                "prompt",
                [Path("a"), Path("b")],
                size=(32, 32),
                frame_num=5,
                sampling_steps=2,
                seed=42,
                dsg_omega=0,
                **kwargs
            )
        self.assertEqual(tuple(result.shape), (3, 5, 32, 32))
        self.assertTrue(bool(torch.isfinite(result).all()))
        self.assertEqual(model.last_sampling_info["reference_latents"], 2)
        return model, initial[0][0]

    def test_phantom_noisy_initialization(self):
        self.check_initialization("phantom")

    def test_vace_noisy_initialization(self):
        self.check_initialization("vace")

    def check_initialization(self, kind):
        model, actual = self.sample(kind, target_video=torch.full((3, 5, 32, 32), 0.2))
        sigma = model.last_sampling_info["noise_level"]
        noise = torch.randn((3, 4, 4, 4), generator=torch.Generator().manual_seed(42))
        expected = sigma * noise
        if kind == "phantom":
            expected[:, :2] += (1 - sigma) * 0.2
        else:
            expected[:, 2:] += (1 - sigma) * 0.2
        torch.testing.assert_close(actual, expected)

    def test_phantom_viewpoint_and_reference_tail(self):
        self.check_viewpoint("phantom")

    def test_vace_viewpoint_and_reference_prefix(self):
        self.check_viewpoint("vace")

    def check_viewpoint(self, kind):
        model, _ = self.sample(
            kind,
            warp_video=torch.full((3, 5, 32, 32), 0.3),
            warp_mask=torch.full((1, 5, 32, 32), 0.95),
            guide_steps=2,
        )
        self.assertEqual(model.last_sampling_info["probe"], "vc")
        self.assertEqual(model.vae.decoded_times, [2, 2, 2])
        self.assertGreaterEqual(model.model.cpu_calls, 3)
        if kind == "phantom":
            for i, value in enumerate(model.model.inputs):
                torch.testing.assert_close(
                    value[:, -2:],
                    torch.full_like(value[:, -2:], 0 if i % 3 == 2 else 1),
                )

    def test_phantom_free(self):
        model, _ = self.sample("phantom")
        self.assertEqual(model.last_sampling_info["probe"], "free")

    def test_vace_free(self):
        model, _ = self.sample("vace")
        self.assertEqual(model.last_sampling_info["probe"], "free")


if __name__ == "__main__":
    unittest.main(verbosity=2)
