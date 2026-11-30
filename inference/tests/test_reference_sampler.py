"""anchored/sampler.py matches the Phantom and VACE anchored samplers."""

from contextlib import nullcontext
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from anchored.sampler import anchored_sample


class EulerScheduler:
    def __init__(self, sigmas):
        self.sigmas = torch.tensor(list(sigmas) + [0.0])
        self.timesteps = self.sigmas[:-1] * 1000
        self.calls = []

    def step(self, velocity, t, sample, return_dict=False, generator=None):
        i = int((self.timesteps == t).nonzero()[0])
        self.calls.append(i)
        return (sample + (self.sigmas[i + 1] - self.sigmas[i]) * velocity,)


class PoolVAE:
    def __init__(self):
        self.decoded = []

    def encode(self, videos):
        return [v[:, ::4, ::8, ::8].clone() for v in videos]

    def decode(self, latents):
        out = []
        for z in latents:
            self.decoded.append(z.shape[1])
            x = z.repeat_interleave(8, 2).repeat_interleave(8, 3)
            out.append(torch.cat([x[:, :1], x[:, 1:].repeat_interleave(4, 1)], 1))
        return out


def toy_predict(latent, t):
    return 0.3 * latent + 0.01 * float(t) / 1000


class GenericLoopTests(unittest.TestCase):
    def setUp(self):
        self.noise = torch.randn(3, 4, 4, 4, generator=torch.Generator().manual_seed(0))

    def test_free_is_plain_euler(self):
        scheduler = EulerScheduler([1.0, 0.7, 0.4, 0.1])
        expected = self.noise.clone()
        for i, s in enumerate(scheduler.sigmas[:-1]):
            expected = expected + (scheduler.sigmas[i + 1] - s) * toy_predict(expected, s * 1000)
        actual = anchored_sample(toy_predict, scheduler, self.noise)
        torch.testing.assert_close(actual, expected)

    def test_dr_initialization_respects_layout(self):
        sigma = 0.6
        target = torch.full((3, 5, 32, 32), 0.2)
        for content, refs in [(slice(0, 2), slice(2, None)), (slice(2, None), slice(0, 2))]:
            seen = []
            anchored_sample(
                lambda z, t: seen.append(z.clone()) or torch.zeros_like(z),
                EulerScheduler([sigma, 0.3]), self.noise, vae=PoolVAE(),
                content=content, sigma=sigma, target_video=target,
            )
            torch.testing.assert_close(seen[0][:, content], (1 - sigma) * 0.2 + sigma * self.noise[:, content])
            torch.testing.assert_close(seen[0][:, refs], sigma * self.noise[:, refs])

    def test_vc_guides_first_g_steps_on_content_only(self):
        vae = PoolVAE()
        warps, masks = torch.full((3, 5, 32, 32), 0.5), torch.full((1, 5, 32, 32), 1.0)
        scheduler = EulerScheduler([1.0, 0.75, 0.5, 0.25])
        out = anchored_sample(
            lambda z, t: torch.zeros_like(z), scheduler, self.noise, vae=vae,
            content=slice(0, 2), warps=warps, masks=masks, guide_steps=2, omega=0,
        )
        self.assertEqual(vae.decoded, [2, 2])
        torch.testing.assert_close(out[:, 2:], self.noise[:, 2:])

    def test_rejects_mixed_modes(self):
        with self.assertRaises(ValueError):
            anchored_sample(toy_predict, EulerScheduler([1.0]), self.noise, vae=PoolVAE(),
                            sigma=0.5, target_video=torch.zeros(3, 5, 32, 32),
                            warps=torch.zeros(3, 5, 32, 32), masks=torch.zeros(1, 5, 32, 32))


try:
    import diffusers  # noqa: F401
    HAVE_NATIVE = True
except ImportError:
    HAVE_NATIVE = False


@unittest.skipUnless(HAVE_NATIVE, "native samplers need diffusers")
class MatchesNativeSamplersTests(unittest.TestCase):
    SIZE, FRAMES, STEPS, SEED = (32, 32), 5, 4, 42

    @classmethod
    def setUpClass(cls):
        sys.path[:0] = [str(ROOT / "Phantom"), str(ROOT / "VACE"), str(ROOT / "Wan2.1")]
        sys.path.insert(0, str(ROOT / "tests"))
        import test_samplers

        cls.fixture = staticmethod(test_samplers.model_fixture)
        from anchored.guidance import make_scheduler

        cls.make_scheduler = staticmethod(make_scheduler)

    def network(self, model):
        weights = torch.linspace(-0.5, 0.5, 3).view(3, 1, 1, 1)

        def forward(inputs, t, context, **kwargs):
            bias = 0.05 if context[0].abs().sum() == 0 else 0.0
            return [weights * inputs[0] + float(t[0]) / 2000 + bias]

        model.model.forward = forward

    def run_native(self, kind, **kwargs):
        module, model = self.fixture(kind)
        self.network(model)
        if kind == "vace":
            model.decode_latent = lambda zs, refs: [z for z in zs]
        model.text_encoder = lambda prompts, device: [
            torch.full((2, 4), 1.0 if p == "prompt" else 0.0) for p in prompts
        ]
        model.text_encoder.model = torch.nn.Identity()
        with patch.object(module.torch, "autocast", lambda *a, **k: nullcontext()):
            out = model.generate(
                "prompt", [Path("a"), Path("b")], size=self.SIZE, frame_num=self.FRAMES,
                sampling_steps=self.STEPS, seed=self.SEED, **kwargs,
            )
        return module, model, out

    def run_generic(self, kind, module, model, **kwargs):
        target = kwargs.pop("target_video", None)
        net = model.model.forward
        pos, neg = [torch.full((2, 4), 1.0)], [torch.full((2, 4), 0.0)]
        refs_time = 2
        if kind == "phantom":
            content = slice(0, 2)
            refs = torch.ones(3, refs_time, 4, 4)

            def predict(z, t):
                ts = torch.stack([t])
                c = torch.cat([z[:, content], refs], 1)
                u = torch.cat([z[:, content], torch.zeros_like(refs)], 1)
                p_it, p_i, n = net([c], ts, pos)[0], net([c], ts, neg)[0], net([u], ts, neg)[0]
                return n + 5.0 * (p_i - n) + 7.5 * (p_it - p_i)

            shift = 5.0
        else:
            content = slice(refs_time, None)

            def predict(z, t):
                ts = torch.stack([t])
                p, n = net([z], ts, pos)[0], net([z], ts, neg)[0]
                return n + 5.0 * (p - n)

            shift = 16.0
        scheduler, start, sigma = self.make_scheduler(
            module.FlowUniPCMultistepScheduler, 1000, self.STEPS, shift, torch.device("cpu"),
            0.972 if target is not None else None,
        )
        generator = torch.Generator().manual_seed(self.SEED)
        noise = torch.randn((3, 4, 4, 4), generator=generator)
        latent = anchored_sample(
            predict, scheduler, noise, vae=model.vae, content=content, start=start,
            sigma=sigma, target_video=target, generator=generator, **kwargs,
        )
        if kind == "phantom":
            return model.vae.decode([latent[:, content]])[0]
        return latent

    def check(self, kind, **kwargs):
        module, _, native = self.run_native(kind, **kwargs)
        renamed = {"warp_video": "warps", "warp_mask": "masks", "dsg_omega": "omega"}
        generic_kwargs = {renamed.get(k, k): v for k, v in kwargs.items()}
        _, fresh = self.fixture(kind)
        self.network(fresh)
        generic = self.run_generic(kind, module, fresh, **generic_kwargs)
        torch.testing.assert_close(generic, native, rtol=0, atol=1e-6)

    def vc_kwargs(self, norm):
        return dict(
            warp_video=torch.linspace(-1, 1, 3 * 5 * 32 * 32).view(3, 5, 32, 32),
            warp_mask=torch.full((1, 5, 32, 32), 0.7),
            guide_steps=3, dsg_omega=1.8, dsg_norm=norm,
        )

    def test_phantom_free(self):
        self.check("phantom")

    def test_vace_free(self):
        self.check("vace")

    def test_phantom_dr(self):
        self.check("phantom", target_video=torch.full((3, 5, 32, 32), 0.2))

    def test_vace_dr(self):
        self.check("vace", target_video=torch.full((3, 5, 32, 32), 0.2))

    def test_phantom_vc_global(self):
        self.check("phantom", **self.vc_kwargs("global"))

    def test_vace_vc_channel(self):
        self.check("vace", **self.vc_kwargs("channel"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
