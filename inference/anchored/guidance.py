import numpy as np
import torch


def directional_guidance(good, original, omega=1.8, norm="global"):
    """Directional similarity guidance on an unbatched C,T,H,W prediction."""
    if good.ndim != 4 or good.shape != original.shape:
        raise ValueError("Expected matching C,T,H,W predictions")
    if omega == 0:
        return good
    if norm not in {"global", "channel"}:
        raise ValueError(norm)
    dims = tuple(range(good.ndim)) if norm == "global" else tuple(range(1, good.ndim))
    dot = (good * original).sum(dim=dims, keepdim=True)
    good_norm = good.square().sum(dim=dims, keepdim=True).sqrt()
    original_norm = original.square().sum(dim=dims, keepdim=True).sqrt()
    cosine = dot / (good_norm * original_norm + 1e-8)
    sine = torch.sin(torch.acos(cosine.clamp(-1, 1)))
    return good + omega * sine * (
        good - good_norm / (original_norm + 1e-8) * cosine * original
    )


def make_scheduler(
    scheduler_class,
    train_steps,
    steps,
    shift,
    device,
    noise_level=None,
    start_step=None,
):
    scheduler = scheduler_class(
        num_train_timesteps=train_steps, shift=1, use_dynamic_shifting=False
    )
    scheduler.set_timesteps(steps, device=device, shift=shift)
    if start_step is not None:
        if not 0 <= start_step < steps:
            raise ValueError("start_step must be in [0, sample_steps)")
        return scheduler, start_step, float(scheduler.sigmas[start_step])
    if noise_level is None:
        return scheduler, 0, None
    if not 0 < noise_level < 1:
        raise ValueError("noise_level must lie strictly between 0 and 1")
    # The model shifts differ (Phantom 5, VACE 16). Insert the SAME requested
    # sigma, then retain the lower-noise portion of each native schedule.
    sigmas = scheduler.sigmas[:-1].cpu().numpy()
    tail = sigmas[sigmas < noise_level - 1e-6]
    scheduler.set_timesteps(device=device, sigmas=np.r_[noise_level, tail], shift=1)
    return scheduler, 0, float(scheduler.sigmas[0])


def fuse_content(vae, clean, warps, masks):
    decoded = vae.decode([clean])[0]
    if decoded.shape != warps.shape or masks.shape != (1, *decoded.shape[1:]):
        raise ValueError(
            f"Warp/video alignment mismatch: {decoded.shape}, {warps.shape}, {masks.shape}"
        )
    fused = warps * masks + decoded * (1 - masks)
    encoded = vae.encode([fused])[0]
    if encoded.shape != clean.shape:
        raise ValueError("VAE round trip changed content latent shape")
    return encoded
