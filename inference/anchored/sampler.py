"""Model-agnostic anchored sampling loop (free, DR and VC)."""
import torch

from .guidance import directional_guidance, fuse_content, make_scheduler

__all__ = ["anchored_sample", "make_scheduler"]


@torch.no_grad()
def anchored_sample(
    predict,
    scheduler,
    noise,
    *,
    vae=None,
    content=slice(None),
    start=0,
    sigma=None,
    target_video=None,
    warps=None,
    masks=None,
    guide_steps=None,
    omega=1.8,
    dsg_norm="global",
    generator=None,
):
    r"""
    Args:
        predict (`callable`):
            predict(latent, t) -> velocity, including the model's own CFG.
        scheduler:
            Native flow-matching scheduler. For DR, build it with make_scheduler.
        noise (`torch.Tensor`):
            Initial latent noise, shape [C, T, H, W], including reference slots.
        vae:
            Needed for DR and VC. Encodes/decodes lists of [C, F, H, W] in [-1, 1].
        content (`slice`):
            Latent frames holding the video. Phantom: slice(0, T), VACE: slice(R, None).
        start (`int`), sigma (`float`):
            Start index and DR noise level, as returned by make_scheduler.
        target_video (`torch.Tensor`, *optional*):
            DR target, shape [C, F, H, W].
        warps, masks (`torch.Tensor`, *optional*):
            VC warped frames [C, F, H, W] and soft masks [1, F, H, W].
        guide_steps (`int`, *optional*):
            Number of VC guided steps. Defaults to all.
        omega (`float`), dsg_norm (`str`):
            DSG strength and norm ("global" or "channel").

    Returns:
        torch.Tensor: Final latent [C, T, H, W].
    """
    dr, vc = target_video is not None, warps is not None
    if dr and vc:
        raise ValueError("DR and viewpoint guidance are mutually exclusive")
    if (dr or vc) and vae is None:
        raise ValueError("DR and VC need a VAE")
    if dr and sigma is None:
        raise ValueError("DR needs sigma; build the scheduler with make_scheduler")
    if vc and masks is None:
        raise ValueError("VC needs masks along with warps")

    latent = noise.clone()
    is_content = torch.zeros(latent.shape[1], dtype=torch.bool, device=latent.device)
    is_content[content] = True

    # DR: noised target on content frames, scaled noise on reference slots
    if dr:
        target = vae.encode([target_video.to(latent.device)])[0]
        if target.shape != latent[:, is_content].shape:
            raise ValueError("Target video latent shape mismatch")
        latent[:, is_content] = (1 - sigma) * target + sigma * latent[:, is_content]
        latent[:, ~is_content] *= sigma
    if vc:
        warps, masks = warps.to(latent.device), masks.to(latent.device)
    guided = len(scheduler.timesteps) if guide_steps is None else guide_steps

    for i, t in enumerate(scheduler.timesteps[start:]):
        velocity = predict(latent, t)
        level = scheduler.sigmas[start + i].to(latent.device)
        # VC: fuse warps into the clean estimate, then DSG
        if vc and i < guided and float(level) > 1e-6:
            clean = latent - level * velocity
            corrected = clean.clone()
            corrected[:, is_content] = fuse_content(vae, clean[:, is_content], warps, masks)
            fused_velocity = (latent - corrected) / level
            velocity = directional_guidance(fused_velocity, velocity, omega, dsg_norm)
        latent = scheduler.step(
            velocity[None], t, latent[None], return_dict=False, generator=generator
        )[0][0]
    return latent
