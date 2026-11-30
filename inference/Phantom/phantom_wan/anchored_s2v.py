# Copyright 2024-2025 Bytedance Ltd. and/or its affiliates. All rights reserved.
# Copyright 2024-2025 The Alibaba Wan Team Authors. All rights reserved.
# Licensed under the Apache License, Version 2.0.
"""Phantom sampling with degradation-recovery or pixel-space viewpoint guidance."""
import gc
import math
from contextlib import nullcontext
import torch
from tqdm import tqdm

from .subject2video import Phantom_Wan_S2V
from .utils.fm_solvers_unipc import FlowUniPCMultistepScheduler
from anchored.guidance import directional_guidance, fuse_content, make_scheduler


class PhantomAnchored(Phantom_Wan_S2V):
    @torch.no_grad()
    def generate(
        self,
        input_prompt,
        ref_images,
        size=(832, 480),
        frame_num=49,
        shift=5.0,
        sampling_steps=50,
        guide_scale_img=5.0,
        guide_scale_text=7.5,
        n_prompt="",
        seed=42,
        offload_model=True,
        target_video=None,
        warp_video=None,
        warp_mask=None,
        noise_level=0.972,
        start_step=None,
        guide_steps=None,
        dsg_omega=1.8,
        dsg_norm="global",
    ):
        if target_video is not None and warp_video is not None:
            raise ValueError("DR and viewpoint guidance are mutually exclusive")
        refs = self.get_vae_latents(ref_images, self.device)
        refs_null = torch.zeros_like(refs)
        content_time = (frame_num - 1) // self.vae_stride[0] + 1
        shape = (
            self.vae.model.z_dim,
            content_time + refs.shape[1],
            size[1] // self.vae_stride[1],
            size[0] // self.vae_stride[2],
        )
        seq_len = (
            math.ceil(
                shape[2]
                * shape[3]
                / (self.patch_size[1] * self.patch_size[2])
                * shape[1]
                / self.sp_size
            )
            * self.sp_size
        )
        text_device = torch.device("cpu") if self.t5_cpu else self.device
        self.text_encoder.model.to(text_device)
        context = [
            x.to(self.device) for x in self.text_encoder([input_prompt], text_device)
        ]
        context_null = [
            x.to(self.device)
            for x in self.text_encoder(
                [n_prompt or self.sample_neg_prompt], text_device
            )
        ]
        if offload_model:
            self.text_encoder.model.cpu()
        generator = torch.Generator(device=self.device).manual_seed(seed)
        scheduler, start, sigma = make_scheduler(
            FlowUniPCMultistepScheduler,
            self.num_train_timesteps,
            sampling_steps,
            shift,
            self.device,
            noise_level if target_video is not None else None,
            start_step if target_video is not None else None,
        )
        latent = torch.randn(
            shape, dtype=torch.float32, device=self.device, generator=generator
        )
        if target_video is not None:
            target = self.vae.encode([target_video.to(self.device)])[0]
            if target.shape != latent[:, :content_time].shape:
                raise ValueError("Target video latent shape mismatch")
            latent[:, :content_time] = (1 - sigma) * target + sigma * latent[
                :, :content_time
            ]
            latent[:, content_time:] *= sigma
            del target
        if warp_video is not None:
            warp_video = warp_video.to(self.device)
            warp_mask = warp_mask.to(self.device)
        guided = sampling_steps if guide_steps is None else guide_steps
        self.last_sampling_info = {
            "probe": (
                "dr"
                if target_video is not None
                else "vc" if warp_video is not None else "free"
            ),
            "noise_level": sigma,
            "start_step": start,
            "denoising_steps": len(scheduler.timesteps) - start,
            "dsg_norm": dsg_norm,
            "reference_latent_layout": "tail",
            "reference_latents": refs.shape[1],
        }
        arg_c = {"context": context, "seq_len": seq_len}
        arg_null = {"context": context_null, "seq_len": seq_len}
        no_sync = (
            self.model.no_sync() if hasattr(self.model, "no_sync") else nullcontext()
        )
        self.model.to(self.device)
        with torch.autocast("cuda", dtype=self.param_dtype), no_sync:
            for i, t in enumerate(tqdm(scheduler.timesteps[start:])):
                self.model.to(self.device)
                timestep = torch.stack([t])
                conditioned = torch.cat([latent[:, :content_time], refs], dim=1)
                unconditioned = torch.cat([latent[:, :content_time], refs_null], dim=1)
                pos_it = self.model([conditioned], t=timestep, **arg_c)[0]
                pos_i = self.model([conditioned], t=timestep, **arg_null)[0]
                neg = self.model([unconditioned], t=timestep, **arg_null)[0]
                prediction = (
                    neg
                    + guide_scale_img * (pos_i - neg)
                    + guide_scale_text * (pos_it - pos_i)
                )
                level = scheduler.sigmas[start + i].to(self.device)
                if warp_video is not None and i < guided and float(level) > 1e-6:
                    clean = latent - level * prediction
                    if offload_model:
                        self.model.cpu()
                    fused = fuse_content(
                        self.vae, clean[:, :content_time], warp_video, warp_mask
                    )
                    corrected = torch.cat([fused, clean[:, content_time:]], dim=1)
                    guided_prediction = (latent - corrected) / level
                    prediction = directional_guidance(
                        guided_prediction, prediction, dsg_omega, dsg_norm
                    )
                latent = scheduler.step(
                    prediction[None],
                    t,
                    latent[None],
                    return_dict=False,
                    generator=generator,
                )[0][0]
            if offload_model:
                self.model.cpu()
            result = self.vae.decode([latent[:, :content_time]])[0]
        if offload_model:
            gc.collect()
        return result
