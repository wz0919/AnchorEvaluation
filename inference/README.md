# Phantom and VACE anchored inference

Anchored DR / VC / free generation for Phantom (1.3B, 14B) and Wan2.1 VACE-14B, using each model's native network, CFG and UniPC sampler.

```text
Phantom/infer.py                       Phantom entry point
Phantom/phantom_wan/anchored_s2v.py    Phantom sampling loop (references after video)
VACE/infer.py                          VACE entry point
VACE/vace/models/wan/anchored_vace.py  VACE sampling loop (references before video)
anchored/                              Fusion, DSG, scheduler, media loading
anchored/sampler.py                    Model-agnostic loop for other models
```

## Setup

Install a CUDA PyTorch, `pip install -r requirements.txt`, and FlashAttention for your CUDA/GPU. Tested versions are in `environment-tested.txt`.

Checkpoints (not included):

- Phantom 1.3B: `Wan2.1-T2V-1.3B` + `Phantom-Wan-1.3B.pth` from `bytedance-research/Phantom`
- Phantom 14B: `--task s2v-14B`, `Wan2.1-T2V-14B` + the directory with the six `Phantom_Wan_14B-*.safetensors` shards and their index
- VACE: `Wan-AI/Wan2.1-VACE-14B`

`--dit_dtype bfloat16` loads the DiT in BF16 to save memory; `--t5_cpu` keeps the text encoder on CPU.

## Degradation recovery

```bash
python -s Phantom/infer.py \
  --ckpt_dir /path/to/Wan2.1-T2V-1.3B \
  --phantom_ckpt /path/to/Phantom-Wan-1.3B.pth \
  --ref_images sample/main_0.jpg sample/main_1.jpg sample/main_2.jpg \
  --target_video sample/tgt_video.mp4 \
  --prompt "<sample caption>" \
  --save_file outputs/phantom_dr.mp4 --t5_cpu

python -s VACE/infer.py \
  --ckpt_dir /path/to/Wan2.1-VACE-14B \
  --src_ref_images sample/main_0.jpg sample/main_1.jpg sample/main_2.jpg \
  --target_video sample/tgt_video.mp4 \
  --prompt "<sample caption>" \
  --save_file outputs/vace_dr.mp4 --t5_cpu --dit_dtype bfloat16
```

Use `tgt_0/1/2.jpg` as references for oracle runs. `--noise_level 0.972` (default) starts both models at the same sigma; `--start_step N` instead skips N schedule steps, which gives a model-dependent sigma.

## Viewpoint control

Replace `--target_video` with:

```bash
--warp_dir vc100/inputs/backpack/warp --mask_dir vc100/inputs/backpack/mask --guide_steps 50
```

References: `refs/main_near_0.png main_near_1.png main_far.png` (canonical), or `refs/tgt.png` three times (oracle). Prompts are in `prompts100.json`.

## Defaults

| | Phantom | VACE |
|---|---|---|
| CFG | image 5, text 7.5 | 5 |
| shift | 5 | 16 |
| DSG norm | global | channel |

Shared: 49 frames, 832×480, 50 steps, seed 42, DSG omega 1.8. Omit `--target_video` and `--warp_dir` for free generation. `--check_inputs` validates media without loading weights.

## Integrating your own model

Only the sampling loop changes; the network, conditioning and CFG stay as they are.

```text
latent = noise
if DR:  # Eq. add_noise
    schedule starts at sigma
    latent[content] = (1 - sigma) * E(target) + sigma * noise[content]
    latent[refs] = sigma * noise[refs]

for i, t in enumerate(schedule):
    v = model(latent, t, cond)
    if VC and i < G:  # Eqs. blend, dsg
        z0 = latent - sigma_t * v
        z0[content] = E(warp * mask + D(z0[content]) * (1 - mask))
        v = DSG((latent - z0) / sigma_t, v, omega)
    latent = scheduler.step(v, t, latent)
```

`anchored/sampler.py` implements this for any flow-matching model:

```python
from anchored.sampler import anchored_sample, make_scheduler

def predict(latent, t):
    cond, uncond = my_model(latent, t, prompt_emb), my_model(latent, t, null_emb)
    return uncond + 5.0 * (cond - uncond)

# DR
scheduler, start, sigma = make_scheduler(MyScheduler, 1000, 50, shift, device, noise_level=0.972)
latent = anchored_sample(predict, scheduler, noise, vae=vae, content=content,
                         start=start, sigma=sigma, target_video=target)
# VC
scheduler, _, _ = make_scheduler(MyScheduler, 1000, 50, shift, device)
latent = anchored_sample(predict, scheduler, noise, vae=vae, content=content,
                         warps=warps, masks=masks, guide_steps=50)
```

`content` selects the latent frames holding the video: `slice(0, T)` when references are appended (Phantom), `slice(R, None)` when prepended (VACE). The loop assumes flow-matching velocity `v = eps - z0`. `anchored_s2v.py` and `anchored_vace.py` are the same loop inlined in each model; `tests/test_reference_sampler.py` checks they match.

## Tests

```bash
python -s tests/test_reference_sampler.py
python -s tests/test_guidance.py
python -s tests/test_samplers.py
```
