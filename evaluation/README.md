# Anchored Evaluation

Scores generated DR/VC videos with DINOv2 + GME (optional CLIP, PSNR) and summarizes canonical/oracle runs.

## Install

Python 3.10+, a CUDA PyTorch/torchvision, then `pip install -r requirements.txt`. Use a separate environment from inference.

Weights (supply local paths):

- DINOv2 ViT-S/14: [code](https://github.com/facebookresearch/dinov2), [checkpoint](https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth)
- [GME-Qwen2-VL-7B-Instruct](https://huggingface.co/Alibaba-NLP/gme-Qwen2-VL-7B-Instruct)
- Optional: [CLIP ViT-B/32](https://huggingface.co/openai/clip-vit-base-patch32)

## 1. Generate predictions

Use `../inference`. Save one 49-frame video per sample, e.g. `outputs/phantom/dr/canonical/<sample>.mp4`. Canonical and oracle runs should differ only in the references.

## 2. Build manifests

```bash
python prepare.py --task dr --data-root /path/to/dr91 \
  --pred-root outputs/phantom/dr/canonical \
  --model phantom14b --setting canonical --reference-variant paper \
  --output manifests/phantom_dr_canonical.json

python prepare.py --task vc --data-root /path/to/vc100 \
  --pred-root outputs/phantom/vc/canonical \
  --model phantom14b --setting canonical --reference-variant paper \
  --output manifests/phantom_vc_canonical.json
```

Repeat with `--setting oracle`. Useful options: `--pattern '{sample}/{model}.mp4'`, `--samples backpack chair`, `--vc-protocol vc-object5pct` (mask-box crop instead of the default 480 center crop), `--frames 8 20 32 45 48`, `--gt-frames <template>` for frozen GT images.

## 3. Score

```bash
python evaluate.py --manifest manifests/phantom_dr_canonical.json --check-only

python evaluate.py --manifest manifests/phantom_dr_canonical.json \
  --metrics dino gme --device cuda:0 \
  --dino-repo /path/to/dinov2 --dino-weights /path/to/dinov2_vits14_pretrain.pth \
  --gme-path /path/to/gme-Qwen2-VL-7B-Instruct \
  --output results/phantom_dr_canonical.json
```

`score = (dino + gme) / 2`, averaged per sample, then over samples. Add `clip` (with `--clip-path`) or `psnr` as needed. VC results also include the f21/f33/f49 temporal score.

## 4. Summarize

```bash
python summarize.py results/*.json --output summary.json
python summarize.py results/*.json --external-scores conventional.json --output correlation.json
```

Reports per-model scores, copying gain (oracle − canonical) and Pearson/Spearman correlation with external scores (a JSON map from model ID to score).

## Tests

```bash
python -m unittest discover -s tests -v
```

See `PROTOCOL.md` for preprocessing details and differences from the original scripts.
