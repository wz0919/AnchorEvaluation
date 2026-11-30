# Scoring protocol

## Preprocessing

- **DR:** crop each annotated bbox (normalized xywh). DINO sees a 224 letterbox (bicubic, gray padding); GME sees the raw crop. Cells are averaged within a video, then videos are averaged.
- **VC:** resize predictions to GT size, then center-crop to 480 (`vc-center480`, default) on frames 20/32/48 (zero-based). DINO uses Resize(224) + CenterCrop(224); GME sees the raw crop. `vc-object5pct` instead crops the GT object-mask box with 5% padding.
- **GME:** `vendor/gme_model.py` from OpenS2V-Nexus (FP16, last-token embedding). Only change: `use_fast=False` for the processor.

## Notes

- The paper text describes mask-based VC crops, but the original metric script used center crops. Both are available.
- DR targets are decoded from the reconstructed videos by default, not the original cached JPEGs.
- Samples are weighted equally. Some old VC summaries weighted the pick50/pick36 groups equally instead.
- Missing videos or failed metrics abort the run rather than being skipped.
