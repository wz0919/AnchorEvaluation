# Beyond Copy-Paste: How Well Do Subject-Driven Video Models Understand Their Subjects?

[![arXiv](https://img.shields.io/badge/arXiv-2611.38456-b31b1b?style=flat-square)](https://arxiv.org/abs/2611.38456)
[![NeurIPS 2026](https://img.shields.io/badge/NeurIPS-2026-4b44ce?style=flat-square)](https://arxiv.org/abs/2611.38456)
[![Project page](https://img.shields.io/badge/Project-Page-2a9d8f?style=flat-square)](https://zunwang1.github.io/AnchorEvaluation)
[![Data](https://img.shields.io/badge/Data-Hugging%20Face-f4a261?style=flat-square&logo=huggingface&logoColor=white)](https://huggingface.co/datasets/ZunWang/Anchored_Evaluation)

[Zun Wang](https://zunwang1.github.io/)<sup>1</sup>, [Kenan Deng](https://scholar.google.com/citations?user=zNdFDgoAAAAJ)<sup>2</sup>, Daniel Blackburn<sup>2</sup>, Linlin Lu<sup>2</sup>, [Junbang Liang](https://scholar.google.com/citations?user=MiN5SNQAAAAJ)<sup>2</sup>, [Yu Lou](https://scholar.google.com/citations?user=PKUbHusAAAAJ)<sup>2</sup>, [Mohit Bansal](https://www.cs.unc.edu/~mbansal/)<sup>1</sup>, [Shan Yang](https://shanyang.me/)<sup>2</sup>
<br><sup>1</sup>UNC Chapel Hill &nbsp; <sup>2</sup>Amazon

![Conventional vs. anchored evaluation](website/assets/method.png)

Anchored evaluation tests whether a subject-driven video model understands its subject or only copies the reference images. It uses two tasks:

- **Degradation recovery (DR)**: restore a noised target video of the subject.
- **Viewpoint control (VC)**: render the subject from a new camera view, guided by warped frames.

Each model runs twice, once with canonical references and once with oracle references (frames of the target itself). The copying gain is the score difference between the two runs.

## Repository

| Directory | Contents | Docs |
|---|---|---|
| `inference/` | Phantom and VACE inference for free generation, DR and VC, plus a model-agnostic sampler | [inference/README.md](inference/README.md) |
| `evaluation/` | DINOv2/GME scoring, canonical/oracle summaries, copying gain, correlations | [evaluation/README.md](evaluation/README.md), [evaluation/PROTOCOL.md](evaluation/PROTOCOL.md) |
| `api_proxy/` | Prompt template and captions for the Seedance/Kling comparison | [api_proxy/README.md](api_proxy/README.md) |
| `website/` | Project page source (open `website/index.html` locally) | [Live page](https://zunwang1.github.io/AnchorEvaluation) |

Inference and evaluation use separate environments. Model weights are not included; the READMEs link them.

## Getting started

**1. Get the data.** Both benchmarks are on [Hugging Face](https://huggingface.co/datasets/ZunWang/Anchored_Evaluation).

```bash
huggingface-cli download --repo-type dataset ZunWang/Anchored_Evaluation --local-dir data
```

- **DR91** (`data/dr91/`). The paper's DR set has 100 product videos selected from public Amazon uploads (67 categories). We cannot redistribute the videos, so we release their content IDs with scripts that download and rebuild the clips. 9 of the 100 content IDs no longer resolve, so the public set has 91 videos (63 categories). Rebuild it with:

  ```bash
  pip install -r data/dr91/requirements.txt   # also needs FFmpeg
  python data/dr91/process.py --ids data/dr91/content_ids.txt --output data/dr91/processed --cache data/dr91/cache
  ```

  The unavailable IDs and the output format are listed in `data/dr91/README.md`.

- **VC100** (`data/vc100/`). 100 OmniObject3D objects with warps, masks, references and GT, ready to use. `data/vc100/README.md` explains the `paper` and `legacy` reference variants.

**2. Generate videos.** Run DR and VC with canonical and oracle references; see [inference/README.md](inference/README.md) for commands and default settings.

**3. Evaluate.** Build manifests, score with DINOv2 and GME, then summarize copying gain; see [evaluation/README.md](evaluation/README.md).

## Using your own model

The method only changes the sampling loop, so it works with any flow-matching video model. [Integrating your own model](inference/README.md#integrating-your-own-model) gives the pseudocode and a drop-in sampler (`inference/anchored/sampler.py`).

## Closed-source models

APIs such as Seedance and Kling don't expose the sampling loop. The paper compares them with an API-compatible approximation on 30 VC objects; [api_proxy/README.md](api_proxy/README.md) has the prompts and how to build the requests.

## Citation

```bibtex
@inproceedings{
wang2026beyond,
title={Beyond Copy-Paste: How Well Do Subject-Driven Video Models Understand Their Subjects?},
author={Zun Wang and Kenan Deng and Daniel Blackburn and Linlin Lu and Junbang Liang and Yu Lou and Mohit Bansal and Shan Yang},
booktitle={The Fortieth Annual Conference on Neural Information Processing Systems},
year={2026},
url={https://arxiv.org/abs/2611.38456}
}
```
