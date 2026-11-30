# API-compatible proxy (Seedance, Kling)

Closed-source APIs don't expose the denoising trajectory, so anchored evaluation can't run on them directly. For Seedance 2.0 and Kling O3, the paper's appendix ("API-Compatible Closed-Source Comparison") uses an approximation instead: each model gets the VC warped video, three subject references and a text prompt, and completes the missing regions.

| File | Contents |
|---|---|
| `prompt_template.txt` | Task prompt; replace `{caption}` with the sample caption |
| `prompts30.json` | Captions for the 30 VC objects used in the paper |

## Building a request

For each object in `prompts30.json`:

1. **Video input**: the warped frames from `vc100/inputs/<category>/warp/` in the [data](https://huggingface.co/datasets/ZunWang/Anchored_Evaluation), encoded as a video.
2. **Image inputs**: the three canonical references, `main_near_0.png`, `main_near_1.png` and `main_far.png` from `vc100/inputs/<category>/refs/`.
3. **Text**: `prompt_template.txt` with `{caption}` replaced by the caption.

```python
import json
template = open("prompt_template.txt").read()
prompts = {k: template.replace("{caption}", v) for k, v in json.load(open("prompts30.json")).items()}
```

Request syntax differs by provider; follow each API's documentation. We sampled twice per object and kept the output whose average color was closer to white, since the benchmark backgrounds are white. GT videos are used only for scoring.

This proxy can't control provider-side inference, so treat it as complementary to anchored evaluation, not equivalent to it.
