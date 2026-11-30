import importlib.metadata
import os
from pathlib import Path

from .core import center_crop, file_hash, letterbox, psnr


class Metrics:
    def __init__(self, names, device, dino_repo=None, dino_weights=None, gme_path=None, clip_path=None):
        self.names, self.device = names, device
        self.info = {"metrics": names, "device": device, "versions": {}}
        self.torch = None
        if any(n != "psnr" for n in names):
            os.environ.setdefault("XFORMERS_DISABLED", "1")
            os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
            import torch
            self.torch = torch
        for package in ["numpy", "Pillow", "av", "torch", "torchvision", "transformers"]:
            try:
                self.info["versions"][package] = importlib.metadata.version(package)
            except importlib.metadata.PackageNotFoundError:
                pass
        if "dino" in names:
            from torchvision import transforms as T
            if not dino_repo or not dino_weights:
                raise ValueError("DINO requires --dino-repo and --dino-weights (explicit local source and checkpoint)")
            self.dino = self.torch.hub.load(str(dino_repo), "dinov2_vits14", source="local", pretrained=False)
            state = self.torch.load(dino_weights, map_location="cpu", weights_only=True)
            self.dino.load_state_dict(state, strict=True)
            self.dino.to(device).eval()
            normalize = [T.ToTensor(), T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])]
            self.dino_dr = T.Compose(normalize)
            self.dino_vc = T.Compose([T.Resize(224, interpolation=T.InterpolationMode.BICUBIC), T.CenterCrop(224)] + normalize)
            self.info["dino"] = {"architecture": "dinov2_vits14", "weights_sha256": file_hash(dino_weights),
                                 "source": str(Path(dino_repo).resolve())}
        if "gme" in names:
            if not gme_path:
                raise ValueError("GME requires --gme-path")
            from vendor.gme_model import GmeQwen2VL
            self.gme = GmeQwen2VL(model_path=str(gme_path), device=device, device_map=device)
            self.info["gme"] = {"checkpoint": str(Path(gme_path).resolve()), "wrapper_sha256": file_hash(Path(__file__).parents[1] / "vendor/gme_model.py"),
                                "dtype": "float16", "processor_use_fast": False, "min_image_tokens": 256, "max_image_tokens": 1280, "max_length": 1800}
        if "clip" in names:
            if not clip_path:
                raise ValueError("CLIP requires --clip-path")
            from transformers import CLIPImageProcessor, CLIPModel
            self.clip_processor = CLIPImageProcessor.from_pretrained(clip_path, local_files_only=True)
            self.clip = CLIPModel.from_pretrained(clip_path, local_files_only=True).to(device).eval()
            self.info["clip"] = {"checkpoint": str(Path(clip_path).resolve()), "crop": "center square then CLIP processor"}

    def encode(self, im, protocol):
        result = {}
        if self.torch is None:
            return result
        with self.torch.inference_mode():
            if "dino" in self.names:
                x = self.dino_dr(letterbox(im)) if protocol == "dr-bbox" else self.dino_vc(im)
                result["dino"] = self.torch.nn.functional.normalize(self.dino(x.unsqueeze(0).to(self.device)), dim=1)
            if "gme" in self.names:
                result["gme"] = self.gme.get_image_embeddings(images=[im], batch_size=1, show_progress_bar=False)
            if "clip" in self.names:
                inputs = self.clip_processor(images=[center_crop(im, max(im.size))], return_tensors="pt").to(self.device)
                result["clip"] = self.torch.nn.functional.normalize(self.clip.get_image_features(**inputs), dim=-1)
        for name, vector in result.items():
            if not self.torch.isfinite(vector).all() or self.torch.linalg.vector_norm(vector.float()).item() == 0:
                raise ValueError(f"Invalid {name} embedding")
        return result

    def score(self, pred, target, protocol):
        a, b = self.encode(pred, protocol), self.encode(target, protocol)
        result = {}
        for name in a:
            if name == "gme":
                value = self.torch.nn.functional.cosine_similarity(a[name], b[name], dim=-1).item()
            else:
                value = (a[name] * b[name]).sum(dim=-1).item()
            result[name] = value
        if "psnr" in self.names:
            result["psnr"] = psnr(pred, target)
        if "dino" in result and "gme" in result:
            result["score"] = (result["dino"] + result["gme"]) / 2
        return result
