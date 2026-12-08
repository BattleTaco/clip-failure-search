"""CLIP image and text embeddings, with an on-disk cache per image folder."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

MODEL = "openai/clip-vit-base-patch32"
REVISION = "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"  # the weights used in the study
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif", ".tif", ".tiff"}
CACHE_DIR = ".clip_failure_search"


def normalize(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    if x.ndim == 1:
        return x / max(float(np.linalg.norm(x)), 1e-12)
    return x / np.clip(np.linalg.norm(x, axis=1, keepdims=True), 1e-12, None)


def list_images(folder: str | Path) -> list[Path]:
    folder = Path(folder)
    return sorted(p for p in folder.rglob("*")
                  if p.suffix.lower() in IMAGE_EXTS and CACHE_DIR not in p.parts and p.is_file())


class Clip:
    """CLIP through Hugging Face transformers. Loads lazily; uses the GPU if there is one."""

    def __init__(self, model: str = MODEL, revision: str | None = REVISION, device: str | None = None,
                 batch_size: int = 64):
        import torch
        from transformers import CLIPModel, CLIPProcessor

        self.name = model
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.batch_size = batch_size
        self.model = CLIPModel.from_pretrained(model, revision=revision).to(self.device).eval()
        self.processor = CLIPProcessor.from_pretrained(model, revision=revision)

    @staticmethod
    def _features(out):
        # transformers 4.x returns a tensor; 5.x returns an output object with pooler_output.
        return out.pooler_output if hasattr(out, "pooler_output") else out

    def embed_images(self, paths: list[str | Path], progress=None) -> np.ndarray:
        import torch
        from PIL import Image

        out = []
        for s in range(0, len(paths), self.batch_size):
            imgs = []
            for p in paths[s:s + self.batch_size]:
                try:
                    imgs.append(Image.open(p).convert("RGB"))
                except Exception:  # unreadable file: a zero vector never matches anything
                    imgs.append(None)
            ok = [im for im in imgs if im is not None]
            feats = np.zeros((len(imgs), self.model.config.projection_dim), dtype=np.float32)
            if ok:
                px = self.processor(images=ok, return_tensors="pt")["pixel_values"].to(self.device)
                with torch.no_grad():
                    f = self._features(self.model.get_image_features(pixel_values=px)).float().cpu().numpy()
                rows = [i for i, im in enumerate(imgs) if im is not None]
                feats[rows] = normalize(f)
            out.append(feats)
            if progress:
                progress(min(s + self.batch_size, len(paths)), len(paths))
        return np.concatenate(out) if out else np.zeros((0, 512), dtype=np.float32)

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        import torch

        tok = self.processor(text=texts, return_tensors="pt", padding=True).to(self.device)
        with torch.no_grad():
            f = self._features(self.model.get_text_features(**tok)).float().cpu().numpy()
        return normalize(f)


class Index:
    """Embeddings for every image under a folder, cached in <folder>/.clip_failure_search/.

    Re-indexing only embeds files that are new or changed (by size and modification time).
    """

    def __init__(self, root: Path, paths: list[Path], vectors: np.ndarray, model: str):
        self.root, self.paths, self.vectors, self.model = Path(root), list(paths), vectors, model

    @classmethod
    def build(cls, folder: str | Path, clip: "Clip", progress=None) -> "Index":
        root = Path(folder).resolve()
        cache = root / CACHE_DIR
        files = list_images(root)
        keys = [cls._key(root, p) for p in files]
        old = {}
        if (cache / "index.json").exists():
            meta = json.loads((cache / "index.json").read_text())
            if meta.get("model") == clip.name:
                vecs = np.load(cache / "vectors.npy")
                old = {k: vecs[i] for i, k in enumerate(meta["keys"])}
        todo = [p for p, k in zip(files, keys) if k not in old]
        new = dict(zip([cls._key(root, p) for p in todo], clip.embed_images(todo, progress))) if todo else {}
        dim = clip.model.config.projection_dim
        vectors = np.stack([old.get(k, new.get(k)) for k in keys]) if keys else np.zeros((0, dim), np.float32)
        cache.mkdir(exist_ok=True)
        np.save(cache / "vectors.npy", vectors.astype(np.float32))
        (cache / "index.json").write_text(json.dumps({"model": clip.name, "keys": keys}))
        return cls(root, files, vectors.astype(np.float32), clip.name)

    @staticmethod
    def _key(root: Path, p: Path) -> str:
        st = p.stat()
        return f"{p.relative_to(root).as_posix()}|{st.st_size}|{int(st.st_mtime)}"

    def __len__(self):
        return len(self.paths)
