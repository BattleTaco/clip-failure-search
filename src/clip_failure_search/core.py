"""Glue shared by the command line and the web app."""

from __future__ import annotations

import csv
import shutil
from pathlib import Path

import numpy as np

from .embed import Clip, Index
from .search import Hit, search


def prompts(text: str) -> list[str]:
    """Split 'a pickup truck; a van' into prompts, adding 'a photo of' when missing."""
    out = []
    for t in (s.strip() for s in text.replace("\n", ";").split(";")):
        if t:
            out.append(t if t.lower().startswith(("a photo", "an image", "a picture")) else f"a photo of {t}")
    return out


def run_search(clip: Clip, index: Index, example_paths: list[str | Path], k: int = 50,
               looks_like: str = "", not_like: str = "", per_example: bool = False,
               dedup: float | None = None, feedback_rounds: int = 0) -> list[tuple[Path, float]]:
    ex_paths = [Path(p) for p in example_paths]
    examples = clip.embed_images(ex_paths) if ex_paths else None
    if examples is not None:
        examples = examples[np.linalg.norm(examples, axis=1) > 0.5]
    pos, neg = prompts(looks_like), prompts(not_like)
    text_pos = clip.embed_texts(pos) if pos else None
    text_neg = clip.embed_texts(neg) if neg else None
    # Never return the example files themselves if they sit inside the folder.
    resolved = {p.resolve() for p in ex_paths}
    exclude = {i for i, p in enumerate(index.paths) if p.resolve() in resolved}
    hits: list[Hit] = search(index.vectors, examples, k=k, per_example=per_example, text_pos=text_pos,
                             text_neg=text_neg, feedback_rounds=feedback_rounds, dedup=dedup, exclude=exclude)
    return [(index.paths[h.row], h.score) for h in hits]


def write_csv(results: list[tuple[Path, float]], out: str | Path) -> Path:
    out = Path(out)
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["rank", "path", "score"])
        for i, (p, s) in enumerate(results, 1):
            w.writerow([i, str(p), f"{s:.4f}"])
    return out


def copy_results(results: list[tuple[Path, float]], dest: str | Path) -> Path:
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    for i, (p, _) in enumerate(results, 1):
        shutil.copy2(p, dest / f"{i:04d}_{p.name}")
    return dest
