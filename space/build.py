"""Build the static Hugging Face Space: the demo pool, its CLIP embeddings and the page.

    python demo/fetch_demo_images.py      # once, downloads the demo pool
    python space/build.py                 # writes space/dist/

The pool is embedded here in Python with the same pinned CLIP weights the study and the CLI use.
In the browser, transformers.js embeds only what the visitor drops in, with the ONNX export of the
same model, so nothing is uploaded anywhere.
"""

from __future__ import annotations

import base64
import csv
import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

from clip_failure_search.embed import Clip, list_images

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "demo"
OUT = Path(__file__).resolve().parent / "dist"
THUMB = 360


def main() -> None:
    credits = {Path(r["file"]).name: r for r in csv.DictReader(open(DEMO / "CREDITS.csv",
                                                                     encoding="utf-8"))}
    pool = list_images(DEMO / "images")
    examples = list_images(DEMO / "examples")
    clip = Clip()
    vecs = clip.embed_images(pool).astype(np.float32)

    if OUT.exists():
        shutil.rmtree(OUT)
    (OUT / "img").mkdir(parents=True)
    (OUT / "examples").mkdir()
    items = []
    for p in pool:
        im = Image.open(p).convert("RGB")
        im.thumbnail((THUMB, THUMB))
        im.save(OUT / "img" / p.name, quality=85)
        c = credits.get(p.name, {})
        items.append({"file": f"img/{p.name}", "group": p.parent.name.replace("_", " "),
                      "author": c.get("author", ""), "license": c.get("license", ""),
                      "source": c.get("source", "")})
    for p in examples:
        im = Image.open(p).convert("RGB")
        im.thumbnail((THUMB, THUMB))
        im.save(OUT / "examples" / p.name, quality=85)
    data = {"model": clip.name, "dim": int(vecs.shape[1]), "items": items,
            "vectors": base64.b64encode(vecs.tobytes()).decode(),
            "examples": [f"examples/{p.name}" for p in examples]}
    (OUT / "pool.json").write_text(json.dumps(data))
    here = Path(__file__).resolve().parent
    for f in ("index.html", "README.md"):
        shutil.copy(here / f, OUT / f)
    shutil.copy(DEMO / "CREDITS.csv", OUT / "CREDITS.csv")
    print(f"{len(items)} pool images, {len(examples)} examples -> {OUT}")


if __name__ == "__main__":
    main()
