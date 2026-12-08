"""A small local web app: pick a folder, drop in a few failure images, get look-alikes to label."""

from __future__ import annotations

import tempfile
from pathlib import Path

from .core import run_search, write_csv
from .embed import Clip, Index, list_images

_state: dict = {"clip": None, "index": None}

INTRO = """# CLIP failure search
Drop in a few images your model gets wrong. This finds the images in your folder that look most like them,
so you can label those next. Default: plain nearest neighbours of the examples, the variant that did best in
[our pre-registered study](https://github.com/BattleTaco/clip-hard-example-mining).
Everything runs on your machine."""


def _clip() -> Clip:
    if _state["clip"] is None:
        _state["clip"] = Clip()
    return _state["clip"]


def build_index(folder, progress=None):
    if not folder or not Path(folder).is_dir():
        return "Pick a folder that exists."
    cb = (lambda d, t: progress(d / max(t, 1), desc=f"embedding {d}/{t}")) if progress else None
    _state["index"] = Index.build(folder, _clip(), progress=cb)
    return f"Indexed {len(_state['index'])} images in {folder}."


def _thumb(path, size=320):
    from PIL import Image

    im = Image.open(path).convert("RGB")
    im.thumbnail((size, size))
    return im


def do_search(folder, files, ex_folder, looks_like, not_like, k, per_example, dedup, progress=None):
    if _state["index"] is None or str(_state["index"].root) != str(Path(folder).resolve()):
        build_index(folder, progress)
    if _state["index"] is None:
        return [], [], None, "Pick a folder that exists."
    examples = [Path(f if isinstance(f, str) else f.name) for f in (files or [])]
    if ex_folder and ex_folder.strip():
        if not Path(ex_folder.strip()).is_dir():
            return [], [], None, "The example folder does not exist."
        examples += list_images(ex_folder.strip())
    if not examples and not looks_like.strip():
        return [], [], None, "Add at least one example image or a description."
    results = run_search(_clip(), _state["index"], examples, k=int(k), looks_like=looks_like,
                         not_like=not_like, per_example=per_example, dedup=0.95 if dedup else None)
    out = Path(tempfile.mkdtemp(prefix="cfs_")) / "results.csv"
    write_csv(results, out)
    shown = [(_thumb(p, 160), p.name) for p in examples[:12]]
    gallery = [(_thumb(p), f"#{i}  {s:.3f}  {p.name}") for i, (p, s) in enumerate(results, 1)]
    return shown, gallery, str(out), f"{len(results)} results from {len(_state['index'])} images."


def make_app(pool: str = ""):
    import gradio as gr

    with gr.Blocks(title="CLIP failure search") as demo:
        gr.Markdown(INTRO)
        with gr.Row():
            with gr.Column(scale=1):
                folder = gr.Textbox(label="Image folder to search", value=pool, placeholder=r"C:\data\unlabeled")
                index_btn = gr.Button("Index folder")
                files = gr.File(label="Example images (your model's failures)", file_count="multiple",
                                file_types=["image"])
                ex_folder = gr.Textbox(label="...or a folder of example images", placeholder=r"C:\data\failures")
                looks = gr.Textbox(label="Looks like (optional)", placeholder="a white pickup truck")
                notl = gr.Textbox(label="Not like (optional)", placeholder="a van; a sedan")
                k = gr.Slider(4, 500, value=40, step=4, label="How many results")
                per_ex = gr.Checkbox(label="Match each example separately (for failures that look different)")
                dedup = gr.Checkbox(label="Skip near-copies of earlier results")
                go = gr.Button("Find look-alikes", variant="primary")
                status = gr.Markdown()
            with gr.Column(scale=2):
                shown = gr.Gallery(label="Your examples", columns=8, height=130, object_fit="cover")
                gallery = gr.Gallery(label="Look-alikes found in the folder, most similar first", columns=5,
                                     height=560, object_fit="cover")
                csv = gr.File(label="Ranked list (CSV)")
        def _index(f, progress=gr.Progress()):
            return build_index(f, progress)

        def _search(f, fs, ef, lk, nl, kk, pe, dd, progress=gr.Progress()):
            return do_search(f, fs, ef, lk, nl, kk, pe, dd, progress)

        index_btn.click(_index, [folder], [status])
        go.click(_search, [folder, files, ex_folder, looks, notl, k, per_ex, dedup], [shown, gallery, csv, status])
    return demo


def launch(pool: str = "", port: int = 7860, share: bool = False):
    make_app(pool).launch(server_port=port, share=share, inbrowser=False)
