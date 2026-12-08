"""Render the demo video from real search results.

    python demo/fetch_demo_images.py   # once
    python demo/make_video.py          # writes demo/demo.mp4 and demo/demo.gif

Every result grid in the video is computed here by the same search the app uses; nothing is mocked.
Needs the examples in demo/examples (three school-bus photos moved out of demo/images).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from clip_failure_search.embed import Clip, Index, list_images  # noqa: E402
from clip_failure_search.search import search  # noqa: E402

W, H, FPS = 1280, 720, 30
BG, FG, MUTED, ACCENT, GOOD, BAD = (17, 19, 24), (240, 240, 240), (160, 165, 175), (234, 88, 12), (34, 197, 94), (90, 95, 105)


def font(size, bold=False):
    import matplotlib

    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    return ImageFont.truetype(str(Path(matplotlib.get_data_path()) / "fonts" / "ttf" / name), size)


def canvas():
    return Image.new("RGB", (W, H), BG)


def text(d, xy, s, size=36, bold=False, fill=FG, anchor="la"):
    d.text(xy, s, font=font(size, bold), fill=fill, anchor=anchor)


def tile(path, size):
    im = Image.open(path).convert("RGB")
    s = min(im.size)
    im = im.crop(((im.width - s) // 2, (im.height - s) // 2, (im.width + s) // 2, (im.height + s) // 2))
    return im.resize((size, size), Image.LANCZOS)


def grid(img, paths, x0, y0, cols, size, gap=8, marks=None, n_show=None):
    d = ImageDraw.Draw(img)
    for i, p in enumerate(paths[: n_show if n_show is not None else len(paths)]):
        x, y = x0 + (i % cols) * (size + gap), y0 + (i // cols) * (size + gap)
        img.paste(tile(p, size), (x, y))
        if marks is not None:
            d.rectangle([x - 3, y - 3, x + size + 2, y + size + 2], outline=GOOD if marks[i] else BAD, width=5)


def card(lines, sub=None):
    img = canvas()
    d = ImageDraw.Draw(img)
    y = H // 2 - 40 * len(lines)
    for s, size, bold, color in lines:
        text(d, (W // 2, y), s, size, bold, color, anchor="mm")
        y += int(size * 1.6)
    if sub:
        text(d, (W // 2, H - 60), sub, 22, False, MUTED, anchor="mm")
    return img


def header(img, title, sub=None):
    d = ImageDraw.Draw(img)
    text(d, (60, 40), title, 38, True)
    if sub:
        text(d, (60, 95), sub, 24, False, MUTED)


def main():
    pool_dir, ex_dir = ROOT / "demo" / "images", ROOT / "demo" / "examples"
    clip = Clip()
    index = Index.build(pool_dir, clip)
    examples = list_images(ex_dir)
    target = examples[0].parent.name if examples[0].parent != ex_dir else "school_bus"
    groups = np.array([p.parent.name for p in index.paths])
    hits = search(index.vectors, clip.embed_images(examples), k=20)
    found = [index.paths[h.row] for h in hits]
    found_ok = [groups[h.row] == target for h in hits]
    rng = np.random.default_rng(1)
    rand_rows = rng.choice(len(index), 20, replace=False)
    rand = [index.paths[r] for r in rand_rows]
    rand_ok = [groups[r] == target for r in rand_rows]
    n_target = int((groups == target).sum())
    print(f"search {sum(found_ok)}/20, random {sum(rand_ok)}/20, {n_target} of {len(index)} in pool")

    scenes = []  # (image or callable(t), seconds)

    scenes.append((card([("clip-failure-search", 64, True, FG),
                         ("Find more images like the ones your model gets wrong", 32, False, MUTED)],
                        "open source, MIT  -  github.com/BattleTaco/clip-failure-search"), 3.5))

    img = canvas()
    header(img, "1. Your model keeps getting these wrong", "three misclassified photos (here: school buses)")
    for i, p in enumerate(examples[:3]):
        img.paste(tile(p, 300), (120 + i * 360, 200))
    scenes.append((img, 4))

    img = canvas()
    header(img, f"2. More like them hide in {len(index)} unlabeled photos",
           "six kinds of vehicle (and some noise), openly licensed from Wikimedia Commons")
    sample = [index.paths[r] for r in np.random.default_rng(0).choice(len(index), 60, replace=False)]
    grid(img, sample, 60, 150, 15, 72, gap=6)
    scenes.append((img, 4))

    img = canvas()
    header(img, "Labeling 20 at random", f"{sum(rand_ok)} of 20 are school buses (they are {n_target / len(index):.0%} of the pool)")
    grid(img, rand, 95, 170, 10, 100, gap=10, marks=rand_ok)
    d = ImageDraw.Draw(img)
    text(d, (W // 2, 600), "green = same kind as the failures", 22, False, MUTED, anchor="mm")
    scenes.append((img, 4.5))

    def reveal(t, total=5.5):
        img = canvas()
        header(img, "clip-failure-search: top 20 look-alikes",
               f"{sum(found_ok)} of 20 are school buses  -  nearest neighbours of the 3 examples in CLIP space")
        n = min(20, int(t / 2.0 * 20) + 1)
        grid(img, found, 95, 170, 10, 100, gap=10, marks=found_ok, n_show=n)
        d = ImageDraw.Draw(img)
        text(d, (W // 2, 600), "same search, same pool, no labels used", 22, False, MUTED, anchor="mm")
        return img
    scenes.append((reveal, 5.5))

    img = canvas()
    header(img, "3. Same search in the local web app", "or from the command line; nothing leaves your machine")
    shot = Image.open(ROOT / "demo" / "assets" / "app_screenshot.jpg").convert("RGB")
    shot = shot.resize((880, 550), Image.LANCZOS)
    ImageDraw.Draw(img).rectangle([196, 146, 1084, 704], outline=(60, 64, 72), width=4)
    img.paste(shot, (200, 150))
    scenes.append((img, 5))

    img = canvas()
    header(img, "Not a lucky pick",
           "every group, 20 random sets of 3 examples: share of the top 10 from the same group")
    bench = bench_numbers(index, groups)
    d = ImageDraw.Draw(img)
    for i, (g, r, nn) in enumerate(bench):
        y = 175 + i * 70
        text(d, (300, y + 18), g.replace("_", " "), 26, False, FG, anchor="rm")
        d.rectangle([330, y, 330 + int(r * 800), y + 24], fill=BAD)
        d.rectangle([330, y + 28, 330 + int(nn * 800), y + 52], fill=ACCENT)
        text(d, (340 + int(nn * 800), y + 40), f"{nn:.0%}", 22, True, FG, anchor="lm")
        text(d, (340 + int(r * 800), y + 12), f"{r:.0%}", 18, False, MUTED, anchor="lm")
    d.rectangle([330, 615, 352, 637], fill=BAD)
    text(d, (362, 626), "random", 22, False, MUTED, anchor="lm")
    d.rectangle([500, 615, 522, 637], fill=ACCENT)
    text(d, (532, 626), "clip-failure-search", 22, False, MUTED, anchor="lm")
    scenes.append((img, 6))

    scenes.append((card([("Does labeling them fix the model?", 44, True, FG),
                         ("6 pre-registered runs, 2 car datasets, 5 seeds each:", 28, False, FG),
                         ("+2 to +10 points on the failing classes vs random labeling", 28, True, ACCENT),
                         ("cost: about 2 points on the other classes, so mix in random picks", 26, False, MUTED)],
                        "paper and data: github.com/BattleTaco/clip-hard-example-mining  -  doi:10.5281/zenodo.24983331"), 7))

    img = canvas()
    header(img, "Try it")
    d = ImageDraw.Draw(img)
    mono = ImageFont.truetype(str(Path(__import__("matplotlib").get_data_path()) / "fonts" / "ttf" / "DejaVuSansMono.ttf"), 20)
    cmds = ["pip install \"clip-failure-search[app] @ git+https://github.com/BattleTaco/clip-failure-search\"",
            "",
            "clip-failure-search app  my_unlabeled_photos/",
            "clip-failure-search search my_unlabeled_photos/ --examples failures/ --copy-to to_label/"]
    d.rounded_rectangle([60, 160, W - 60, 400], 12, fill=(30, 33, 40))
    for i, c in enumerate(cmds):
        d.text((90, 190 + i * 52), c, font=mono, fill=FG)
    text(d, (60, 470), "Works on any image folder. GPU optional. CLIP ViT-B/32, MIT license.", 28, False, MUTED)
    scenes.append((img, 6))

    scenes.append((card([("Demo photos: Wikimedia Commons contributors", 30, False, FG),
                         ("CC0, public domain and CC BY; authors and licenses in demo/CREDITS.csv", 24, False, MUTED)]), 3))

    write(scenes)


def bench_numbers(index, groups, k=10, draws=20):
    rng = np.random.default_rng(0)
    out = []
    for g in sorted(set(groups)):
        rows = np.where(groups == g)[0]
        nn = []
        for _ in range(draws):
            ex = rng.choice(rows, 3, replace=False)
            hits = search(index.vectors, index.vectors[ex], k=k, exclude=set(ex.tolist()))
            nn.append(np.mean([groups[h.row] == g for h in hits]))
        out.append((g, (len(rows) - 3) / (len(groups) - 3), float(np.mean(nn))))
    return out


def write(scenes, fade=0.35):
    import imageio.v2 as imageio

    frames = []
    for s, secs in scenes:
        n = int(secs * FPS)
        for i in range(n):
            t = i / FPS
            im = s(t) if callable(s) else s
            a = min(1.0, t / fade, (secs - t) / fade)
            if a < 1:
                im = Image.blend(canvas(), im, max(a, 0.0))
            frames.append(np.asarray(im))
    mp4 = ROOT / "demo" / "demo.mp4"
    with imageio.get_writer(mp4, fps=FPS, codec="libx264", quality=8, macro_block_size=16,
                            ffmpeg_params=["-pix_fmt", "yuv420p"]) as w:
        for f in frames:
            w.append_data(f)
    gif = ROOT / "demo" / "demo.gif"
    small = [Image.fromarray(f).resize((640, 360), Image.LANCZOS) for f in frames[::3]]
    small[0].save(gif, save_all=True, append_images=small[1:], duration=100, loop=0, optimize=True)
    print("wrote", mp4, "and", gif, f"({len(frames) / FPS:.0f} s)")


if __name__ == "__main__":
    main()
