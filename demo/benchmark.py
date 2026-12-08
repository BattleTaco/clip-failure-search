"""How often are the top results from the same group as the examples? Run on the demo pool.

    python demo/benchmark.py            # needs demo/images (python demo/fetch_demo_images.py)

For each group (folder) and each of 20 random draws, 3 images of the group are the examples
and the rest of the folder is the pool. Precision@k is the share of the top k results from the
same group; "random" is the group's share of the pool. Folder names are never given to the search.
The groups are noisy (Commons categories include details, interiors and food photos), so this
is a floor on how well it does on clean data, not a ceiling.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from clip_failure_search.embed import Clip, Index  # noqa: E402
from clip_failure_search.search import search  # noqa: E402

K = 10
DRAWS = 20


def main(folder="demo/images"):
    clip = Clip()
    index = Index.build(folder, clip)
    groups = np.array([p.parent.name for p in index.paths])
    rng = np.random.default_rng(0)
    print(f"{len(index)} images, {len(set(groups))} groups, {DRAWS} draws of 3 examples each\n")
    print(f"| group | images | random P@{K} | nearest-neighbour P@{K} | text only P@{K} |")
    print("|---|---|---|---|---|")
    allnn, allrand = [], []
    for g in sorted(set(groups)):
        rows = np.where(groups == g)[0]
        text = clip.embed_texts([f"a photo of a {g.replace('_', ' ')}"])
        nn, rnd, txt = [], [], []
        for _ in range(DRAWS):
            ex = rng.choice(rows, 3, replace=False)
            hits = search(index.vectors, index.vectors[ex], k=K, exclude=set(ex.tolist()))
            nn.append(np.mean([groups[h.row] == g for h in hits]))
            rnd.append((len(rows) - 3) / (len(groups) - 3))
            th = search(index.vectors, None, k=K, text_pos=text[0], exclude=set(ex.tolist()))
            txt.append(np.mean([groups[h.row] == g for h in th]))
        allnn += nn
        allrand += rnd
        print(f"| {g} | {len(rows)} | {np.mean(rnd):.2f} | {np.mean(nn):.2f} | {np.mean(txt):.2f} |")
    print(f"\nMean over groups: random {np.mean(allrand):.2f}, nearest neighbours {np.mean(allnn):.2f}")


if __name__ == "__main__":
    main(*sys.argv[1:])
