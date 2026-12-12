# clip-failure-search

[![Open in Spaces](https://img.shields.io/badge/%F0%9F%A4%97-Try%20it%20on%20Hugging%20Face-yellow.svg)](https://huggingface.co/spaces/battletaco/clip-failure-search) [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25129462.svg)](https://doi.org/10.5281/zenodo.25129462)

Find more images like the ones your model gets wrong, so you can label those next.

Give it a folder of unlabeled images and a few examples of your model's failures. It ranks the folder by CLIP similarity to the examples and gives you the closest images, as a gallery, a CSV or a folder of copies. It runs locally; nothing is uploaded.

![demo](demo/demo.gif)

**Try it in your browser, no install:** [Hugging Face Space](https://huggingface.co/spaces/battletaco/clip-failure-search) (runs CLIP in the page with transformers.js; rebuild it with `python space/build.py`).

Full video (48 s, 1280×720): [`demo/demo.mp4`](demo/demo.mp4). Or run the Python version in a notebook: [Kaggle notebook](https://www.kaggle.com/code/battletaco/clip-failure-search-demo) (source in [`kaggle/notebook/`](kaggle/notebook/)).

## Why trust it

This is the method that did best in a pre-registered study ([clip-hard-example-mining](https://github.com/BattleTaco/clip-hard-example-mining), [doi:10.5281/zenodo.24983331](https://doi.org/10.5281/zenodo.24983331)): six runs on two car datasets (VMMRdb and Stanford Cars), 5 seeds each, with every analysis rule written down before the run it applies to.

- **It finds what you ask for.** In the study, 44% to 52% of mined images were from the failing classes, against about 20% for random labeling (up to 67% for plain nearest neighbours, which is what this tool does by default).
- **Labeling them fixes the failing classes.** Accuracy on the failing classes beat random labeling in all six runs (+2.0 to +10.4 points at the same label budget) and beat uncertainty sampling in four of six.
- **But it is not free.** It spends more labels on the failing classes, and the other classes lost about 2 points against random in every run. If overall accuracy matters, mix mined images with random ones.
- **Keep it simple.** Text-judged reranking and deduplication never improved on plain nearest neighbours, so they are off by default here.
- **Try text first when the failure has a name.** When CLIP already knows the classes (Stanford Cars), ranking by a text description was about as good as searching with images. Image examples help most when the failure is hard to describe.

### On the demo pool

`demo/benchmark.py` runs on 165 openly licensed photos of six kinds of vehicle from Wikimedia Commons (noisy, as categories there are: some interiors, logos and plates of food). For every group and 20 random sets of 3 examples, the share of the top 10 from the same group:

| group | images | random | image examples | text ("a photo of a fire engine") |
|---|---|---|---|---|
| convertible | 18 | 0.09 | 0.59 | 0.52 |
| fire engine | 30 | 0.17 | 0.78 | 0.80 |
| food truck | 30 | 0.17 | 0.85 | 1.00 |
| pickup truck | 30 | 0.17 | 0.60 | 0.60 |
| school bus | 27 | 0.15 | 1.00 | 1.00 |
| station wagon | 30 | 0.17 | 0.83 | 0.97 |

Mean: random 0.15, image examples 0.78. These groups are easy to name, so text does as well; that matches the study.

## Install

```bash
pip install "clip-failure-search[app] @ git+https://github.com/BattleTaco/clip-failure-search"
```

Needs Python 3.10+ and PyTorch (CPU is fine for a few thousand images; a GPU is faster). The first run downloads CLIP ViT-B/32 (about 600 MB) from Hugging Face, pinned to the revision the study used.

## Use

**Web app**

```bash
clip-failure-search app my_unlabeled_photos/
```

Open http://localhost:7860, drop in some failure images (or point it at a folder of them), and press *Find look-alikes*. Optional: a description to steer toward ("Looks like") and away from ("Not like").

**Command line**

```bash
# rank the folder by similarity to the failures; write a CSV and copy the top 200 out for labeling
clip-failure-search search my_unlabeled_photos/ --examples failures/ --k 200 --csv picks.csv --copy-to to_label/

# no example images: search by description
clip-failure-search search my_unlabeled_photos/ --looks-like "a pickup truck at night" --not-like "an SUV"
```

Options: `--per-example` ranks by the closest example instead of the average (use it when your failures look different from each other); `--dedup 0.95` skips near-copies of earlier results.

Embeddings are cached in `<folder>/.clip_failure_search/`; adding images to the folder only embeds the new ones.

**Python**

```python
from clip_failure_search.embed import Clip, Index
from clip_failure_search.core import run_search

clip = Clip()
index = Index.build("my_unlabeled_photos", clip)
for path, score in run_search(clip, index, ["fail1.jpg", "fail2.jpg"], k=50):
    print(score, path)
```

`clip_failure_search.search.search(pool_vectors, example_vectors, k=...)` works on any unit-normalized embeddings, if you already have your own.

**FiftyOne**

If your data lives in [FiftyOne](https://github.com/voxel51/fiftyone), the [failure-search plugin](plugins/failure-search/) adds a *Find look-alikes of failures* operator to the App: select the failures in the grid, run it, and the closest samples come back ranked and tagged `to_label`.

```bash
fiftyone plugins download https://github.com/BattleTaco/clip-failure-search --plugin-names @battletaco/failure-search
fiftyone plugins requirements @battletaco/failure-search --install
```

The same thing from Python: `clip_failure_search.fiftyone_utils.find_lookalikes(view, failure_ids, k=100)`.

## Reproduce the demo

```bash
python demo/fetch_demo_images.py   # 168 thumbnails, about 10 MB, CC0 / public domain / CC BY only
# move three school-bus photos into demo/examples/ (the video uses school_bus_001, _003, _006)
python demo/benchmark.py
python demo/make_video.py          # demo/demo.mp4 and demo/demo.gif, from real search results
```

## Limits

- CLIP similarity, not your model's notion of similarity. It finds images that look alike to CLIP; whether your model learns from them is what the study measured, on cars.
- The study covered whole classes of cars with ResNet classifiers. Other domains (medical, satellite, documents) are untested; CLIP may know them poorly.
- The tool doesn't label anything. It picks what to label.

## Credits and license

Code: MIT. Demo photos: Wikimedia Commons contributors, under CC0, public domain or CC BY; each image's author, license and source page are in [`demo/CREDITS.csv`](demo/CREDITS.csv). CLIP: Radford et al., 2021 (OpenAI).

## Citing

If this tool helps your work, cite it as [doi:10.5281/zenodo.25129462](https://doi.org/10.5281/zenodo.25129462) (all versions), or use GitHub's "Cite this repository" button, which reads [`CITATION.cff`](CITATION.cff). For the method and its evidence, cite the study: [doi:10.5281/zenodo.24983331](https://doi.org/10.5281/zenodo.24983331).
