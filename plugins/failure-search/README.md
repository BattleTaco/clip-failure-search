# Failure search plugin for FiftyOne

Select a few images your model gets wrong, run **Find look-alikes of failures**, and the App shows
the most similar samples, most similar first, tagged `to_label`. Label those next.

![Three selected school buses found twelve more](assets/results.jpg)

It is plain nearest-neighbour search in CLIP space, the variant that did best in a pre-registered
study of hard-example mining ([clip-hard-example-mining](https://github.com/BattleTaco/clip-hard-example-mining),
[doi:10.5281/zenodo.24983331](https://doi.org/10.5281/zenodo.24983331)): on the failing classes it
beat random labeling by +2 to +10 points at the same budget, at about 2 points cost to the other
classes. So it is a way to spend labels where the model is weak, not a free win.

## Install

```shell
fiftyone plugins download https://github.com/BattleTaco/clip-failure-search --plugin-names @battletaco/failure-search
fiftyone plugins requirements @battletaco/failure-search --install
```

## Use

1. Select the failures in the grid (for example, after filtering to samples whose prediction is
   wrong).
2. Open the operator browser (backtick key) and run **Find look-alikes of failures**.

![The operator form](assets/form.jpg)

| Option | What it does |
|---|---|
| Search in | The current view (default) or the whole dataset. The selected samples are never returned. |
| Looks like / Not like | Optional text to steer toward or away from, e.g. "a school bus at night". Works on its own with no selection. |
| How many results | Top k. |
| Search around each failure separately | Rank by the closest failure instead of the mean, for failures that look different from each other. |
| Skip near-duplicates | Drop results that are near copies of a higher-ranked result. |
| Tag results | Tag to add (default `to_label`); empty to skip. |
| Embeddings field | Where CLIP ViT-B/32 vectors are stored (default `clip_embeddings`). Computed the first time, then reused. |
| Score field | Where each result's score is stored (default `failure_search_score`); empty to skip. |

The first run embeds every sample in the search scope, which takes a while on CPU for large
datasets. To do that ahead of time, or from a script:

```python
import fiftyone as fo
from clip_failure_search.fiftyone_utils import ensure_embeddings, find_lookalikes

dataset = fo.load_dataset("my-dataset")
ensure_embeddings(dataset)

failures = dataset.match_tags("mistake").values("id")
view, hits = find_lookalikes(dataset, failures, k=100, tag="to_label")
session = fo.launch_app(view)
```

Text search needs the vectors in the embeddings field to come from this plugin's CLIP model; with
vectors from another model, image search still works and text search refuses with a clear error.
