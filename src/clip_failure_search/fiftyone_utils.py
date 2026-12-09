"""Run the failure search on a FiftyOne dataset or view.

    import fiftyone as fo
    from clip_failure_search.fiftyone_utils import find_lookalikes

    dataset = fo.load_dataset("my-dataset")
    failures = dataset.match_tags("mistake").values("id")
    pool = dataset.match_tags("unlabeled")
    view = find_lookalikes(pool, failures, k=100, tag="to_label")
    session = fo.launch_app(view)

CLIP embeddings are stored in a vector field on the dataset (``clip_embeddings`` by default), so
they are computed once. The FiftyOne plugin in ``plugins/failure-search`` calls the same function
from the App.
"""

from __future__ import annotations

import numpy as np

from .core import prompts
from .embed import Clip, normalize
from .search import search

INFO_KEY = "clip_failure_search"


def _owner(dataset, field: str) -> str | None:
    return (dataset.info or {}).get(INFO_KEY, {}).get(field)


def ensure_embeddings(collection, clip: Clip | None = None, field: str = "clip_embeddings",
                      progress=None) -> Clip | None:
    """Embed every sample in ``collection`` that has no vector in ``field`` yet.

    Returns the Clip used (loaded only if something had to be embedded), so callers can reuse it.
    """
    import fiftyone as fo
    from fiftyone import ViewField as F

    dataset = collection._dataset
    if not dataset.has_sample_field(field):
        dataset.add_sample_field(field, fo.VectorField)
    todo = collection.match(F(field) == None)  # noqa: E711 (a FiftyOne expression, not a Python test)
    if len(todo) == 0:
        return clip
    clip = clip or Clip()
    ids, paths = todo.values(["id", "filepath"])
    vecs = clip.embed_images(paths, progress)
    dataset.set_values(field, dict(zip(ids, vecs)), key_field="id")
    info = dict(dataset.info or {})
    info.setdefault(INFO_KEY, {})[field] = clip.name
    dataset.info = info
    dataset.save()
    return clip


def find_lookalikes(collection, example_ids=(), k: int = 50, looks_like: str = "", not_like: str = "",
                    per_example: bool = False, dedup: float | None = None,
                    embeddings_field: str = "clip_embeddings", tag: str | None = None,
                    score_field: str | None = None, clip: Clip | None = None, progress=None):
    """Rank ``collection`` by similarity to the example samples and return the top ``k`` as a view.

    example_ids: IDs of samples the model got wrong. They may sit anywhere in the dataset, inside or
        outside ``collection``, and are never returned themselves.
    looks_like / not_like: optional text, e.g. "a school bus at night; a school bus in snow".
        Needs embeddings made by this package's CLIP, so image and text vectors match.
    tag: if given, tag the results (for example "to_label") so they are easy to send to labeling.
    score_field: if given, store each result's score in this field.

    Returns ``(view, hits)``: the results in rank order and a list of ``(sample_id, score)``.
    """
    example_ids = list(example_ids)
    pos, neg = prompts(looks_like), prompts(not_like)
    if not example_ids and not pos:
        raise ValueError("select at least one example sample or give a looks-like description")
    dataset = collection._dataset

    clip = ensure_embeddings(collection, clip, embeddings_field, progress)
    examples = None
    if example_ids:
        ex_view = dataset.select(example_ids)
        clip = ensure_embeddings(ex_view, clip, embeddings_field)
        examples = normalize(np.stack(ex_view.values(embeddings_field)).astype(np.float32))
        examples = examples[np.linalg.norm(examples, axis=1) > 0.5]  # drop unreadable images
        if not len(examples) and not pos:
            raise ValueError("none of the example images could be read")

    text_pos = text_neg = None
    if pos or neg:
        owner = _owner(dataset, embeddings_field)
        clip = clip or Clip()
        if owner != clip.name:
            raise ValueError(f"text search needs embeddings from {clip.name} in '{embeddings_field}'; "
                             f"this field was made by {owner or 'another tool'}. Use a new field name.")
        text_pos = clip.embed_texts(pos) if pos else None
        text_neg = clip.embed_texts(neg) if neg else None

    ids, vecs = collection.values(["id", embeddings_field])
    pool = normalize(np.stack(vecs).astype(np.float32))
    wanted = set(example_ids)
    exclude = {i for i, s in enumerate(ids) if s in wanted}
    hits = search(pool, examples, k=k, per_example=per_example, text_pos=text_pos, text_neg=text_neg,
                  dedup=dedup, exclude=exclude)
    result = [(ids[h.row], h.score) for h in hits]
    hit_ids = [s for s, _ in result]

    if score_field and result:
        import fiftyone as fo

        if not dataset.has_sample_field(score_field):
            dataset.add_sample_field(score_field, fo.FloatField)
        dataset.set_values(score_field, dict(result), key_field="id")
    if tag and hit_ids:
        dataset.select(hit_ids).tag_samples(tag)
    return collection.select(hit_ids, ordered=True), result
