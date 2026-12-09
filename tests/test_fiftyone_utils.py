"""FiftyOne integration, with a fake CLIP so no model download is needed. Skipped without fiftyone."""

import uuid

import numpy as np
import pytest
from PIL import Image

fo = pytest.importorskip("fiftyone")

from clip_failure_search.fiftyone_utils import find_lookalikes  # noqa: E402


class FakeClip:
    """Images are embedded by their colour; texts by the colour word they contain."""

    name = "openai/clip-vit-base-patch32"
    AXES = {"red": 0, "green": 1, "blue": 2}

    def __init__(self):
        self.calls = 0

    def embed_images(self, paths, progress=None):
        self.calls += 1
        out = []
        for p in paths:
            px = np.asarray(Image.open(p).convert("RGB"), dtype=np.float32).mean(axis=(0, 1))
            v = np.zeros(8, np.float32)
            v[:3] = px / 255.0
            # per-image variation, so same-colour images are similar but not copies (cosine < 0.99)
            seed = sum(map(ord, str(p).replace("\\", "/").rsplit("/", 1)[-1]))
            v[3:] = 0.05 + 0.25 * np.random.default_rng(seed).random(5)
            out.append(v / np.linalg.norm(v))
        return np.stack(out)

    def embed_texts(self, texts):
        out = []
        for t in texts:
            v = np.full(8, 0.05, np.float32)
            for word, i in self.AXES.items():
                if word in t:
                    v[i] = 1.0
            out.append(v / np.linalg.norm(v))
        return np.stack(out)


@pytest.fixture
def dataset(tmp_path):
    colours = {"red": (220, 30, 30), "green": (30, 200, 40), "blue": (30, 40, 220)}
    rng = np.random.default_rng(0)
    samples = []
    for name, rgb in colours.items():
        for i in range(6):
            jitter = rng.integers(-20, 20, size=3)
            c = tuple(int(np.clip(x + j, 0, 255)) for x, j in zip(rgb, jitter))
            path = tmp_path / f"{name}_{i}.png"
            Image.new("RGB", (16, 16), c).save(path)
            samples.append(fo.Sample(filepath=str(path), colour=name))
    ds = fo.Dataset(f"cfs-test-{uuid.uuid4().hex[:8]}")
    ds.add_samples(samples)
    yield ds
    ds.delete()


def test_finds_same_colour_and_excludes_examples(dataset):
    clip = FakeClip()
    reds = dataset.match({"colour": "red"}).limit(2).values("id")
    view, hits = find_lookalikes(dataset, reds, k=4, clip=clip, tag="to_label",
                                 score_field="score")
    got = view.values("colour")
    assert got == ["red"] * 4
    assert not set(reds) & set(view.values("id"))
    assert [s for s, _ in hits] == view.values("id")  # view keeps rank order
    assert dataset.count_sample_tags() == {"to_label": 4}
    scores = view.values("score")
    assert scores == sorted(scores, reverse=True)


def test_embeddings_are_computed_once(dataset):
    clip = FakeClip()
    blue = dataset.match({"colour": "blue"}).limit(1).values("id")
    find_lookalikes(dataset, blue, k=3, clip=clip)
    calls = clip.calls
    find_lookalikes(dataset, blue, k=3, clip=clip)
    assert clip.calls == calls
    assert dataset.info["clip_failure_search"]["clip_embeddings"] == FakeClip.name


def test_pool_can_be_a_view_and_examples_outside_it(dataset):
    clip = FakeClip()
    green = dataset.match({"colour": "green"})
    examples = green.limit(2).values("id")
    pool = dataset.exclude(examples)
    view, _ = find_lookalikes(pool, examples, k=3, clip=clip)
    assert view.values("colour") == ["green"] * 3


def test_text_only(dataset):
    view, _ = find_lookalikes(dataset, [], k=5, looks_like="something blue", clip=FakeClip())
    assert view.values("colour") == ["blue"] * 5


def test_text_refuses_embeddings_from_another_model(dataset):
    dataset.add_sample_field("other", fo.VectorField)
    dataset.set_values("other", [np.ones(8, np.float32)] * len(dataset))
    with pytest.raises(ValueError, match="text search needs embeddings"):
        find_lookalikes(dataset, [], looks_like="red", embeddings_field="other", clip=FakeClip())


def test_needs_examples_or_text(dataset):
    with pytest.raises(ValueError):
        find_lookalikes(dataset, [], clip=FakeClip())
