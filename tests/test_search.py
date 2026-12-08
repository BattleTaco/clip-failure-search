"""Search logic on synthetic unit vectors; no model download needed."""

import numpy as np
import pytest

from clip_failure_search.core import prompts
from clip_failure_search.embed import normalize
from clip_failure_search.search import search


def clusters(n_per=50, dim=32, seed=0):
    rng = np.random.default_rng(seed)
    centers = normalize(rng.normal(size=(3, dim)))
    pool = np.concatenate([normalize(c + 0.15 * rng.normal(size=(n_per, dim))) for c in centers])
    labels = np.repeat(np.arange(3), n_per)
    return pool, labels, centers


def test_nearest_neighbours_come_from_the_examples_cluster():
    pool, labels, centers = clusters()
    ex = normalize(centers[1] + 0.15 * np.random.default_rng(1).normal(size=(3, 32)))
    hits = search(pool, ex, k=30)
    assert len(hits) == 30
    assert all(labels[h.row] == 1 for h in hits)
    assert [h.score for h in hits] == sorted([h.score for h in hits], reverse=True)


def test_examples_inside_the_pool_are_not_returned():
    pool, _, _ = clusters()
    hits = search(pool, pool[[3, 7]], k=10)
    assert {3, 7}.isdisjoint(h.row for h in hits)


def test_per_example_covers_two_different_failures():
    pool, labels, centers = clusters()
    hits = search(pool, centers[[0, 2]], k=40, per_example=True)
    got = {labels[h.row] for h in hits}
    assert got == {0, 2}


def test_text_only_and_steering():
    pool, labels, centers = clusters()
    hits = search(pool, None, k=20, text_pos=centers[2])
    assert all(labels[h.row] == 2 for h in hits)
    # An example from cluster 0 steered hard toward cluster 2's description, away from 0's.
    steered = search(pool, centers[[0]], k=20, text_pos=centers[2], text_neg=centers[[0]], text_weight=5.0)
    assert sum(labels[h.row] == 2 for h in steered) > 10


def test_feedback_rounds_run():
    pool, labels, centers = clusters()
    hits = search(pool, centers[[1]], k=10, text_pos=centers[1], text_neg=centers[[0]], feedback_rounds=2)
    assert all(labels[h.row] == 1 for h in hits)


def test_dedup_skips_near_copies():
    pool, _, centers = clusters()
    pool = np.concatenate([pool, pool[:5]])          # exact copies of five images
    hits = search(pool, centers[[0]], k=60, dedup=0.999)
    rows = [h.row for h in hits]
    assert len(rows) == len(set(rows))
    sims = pool[rows] @ pool[rows].T
    np.fill_diagonal(sims, 0)
    assert sims.max() < 0.999


def test_zero_vectors_and_exclusions():
    pool, _, centers = clusters()
    pool[0] = 0
    hits = search(pool, centers[[0]], k=200, exclude={1, 2})
    rows = {h.row for h in hits}
    assert 0 not in rows and 1 not in rows and 2 not in rows
    assert len(rows) == len(pool) - 3


def test_needs_examples_or_text():
    pool, _, _ = clusters()
    with pytest.raises(ValueError):
        search(pool, None)


def test_prompts():
    assert prompts("a pickup truck; a photo of a van\n") == ["a photo of a pickup truck", "a photo of a van"]
    assert prompts("  ") == []
