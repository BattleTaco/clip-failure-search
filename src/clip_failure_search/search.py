"""Find pool images that look like a set of example images (for instance, a model's failures).

The default is the method that did best in the study: plain nearest neighbours of the mean
embedding of the examples. Everything else here is optional:

- per_example: rank by the closest example instead of the mean, so failures that look
  different from each other each get their own neighbours.
- text: steer toward a description ("a white pickup truck at night") and away from others.
  In the study, text-judged reranking never beat plain nearest neighbours, so it is off by default.
- dedup: skip results that are near-copies of each other.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .embed import normalize


@dataclass
class Hit:
    row: int
    score: float


def rocchio(q, pos, neg, alpha=1.0, beta=0.75, gamma=0.25):
    out = alpha * q
    if len(pos):
        out = out + beta * pos.mean(axis=0)
    if len(neg):
        out = out - gamma * neg.mean(axis=0)
    return normalize(out)


def search(
    pool: np.ndarray,
    examples: np.ndarray | None = None,
    k: int = 50,
    per_example: bool = False,
    text_pos: np.ndarray | None = None,
    text_neg: np.ndarray | None = None,
    text_weight: float = 0.5,
    feedback_rounds: int = 0,
    n_feedback: int = 50,
    dedup: float | None = None,
    exclude: set[int] | None = None,
    copy_threshold: float = 0.99,
) -> list[Hit]:
    """Rank rows of `pool` (unit vectors) and return the top k.

    examples: unit vectors of the example images; may be None if a text description is given.
    text_pos / text_neg: unit vectors of "looks like" and "not like" descriptions.
    exclude: pool rows never to return. Pool images that are copies of an example
    (cosine >= copy_threshold) are always excluded, so the examples don't find themselves.
    """
    pool = np.asarray(pool, dtype=np.float32)
    n = len(pool)
    if n == 0:
        return []
    has_img = examples is not None and len(examples) > 0
    if not has_img and text_pos is None:
        raise ValueError("give at least one example image or a text description")

    margin = np.zeros(n, dtype=np.float32)
    if text_pos is not None:
        margin = pool @ np.atleast_2d(text_pos).mean(axis=0)
        if text_neg is not None and len(np.atleast_2d(text_neg)):
            margin = margin - (pool @ np.atleast_2d(text_neg).T).max(axis=1)

    blocked = np.linalg.norm(pool, axis=1) < 0.5   # unreadable images are stored as zero vectors
    if exclude:
        blocked[list(exclude)] = True
    if has_img:
        ex = normalize(np.atleast_2d(examples))
        sims = pool @ ex.T                       # (n, n_examples)
        blocked |= sims.max(axis=1) >= copy_threshold
        if per_example:
            score = sims.max(axis=1)
        else:
            q = normalize(ex.mean(axis=0))
            # Optional relevance feedback, judged by the text margin (as in the study's "text" rerank).
            for _ in range(feedback_rounds if text_pos is not None else 0):
                cand = np.argsort(-np.where(blocked, -np.inf, pool @ q))[: max(4 * k, 200)]
                order = cand[np.argsort(-margin[cand])]
                pos = [r for r in order[:n_feedback] if margin[r] > 0]
                neg = [r for r in order[::-1][:n_feedback] if margin[r] < 0]
                q = rocchio(q, pool[pos], pool[neg])
            score = pool @ q
        if text_pos is not None:
            score = score + text_weight * margin
    else:
        score = margin.copy()

    score = np.where(blocked, -np.inf, score)
    order = np.argsort(-score, kind="stable")
    hits: list[Hit] = []
    kept: list[int] = []
    for r in order:
        if not np.isfinite(score[r]) or len(hits) >= k:
            break
        if dedup is not None and kept and float((pool[kept] @ pool[r]).max()) >= dedup:
            continue
        hits.append(Hit(int(r), float(score[r])))
        kept.append(int(r))
    return hits
