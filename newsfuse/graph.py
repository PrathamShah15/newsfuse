"""Sentence similarity graph and PageRank."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence

import numpy as np


def tfidf(tokens: Sequence[Sequence[str]], idf: dict[str, float] | None = None) -> np.ndarray:
    """L2-normalized TF-IDF rows. Without `idf`, sentence frequencies inside the cluster are used."""
    vocab: dict[str, int] = {}
    counts = [Counter(t) for t in tokens]
    for c in counts:
        for w in c:
            vocab.setdefault(w, len(vocab))
    x = np.zeros((len(tokens), len(vocab)))
    for i, c in enumerate(counts):
        for w, n in c.items():
            x[i, vocab[w]] = n
    if idf is None:
        x *= np.log((1 + len(tokens)) / (1 + (x > 0).sum(axis=0))) + 1
    else:
        unseen = max(idf.values(), default=1.0)
        x *= np.array([idf.get(w, unseen) for w in vocab])
    return normalize(x)


def normalize(x: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    return np.divide(x, norm, out=np.zeros_like(x, dtype=float), where=norm > 0)


def overlap_similarity(tokens: Sequence[Sequence[str]]) -> np.ndarray:
    """TextRank similarity: shared words divided by the summed log lengths (Mihalcea and Tarau, 2004)."""
    sets = [set(t) for t in tokens]
    logs = [math.log(len(t)) if t else 0.0 for t in tokens]
    n = len(tokens)
    w = np.zeros((n, n))
    for i in range(n):
        for j in range(i):
            norm = logs[i] + logs[j]
            if norm > 0:
                w[i, j] = w[j, i] = len(sets[i] & sets[j]) / norm
    return w


def pagerank(
    weights: np.ndarray,
    damping: float = 0.85,
    prior: np.ndarray | None = None,
    tolerance: float = 1e-10,
    max_steps: int = 1000,
) -> np.ndarray:
    """Power iteration on a weighted graph; `prior` is the jump distribution (uniform by default).

    A sentence without neighbours passes its rank on according to the prior, so ranks always sum to 1.
    """
    n = len(weights)
    if n == 0:
        return np.zeros(0)
    p = np.full(n, 1 / n) if prior is None or prior.sum() <= 0 else prior / prior.sum()
    out = weights.sum(axis=1, keepdims=True)
    step = np.divide(weights, out, out=np.zeros_like(weights, dtype=float), where=out > 0)
    isolated = out[:, 0] == 0
    rank = p.copy()
    for _ in range(max_steps):
        new = damping * (rank @ step + rank[isolated].sum() * p) + (1 - damping) * p
        if np.abs(new - rank).sum() < tolerance:
            return new
        rank = new
    return rank


def textrank(tokens: Sequence[Sequence[str]], damping: float = 0.85) -> np.ndarray:
    return pagerank(overlap_similarity(tokens), damping)


def lexrank(
    similarity: np.ndarray, threshold: float = 0.1, damping: float = 0.85, prior: np.ndarray | None = None
) -> np.ndarray:
    """PageRank on cosine similarity, ignoring edges below the threshold (Erkan and Radev, 2004)."""
    w = np.where(similarity >= threshold, similarity, 0.0)
    np.fill_diagonal(w, 0.0)
    return pagerank(w, damping, prior)
