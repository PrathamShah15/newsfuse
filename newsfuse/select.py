"""Choosing sentences under a word budget without repeating the same fact."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def greedy(scores: np.ndarray, words: Sequence[int], budget: int) -> list[int]:
    """Highest scores first. Repeats itself when several documents say the same thing."""
    return mmr(scores, np.zeros((len(scores), len(scores))), words, budget, trade_off=1.0)


def mmr(
    scores: np.ndarray,
    similarity: np.ndarray,
    words: Sequence[int],
    budget: int,
    trade_off: float = 0.7,
    duplicate: float = 0.7,
) -> list[int]:
    """Maximal marginal relevance (Carbonell and Goldstein, 1998).

    Takes the sentence with the best `trade_off * score - (1 - trade_off) * (similarity to what is chosen)`.
    Scores are first scaled to [0, 1] so that the trade-off means the same in every cluster. A sentence at least
    `duplicate` similar to a chosen one is never taken, however high it scores.
    """
    n = len(scores)
    if n == 0:
        return []
    spread = scores.max() - scores.min()
    relevance = (scores - scores.min()) / spread if spread > 0 else np.ones(n)
    words = np.asarray(words)
    closest = np.zeros(n)
    free = np.ones(n, dtype=bool)
    chosen: list[int] = []
    used = 0
    while True:
        fits = free & (used + words <= budget) & (closest < duplicate)
        if not fits.any():
            break
        value = trade_off * relevance - (1 - trade_off) * closest
        i = int(np.argmax(np.where(fits, value, -np.inf)))
        chosen.append(i)
        free[i] = False
        used += int(words[i])
        closest = np.maximum(closest, similarity[i])
    return chosen or [int(np.argmax(relevance))]


def submodular(
    similarity: np.ndarray,
    words: Sequence[int],
    budget: int,
    groups: np.ndarray,
    diversity: float = 5.0,
    saturation: float = 0.2,
    scores: np.ndarray | None = None,
) -> list[int]:
    """Greedy maximization of coverage plus diversity (Lin and Bilmes, 2011).

    Coverage counts how well each sentence of the cluster is represented, up to a limit. Diversity takes the square
    root of the reward collected per group of similar sentences, so a second sentence from one group is worth less.
    Both are monotone and submodular, which is what gives greedy selection its quality guarantee.
    """
    n = len(similarity)
    if n == 0:
        return []
    words = np.asarray(words, dtype=float)
    limit = saturation * similarity.sum(axis=1)
    reward = similarity.mean(axis=1) if scores is None else scores / max(scores.sum(), 1e-12)
    covered = np.zeros(n)
    group_reward = np.zeros(int(groups.max()) + 1)
    free = np.ones(n, dtype=bool)
    chosen: list[int] = []
    used = 0.0
    while True:
        fits = free & (used + words <= budget)
        if not fits.any():
            break
        gain = (
            np.minimum(covered[:, None] + similarity, limit[:, None]).sum(axis=0) - np.minimum(covered, limit).sum()
        )
        have = group_reward[groups]
        gain = gain + diversity * (np.sqrt(have + reward) - np.sqrt(have))
        i = int(np.argmax(np.where(fits, gain, -np.inf)))
        chosen.append(i)
        free[i] = False
        used += words[i]
        covered += similarity[:, i]
        group_reward[groups[i]] += reward[i]
    return chosen or [int(np.argmax(reward))]


def reading_order(chosen: Sequence[int], doc_of: Sequence[int], position: Sequence[int]) -> list[int]:
    """Sentences that open their article come first; ties keep the order of the documents."""
    return sorted(chosen, key=lambda i: (position[i], doc_of[i]))
