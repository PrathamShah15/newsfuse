"""Complete unsupervised summarizers: a ranking, a similarity and a selection strategy put together."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import graph, select
from .background import default_background
from .data import Cluster
from .text import content_tokens, word_count


def similarity(tokens: list[list[str]], kind: str) -> np.ndarray:
    """Cosine similarity of sentences: "cluster" or "corpus" TF-IDF, "lsa", or "mix" (mean of the last two)."""
    if kind == "cluster":
        x = graph.tfidf(tokens)
        return x @ x.T
    if kind == "corpus":
        x = graph.tfidf(tokens, default_background().idf)
        return x @ x.T
    if kind == "lsa":
        x = default_background().embed(tokens)
        return np.clip(x @ x.T, 0, None)
    if kind == "mix":
        return (similarity(tokens, "corpus") + similarity(tokens, "lsa")) / 2
    raise ValueError(f"unknown similarity: {kind}")


def groups_of_similar(sim: np.ndarray, size: int = 5) -> np.ndarray:
    """Group sentences by average-link clustering into about one group per `size` sentences."""
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform

    n = len(sim)
    if n < 3:
        return np.arange(n)
    distance = np.clip(1 - sim, 0, None)
    np.fill_diagonal(distance, 0)
    tree = linkage(squareform((distance + distance.T) / 2, checks=False), method="average")
    return fcluster(tree, max(2, n // size), criterion="maxclust") - 1


@dataclass(frozen=True)
class GraphSummarizer:
    """`rank`: textrank or lexrank. `pick`: greedy, mmr or submodular."""

    rank: str = "lexrank"
    sim: str = "corpus"
    pick: str = "mmr"
    trade_off: float = 0.6
    threshold: float = 0.1
    damping: float = 0.85
    position_prior: float = 0.0  # > 0 makes the random jump prefer sentences near the start of a document
    diversity: float = 5.0

    def scores(self, cluster: Cluster, tokens: list[list[str]], sim: np.ndarray) -> np.ndarray:
        if self.rank == "textrank":
            return graph.textrank(tokens, self.damping)
        prior = None
        if self.position_prior > 0:
            prior = (1.0 + np.asarray(cluster.position)) ** -self.position_prior
        return graph.lexrank(sim, self.threshold, self.damping, prior)

    def __call__(self, cluster: Cluster, budget: int) -> list[int]:
        tokens = [content_tokens(s) for s in cluster.sentences]
        words = [word_count(s) for s in cluster.sentences]
        sim = similarity(tokens, self.sim)
        scores = self.scores(cluster, tokens, sim)
        if self.pick == "greedy":
            return select.greedy(scores, words, budget)
        if self.pick == "mmr":
            return select.mmr(scores, sim, words, budget, self.trade_off)
        if self.pick == "submodular":
            return select.submodular(sim, words, budget, groups_of_similar(sim), self.diversity, scores=scores)
        raise ValueError(f"unknown selection: {self.pick}")
