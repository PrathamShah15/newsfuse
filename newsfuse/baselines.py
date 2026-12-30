"""Reference points: random, lead, and the best that copying sentences can achieve."""

from __future__ import annotations

import random

from .data import Cluster
from .rouge import f1, ngrams
from .text import rouge_tokens, word_count


def fill_budget(cluster: Cluster, order: list[int], budget: int) -> list[int]:
    """Take sentences in the given order while they fit into `budget` words."""
    chosen, used = [], 0
    for i in order:
        n = word_count(cluster.sentences[i])
        if used + n <= budget or not chosen:
            chosen.append(i)
            used += n
        if used >= budget:
            break
    return chosen


def random_sentences(cluster: Cluster, budget: int, seed: int = 0) -> list[int]:
    order = list(range(len(cluster)))
    random.Random(f"{seed}-{cluster.id}").shuffle(order)
    return fill_budget(cluster, order, budget)


def lead(cluster: Cluster, budget: int) -> list[int]:
    """First sentence of every document, then every second sentence, and so on."""
    order = sorted(range(len(cluster)), key=lambda i: (cluster.position[i], cluster.doc_of[i]))
    return fill_budget(cluster, order, budget)


def oracle(cluster: Cluster, budget: int) -> list[int]:
    """Greedy upper bound: looks at the reference and adds whatever raises ROUGE-1 + ROUGE-2 most."""
    ref = rouge_tokens(cluster.reference)
    refs = [ngrams(ref, 1), ngrams(ref, 2)]
    grams = [[ngrams(t, 1), ngrams(t, 2)] for t in map(rouge_tokens, cluster.sentences)]
    have = [ngrams([], 1), ngrams([], 2)]
    chosen: list[int] = []
    best, used = 0.0, 0
    while True:
        gain, pick = 0.0, -1
        for i, g in enumerate(grams):
            if i in chosen or used + word_count(cluster.sentences[i]) > budget:
                continue
            total = 0.0
            for k in range(2):
                both = have[k] + g[k]
                total += f1((both & refs[k]).total(), both.total(), refs[k].total())
            if total - best > gain:
                gain, pick = total - best, i
        if pick < 0:
            return chosen
        chosen.append(pick)
        best += gain
        used += word_count(cluster.sentences[pick])
        have = [have[k] + grams[pick][k] for k in range(2)]
