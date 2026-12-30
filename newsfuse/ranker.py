"""A learned, set-aware sentence selector.

Scoring sentences once and then removing repeats treats the two problems separately. This model instead predicts the
*marginal gain* of a sentence: how many words and word pairs of the human summary it would add, per word spent, given
the sentences already chosen. It is asked again after each choice.

Training has two rounds. A base model learns the gain of single sentences on one half of the training clusters. It
then writes summaries for the other half, and every step of those summaries becomes a decision to learn from: the
features of all remaining sentences, plus what was already chosen, against their true marginal gain. Using separate
halves means that the second model sees mistakes like the ones it will meet later. Targets are centered within each
decision, since only the order of the candidates matters.
"""

from __future__ import annotations

import gzip
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import features, select
from .data import Cluster
from .parallel import process_pool
from .rouge import ngrams
from .text import content_tokens, rouge_tokens, word_count

ASSET = Path(__file__).parent / "assets" / "ranker.txt.gz"
BUDGET = 110
BIGRAM_WEIGHT = 3
STATE = ["max_sim", "mean_sim", "new_words", "new_pairs", "from_same_doc", "n_chosen", "words_left", "covered"]
PARAMS = {
    "objective": "regression",
    "learning_rate": 0.05,
    "num_leaves": 63,
    "min_child_samples": 200,
    "feature_fraction": 0.6,
    "bagging_fraction": 0.7,
    "bagging_freq": 1,
    "verbose": -1,
    "seed": 0,
}


class Draft:
    """A growing summary and the features that describe each remaining sentence relative to it."""

    def __init__(self, cluster: Cluster, similarity: np.ndarray, budget: int) -> None:
        self.words = np.array([word_count(s) for s in cluster.sentences])
        self.sim = similarity
        self.budget = budget
        self.doc = np.asarray(cluster.doc_of)
        self.vocab = [frozenset(content_tokens(s)) for s in cluster.sentences]
        tokens = [rouge_tokens(s) for s in cluster.sentences]
        self.pairs = [frozenset(zip(t, t[1:], strict=False)) for t in tokens]
        self.chosen: list[int] = []
        self.used = 0
        self._seen_words: set = set()
        self._seen_pairs: set = set()
        self._max = np.zeros(len(self.words))
        self._sum = np.zeros(len(self.words))

    def candidates(self, duplicate: float = 1.01) -> np.ndarray:
        ok = (self.used + self.words <= self.budget) & (self._max < duplicate)
        ok[self.chosen] = False
        return np.flatnonzero(ok)

    def add(self, i: int) -> None:
        self.chosen.append(int(i))
        self.used += int(self.words[i])
        self._seen_words |= self.vocab[i]
        self._seen_pairs |= self.pairs[i]
        self._max = np.maximum(self._max, self.sim[i])
        self._sum += self.sim[i]

    def state(self, rows: np.ndarray) -> np.ndarray:
        k = len(self.chosen)
        per_doc = (
            np.bincount(self.doc[self.chosen], minlength=self.doc.max() + 1) if k else np.zeros(self.doc.max() + 1)
        )
        out = np.empty((len(rows), len(STATE)), dtype=np.float32)
        out[:, 0] = self._max[rows]
        out[:, 1] = self._sum[rows] / max(k, 1)
        out[:, 2] = [len(self.vocab[i] - self._seen_words) / max(len(self.vocab[i]), 1) for i in rows]
        out[:, 3] = [len(self.pairs[i] - self._seen_pairs) / max(len(self.pairs[i]), 1) for i in rows]
        out[:, 4] = per_doc[self.doc[rows]]
        out[:, 5] = k
        out[:, 6] = self.budget - self.used
        out[:, 7] = self._max.mean()
        return out


def true_gain(cluster: Cluster, chosen: list[int], rows: np.ndarray) -> np.ndarray:
    """New reference words and pairs that each sentence would add, per word."""
    tokens = [rouge_tokens(s) for s in cluster.sentences]
    reference = rouge_tokens(cluster.reference)
    missing = [ngrams(reference, 1), ngrams(reference, 2)]
    for n in (1, 2):
        have: Counter = Counter()
        for i in chosen:
            have += ngrams(tokens[i], n)
        missing[n - 1] = missing[n - 1] - have
    gain = [
        (ngrams(tokens[i], 1) & missing[0]).total() + BIGRAM_WEIGHT * (ngrams(tokens[i], 2) & missing[1]).total()
        for i in rows
    ]
    return np.array(gain) / np.maximum([len(tokens[i]) for i in rows], 5)


def _decisions(job: tuple) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Training rows for some clusters: only the empty draft without a base model, every step with one."""
    clusters, base, seed = job
    rng = np.random.default_rng(seed)
    xs, ys, sizes = [], [], []
    for cluster in clusters:
        if len(cluster) < 2:
            continue
        x, sim = features.extract(cluster, main_document=bool(rng.random() < 0.5))
        budget = BUDGET if base is None else int(rng.integers(60, 200))
        draft = Draft(cluster, sim, budget)
        plan: list[int] = []
        if base is not None:
            rows = np.arange(len(cluster))
            scores = base.predict(np.hstack([x, draft.state(rows)]), num_threads=1)
            plan = select.mmr(scores + rng.normal(0, 0.03, len(scores)), sim, draft.words, budget, 0.6)
        for step in range(len(plan) + 1):
            rows = draft.candidates() if base is not None else np.arange(len(cluster))
            if len(rows) > 1:
                y = true_gain(cluster, draft.chosen, rows)
                xs.append(np.hstack([x[rows], draft.state(rows)]))
                ys.append(y - y.mean())
                sizes.append(len(rows))
            if step < len(plan):
                draft.add(plan[step])
    return np.vstack(xs), np.concatenate(ys), np.array(sizes)


def _fit(clusters: list[Cluster], base, trees: int, workers: int):
    import lightgbm as lgb

    jobs = [(clusters[i : i + 200], base, i) for i in range(0, len(clusters), 200)]
    with process_pool(workers) as pool:
        parts = list(pool.map(_decisions, jobs))
    x, y = np.vstack([p[0] for p in parts]), np.concatenate([p[1] for p in parts])
    print(f"training on {len(x)} candidate sentences from {sum(len(p[2]) for p in parts)} decisions", flush=True)
    data = lgb.Dataset(x, y, feature_name=features.NAMES + STATE)
    return lgb.train({**PARAMS, "num_threads": workers}, data, trees)


def train(clusters: list[Cluster], path: Path = ASSET, trees: int = 400, workers: int = 2) -> None:
    half = len(clusters) // 2
    base = _fit(clusters[:half], None, 200, workers)
    model = _fit(clusters[half:], base, trees, workers)
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.GzipFile(path, "wb", mtime=0) as f:
        f.write(model.model_to_string(importance_type="gain").encode())


@lru_cache(maxsize=2)
def load_model(path: Path = ASSET):
    import lightgbm as lgb

    with gzip.open(path, "rt") as f:
        return lgb.Booster(model_str=f.read())


@dataclass(frozen=True)
class LearnedSummarizer:
    """`caution` subtracts similarity to the draft from the prediction, for fewer repeats than ROUGE asks for."""

    main_document: bool = False
    caution: float = 0.0
    duplicate: float = 0.7
    path: Path = ASSET

    def __call__(self, cluster: Cluster, budget: int) -> list[int]:
        if len(cluster) == 0:
            return []
        x, sim = features.extract(cluster, self.main_document)
        model = load_model(self.path)
        draft = Draft(cluster, sim, budget)
        while len(rows := draft.candidates(self.duplicate)):
            state = draft.state(rows)
            gain = model.predict(np.hstack([x[rows], state]), num_threads=1) - self.caution * state[:, 0]
            draft.add(rows[int(np.argmax(gain))])
        return draft.chosen or [int(np.argmin(draft.words))]
