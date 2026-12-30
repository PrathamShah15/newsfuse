"""Run summarizers over a split and compare them with paired bootstrap confidence intervals."""

from __future__ import annotations

import time
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import numpy as np

from .data import Cluster
from .rouge import score
from .text import content_tokens, split_sentences, word_count

Summarizer = Callable[[Cluster, int], list[int]]


@dataclass
class Result:
    name: str
    rouge: np.ndarray  # clusters x (R-1, R-2, R-L), in percent
    words: float  # mean summary length
    repetition: float  # percent of content bigrams that already occurred in the summary
    ms: float  # mean time per cluster, without scoring

    def row(self) -> dict:
        r1, r2, rl = self.rouge.mean(axis=0)
        return {
            "system": self.name,
            "rouge1": round(float(r1), 2),
            "rouge2": round(float(r2), 2),
            "rougeL": round(float(rl), 2),
            "words": round(float(self.words), 1),
            "repetition": round(float(self.repetition), 2),
            "ms": round(float(self.ms), 2),
        }


def repetition(sentences: list[str]) -> float:
    grams = [g for s in sentences for t in [content_tokens(s)] for g in zip(t, t[1:], strict=False)]
    return 100 * (1 - len(set(grams)) / len(grams)) if grams else 0.0


def summary_sentences(cluster: Cluster, chosen: list[int]) -> list[str]:
    return [cluster.sentences[i] for i in chosen]


def _run_chunk(job: tuple[Summarizer, list[Cluster], int]) -> list[tuple]:
    system, clusters, budget = job
    rows = []
    for c in clusters:
        start = time.perf_counter()
        chosen = system(c, budget)
        ms = 1000 * (time.perf_counter() - start)
        sentences = summary_sentences(c, chosen)
        r = score(split_sentences(c.reference), sentences)
        rows.append((r.r1, r.r2, r.rl, sum(map(word_count, sentences)), repetition(sentences), ms))
    return rows


def evaluate(name: str, system: Summarizer, clusters: list[Cluster], budget: int, workers: int = 1) -> Result:
    if workers <= 1:
        rows = _run_chunk((system, clusters, budget))
    else:
        step = max(1, len(clusters) // (workers * 8))
        jobs = [(system, clusters[i : i + step], budget) for i in range(0, len(clusters), step)]
        with ProcessPoolExecutor(workers) as pool:
            rows = [row for part in pool.map(_run_chunk, jobs) for row in part]
    a = np.array(rows, dtype=float)
    return Result(name, 100 * a[:, :3], a[:, 3].mean(), a[:, 4].mean(), a[:, 5].mean())


def bootstrap_difference(a: Result, b: Result, metric: int = 1, rounds: int = 10_000, seed: int = 0) -> tuple:
    """Mean of a - b with a 95% interval, resampling clusters. The interval excluding 0 means a real difference."""
    diff = a.rouge[:, metric] - b.rouge[:, metric]
    rng = np.random.default_rng(seed)
    means = np.concatenate(
        [diff[rng.integers(0, len(diff), (500, len(diff)))].mean(axis=1) for _ in range(max(1, rounds // 500))]
    )
    low, high = np.percentile(means, [2.5, 97.5])
    return float(diff.mean()), float(low), float(high)


def markdown(rows: list[dict]) -> str:
    head = "| System | ROUGE-1 | ROUGE-2 | ROUGE-L | Repetition % | Words | ms/cluster |\n"
    head += "|---|--:|--:|--:|--:|--:|--:|\n"
    keys = ("rouge1", "rouge2", "rougeL", "repetition", "words", "ms")
    return head + "\n".join(f"| {r['system']} | " + " | ".join(str(r[k]) for k in keys) + " |" for r in rows)
