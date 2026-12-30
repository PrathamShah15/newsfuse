"""What the learned ranker knows about each sentence."""

from __future__ import annotations

import re

import numpy as np

from . import graph
from .background import default_background
from .data import Cluster
from .text import STOPWORDS, content_tokens, word_count

_WORD = re.compile(r"[A-Za-z0-9]+")
_POINTS_BACK = frozenset("it its this that these those they them their he she his her such however but also".split())
_FIRST_PERSON = frozenset("we our us i my".split())

GENERAL = [
    "position", "position_relative", "doc_sentences", "n_docs", "n_sentences",
    "words", "word_length", "stop_ratio", "digits", "capitals", "commas", "parentheses", "question",
    "points_back", "first_person", "idf_mean", "idf_max", "known_words",
    "tfidf_centroid", "tfidf_own_doc", "tfidf_other_docs", "tfidf_other_max", "tfidf_docs_covered",
    "lsa_centroid", "lsa_own_doc", "lsa_other_docs", "lsa_other_max",
    "lexrank", "lexrank_lsa", "textrank", "rank_in_cluster", "rank_in_doc",
]  # fmt: skip
MAIN = ["is_main", "tfidf_main", "tfidf_main_max", "lsa_main", "doc_tfidf_main"]
NAMES = GENERAL + MAIN


def _block_mean(sim: np.ndarray, member: np.ndarray) -> np.ndarray:
    """Mean similarity of each sentence to each document, leaving out the sentence itself."""
    own = member * np.diag(sim)[:, None]
    count = member.sum(axis=0)[None, :] - member
    return np.divide(sim @ member - own, count, out=np.zeros_like(member), where=count > 0)


def _block_max(sim: np.ndarray, doc: np.ndarray, n_docs: int) -> np.ndarray:
    out = np.zeros((len(sim), n_docs))
    for d in range(n_docs):
        cols = doc == d
        if cols.any():
            out[:, d] = sim[:, cols].max(axis=1)
    return out


def extract(cluster: Cluster, main_document: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Feature matrix (sentences x NAMES) and the TF-IDF similarity matrix, which selection needs as well.

    `main_document` says that document 0 is special, as in Multi-XScience, where it is the abstract of the paper being
    written. News clusters have no such document; those features are then NaN, which the ranker is trained to accept.
    """
    background = default_background()
    n = len(cluster)
    tokens = [content_tokens(s) for s in cluster.sentences]
    raw = [_WORD.findall(s) for s in cluster.sentences]
    doc, position = np.asarray(cluster.doc_of), np.asarray(cluster.position, dtype=float)
    n_docs = int(doc.max()) + 1
    member = np.eye(n_docs)[doc]
    doc_sentences = member.sum(axis=0)[doc]
    others = 1 - member

    x = graph.tfidf(tokens, background.idf)
    z = background.embed(tokens)
    sim, lsa = x @ x.T, np.clip(z @ z.T, 0, None)
    mean_x, mean_z = _block_mean(sim, member), _block_mean(lsa, member)
    max_x, max_z = _block_max(sim, doc, n_docs), _block_max(lsa, doc, n_docs)
    n_other = max(n_docs - 1, 1)
    rank = graph.lexrank(sim) * n
    idf = [[background.idf.get(w, 0.0) for w in t] or [0.0] for t in tokens]
    size = np.array([max(len(r), 1) for r in raw], dtype=float)
    order = np.argsort(np.argsort(-rank)) / max(n - 1, 1)
    in_doc = np.array([(rank[doc == doc[i]] > rank[i]).sum() for i in range(n)], dtype=float)

    columns = {
        "position": position,
        "position_relative": position / np.maximum(doc_sentences - 1, 1),
        "doc_sentences": doc_sentences,
        "n_docs": np.full(n, n_docs),
        "n_sentences": np.full(n, n),
        "words": [word_count(s) for s in cluster.sentences],
        "word_length": [sum(map(len, r)) for r in raw] / size,
        "stop_ratio": [sum(w.lower() in STOPWORDS for w in r) for r in raw] / size,
        "digits": [sum(w[0].isdigit() for w in r) for r in raw],
        "capitals": [sum(w[0].isupper() for w in r[1:]) for r in raw] / size,
        "commas": [s.count(",") for s in cluster.sentences],
        "parentheses": [s.count("(") for s in cluster.sentences],
        "question": [s.rstrip().endswith("?") for s in cluster.sentences],
        "points_back": [bool(r) and r[0].lower() in _POINTS_BACK for r in raw],
        "first_person": [any(w.lower() in _FIRST_PERSON for w in r) for r in raw],
        "idf_mean": [np.mean(v) for v in idf],
        "idf_max": [max(v) for v in idf],
        "known_words": [sum(v > 0 for v in row) / len(row) for row in idf],
        "tfidf_centroid": sim.mean(axis=1),
        "tfidf_own_doc": mean_x[np.arange(n), doc],
        "tfidf_other_docs": (mean_x * others).sum(axis=1) / n_other,
        "tfidf_other_max": (max_x * others).max(axis=1),
        "tfidf_docs_covered": ((max_x * others) > 0.25).sum(axis=1) / n_other,
        "lsa_centroid": lsa.mean(axis=1),
        "lsa_own_doc": mean_z[np.arange(n), doc],
        "lsa_other_docs": (mean_z * others).sum(axis=1) / n_other,
        "lsa_other_max": (max_z * others).max(axis=1),
        "lexrank": rank,
        "lexrank_lsa": graph.lexrank(lsa, threshold=0.3) * n,
        "textrank": graph.textrank(tokens) * n,
        "rank_in_cluster": order,
        "rank_in_doc": in_doc,
    }
    if main_document:
        columns["is_main"] = doc == 0
        columns["tfidf_main"] = mean_x[:, 0]
        columns["tfidf_main_max"] = max_x[:, 0]
        columns["lsa_main"] = mean_z[:, 0]
        columns["doc_tfidf_main"] = (member.T @ mean_x[:, 0] / member.sum(axis=0).clip(1))[doc]
    else:
        columns |= {name: np.full(n, np.nan) for name in MAIN}
    return np.column_stack([np.asarray(columns[name], dtype=np.float32) for name in NAMES]), sim
