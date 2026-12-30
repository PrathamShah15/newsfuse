import networkx as nx
import numpy as np
import pytest

from newsfuse import graph


def test_pagerank_matches_networkx():
    rng = np.random.default_rng(0)
    for n in (2, 5, 30):
        w = rng.random((n, n)) * (rng.random((n, n)) < 0.4)
        w = w + w.T
        np.fill_diagonal(w, 0)  # some nodes stay isolated
        prior = rng.random(n)
        for p in (None, prior):
            ours = graph.pagerank(w, prior=p)
            theirs = nx.pagerank(
                nx.from_numpy_array(w),
                personalization=None if p is None else dict(enumerate(p)),
                tol=1e-12,
                max_iter=2000,
            )
            assert ours == pytest.approx([theirs[i] for i in range(n)], abs=1e-8)


def test_pagerank_edge_cases():
    assert len(graph.pagerank(np.zeros((0, 0)))) == 0
    assert graph.pagerank(np.zeros((3, 3))) == pytest.approx([1 / 3] * 3)


def test_tfidf_matches_sklearn():
    from sklearn.feature_extraction.text import TfidfVectorizer

    docs = [["flood", "kochi", "flood"], ["school", "kochi"], ["airport"]]
    theirs = TfidfVectorizer(analyzer=lambda d: d).fit_transform(docs).toarray()
    ours = graph.tfidf(docs)
    assert ours @ ours.T == pytest.approx(theirs @ theirs.T)


def test_unusual_sentence_ranks_last():
    tokens = [["flood", "kochi", "rain"], ["flood", "kochi", "rescue"], ["kochi", "flood"], ["cricket", "score"]]
    x = graph.tfidf(tokens)
    assert np.argmin(graph.lexrank(x @ x.T)) == 3
    assert np.argmin(graph.textrank(tokens)) == 3
    assert not np.isnan(graph.textrank([["one"], ["one"], []])).any()
