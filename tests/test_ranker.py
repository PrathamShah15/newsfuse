import numpy as np
import pytest

from newsfuse import features, ranker
from newsfuse.data import Cluster
from newsfuse.rouge import ngrams
from newsfuse.text import rouge_tokens
from tests.test_data import CLUSTER


def test_feature_table():
    x, sim = features.extract(CLUSTER)
    assert x.shape == (len(CLUSTER), len(features.NAMES)) and sim.shape == (len(CLUSTER),) * 2
    assert not np.isnan(x[:, : len(features.GENERAL)]).any() and np.isnan(x[:, len(features.GENERAL) :]).all()
    assert not np.isnan(features.extract(CLUSTER, main_document=True)[0]).any()


def test_features_do_not_see_the_reference():
    other = Cluster(CLUSTER.id, CLUSTER.documents, "Something else entirely.")
    assert np.array_equal(features.extract(CLUSTER)[0], features.extract(other)[0], equal_nan=True)


def test_gains_add_up_to_the_total_overlap():
    """The gains along any order of choices must sum to the overlap of the finished summary."""
    ref = rouge_tokens(CLUSTER.reference)
    chosen, total = [], 0.0
    for i in (3, 0, 5, 1):
        length = max(len(rouge_tokens(CLUSTER.sentences[i])), 5)
        total += ranker.true_gain(CLUSTER, chosen, np.array([i]))[0] * length
        chosen.append(i)
    overlap = 0
    for n, weight in ((1, 1), (2, ranker.BIGRAM_WEIGHT)):
        have = sum((ngrams(rouge_tokens(CLUSTER.sentences[i]), n) for i in chosen), start=ngrams([], n))
        overlap += weight * (have & ngrams(ref, n)).total()
    assert total == pytest.approx(overlap)


def test_draft_bookkeeping():
    _, sim = features.extract(CLUSTER)
    draft = ranker.Draft(CLUSTER, sim, 25)
    draft.add(0)
    rows = draft.candidates()
    assert 0 not in rows and all(draft.used + draft.words[i] <= 25 for i in rows)
    state = dict(zip(ranker.STATE, draft.state(rows).T, strict=True))
    assert state["max_sim"] == pytest.approx(sim[0, rows])
    assert (state["n_chosen"] == 1).all() and (state["new_words"] <= 1).all()


def test_training_end_to_end(tmp_path):
    clusters = [Cluster(str(i), CLUSTER.documents, CLUSTER.reference) for i in range(60)]
    path = tmp_path / "model.txt.gz"
    ranker.train(clusters, path, trees=5)
    assert ranker.LearnedSummarizer(path=path)(CLUSTER, 25)
