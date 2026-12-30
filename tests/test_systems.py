import numpy as np
import pytest

from newsfuse.background import Background, default_background
from newsfuse.data import Cluster
from newsfuse.systems import GraphSummarizer, groups_of_similar, similarity
from newsfuse.text import content_tokens, word_count
from tests.test_data import CLUSTER


@pytest.mark.parametrize("rank", ["textrank", "lexrank"])
@pytest.mark.parametrize("sim", ["cluster", "corpus", "lsa", "mix"])
@pytest.mark.parametrize("pick", ["greedy", "mmr", "submodular"])
def test_every_combination(rank, sim, pick):
    chosen = GraphSummarizer(rank, sim, pick)(CLUSTER, 25)
    assert chosen and sum(word_count(CLUSTER.sentences[i]) for i in chosen) <= 25


def test_mmr_avoids_the_same_fact_twice():
    c = Cluster(
        "x",
        [
            "The flood in Kochi displaced 200 people on Monday.",
            "The flood in Kochi displaced 200 people Monday.",
            "Schools near the flood in Kochi stay closed.",
        ],
    )
    assert set(GraphSummarizer(pick="mmr", trade_off=0.5)(c, 18)) != {0, 1}


@pytest.mark.parametrize("docs", [["Only one sentence here."], ["Same text.", "Same text."], ["the of and", "is it"]])
def test_tiny_inputs(docs):
    c = Cluster("t", docs)
    for pick in ("greedy", "mmr", "submodular"):
        assert GraphSummarizer(pick=pick)(c, 50)


def test_lsa_finds_related_words():
    sim = similarity([content_tokens(t) for t in ("car crash", "traffic accident", "protein folding")], "lsa")
    assert sim[0, 1] > 0.4 > sim[0, 2]


def test_background_round_trip(tmp_path):
    b = Background.fit([["a", "b"], ["b", "c"], ["a", "c"], ["d", "a"]] * 10, size=2, min_count=2)
    b.save(tmp_path / "b.npz")
    again = Background.load(tmp_path / "b.npz")
    assert list(again.idf) == list(b.idf)
    assert again.embed([["a", "b"]]) == pytest.approx(b.embed([["a", "b"]]), abs=1e-3)
    assert not default_background().embed([["zzzz"]]).any()


def test_groups():
    sim = np.eye(6)
    sim[:3, :3] = 1
    sim[3:, 3:] = 1
    g = groups_of_similar(sim, size=3)
    assert len(set(g[:3])) == 1 and len(set(g[3:])) == 1 and g[0] != g[3]
