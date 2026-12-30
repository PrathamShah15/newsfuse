import json
from pathlib import Path

import pytest

from newsfuse import pipeline
from newsfuse.corrupt import measure
from newsfuse.data import Cluster
from newsfuse.evaluate import evaluate
from newsfuse.pipeline import summarize
from newsfuse.ranker import LearnedSummarizer
from newsfuse.text import word_count

EXAMPLES = json.loads((Path(pipeline.__file__).parent / "assets" / "examples.json").read_text())
FLOOD, METRO = (e["documents"] for e in EXAMPLES)


@pytest.mark.parametrize("words", [20, 60, 110, 400])
@pytest.mark.parametrize("documents", [FLOOD, METRO])
def test_summary_is_short_and_traceable(documents, words):
    result = summarize(documents, words, shorten=False)
    assert 0 < word_count(result.text) <= words
    for s in result.sentences:
        assert result.source_sentences[s.source] == (s.document, s.text)
        assert s.text in documents[s.document]
        assert s.document not in s.also_in
    assert all(f.kind == "conflict" for f in result.findings)


def test_disagreement_between_articles_is_reported():
    findings = summarize(FLOOD, 110).findings
    assert [(f.kind, f.text, f.sources) for f in findings] == [("conflict", "200 people", (0, 1))]


def test_reprinted_article_is_ignored():
    result = summarize([*FLOOD, FLOOD[0]], 110)
    assert result.copies == {4: 0}
    assert result.text == summarize(FLOOD, 110).text


@pytest.mark.parametrize("documents", [[], [""], ["...", "123"]])
def test_no_text(documents):
    assert summarize(documents).sentences == []


def test_one_very_long_sentence_is_returned():
    assert len(summarize(["word " * 300 + "end."], 50).sentences) == 1


def test_wrong_rewrites_are_dropped():
    def model(sentences):
        return "Heavy rain flooded parts of Marlow Bay on Monday. Nine people were injured when a wall collapsed."

    result = summarize(FLOOD, 110, rewriter=model)
    assert result.text == "Heavy rain flooded parts of Marlow Bay on Monday."
    assert result.rejected == ["Nine people were injured when a wall collapsed."]


def test_original_sentences_are_used_when_every_rewrite_is_wrong():
    result = summarize(FLOOD, 110, rewriter=lambda s: "Nine people were injured in Paris.")
    assert result.text == summarize(FLOOD, 110).text


def test_learned_summarizer_in_parallel_after_use_in_this_process():
    """Forked workers used to hang here."""
    clusters = [Cluster(str(i), FLOOD, "Rain flooded Marlow Bay.") for i in range(6)]
    system = LearnedSummarizer()
    one = evaluate("a", system, clusters, 60)
    two = evaluate("b", system, clusters, 60, workers=2)
    assert (one.rouge == two.rouge).all()


def test_factcheck_measurement():
    rows = measure([Cluster("f", FLOOD), Cluster("m", METRO)] * 5)
    assert rows["faithful"]["flagged"] < 10 < 80 < rows["new_number"]["flagged"]
