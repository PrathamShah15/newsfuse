import json

from newsfuse import baselines
from newsfuse.data import Cluster, load_jsonl, load_multinews
from newsfuse.rouge import score
from newsfuse.text import split_sentences, word_count

CLUSTER = Cluster(
    "kochi",
    [
        "Heavy rain flooded Kochi on Monday. About 200 people were evacuated. The mayor thanked volunteers.",
        "Kochi saw severe flooding on Monday. Schools will stay closed until Friday.",
        "Over 200 people were moved to safety. The airport has suspended flights.",
    ],
    "Heavy rain flooded Kochi on Monday, forcing 200 people to evacuate. Schools are closed until Friday.",
)


def test_cluster_layout():
    assert len(CLUSTER) == 7
    assert CLUSTER.doc_of == [0, 0, 0, 1, 1, 2, 2]
    assert CLUSTER.position == [0, 1, 2, 0, 1, 0, 1]


def test_multinews_format(tmp_path):
    (tmp_path / "a.src").write_text("First story. NEWLINE_CHAR More. ||||| Second story. |||||\nOnly one.\n")
    (tmp_path / "a.tgt").write_text("\u2013 The summary.\nAnother.\n")
    clusters = load_multinews(tmp_path / "a.src", tmp_path / "a.tgt")
    assert [len(c.documents) for c in clusters] == [2, 1]
    assert clusters[0].reference == "The summary."
    assert clusters[0].sentences == ["First story.", "More.", "Second story."]


def test_jsonl(tmp_path):
    path = tmp_path / "x.jsonl"
    path.write_text(json.dumps({"id": "q", "documents": ["A b."], "summary": "s"}) + "\n")
    assert load_jsonl(path)[0].id == "q"


def test_baselines_respect_the_budget():
    for system in (baselines.random_sentences, baselines.lead, baselines.oracle):
        chosen = system(CLUSTER, 20)
        assert len(set(chosen)) == len(chosen)
        assert sum(word_count(CLUSTER.sentences[i]) for i in chosen) <= 20


def test_lead_takes_one_sentence_per_document_first():
    assert baselines.lead(CLUSTER, 20)[:3] == [0, 3, 5]


def test_oracle_beats_lead():
    ref = split_sentences(CLUSTER.reference)

    def r2(chosen):
        return score(ref, [CLUSTER.sentences[i] for i in chosen]).r2

    assert r2(baselines.oracle(CLUSTER, 25)) > r2(baselines.lead(CLUSTER, 25))
