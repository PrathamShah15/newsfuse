import random

import pytest

from newsfuse import rouge


def reference_scores(ref, cand):
    scorer = pytest.importorskip("rouge_score.rouge_scorer")
    s = scorer.RougeScorer(["rouge1", "rouge2", "rougeLsum"], use_stemmer=True)
    r = s.score("\n".join(ref), "\n".join(cand))
    return r["rouge1"].fmeasure, r["rouge2"].fmeasure, r["rougeLsum"].fmeasure


def test_identical_and_disjoint():
    assert rouge.score(["the cat sat"], ["the cat sat"]) == rouge.Rouge(1, 1, 1)
    assert rouge.score(["the cat sat"], ["dogs bark loudly"]) == rouge.Rouge(0, 0, 0)
    assert rouge.score(["the cat"], []) == rouge.Rouge(0, 0, 0)


def test_matches_google_implementation_on_random_summaries():
    rng = random.Random(1)
    words = "flood floods flooding river rivers the a of in Kochi 200 people evacuated rescue schools closed".split()

    def summary():
        return [" ".join(rng.choices(words, k=rng.randint(1, 15))) for _ in range(rng.randint(1, 5))]

    for _ in range(300):
        ref, cand = summary(), summary()
        ours = rouge.score(ref, cand)
        assert (ours.r1, ours.r2, ours.rl) == pytest.approx(reference_scores(ref, cand), abs=1e-9)
