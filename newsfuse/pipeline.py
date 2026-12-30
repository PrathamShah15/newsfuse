"""From a list of articles to a checked summary that knows where every sentence came from."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field

from . import select
from .compress import compress_cluster
from .data import Cluster
from .evaluate import Summarizer
from .factcheck import FactChecker, Finding
from .ranker import LearnedSummarizer
from .systems import similarity
from .text import content_tokens, split_sentences

Rewriter = Callable[[list[str]], str]
SAME_FACT = 0.45  # similarity from which another article counts as reporting the same thing
SAME_ARTICLE = 0.9  # share of common sentences from which two articles count as copies


@dataclass
class SummarySentence:
    text: str
    document: int  # which article it was taken from; -1 for a rewritten sentence
    source: int  # index of the source sentence; -1 for a rewritten sentence
    also_in: list[int] = field(default_factory=list)  # other articles that report the same


@dataclass
class Summary:
    sentences: list[SummarySentence]
    findings: list[Finding]
    source_sentences: list[tuple[int, str]]  # (article, sentence)
    copies: dict[int, int]  # ignored article -> the article that it repeats
    rejected: list[str] = field(default_factory=list)  # rewritten sentences that failed the fact check

    @property
    def text(self) -> str:
        return " ".join(s.text for s in self.sentences)

    def as_dict(self) -> dict:
        return {"text": self.text, **asdict(self)}


def find_copies(documents: Sequence[str]) -> dict[int, int]:
    """Agency stories are often reprinted word for word; counting them twice would distort the ranking."""
    seen = [frozenset(s.lower() for s in split_sentences(d)) for d in documents]
    copies: dict[int, int] = {}
    for j in range(len(documents)):
        for i in range(j):
            small = min(len(seen[i]), len(seen[j]))
            if i not in copies and small and len(seen[i] & seen[j]) / small >= SAME_ARTICLE:
                copies[j] = i
                break
    return copies


def summarize(
    documents: Sequence[str],
    words: int = 110,
    system: Summarizer | None = None,
    rewriter: Rewriter | None = None,
    shorten: bool = True,
) -> Summary:
    """Summarize articles about one event in at most `words` words.

    With a `rewriter`, the chosen sentences are rephrased by a language model and every rewritten sentence that the
    fact checker objects to is dropped. If nothing survives, the original sentences are used.
    """
    if words < 1:
        raise ValueError("words must be positive")
    copies = find_copies(documents)
    cluster = Cluster("input", ["" if i in copies else d for i, d in enumerate(documents)])
    if len(cluster) == 0:
        return Summary([], [], [], copies)
    shown = [(d, s) for d, s in zip(cluster.doc_of, cluster.sentences, strict=True)]
    work = compress_cluster(cluster) if shorten else cluster
    chosen = (system or LearnedSummarizer(caution=0.1))(work, words)
    chosen = select.reading_order(chosen, cluster.doc_of, cluster.position)

    sim = similarity([content_tokens(s) for s in work.sentences], "corpus")
    picked = []
    for i in chosen:
        near = {cluster.doc_of[j] for j in range(len(cluster)) if sim[i, j] >= SAME_FACT} - {cluster.doc_of[i]}
        picked.append(SummarySentence(work.sentences[i], cluster.doc_of[i], i, sorted(near)))

    checker = FactChecker(cluster.documents)
    rejected: list[str] = []
    if rewriter is not None:
        kept: list[SummarySentence] = []
        for sentence in split_sentences(rewriter([p.text for p in picked])):
            if any(f.kind != "conflict" for f in checker.check([sentence])):
                rejected.append(sentence)
            else:
                kept.append(SummarySentence(sentence, -1, -1))
        picked = kept or picked
    return Summary(picked, checker.check([p.text for p in picked]), shown, copies, rejected)
