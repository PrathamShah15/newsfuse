"""ROUGE-1, ROUGE-2 and summary-level ROUGE-L (F1, with stemming).

Written for speed and for use inside training loops; tests/test_rouge.py checks that the numbers equal those of
Google's `rouge-score` package.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

from .text import rouge_tokens


@dataclass(frozen=True)
class Rouge:
    r1: float
    r2: float
    rl: float


def ngrams(tokens: Sequence[str], n: int) -> Counter:
    return Counter(zip(*(tokens[i:] for i in range(n)), strict=False))


def f1(overlap: int, n_candidate: int, n_reference: int) -> float:
    if not overlap:
        return 0.0
    p, r = overlap / n_candidate, overlap / n_reference
    return 2 * p * r / (p + r)


def ngram_f1(candidate: Counter, reference: Counter) -> float:
    if len(reference) < len(candidate):
        overlap = sum(min(c, candidate[g]) for g, c in reference.items() if g in candidate)
    else:
        overlap = sum(min(c, reference[g]) for g, c in candidate.items() if g in reference)
    return f1(overlap, candidate.total(), reference.total())


def _lcs_positions(ref: Sequence[str], cand: Sequence[str]) -> set[int]:
    """Positions in `ref` of one longest common subsequence."""
    common = set(ref) & set(cand)
    if not common:
        return set()
    # Reference tokens that the candidate lacks never change the traceback, so they can be dropped. Dropping
    # candidate tokens in the same way would change how ties are broken and give a different sequence.
    ri = [i for i, t in enumerate(ref) if t in common]
    ct = cand
    n, m = len(ri), len(ct)
    table = [[0] * (m + 1)]
    for i in range(n):
        above, row, t = table[-1], [0], ref[ri[i]]
        for j in range(m):
            row.append(above[j] + 1 if t == ct[j] else max(above[j + 1], row[j]))
        table.append(row)
    out: set[int] = set()
    i, j = n, m
    while i and j:
        if ref[ri[i - 1]] == ct[j - 1]:
            out.add(ri[i - 1])
            i, j = i - 1, j - 1
        elif table[i][j - 1] > table[i - 1][j]:
            j -= 1
        else:
            i -= 1
    return out


def rouge_l_summary(ref_sentences: list[list[str]], cand_sentences: list[list[str]]) -> float:
    n_ref, n_cand = sum(map(len, ref_sentences)), sum(map(len, cand_sentences))
    if not n_ref or not n_cand:
        return 0.0
    left_ref = Counter(t for s in ref_sentences for t in s)
    left_cand = Counter(t for s in cand_sentences for t in s)
    hits = 0
    for ref in ref_sentences:
        union: set[int] = set()
        for cand in cand_sentences:
            union |= _lcs_positions(ref, cand)
        for pos in sorted(union):
            t = ref[pos]
            if left_ref[t] > 0 and left_cand[t] > 0:  # count no token twice
                hits += 1
                left_ref[t] -= 1
                left_cand[t] -= 1
    return f1(hits, n_cand, n_ref)


def score(reference: Sequence[str], candidate: Sequence[str]) -> Rouge:
    """Score a summary; both sides are lists of sentences."""
    ref = [rouge_tokens(s) for s in reference]
    cand = [rouge_tokens(s) for s in candidate]
    rt, ct = [t for s in ref for t in s], [t for s in cand for t in s]
    return Rouge(
        ngram_f1(ngrams(ct, 1), ngrams(rt, 1)),
        ngram_f1(ngrams(ct, 2), ngrams(rt, 2)),
        rouge_l_summary(ref, cand),
    )
