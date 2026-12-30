"""Rule-based sentence shortening: drop words that carry no news."""

from __future__ import annotations

import re

from .data import Cluster
from .text import word_count

_CONNECTIVES = (
    "However|Moreover|Furthermore|In addition|Additionally|Also|Besides|Meanwhile|Nevertheless|Nonetheless|"
    "Therefore|Thus|Hence|Consequently|In fact|Indeed|Specifically|In particular|Finally|Then|"
    "For example|For instance|Interestingly|Notably|Importantly|Unfortunately|In contrast|On the other hand|"
    "In this (?:paper|work|article|study|letter)|Here|To this end|More specifically|In other words"
)
_LEAD = re.compile(rf"^(?:{_CONNECTIVES}),\s+", re.IGNORECASE)
_PARENTHESES = re.compile(r"\s*\((?![A-Z][A-Za-z]*[A-Z]s?\))(?:[^()]|\([^()]*\))*\)")  # keeps "(WHO)"
_BRACKETS = re.compile(r"\s*\[[^\[\]]*\]")
_ADVERB = re.compile(r"\b(?:very|really|quite|extremely|basically|actually)\s+", re.IGNORECASE)
_SPACE = re.compile(r"\s+([,.;:!?])")


def compress(sentence: str) -> str:
    """Remove leading connectives, bracketed text and empty adverbs.

    Attributions ("officials said") stay: without them a claim would read as an established fact."""
    out = _BRACKETS.sub("", _PARENTHESES.sub("", sentence))
    for _ in range(2):  # "However, in this paper, ..."
        out = _LEAD.sub("", out)
    out = _ADVERB.sub("", out)
    out = re.sub(r"\s{2,}", " ", _SPACE.sub(r"\1", out)).strip()
    if word_count(out) < 4:
        return sentence
    return out[0].upper() + out[1:] if sentence[0].isupper() else out


def compress_cluster(cluster: Cluster) -> Cluster:
    """The same cluster with shortened sentences; indices still refer to the same source sentences."""
    return Cluster(
        cluster.id,
        cluster.documents,
        cluster.reference,
        [compress(s) for s in cluster.sentences],
        cluster.doc_of,
        cluster.position,
    )
