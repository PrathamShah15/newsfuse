"""Sentence splitting and tokenization."""

from __future__ import annotations

import re
from functools import lru_cache

from nltk.stem.porter import PorterStemmer

_ABBREV = {
    "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "gen", "col", "lt", "sgt", "rep", "sen", "gov", "pres",
    "vs", "etc", "al", "eq", "fig", "figs", "sec", "ref", "refs", "no", "vol", "pp", "ch", "dept", "inc", "ltd",
    "co", "corp", "e.g", "i.e", "cf", "resp", "approx", "u.s", "u.k", "u.n", "a.m", "p.m", "ph.d",
    "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec",
}  # fmt: skip
_BOUNDARY = re.compile(r"""([.!?]+["'\u201d\u2019)\]]*)\s+(?=["'\u201c\u2018(\[]?[A-Z0-9@])""")
_LAST_WORD = re.compile(r"""([^\s("'\u201c\u2018\[]+)$""")

STOPWORDS = frozenset(
    """a about above after again against all also am an and any are as at be because been before being below between
    both but by can could did do does doing down during each few for from further had has have having he her here hers
    him his how however i if in into is it its itself just may me might more most must my no nor not now of off on
    once only or other our out over own s same say says said she should so some such t than that the their them then
    there these they this those through to too under until up upon us very was we were what when where which while
    who whom why will with would you your""".split()
)


def split_sentences(text: str) -> list[str]:
    """Split text at sentence ends, but not after abbreviations, initials or decimals."""
    out: list[str] = []
    for paragraph in re.split(r"\n+", text):
        paragraph = re.sub(r"\s+", " ", paragraph).strip()
        start = 0
        for m in _BOUNDARY.finditer(paragraph):
            before = _LAST_WORD.search(paragraph[start : m.start(1)])
            word = before.group(1).lower() if before else ""
            is_dot = m.group(1).startswith(".") and not m.group(1).startswith("..")
            if is_dot and (word in _ABBREV or (len(word) == 1 and word.isalpha())):
                continue
            out.append(paragraph[start : m.end(1)].strip())
            start = m.end()
        tail = paragraph[start:].strip()
        if tail:
            out.append(tail)
    return out


_stem = lru_cache(maxsize=500_000)(PorterStemmer().stem)
_NON_ALNUM = re.compile(r"[^a-z0-9]+")


def rouge_tokens(text: str) -> list[str]:
    """Lower-case, split on anything that is not alphanumeric, stem words longer than three letters."""
    words = _NON_ALNUM.sub(" ", text.lower()).split()
    return [_stem(w) if len(w) > 3 else w for w in words]


def content_tokens(text: str) -> list[str]:
    """Stemmed tokens without stop words, used to compare sentences."""
    words = _NON_ALNUM.sub(" ", text.lower()).split()
    return [_stem(w) if len(w) > 3 else w for w in words if w not in STOPWORDS]


def word_count(text: str) -> int:
    return len(text.split())
