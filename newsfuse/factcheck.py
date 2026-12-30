"""Checks that names, numbers and dates in a summary come from the source articles.

Three findings are possible:

* `unsupported`: the name or number is in no source.
* `misplaced`: it is in a source, but never next to the words it is used with here ("200 injured" when the sources
  say "200 evacuated"), or a negation was added or lost.
* `conflict`: the summary agrees with one article while another gives a different number for the same thing.

The checker is rule based. It is meant for text that stays close to its sources, such as compressed or model-rewritten
sentences; it does not understand free paraphrase.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import asdict, dataclass

from .text import STOPWORDS, content_tokens, split_sentences

_SMALL = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()  # noqa: E501
_NUMBER_WORDS = {w: i for i, w in enumerate(_SMALL)}
_TENS = {w: 10 * i for i, w in enumerate("twenty thirty forty fifty sixty seventy eighty ninety".split(), start=2)}
_SCALE = {"hundred": 100, "thousand": 1000, "lakh": 10**5, "million": 10**6, "crore": 10**7, "billion": 10**9}
_SCALE |= {"trillion": 10**12, "bn": 10**9, "m": 10**6, "k": 1000}
_NUMERAL = re.compile(r"\d+(?:,\d+)*(?:\.\d+)?")
_WORD = re.compile(rf"{_NUMERAL.pattern}(?!\.?[^\W_])|[^\W_]+(?:['\u2019-][^\W_]+)*|%")
_ATTACHED_UNIT = re.compile(r"(?<![\w-])(\d[\d,.]*)(bn|m|k|km|kg|mm|cm|am|pm|mph)\b")  # "$2bn", "40km"
_NAME = re.compile(
    r"(?<![\w-])[A-Z][\w\u2019'-]*(?:\.[A-Z])*(?:\s+(?:of|the|de|al|bin|van|von)(?=\s+[A-Z])|\s+[A-Z][\w\u2019'-]*)*"
)
_POSSESSIVE = re.compile(r"['\u2019]s\b")
_NEGATION = frozenset("not no never none neither nor without cannot denied denies deny".split())
_DATES = frozenset(
    """monday tuesday wednesday thursday friday saturday sunday january february march april june july august
    september october november december""".split()
)
_VAGUE = frozenset("one".split())  # "one of the", "no one": seldom a count
CONTEXT = 4  # words on each side that say what a number or name is about


@dataclass(frozen=True)
class Finding:
    kind: str
    text: str
    sentence: int
    note: str
    sources: tuple[int, ...] = ()

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class Mention:
    text: str
    value: float | str
    context: frozenset[str]
    unit: str = ""  # first content word after a number
    topic: frozenset[str] = frozenset()  # for numbers: the context without the unit and without names
    phrase: str = ""  # for numbers: the number with the word after it, for messages


def _words(sentence: str) -> list[str]:
    return _WORD.findall(_ATTACHED_UNIT.sub(r"\1 \2", sentence.replace("n't", " not")))


def _stem(word: str) -> str:
    t = content_tokens(word)
    return t[0] if t else ""


_DATE_STEMS = frozenset(_stem(w) for w in _DATES)


def _context(words: Sequence[str], start: int, end: int) -> frozenset[str]:
    """The nearest content words on both sides."""
    left = [s for w in reversed(words[:start]) if (s := _stem(w)) and not s[0].isdigit()][:CONTEXT]
    right = [s for w in words[end:] if (s := _stem(w)) and not s[0].isdigit()][:CONTEXT]
    return frozenset(left + right)


def numbers(sentence: str) -> list[Mention]:
    """Numerals and spelled-out numbers with their values: "1.2 million", "two hundred", "3,500"."""
    words = _words(sentence)
    out, i = [], 0
    while i < len(words):
        w = words[i].lower()
        start, value = i, None
        if _NUMERAL.fullmatch(w):
            value = float(w.replace(",", ""))
            i += 1
        else:
            parts = w.split("-")
            if all(p in _NUMBER_WORDS or p in _TENS for p in parts) and w not in _VAGUE:
                value = float(sum(_NUMBER_WORDS.get(p, 0) + _TENS.get(p, 0) for p in parts))
                i += 1
                if w in _TENS and i < len(words) and 0 < _NUMBER_WORDS.get(words[i].lower(), 0) < 10:
                    value += _NUMBER_WORDS[words[i].lower()]
                    i += 1
            elif (
                w in ("a", "one") and i + 1 < len(words) and words[i + 1].lower() in _SCALE and len(words[i + 1]) > 2
            ):
                value = 1.0
                i += 1
        if value is None:
            i += 1
            continue
        while i < len(words) and words[i].lower() in _SCALE:
            value *= _SCALE[words[i].lower()]
            i += 1
        unit = next((s for x in words[i : i + 3] if (s := "%" if x in ("%", "percent") else _stem(x))), "")
        context = _context(words, start, i)
        capitalized = {_stem(w) for w in words[1:] if w[0].isupper()}
        topic = context - capitalized - _DATE_STEMS - {unit}
        text = " ".join(words[start:i])
        out.append(Mention(text, value, context, unit, topic, " ".join([text, *words[i : i + 1]])))
    return out


def names(sentence: str) -> list[Mention]:
    """Capitalized phrases, weekdays and months. A lone capitalized first word counts only if it is an acronym."""
    words = _words(sentence)
    out = []
    for m in _NAME.finditer(sentence):
        phrase = m.group().strip()
        parts = [_POSSESSIVE.sub("", p) for p in phrase.split()]
        while parts and parts[0].lower() in STOPWORDS:
            parts = parts[1:]
        if not parts:
            continue
        at_start = not re.search(r"\w", sentence[: m.start()])
        lone = len(parts) == 1 and len(phrase.split()) == 1
        if at_start and lone and not (len(parts[0]) > 1 and parts[0].isupper()) and parts[0].lower() not in _DATES:
            continue
        before = len(_words(sentence[: m.start()]))
        length = len(_words(phrase))
        out.append(Mention(" ".join(parts), " ".join(parts).lower(), _context(words, before, before + length)))
    return out


def _negated(sentence: str) -> frozenset[str]:
    """The content words that directly follow a negation: {"reopen"} for "did not reopen"."""
    words = _words(sentence)
    out = set()
    for i, w in enumerate(words):
        if w.lower() in _NEGATION:
            following = next((t for x in words[i + 1 :] if x.lower() not in _NEGATION and (t := _stem(x))), "")
            out.add(following)
    return frozenset(out - {""})


class FactChecker:
    """Holds the indexed sources, so that many summaries can be checked against them."""

    def __init__(self, documents: Sequence[str], min_context: float = 0.5) -> None:
        self.min_context = min_context
        self.sentences: list[str] = []
        self.doc: list[int] = []
        for d, text in enumerate(documents):
            for s in split_sentences(text):
                self.sentences.append(s)
                self.doc.append(d)
        self.numbers = [(i, m) for i, s in enumerate(self.sentences) for m in numbers(s)]
        self.vocab = [frozenset(content_tokens(s)) for s in self.sentences]
        self.negated = [_negated(s) for s in self.sentences]
        self.lower = [f" {_POSSESSIVE.sub('', ' '.join(_words(s)).lower())} " for s in self.sentences]

    def _best_context(self, mention: Mention, sentence_ids: Sequence[int]) -> float:
        """Largest share of the mention's neighbouring words found in one of these source sentences."""
        if not mention.context:
            return 1.0
        return max((len(mention.context & self.vocab[i]) / len(mention.context) for i in sentence_ids), default=0.0)

    def _check_number(self, m: Mention, sentence: int) -> list[Finding]:
        same = [(i, s) for i, s in self.numbers if s.value == m.value]
        if not same:
            return [Finding("unsupported", m.text, sentence, "this number is in no source")]
        placed = [
            i
            for i, s in same
            if (not m.unit or not s.unit or m.unit == s.unit or m.unit in self.vocab[i])
            and self._best_context(m, [i]) >= self.min_context
        ]
        if not placed:
            return [Finding("misplaced", m.text, sentence, "the sources use this number for something else")]
        if not m.unit or m.value in range(1900, 2101):
            return []
        docs = {self.doc[i] for i in placed}
        for i, s in self.numbers:
            different = s.value != m.value and s.unit == m.unit and self.doc[i] not in docs
            if different and len(m.topic & s.topic) >= 2:
                note = f"another source says {s.phrase}"
                return [Finding("conflict", m.phrase, sentence, note, (min(docs), self.doc[i]))]
        return []

    def _check_name(self, m: Mention, sentence: int) -> list[Finding]:
        text = " ".join(_words(str(m.value)))
        found = [i for i, s in enumerate(self.lower) if f" {text} " in s]
        if not found:
            # "President Droupadi Murmu" is fine if every part is known and the parts occur together
            parts = [p for p in text.split() if p not in STOPWORDS]
            found = [i for i, s in enumerate(self.lower) if all(f" {p} " in s for p in parts)]
        if not found:
            return [Finding("unsupported", m.text, sentence, "this name is in no source")]
        if self._best_context(m, found) < self.min_context:
            return [Finding("misplaced", m.text, sentence, "the sources use this name in another context")]
        return []

    def _check_negation(self, sentence: str, index: int) -> list[Finding]:
        words = frozenset(content_tokens(sentence))
        if not words:
            return []
        share = [len(words & v) / len(words) for v in self.vocab]
        close = [i for i, x in enumerate(share) if x >= 0.8]
        if not close:
            return []
        here = _negated(sentence)
        added = [here - self.negated[i] for i in close]
        dropped = [(self.negated[i] - here) & words for i in close]
        if all(x or y for x, y in zip(added, dropped, strict=True)):
            verb, word = ("adds", min(added[0])) if added[0] else ("drops", min(dropped[0]))
            return [Finding("misplaced", sentence, index, f'the sentence {verb} a negation of "{word}"')]
        return []

    def check(self, summary: Sequence[str]) -> list[Finding]:
        out: list[Finding] = []
        for i, sentence in enumerate(summary):
            for m in numbers(sentence):
                out += self._check_number(m, i)
            for m in names(sentence):
                out += self._check_name(m, i)
            out += self._check_negation(sentence, i)
        return out
