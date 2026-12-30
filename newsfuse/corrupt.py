"""Builds a labelled test set for the fact checker by damaging sentences that are known to be faithful."""

from __future__ import annotations

import random
import re
from collections import Counter

from .compress import compress
from .data import Cluster
from .factcheck import FactChecker, names, numbers
from .text import content_tokens

KINDS = ("new_number", "swapped_number", "new_name", "swapped_name", "negation")
_AUXILIARY = re.compile(r"\b(is|are|was|were|can|could|will|would|has|have|does|do|did)\b(?! not\b)")


def _replace(sentence: str, old: str, new: str) -> str | None:
    pattern = re.compile(rf"(?<!\w){re.escape(old)}(?!\w)")
    return pattern.sub(lambda _: new, sentence, count=1) if pattern.search(sentence) else None


def edited(sentence: str, rng: random.Random) -> str:
    """A faithful but not identical version: shortened, and with one introductory or final clause removed."""
    out = compress(sentence)
    parts = out.split(", ")
    if len(parts) > 2:
        cut = parts[1:] if rng.random() < 0.5 else parts[:-1]
        shorter = ", ".join(cut).rstrip(".") + "."
        if len(shorter.split()) >= 6:
            out = shorter[0].upper() + shorter[1:]
    return out


def corrupt(sentence: str, kind: str, sources: list[str], outside_names: list[str], rng: random.Random) -> str | None:
    """Return the damaged sentence, or None if this kind of damage does not apply to it."""
    if kind == "negation":
        if re.search(r"\b(not|no|never|without|cannot)\b", sentence):
            return (
                re.sub(r"\b(not|never) ", "", sentence, count=1) if re.search(r"\b(not|never) ", sentence) else None
            )
        return _AUXILIARY.sub(r"\1 not", sentence, count=1) if _AUXILIARY.search(sentence) else None
    text = " ".join(sources)
    if kind.endswith("number"):
        mine = [m for m in numbers(sentence) if m.text in sentence]
        if not mine:
            return None
        target = rng.choice(mine)
        known = {m.value: m.text for m in numbers(text)}
        if kind == "swapped_number":
            options = [t for v, t in known.items() if v not in {m.value for m in mine}]
        else:
            options = [str(v) for v in rng.sample(range(2, 5000), 20) if v not in known]
        return _replace(sentence, target.text, rng.choice(options)) if options else None
    mine = names(sentence)
    if not mine:
        return None
    target = rng.choice(mine)
    known_names = {m.text for s in sources for m in names(s)}
    pool = known_names if kind == "swapped_name" else set(outside_names) - known_names
    options = sorted(
        n
        for n in pool
        if n.lower() not in sentence.lower() and not (set(content_tokens(n)) & set(content_tokens(target.text)))
    )
    if kind == "new_name":
        options = [n for n in options if not all(f" {w} " in f" {text.lower()} " for w in n.lower().split())]
    return _replace(sentence, target.text, rng.choice(options)) if options else None


def measure(clusters: list[Cluster], per_cluster: int = 5, seed: int = 0) -> dict[str, dict]:
    """Share of sentences flagged, for faithful edits (should be low) and for each kind of damage (high)."""
    rng = random.Random(seed)
    outside = sorted({m.text for c in clusters[:200] for s in c.sentences for m in names(s)})
    cases: Counter = Counter()
    flagged: Counter = Counter()
    for c in clusters:
        checker = FactChecker(c.documents)
        for s in rng.sample(c.sentences, min(per_cluster, len(c))):
            good = edited(s, rng)
            for kind in ("faithful", *KINDS):
                text = good if kind == "faithful" else corrupt(good, kind, c.sentences, outside, rng)
                if text is None or (kind != "faithful" and text == good):
                    continue
                cases[kind] += 1
                flagged[kind] += any(f.kind != "conflict" for f in checker.check([text]))
    return {
        k: {"cases": cases[k], "flagged": round(100 * flagged[k] / cases[k], 1)}
        for k in ("faithful", *KINDS)
        if cases[k]
    }
