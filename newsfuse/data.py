"""Loading groups of related documents.

Three sources give the same `Cluster` objects:

* Multi-XScience (EMNLP 2020): downloaded from the authors' repository at a fixed commit and checksum-verified.
* Multi-News (ACL 2019): read from its `*.src` / `*.tgt` text files, which must be obtained separately.
* A JSON-lines file with one {"id", "documents", "summary"} object per line.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import re
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

from .text import split_sentences

XSCIENCE_COMMIT = "65597703a3d458a2ce4c80611d93675a21aa840c"
XSCIENCE_URL = "https://raw.githubusercontent.com/yaolu/Multi-XScience/{commit}/data/{split}.json.gz"
XSCIENCE_SHA256 = {
    "train": "447590bb3580b489fe388ccaf563b771ce310d4054b188e4d4055916653ce915",
    "val": "fc5a84edad99d9d9fe6e71567b1c198f410e34a3b1e71a56e73b77b930258a8a",
    "test": "40b08749cc676c28b44e9c328dc3befa659eb2a752344e9388918e47efde3444",
}


@dataclass
class Cluster:
    """Documents about one subject and, when known, a human-written summary."""

    id: str
    documents: list[str]
    reference: str = ""
    sentences: list[str] = field(default_factory=list)
    doc_of: list[int] = field(default_factory=list)  # document index of each sentence
    position: list[int] = field(default_factory=list)  # index of each sentence inside its document

    def __post_init__(self) -> None:
        if not self.sentences:
            for d, doc in enumerate(self.documents):
                for p, sentence in enumerate(split_sentences(doc)):
                    if any(ch.isalpha() for ch in sentence):
                        self.sentences.append(sentence)
                        self.doc_of.append(d)
                        self.position.append(p)

    def __len__(self) -> int:
        return len(self.sentences)


def cache_dir() -> Path:
    path = Path(os.environ.get("NEWSFUSE_CACHE", Path.home() / ".cache" / "newsfuse"))
    path.mkdir(parents=True, exist_ok=True)
    return path


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def download_xscience(split: str) -> Path:
    path = cache_dir() / f"multi_xscience_{split}.json.gz"
    if not path.exists():
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(XSCIENCE_URL.format(commit=XSCIENCE_COMMIT, split=split), tmp)
        if _sha256(tmp) != XSCIENCE_SHA256[split]:
            tmp.unlink()
            raise RuntimeError(f"checksum mismatch for the {split} split; the download was discarded")
        tmp.replace(path)
    return path


def load_xscience(split: str, limit: int | None = None) -> list[Cluster]:
    """Document 0 is the paper's own abstract, the others are abstracts of the papers it cites."""
    with gzip.open(download_xscience(split), "rt", encoding="utf-8") as f:
        rows = json.load(f)
    clusters = []
    for i, row in enumerate(rows[:limit]):
        cited = [ref["abstract"].strip() for ref in row["ref_abstract"].values()]
        docs = [row["abstract"].strip(), *(c for c in cited if c)]
        clusters.append(Cluster(id=f"{split}-{i}", documents=docs, reference=row["related_work"].strip()))
    return clusters


def load_multinews(src: str | Path, tgt: str | Path, limit: int | None = None) -> list[Cluster]:
    clusters = []
    with open(src, encoding="utf-8") as fs, open(tgt, encoding="utf-8") as ft:
        for i, (s, t) in enumerate(zip(fs, ft, strict=True)):
            if limit is not None and i >= limit:
                break
            s = s.replace("NEWLINE_CHAR", "\n")
            docs = [d.strip() for d in re.split(r"\|{5}|story_separator_special_tag", s) if d.strip()]
            clusters.append(Cluster(id=f"multinews-{i}", documents=docs, reference=t.strip().lstrip("\u2013 ")))
    return clusters


def load_jsonl(path: str | Path, limit: int | None = None) -> list[Cluster]:
    clusters = []
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            if limit is not None and i >= limit:
                break
            row = json.loads(line)
            clusters.append(Cluster(str(row.get("id", i)), row["documents"], row.get("summary", "")))
    return clusters
