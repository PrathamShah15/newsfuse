"""Word statistics learned from a large unlabelled corpus: IDF weights and LSA vectors.

LSA factorizes the sentence-term matrix, so two sentences can be similar without sharing a word ("car crash" and
"road accident"). It is small enough to ship with the package and needs no neural network.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from .graph import normalize

ASSET = Path(__file__).parent / "assets" / "background.npz"


@dataclass
class Background:
    idf: dict[str, float]
    vectors: np.ndarray  # one row per word of `idf`, in the same order

    def __post_init__(self) -> None:
        self.index = {w: i for i, w in enumerate(self.idf)}

    def embed(self, tokens: Sequence[Sequence[str]]) -> np.ndarray:
        """One normalized vector per sentence; all zeros when every word is unknown."""
        out = np.zeros((len(tokens), self.vectors.shape[1]))
        for i, sentence in enumerate(tokens):
            for w, n in Counter(sentence).items():
                j = self.index.get(w)
                if j is not None:
                    out[i] += n * self.idf[w] * self.vectors[j]
        return normalize(out)

    @classmethod
    def fit(
        cls, sentences: Iterable[Sequence[str]], size: int = 128, min_count: int = 20, seed: int = 0
    ) -> Background:
        from scipy.sparse import csr_matrix, diags
        from sklearn.decomposition import TruncatedSVD

        counts = [Counter(s) for s in sentences]
        df = Counter(w for c in counts for w in c)
        words = sorted(w for w, n in df.items() if n >= min_count)
        index = {w: i for i, w in enumerate(words)}
        idf = np.log(len(counts) / np.array([df[w] for w in words]))
        rows, cols, data = [], [], []
        for i, c in enumerate(counts):
            for w, n in c.items():
                if w in index:
                    rows.append(i)
                    cols.append(index[w])
                    data.append(n)
        x = csr_matrix((data, (rows, cols)), shape=(len(counts), len(words)), dtype=np.float32) @ diags(
            idf.astype(np.float32)
        )
        length = np.sqrt(x.multiply(x).sum(axis=1)).A1
        x = diags(np.divide(1, length, out=np.zeros_like(length), where=length > 0)) @ x
        svd = TruncatedSVD(size, random_state=seed, n_iter=5).fit(x)
        return cls(dict(zip(words, idf.tolist(), strict=True)), svd.components_.T.astype(np.float32))

    def save(self, path: Path = ASSET) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            words=np.array("\n".join(self.idf)),
            idf=np.array(list(self.idf.values()), dtype=np.float32),
            vectors=self.vectors.astype(np.float16),
        )

    @classmethod
    def load(cls, path: Path = ASSET) -> Background:
        with np.load(path) as z:
            words = str(z["words"]).split("\n")
            return cls(dict(zip(words, z["idf"].tolist(), strict=True)), z["vectors"].astype(np.float32))


@lru_cache(maxsize=1)
def default_background() -> Background:
    return Background.load()
