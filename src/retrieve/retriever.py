"""Claim -> evidence alignment with BGE-small dense retrieval.

Source documents are split into retrieval units (sentences + linearized table rows),
embedded once and cached; each claim retrieves its top-k units.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

import config
from src.data.claims import linearize_table

_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z(\"'$])|\n+")


def split_sentences(text: str) -> list[str]:
    """Fast regex sentence splitter that does not break on decimals ("$1.5 million")."""
    parts = [p.strip() for p in _SENT_SPLIT.split(text) if p and p.strip()]
    return [p for p in parts if len(p) > 3]


def document_units(doc) -> list[str]:
    """A source document can be a string, or a dict {"text": str, "tables": [[[...]]]}."""
    if isinstance(doc, str):
        return split_sentences(doc)
    units = split_sentences(doc.get("text", ""))
    for t in doc.get("tables", []) or []:
        units += linearize_table(t)
    return units


@lru_cache(maxsize=1)
def _model():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(config.EMBED_MODEL, device="cpu")


@dataclass
class Hit:
    text: str
    score: float
    index: int


class Retriever:
    def __init__(self, top_k: int = config.TOP_K, cache_size: int = 256):
        self.top_k = top_k
        self._cache: dict[str, tuple[list[str], np.ndarray]] = {}
        self._cache_size = cache_size

    @staticmethod
    def encode(texts: list[str], query: bool = False) -> np.ndarray:
        if query:
            texts = [config.EMBED_QUERY_PREFIX + t for t in texts]
        return _model().encode(texts, normalize_embeddings=True, batch_size=64, convert_to_numpy=True)

    def index(self, units: list[str]) -> tuple[list[str], np.ndarray]:
        key = hashlib.sha1("\x1e".join(units).encode()).hexdigest()
        if key not in self._cache:
            if len(self._cache) >= self._cache_size:
                self._cache.pop(next(iter(self._cache)))
            self._cache[key] = (units, self.encode(units) if units else np.zeros((0, 384), dtype=np.float32))
        return self._cache[key]

    def retrieve(self, claims: list[str], units: list[str], k: int | None = None) -> list[list[Hit]]:
        k = k or self.top_k
        units, emb = self.index(units)
        if not units or not claims:
            return [[] for _ in claims]
        q = self.encode(claims, query=True)
        sims = q @ emb.T
        out = []
        for row in sims:
            idx = np.argsort(-row)[:k]
            out.append([Hit(units[i], float(row[i]), int(i)) for i in idx])
        return out
