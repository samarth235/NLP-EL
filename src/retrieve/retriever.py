"""Claim -> evidence alignment.

Source documents are split into retrieval units (sentences + linearized table rows).
Each unit keeps a citation: source id, kind and character offsets into the source text
(table rows: table and row index). Three retrieval modes:

* ``dense``  - BGE-small cosine similarity (default, embeddings cached per document set)
* ``bm25``   - Okapi BM25 over lower-cased word/number tokens (lexical baseline)
* ``hybrid`` - reciprocal-rank fusion of the two rankings

A hit carries the dense cosine score (when computed) so callers can apply a relevance
threshold: claims whose best evidence scores below it are reported as "no evidence"
instead of being judged against unrelated text.
"""
from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

import config
from src.data.claims import linearize_table

_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z(\"'$])|\n+")
_TOKEN = re.compile(r"[a-z]+|\d+(?:\.\d+)?")


def split_sentences(text: str) -> list[str]:
    """Fast regex sentence splitter that does not break on decimals ("$1.5 million")."""
    return [u.text for u in _sentence_units(text, "")]


@dataclass
class Unit:
    text: str
    source_id: str = ""
    kind: str = "sentence"          # sentence | table_row
    start: int | None = None        # char offsets into the source text (sentences)
    end: int | None = None
    table: int | None = None        # table / row index (table rows)
    row: int | None = None
    meta: dict = field(default_factory=dict)

    def citation(self) -> dict:
        c = {"source_id": self.source_id, "kind": self.kind}
        if self.kind == "sentence":
            c.update(start=self.start, end=self.end)
        else:
            c.update(table=self.table, row=self.row)
        c.update(self.meta)
        return c


def _sentence_units(text: str, source_id: str) -> list[Unit]:
    out, pos = [], 0
    for part in _SENT_SPLIT.split(text):
        if not part:
            continue
        idx = text.find(part, pos)
        pos = idx + len(part) if idx >= 0 else pos
        s = part.strip()
        if len(s) <= 3:
            continue
        start = (idx + part.index(s)) if idx >= 0 else None
        out.append(Unit(s, source_id, "sentence", start, None if start is None else start + len(s)))
    return out


def document_units_with_citations(doc, source_id: str = "") -> list[Unit]:
    """A source document can be a string or {"id", "text", "tables": [[[...]]], "meta"}."""
    if isinstance(doc, str):
        return _sentence_units(doc, source_id)
    sid = doc.get("id", source_id) or source_id
    units = _sentence_units(doc.get("text", ""), sid)
    for ti, t in enumerate(doc.get("tables", []) or []):
        for ri, row in enumerate(linearize_table(t)):
            units.append(Unit(row, sid, "table_row", table=ti, row=ri))
    for u in units:
        u.meta.update(doc.get("unit_meta", {}) if isinstance(doc, dict) else {})
    return units


def document_units(doc) -> list[str]:
    return [u.text for u in document_units_with_citations(doc)]


@lru_cache(maxsize=1)
def _model():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(config.EMBED_MODEL, device="cpu")


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower().replace(",", ""))


class BM25:
    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.toks = [tokenize(d) for d in docs]
        self.tf = [Counter(t) for t in self.toks]
        self.len = np.array([len(t) for t in self.toks], dtype=np.float32)
        self.avg = float(self.len.mean()) if len(self.len) else 0.0
        df = Counter(w for t in self.toks for w in set(t))
        n = len(docs)
        self.idf = {w: math.log(1 + (n - f + 0.5) / (f + 0.5)) for w, f in df.items()}

    def scores(self, query: str) -> np.ndarray:
        q = tokenize(query)
        out = np.zeros(len(self.toks), dtype=np.float32)
        for i, tf in enumerate(self.tf):
            norm = self.k1 * (1 - self.b + self.b * self.len[i] / (self.avg or 1))
            s = 0.0
            for w in q:
                f = tf.get(w)
                if f:
                    s += self.idf[w] * f * (self.k1 + 1) / (f + norm)
            out[i] = s
        return out


@dataclass
class Hit:
    text: str
    score: float          # dense cosine (dense/hybrid) or BM25 score (bm25)
    index: int
    citation: dict = field(default_factory=dict)


class Retriever:
    def __init__(self, top_k: int = config.TOP_K, cache_size: int = 256, mode: str = "dense", rrf_k: int = 60):
        if mode not in ("dense", "bm25", "hybrid"):
            raise ValueError(mode)
        self.top_k, self.mode, self.rrf_k = top_k, mode, rrf_k
        self._cache: dict[str, tuple] = {}
        self._cache_size = cache_size

    @staticmethod
    def encode(texts: list[str], query: bool = False) -> np.ndarray:
        if query:
            texts = [config.EMBED_QUERY_PREFIX + t for t in texts]
        return _model().encode(texts, normalize_embeddings=True, batch_size=64, convert_to_numpy=True)

    def index(self, units: list) -> tuple:
        texts = [u.text if isinstance(u, Unit) else u for u in units]
        key = hashlib.sha256(("\x1e".join(texts) + self.mode).encode()).hexdigest()
        if key not in self._cache:
            if len(self._cache) >= self._cache_size:
                self._cache.pop(next(iter(self._cache)))
            emb = None
            if self.mode in ("dense", "hybrid"):
                emb = self.encode(texts) if texts else np.zeros((0, 384), dtype=np.float32)
            bm = BM25(texts) if self.mode in ("bm25", "hybrid") and texts else None
            self._cache[key] = (texts, emb, bm)
        return self._cache[key]

    def retrieve(self, claims: list[str], units: list, k: int | None = None) -> list[list[Hit]]:
        k = k or self.top_k
        texts, emb, bm = self.index(units)
        if not texts or not claims:
            return [[] for _ in claims]
        dense = (self.encode(claims, query=True) @ emb.T) if emb is not None else None
        out = []
        for qi, claim in enumerate(claims):
            if self.mode == "dense":
                order, score = np.argsort(-dense[qi]), dense[qi]
            elif self.mode == "bm25":
                s = bm.scores(claim)
                order, score = np.argsort(-s, kind="stable"), s
            else:
                s = bm.scores(claim)
                rank_d = np.empty(len(texts)); rank_d[np.argsort(-dense[qi])] = np.arange(len(texts))
                rank_b = np.empty(len(texts)); rank_b[np.argsort(-s, kind="stable")] = np.arange(len(texts))
                rrf = 1 / (self.rrf_k + rank_d) + 1 / (self.rrf_k + rank_b)
                order, score = np.argsort(-rrf), dense[qi]
            hits = []
            for i in order[:k]:
                u = units[i]
                cit = u.citation() if isinstance(u, Unit) else {"unit": int(i)}
                hits.append(Hit(texts[i], float(score[i]), int(i), cit))
            out.append(hits)
        return out
