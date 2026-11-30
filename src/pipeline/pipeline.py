"""End-to-end guardrail: decompose -> retrieve -> symbolic check -> NLI -> fuse.

    from src.pipeline.pipeline import Guardrail
    g = Guardrail()
    report = g.verify(response_text, [source_doc_text, ...])
"""
from __future__ import annotations

import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path

import config
from src.common.io import timer
from src.decompose.decomposer import Decomposer
from src.nli.model import NLIModel
from src.pipeline.fusion import fuse
from src.retrieve.retriever import Retriever, document_units
from src.symbolic.engine import SymbolicEngine

log = logging.getLogger(__name__)


@dataclass
class ClaimVerdict:
    claim: str
    start: int
    end: int
    evidence: list[str]
    evidence_scores: list[float]
    symbolic_verdict: str
    symbolic_reasons: list[str]
    nli_verdict: str
    nli_probs: dict
    final_verdict: str
    rule: str


@dataclass
class Report:
    claims: list[ClaimVerdict] = field(default_factory=list)
    latency_ms: dict = field(default_factory=dict)

    @property
    def flagged(self) -> list[ClaimVerdict]:
        return [c for c in self.claims if c.final_verdict != "Entailed"]

    def to_dict(self) -> dict:
        return {"claims": [asdict(c) for c in self.claims], "latency_ms": self.latency_ms,
                "n_flagged": len(self.flagged)}


def default_nli() -> tuple[str, str]:
    """Best available NLI model: INT8 ONNX > FP32 ONNX > fine-tuned torch > zero-shot."""
    if (config.NLI_ONNX_INT8_DIR / "model_quantized.onnx").exists():
        return str(config.NLI_ONNX_INT8_DIR), "onnx"
    if (config.NLI_ONNX_DIR / "model.onnx").exists():
        return str(config.NLI_ONNX_DIR), "onnx"
    if (config.NLI_CHECKPOINT_DIR / "config.json").exists():
        return str(config.NLI_CHECKPOINT_DIR), "torch"
    log.warning("No fine-tuned NLI model found; using zero-shot %s", config.ZERO_SHOT_NLI_MODEL)
    return config.ZERO_SHOT_NLI_MODEL, "torch"


class Guardrail:
    def __init__(self, nli_path: str | None = None, nli_backend: str | None = None,
                 coref: str = "rule", use_symbolic: bool = True, use_nli: bool = True,
                 fusion: str = "gated", top_k: int = config.TOP_K, threads: int | None = None):
        if nli_path is None:
            nli_path, nli_backend = default_nli()
        self.decomposer = Decomposer(coref=coref)
        self.retriever = Retriever(top_k=top_k)
        self.symbolic = SymbolicEngine() if use_symbolic else None
        self.nli = NLIModel(nli_path, backend=nli_backend or "torch", threads=threads) if use_nli else None
        self.fusion = fusion

    # -- claim-level verification (also used for dataset evaluation) -------------
    def verify_pairs(self, claims: list[str], evidences: list[str], lat: dict | None = None) -> list[dict]:
        lat = lat if lat is not None else {}
        syms = []
        with timer(lat, "symbolic"):
            syms = [self.symbolic.verify(c, e) if self.symbolic else None for c, e in zip(claims, evidences)]
        if self.nli:
            with timer(lat, "nli"):
                probs = self.nli.predict_proba(evidences, claims)
            nli_labels = [config.LABELS[i] for i in probs.argmax(-1)]
        else:
            probs, nli_labels = None, ["Entailed"] * len(claims)
        out = []
        for i, (s, n) in enumerate(zip(syms, nli_labels)):
            if not self.nli:
                from src.pipeline.fusion import symbolic_only_label
                final, rule = symbolic_only_label(s), "symbolic_only"
            else:
                final, rule = fuse(s, n, self.fusion, p_entailed=float(probs[i][0]))
            out.append({
                "symbolic_verdict": s.verdict if s else "disabled",
                "symbolic_reasons": s.reasons if s else [],
                "symbolic_strong": bool(s and s.strong),
                "nli_verdict": n if self.nli else "disabled",
                "nli_probs": dict(zip(config.LABELS, map(float, probs[i]))) if probs is not None else {},
                "final_verdict": final, "rule": rule,
            })
        return out

    # -- full response verification ----------------------------------------------
    def verify(self, response: str, source_docs: list) -> Report:
        lat: dict = {}
        with timer(lat, "decompose"):
            claims = self.decomposer.decompose(response)
        with timer(lat, "index_sources"):
            units = [u for d in source_docs for u in document_units(d)]
            self.retriever.index(units)
        with timer(lat, "retrieve"):
            hits = self.retriever.retrieve([c.text for c in claims], units)
        evidences = [" ".join(h.text for h in hs) for hs in hits]
        res = self.verify_pairs([c.text for c in claims], evidences, lat)
        rep = Report(latency_ms=lat)
        for c, hs, r in zip(claims, hits, res):
            rep.claims.append(ClaimVerdict(
                claim=c.text, start=c.start, end=c.end,
                evidence=[h.text for h in hs], evidence_scores=[h.score for h in hs],
                symbolic_verdict=r["symbolic_verdict"], symbolic_reasons=r["symbolic_reasons"],
                nli_verdict=r["nli_verdict"], nli_probs=r["nli_probs"],
                final_verdict=r["final_verdict"], rule=r["rule"],
            ))
        lat["total_excl_indexing"] = sum(v for k, v in lat.items() if k != "index_sources")
        return rep


def load_sources(paths: list[str | Path]) -> list[str]:
    return [Path(p).read_text(encoding="utf-8") for p in paths]
