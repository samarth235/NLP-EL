"""End-to-end guardrail: decompose -> retrieve -> symbolic check -> NLI -> fuse (-> repair).

    from src.pipeline.pipeline import Guardrail
    g = Guardrail()
    report = g.verify(response_text, [source_doc_text, ...])
    report, fixed = g.repair(response_text, [source_doc_text, ...])

Every claim gets a final verdict (Entailed / Contradicted / Neutral) and a ``status``
for downstream use:

    supported      final verdict Entailed
    contradicted   final verdict Contradicted
    unsupported    final verdict Neutral (the sources do not say this)
    uncertain      the verdict rests on NLI alone and NLI's calibrated confidence is
                   below ``abstain_below`` -> route to human review
    no_evidence    the best retrieved evidence scores below ``min_evidence_score``
"""
from __future__ import annotations

import json
import logging
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

import config
from src.common.io import timer
from src.decompose.decomposer import Decomposer
from src.nli.model import NLIModel
from src.pipeline.fusion import fuse, symbolic_verified
from src.retrieve.retriever import Retriever, Unit, document_units_with_citations
from src.symbolic.engine import SymbolicEngine

log = logging.getLogger(__name__)

STATUS = {"Entailed": "supported", "Contradicted": "contradicted", "Neutral": "unsupported"}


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
    status: str = ""
    confidence: float | None = None
    evidence_refs: list[dict] = field(default_factory=list)
    symbolic_checks: list[dict] = field(default_factory=list)


@dataclass
class Report:
    claims: list[ClaimVerdict] = field(default_factory=list)
    latency_ms: dict = field(default_factory=dict)
    neutral_flag_below: float = 1.0

    def is_flagged(self, c: ClaimVerdict) -> bool:
        if c.final_verdict == "Contradicted" or c.status in ("uncertain", "no_evidence"):
            return True
        if c.final_verdict == "Neutral":
            return c.nli_probs.get("Entailed", 0.0) < self.neutral_flag_below if c.nli_probs else True
        return False

    @property
    def flagged(self) -> list[ClaimVerdict]:
        return [c for c in self.claims if self.is_flagged(c)]

    def to_dict(self) -> dict:
        return {"claims": [asdict(c) for c in self.claims], "latency_ms": self.latency_ms,
                "n_flagged": len(self.flagged)}


class ModelUnavailable(RuntimeError):
    pass


def default_nli(strict: bool | None = None) -> tuple[str, str]:
    """Best available NLI model: INT8 ONNX > FP32 ONNX > fine-tuned torch > zero-shot.

    With ``strict`` (default: env ``GUARDRAIL_STRICT_MODELS=1``, set in the Docker image)
    a missing fine-tuned model raises instead of silently falling back to zero-shot."""
    if strict is None:
        strict = os.environ.get("GUARDRAIL_STRICT_MODELS", "0") == "1"
    override = os.environ.get("GUARDRAIL_NLI_PATH")
    if override:
        return override, os.environ.get("GUARDRAIL_NLI_BACKEND", "onnx")
    if (config.NLI_ONNX_INT8_DIR / "model_quantized.onnx").exists():
        return str(config.NLI_ONNX_INT8_DIR), "onnx"
    if (config.NLI_ONNX_DIR / "model.onnx").exists():
        return str(config.NLI_ONNX_DIR), "onnx"
    if (config.NLI_CHECKPOINT_DIR / "config.json").exists():
        return str(config.NLI_CHECKPOINT_DIR), "torch"
    if strict:
        raise ModelUnavailable(
            "No fine-tuned NLI model found under models/. Train one (python -m src.nli.train), "
            "download a release (python -m src.models.fetch), or set GUARDRAIL_NLI_PATH.")
    log.warning("No fine-tuned NLI model found; using zero-shot %s", config.ZERO_SHOT_NLI_MODEL)
    return config.ZERO_SHOT_NLI_MODEL, "torch"


def load_temperature(nli_path: str) -> float:
    """Temperature fitted on val for this model (release/calibration.json), else 1.0."""
    f = config.CALIBRATION_FILE
    if not f.exists():
        return 1.0
    cal = json.loads(f.read_text())
    return float(cal.get("temperature", {}).get(Path(nli_path).name, 1.0))


class Guardrail:
    def __init__(self, nli_path: str | None = None, nli_backend: str | None = None,
                 coref: str = "rule", use_symbolic: bool = True, use_nli: bool = True,
                 fusion: str = "gated", top_k: int = config.TOP_K, threads: int | None = None,
                 retrieval: str = config.RETRIEVAL_MODE, min_evidence_score: float = config.MIN_EVIDENCE_SCORE,
                 abstain_below: float = config.ABSTAIN_BELOW,
                 weak_override: str = config.WEAK_OVERRIDE_POLICY,
                 neutral_flag_below: float = config.NEUTRAL_FLAG_BELOW,
                 review_verified_contradiction: bool = config.REVIEW_NLI_CONTRADICTION_IF_VERIFIED):
        if use_nli and nli_path is None:
            nli_path, nli_backend = default_nli()
        self.decomposer = Decomposer(coref=coref)
        self.retriever = Retriever(top_k=top_k, mode=retrieval)
        self.symbolic = SymbolicEngine() if use_symbolic else None
        self.nli = NLIModel(nli_path, backend=nli_backend or "torch", threads=threads) if use_nli else None
        if self.nli:
            self.nli.temperature = load_temperature(nli_path)
        self.fusion = fusion
        self.min_evidence_score = min_evidence_score
        self.abstain_below = abstain_below
        self.weak_override = weak_override
        self.neutral_flag_below = neutral_flag_below
        self.review_verified_contradiction = review_verified_contradiction
        self.nli_path, self.nli_backend = nli_path, (nli_backend or "torch") if use_nli else None
        self._repairer = None

    def describe(self) -> dict:
        return {"nli_path": Path(self.nli_path).name if self.nli_path else None, "nli_backend": self.nli_backend,
                "temperature": getattr(self.nli, "temperature", None), "fusion": self.fusion,
                "fusion_tau": config.FUSION_TAU, "retrieval": self.retriever.mode, "top_k": self.retriever.top_k,
                "embed_model": config.EMBED_MODEL, "min_evidence_score": self.min_evidence_score,
                "abstain_below": self.abstain_below, "weak_override": self.weak_override,
                "neutral_flag_below": self.neutral_flag_below,
                "review_verified_contradiction": self.review_verified_contradiction, "coref": self.decomposer.coref}

    # -- claim-level verification (also used for dataset evaluation) -------------
    def verify_pairs(self, claims: list[str], evidences: list[str], lat: dict | None = None,
                     fusion: str | None = None) -> list[dict]:
        lat = lat if lat is not None else {}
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
                final, rule = fuse(s, n, fusion or self.fusion, p_entailed=float(probs[i][0]))
            conf = float(probs[i].max()) if probs is not None else None
            status = STATUS[final]
            if rule == "nli" and conf is not None and conf < self.abstain_below:
                status = "uncertain"
            if (rule == "symbolic_weak_override" and n == "Entailed"
                    and self.weak_override == "uncertain_if_entailed"):
                # the engine could not reproduce a number but the model reads the claim as
                # true: usually arithmetic the engine cannot follow, so ask a human
                status, rule = "uncertain", "symbolic_weak_review"
            if (rule == "nli" and final == "Contradicted" and self.review_verified_contradiction
                    and symbolic_verified(s)):
                # the reverse case: every number checks out (found or calculated, right
                # years) but the model says false. The model cannot do arithmetic, so this
                # is usually a false alarm on a calculated figure: ask a human, do not repair
                status, rule = "uncertain", "nli_vs_symbolic_review"
            out.append({
                "symbolic_verdict": s.verdict if s else "disabled",
                "symbolic_reasons": s.reasons if s else [],
                "symbolic_checks": [c.__dict__ for c in s.checks] if s else [],
                "symbolic_strong": bool(s and s.strong),
                "nli_verdict": n if self.nli else "disabled",
                "nli_probs": dict(zip(config.LABELS, map(float, probs[i]))) if probs is not None else {},
                "final_verdict": final, "rule": rule, "status": status, "confidence": conf,
            })
        return out

    # -- full response verification ----------------------------------------------
    def verify(self, response: str, source_docs: list, fusion: str | None = None) -> Report:
        lat: dict = {}
        with timer(lat, "decompose"):
            claims = self.decomposer.decompose(response)
        with timer(lat, "index_sources"):
            units: list[Unit] = []
            for i, d in enumerate(source_docs):
                units += document_units_with_citations(d, source_id=f"source_{i}")
            self.retriever.index(units)
        with timer(lat, "retrieve"):
            hits = self.retriever.retrieve([c.text for c in claims], units)
        evidences = [" ".join(h.text for h in hs) for hs in hits]
        res = self.verify_pairs([c.text for c in claims], evidences, lat, fusion=fusion)
        rep = Report(latency_ms=lat, neutral_flag_below=self.neutral_flag_below)
        for c, hs, r in zip(claims, hits, res):
            status = r["status"]
            if self.min_evidence_score > 0 and (not hs or hs[0].score < self.min_evidence_score) \
                    and r["final_verdict"] != "Contradicted":
                status = "no_evidence"
            rep.claims.append(ClaimVerdict(
                claim=c.text, start=c.start, end=c.end,
                evidence=[h.text for h in hs], evidence_scores=[h.score for h in hs],
                symbolic_verdict=r["symbolic_verdict"], symbolic_reasons=r["symbolic_reasons"],
                nli_verdict=r["nli_verdict"], nli_probs=r["nli_probs"],
                final_verdict=r["final_verdict"], rule=r["rule"], status=status, confidence=r["confidence"],
                evidence_refs=[dict(h.citation, score=h.score) for h in hs],
                symbolic_checks=r["symbolic_checks"],
            ))
        lat["total_excl_indexing"] = sum(v for k, v in lat.items() if k != "index_sources")
        return rep

    # -- repair ---------------------------------------------------------------------
    def repairer(self, generator=None):
        from src.repair.repairer import Repairer

        if self._repairer is None or generator is not None:
            self._repairer = Repairer(self.verify_pairs, generator=generator)
        return self._repairer

    def repair(self, response: str, source_docs: list, generator=None):
        """Verify, then repair contradicted claims. Returns (Report, RepairReport)."""
        rep = self.verify(response, source_docs)
        fixed = self.repairer(generator).repair(response, rep)
        rep.latency_ms["repair"] = fixed.latency_ms["repair"]
        return rep, fixed


def load_sources(paths: list[str | Path]) -> list[str]:
    return [Path(p).read_text(encoding="utf-8") for p in paths]
