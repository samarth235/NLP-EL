"""Request / response schemas for the HTTP API (v1)."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

API_VERSION = "1.0.0"


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SourceIn(_Strict):
    text: str = Field("", description="plain text of the source document")
    tables: list[list[list[str]]] = Field(default_factory=list, description="tables as rows of cells; first row is the header")
    title: str | None = Field(None, max_length=200)


class SourceInfo(BaseModel):
    source_id: str
    title: str | None = None
    format: str
    chars: int
    n_tables: int
    sha256: str | None = None
    meta: dict = Field(default_factory=dict)


class EdgarIn(_Strict):
    ticker: str | None = Field(None, max_length=10, pattern=r"^[A-Za-z.\-]{1,10}$")
    cik: int | None = Field(None, ge=1, le=9_999_999_999)
    form: Literal["10-K", "10-Q", "10-K/A", "10-Q/A"] = "10-K"
    accession: str | None = Field(None, pattern=r"^\d{10}-\d{2}-\d{6}$")
    include_xbrl: bool = False


class VerifyIn(_Strict):
    response: str = Field(..., min_length=1, description="the LLM output to check")
    sources: list[SourceIn] = Field(default_factory=list, description="inline source documents")
    source_ids: list[str] = Field(default_factory=list, description="ids of sources stored with /v1/sources")
    fusion: Literal["gated", "strong", "strict"] = "gated"


class RepairIn(VerifyIn):
    generator: Literal["none", "flan-t5"] = "none"


class EvidenceRef(BaseModel):
    text: str
    score: float
    source_id: str
    kind: str
    start: int | None = None
    end: int | None = None
    page: int | None = None
    table: int | None = None
    row: int | None = None


class ClaimOut(BaseModel):
    index: int
    claim: str
    start: int
    end: int
    verdict: Literal["Entailed", "Contradicted", "Neutral"]
    status: Literal["supported", "contradicted", "unsupported", "uncertain", "no_evidence"]
    confidence: float | None
    probabilities: dict[str, float]
    rule: str
    symbolic_verdict: str
    reasons: list[str]
    evidence: list[EvidenceRef]


class VerifyOut(BaseModel):
    request_id: str
    api_version: str = API_VERSION
    model: dict
    claims: list[ClaimOut]
    n_claims: int
    n_flagged: int
    latency_ms: dict[str, float]


class RepairEdit(BaseModel):
    start: int
    end: int
    before: str
    after: str
    reason: str


class ClaimRepairOut(BaseModel):
    index: int
    claim: str
    status: Literal["repaired", "needs_review", "unchanged"]
    verdict_before: str
    repaired_claim: str | None
    strategy: str | None
    reason: str
    edits: list[RepairEdit]
    verification: dict


class RepairOut(BaseModel):
    request_id: str
    repair_id: str
    api_version: str = API_VERSION
    original: str
    proposed: str
    diff: str
    approval_required: bool = True
    claims: list[ClaimRepairOut]
    verification: VerifyOut
    metadata: dict


class DecisionIn(_Strict):
    approve: list[int] = Field(default_factory=list, description="claim indexes whose repair is accepted")
    reject: list[int] = Field(default_factory=list)
    reviewer: str | None = Field(None, max_length=100)


class ExtractOut(BaseModel):
    """Plain text pulled from an uploaded answer file. Nothing is stored."""
    text: str
    format: str
    chars: int
    filename: str | None = None
    n_tables: int = 0


class DecisionOut(BaseModel):
    repair_id: str
    final_text: str
    applied: list[int]
    rejected: list[int]
