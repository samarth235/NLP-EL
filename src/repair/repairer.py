"""Surgical, evidence-grounded repair of contradicted claims.

Design rules (see README "Repair"):

* Only claims whose final verdict is ``Contradicted`` are touched. Entailed claims are
  never edited. Neutral claims are not "fixed" either: the evidence does not say what
  the right statement is, so they are returned as ``needs_review``.
* A repair is a small edit inside the claim's character span: a wrong number is
  replaced by the evidence value it distorts, or a direction word is flipped. The rest
  of the response is copied byte for byte.
* Every candidate is **re-verified** against the same evidence. It is accepted only if
  (a) the symbolic engine finds every number in it supported by the evidence and no
  inconsistency, and (b) the fused verdict is ``Entailed``. Otherwise the claim is
  returned as ``needs_review`` with the reason. Nothing is ever changed silently.
* Optional neural fallback: Flan-T5-small rewrites the claim given the evidence. Its
  output passes the same re-verification gate plus a similarity gate, so the model can
  never add unsupported content.

The repairer returns a full audit record: original text (unchanged), repaired text,
per-claim status, edits with absolute offsets, reasons, evidence and versions.
"""
from __future__ import annotations

import difflib
import re
import time
from dataclasses import asdict, dataclass, field
from typing import Callable

import config
from src.symbolic.engine import (
    CONSISTENT,
    INCONSISTENT,
    SymbolicEngine,
    _derivations,
    _derived_matches,
    _direction,
    _match_direct_all,
    _same_kind,
    _year_anchor,
    allowed_ops,
    near_miss_partner,
)
from src.symbolic.numbers import SCALE_NAME, Quantity, extract_period, extract_quantities, infer_document_scale

REPAIR_VERSION = "1.0.0"
REPAIRED, NEEDS_REVIEW, UNCHANGED = "repaired", "needs_review", "unchanged"

# verifier(claims, evidences) -> [{"final_verdict", "symbolic_verdict", ...}]
Verifier = Callable[[list[str], list[str]], list[dict]]

_FLIP = {
    "increased": "decreased", "increase": "decrease", "increases": "decreases", "increasing": "decreasing",
    "decreased": "increased", "decrease": "increase", "decreases": "increases", "decreasing": "increasing",
    "rose": "fell", "rise": "fall", "rises": "falls", "rising": "falling", "risen": "fallen",
    "fell": "rose", "fall": "rise", "falls": "rises", "falling": "rising", "fallen": "risen",
    "grew": "declined", "grow": "decline", "grows": "declines", "growing": "declining",
    "declined": "increased", "decline": "increase", "declines": "increases", "declining": "increasing",
    "higher": "lower", "lower": "higher",
    "gained": "lost", "dropped": "rose", "improved": "worsened", "worsened": "improved",
}
_FLIP_RE = re.compile(r"\b(" + "|".join(sorted(_FLIP, key=len, reverse=True)) + r")\b", re.IGNORECASE)


@dataclass
class Edit:
    start: int          # offset in the text the edit applies to
    end: int
    before: str
    after: str
    reason: str


@dataclass
class Candidate:
    text: str
    edits: list[Edit]
    strategy: str


@dataclass
class ClaimRepair:
    claim: str
    start: int
    end: int
    verdict_before: str
    status: str                           # repaired | needs_review | unchanged
    repaired_claim: str | None = None
    strategy: str | None = None
    edits: list[dict] = field(default_factory=list)   # absolute offsets in the response
    reason: str = ""
    evidence: list[str] = field(default_factory=list)
    verification: dict = field(default_factory=dict)


@dataclass
class RepairReport:
    original: str
    repaired: str
    claims: list[ClaimRepair]
    metadata: dict
    latency_ms: dict = field(default_factory=dict)

    @property
    def changed(self) -> bool:
        return self.original != self.repaired

    def diff(self) -> str:
        return "".join(difflib.unified_diff(
            self.original.splitlines(keepends=True), self.repaired.splitlines(keepends=True),
            fromfile="original", tofile="repaired"))

    def to_dict(self) -> dict:
        return {"original": self.original, "repaired": self.repaired, "changed": self.changed,
                "diff": self.diff(), "claims": [asdict(c) for c in self.claims],
                "metadata": self.metadata, "latency_ms": self.latency_ms}


# --------------------------------------------------------------------------- formatting
def _fmt(v: float, decimals: int) -> str:
    if decimals <= 0:
        return f"{round(v):,}"
    return f"{v:,.{decimals}f}"


def format_like(c: Quantity, value: float, *, decimals: int, scale: float, claim: str) -> str:
    """Write ``value`` (canonical units) in the style of claim quantity ``c``."""
    if c.mantissa >= 0 and value < 0 and _direction(claim) != 0:
        value = abs(value)  # "decreased by 5%" states a magnitude
    if c.kind == "percent" or (c.kind == "count" and scale == 0):
        if c.unit == "bps":
            return f"{_fmt(value * 100, max(decimals - 2, 0))} bps"
        word = " percent" if re.search(r"percent|per\s+cent", c.raw, re.I) else ("%" if c.unit == "%" else "")
        return f"{_fmt(value, decimals)}{word}"
    scale = scale or 1.0
    cur = c.unit if c.kind == "currency" else ""
    if cur and re.match(re.escape(cur) + r"\s", c.raw):
        cur += " "
    word = ""
    if scale > 1:
        if c.explicit_scale and c.scale == scale:
            m = re.search(r"([A-Za-z]+)\s*\)?$", c.raw)   # keep the claim's own scale token ("M", "bn")
            word = (" " if re.search(r"\d\s+[A-Za-z]+\s*\)?$", c.raw) else "") + m.group(1) if m else " " + SCALE_NAME[scale]
        else:
            word = " " + SCALE_NAME.get(scale, "")
    return f"{cur}{_fmt(value / scale, decimals)}{word}"


def _evidence_scale(e: Quantity) -> float:
    return e.scale if e.explicit_scale else (e.implied_scale or 1.0)


def _decimals_for(v: float, max_dec: int = 3) -> int:
    for d in range(max_dec + 1):
        if abs(v * 10 ** d - round(v * 10 ** d)) < 1e-6:
            return d
    return max_dec


def render_from_evidence(c: Quantity, e: Quantity, claim: str) -> str:
    """Write evidence quantity ``e`` in the style of claim quantity ``c``."""
    if c.kind == "percent" or e.kind == "percent":
        if c.unit == "bps" and e.unit == "%":
            return f"{_fmt(e.value, e.decimals)}%"            # keep the evidence's unit
        if c.unit == "%" and e.unit == "bps":
            return f"{_fmt(e.mantissa, e.decimals)} bps"
        dec = e.decimals if e.unit != "bps" else _decimals_for(e.value)
        return format_like(c, e.value, decimals=dec, scale=0, claim=claim)
    if not c.explicit_scale:
        # claim and evidence share the document's convention ("in millions" tables)
        return format_like(c, e.mantissa, decimals=e.decimals, scale=1.0, claim=claim)
    es = _evidence_scale(e)
    canonical = e.mantissa * es
    if es > 1:
        return format_like(c, canonical, decimals=e.decimals, scale=es, claim=claim)
    if abs(canonical) >= c.scale:
        return format_like(c, canonical, decimals=_decimals_for(canonical / c.scale), scale=c.scale, claim=claim)
    return format_like(c, canonical, decimals=e.decimals, scale=1.0, claim=claim)


_UNIT_WORD_AFTER = re.compile(r"^\s*(?:years?|months?|days?|weeks?|quarters?|employees|people|stores|segments)\b", re.I)


# --------------------------------------------------------------------------- proposals
class Proposer:
    """Deterministic repair candidates for one (claim, evidence) pair."""

    def __init__(self, rel_tol: float = config.REL_TOLERANCE, window: float = 0.5):
        self.rel = rel_tol
        self.window = window  # replacement must be within x(1±window) of the claim value

    def _prepare(self, claim: str, evidence: str):
        cq = extract_quantities(claim)
        eq = extract_quantities(evidence)
        ds = infer_document_scale(evidence)
        if ds:
            for e in eq:
                if not e.explicit_scale and e.kind != "percent":
                    e.implied_scale = ds
        return cq, eq

    def _close_enough(self, a: float, b: float) -> bool:
        if a == 0 or b == 0:
            return False
        r = abs(a) / abs(b)
        return (1 - self.window) <= r <= 1 / (1 - self.window)

    def _for_year(self, evidence, eq, c, hits, year):
        same = [e for e in eq if _same_kind(c, e) and _year_anchor(evidence, e) == year]
        if not same:
            return None
        ref = hits[0].start
        return min(same, key=lambda e: abs(e.start - ref))

    @staticmethod
    def _skip(claim: str, c: Quantity) -> bool:
        if c.kind == "count" and not c.decimals and 0 <= c.value <= 12 and not c.unit:
            return True
        s = claim.find(c.raw, c.start)
        before = claim[s - 1: s] if s > 0 else ""
        after = claim[s + len(c.raw): s + len(c.raw) + 1]
        if "/" in (before, after):
            return True  # part of a date such as 12/31/2011
        return bool(_UNIT_WORD_AFTER.match(claim[s + len(c.raw):])) and c.kind == "count"

    def year_edits(self, claim: str, evidence: str) -> list[Edit]:
        """The claim's figure is in the evidence but for another year: fix the year."""
        years = sorted(extract_period(claim).years)
        if len(years) != 1:
            return []
        y = years[0]
        occ = list(re.finditer(rf"\b{y}\b", claim))
        if len(occ) != 1:
            return []
        cq, eq = self._prepare(claim, evidence)
        targets = set()
        for c in cq:
            if self._skip(claim, c):
                continue
            hits = _match_direct_all(c, eq, self.rel)
            if not hits:
                continue
            anchors = {_year_anchor(evidence, h) for h in hits}
            if y in anchors or None in anchors:
                return []  # this figure is attested for the claimed year
            targets |= anchors
        if len(targets) != 1:
            return []
        (t,) = targets
        m = occ[0]
        return [Edit(m.start(), m.end(), str(y), str(t), f"the figure is reported for {t} in the evidence, not {y}")]

    def number_edits(self, claim: str, evidence: str) -> tuple[list[Edit], list[str]]:
        cq, eq = self._prepare(claim, evidence)
        if not cq or not eq:
            return [], ["no comparable numbers"]
        years = sorted(extract_period(claim).years)
        ops = allowed_ops(claim)
        edits, notes = [], []
        for c in cq:
            if self._skip(claim, c):
                continue
            hits = _match_direct_all(c, eq, self.rel)
            after, reason = None, ""
            if hits:
                if len(years) != 1:
                    continue
                anchors = [_year_anchor(evidence, h) for h in hits]
                if any(a == years[0] or a is None for a in anchors):
                    continue  # supported as written
                e = self._for_year(evidence, eq, c, hits, years[0])
                if e is None:
                    notes.append(f"'{c.raw}' belongs to another year; no {years[0]} value in evidence")
                    continue
                after, reason = render_from_evidence(c, e, claim), f"value for {years[0]} in evidence is '{e.raw}'"
            elif _derived_matches(c, eq, ops):
                continue  # explained by arithmetic over the evidence
            elif (swap := self._derived_unit_swap(claim, c, eq, ops)):
                after, reason = swap
            else:
                nm = near_miss_partner(c, eq, self.rel)
                if nm:
                    reason, e = nm
                    after = render_from_evidence(c, e, claim)
                else:
                    after, reason = self._closest(claim, evidence, c, eq, ops, years)
                    if after is None:
                        notes.append(reason)
                        continue
            start = claim.find(c.raw, c.start)   # c.start may include leading spaces
            if start < 0 or after == c.raw:
                notes.append(f"could not place a replacement for '{c.raw}'")
                continue
            edits.append(Edit(start, start + len(c.raw), c.raw, after, reason))
        return edits, notes

    @staticmethod
    def _derived_unit_swap(claim: str, c: Quantity, eq: list[Quantity], ops: set[str]):
        """A derived figure written with the wrong unit or scale word: "5.6 bps" for a
        5.6% change, "48 billion" for a 48 (million) difference."""
        from dataclasses import replace

        if c.unit == "bps":
            c2 = replace(c, unit="%", value=c.mantissa)
            if _derived_matches(c2, eq, ops):
                word = re.search(r"(bps|bp|basis\s+points?)\s*$", c.raw, re.I)
                if word:
                    return c.raw[: word.start()].rstrip() + "%", f"'{c.raw}' is a percentage computed from the evidence, not basis points"
        if c.explicit_scale and c.kind != "percent":
            c2 = replace(c, explicit_scale=False, scale=1.0, value=c.mantissa)
            ders = _derived_matches(c2, eq, ops)
            scales = {o.implied_scale for d in ders for o in d[3]}
            if ders and len(scales) == 1 and (sc := scales.pop()) and sc != c.scale:
                return (format_like(c, c.mantissa * sc, decimals=c.decimals, scale=sc, claim=claim),
                        f"'{c.raw}' is computed from figures reported in x{sc:g}")
        return None

    def _closest(self, claim, evidence, c, eq, ops, years):
        """Unmatched number: a nearby evidence value (or derivation) that is the only
        plausible source. Several plausible sources -> abstain. Returns (text, reason)."""
        cands = {}
        for e in eq:
            if not _same_kind(c, e) or (c.kind == "percent") != (e.kind == "percent"):
                continue
            a = _year_anchor(evidence, e)
            if len(years) == 1 and a not in (years[0], None):
                continue
            ev_val = e.value if (c.explicit_scale or e.explicit_scale) else e.mantissa
            cv = c.value if (c.explicit_scale or e.explicit_scale) else c.mantissa
            if self._close_enough(cv, ev_val):
                cands[round(e.mantissa * _evidence_scale(e), 6)] = (render_from_evidence(c, e, claim),
                                                                   f"evidence states '{e.raw}'")
        if not cands and len(years) >= 2:
            for val, desc, op, scaled, operands in _derivations(eq, ops):
                if c.kind == "percent" and op not in ("pct_change", "pct_share", "pp_diff"):
                    continue
                if c.kind != "percent" and op in ("pct_change", "pct_share", "pp_diff", "ratio"):
                    continue
                anchors = {_year_anchor(evidence, o) for o in operands}
                if None in anchors or anchors != set(years[:2]) and anchors != set(years):
                    continue
                if op in ("diff", "pct_change", "pp_diff"):
                    a_y, b_y = (_year_anchor(evidence, o) for o in operands[:2])
                    if (a_y, b_y) != (years[-1], years[0]):
                        continue  # keep the claim's from->to order
                cv = c.value if (scaled or c.kind == "percent") else c.mantissa
                if not (self._close_enough(cv, val) or (c.mantissa >= 0 and self._close_enough(cv, abs(val)))):
                    continue
                if c.kind == "percent":
                    text = format_like(c, val, decimals=max(c.decimals, 1), scale=0, claim=claim)
                elif scaled:
                    text = format_like(c, val, decimals=_decimals_for(val / (c.scale or 1)), scale=c.scale, claim=claim)
                else:  # mantissas: same convention as the claim
                    text = format_like(c, val * (c.scale if c.explicit_scale else 1),
                                       decimals=max(c.decimals, _decimals_for(val, 2)),
                                       scale=c.scale if c.explicit_scale else 1.0, claim=claim)
                cands[round(val, 4)] = (text, f"evidence gives {desc} = {val:.4g}")
        if len(cands) == 1:
            return next(iter(cands.values()))
        if not cands:
            return None, f"'{c.raw}': no evidence value it could be corrected to"
        return None, f"'{c.raw}': {len(cands)} possible evidence values, ambiguous"

    @staticmethod
    def direction_edit(claim: str) -> Edit | None:
        words = list(_FLIP_RE.finditer(claim))
        if len(words) != 1:
            return None
        m = words[0]
        w = m.group(1)
        new = _FLIP[w.lower()]
        if w[0].isupper():
            new = new[0].upper() + new[1:]
        return Edit(m.start(), m.end(), w, new, f"evidence shows the opposite direction to '{w}'")

    @staticmethod
    def negation_edit(claim: str) -> Edit | None:
        """Remove a single inserted 'not' ("... is not 5%" -> "... is 5%")."""
        occ = list(re.finditer(r"\bnot\s+", claim))
        if len(occ) != 1:
            return None
        m = occ[0]
        return Edit(m.start(), m.end(), m.group(0), "", "the evidence states the claim without the negation")

    def propose(self, claim: str, evidence: str, sym=None) -> tuple[list[Candidate], list[str]]:
        cands = []
        ye = self.year_edits(claim, evidence)
        if ye:
            cands.append(Candidate(apply_edits(claim, ye), ye, "period"))
        num_edits, notes = self.number_edits(claim, evidence)
        if num_edits:
            cands.append(Candidate(apply_edits(claim, num_edits), num_edits, "number"))
        n = self.negation_edit(claim)
        if n:
            cands.append(Candidate(apply_edits(claim, [n]), [n], "negation"))
        dir_bad = sym is not None and any(
            ch.check == "direction" and ch.verdict == INCONSISTENT for ch in sym.checks)
        d = self.direction_edit(claim) if (dir_bad or not num_edits) else None
        if d:
            cands.append(Candidate(apply_edits(claim, [d]), [d], "direction"))
            if num_edits and not any(e.start < d.end and d.start < e.end for e in num_edits):
                both = sorted(num_edits + [d], key=lambda e: e.start)
                cands.append(Candidate(apply_edits(claim, both), both, "number+direction"))
        return cands, notes


def apply_edits(text: str, edits: list[Edit], offset: int = 0) -> str:
    """Apply non-overlapping edits (offsets relative to ``offset``) right to left."""
    out = text
    last = None
    for e in sorted(edits, key=lambda e: e.start, reverse=True):
        s, t = e.start - offset, e.end - offset
        if last is not None and t > last:
            raise ValueError("overlapping edits")
        if out[s:t] != e.before:
            raise ValueError(f"edit mismatch at {s}:{t}: {out[s:t]!r} != {e.before!r}")
        out = out[:s] + e.after + out[t:]
        last = s
    return out


# --------------------------------------------------------------------------- neural fallback
class FlanT5Rewriter:
    """Optional Flan-T5-small rewrite. Output is a candidate only; it must pass the
    same re-verification gate as rule-based edits."""

    def __init__(self, model_name: str = config.REPAIR_MODEL, max_new_tokens: int = 64):
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        self.model_name = model_name
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name).eval()
        self.max_new_tokens = max_new_tokens

    def __call__(self, claim: str, evidence: str, reasons: list[str]) -> str:
        import torch

        prompt = ("Correct the claim so that it agrees with the evidence. Change as few words as "
                  "possible and copy numbers exactly from the evidence.\n"
                  f"Evidence: {evidence}\nClaim: {claim}\nProblem: {'; '.join(reasons[:2])}\nCorrected claim:")
        enc = self.tok(prompt, return_tensors="pt", truncation=True, max_length=512)
        with torch.no_grad():
            out = self.model.generate(**enc, max_new_tokens=self.max_new_tokens, num_beams=4)
        return self.tok.decode(out[0], skip_special_tokens=True).strip()


def _word_edits(old: str, new: str, reason: str) -> list[Edit]:
    sm = difflib.SequenceMatcher(a=old, b=new, autojunk=False)
    return [Edit(i1, i2, old[i1:i2], new[j1:j2], reason)
            for tag, i1, i2, j1, j2 in sm.get_opcodes() if tag != "equal"]


# --------------------------------------------------------------------------- repairer
class Repairer:
    """Repairs a verified response. ``verifier`` is normally ``Guardrail.verify_pairs``."""

    def __init__(self, verifier: Verifier, generator: str | Callable | None = None,
                 min_similarity: float = 0.75):
        self.verifier = verifier
        self.proposer = Proposer()
        self.gate = SymbolicEngine(unmatched_policy="inconsistent")
        if generator == "flan-t5":
            generator = FlanT5Rewriter()
        self.generator = generator
        self.min_similarity = min_similarity

    @property
    def metadata(self) -> dict:
        gen = getattr(self.generator, "model_name", None) if self.generator else None
        return {"repair_version": REPAIR_VERSION, "generator": gen or ("custom" if self.generator else "none"),
                "acceptance": "symbolic consistent + fused Entailed on the same evidence"}

    # -- gate ---------------------------------------------------------------------------
    def _accept(self, candidates: list[str], evidence: str) -> list[tuple[bool, dict]]:
        if not candidates:
            return []
        ver = self.verifier(candidates, [evidence] * len(candidates))
        out = []
        for text, v in zip(candidates, ver):
            sym = self.gate.verify(text, evidence)
            ok = sym.verdict == CONSISTENT and v.get("final_verdict") == "Entailed"
            out.append((ok, {"final_verdict": v.get("final_verdict"), "symbolic_verdict": sym.verdict,
                             "symbolic_reasons": sym.reasons, "nli_probs": v.get("nli_probs", {})}))
        return out

    def repair_claim(self, claim: str, evidence: str, sym=None, reasons: list[str] | None = None
                     ) -> tuple[str, Candidate | None, str, dict]:
        """Return (status, accepted_candidate, reason, verification)."""
        cands, notes = self.proposer.propose(claim, evidence, sym)
        results = self._accept([c.text for c in cands], evidence)
        for cand, (ok, ver) in zip(cands, results):
            if ok:
                return REPAIRED, cand, "; ".join(e.reason for e in cand.edits), ver
        last = results[-1][1] if results else {}
        if self.generator:
            try:
                new = self.generator(claim, evidence, reasons or [])
            except Exception as exc:  # model failure must never break verification
                notes.append(f"generator failed: {type(exc).__name__}")
                new = None
            if new and new != claim:
                sim = difflib.SequenceMatcher(a=claim, b=new).ratio()
                if sim < self.min_similarity:
                    notes.append(f"generator rewrite too different (similarity {sim:.2f})")
                else:
                    (ok, ver), = self._accept([new], evidence)
                    last = ver
                    if ok:
                        return REPAIRED, Candidate(new, _word_edits(claim, new, "generator rewrite"), "generator"), \
                            "generator rewrite passed re-verification", ver
                    notes.append("generator rewrite failed re-verification")
        if cands:
            notes.append(f"{len(cands)} candidate(s) failed re-verification")
        return NEEDS_REVIEW, None, "; ".join(notes) or "no safe repair found", last

    def repair(self, response: str, report) -> RepairReport:
        """``report`` is a ``Report`` from ``Guardrail.verify(response, ...)``."""
        t0 = time.perf_counter()
        out_claims, abs_edits = [], []
        for c in report.claims:
            evidence = " ".join(c.evidence)
            cr = ClaimRepair(claim=c.claim, start=c.start, end=c.end, verdict_before=c.final_verdict,
                             status=UNCHANGED, evidence=c.evidence)
            if getattr(c, "status", "") == "uncertain":
                cr.status, cr.reason = NEEDS_REVIEW, "verdict uncertain; check by hand, not repaired"
            elif c.final_verdict == "Neutral":
                cr.status, cr.reason = NEEDS_REVIEW, "evidence does not cover the claim; not repaired"
            elif c.final_verdict == "Contradicted":
                sym = self.gate.verify(c.claim, evidence)
                status, cand, reason, ver = self.repair_claim(c.claim, evidence, sym, c.symbolic_reasons)
                cr.status, cr.reason, cr.verification = status, reason, ver
                if cand:
                    placed = self._place(response, c, cand)
                    if placed is None:
                        cr.status = NEEDS_REVIEW
                        cr.reason = "repair found but could not be mapped onto the original text span; " + reason
                    else:
                        cr.repaired_claim, cr.strategy = cand.text, cand.strategy
                        cr.edits = [asdict(e) for e in placed]
                        abs_edits.extend(placed)
            out_claims.append(cr)
        try:
            repaired = apply_edits(response, _dedupe(abs_edits))
        except ValueError:
            # overlapping claim spans: keep the original and ask for review
            repaired = response
            for cr in out_claims:
                if cr.status == REPAIRED:
                    cr.status, cr.reason, cr.edits = NEEDS_REVIEW, "overlapping repairs; " + cr.reason, []
        return RepairReport(response, repaired, out_claims, self.metadata,
                            {"repair": (time.perf_counter() - t0) * 1000})

    @staticmethod
    def _place(response: str, c, cand: Candidate) -> list[Edit] | None:
        """Map claim-relative edits onto absolute offsets in the response. When the claim
        text was rewritten (subject copying / coreference) each edited substring must
        occur exactly once inside the original span."""
        span = response[c.start:c.end]
        if span == c.claim:
            return [Edit(c.start + e.start, c.start + e.end, e.before, e.after, e.reason) for e in cand.edits]
        placed = []
        for e in cand.edits:
            if not e.before:
                return None
            hits = [m.start() for m in re.finditer(re.escape(e.before), span)]
            if len(hits) != 1:
                return None
            s = c.start + hits[0]
            placed.append(Edit(s, s + len(e.before), e.before, e.after, e.reason))
        return placed


def _dedupe(edits: list[Edit]) -> list[Edit]:
    seen, out = set(), []
    for e in edits:
        k = (e.start, e.end, e.after)
        if k not in seen:
            seen.add(k)
            out.append(e)
    return out
