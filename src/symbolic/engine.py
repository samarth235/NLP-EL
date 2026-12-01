"""Symbolic consistency engine.

Given a claim and its evidence text, run deterministic checks and return
``consistent | inconsistent | not_applicable`` with human-readable reasons.

Checks
------
1. number      - each claim number appears in the evidence after normalization
                 (rounding tolerance), or can be derived from two evidence numbers
                 (difference, sum, ratio, percentage change, share).
2. near_miss   - unmatched claim number that is a scale/unit/x10 distortion of an
                 evidence number (strong evidence of a numeric hallucination).
3. bps_pct     - handled by normalization (bps are converted to percentage points).
4. direction   - "increased"/"decreased" agrees with the sign of the change implied
                 by the evidence (via year-anchored values or evidence wording).
5. period      - years / quarters / YoY-vs-QoQ in the claim are present in evidence.
"""
from __future__ import annotations

import itertools
import re
from dataclasses import dataclass, field

import config
from src.symbolic.numbers import Quantity, extract_period, extract_quantities, infer_document_scale

UP_WORDS = r"increas\w*|ris(?:e|es|ing|en)|rose|gr(?:ew|ow(?!th)|ows|owing|own)|up\b|higher|gain\w*|improv\w*|expand\w*|jump\w*|climb\w*|surg\w*|grew"
DOWN_WORDS = r"decreas\w*|declin\w*|f(?:ell|all|alls|alling|allen)\b|down\b|lower\w*|drop\w*|reduc\w*|contract\w*|shrank|shrink\w*|dip\w*|plung\w*|slid\w*|loss(?:es)?\b"
UP_RE = re.compile(rf"\b(?:{UP_WORDS})", re.IGNORECASE)
DOWN_RE = re.compile(rf"\b(?:{DOWN_WORDS})", re.IGNORECASE)
NEG_RE = re.compile(r"\b(?:not|no|never|neither|nor|didn't|did not|wasn't|weren't|isn't)\b", re.IGNORECASE)

CONSISTENT, INCONSISTENT, NA = "consistent", "inconsistent", "not_applicable"


@dataclass
class CheckResult:
    check: str
    verdict: str
    reason: str
    strong: bool = False    # strong inconsistency (near-miss, direction, period)
    anchored: bool = False  # tied to a specific evidence number, so the claim is about this evidence


@dataclass
class SymbolicResult:
    verdict: str
    reasons: list[str] = field(default_factory=list)
    checks: list[CheckResult] = field(default_factory=list)

    @property
    def strong(self) -> bool:
        return any(c.strong and c.verdict == INCONSISTENT for c in self.checks)

    @property
    def anchored(self) -> bool:
        return any(c.anchored and c.verdict == INCONSISTENT for c in self.checks)

    def to_dict(self) -> dict:
        return {
            "verdict": self.verdict,
            "strong": self.strong,
            "anchored": self.anchored,
            "reasons": self.reasons,
            "checks": [c.__dict__ for c in self.checks],
        }


def _close(a: float, b: float, tol: float) -> bool:
    return abs(a - b) <= tol


def _direction(text: str) -> int:
    """+1 for increase wording, -1 for decrease, 0 for none/ambiguous. Negation flips."""
    up = len(UP_RE.findall(text))
    down = len(DOWN_RE.findall(text))
    if up and not down:
        d = 1
    elif down and not up:
        d = -1
    else:
        return 0
    if NEG_RE.search(text):
        d = -d
    return d


def _same_kind(c: Quantity, e: Quantity) -> bool:
    if c.kind == "percent" or e.kind == "percent":
        # a claim number without any unit may still be a percentage ("margin was 4.4")
        return c.kind == e.kind or (c.kind == "count" and not c.explicit_scale)
    return True  # currency vs count are interchangeable (tables often drop "$")


def _match_direct(c: Quantity, ev: list[Quantity], rel: float) -> Quantity | None:
    hits = _match_direct_all(c, ev, rel)
    return hits[0] if hits else None


def _match_direct_all(c: Quantity, ev: list[Quantity], rel: float) -> list[Quantity]:
    return [e for e in ev if _match_one(c, e, rel)]


def _match_one(c: Quantity, e: Quantity, rel: float) -> bool:
    if not _same_kind(c, e):
        return False
    tol = max(c.tolerance(rel), e.tolerance(rel))
    if c.kind != e.kind and "percent" in (c.kind, e.kind):
        tol = e.tolerance(rel)  # unit-less claim vs % evidence: no rounding slack
    if _close(c.value, e.value, tol) or _close(abs(c.value), abs(e.value), tol):
        return True
    # evidence written without explicit scale (e.g. table "in millions"):
    # compare mantissas when only the claim carries a scale word, unless the
    # document declares its scale, in which case the scales must agree
    if c.explicit_scale and not e.explicit_scale and c.kind != "percent":
        if e.implied_scale and e.implied_scale != c.scale:
            return False
        if _close(c.mantissa, e.mantissa, max(c.tolerance(rel) / c.scale, e.tolerance(rel))):
            return True
    return False


# Which arithmetic a claim may be referring to, gated by its wording. Gating keeps the
# derivation search from "explaining" a corrupted number by coincidence.
_OP_CUES = {
    "diff": r"chang|differen|increas|decreas|grew|grow|declin|rose|fell|drop|varian|more than|less than|by how much|gap|net\b",
    "pct": r"percent|%|rate|proportion|portion|share|margin|fraction|ratio|bps|basis point",
    "sum": r"total|sum\b|combined|together|aggregate|altogether|and\b",
    "avg": r"average|mean\b|avg",
    "ratio": r"ratio|times\b|multiple|per\b|divided",
}
_OPS_FOR_CUE = {
    "diff": {"diff", "pp_diff", "pct_change"},
    "pct": {"pct_change", "pct_share", "pp_diff"},
    "sum": {"sum", "sum3"},
    "avg": {"avg2", "avg3"},
    "ratio": {"ratio", "pct_share"},
}
_ALL_OPS = set().union(*_OPS_FOR_CUE.values())
_PCT_OPS = {"pct_change", "pct_share", "pp_diff"}
_MAX_TRIPLE = 24


def allowed_ops(claim: str) -> set[str]:
    low = claim.lower()
    ops = set()
    for cue, pat in _OP_CUES.items():
        if re.search(pat, low):
            ops |= _OPS_FOR_CUE[cue]
    return ops or _ALL_OPS


def _derivations(ev: list[Quantity], ops: set[str]):
    """Yield (value, description, op, scaled, operands) over evidence numbers.

    ``scaled`` is True when absolute values were used (all operands carry an
    explicit scale); otherwise mantissas are used, because tables usually state
    the scale once in a header ("in millions").
    """
    vals = [e for e in ev if e.kind != "percent"]
    for a, b in itertools.permutations(vals, 2):
        scaled = a.explicit_scale and b.explicit_scale
        av, bv = (a.value, b.value) if scaled else (a.mantissa, b.mantissa)
        if "diff" in ops:
            yield av - bv, f"{a.raw} - {b.raw}", "diff", scaled, (a, b)
        if "sum" in ops:
            yield av + bv, f"{a.raw} + {b.raw}", "sum", scaled, (a, b)
        if "avg2" in ops:
            yield (av + bv) / 2, f"avg({a.raw}, {b.raw})", "avg2", scaled, (a, b)
        if bv != 0:
            if "pct_change" in ops:
                yield (av - bv) / abs(bv) * 100.0, f"change {b.raw} -> {a.raw} in %", "pct_change", scaled, (a, b)
            if "pct_share" in ops:
                yield av / bv * 100.0, f"{a.raw} / {b.raw} in %", "pct_share", scaled, (a, b)
            if "ratio" in ops:
                yield av / bv, f"{a.raw} / {b.raw}", "ratio", scaled, (a, b)
    if ops & {"sum3", "avg3"}:
        for a, b, c in itertools.combinations(vals[:_MAX_TRIPLE], 3):
            scaled = a.explicit_scale and b.explicit_scale and c.explicit_scale
            t = sum(x.value if scaled else x.mantissa for x in (a, b, c))
            if "sum3" in ops:
                yield t, f"{a.raw} + {b.raw} + {c.raw}", "sum3", scaled, (a, b, c)
            if "avg3" in ops:
                yield t / 3, f"avg({a.raw}, {b.raw}, {c.raw})", "avg3", scaled, (a, b, c)
    pcts = [e for e in ev if e.kind == "percent"]
    for a, b in itertools.permutations(pcts, 2):
        if "pp_diff" in ops:
            yield a.value - b.value, f"{a.raw} - {b.raw} (pp)", "pp_diff", True, (a, b)
        if "avg2" in ops:
            yield (a.value + b.value) / 2, f"avg({a.raw}, {b.raw})", "avg2", True, (a, b)
    if ops & {"avg3"}:
        for a, b, c in itertools.combinations(pcts[:_MAX_TRIPLE], 3):
            yield (a.value + b.value + c.value) / 3, f"avg({a.raw}, {b.raw}, {c.raw})", "avg3", True, (a, b, c)


def _derived_matches(c: Quantity, ev: list[Quantity], ops: set[str], limit: int = 20):
    """All derivations that reproduce claim number ``c`` (up to ``limit``)."""
    found = []
    for val, desc, op, scaled, operands in _derivations(ev, ops):
        pct_operands = all(o.kind == "percent" for o in operands)
        if c.kind == "percent":
            if op not in _PCT_OPS and not (pct_operands and op in ("avg2", "avg3")):
                continue
            cv = c.value
            half_unit = 10 ** (-c.decimals) / 2.0 / (100.0 if c.unit == "bps" else 1.0)
            tol = half_unit * 1.01 + abs(cv) * 0.001
        else:
            if op in _PCT_OPS:
                # plain number may be an un-suffixed percentage ("grew 12.5")
                if c.explicit_scale or c.kind == "currency":
                    continue
                cv = c.value
            elif op == "ratio":
                cv = c.value
            else:
                if not scaled and c.explicit_scale and any(o.implied_scale and o.implied_scale != c.scale for o in operands):
                    continue
                cv = c.value if scaled else c.mantissa
            tol = 10 ** (-c.decimals) / 2.0 * 1.01 + abs(cv) * 0.001
        if op in ("avg2", "avg3", "sum3"):
            mags = [abs(o.mantissa) for o in operands]
            if min(mags) == 0 or max(mags) / min(mags) > 50:
                continue
        signless = op in ("diff", "pct_change", "pp_diff")
        if _close(cv, val, tol) or (signless and _close(abs(cv), abs(val), tol)):
            found.append((val, desc, op, operands, signless and not _close(cv, val, tol)))
            if len(found) >= limit:
                break
    return found


def _near_miss(c: Quantity, ev: list[Quantity], rel: float) -> str | None:
    """Detect scale / unit / order-of-magnitude distortions of an evidence number."""
    hit = near_miss_partner(c, ev, rel)
    return hit[0] if hit else None


def near_miss_partner(c: Quantity, ev: list[Quantity], rel: float) -> tuple[str, Quantity] | None:
    """Like ``_near_miss`` but also returns the evidence quantity that was distorted
    (used by the repair module to propose the correct value)."""
    for e in ev:
        if e.value == 0 or c.value == 0:
            continue
        # unit swap: % vs bps (claim 50 bps vs evidence 50%)
        if c.unit == "bps" and e.kind == "percent" and _close(c.mantissa, e.mantissa, e.tolerance(rel)):
            return (f"unit swap: claim '{c.raw}' vs evidence '{e.raw}' (bps vs %)", e)
        if c.unit == "%" and e.unit == "bps" and _close(c.mantissa, e.mantissa, c.tolerance(rel)):
            return (f"unit swap: claim '{c.raw}' vs evidence '{e.raw}' (% vs bps)", e)
        if not _same_kind(c, e):
            continue
        # claim scale disagrees with the document's declared scale ("in millions")
        if c.explicit_scale and not e.explicit_scale and e.implied_scale and c.scale != e.implied_scale \
                and c.kind != "percent" and _close(c.mantissa, e.mantissa, max(10 ** -c.decimals / 2, e.tolerance(rel))):
            return (f"scale swap: claim '{c.raw}' vs evidence '{e.raw}' (document reports in x{e.implied_scale:g})", e)
        # scale-word swap with same mantissa (million vs billion)
        if c.explicit_scale and e.explicit_scale and c.scale != e.scale and _close(
            c.mantissa, e.mantissa, max(10 ** -c.decimals / 2, 1e-9)
        ):
            return (f"scale swap: claim '{c.raw}' vs evidence '{e.raw}'", e)
        ratio = abs(c.value) / abs(e.value)
        for k in (10, 100, 1000, 0.1, 0.01, 0.001):
            if abs(ratio - k) <= k * rel * 2:
                return (f"magnitude x{k:g}: claim '{c.raw}' vs evidence '{e.raw}'", e)
    return None


def _clause_around(text: str, q: Quantity) -> str:
    """The clause (between , ; while/whereas/but and sentence ends) containing q."""
    left = re.split(r"[;,]|\.\s|\bwhile\b|\bwhereas\b|\bbut\b", text[: q.start])[-1]
    right = re.split(r"[;,]|\.\s|\bwhile\b|\bwhereas\b|\bbut\b", text[q.end:])[0]
    return left + text[q.start: q.end] + right


def _year_anchor(text: str, q: Quantity) -> int | None:
    """Year a number refers to: "X in 2022" (right) first, else nearest year to its left
    within the same row/clause ("2022 : 120.5")."""
    right = text[q.end: q.end + 25]
    m = re.match(r"\s*(?:in|for|during|as of|at)\s+(?:fiscal\s+(?:year\s+)?|FY\s?)?((?:19|20)\d{2})", right, re.IGNORECASE)
    if m:
        return int(m.group(1))
    left = text[max(0, q.start - 80): q.start]
    seg = re.split(r"[;\n,]|\.\s|compared|versus|vs\.?|from|to\b", left)[-1]
    years = re.findall(r"\b((?:19|20)\d{2})\b", seg)
    return int(years[-1]) if years else None


class SymbolicEngine:
    def __init__(self, rel_tol: float = config.REL_TOLERANCE, unmatched_policy: str = config.UNMATCHED_POLICY):
        self.rel_tol = rel_tol
        self.unmatched_policy = unmatched_policy

    # --- individual checks -------------------------------------------------
    def check_numbers(self, claim: str, evidence: str) -> list[CheckResult]:
        cq = extract_quantities(claim)
        eq = extract_quantities(evidence)
        if not cq:
            return [CheckResult("number", NA, "claim has no numbers")]
        if not eq:
            return [CheckResult("number", NA, "evidence has no numbers")]
        doc_scale = infer_document_scale(evidence)
        if doc_scale:
            for e in eq:
                if not e.explicit_scale and e.kind != "percent":
                    e.implied_scale = doc_scale
        ops = allowed_ops(claim)
        out = []
        for c in cq:
            if c.kind == "count" and not c.decimals and 0 <= c.value <= 12 and not c.unit:
                continue  # small bare integers are usually counts ("3 segments"), not figures
            hits = _match_direct_all(c, eq, self.rel_tol)
            if hits:
                bad_year = self._year_binding(claim, evidence, hits)
                if bad_year:
                    out.append(CheckResult("number", INCONSISTENT, f"'{c.raw}' {bad_year}", strong=True, anchored=True))
                else:
                    out.append(CheckResult("number", CONSISTENT, f"'{c.raw}' matches evidence '{hits[0].raw}'"))
                continue
            ders = _derived_matches(c, eq, ops)
            if ders:
                out.append(self._order_check(claim, evidence, c, ders))
                continue
            nm = _near_miss(c, eq, self.rel_tol)
            if nm:
                out.append(CheckResult("number", INCONSISTENT, nm, strong=True, anchored=True))
                continue
            if self.unmatched_policy == "inconsistent":
                out.append(CheckResult("number", INCONSISTENT, f"'{c.raw}' not found or derivable from evidence"))
            else:
                out.append(CheckResult("number", NA, f"'{c.raw}' not found (abstain)"))
        return out

    @staticmethod
    def _order_check(claim: str, evidence: str, c: Quantity, ders: list) -> CheckResult:
        """For "change from Y1 to Y2" claims, check that the derivation subtracts the Y1
        value from the Y2 value (not the reverse) when the evidence anchors both years."""
        m = re.search(r"\bfrom\s+(?:\w+\s+){0,3}?((?:19|20)\d{2})\b.*?\bto\s+(?:\w+\s+){0,3}?((?:19|20)\d{2})\b", claim, re.I)
        first = ders[0]
        ok = CheckResult("number", CONSISTENT, f"'{c.raw}' derivable: {first[1]} = {first[0]:.4g}")
        if not m:
            return ok
        y_from, y_to = int(m.group(1)), int(m.group(2))
        if DOWN_RE.search(claim):
            # "decreased by 3.6%" states the magnitude of a negative change
            # (expected sign is negative, so a positive derivation is the "flipped" one)
            ders = [(v, d, op, ops_, v > 0) for v, d, op, ops_, _ in ders]
        verdicts = []
        for _val, desc, op, operands, sign_flipped in ders:
            if op not in ("diff", "pct_change", "pp_diff"):
                return ok  # order-free derivation also explains the number
            a, b = operands  # value = a - b  (a = newer, b = older)
            ya, yb = _year_anchor(evidence, a), _year_anchor(evidence, b)
            if ya is None or yb is None:
                return ok
            right_order = (ya == y_to and yb == y_from)
            wrong_order = (ya == y_from and yb == y_to)
            if right_order and not sign_flipped:
                return CheckResult("number", CONSISTENT, f"'{c.raw}' = {desc} ({y_from}->{y_to})")
            verdicts.append((right_order, wrong_order, sign_flipped, desc))
        if verdicts and all((w and not f) or (r and f) for r, w, f, _ in verdicts):
            return CheckResult("number", INCONSISTENT,
                               f"'{c.raw}' implies change {y_to}->{y_from}; claim says {y_from}->{y_to}", strong=True, anchored=True)
        return ok

    @staticmethod
    def _year_binding(claim: str, evidence: str, hits: list[Quantity]) -> str | None:
        """If the claim names exactly one year and every matching evidence number is
        anchored to a *different* year that the evidence also reports, the value has
        been attributed to the wrong period."""
        cy = extract_period(claim).years
        if len(cy) != 1:
            return None
        (year,) = cy
        if year not in extract_period(evidence).years:
            return None  # handled by the period check
        anchors = [_year_anchor(evidence, h) for h in hits]
        if any(a == year or a is None for a in anchors):
            return None
        return f"belongs to {sorted(set(anchors))} in evidence, not {year}"

    def check_direction(self, claim: str, evidence: str) -> CheckResult:
        cd = _direction(claim)
        if cd == 0:
            return CheckResult("direction", NA, "no direction wording in claim")
        # (a) year-anchored values in evidence: compare newest vs oldest value of same kind
        eq = extract_quantities(evidence)
        cq = [q for q in extract_quantities(claim) if q.kind != "year"]
        anchored = [(y, q) for q in eq if (y := _year_anchor(evidence, q)) is not None and q.kind != "percent"]
        claim_years = sorted(extract_period(claim).years)
        if len(claim_years) >= 2 and anchored:
            old_y, new_y = claim_years[0], claim_years[-1]
            olds = [q for y, q in anchored if y == old_y]
            news = [q for y, q in anchored if y == new_y]
            if len(olds) == 1 and len(news) == 1 and olds[0].value != news[0].value:
                true_dir = 1 if news[0].value > olds[0].value else -1
                if true_dir != cd:
                    return CheckResult(
                        "direction", INCONSISTENT,
                        f"claim says {'increase' if cd > 0 else 'decrease'} but evidence {old_y}={olds[0].raw}, {new_y}={news[0].raw}",
                        strong=True, anchored=True,
                    )
                return CheckResult("direction", CONSISTENT, f"direction matches {old_y}->{new_y} values")
        # (b) negative claim number with "increase" (e.g. "increased by -5%")
        if cq and all(q.mantissa < 0 for q in cq) and cd > 0:
            return CheckResult("direction", INCONSISTENT, "claim says increase but number is negative", strong=True, anchored=True)
        # (c) lexical, localised: direction wording in the evidence clause that holds the
        #     claim's number ("Consumer decreased 2.4%, while Enterprise grew 14.6%")
        for q in cq:
            for e in eq:
                if _match_one(q, e, self.rel_tol):
                    clause = _clause_around(evidence, e)
                    ed = _direction(clause)
                    if ed != 0:
                        if ed != cd:
                            return CheckResult("direction", INCONSISTENT,
                                               f"claim direction contradicts evidence clause '{clause.strip()[:80]}'", strong=True, anchored=True)
                        return CheckResult("direction", CONSISTENT, "direction agrees with evidence clause")
        # (d) lexical, whole evidence: evidence uses only the opposite direction wording
        ed = _direction(evidence)
        if ed != 0:
            if ed != cd:
                return CheckResult("direction", INCONSISTENT, "claim direction wording contradicts evidence wording", strong=True)
            return CheckResult("direction", CONSISTENT, "direction wording agrees with evidence")
        return CheckResult("direction", NA, "evidence gives no direction signal")

    def check_period(self, claim: str, evidence: str) -> CheckResult:
        cp, ep = extract_period(claim), extract_period(evidence)
        if not (cp.years or cp.quarters or cp.comparison):
            return CheckResult("period", NA, "claim has no period")
        problems = []
        if cp.years and ep.years:
            missing = cp.years - ep.years
            if missing:
                problems.append(f"year(s) {sorted(missing)} not in evidence {sorted(ep.years)}")
        if cp.quarters and ep.quarters:
            missing = cp.quarters - ep.quarters
            if missing:
                problems.append(f"quarter(s) {sorted(missing)} not in evidence {sorted(ep.quarters)}")
        if cp.comparison and ep.comparison and not (cp.comparison & ep.comparison):
            problems.append(f"comparison {sorted(cp.comparison)} vs evidence {sorted(ep.comparison)}")
        if problems:
            return CheckResult("period", INCONSISTENT, "; ".join(problems), strong=True)
        if (cp.years and ep.years) or (cp.quarters and ep.quarters) or (cp.comparison and ep.comparison):
            return CheckResult("period", CONSISTENT, "periods agree")
        return CheckResult("period", NA, "evidence has no comparable period")

    # --- aggregate -----------------------------------------------------------
    def verify(self, claim: str, evidence: str) -> SymbolicResult:
        checks = self.check_numbers(claim, evidence)
        checks.append(self.check_direction(claim, evidence))
        checks.append(self.check_period(claim, evidence))
        bad = [c for c in checks if c.verdict == INCONSISTENT]
        good = [c for c in checks if c.verdict == CONSISTENT]
        if bad:
            return SymbolicResult(INCONSISTENT, [c.reason for c in bad], checks)
        if good:
            return SymbolicResult(CONSISTENT, [c.reason for c in good], checks)
        return SymbolicResult(NA, [], checks)


_DEFAULT = None


def verify(claim: str, evidence: str) -> SymbolicResult:
    global _DEFAULT
    if _DEFAULT is None:
        _DEFAULT = SymbolicEngine()
    return _DEFAULT.verify(claim, evidence)
