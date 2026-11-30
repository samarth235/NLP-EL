"""Perturbation functions that turn a true claim into a Contradicted claim.

Each function takes ``(claim, ctx, rng)`` and returns ``(new_claim, new_evidence_or_None, subtype)``
or ``None`` when it does not apply. ``ctx`` carries the evidence text and (optionally)
the table rows of the source document.
"""
from __future__ import annotations

import random
import re

from src.symbolic.numbers import SCALE_NAME, extract_period, extract_quantities

DIRECTION_PAIRS = [
    ("increased", "decreased"), ("increase", "decrease"), ("increases", "decreases"),
    ("rose", "fell"), ("risen", "fallen"), ("grew", "declined"), ("higher", "lower"),
    ("gain", "loss"), ("gains", "losses"), ("growth", "decline"), ("up", "down"),
    ("improved", "deteriorated"), ("expanded", "contracted"), ("more", "less"),
    ("above", "below"), ("profit", "loss"),
]
_DIR = {}
for a, b in DIRECTION_PAIRS:
    _DIR[a], _DIR[b] = b, a

_COPULA_RE = re.compile(r"\b(is|was|are|were)\b(?! not)")


def _fmt_like(old_raw_num: str, new_val: float) -> str:
    """Format new_val using the style (decimals, commas) of old_raw_num."""
    decimals = len(old_raw_num.split(".")[1]) if "." in old_raw_num else 0
    commas = "," in old_raw_num
    if decimals == 0 and abs(new_val - round(new_val)) > 1e-9 and abs(new_val) < 10:
        decimals = 1 if abs(new_val) >= 1 else 2
    s = f"{abs(new_val):,.{decimals}f}" if commas else f"{abs(new_val):.{decimals}f}"
    return s


def _num_span(text: str, q) -> tuple[int, int]:
    m = re.search(r"\d[\d,]*(?:\.\d+)?|\.\d+", text[q.start:q.end])
    return q.start + m.start(), q.start + m.end()


def _replace_num(text: str, q, new_mantissa: float) -> str:
    s, e = _num_span(text, q)
    return text[:s] + _fmt_like(text[s:e], new_mantissa) + text[e:]


# --- 1. negation / direction flip -------------------------------------------
def negation_flip(claim, ctx, rng):
    words = list(re.finditer(r"\b[a-zA-Z]+\b", claim))
    cands = [w for w in words if w.group(0).lower() in _DIR]
    if cands:
        w = rng.choice(cands)
        rep = _DIR[w.group(0).lower()]
        if w.group(0)[0].isupper():
            rep = rep.capitalize()
        return claim[: w.start()] + rep + claim[w.end():], None, "direction_word"
    m = _COPULA_RE.search(claim)
    if m:
        return claim[: m.end()] + " not" + claim[m.end():], None, "insert_not"
    return None


# --- 2. magnitude shift -------------------------------------------------------
def magnitude_shift(claim, ctx, rng):
    qs = [q for q in extract_quantities(claim) if q.mantissa != 0]
    if not qs:
        return None
    q = rng.choice(qs)
    mode = rng.choice(["x10", "div10", "small"])
    m = abs(q.mantissa)
    if mode == "x10":
        new = m * 10
    elif mode == "div10":
        new = m / 10
    else:
        f = rng.choice([-1, 1]) * rng.uniform(0.08, 0.35)
        new = m * (1 + f)
        if abs(new - m) < 10 ** -(q.decimals) and q.decimals == 0:
            new = m + rng.choice([-1, 1]) * max(1, round(m * 0.15))
    out = _replace_num(claim, q, new)
    if out == claim:
        return None
    return out, None, mode


# --- 3. unit / scale swap -------------------------------------------------------
_SCALE_SWAP = {"thousand": "million", "million": "billion", "billion": "million",
               "thousands": "millions", "millions": "billions", "billions": "millions",
               "trillion": "billion", "k": "M", "m": "B", "b": "M", "mn": "bn", "bn": "mn"}


def unit_scale_swap(claim, ctx, rng):
    m = re.search(r"(?<=\d)\s*(thousands?|millions?|billions?|trillion|bn|mn|[kKmMbB])\b", claim)
    if m:
        w = m.group(1)
        rep = _SCALE_SWAP.get(w.lower())
        if rep:
            if w.isupper() and len(w) == 1:
                rep = rep.upper()
            return claim[: m.start(1)] + rep + claim[m.end(1):], None, "scale_word"
    m = re.search(r"(?<=\d)\s*%", claim)
    if m:
        return claim[: m.start()] + " bps" + claim[m.end():], None, "pct_to_bps"
    m = re.search(r"(?<=\d)\s*(bps|basis points)\b", claim)
    if m:
        return claim[: m.start()] + "%" + claim[m.end():], None, "bps_to_pct"
    return None


# --- 4. period swap ----------------------------------------------------------------
_QSWAP = {"Q1": "Q2", "Q2": "Q3", "Q3": "Q4", "Q4": "Q3"}


def period_swap(claim, ctx, rng):
    years = sorted({int(y) for y in re.findall(r"\b((?:19|20)\d{2})\b", claim)})
    ev_years = sorted(extract_period(ctx.get("evidence", "")).years)
    if len(years) >= 2:
        a, b = years[0], years[-1]
        out = re.sub(rf"\b({a}|{b})\b", lambda m: str(b if m.group(1) == str(a) else a), claim)
        if out != claim:
            return out, None, "swap_years_order"
    if len(years) == 1:
        y = years[0]
        others = [e for e in ev_years if e != y]
        new = rng.choice(others) if others else y + rng.choice([-1, 1])
        return re.sub(rf"\b{y}\b", str(new), claim), None, "year_in_evidence" if others else "year_shift"
    m = re.search(r"\bQ([1-4])\b", claim)
    if m:
        new = _QSWAP[f"Q{m.group(1)}"]
        return claim[: m.start()] + new + claim[m.end():], None, "quarter"
    for a, b in (("year-over-year", "quarter-over-quarter"), ("quarter-over-quarter", "year-over-year"),
                 ("YoY", "QoQ"), ("QoQ", "YoY")):
        if a in claim:
            return claim.replace(a, b), None, "yoy_qoq"
    return None


# --- 5. entity / row substitution ----------------------------------------------------
def entity_substitution(claim, ctx, rng):
    """Swap the table row label (line item / segment) mentioned in the claim for another
    row of the same table whose values differ; the swapped row is added to the evidence
    so that the label is a genuine contradiction rather than missing information."""
    rows = ctx.get("table_rows") or []
    low = claim.lower()
    present = [(lab, lin) for lab, lin in rows if len(lab) > 3 and lab.lower() in low]
    if present:
        present.sort(key=lambda x: -len(x[0]))
        lab, lin = present[0]
        others = [(l2, r2) for l2, r2 in rows if l2.lower() != lab.lower() and len(l2) > 3
                  and l2.lower() not in low and r2.split(":", 1)[-1] != lin.split(":", 1)[-1]]
        if others:
            l2, r2 = rng.choice(others)
            i = low.index(lab.lower())
            new_claim = claim[:i] + l2.lower() + claim[i + len(lab):]
            ev = ctx.get("evidence", "")
            if r2 not in ev:
                ev = ev + " " + r2
            return new_claim, ev, "table_row"
    ents = ctx.get("entities") or []
    for e in ents:
        if e in claim:
            alt = [x for x in ents if x != e]
            if alt:
                return claim.replace(e, rng.choice(alt)), None, "named_entity"
    return None


PERTURBATIONS = {
    "negation": negation_flip,
    "magnitude": magnitude_shift,
    "unit_scale": unit_scale_swap,
    "period": period_swap,
    "entity": entity_substitution,
}


def perturb(claim: str, ctx: dict, rng: random.Random, prefer: list[str] | None = None):
    """Apply one applicable perturbation. ``prefer`` is the order to try (for balancing)."""
    order = prefer or rng.sample(list(PERTURBATIONS), len(PERTURBATIONS))
    for name in order:
        res = PERTURBATIONS[name](claim, ctx, rng)
        if res and res[0] != claim:
            new_claim, new_ev, sub = res
            return new_claim, new_ev, name, sub
    return None
