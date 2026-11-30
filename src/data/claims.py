"""Turn QA pairs into declarative claims and linearize tables into evidence text."""
from __future__ import annotations

import math
import re

_PAST = {
    "change": "changed", "increase": "increased", "decrease": "decreased", "grow": "grew",
    "decline": "declined", "fall": "fell", "rise": "rose", "drop": "dropped",
    "improve": "improved", "go up": "went up", "go down": "went down",
}
_COPULA = {"was", "were", "is", "are"}


def _clean_q(q: str) -> str:
    q = q.strip().rstrip("?").strip()
    q = re.sub(r"\s+", " ", q)
    q = re.sub(r"\bthe the\b", "the", q, flags=re.I)
    q = re.sub(r"\s+([,.;:%)])", r"\1", q)
    q = re.sub(r"([($])\s+", r"\1", q)
    return q


def _cap(s: str) -> str:
    return s[:1].upper() + s[1:] if s else s


def question_to_claim(question: str, answer: str) -> str | None:
    """Rule-based conversion of a (question, answer) pair into a declarative claim.

    Returns None when no template applies (those QA pairs are skipped).
    """
    q = _clean_q(question)
    ql = q.lower()
    a = answer.strip()
    if not a:
        return None

    # how much did X increase/decrease ... -> X increased by A ...
    m = re.match(r"^by how much did (.+?) (change|increase|decrease|grow|decline|fall|rise|drop|improve)\b(.*)$", ql) or re.match(
        r"^how much (?:did|does|do|has|have) (.+?) (change|increase|decrease|grow|decline|fall|rise|drop|improve)\b(?: by)?(.*)$", ql
    )
    if m:
        subj, verb, rest = m.group(1), m.group(2), m.group(3).strip()
        return _cap(f"{subj} {_PAST[verb]} by {a}" + (f" {rest}" if rest else "")) + "."

    # what percentage/portion of X is/was Y -> The percentage of X that is/was Y is A
    m = re.match(r"^(?:what|how much) (percentage|percent|portion|proportion|fraction|share|%) (?:of )?(.+)$", ql)
    if m:
        return _cap(f"the {m.group(1) if m.group(1) != '%' else 'percentage'} of {m.group(2)} is {a}") + "."

    # what/how much/how many + copula + X -> X <copula> A
    m = re.match(r"^(?:what|how much|how many|which)\s+(was|were|is|are)\s+(.+)$", ql)
    if m:
        cop, rest = m.group(1), m.group(2)
        rest = re.sub(r"^(?:the )?", "the ", rest)
        return _cap(f"{rest} {cop} {a}") + "."

    # what is X's ... handled above; "what does X consist of" -> X consists of A
    m = re.match(r"^what (?:does|do) (.+?) (consist of|include|comprise|represent|relate to)$", ql)
    if m:
        verb = {"consist of": "consists of", "include": "includes", "comprise": "comprises",
                "represent": "represents", "relate to": "relates to"}[m.group(2)]
        return _cap(f"{m.group(1)} {verb} {a}") + "."

    # in which year was X ... -> X ... in A
    m = re.match(r"^in which year (?:was|were|did) (.+)$", ql)
    if m and re.fullmatch(r"(19|20)\d{2}", a):
        return _cap(f"{m.group(1)} in {a}") + "."

    return None


def format_answer(value, scale: str = "", answer_str: str = "") -> str | None:
    """Format a numeric answer (FinQA exe_ans / TAT-QA arithmetic answer)."""
    if isinstance(value, list):
        parts = [str(v).strip() for v in value if str(v).strip()]
        if not parts:
            return None
        if len(parts) == 1:
            value = parts[0]
        else:
            return ", ".join(parts[:-1]) + " and " + parts[-1]
    if isinstance(value, str):
        v = value.strip()
        if v.lower() in ("yes", "no", ""):
            return None
        try:
            value = float(v.replace(",", "").replace("$", "").replace("%", ""))
        except ValueError:
            return v
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        if math.isnan(value) or math.isinf(value):
            return None
        av = abs(value)
        if av >= 100:
            s = f"{value:,.0f}" if float(value).is_integer() or av >= 1000 else f"{value:,.1f}"
        elif av >= 1:
            s = f"{value:.2f}".rstrip("0").rstrip(".")
        else:
            s = f"{value:.4f}".rstrip("0").rstrip(".")
        if scale == "percent":
            return s + "%"
        if scale in ("thousand", "million", "billion"):
            return f"{s} {scale}"
        return s
    return None


def finqa_answer(qa: dict) -> str | None:
    """Pick a faithful answer string for a FinQA example.

    FinQA's ``answer`` field is sometimes inconsistent with the executed program
    (e.g. '380' vs exe_ans 3.8); we trust the string only if it agrees with exe_ans.
    """
    ans, exe = str(qa.get("answer", "")).strip(), qa.get("exe_ans")
    if isinstance(exe, str):
        return None  # yes/no questions
    try:
        exe = float(exe)
    except (TypeError, ValueError):
        return None
    is_pct = ans.endswith("%")
    try:
        a_val = float(ans.replace("%", "").replace(",", "").replace("$", "").strip())
    except ValueError:
        a_val = None
    if a_val is not None:
        target = exe * 100 if is_pct and abs(exe) <= 10 and abs(a_val) > abs(exe) * 5 else exe
        if math.isclose(a_val, target, rel_tol=0.02, abs_tol=0.01):
            return ans.replace(" %", "%")
    # fall back to the executed answer; percentages in FinQA are fractions
    q = qa.get("question", "").lower()
    if ("percent" in q or "%" in q) and abs(exe) <= 10:
        return format_answer(exe * 100) + "%"
    return format_answer(exe)


# ---------------------------------------------------------------------------
# Table linearization
# ---------------------------------------------------------------------------

def _cell(s) -> str:
    return re.sub(r"\s+", " ", str(s)).strip()


def linearize_table(table: list[list], max_rows: int | None = None) -> list[str]:
    """One sentence per data row: 'Revenue: 2022 = 120.5; 2021 = 100.0.'"""
    if not table:
        return []
    header = [_cell(h) for h in table[0]]
    rows = []
    for r in table[1:]:
        cells = [_cell(c) for c in r]
        if not any(cells[1:]):
            continue
        name = cells[0] or "row"
        parts = []
        for h, v in zip(header[1:], cells[1:]):
            if v:
                parts.append(f"{h} = {v}" if h else v)
        if header[0] and header[0] not in name:
            name = f"{name} ({header[0]})"
        rows.append(f"{name}: " + "; ".join(parts) + ".")
        if max_rows and len(rows) >= max_rows:
            break
    return rows


def table_rows_with_labels(table: list[list]) -> list[tuple[str, str]]:
    """(row_label, linearized_row) pairs for entity-substitution perturbations."""
    lin = linearize_table(table)
    labels = [_cell(r[0]) for r in table[1:] if any(_cell(c) for c in r[1:])]
    return list(zip(labels, lin))
