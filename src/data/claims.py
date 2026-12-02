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


# A cell is header-like when it holds no data value: text, a year, or a unit/scale marker
# such as "(in millions)", "$'000", "2019 €m" or "%".
_YEAR = re.compile(r"(?:19|20)\d\d")
_DATE = re.compile(
    r"\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?\s+\d{1,2}\b|"
    r"\b\d{1,2}\s+(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\b|"
    r"\b(?:q[1-4]|h[12]|fy)\b",
    re.I,
)
_UNIT_ONLY = re.compile(
    r"^[\s($€£¥%'’]*(?:in\s+)?(?:\$|us\$|€|£|¥|%|'000|’000|000s?|thousands?|millions?|billions?|m|bn|k)?"
    r"[\s)'’]*$",
    re.I,
)


def _is_header_cell(c: str) -> bool:
    if not c:
        return True
    rest = _YEAR.sub("", _DATE.sub("", c))
    if not re.search(r"\d", rest):  # text, years, unit markers
        return True
    return bool(_UNIT_ONLY.match(rest))


def _header_row_count(table: list[list[str]]) -> int:
    """Leading rows that describe columns rather than hold data.

    Row 0 is always a header (as in FinQA). Later rows count while their row-label cell is
    empty and none of their value cells holds a data number, or when every value is a bare
    year ('At December 31: | 2019 | 2018'), e.g. TAT-QA's
    ['', 'Years Ended September 30,', ''] / ['', '2019', '2018'] / ['', '(in millions)', ''].
    """
    n = 1
    while n < len(table) - 1:
        cells = table[n]
        vals = [c for c in cells[1:] if c]
        years_only = bool(vals) and all(_YEAR.fullmatch(c) for c in vals)
        if not years_only and (cells[0] or not all(_is_header_cell(c) for c in cells[1:])):
            break
        n += 1
    return n


def _column_headers(header_rows: list[list[str]], width: int) -> list[str]:
    """Merge stacked header rows into one label per column.

    A row with a single non-empty value cell (a spanning caption such as "Fiscal" or
    "(in millions)") applies to every value column; otherwise each label is carried right
    until the next one (a group like "Domestic | | International | ").
    """
    cols: list[list[str]] = [[] for _ in range(width)]
    for row in header_rows:
        row = row + [""] * (width - len(row))
        if row[0]:
            cols[0].append(row[0])
        vals = row[1:]
        filled = [v for v in vals if v]
        if len(filled) == 1 and width > 2:
            spread = [filled[0]] * len(vals)
        else:
            spread, cur = [], ""
            for v in vals:
                cur = v or cur
                spread.append(cur)
        for j, v in enumerate(spread, start=1):
            if v and v not in cols[j]:
                cols[j].append(v)
    return [" ".join(c) for c in cols]


def _linearize_pairs(table: list[list], max_rows: int | None = None) -> list[tuple[str, str]]:
    if not table:
        return []
    width = max(len(r) for r in table)
    t = [[_cell(c) for c in r] + [""] * (width - len(r)) for r in table]
    nh = _header_row_count(t)
    header = _column_headers(t[:nh], width)
    out = []
    for cells in t[nh:]:
        if not any(cells[1:]):
            continue
        label = cells[0]
        name = label or "row"
        parts = []
        for h, v in zip(header[1:], cells[1:]):
            if v:
                parts.append(f"{h} = {v}" if h else v)
        if header[0] and header[0] not in name:
            name = f"{name} ({header[0]})"
        out.append((label, f"{name}: " + "; ".join(parts) + "."))
        if max_rows and len(out) >= max_rows:
            break
    return out


def linearize_table(table: list[list], max_rows: int | None = None) -> list[str]:
    """One sentence per data row: 'Revenue: 2022 = 120.5; 2021 = 100.0.'

    Stacked header rows (common in TAT-QA) are merged, so a row reads
    'Fixed Price: Years Ended September 30, 2019 = $ 1,452.4; ...' instead of losing the year.
    """
    return [s for _, s in _linearize_pairs(table, max_rows)]


def table_rows_with_labels(table: list[list]) -> list[tuple[str, str]]:
    """(row_label, linearized_row) pairs for entity-substitution perturbations."""
    return _linearize_pairs(table)
