"""Number extraction and normalization for financial text.

Handles: currency symbols/codes, thousands separators, decimals, parenthesised
negatives, %, bps / basis points, scale words (thousand/million/billion/trillion
and K/M/B/MM/bn/mn), and years / fiscal periods.

Canonical units
---------------
* currency / count -> absolute value (scale applied)
* percent          -> percentage points (12.5% -> 12.5)
* bps              -> converted to percentage points (50 bps -> 0.5), kind="percent"
* year             -> kept separately, never compared as a magnitude
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

SCALE_WORDS = {
    "thousand": 1e3, "thousands": 1e3, "k": 1e3,
    "million": 1e6, "millions": 1e6, "mn": 1e6, "mm": 1e6, "m": 1e6, "mil": 1e6,
    "billion": 1e9, "billions": 1e9, "bn": 1e9, "b": 1e9,
    "trillion": 1e12, "trillions": 1e12, "tn": 1e12, "t": 1e12,
}
SCALE_NAME = {1e3: "thousand", 1e6: "million", 1e9: "billion", 1e12: "trillion"}

_CURRENCY = r"(?P<cur>US\$|\$|€|£|¥|₹|(?<![A-Za-z])(?:USD|EUR|GBP|INR|Rs\.?)(?![A-Za-z]))"
_NUM = r"(?P<num>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?|\.\d+)"
_SCALE = r"(?P<scale>thousands?|millions?|billions?|trillions?|mn|mm|bn|tn|mil|[kKmMbBtT])\b"
_PCT = r"(?P<pct>%|percent\b|per\s+cent\b|pct\b)"
_BPS = r"(?P<bps>bps\b|bp\b|basis\s+points?\b)"

NUMBER_RE = re.compile(
    rf"(?P<neg_paren>\()?\s*(?P<sign>[-−–+])?\s*{_CURRENCY}?\s*(?P<neg_paren2>\()?\s*(?P<sign2>[-−–])?\s*{_NUM}"
    rf"(?:\s*(?P<close_paren>\)))?"
    rf"(?:\s*(?:{_PCT}|{_BPS}|{_SCALE}))?"
    rf"(?:\s*(?P<close_paren2>\)))?",
    re.IGNORECASE,
)

YEAR_RE = re.compile(r"(?<![$£€\d.,])\b(?:FY\s?|fiscal\s+(?:year\s+)?)?((?:19|20)\d{2})\b(?![.,]\d)", re.IGNORECASE)
FY_SLASH_RE = re.compile(r"\b((?:19|20)\d{2})\s*[/–-]\s*(\d{2})\b(?![.,]?\d)")
FY_SHORT_RE = re.compile(r"\bFY\s?'?(\d{2})\b", re.IGNORECASE)
QUARTER_RE = re.compile(
    r"\b(?:(Q[1-4])|([1-4])Q|(first|second|third|fourth)\s+quarter)\b", re.IGNORECASE
)
_QWORD = {"first": "Q1", "second": "Q2", "third": "Q3", "fourth": "Q4"}


@dataclass
class Quantity:
    value: float            # canonical value (see module docstring)
    kind: str               # "currency" | "percent" | "count" | "year"
    raw: str                # matched text
    start: int
    end: int
    mantissa: float = 0.0   # value before scale was applied (signed)
    scale: float = 1.0      # 1, 1e3, 1e6, ...
    explicit_scale: bool = False
    unit: str = ""          # "%", "bps", "$", ...
    decimals: int = 0       # digits after the decimal point as written
    implied_scale: float = 0.0  # document-level scale ("in millions") for unscaled numbers

    def tolerance(self, rel: float = 0.005) -> float:
        """Absolute tolerance: max of relative tolerance and half a display unit."""
        display_unit = 10 ** (-self.decimals) * self.scale
        if self.unit == "bps":
            display_unit /= 100.0
        return max(abs(self.value) * rel, display_unit / 2.0 + 1e-12)


@dataclass
class Period:
    years: set = field(default_factory=set)
    quarters: set = field(default_factory=set)
    comparison: set = field(default_factory=set)  # {"yoy", "qoq"}


def _parse_float(s: str) -> float:
    return float(s.replace(",", ""))


def _is_year_like(m: re.Match, text: str) -> bool:
    num = m.group("num")
    if m.group("cur") or m.group("pct") or m.group("bps") or m.group("scale"):
        return False
    if "," in num or "." in num:
        return False
    if not re.fullmatch(r"(19|20)\d{2}", num):
        return False
    return True


_MONTH_BEFORE_RE = re.compile(
    r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\.?\s*$",
    re.IGNORECASE,
)
_DOC_SCALE_RE = re.compile(
    r"\bin\s+(?:\w+\s+){0,2}?(thousands|millions|billions)\b|(?:[$£€]|\b(?:usd|rs|inr|eur|gbp))\s?'?(000s?|m|mn|bn|million|billion)\b",
    re.IGNORECASE,
)


def infer_document_scale(text: str) -> float:
    """Scale declared once for a table/section, e.g. '(in millions)', '$000', '£m'.
    Returns 0 when none or when several conflicting scales are declared."""
    found = set()
    for m in _DOC_SCALE_RE.finditer(text):
        w = (m.group(1) or m.group(2)).lower()
        found.add({"thousands": 1e3, "000": 1e3, "000s": 1e3, "millions": 1e6, "m": 1e6, "mn": 1e6,
                   "million": 1e6, "billions": 1e9, "bn": 1e9, "billion": 1e9}[w])
    return found.pop() if len(found) == 1 else 0.0


def extract_quantities(text: str, include_years: bool = False) -> list[Quantity]:
    out: list[Quantity] = []
    for m in NUMBER_RE.finditer(text):
        num_s = m.group("num")
        _start, end = m.start("num"), m.end()
        # skip numbers glued to letters (e.g. "Q3", "10-K", "S&P500")
        before = text[m.start("num") - 1] if m.start("num") > 0 else " "
        if before.isalpha() and not m.group("cur"):
            continue
        if before == "-" and m.start("num") >= 2 and text[m.start("num") - 2].isalpha():
            continue  # "10-K", "Form-8"
        after_idx = m.end("num")
        if text[after_idx:after_idx + 2][:1] == "-" and text[after_idx + 1:after_idx + 2].isalpha():
            continue  # "10-K", "10-Q"
        if after_idx < len(text) and text[after_idx].isalpha() and not (
            m.group("scale") or m.group("pct") or m.group("bps")
        ):
            # e.g. "3rd", "2Q" ... but allow "5x"? skip
            continue

        # day-of-month in a date ("December 31, 2019")
        if _MONTH_BEFORE_RE.search(text[max(0, m.start("num") - 12): m.start("num")]) and not (
            m.group("cur") or m.group("pct") or m.group("scale")
        ) and re.fullmatch(r"\d{1,2}", num_s):
            continue
        # footnote markers "(1)", "(a)" right after a label
        if re.fullmatch(r"\d", num_s) and m.group("neg_paren") and m.group("close_paren") and not m.group("cur"):
            continue
        if _is_year_like(m, text):
            if include_years:
                y = int(num_s)
                out.append(Quantity(y, "year", num_s, m.start("num"), m.end("num"), y))
            continue

        mantissa = _parse_float(num_s)
        opened = m.group("neg_paren") or m.group("neg_paren2")
        closed = m.group("close_paren") or m.group("close_paren2")
        neg = bool(opened and closed)
        sign = (m.group("sign") or "") + (m.group("sign2") or "")
        if any(c in sign for c in "-−–"):
            # a dash glued to a preceding word/number is a range or hyphen, not a minus
            s_idx = m.start("sign") if m.group("sign") else m.start("sign2")
            prev = text[s_idx - 1] if s_idx > 0 else " "
            if not prev.isalnum():
                neg = True
        if neg:
            mantissa = -mantissa
        decimals = len(num_s.split(".")[1]) if "." in num_s else 0

        scale, explicit, unit, kind = 1.0, False, "", "count"
        if m.group("cur"):
            kind, unit = "currency", m.group("cur")
        if m.group("pct"):
            kind, unit = "percent", "%"
            value = mantissa
        elif m.group("bps"):
            kind, unit = "percent", "bps"
            value = mantissa / 100.0
        else:
            sc = m.group("scale")
            if sc:
                key = sc.lower()
                # single-letter scales are only trusted directly after a digit or
                # with a currency marker ("$5M", "5bn"); avoid "5 m" = metres
                if len(key) == 1 and not (m.group("cur") or text[m.start("scale") - 1].isdigit()):
                    end = m.end("num")
                else:
                    scale, explicit = SCALE_WORDS[key], True
            value = mantissa * scale
        if m.group("neg_paren") and not closed:
            start_raw = m.start("num")
        else:
            start_raw = m.start()
        raw = text[start_raw:end].strip()
        out.append(
            Quantity(
                value=value, kind=kind, raw=raw, start=start_raw, end=end,
                mantissa=mantissa, scale=scale, explicit_scale=explicit,
                unit=unit, decimals=decimals,
            )
        )
    return out


def extract_period(text: str) -> Period:
    p = Period()
    for m in YEAR_RE.finditer(text):
        p.years.add(int(m.group(1)))
    for m in FY_SHORT_RE.finditer(text):
        p.years.add(2000 + int(m.group(1)))
    for m in FY_SLASH_RE.finditer(text):  # fiscal "2018/19" covers both calendar years
        p.years.add(int(m.group(1)[:2] + m.group(2)))
    for m in re.finditer(r"\bfy\s?(\d{2})\b", text, re.IGNORECASE):
        p.years.add(2000 + int(m.group(1)))
    for m in QUARTER_RE.finditer(text):
        if m.group(1):
            p.quarters.add(m.group(1).upper())
        elif m.group(2):
            p.quarters.add(f"Q{m.group(2)}")
        else:
            p.quarters.add(_QWORD[m.group(3).lower()])
    low = text.lower()
    if re.search(r"year[- ]over[- ]year|\byoy\b|y/y|compared (?:to|with) (?:the )?(?:prior|previous|last) year|from (?:the )?(?:prior|previous) year", low):
        p.comparison.add("yoy")
    if re.search(r"quarter[- ]over[- ]quarter|\bqoq\b|q/q|sequential(?:ly)?|(?:prior|previous|last) quarter", low):
        p.comparison.add("qoq")
    return p


def format_number(value: float, decimals: int = 0) -> str:
    if decimals <= 0:
        return f"{round(value):,}"
    return f"{value:,.{decimals}f}"
