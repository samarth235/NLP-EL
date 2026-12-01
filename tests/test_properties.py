"""Property-based and fuzz tests for number extraction, the symbolic engine and repair."""
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from src.repair.repairer import Edit, apply_edits
from src.symbolic.engine import SymbolicEngine
from src.symbolic.numbers import extract_period, extract_quantities

E = SymbolicEngine()
SET = settings(max_examples=150, deadline=None, suppress_health_check=[HealthCheck.too_slow])


@SET
@given(st.integers(min_value=13, max_value=10**9), st.sampled_from(["", "$", "€", "£"]),
       st.sampled_from(["", " million", " billion", " thousand"]))
def test_formatted_integer_roundtrips(n, cur, scale):
    text = f"Revenue was {cur}{n:,}{scale} last year."
    qs = extract_quantities(text)
    assert len(qs) == 1
    mult = {"": 1, " million": 1e6, " billion": 1e9, " thousand": 1e3}[scale]
    assert abs(qs[0].value - n * mult) <= 1e-6 * max(1, n * mult)


@SET
@given(st.floats(min_value=0.01, max_value=999.99, allow_nan=False).map(lambda x: round(x, 2)))
def test_percent_and_bps_agree(x):
    (p,) = extract_quantities(f"margin of {x:.2f}%")
    (b,) = extract_quantities(f"margin of {x * 100:.0f} bps")
    assert abs(p.value - b.value) <= 0.01


@SET
@given(st.integers(min_value=1, max_value=10**7))
def test_parenthesised_numbers_are_negative(n):
    (q,) = extract_quantities(f"Net loss was ({n:,}) in the period.")
    assert q.value == -n


@SET
@given(st.integers(min_value=1990, max_value=2035))
def test_years_are_periods_not_amounts(y):
    assert extract_quantities(f"Revenue grew in {y}.") == []
    assert y in extract_period(f"Revenue grew in {y}.").years


@SET
@given(st.floats(min_value=1, max_value=10**6, allow_nan=False).map(lambda x: round(x, 1)))
def test_claim_equal_to_evidence_is_never_number_inconsistent(v):
    ev = f"Total revenue was ${v:,.1f} million in 2022."
    r = E.verify(f"Revenue was ${v:,.1f} million in 2022.", ev)
    assert r.verdict != "inconsistent"


@SET
@given(st.floats(min_value=1, max_value=10**6, allow_nan=False).map(lambda x: round(x, 1)))
def test_scale_swap_is_always_caught(v):
    ev = f"Total revenue was ${v:,.1f} million in 2022."
    r = E.verify(f"Revenue was ${v:,.1f} billion in 2022.", ev)
    assert r.verdict == "inconsistent" and r.anchored


@SET
@given(st.text(max_size=400))
def test_engine_and_extractor_never_crash_on_arbitrary_text(s):
    extract_quantities(s)
    extract_period(s)
    E.verify(s, s[::-1])


@SET
@given(st.text(alphabet=st.characters(blacklist_categories=("Cs",)), max_size=200),
       st.text(max_size=20))
def test_apply_edits_touches_only_the_span(text, replacement):
    if len(text) < 2:
        return
    s, e = len(text) // 3, len(text) // 3 + 1
    out = apply_edits(text, [Edit(s, e, text[s:e], replacement, "")])
    assert out == text[:s] + replacement + text[e:]


def test_pathological_inputs():
    for s in ["9" * 5000, "(" * 1000 + "5" + ")" * 1000, "$$$$1,,,,2...3%%%", "1e309 million", "−5 % ٣٤٥ 12/31/2019"]:
        extract_quantities(s)
        E.verify(s, s)
