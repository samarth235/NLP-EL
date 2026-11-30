import pytest

from src.symbolic.numbers import extract_period, extract_quantities


def one(text, **kw):
    qs = extract_quantities(text, **kw)
    assert len(qs) == 1, f"{text!r} -> {qs}"
    return qs[0]


@pytest.mark.parametrize(
    "text,value,kind",
    [
        ("Revenue was $1,234.5 million.", 1_234.5e6, "currency"),
        ("Net income of $5.2B in the year", 5.2e9, "currency"),
        ("a loss of (1,200)", -1200, "count"),
        ("a loss of $(3.4) million", -3.4e6, "currency"),
        ("margin was 12.5%", 12.5, "percent"),
        ("margin was 12.5 percent", 12.5, "percent"),
        ("margin expanded 50 bps", 0.5, "percent"),
        ("margin expanded 50 basis points", 0.5, "percent"),
        ("costs of 3.2 billion", 3.2e9, "count"),
        ("headcount 12,000", 12000, "count"),
        ("sales of €450 thousand", 450e3, "currency"),
        ("revenue USD 7.5bn", 7.5e9, "currency"),
        ("revenue $750K", 750e3, "currency"),
        ("down -4.2%", -4.2, "percent"),
        ("cash of $ 1,000", 1000, "currency"),
    ],
)
def test_extract_value(text, value, kind):
    q = one(text)
    assert q.value == pytest.approx(value)
    assert q.kind == kind


def test_years_excluded_by_default():
    assert extract_quantities("In 2019 revenue was $5 million") [0].value == 5e6
    assert len(extract_quantities("In 2019 revenue was $5 million")) == 1


def test_years_included_on_request():
    qs = extract_quantities("In 2019 revenue was $5 million", include_years=True)
    assert [q.kind for q in qs] == ["year", "currency"]


def test_ignore_form_names_and_quarter_tokens():
    assert extract_quantities("as reported in the 10-K for Q3") == []


def test_range_dash_is_not_minus():
    qs = extract_quantities("growth of 5-10%")
    assert [q.value for q in qs] == [5, 10]


def test_decimals_and_tolerance():
    q = one("EPS of $1.23")
    assert q.decimals == 2
    assert q.tolerance() == pytest.approx(1.23 * 0.005)


def test_single_letter_scale_needs_attachment():
    q = one("ran 5 m in the race")
    assert q.value == 5 and not q.explicit_scale


def test_period_years_quarters():
    p = extract_period("In Q3 FY2022 and fiscal 2021, third quarter results")
    assert p.years == {2021, 2022}
    assert p.quarters == {"Q3"}


def test_period_fy_short_and_comparison():
    p = extract_period("FY'23 revenue rose 5% year-over-year")
    assert 2023 in p.years
    assert p.comparison == {"yoy"}


def test_period_qoq():
    assert extract_period("up 3% sequentially").comparison == {"qoq"}
    assert extract_period("2Q results").quarters == {"Q2"}
