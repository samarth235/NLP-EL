"""Hand-written cases for the symbolic engine (plan section 6: 50+ cases)."""
import pytest

from src.symbolic.engine import CONSISTENT, INCONSISTENT, NA, SymbolicEngine

E = SymbolicEngine(unmatched_policy="inconsistent")

EV_REV = "Total revenue was $120.5 million in 2022 compared to $100.0 million in 2021."
EV_TABLE = "revenue ; 2022 : 120.5 ; 2021 : 100.0 ;"
EV_MARGIN = "Operating margin improved to 15.0% in 2022 from 14.5% in 2021, an increase of 50 basis points."

CASES = [
    # --- direct number matches -------------------------------------------------
    ("Revenue was $120.5 million in 2022.", EV_REV, CONSISTENT),
    ("Revenue was $120.5M in 2022.", EV_REV, CONSISTENT),
    ("Revenue was $121 million in 2022.", EV_REV, CONSISTENT),  # rounding
    ("Revenue was $0.1205 billion in 2022.", EV_REV, CONSISTENT),
    ("Revenue was $120.5 million in 2022.", EV_TABLE, CONSISTENT),  # implied table scale
    ("Revenue in 2021 was $100 million.", EV_REV, CONSISTENT),
    # --- magnitude / scale / unit distortions -----------------------------------
    ("Revenue was $1,205 million in 2022.", EV_REV, INCONSISTENT),  # x10
    ("Revenue was $12.05 million in 2022.", EV_REV, INCONSISTENT),  # /10
    ("Revenue was $120.5 billion in 2022.", EV_REV, INCONSISTENT),  # scale swap
    ("Revenue was $125.5 million in 2022.", EV_REV, INCONSISTENT),  # off by small amount
    ("Revenue was $130 million in 2022.", EV_REV, INCONSISTENT),
    ("Operating margin was 15.0% in 2022.", EV_MARGIN, CONSISTENT),
    ("Operating margin was 150% in 2022.", EV_MARGIN, INCONSISTENT),
    ("Margin rose 50 bps in 2022.", EV_MARGIN, CONSISTENT),
    ("Margin rose 0.5% in 2022.", EV_MARGIN, CONSISTENT),  # bps <-> pp consistency
    ("Margin rose 50% in 2022.", EV_MARGIN, INCONSISTENT),  # bps -> % unit swap
    ("Margin rose 5 bps in 2022.", EV_MARGIN, INCONSISTENT),
    # --- derived numbers ----------------------------------------------------------
    ("Revenue increased 20.5% from 2021 to 2022.", EV_REV, CONSISTENT),
    ("Revenue grew by $20.5 million from 2021 to 2022.", EV_REV, CONSISTENT),
    ("Revenue increased 25% from 2021 to 2022.", EV_REV, INCONSISTENT),
    ("Revenue increased 20.5% from 2021 to 2022.", EV_TABLE, CONSISTENT),
    ("Combined revenue for 2021 and 2022 was $220.5 million.", EV_REV, CONSISTENT),
    ("The ratio of 2022 to 2021 revenue was 1.205.", EV_REV, CONSISTENT),
    ("Margin expanded 0.5 percentage points in 2022.", EV_MARGIN, CONSISTENT),
    # --- direction ------------------------------------------------------------------
    ("Revenue decreased 20.5% from 2021 to 2022.", EV_REV, INCONSISTENT),
    ("Revenue declined from 2021 to 2022.", EV_REV, INCONSISTENT),
    ("Revenue rose from 2021 to 2022.", EV_REV, CONSISTENT),
    ("Revenue did not increase from 2021 to 2022.", EV_REV, INCONSISTENT),
    ("Revenue increased from 2021 to 2022.", EV_TABLE, CONSISTENT),
    ("Revenue decreased from 2021 to 2022.", EV_TABLE, INCONSISTENT),
    ("Operating margin declined to 15.0% in 2022.", EV_MARGIN, INCONSISTENT),
    ("Operating margin improved to 15.0% in 2022.", EV_MARGIN, CONSISTENT),
    ("Sales fell 3% year-over-year.", "Sales decreased 3% year-over-year.", CONSISTENT),
    ("Sales rose 3% year-over-year.", "Sales decreased 3% year-over-year.", INCONSISTENT),
    ("Profit increased by -5%.", "Profit fell 5% compared to the prior year.", INCONSISTENT),
    # --- period ----------------------------------------------------------------------
    ("Revenue was $120.5 million in 2023.", EV_REV, INCONSISTENT),
    ("Revenue was $100.0 million in 2022.", EV_REV, INCONSISTENT),  # value from wrong year
    ("Revenue was 120.5 in 2021.", EV_TABLE, INCONSISTENT),
    ("Revenue was 100.0 in 2021.", EV_TABLE, CONSISTENT),
    ("Revenue was $120.5 million in fiscal 2022.", EV_REV, CONSISTENT),
    ("Q3 revenue was $40 million.", "Revenue for Q3 2022 was $40 million.", CONSISTENT),
    ("Q2 revenue was $40 million.", "Revenue for Q3 2022 was $40 million.", INCONSISTENT),
    ("Third quarter revenue was $40 million.", "Revenue for Q3 2022 was $40 million.", CONSISTENT),
    ("Sales rose 3% quarter-over-quarter.", "Sales increased 3% year-over-year.", INCONSISTENT),
    ("Sales rose 3% year-over-year.", "Sales increased 3% y/y.", CONSISTENT),
    ("Sales rose 3% sequentially.", "Sales increased 3% quarter-over-quarter.", CONSISTENT),
    # --- not applicable ---------------------------------------------------------------
    ("The company is headquartered in Delaware.", EV_REV, NA),
    ("Management expects strong demand.", "Demand was strong.", NA),
    ("Revenue was $5 million.", "The CEO resigned.", NA),
    # --- negatives / parentheses ---------------------------------------------------------
    ("Net loss was $3.4 million.", "net income ( loss ) : $ ( 3.4 ) million", CONSISTENT),
    ("Net loss was $34 million.", "net income ( loss ) : $ ( 3.4 ) million", INCONSISTENT),
    ("Cash flow was -1,200.", "operating cash flow ; 2022 : (1,200) ;", CONSISTENT),
    # --- misc formatting ----------------------------------------------------------------
    ("Headcount reached 12,000 employees in 2022.", "In 2022 we had approximately 12,000 employees.", CONSISTENT),
    ("Headcount reached 1,200 employees in 2022.", "In 2022 we had approximately 12,000 employees.", INCONSISTENT),
    ("EPS was $1.23 in 2022.", "Diluted EPS for 2022 was $1.23.", CONSISTENT),
    ("EPS was $1.32 in 2022.", "Diluted EPS for 2022 was $1.23.", INCONSISTENT),
    ("Debt totaled $2.5bn.", "Total debt of $2,500 million.", CONSISTENT),
    ("Debt totaled $2.5 trillion.", "Total debt of $2.5 billion.", INCONSISTENT),
]


@pytest.mark.parametrize("claim,evidence,expected", CASES)
def test_case(claim, evidence, expected):
    r = E.verify(claim, evidence)
    assert r.verdict == expected, f"{claim!r} -> {r.verdict}: {r.reasons} / {[c.__dict__ for c in r.checks]}"


def test_case_count():
    assert len(CASES) >= 50


def test_strong_flag_for_scale_swap():
    r = E.verify("Revenue was $120.5 billion in 2022.", EV_REV)
    assert r.strong


def test_abstain_policy():
    e = SymbolicEngine(unmatched_policy="not_applicable")
    r = e.verify("Revenue was $77 million.", "Revenue was $120.5 million.")
    assert r.verdict == NA


def test_fiscal_slash_years_and_prices_not_years():
    from src.symbolic.numbers import extract_period
    assert {2018, 2019} <= extract_period("Cash flow: 2017/18 = 905; 2018/19 = 953").years
    assert extract_period("closing price of $ 1928.88").years == set()


def test_decrease_magnitude_with_order():
    ev = "Cash: 2019 = $ 1,352,741; 2018 = $ 1,403,562."
    assert E.verify("The percentage decrease in cash from 2018 to 2019 is 3.62%.", ev).verdict == CONSISTENT
    assert E.verify("The percentage change in cash from 2018 to 2019 is -3.62%.", ev).verdict == CONSISTENT
    assert E.verify("The percentage change in cash from 2019 to 2018 is -3.62%.", ev).verdict == INCONSISTENT


def test_direction_localised_to_number_clause():
    ev = "Revenue from the Consumer segment decreased 2.4% year-over-year, while the Enterprise segment grew 14.6%."
    assert E.verify("Consumer revenue increased 2.4% year-over-year.", ev).verdict == INCONSISTENT
    assert E.verify("Enterprise revenue grew 14.6%.", ev).verdict == CONSISTENT


def test_unitless_number_needs_exact_percent_match():
    assert E.verify("The company opened 40 new stores.", "Gross margin was 39.8%.").verdict == INCONSISTENT
