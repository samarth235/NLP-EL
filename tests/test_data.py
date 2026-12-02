import random

from src.data.claims import finqa_answer, format_answer, linearize_table, question_to_claim, table_rows_with_labels
from src.data.perturb import (
    entity_substitution,
    magnitude_shift,
    negation_flip,
    period_swap,
    unit_scale_swap,
)
from src.symbolic.engine import INCONSISTENT, SymbolicEngine

RNG = random.Random(0)


def test_question_to_claim_templates():
    assert question_to_claim("what was the total revenue in 2018?", "$5 million") == "The total revenue in 2018 was $5 million."
    assert question_to_claim("How much is the 2019 rate of inflation?", "2.9%") == "The 2019 rate of inflation is 2.9%."
    assert question_to_claim("by how much did revenue increase from 2018 to 2019?", "12%") == "Revenue increased by 12% from 2018 to 2019."
    assert question_to_claim("what percentage of total debt is due in 2020?", "10%") == "The percentage of total debt is due in 2020 is 10%."
    assert question_to_claim("why did revenue increase?", "x") is None


def test_finqa_answer_prefers_exe_when_inconsistent():
    assert finqa_answer({"question": "what is the interest expense", "answer": "380", "exe_ans": 3.8}) == "3.8"
    assert finqa_answer({"question": "what percentage ...", "answer": "53%", "exe_ans": 0.53232}) == "53%"
    assert finqa_answer({"question": "what percent change", "answer": "", "exe_ans": 0.1234}) == "12.34%"
    assert finqa_answer({"question": "did it exceed", "answer": "", "exe_ans": "yes"}) is None


def test_format_answer():
    assert format_answer(2.9, "percent") == "2.9%"
    assert format_answer(1234.0, "million") == "1,234 million"
    assert format_answer(["a", "b", "c"]) == "a, b and c"


def test_linearize_table():
    rows = linearize_table([["", "2022", "2021"], ["Revenue", "120.5", "100.0"], ["", "", ""]])
    assert rows == ["Revenue: 2022 = 120.5; 2021 = 100.0."]


def test_perturbations_produce_symbolic_inconsistency():
    ev = "Revenue was $120.5 million in 2022 and $100.0 million in 2021."
    claim = "Revenue was $120.5 million in 2022."
    eng = SymbolicEngine()
    for fn in (magnitude_shift, unit_scale_swap, period_swap):
        new, _, _ = fn(claim, {"evidence": ev}, RNG)
        assert new != claim
        assert eng.verify(new, ev).verdict == INCONSISTENT, (fn.__name__, new)


def test_negation_flip():
    assert negation_flip("Revenue increased by 5%.", {}, RNG)[0] == "Revenue decreased by 5%."
    assert negation_flip("The CEO is Jane.", {}, RNG)[0] == "The CEO is not Jane."


def test_entity_substitution_adds_row_to_evidence():
    rows = [("Revenue", "Revenue: 2022 = 120.5."), ("Operating income", "Operating income: 2022 = 30.1.")]
    out = entity_substitution("The revenue in 2022 was 120.5.", {"evidence": "Revenue: 2022 = 120.5.", "table_rows": rows}, RNG)
    assert out[0] == "The operating income in 2022 was 120.5."
    assert "Operating income" in out[1]


def test_linearize_table_merges_stacked_headers():
    # TAT-QA style: a spanning caption over a row of years and a unit row
    t = [["", "", "Years Ended September 30,", ""], ["", "2019", "2018", "2017"], ["", "", "(in millions)", ""],
         ["Fixed Price", "$ 1,452.4", "$ 1,146.2", "$ 1,036.9"]]
    assert linearize_table(t) == [
        "Fixed Price: Years Ended September 30, 2019 (in millions) = $ 1,452.4; "
        "Years Ended September 30, 2018 (in millions) = $ 1,146.2; "
        "Years Ended September 30, 2017 (in millions) = $ 1,036.9."
    ]


def test_linearize_table_group_headers_and_dates():
    t = [["", "Domestic", "", "International", ""], ["", "September 30,", "", "September 30,", ""],
         ["", "2019", "2018", "2019", "2018"], ["Discount rate", "4.00%", "3.75%", "1.90%", "2.80%"]]
    (row,) = linearize_table(t)
    assert row.startswith("Discount rate: Domestic September 30, 2019 = 4.00%; Domestic September 30, 2018 = 3.75%;")
    assert "International September 30, 2018 = 2.80%" in row


def test_linearize_table_keeps_single_header_and_labels_aligned():
    t = [["", "2022", "2021"], ["Revenue", "120.5", "100.0"], ["Section:", "", ""], ["Cost", "50", "40"]]
    assert table_rows_with_labels(t) == [("Revenue", "Revenue: 2022 = 120.5; 2021 = 100.0."),
                                         ("Cost", "Cost: 2022 = 50; 2021 = 40.")]
