from src.decompose.decomposer import Decomposer

D = Decomposer(coref="rule")


def texts(s):
    return [c.text for c in D.decompose(s)]


def test_sentence_split():
    out = texts("Revenue was $5.2 million in 2022. Net income was $1.1 million.")
    assert out == ["Revenue was $5.2 million in 2022.", "Net income was $1.1 million."]


def test_numbers_with_commas_and_decimals_not_split():
    out = texts("Revenue reached $1,234.56 million, up 12.5% from 2021.")
    assert len(out) == 1 and "$1,234.56 million" in out[0]


def test_coordinated_clauses_split():
    out = texts("Revenue rose 5% and operating margin fell 2%.")
    assert len(out) == 2
    assert out[0].startswith("Revenue rose 5%")
    assert out[1].lower().startswith("operating margin fell 2%")


def test_shared_subject_copied():
    out = texts("Revenue rose 5% in 2022 and reached $10 million.")
    assert len(out) == 2
    assert out[1].startswith("Revenue reached $10 million")


def test_contrastive_clause_split():
    out = texts("Sales grew 3%, while costs declined 1%.")
    assert len(out) == 2


def test_noun_list_not_split():
    out = texts("Revenue and EPS increased in 2022.")
    assert len(out) == 1


def test_pronoun_resolution():
    out = texts("Apple reported revenue of $90 billion. It grew 5% year-over-year.")
    assert out[1].startswith("Apple grew 5%")


def test_possessive_resolution():
    out = texts("Microsoft reported strong results. Its margin expanded to 42%.")
    assert out[1].startswith("Microsoft's margin")


def test_spans_point_into_original():
    s = "Revenue rose 5% and operating margin fell 2%."
    for c in D.decompose(s):
        assert 0 <= c.start < c.end <= len(s)


def test_no_coref_mode():
    d = Decomposer(coref="none")
    assert d.decompose("Apple grew. It rose 5%.")[1].text.startswith("It")
