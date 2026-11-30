from src.pipeline.fusion import fuse, symbolic_only_label
from src.symbolic.engine import SymbolicEngine

E = SymbolicEngine()
EV = "Total revenue was $120.5 million in 2022 compared to $100.0 million in 2021."


def test_strong_symbolic_overrides_any_nli():
    s = E.verify("Revenue was $120.5 billion in 2022.", EV)
    for nli in ("Entailed", "Neutral", "Contradicted"):
        assert fuse(s, nli)[0] == "Contradicted"


def test_weak_symbolic_respects_nli_neutral_gate():
    s = E.verify("Revenue was $77 million.", EV)
    assert s.verdict == "inconsistent" and not s.strong
    assert fuse(s, "Neutral")[0] == "Neutral"
    assert fuse(s, "Entailed")[0] == "Contradicted"
    assert fuse(s, "Neutral", mode="strict")[0] == "Contradicted"


def test_consistent_symbolic_defers_to_nli():
    s = E.verify("Revenue was $120.5 million in 2022.", EV)
    assert fuse(s, "Contradicted")[0] == "Contradicted"
    assert fuse(s, "Entailed")[0] == "Entailed"


def test_symbolic_only_mapping():
    assert symbolic_only_label(E.verify("Revenue was $120.5 million in 2022.", EV)) == "Entailed"
    assert symbolic_only_label(E.verify("The CEO is Jane.", EV)) == "Neutral"
