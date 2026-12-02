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


def test_neutral_flag_threshold():
    from src.pipeline.pipeline import ClaimVerdict, Report

    def cv(final, p_e, status=""):
        return ClaimVerdict(claim="x", start=0, end=1, evidence=[], evidence_scores=[], symbolic_verdict="",
                            symbolic_reasons=[], nli_verdict=final, nli_probs={"Entailed": p_e},
                            final_verdict=final, rule="nli", status=status)

    claims = [cv("Neutral", 0.3, "unsupported"), cv("Neutral", 0.01, "unsupported"),
              cv("Contradicted", 0.9, "contradicted"), cv("Entailed", 0.9, "supported"),
              cv("Entailed", 0.9, "uncertain")]
    assert len(Report(claims=claims).flagged) == 4  # default 1.0: every Neutral flagged
    tuned = Report(claims=claims, neutral_flag_below=0.1).flagged
    assert [c.final_verdict for c in tuned] == ["Neutral", "Contradicted", "Entailed"]
