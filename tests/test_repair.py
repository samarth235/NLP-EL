"""Repair module: proposals, re-verification gate, offsets and audit record."""
import pytest

from src.pipeline.pipeline import ClaimVerdict, Report
from src.repair.repairer import (
    NEEDS_REVIEW,
    REPAIRED,
    UNCHANGED,
    Edit,
    Proposer,
    Repairer,
    apply_edits,
    format_like,
)
from src.symbolic.engine import SymbolicEngine
from src.symbolic.numbers import extract_quantities

E = SymbolicEngine()
EV = ("Total revenue was $120.5 million in 2022 compared to $100.0 million in 2021. "
      "Operating margin rose to 14.2% in 2022.")


def sym_verifier(claims, evidences):
    """Stand-in for the NLI pipeline: Entailed iff the symbolic engine is consistent."""
    return [{"final_verdict": "Entailed" if E.verify(c, e).verdict == "consistent" else "Contradicted"}
            for c, e in zip(claims, evidences)]


R = Repairer(sym_verifier)


def fix(claim, ev=EV):
    status, cand, reason, _ = R.repair_claim(claim, ev, E.verify(claim, ev))
    return status, (cand.text if cand else None), reason


@pytest.mark.parametrize("claim,expected", [
    ("Revenue was $120.5 billion in 2022.", "Revenue was $120.5 million in 2022."),          # scale swap
    ("Revenue was $100.0 million in 2022.", "Revenue was $100.0 million in 2021."),          # wrong year: fix the year
    ("Revenue was $131.0 million in 2022.", "Revenue was $120.5 million in 2022."),          # small shift
    ("Revenue was $12.05 million in 2022.", "Revenue was $120.5 million in 2022."),          # x10
    ("Operating margin fell to 14.2% in 2022.", "Operating margin rose to 14.2% in 2022."),  # direction
    ("Operating margin was 142 bps in 2022.", "Operating margin was 14.2% in 2022."),        # unit
    ("Revenue grew from 2021 to 2022 by $25.5 million.", "Revenue grew from 2021 to 2022 by $20.5 million."),
])
def test_rule_repairs(claim, expected):
    status, text, _ = fix(claim)
    assert status == REPAIRED and text == expected


def test_derived_percentage_repair():
    ev = ("( in millions ) the average total short-duration advances of 2013 is $ 3749 ; the average total "
          "short-duration advances of 2012 is $ 3365 ; the average total short-duration advances of 2011 is $ 3579 ;")
    claim = "The growth rate of the average total short-duration advances from 2011 to 2012 is -6.6%."
    status, text, _ = fix(claim, ev)
    assert status == REPAIRED and text.endswith("is -6.0%.")


def test_ambiguous_or_unsupported_abstains():
    ev = "Segment A revenue was $50 million and segment B revenue was $52 million in 2022."
    status, text, reason = fix("Revenue was $55 million in 2022.", ev)
    assert status == NEEDS_REVIEW and text is None and "ambiguous" in reason
    status, text, _ = fix("Revenue was $55 million in 2022.", "The company hired a new CFO.")
    assert status == NEEDS_REVIEW and text is None


def test_rejects_candidate_that_fails_reverification():
    always_no = Repairer(lambda c, e: [{"final_verdict": "Neutral"} for _ in c])
    status, cand, reason, ver = always_no.repair_claim("Revenue was $120.5 billion in 2022.", EV)
    assert status == NEEDS_REVIEW and cand is None and "failed re-verification" in reason
    assert ver["final_verdict"] == "Neutral"


def _report(response, spans, verdicts, evidence=EV, claims=None):
    claims = claims or [response[s:e] for s, e in spans]
    return Report(claims=[
        ClaimVerdict(claim=c, start=s, end=e, evidence=[evidence], evidence_scores=[0.9],
                     symbolic_verdict="", symbolic_reasons=[], nli_verdict=v, nli_probs={},
                     final_verdict=v, rule="test")
        for c, (s, e), v in zip(claims, spans, verdicts)])


def test_response_level_edits_only_touch_contradicted_spans():
    resp = "Revenue was $120.5 billion in 2022. Margin rose to 14.2% in 2022. The CEO is Jane Doe."
    a = (0, 35)
    b = (36, resp.index(" The CEO"))
    c = (resp.index("The CEO"), len(resp))
    rep = R.repair(resp, _report(resp, [a, b, c], ["Contradicted", "Entailed", "Neutral"]))
    assert rep.repaired == "Revenue was $120.5 million in 2022. Margin rose to 14.2% in 2022. The CEO is Jane Doe."
    assert [x.status for x in rep.claims] == [REPAIRED, UNCHANGED, NEEDS_REVIEW]
    assert rep.original == resp  # original preserved
    e = rep.claims[0].edits[0]
    assert resp[e["start"]:e["end"]] == "$120.5 billion" and e["after"] == "$120.5 million"
    assert "-Revenue was $120.5 billion" in rep.diff()
    assert rep.metadata["repair_version"]


def test_multiple_repairs_and_unicode_offsets():
    resp = "Résumé — revenue was $131.0 million in 2022; margin fell to 14.2% in 2022."
    s1 = resp.index("revenue")
    e1 = resp.index(";")
    s2 = resp.index("margin")
    rep = R.repair(resp, _report(resp, [(s1, e1), (s2, len(resp) - 1)], ["Contradicted", "Contradicted"]))
    assert rep.repaired == "Résumé — revenue was $120.5 million in 2022; margin rose to 14.2% in 2022."


def test_resolved_claim_text_maps_back_to_original_span():
    resp = "Acme reported revenue of $120.5 million in 2022. It was $100.0 million in 2022."
    s = resp.index("It was")
    rep = R.repair(resp, _report(resp, [(s, len(resp) - 1)], ["Contradicted"],
                                 claims=["Acme revenue was $100.0 million in 2022"]))
    assert rep.repaired == "Acme reported revenue of $120.5 million in 2022. It was $100.0 million in 2021."


def test_ambiguous_span_mapping_needs_review():
    resp = "It was $5 million, then $5 million in 2022."
    rep = R.repair(resp, _report(resp, [(0, len(resp) - 1)], ["Contradicted"],
                                 evidence="Revenue was $6 million in 2022.",
                                 claims=["Revenue was $5 million in 2022"]))
    # "$5 million" occurs twice in the original span: refuse to guess
    assert rep.repaired == resp


def test_generator_failure_and_unsupported_rewrite_are_rejected():
    def boom(*a):
        raise RuntimeError("model down")

    g = Repairer(sym_verifier, generator=boom)
    status, cand, reason, _ = g.repair_claim("The CEO is Jane.", EV)
    assert status == NEEDS_REVIEW and "generator failed" in reason
    g2 = Repairer(sym_verifier, generator=lambda c, e, r: "Revenue was $999.9 million in 2022.")
    status, cand, reason, _ = g2.repair_claim("Revenue is unknown in 2022.", EV)
    assert status == NEEDS_REVIEW


def test_generator_rewrite_accepted_when_verified():
    g = Repairer(sym_verifier, generator=lambda c, e, r: "Total revenue was $120.5 million in 2022.")
    status, cand, _, _ = g.repair_claim("Total revenue was about $119 million in 2022 or so.",
                                        "Total revenue was $120.5 million in 2022. Costs were $80 million and $81 million.")
    # rule proposals may succeed first; either way the result must be supported
    assert status == REPAIRED and "$120.5 million" in cand.text


def test_apply_edits_rejects_overlap_and_mismatch():
    with pytest.raises(ValueError):
        apply_edits("abcdef", [Edit(0, 3, "abc", "x", ""), Edit(2, 4, "cd", "y", "")])
    with pytest.raises(ValueError):
        apply_edits("abcdef", [Edit(0, 3, "zzz", "x", "")])
    assert apply_edits("abcdef", [Edit(0, 1, "a", "AA", ""), Edit(4, 6, "ef", "", "")]) == "AAbcd"


def test_format_like_keeps_claim_style():
    (c,) = extract_quantities("revenue of $1.2bn")
    assert format_like(c, 1.5e9, decimals=1, scale=1e9, claim="revenue of $1.2bn") == "$1.5bn"
    (p,) = extract_quantities("fell by 3 percent")
    assert format_like(p, -4.0, decimals=0, scale=0, claim="fell by 3 percent") == "4 percent"


def test_negation_and_scale_rendering():
    ev = "(in millions) Revenue: 2019 = 7,904; 2018 = 7,100."
    assert fix("Revenue in 2019 was not 7,904 million.", ev)[1] == "Revenue in 2019 was 7,904 million."
    assert fix("Revenue in 2019 was 7,904 billion.", ev)[1] == "Revenue in 2019 was 7,904 million."
    assert fix("Revenue in 2019 was 8,600.", ev)[1] == "Revenue in 2019 was 7,904."


def test_dates_and_durations_are_not_edited():
    status, text, _ = fix("The change from 12/3.1/2011 to 12/31/2012 is 11.2%.", "Rates 12/31/2011: 4.5%; 12/31/2012: 5.0%.")
    assert text is None or "12/31/2011" in text or "12/3.1/2011" in text


def test_direction_edit_needs_single_direction_word():
    assert Proposer.direction_edit("Revenue rose while costs fell.") is None
    assert Proposer.direction_edit("Revenue Increased.").after == "Decreased"
