"""Fuse symbolic and NLI verdicts.

Modes
-----
strict  (plan rule)  symbolic ``inconsistent`` always overrides NLI.
strong               only *strong* symbolic findings override.
gated   (default)    * an *anchored* finding (tied to a specific evidence number: scale /
                       unit / x10 distortion, value from the wrong year, reversed change,
                       wrong direction in the clause holding the number) always overrides;
                     * any other inconsistency (number not found, year not mentioned)
                       overrides only if NLI does not say Neutral and NLI's P(Entailed) is
                       below ``tau`` (tuned on val by ``python -m eval.tune_fusion``).
                     Rationale: unanchored findings fire on claims the evidence simply does
                     not cover (Neutral) and on numbers produced by complex arithmetic the
                     engine cannot reproduce (Entailed).
"""
from __future__ import annotations

import config
from src.symbolic.engine import CONSISTENT, INCONSISTENT, SymbolicResult


def fuse(sym: SymbolicResult | None, nli_label: str, mode: str = "gated",
         p_entailed: float | None = None, tau: float | None = None) -> tuple[str, str]:
    """Return (final_label, rule_that_fired)."""
    if sym is None or sym.verdict != INCONSISTENT:
        return nli_label, "nli"
    if mode == "strict":
        return "Contradicted", "symbolic_override"
    if mode == "strong":
        return ("Contradicted", "symbolic_strong_override") if sym.strong else (nli_label, "nli")
    if sym.anchored:
        return "Contradicted", "symbolic_anchored_override"
    if nli_label == "Neutral":
        return "Neutral", "nli_neutral_gate"
    tau = config.FUSION_TAU if tau is None else tau
    if p_entailed is not None and p_entailed >= tau:
        return nli_label, "nli_confident"
    return "Contradicted", "symbolic_weak_override"


def symbolic_verified(sym: SymbolicResult | None) -> bool:
    """True when the engine positively verified the claim: every number check is consistent
    (found in, or derived from, the evidence) and the periods agree. Used to send an NLI
    "Contradicted" on such a claim to human review instead of flagging it outright."""
    if sym is None or sym.verdict != CONSISTENT:
        return False
    numbers = [c for c in sym.checks if c.check == "number"]
    periods = [c for c in sym.checks if c.check == "period"]
    return (bool(numbers) and all(c.verdict == CONSISTENT for c in numbers)
            and bool(periods) and all(c.verdict == CONSISTENT for c in periods))


def symbolic_only_label(sym: SymbolicResult) -> str:
    """Map a symbolic verdict to a 3-way label for the symbolic-only ablation."""
    return {"inconsistent": "Contradicted", "consistent": "Entailed"}.get(sym.verdict, "Neutral")
