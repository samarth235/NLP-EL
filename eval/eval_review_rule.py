"""How often does the "NLI says Contradicted but every number checks out" review rule fire,
and on which gold labels? Runs the default guardrail on gold claim/evidence pairs.

The rule changes only a claim's status (to "uncertain", human review); the final 3-way
verdict and therefore macro-F1 are unchanged. What matters is the trade:
* gold Entailed pairs it catches   = false alarms turned into reviews (good)
* gold Contradicted pairs it catches = real errors downgraded from "contradicted" to
  "needs review" (still flagged for a person, but no longer called false outright)

Usage: python -m eval.eval_review_rule [--split test] [--limit N]
"""
from __future__ import annotations

import argparse
from collections import Counter

import config
from src.common.io import read_jsonl, write_json
from src.pipeline.pipeline import Guardrail


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--batch", type=int, default=64)
    args = ap.parse_args()
    rows = read_jsonl(config.PROCESSED_DIR / f"{args.split}.jsonl")
    if args.limit:
        rows = rows[: args.limit]
    g = Guardrail(review_verified_contradiction=True)  # measure the rule even though it is off by default
    out = []
    for i in range(0, len(rows), args.batch):
        b = rows[i: i + args.batch]
        out += g.verify_pairs([r["claim"] for r in b], [r["evidence"] for r in b])
    fired = [(r, o) for r, o in zip(rows, out) if o["rule"] == "nli_vs_symbolic_review"]
    gold_contra = [o for r, o in zip(rows, out) if r["label"] == "Contradicted"]
    gold_ent = [o for r, o in zip(rows, out) if r["label"] == "Entailed"]
    # before the rule, every fired pair was status "contradicted"
    before_fa = sum(1 for o in gold_ent if o["status"] == "contradicted" or o["rule"] == "nli_vs_symbolic_review")
    after_fa = sum(1 for o in gold_ent if o["status"] == "contradicted")
    before_caught = sum(1 for o in gold_contra if o["status"] == "contradicted" or o["rule"] == "nli_vs_symbolic_review")
    after_caught = sum(1 for o in gold_contra if o["status"] == "contradicted")
    res = {
        "split": args.split, "n": len(rows),
        "fired": len(fired),
        "fired_by_gold_label": dict(Counter(r["label"] for r, _ in fired)),
        "fired_by_perturbation": dict(Counter(r.get("perturbation_type", "none") for r, _ in fired)),
        "gold_entailed_marked_contradicted": {"before": before_fa, "after": after_fa, "of": len(gold_ent)},
        "gold_contradicted_marked_contradicted": {"before": before_caught, "after": after_caught, "of": len(gold_contra)},
        "gold_contradicted_still_flagged_after": sum(
            1 for o in gold_contra if o["status"] in ("contradicted", "uncertain", "unsupported", "no_evidence")),
        "examples": [{"claim": r["claim"], "gold": r["label"], "reasons": o["symbolic_reasons"]} for r, o in fired[:8]],
    }
    for k, v in res.items():
        if k != "examples":
            print(f"{k}: {v}")
    write_json(res, config.RESULTS_DIR / f"review_rule_{args.split}.json")


if __name__ == "__main__":
    main()
