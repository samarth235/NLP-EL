"""Repair evaluation on the held-out test split.

Each test question has a true (Entailed) claim and a perturbed (Contradicted) claim
over the same evidence, so the perturbed claim has a known correction.

Metrics
-------
* flagged            share of perturbed claims the guardrail marks Contradicted
* attempted          share of flagged claims for which a repair was accepted
* correction_success accepted repairs whose numbers and direction equal the true claim's
* verified_but_wrong accepted repairs that pass re-verification but differ from the true claim
* abstained          flagged claims returned as needs_review
* harmful_edit_rate  true claims that were edited (false alarm + accepted repair) / all true claims
* unsupported_content_rate  accepted repairs with a number the evidence does not support
* similarity         character similarity between the original and repaired claim
* latency            added repair time per flagged claim

Usage: python -m eval.eval_repair [--split test] [--limit N] [--nli models/nli-onnx-int8 --backend onnx]
"""
from __future__ import annotations

import argparse
import difflib
import json
import re
import time
from collections import defaultdict

import numpy as np

import config
from eval.metrics import latency_stats
from src.common.io import read_jsonl, write_json
from src.pipeline.pipeline import Guardrail
from src.repair.repairer import REPAIRED, Repairer
from src.symbolic.engine import SymbolicEngine, _direction
from src.symbolic.numbers import extract_quantities


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower().rstrip("."))


def equivalent(a: str, b: str) -> bool:
    if _norm(a) == _norm(b):
        return True
    qa = sorted(round(q.value, 4) for q in extract_quantities(a))
    qb = sorted(round(q.value, 4) for q in extract_quantities(b))
    if not qa or len(qa) != len(qb):
        return False
    ok = all(abs(x - y) <= max(abs(y) * 0.005, 0.0051) for x, y in zip(qa, qb))
    return ok and _direction(a) == _direction(b) and (" not " in f" {a.lower()} ") == (" not " in f" {b.lower()} ")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--limit", type=int, default=None, help="number of question pairs")
    ap.add_argument("--nli", default=None)
    ap.add_argument("--backend", default=None)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    rows = read_jsonl(config.PROCESSED_DIR / f"{args.split}.jsonl")
    by_q = defaultdict(dict)
    for r in rows:
        by_q[r["qid"]][r["label"]] = r
    pairs = [(d["Entailed"], d["Contradicted"]) for d in by_q.values() if "Entailed" in d and "Contradicted" in d]
    pairs = pairs[: args.limit]

    g = Guardrail(nli_path=args.nli, nli_backend=args.backend, threads=args.threads, retrieval="bm25")
    rep = Repairer(g.verify_pairs)
    strict = SymbolicEngine(unmatched_policy="inconsistent")

    true_rows = [t for t, _ in pairs]
    bad_rows = [b for _, b in pairs]
    v_true = g.verify_pairs([r["claim"] for r in true_rows], [r["evidence"] for r in true_rows])
    v_bad = g.verify_pairs([r["claim"] for r in bad_rows], [r["evidence"] for r in bad_rows])

    stats = defaultdict(lambda: defaultdict(int))
    sims, lat, examples = [], [], []
    unsupported = 0
    for (t, b), vb in zip(pairs, v_bad):
        ty = b["perturbation_type"]
        s = stats[ty]
        s["n"] += 1
        if vb["final_verdict"] != "Contradicted":
            continue
        s["flagged"] += 1
        t0 = time.perf_counter()
        status, cand, reason, _ = rep.repair_claim(b["claim"], b["evidence"], strict.verify(b["claim"], b["evidence"]),
                                                   vb["symbolic_reasons"])
        lat.append((time.perf_counter() - t0) * 1000)
        if status != REPAIRED:
            s["abstained"] += 1
            continue
        s["attempted"] += 1
        if strict.verify(cand.text, b["evidence"]).verdict != "consistent":
            unsupported += 1
        sims.append(difflib.SequenceMatcher(a=b["claim"], b=cand.text).ratio())
        if equivalent(cand.text, t["claim"]):
            s["correct"] += 1
        else:
            s["verified_but_wrong"] += 1
            if len(examples) < 25:
                examples.append({"type": ty, "perturbed": b["claim"], "repaired": cand.text, "true": t["claim"]})

    harmful = 0
    for t, vt in zip(true_rows, v_true):
        if vt["final_verdict"] == "Contradicted":
            status, cand, _, _ = rep.repair_claim(t["claim"], t["evidence"], strict.verify(t["claim"], t["evidence"]))
            if status == REPAIRED and not equivalent(cand.text, t["claim"]):
                harmful += 1

    def summary(s):
        n, f, a = s["n"], s["flagged"], s["attempted"]
        return {"n": n, "flagged": f / n if n else 0.0, "attempted_of_flagged": a / f if f else 0.0,
                "correction_success_of_attempted": s["correct"] / a if a else 0.0,
                "correct_of_all": s["correct"] / n if n else 0.0,
                "verified_but_wrong_of_attempted": s["verified_but_wrong"] / a if a else 0.0,
                "abstained_of_flagged": s["abstained"] / f if f else 0.0}

    total = defaultdict(int)
    for s in stats.values():
        for k, v in s.items():
            total[k] += v
    out = {
        "split": args.split, "pairs": len(pairs), "nli": g.describe()["nli_path"],
        "overall": summary(total),
        "per_type": {k: summary(v) for k, v in sorted(stats.items())},
        "harmful_edit_rate": harmful / len(true_rows) if true_rows else 0.0,
        "false_alarms_on_true_claims": float(np.mean([v["final_verdict"] == "Contradicted" for v in v_true])),
        "unsupported_content_rate": unsupported / max(total["attempted"], 1),
        "similarity_mean": float(np.mean(sims)) if sims else None,
        "repair_latency_per_flagged_claim": latency_stats(lat),
        "examples_wrong": examples,
    }
    print(json.dumps({k: v for k, v in out.items() if k != "examples_wrong"}, indent=2))
    write_json(out, config.RESULTS_DIR / f"repair_{args.split}{('_' + args.tag) if args.tag else ''}.json")


if __name__ == "__main__":
    main()
