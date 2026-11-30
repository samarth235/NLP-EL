"""Evaluate the symbolic engine alone on the processed split.

Reports: recall on numeric perturbations (magnitude / unit_scale / period),
false-positive rate on Entailed claims, coverage (how often it is applicable),
and latency.

Usage: python -m eval.eval_symbolic [--split val] [--policy inconsistent|not_applicable]
"""
from __future__ import annotations

import argparse
import time
from collections import Counter, defaultdict

import config
from eval.metrics import latency_stats
from src.common.io import read_jsonl, write_json
from src.symbolic.engine import INCONSISTENT, NA, SymbolicEngine

NUMERIC_TYPES = {"magnitude", "unit_scale", "period"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val")
    ap.add_argument("--policy", default=config.UNMATCHED_POLICY)
    ap.add_argument("--show-errors", type=int, default=0)
    args = ap.parse_args()
    eng = SymbolicEngine(unmatched_policy=args.policy)
    rows = read_jsonl(config.PROCESSED_DIR / f"{args.split}.jsonl")

    by_type = defaultdict(Counter)
    lat, fps, misses = [], [], []
    for r in rows:
        t0 = time.perf_counter()
        res = eng.verify(r["claim"], r["evidence"])
        lat.append((time.perf_counter() - t0) * 1000)
        key = r["perturbation_type"] if r["label"] == "Contradicted" else r["label"]
        by_type[key][res.verdict] += 1
        by_type[key]["strong" if res.strong else "weak"] += 1
        if r["label"] == "Entailed" and res.verdict == INCONSISTENT:
            fps.append((r, res))
        if r["perturbation_type"] in NUMERIC_TYPES and res.verdict != INCONSISTENT:
            misses.append((r, res))

    report = {}
    for k, c in sorted(by_type.items()):
        n = sum(c[v] for v in ("consistent", "inconsistent", "not_applicable"))
        report[k] = {
            "n": n,
            "flagged_inconsistent": c[INCONSISTENT] / n,
            "flagged_strong": c["strong"] / n,
            "not_applicable": c[NA] / n,
        }
    num_n = sum(report[t]["n"] for t in NUMERIC_TYPES if t in report)
    num_hit = sum(report[t]["flagged_inconsistent"] * report[t]["n"] for t in NUMERIC_TYPES if t in report)
    summary = {
        "policy": args.policy,
        "numeric_perturbation_recall": num_hit / max(num_n, 1),
        "entailed_false_positive_rate": report.get("Entailed", {}).get("flagged_inconsistent"),
        "entailed_strong_fp_rate": report.get("Entailed", {}).get("flagged_strong"),
        "by_type": report,
        "latency": latency_stats(lat),
    }
    import json
    print(json.dumps(summary, indent=2))
    write_json(summary, config.RESULTS_DIR / f"symbolic_{args.split}_{args.policy}.json")
    for title, items in (("FALSE POSITIVES", fps), ("MISSED NUMERIC", misses)):
        if args.show_errors:
            print(f"\n=== {title} ({len(items)}) ===")
            for r, res in items[: args.show_errors]:
                print(f"- [{r['perturbation_type']}/{r['perturbation_subtype']}] {r['claim']}\n  EV: {r['evidence'][:200]}\n  -> {res.verdict} {res.reasons}")


if __name__ == "__main__":
    main()
