"""Baselines (plan section 3).

A: cosine similarity (BGE-small) between claim and evidence, two thresholds tuned on
   val for macro-F1 (sim >= t_hi -> Entailed, sim < t_lo -> Neutral, else Contradicted).
B: zero-shot NLI with an off-the-shelf MNLI cross-encoder.
(C: LLM-as-judge is not implemented; see README.)

Usage: python -m eval.run_baselines [--limit 2000] [--skip-zeroshot]
"""
from __future__ import annotations

import argparse
import itertools
import json
import time

import numpy as np

import config
from eval.metrics import classification_metrics, latency_stats, per_type_accuracy
from src.common.io import read_jsonl, write_json
from src.nli.model import NLIModel
from src.retrieve.retriever import Retriever


def cosine_scores(rows, bs=64):
    c = Retriever.encode([r["claim"] for r in rows], query=True)
    e = Retriever.encode([r["evidence"] for r in rows])
    return (c * e).sum(-1)


def cosine_labels(s, lo, hi):
    return ["Entailed" if x >= hi else "Neutral" if x < lo else "Contradicted" for x in s]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--skip-zeroshot", action="store_true")
    ap.add_argument("--zeroshot-model", default=config.ZERO_SHOT_NLI_MODEL)
    args = ap.parse_args()
    val = read_jsonl(config.PROCESSED_DIR / "val.jsonl")[: args.limit]
    test = read_jsonl(config.PROCESSED_DIR / "test.jsonl")[: args.limit]
    gold = [r["label"] for r in test]
    results = {"n_test": len(test)}

    # --- A: cosine ---
    sv = cosine_scores(val)
    gv = [r["label"] for r in val]
    grid = np.quantile(sv, np.linspace(0.02, 0.98, 49))
    best = max(((lo, hi) for lo, hi in itertools.combinations(sorted(grid), 2)),
               key=lambda t: classification_metrics(gv, cosine_labels(sv, *t))["macro_f1"])
    t0 = time.perf_counter()
    st = cosine_scores(test)
    per_ex = (time.perf_counter() - t0) * 1000 / max(len(test), 1)
    pred = cosine_labels(st, *best)
    results["cosine_bge_small"] = {**classification_metrics(gold, pred), "thresholds": list(map(float, best)),
                                   "per_type": per_type_accuracy(test, pred), "latency_ms_per_example_batched": per_ex}
    print("cosine macro-F1", results["cosine_bge_small"]["macro_f1"])

    # --- B: zero-shot NLI ---
    if not args.skip_zeroshot:
        m = NLIModel(args.zeroshot_model, backend="torch")
        lat, pred = [], []
        for r in test:
            t0 = time.perf_counter()
            pred += m.predict([r["evidence"]], [r["claim"]])
            lat.append((time.perf_counter() - t0) * 1000)
        results["zeroshot_nli"] = {**classification_metrics(gold, pred), "model": args.zeroshot_model,
                                   "per_type": per_type_accuracy(test, pred), "latency": latency_stats(lat)}
        print("zero-shot NLI macro-F1", results["zeroshot_nli"]["macro_f1"])

    write_json(results, config.RESULTS_DIR / "baselines.json")
    print(json.dumps({k: v["macro_f1"] for k, v in results.items() if isinstance(v, dict)}, indent=2))


if __name__ == "__main__":
    main()
