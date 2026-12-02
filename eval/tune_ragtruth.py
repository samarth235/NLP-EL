"""Tune when a Neutral ("unsupported") claim is flagged, on a RAGTruth dev slice.

RAGTruth has only train/test splits, so the dev slice is drawn from the *train* split
(disjoint from test). The guardrail runs once per response; per-claim outputs are cached,
then flag policies are compared offline:

    flag(claim) = final verdict is Contradicted
               or status is uncertain / no_evidence
               or (final verdict is Neutral and P(Entailed) < t)

t = 1.0 is the current behaviour (every Neutral claim is flagged); t = 0 never flags a
Neutral claim on its own. The t with the best dev response-level F1 is then reported on the
same 150 test responses as ``eval/eval_ragtruth.py`` (same seed and order).

Usage: python -m eval.tune_ragtruth [--dev 300] [--test 150]
"""
from __future__ import annotations

import argparse
import json
import random

import config
from eval.eval_ragtruth import source_text
from eval.metrics import binary_metrics
from src.common.io import read_jsonl, write_json
from src.pipeline.pipeline import Guardrail

GRID = [0.0, 0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.7, 1.0]


def run(g: Guardrail, resp: list[dict], srcs: dict) -> list[dict]:
    out = []
    for r in resp:
        rep = g.verify(r["response"], [source_text(srcs[r["source_id"]])])
        gold = set()
        for lab in r["labels"]:
            gold |= set(range(lab["start"], lab["end"]))
        out.append({"gold": sorted(gold), "claims": [
            {"start": c.start, "end": c.end, "final": c.final_verdict, "status": c.status,
             "p_entailed": c.nli_probs.get("Entailed", 0.0)} for c in rep.claims]})
    return out


def flagged(c: dict, t: float) -> bool:
    if c["final"] == "Contradicted" or c["status"] in ("uncertain", "no_evidence"):
        return True
    return c["final"] == "Neutral" and c["p_entailed"] < t


def score(cache: list[dict], t: float) -> dict:
    tp = fp = fn = 0
    gold_r, pred_r = [], []
    for item in cache:
        gold = set(item["gold"])
        pred = set()
        for c in item["claims"]:
            if flagged(c, t):
                pred |= set(range(c["start"], c["end"]))
        tp += len(gold & pred); fp += len(pred - gold); fn += len(gold - pred)
        gold_r.append(bool(gold)); pred_r.append(any(flagged(c, t) for c in item["claims"]))
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {"t": t, "response_level": binary_metrics(gold_r, pred_r),
            "span_level_char": {"precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r else 0.0}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", type=int, default=300)
    ap.add_argument("--test", type=int, default=150)
    args = ap.parse_args()

    allr = read_jsonl(config.RAW_DIR / "ragtruth" / "response.jsonl")
    srcs = {s["source_id"]: s for s in read_jsonl(config.RAW_DIR / "ragtruth" / "source_info.jsonl")}
    test = [r for r in allr if r["split"] == "test"]
    random.Random(config.SEED).shuffle(test)
    test = test[: args.test]
    dev = [r for r in allr if r["split"] == "train"]
    random.Random(config.SEED + 1).shuffle(dev)
    dev = dev[: args.dev]

    g = Guardrail()
    dev_cache, test_cache = run(g, dev, srcs), run(g, test, srcs)
    dev_grid = [score(dev_cache, t) for t in GRID]
    best = max(dev_grid, key=lambda x: (x["response_level"]["f1"], x["span_level_char"]["f1"]))
    res = {
        "dev": {"n": len(dev), "source": "RAGTruth train split, seed+1 shuffle", "grid": dev_grid},
        "chosen_t": best["t"],
        "test": {"n": len(test), "current_t_1.0": score(test_cache, 1.0), "chosen": score(test_cache, best["t"])},
    }
    for row in dev_grid:
        print(f"t={row['t']:<5} dev response F1={row['response_level']['f1']:.3f} span F1={row['span_level_char']['f1']:.3f}")
    print("chosen t =", best["t"])
    print("test current:", json.dumps(res["test"]["current_t_1.0"]["response_level"]), res["test"]["current_t_1.0"]["span_level_char"])
    print("test chosen: ", json.dumps(res["test"]["chosen"]["response_level"]), res["test"]["chosen"]["span_level_char"])
    write_json(res, config.RESULTS_DIR / "ragtruth_neutral_threshold.json")


if __name__ == "__main__":
    main()
