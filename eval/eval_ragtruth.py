"""RAGTruth span-level evaluation (plan section 9).

For each test response: decompose -> retrieve from its source -> verify. Claims whose
final verdict is not Entailed are predicted hallucinated; their character spans are
compared with the gold hallucination spans.

Metrics
    response-level: P/R/F1 of "response contains a hallucination"
    span-level:     character-overlap P/R/F1 (micro over all responses)

Usage: python -m eval.eval_ragtruth [--limit 300] [--task QA|Summary|Data2txt] [--coref rule|none]
                                   [--neutral-flag-below 1.0]
"""
from __future__ import annotations

import argparse
import json
import random
import time

import config
from eval.metrics import binary_metrics, latency_stats
from src.common.io import read_jsonl, write_json
from src.pipeline.pipeline import Guardrail


def source_text(info: dict) -> str:
    si = info["source_info"]
    if isinstance(si, str):
        return si
    if info["task_type"] == "QA" and isinstance(si, dict):
        return si.get("passages", "") if isinstance(si.get("passages"), str) else " ".join(map(str, si.get("passages", [])))
    # Data2txt: structured JSON (business info) -> "key: value." sentences
    parts = []

    def walk(obj, prefix=""):
        if isinstance(obj, dict):
            for k, v in obj.items():
                walk(v, f"{prefix}{k} ")
        elif isinstance(obj, list):
            for v in obj:
                walk(v, prefix)
        else:
            parts.append(f"{prefix.strip()}: {obj}.")

    walk(si)
    return "\n".join(parts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=300)
    ap.add_argument("--task", default=None)
    ap.add_argument("--coref", default="rule")
    ap.add_argument("--fusion", default="gated")
    ap.add_argument("--nli", default=None)
    ap.add_argument("--backend", default=None)
    ap.add_argument("--neutral-flag-below", type=float, default=config.NEUTRAL_FLAG_BELOW,
                    help="flag a Neutral claim only if P(Entailed) is below this (1.0 = always)")
    args = ap.parse_args()

    resp = [r for r in read_jsonl(config.RAW_DIR / "ragtruth" / "response.jsonl") if r["split"] == "test"]
    srcs = {s["source_id"]: s for s in read_jsonl(config.RAW_DIR / "ragtruth" / "source_info.jsonl")}
    if args.task:
        resp = [r for r in resp if srcs[r["source_id"]]["task_type"] == args.task]
    random.Random(config.SEED).shuffle(resp)
    resp = resp[: args.limit]

    g = Guardrail(nli_path=args.nli, nli_backend=args.backend, coref=args.coref, fusion=args.fusion,
                  neutral_flag_below=args.neutral_flag_below)
    gold_resp, pred_resp, lat = [], [], []
    tp = fp = fn = 0
    for r in resp:
        src = source_text(srcs[r["source_id"]])
        t0 = time.perf_counter()
        rep = g.verify(r["response"], [src])
        lat.append((time.perf_counter() - t0) * 1000)
        gold_chars = set()
        for lab in r["labels"]:
            gold_chars |= set(range(lab["start"], lab["end"]))
        pred_chars = set()
        for c in rep.flagged:
            pred_chars |= set(range(c.start, c.end))
        tp += len(gold_chars & pred_chars); fp += len(pred_chars - gold_chars); fn += len(gold_chars - pred_chars)
        gold_resp.append(bool(r["labels"])); pred_resp.append(bool(rep.flagged))

    p = tp / (tp + fp) if tp + fp else 0.0
    rc = tp / (tp + fn) if tp + fn else 0.0
    res = {
        "n": len(resp), "task": args.task or "all", "coref": args.coref, "fusion": args.fusion,
        "neutral_flag_below": args.neutral_flag_below,
        "response_level": binary_metrics(gold_resp, pred_resp),
        "span_level_char": {"precision": p, "recall": rc, "f1": 2 * p * rc / (p + rc) if p + rc else 0.0},
        "latency_incl_indexing": latency_stats(lat),
        "gold_positive_rate": sum(gold_resp) / max(len(gold_resp), 1),
    }
    print(json.dumps(res, indent=2))
    write_json(res, config.RESULTS_DIR / f"ragtruth_{args.task or 'all'}_{args.coref}_{args.fusion}.json")


if __name__ == "__main__":
    main()
