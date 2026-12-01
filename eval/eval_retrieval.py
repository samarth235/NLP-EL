"""Recall@k of gold evidence units for true FinQA claims (plan section 5).

Corpus per claim = all sentences of that filing page (pre_text + post_text) plus every
linearized table row. Gold = FinQA gold_inds (text_i / table_i).

Usage: python -m eval.eval_retrieval [--split test] [--k 2] [--limit 500] [--mode dense|bm25|hybrid]
"""
from __future__ import annotations

import argparse
import json
import random
import time

import config
from eval.metrics import latency_stats
from src.common.io import write_json
from src.data.claims import finqa_answer, linearize_table, question_to_claim
from src.retrieve.retriever import Retriever


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", help="FinQA split file: train/dev/test")
    ap.add_argument("--k", type=int, default=2)
    ap.add_argument("--limit", type=int, default=500)
    ap.add_argument("--mode", default="dense", choices=["dense", "bm25", "hybrid"])
    args = ap.parse_args()
    data = json.load(open(config.RAW_DIR / "finqa" / f"{args.split}.json"))
    random.Random(config.SEED).shuffle(data)
    ret = Retriever(top_k=args.k, mode=args.mode)

    any_hit, unit_recall, lat, n = 0, 0.0, [], 0
    for ex in data:
        qa = ex["qa"]
        ans = finqa_answer(qa)
        claim = question_to_claim(qa["question"], ans) if ans else None
        if not claim or not qa.get("gold_inds"):
            continue
        texts = ex["pre_text"] + ex["post_text"]
        units, ids = [], []
        for i, t in enumerate(texts):
            if len(t.strip()) > 3:
                units.append(t); ids.append(f"text_{i}")
        table = ex["table"]
        for i, row in enumerate(table[1:], start=1):
            lin = linearize_table([table[0], row])
            if lin:
                units.append(lin[0]); ids.append(f"table_{i}")
        gold = set(qa["gold_inds"].keys())
        t0 = time.perf_counter()
        hits = ret.retrieve([claim], units, k=args.k)[0]
        lat.append((time.perf_counter() - t0) * 1000)
        got = {ids[h.index] for h in hits}
        any_hit += bool(got & gold)
        unit_recall += len(got & gold) / len(gold)
        n += 1
        if n >= args.limit:
            break
    res = {"k": args.k, "n": n, "any_gold_hit@k": any_hit / n, "gold_unit_recall@k": unit_recall / n,
           "latency_incl_indexing": latency_stats(lat), "mode": args.mode,
           "model": config.EMBED_MODEL if args.mode != "bm25" else "bm25"}
    print(json.dumps(res, indent=2))
    write_json(res, config.RESULTS_DIR / f"retrieval_finqa_{args.split}_k{args.k}{'' if args.mode == 'dense' else '_' + args.mode}.json")


if __name__ == "__main__":
    main()
