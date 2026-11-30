"""HaluEval-QA cross-domain generalization (binary: hallucinated vs not).

Each item gives knowledge, question, right_answer, hallucinated_answer. We turn
(question, answer) into a claim and verify it against the knowledge paragraph.
Prediction "hallucinated" = final verdict != Entailed.

Usage: python -m eval.eval_halueval [--limit 1000]
"""
from __future__ import annotations

import argparse
import json
import random

import config
from eval.metrics import binary_metrics
from src.common.io import read_jsonl, write_json
from src.data.claims import question_to_claim
from src.pipeline.pipeline import Guardrail


def to_claim(q: str, a: str) -> str:
    return question_to_claim(q, a) or f"{q.rstrip('?')}? {a}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=1000)
    ap.add_argument("--nli", default=None)
    ap.add_argument("--backend", default=None)
    ap.add_argument("--fusion", default="gated")
    args = ap.parse_args()
    data = read_jsonl(config.RAW_DIR / "halueval" / "qa_data.json")
    random.Random(config.SEED).shuffle(data)
    data = data[: args.limit]

    claims, evid, gold = [], [], []
    for d in data:
        for ans, hall in ((d["right_answer"], False), (d["hallucinated_answer"], True)):
            claims.append(to_claim(d["question"], ans)); evid.append(d["knowledge"]); gold.append(hall)
    g = Guardrail(nli_path=args.nli, nli_backend=args.backend, fusion=args.fusion)
    res_rows = g.verify_pairs(claims, evid)
    pred_final = [r["final_verdict"] != "Entailed" for r in res_rows]
    pred_nli = [r["nli_verdict"] != "Entailed" for r in res_rows]
    res = {"n_pairs": len(gold), "fused": binary_metrics(gold, pred_final), "nli_only": binary_metrics(gold, pred_nli)}
    print(json.dumps(res, indent=2))
    write_json(res, config.RESULTS_DIR / "halueval_qa.json")


if __name__ == "__main__":
    main()
