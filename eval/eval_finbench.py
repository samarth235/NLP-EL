"""FinBench-QA-Hallucination (FinReflectKG - HalluBench, arXiv:2603.20252) evaluator.

The benchmark (755 Q&A pairs over SEC 10-K pages, labelled Grounded / Hallucinated) is
an untouched external test set: nothing here is used for training or for tuning any
threshold. As of 1 Dec 2026 the authors have not published the data ("will be made
publicly available on GitHub upon publication"), so this script reads a local copy:

    python -m eval.eval_finbench --file path/to/finbench.jsonl \
        [--context-field context --answer-field answer --question-field question --label-field label]

Accepted formats: .jsonl, or .json holding a list. Labels: Grounded/Hallucinated
(case-insensitive; also true/false, 0/1 with 1 = hallucinated).

Each answer is verified as a response against its context (full pipeline: decompose,
retrieve, check). The answer is hallucinated if any claim is Contradicted or
unsupported. Reports precision / recall / F1 for the Hallucinated class and MCC, the
paper's headline metrics.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import config
from eval.metrics import latency_stats
from src.common.io import write_json
from src.pipeline.pipeline import Guardrail


def load(path: Path) -> list[dict]:
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".jsonl":
        return [json.loads(l) for l in text.splitlines() if l.strip()]
    data = json.loads(text)
    return data["data"] if isinstance(data, dict) and "data" in data else data


def is_hallucinated(v) -> bool:
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return int(v) == 1
    s = str(v).strip().lower()
    if s in ("hallucinated", "hallucination", "1", "true", "yes", "ungrounded"):
        return True
    if s in ("grounded", "0", "false", "no", "supported"):
        return False
    raise ValueError(f"unknown label {v!r}")


def mcc(tp, fp, fn, tn) -> float:
    d = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return (tp * tn - fp * fn) / d if d else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", required=True)
    ap.add_argument("--context-field", default="context")
    ap.add_argument("--answer-field", default="answer")
    ap.add_argument("--question-field", default="question")
    ap.add_argument("--label-field", default="label")
    ap.add_argument("--flag-unsupported", action=argparse.BooleanOptionalAction, default=True,
                    help="count Neutral (unsupported) claims as hallucinations")
    args = ap.parse_args()

    rows = load(Path(args.file))
    g = Guardrail()
    tp = fp = fn = tn = 0
    lat, details = [], []
    for r in rows:
        ctx = r[args.context_field]
        ctx = "\n".join(ctx) if isinstance(ctx, list) else str(ctx)
        rep = g.verify(str(r[args.answer_field]), [ctx])
        bad = {"Contradicted"} | ({"Neutral"} if args.flag_unsupported else set())
        pred = any(c.final_verdict in bad for c in rep.claims)
        gold = is_hallucinated(r[args.label_field])
        tp += pred and gold; fp += pred and not gold; fn += gold and not pred; tn += not pred and not gold
        lat.append(rep.latency_ms.get("total_excl_indexing", 0.0))
        details.append({"gold": gold, "pred": pred, "verdicts": [c.final_verdict for c in rep.claims]})
    p = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    out = {"file": Path(args.file).name, "n": len(rows), "model": g.describe(),
           "hallucinated": {"precision": p, "recall": rec, "f1": 2 * p * rec / (p + rec) if p + rec else 0.0},
           "mcc": mcc(tp, fp, fn, tn), "accuracy": (tp + tn) / max(len(rows), 1),
           "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
           "flag_unsupported": args.flag_unsupported, "latency": latency_stats(lat)}
    print(json.dumps(out, indent=2))
    write_json(out, config.RESULTS_DIR / "finbench_qa_hallucination.json")


if __name__ == "__main__":
    main()
