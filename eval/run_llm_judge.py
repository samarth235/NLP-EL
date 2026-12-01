"""Baseline C: LLM-as-a-judge on the same claim/evidence pairs as every other baseline.

Protocol (fixed so runs are comparable):
* model: claude-opus-5-5 by default (``--model`` to change), effort "low"
* the same premise/hypothesis the NLI model sees: evidence = premise, claim = hypothesis
* fixed system prompt below; JSON output constrained by a schema
  (``output_config.format``), so every answer parses to one of the three labels
* sampling parameters (temperature etc.) are not accepted by current Claude models, so
  determinism is measured instead: ``--repeats 2`` re-asks a sample and reports agreement
* latency, input/output tokens and cost are recorded per call

PRIVACY: this sends the evidence text to the Anthropic API. The public FinQA / TAT-QA
splits are fine; do not run it on confidential filings without approval.
It refuses to run unless ``--allow-external-api`` is given.

Usage:
    python -m eval.run_llm_judge --split test --limit 500 --allow-external-api
"""
from __future__ import annotations

import argparse
import json
import random
import time
from concurrent.futures import ThreadPoolExecutor

import config
from eval.metrics import classification_metrics, latency_stats, per_type_accuracy
from src.common.io import read_jsonl, write_json

# USD per million tokens (input, output); Anthropic list prices as of Nov 2026
PRICES = {"claude-opus-5-5": (4.0, 20.0), "claude-sonnet-5-5": (2.0, 10.0), "claude-haiku-5-5": (0.10, 0.50)}

SYSTEM = (
    "You verify financial claims against evidence taken from company filings. "
    "Judge only from the evidence given; do not use outside knowledge.\n"
    "Labels:\n"
    "- Entailed: the evidence supports the claim, including figures that follow from simple "
    "arithmetic on evidence values (differences, sums, averages, percentage changes, ratios) "
    "and correct rounding.\n"
    "- Contradicted: the evidence shows the claim is false (wrong number, scale or unit, wrong "
    "period, wrong direction, wrong line item, or a negation of what the evidence says).\n"
    "- Neutral: the evidence neither supports nor contradicts the claim.\n"
    "Return the label and a one-sentence reason."
)
SCHEMA = {
    "type": "object",
    "properties": {
        "label": {"type": "string", "enum": config.LABELS},
        "reason": {"type": "string"},
    },
    "required": ["label", "reason"],
    "additionalProperties": False,
}


def judge(client, model: str, claim: str, evidence: str) -> dict:
    import anthropic

    t0 = time.perf_counter()
    try:
        r = client.beta.messages.create(
            model=model,
            max_tokens=1024,
            system=SYSTEM,
            output_config={"effort": "low", "format": {"type": "json_schema", "schema": SCHEMA}},
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            messages=[{"role": "user", "content": f"Evidence:\n{evidence}\n\nClaim:\n{claim}"}],
        )
    except anthropic.BadRequestError as e:
        return {"label": "Neutral", "error": f"bad_request: {e.message}", "ms": (time.perf_counter() - t0) * 1000,
                "in": 0, "out": 0}
    ms = (time.perf_counter() - t0) * 1000
    usage = {"in": r.usage.input_tokens, "out": r.usage.output_tokens}
    if r.stop_reason == "refusal":
        return {"label": "Neutral", "error": "refusal", "ms": ms, **usage}
    text = next((b.text for b in r.content if b.type == "text"), "")
    try:
        out = json.loads(text)
        return {"label": out["label"], "reason": out.get("reason", ""), "ms": ms, "model": r.model, **usage}
    except (json.JSONDecodeError, KeyError):
        return {"label": "Neutral", "error": "unparseable", "ms": ms, **usage}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--limit", type=int, default=500)
    ap.add_argument("--model", default="claude-opus-5-5")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--repeats", type=int, default=1, help="re-ask a 100-pair sample this many extra times")
    ap.add_argument("--allow-external-api", action="store_true")
    args = ap.parse_args()
    if not args.allow_external_api:
        raise SystemExit("Refusing to send evidence to an external API without --allow-external-api (see module docstring).")

    import anthropic

    client = anthropic.Anthropic()
    rows = read_jsonl(config.PROCESSED_DIR / f"{args.split}.jsonl")
    random.Random(config.SEED).shuffle(rows)
    rows = rows[: args.limit]

    with ThreadPoolExecutor(args.workers) as ex:
        res = list(ex.map(lambda r: judge(client, args.model, r["claim"], r["evidence"]), rows))
    pred = [x["label"] for x in res]
    gold = [r["label"] for r in rows]
    m = classification_metrics(gold, pred)
    m["per_type"] = per_type_accuracy(rows, pred)
    pin, pout = PRICES.get(args.model, (float("nan"), float("nan")))
    tin, tout = sum(x["in"] for x in res), sum(x["out"] for x in res)
    out = {
        "split": args.split, "n": len(rows), "model": args.model, "effort": "low", "system_prompt": SYSTEM,
        "metrics": m,
        "latency_per_pair": latency_stats([x["ms"] for x in res]),
        "tokens": {"input": tin, "output": tout},
        "cost_usd": tin / 1e6 * pin + tout / 1e6 * pout,
        "cost_usd_per_1k_pairs": (tin / 1e6 * pin + tout / 1e6 * pout) / max(len(rows), 1) * 1000,
        "errors": sum(1 for x in res if "error" in x),
        "fallback_served": sum(1 for x in res if x.get("model") and x["model"] != args.model),
    }
    if args.repeats > 0:
        sample = rows[:100]
        agree = []
        for _ in range(args.repeats):
            with ThreadPoolExecutor(args.workers) as ex:
                again = list(ex.map(lambda r: judge(client, args.model, r["claim"], r["evidence"]), sample))
            agree.append(sum(a["label"] == b for a, b in zip(again, pred[:100])) / len(sample))
        out["repeat_agreement"] = agree
    print(json.dumps({k: v for k, v in out.items() if k not in ("system_prompt",)}, indent=2, default=str)[:3000])
    write_json(out, config.RESULTS_DIR / f"llm_judge_{args.split}_{args.model}.json")


if __name__ == "__main__":
    main()
