"""Baseline C: LLM-as-a-judge on the same claim/evidence pairs as every other baseline.

Protocol (fixed so runs are comparable):
* provider: ``--provider anthropic`` (default model claude-opus-5-5, effort "low") or
  ``--provider gemini`` (default model gemini-3.5-flash, temperature 0, REST API, key from
  ``GEMINI_API_KEY`` in the environment or in ``.env``)
* the same premise/hypothesis the NLI model sees: evidence = premise, claim = hypothesis
* fixed system prompt below; JSON output constrained by a schema, so every answer parses
  to one of the three labels
* determinism is measured: ``--repeats 1`` re-asks a 100-pair sample and reports agreement
* latency, input/output tokens and (where prices are known) cost are recorded per call

PRIVACY: this sends the evidence text to the chosen external API (Anthropic or Google).
The public FinQA / TAT-QA splits are fine; do not run it on confidential filings without
approval. It refuses to run unless ``--allow-external-api`` is given.

Usage:
    python -m eval.run_llm_judge --split test --limit 500 --allow-external-api
    python -m eval.run_llm_judge --provider gemini --split test --limit 500 --allow-external-api
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor

import config
from eval.metrics import classification_metrics, latency_stats, per_type_accuracy
from src.common.io import read_jsonl, write_json

DEFAULT_MODEL = {"anthropic": "claude-opus-5-5", "gemini": "gemini-3.5-flash"}
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
# USD per million tokens (input, output); Anthropic list prices as of Nov 2026.
# Gemini prices are not filled in, so its cost is reported as NaN unless added here.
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


def judge_gemini(client, model: str, claim: str, evidence: str, retries: int = 6) -> dict:
    """One Gemini call over REST. Retries on 429 / 5xx / network errors with backoff."""
    body = {
        "systemInstruction": {"parts": [{"text": SYSTEM}]},
        "contents": [{"role": "user", "parts": [{"text": f"Evidence:\n{evidence}\n\nClaim:\n{claim}"}]}],
        "generationConfig": {
            "temperature": 0,
            "responseMimeType": "application/json",
            "responseJsonSchema": {k: v for k, v in SCHEMA.items() if k != "additionalProperties"},
        },
    }
    t0 = time.perf_counter()
    err = "unknown"
    for attempt in range(retries):
        try:
            r = client.post(GEMINI_URL.format(model=model), json=body, timeout=120)
        except Exception as e:  # noqa: BLE001 - network error: retry
            err = f"network: {type(e).__name__}"
            time.sleep(2 ** attempt)
            continue
        if r.status_code == 429 or r.status_code >= 500:
            err = f"http_{r.status_code}"
            time.sleep(min(60, 2 ** attempt * 2))
            continue
        ms = (time.perf_counter() - t0) * 1000
        if r.status_code != 200:
            return {"label": "Neutral", "error": f"http_{r.status_code}: {r.text[:200]}", "ms": ms, "in": 0, "out": 0}
        d = r.json()
        u = d.get("usageMetadata", {})
        usage = {"in": u.get("promptTokenCount", 0),
                 "out": u.get("candidatesTokenCount", 0) + u.get("thoughtsTokenCount", 0)}
        cand = (d.get("candidates") or [{}])[0]
        text = "".join(p.get("text", "") for p in cand.get("content", {}).get("parts", []))
        try:
            out = json.loads(text)
            if out["label"] not in config.LABELS:
                raise KeyError(out["label"])
            return {"label": out["label"], "reason": out.get("reason", ""), "ms": ms,
                    "model": d.get("modelVersion", model), **usage}
        except (json.JSONDecodeError, KeyError, TypeError):
            return {"label": "Neutral", "error": f"unparseable ({cand.get('finishReason')})", "ms": ms, **usage}
    return {"label": "Neutral", "error": err, "ms": (time.perf_counter() - t0) * 1000, "in": 0, "out": 0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--limit", type=int, default=500)
    ap.add_argument("--provider", choices=["anthropic", "gemini"], default="anthropic")
    ap.add_argument("--model", default=None, help="default depends on --provider")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--repeats", type=int, default=1, help="re-ask a 100-pair sample this many extra times")
    ap.add_argument("--allow-external-api", action="store_true")
    args = ap.parse_args()
    if not args.allow_external_api:
        raise SystemExit("Refusing to send evidence to an external API without --allow-external-api (see module docstring).")
    args.model = args.model or DEFAULT_MODEL[args.provider]

    if args.provider == "gemini":
        import httpx
        from dotenv import load_dotenv

        load_dotenv(config.ROOT / ".env")
        key = os.environ.get("GEMINI_API_KEY")
        if not key:
            raise SystemExit("Set GEMINI_API_KEY in the environment or in .env")
        client = httpx.Client(headers={"x-goog-api-key": key})
        call = judge_gemini
    else:
        import anthropic

        client = anthropic.Anthropic()
        call = judge

    rows = read_jsonl(config.PROCESSED_DIR / f"{args.split}.jsonl")
    random.Random(config.SEED).shuffle(rows)
    rows = rows[: args.limit]

    with ThreadPoolExecutor(args.workers) as ex:
        res = list(ex.map(lambda r: call(client, args.model, r["claim"], r["evidence"]), rows))
    pred = [x["label"] for x in res]
    gold = [r["label"] for r in rows]
    m = classification_metrics(gold, pred)
    m["per_type"] = per_type_accuracy(rows, pred)
    pin, pout = PRICES.get(args.model, (float("nan"), float("nan")))
    tin, tout = sum(x["in"] for x in res), sum(x["out"] for x in res)
    out = {
        "split": args.split, "n": len(rows), "provider": args.provider, "model": args.model,
        "settings": {"effort": "low"} if args.provider == "anthropic" else {"temperature": 0},
        "system_prompt": SYSTEM,
        "metrics": m,
        "latency_per_pair": latency_stats([x["ms"] for x in res]),
        "tokens": {"input": tin, "output": tout},
        "cost_usd": tin / 1e6 * pin + tout / 1e6 * pout,
        "cost_usd_per_1k_pairs": (tin / 1e6 * pin + tout / 1e6 * pout) / max(len(rows), 1) * 1000,
        "errors": sum(1 for x in res if "error" in x),
        "error_examples": [x["error"] for x in res if "error" in x][:5],
        "served_models": sorted({x["model"] for x in res if x.get("model")}),
        "fallback_served": sum(1 for x in res if x.get("model") and x["model"] != args.model),
    }
    if args.repeats > 0:
        sample = rows[:100]
        agree = []
        for _ in range(args.repeats):
            with ThreadPoolExecutor(args.workers) as ex:
                again = list(ex.map(lambda r: call(client, args.model, r["claim"], r["evidence"]), sample))
            agree.append(sum(a["label"] == b for a, b in zip(again, pred[:100])) / len(sample))
        out["repeat_agreement"] = agree
    print(json.dumps({k: v for k, v in out.items() if k not in ("system_prompt",)}, indent=2, default=str)[:3000])
    write_json(out, config.RESULTS_DIR / f"llm_judge_{args.split}_{args.model}.json")


if __name__ == "__main__":
    main()
