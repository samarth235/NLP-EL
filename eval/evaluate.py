"""Test-set evaluation and ablations (plan section 9) on gold claim/evidence pairs.

Variants:
    nli_only        fine-tuned NLI
    symbolic_only   symbolic engine mapped to labels
    fused_gated     NLI + symbolic (default fusion)
    fused_strict    NLI + symbolic (plan rule: symbolic inconsistent always overrides)
    + the same NLI with FP32-ONNX / INT8-ONNX backends when exported

Usage:
    python -m eval.evaluate [--split test] [--limit N] [--nli models/nli-deberta-v3-small-fin]
"""
from __future__ import annotations

import argparse
import json
import platform
import time

import numpy as np

import config
from eval.metrics import bootstrap_ci, calibration, classification_metrics, guardrail_rates, latency_stats, per_type_accuracy
from src.common.io import read_jsonl, write_json
from src.nli.model import NLIModel
from src.pipeline.fusion import fuse, symbolic_only_label
from src.symbolic.engine import SymbolicEngine


def hardware() -> dict:
    import os

    return {"platform": platform.platform(), "processor": platform.processor() or platform.machine(),
            "cpu_count": os.cpu_count(), "python": platform.python_version()}


def run_nli(model: NLIModel, rows, bs=16):
    lat = []
    preds = []
    # per-example latency at batch size 1 on a sample, batched for the rest
    for r in rows[:200]:
        t0 = time.perf_counter()
        model.predict_proba([r["evidence"]], [r["claim"]], batch_size=1)
        lat.append((time.perf_counter() - t0) * 1000)
    probs = model.predict_proba([r["evidence"] for r in rows], [r["claim"] for r in rows], batch_size=bs)
    preds = [config.LABELS[i] for i in probs.argmax(-1)]
    return preds, lat, probs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--nli", default=str(config.NLI_CHECKPOINT_DIR))
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    rows = read_jsonl(config.PROCESSED_DIR / f"{args.split}.jsonl")[: args.limit]
    gold = [r["label"] for r in rows]
    out = {"split": args.split, "n": len(rows), "hardware": hardware(), "variants": {}}

    def record(name, pred, lat=None, extra=None):
        m = classification_metrics(gold, pred)
        m["macro_f1_ci95"] = bootstrap_ci(gold, pred)
        m["rates"] = guardrail_rates(gold, pred)
        m["per_type"] = per_type_accuracy(rows, pred)
        if lat:
            m["latency_bs1"] = latency_stats(lat)
        if extra:
            m.update(extra)
        out["variants"][name] = m
        ci = m["macro_f1_ci95"]
        print(f"{name:28s} macro-F1 {m['macro_f1']:.4f} [{ci['low']:.3f}, {ci['high']:.3f}]  acc {m['accuracy']:.4f}"
              + (f"  p50 {m['latency_bs1']['p50_ms']:.1f} ms" if lat else ""))

    eng = SymbolicEngine()
    t0 = time.perf_counter()
    syms = [eng.verify(r["claim"], r["evidence"]) for r in rows]
    sym_ms = (time.perf_counter() - t0) * 1000 / max(len(rows), 1)
    record("symbolic_only", [symbolic_only_label(s) for s in syms], extra={"mean_ms": sym_ms})

    backends = [("torch_fp32", args.nli, "torch")]
    if (config.NLI_ONNX_DIR / "model.onnx").exists():
        backends.append(("onnx_fp32", str(config.NLI_ONNX_DIR), "onnx"))
    if (config.NLI_ONNX_INT8_DIR / "model_quantized.onnx").exists():
        backends.append(("onnx_int8", str(config.NLI_ONNX_INT8_DIR), "onnx"))

    for tag, path, be in backends:
        from src.pipeline.pipeline import load_temperature

        model = NLIModel(path, backend=be, threads=args.threads)
        # same temperature scaling as the deployed pipeline (torch shares the FP32 ONNX fit)
        model.temperature = load_temperature(str(config.NLI_ONNX_DIR) if be == "torch" else path)
        nli_pred, lat, probs = run_nli(model, rows)
        cal = calibration(gold, probs)
        cal.pop("reliability")
        record(f"nli_only[{tag}]", nli_pred, lat, extra={"calibration": cal, "temperature": model.temperature})
        for mode in ("strong", "gated", "strict"):
            fused = [fuse(s, n, mode, p_entailed=float(p[0]))[0] for s, n, p in zip(syms, nli_pred, probs)]
            record(f"fused_{mode}[{tag}]", fused)

    out["symbolic_override_rate"] = float(np.mean([s.verdict == "inconsistent" for s in syms]))
    name = f"eval_{args.split}{('_' + args.tag) if args.tag else ''}.json"
    write_json(out, config.RESULTS_DIR / name)
    print(json.dumps({k: round(v["macro_f1"], 4) for k, v in out["variants"].items()}, indent=2))


if __name__ == "__main__":
    main()
