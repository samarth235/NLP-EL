"""Tune the fusion threshold tau on the validation split (never on test).

Usage: python -m eval.tune_fusion [--nli models/nli-onnx-int8 --backend onnx]
Run eval.calibrate first: tau is applied to temperature-scaled probabilities.
Prints the best tau; put it in config.FUSION_TAU.
"""
from __future__ import annotations

import argparse
import json

import numpy as np

import config
from eval.metrics import classification_metrics
from src.common.io import read_jsonl, write_json
from src.nli.model import NLIModel
from src.pipeline.fusion import fuse
from src.symbolic.engine import SymbolicEngine


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nli", default=str(config.NLI_ONNX_INT8_DIR))
    ap.add_argument("--backend", default="onnx")
    args = ap.parse_args()
    rows = read_jsonl(config.PROCESSED_DIR / "val.jsonl")
    gold = [r["label"] for r in rows]
    from src.pipeline.pipeline import load_temperature

    m = NLIModel(args.nli, backend=args.backend, threads=8)
    m.temperature = load_temperature(args.nli)  # tau applies to calibrated probabilities, as in the pipeline
    probs = m.predict_proba([r["evidence"] for r in rows], [r["claim"] for r in rows], batch_size=32)
    nli = [config.LABELS[i] for i in probs.argmax(-1)]
    eng = SymbolicEngine()
    syms = [eng.verify(r["claim"], r["evidence"]) for r in rows]
    res = {"nli": args.nli.split("/")[-1], "temperature": m.temperature,
           "nli_only": classification_metrics(gold, nli)["macro_f1"], "tau": {}}
    for tau in np.round(np.arange(0.0, 1.01, 0.05), 2):
        pred = [fuse(s, n, "gated", float(p[0]), float(tau))[0] for s, n, p in zip(syms, nli, probs)]
        res["tau"][float(tau)] = classification_metrics(gold, pred)["macro_f1"]
    best = max(res["tau"], key=res["tau"].get)
    res["best_tau"], res["best_macro_f1"] = best, res["tau"][best]
    print(json.dumps(res, indent=2))
    write_json(res, config.RESULTS_DIR / "fusion_tuning_val.json")


if __name__ == "__main__":
    main()
