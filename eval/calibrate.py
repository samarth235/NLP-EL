"""Fit a softmax temperature for the NLI model on the validation split (never test) and
write it to release/calibration.json, keyed by model directory name.

Usage: python -m eval.calibrate [--nli models/nli-onnx-int8 --backend onnx] [--limit N]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import config
from eval.metrics import calibration
from src.common.io import read_jsonl
from src.nli.model import NLIModel


def _softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    grid = np.exp(np.linspace(np.log(0.25), np.log(8.0), 200))
    nll = [-np.log(np.clip(_softmax(logits / t)[np.arange(len(y)), y], 1e-12, 1)).mean() for t in grid]
    return float(grid[int(np.argmin(nll))])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nli", default=str(config.NLI_ONNX_INT8_DIR))
    ap.add_argument("--backend", default="onnx")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    rows = read_jsonl(config.PROCESSED_DIR / "val.jsonl")[: args.limit]
    m = NLIModel(args.nli, backend=args.backend, threads=args.threads)
    logits = m.logits([r["evidence"] for r in rows], [r["claim"] for r in rows], batch_size=32)
    y = np.array([config.LABELS.index(r["label"]) for r in rows])
    t = fit_temperature(logits, y)
    gold = [r["label"] for r in rows]
    before, after = calibration(gold, _softmax(logits)), calibration(gold, _softmax(logits / t))
    f = config.CALIBRATION_FILE
    f.parent.mkdir(exist_ok=True)
    cal = json.loads(f.read_text()) if f.exists() else {"temperature": {}, "fit": {}}
    name = Path(args.nli).name
    cal["temperature"][name] = t
    cal["fit"][name] = {"split": "val", "n": len(rows), "ece_before": before["ece"], "ece_after": after["ece"],
                        "nll_before": before["nll"], "nll_after": after["nll"],
                        "brier_before": before["brier"], "brier_after": after["brier"]}
    f.write_text(json.dumps(cal, indent=2) + "\n")
    print(json.dumps({name: {"temperature": t, **cal["fit"][name]}}, indent=2))


if __name__ == "__main__":
    main()
