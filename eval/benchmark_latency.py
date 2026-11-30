"""Warm end-to-end latency per response, per stage (plan target: < 100 ms on CPU).

Source indexing is reported separately: in deployment the filing is embedded once
and cached, not per response.

Usage: python -m eval.benchmark_latency [--runs 20] [--nli ...] [--backend onnx] [--threads 4]
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

import config
from eval.evaluate import hardware
from src.common.io import write_json
from src.pipeline.pipeline import Guardrail

EX = Path(__file__).resolve().parent.parent / "examples"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=20)
    ap.add_argument("--nli", default=None)
    ap.add_argument("--backend", default=None)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--coref", default="rule")
    args = ap.parse_args()
    import torch

    torch.set_num_threads(args.threads)
    resp = (EX / "llm_summary.txt").read_text()
    src = (EX / "source_10k_excerpt.txt").read_text()
    g = Guardrail(nli_path=args.nli, nli_backend=args.backend, coref=args.coref, threads=args.threads)
    for _ in range(3):
        g.verify(resp, [src])  # warm-up (model load, caches)
    stages = defaultdict(list)
    n_claims = 0
    for _ in range(args.runs):
        rep = g.verify(resp, [src])
        n_claims = len(rep.claims)
        for k, v in rep.latency_ms.items():
            stages[k].append(v)
    res = {
        "hardware": hardware(), "threads": args.threads, "nli": g.nli.path if g.nli else None,
        "backend": g.nli.backend if g.nli else None, "claims_per_response": n_claims,
        "stages_ms_mean": {k: float(np.mean(v)) for k, v in stages.items()},
        "stages_ms_p95": {k: float(np.percentile(v, 95)) for k, v in stages.items()},
    }
    print(json.dumps(res, indent=2))
    tag = (Path(res["nli"]).name if res["nli"] else "none").replace("/", "_")
    write_json(res, config.RESULTS_DIR / f"latency_{tag}_{res['backend']}_t{args.threads}.json")


if __name__ == "__main__":
    main()
