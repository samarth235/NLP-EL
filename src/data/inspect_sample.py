"""Dump N random examples to a Markdown checklist for manual label-quality review.

Usage: python -m src.data.inspect_sample [--split train] [--n 100]
Mark each row OK / BAD in the generated file and report the error rate.
"""
from __future__ import annotations

import argparse
import random

import config
from src.common.io import read_jsonl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train")
    ap.add_argument("--n", type=int, default=100)
    args = ap.parse_args()
    rows = read_jsonl(config.PROCESSED_DIR / f"{args.split}.jsonl")
    rng = random.Random(config.SEED)
    sample = rng.sample(rows, min(args.n, len(rows)))
    out = config.PROCESSED_DIR / f"inspect_{args.split}_{args.n}.md"
    with open(out, "w") as f:
        f.write(f"# Manual label check: {args.n} random `{args.split}` examples\n\n")
        f.write("Replace `[ ]` with `[x]` if the label is correct, `[!]` if wrong.\n\n")
        for i, r in enumerate(sample, 1):
            f.write(f"## {i}. [ ] {r['label']} ({r['perturbation_type']}/{r['perturbation_subtype']})\n\n")
            f.write(f"**Claim:** {r['claim']}\n\n**Evidence:** {r['evidence']}\n\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
