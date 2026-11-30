"""Command-line guardrail.

Examples:
    python -m src.pipeline.cli --response "Revenue rose 25% to $1.2 billion." --source filing.txt
    python -m src.pipeline.cli --response-file summary.txt --source a.txt b.txt --json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from src.pipeline.pipeline import Guardrail, load_sources

COLORS = {"Entailed": "\033[32m", "Contradicted": "\033[31m", "Neutral": "\033[33m"}
RESET = "\033[0m"


def main(argv=None):
    ap = argparse.ArgumentParser(description="Verify an LLM response against source documents.")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--response")
    g.add_argument("--response-file")
    ap.add_argument("--source", nargs="+", required=True, help="source document text files")
    ap.add_argument("--nli", default=None, help="NLI model dir / hub id (default: best available)")
    ap.add_argument("--backend", default=None, choices=["torch", "onnx"])
    ap.add_argument("--coref", default="rule", choices=["none", "rule", "fastcoref"])
    ap.add_argument("--fusion", default="gated", choices=["strong", "gated", "strict"])
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    response = args.response or Path(args.response_file).read_text(encoding="utf-8")
    guard = Guardrail(nli_path=args.nli, nli_backend=args.backend, coref=args.coref, fusion=args.fusion)
    rep = guard.verify(response, load_sources(args.source))
    if args.json:
        json.dump(rep.to_dict(), sys.stdout, indent=2)
        print()
        return
    for i, c in enumerate(rep.claims, 1):
        col = COLORS.get(c.final_verdict, "")
        print(f"{i}. {col}[{c.final_verdict}]{RESET} {c.claim}")
        print(f"     symbolic={c.symbolic_verdict} nli={c.nli_verdict} rule={c.rule}")
        for r in c.symbolic_reasons[:2]:
            print(f"     - {r}")
        if c.evidence:
            print(f"     evidence: {c.evidence[0][:160]}")
    print("\nlatency (ms): " + ", ".join(f"{k}={v:.1f}" for k, v in rep.latency_ms.items()))
    print(f"flagged {len(rep.flagged)}/{len(rep.claims)} claims")


if __name__ == "__main__":
    main()
