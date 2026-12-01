"""Full-page evaluation: claims checked against a whole FinQA filing page, the way the
service is used, instead of against their gold evidence snippet.

For every FinQA page in a processed split it takes the page's true claims, its altered
claims and true claims from other filings (labelled Neutral, "other_doc" only: "same_doc"
neutrals are about the same page, so they are not valid here). The page is indexed exactly
as the service does (sentences + linearised table rows), evidence is retrieved, and the
symbolic engine + NLI run once per retrieval setting. Fusion policies are then compared
offline on the same outputs.

Usage:
    python -m eval.eval_fullpage --split val --pages 120 --grid      # tuning
    python -m eval.eval_fullpage --split test --pages 268            # report the default
"""
from __future__ import annotations

import argparse
import json
import random
import time
from collections import Counter, defaultdict

import config
from src.common.io import write_json
from src.data.claims import linearize_table
from src.pipeline.fusion import fuse
from src.pipeline.pipeline import Guardrail
from src.retrieve.retriever import document_units_with_citations

STATUS = {"Entailed": "supported", "Contradicted": "contradicted", "Neutral": "unsupported"}


def page_text(page: dict) -> str:
    parts = [t for t in page["pre_text"] if len(t.strip()) > 3]
    parts += linearize_table(page["table"])
    parts += [t for t in page["post_text"] if len(t.strip()) > 3]
    return "\n".join(p.strip() for p in parts)


def load_pages() -> dict:
    pages = {}
    for s in ("train", "dev", "test"):
        for p in json.loads((config.RAW_DIR / "finqa" / f"{s}.json").read_text()):
            pages.setdefault(p["filename"], p)
    return pages


def load_items(split: str, n_pages: int, seed: int) -> dict[str, list[dict]]:
    rows = [json.loads(x) for x in (config.PROCESSED_DIR / f"{split}.jsonl").read_text().splitlines()]
    by_doc = defaultdict(list)
    for r in rows:
        if r["source"] != "finqa":
            continue
        if r["label"] == "Neutral" and r["perturbation_subtype"] != "other_doc":
            continue
        by_doc[r["doc_id"]].append(r)
    docs = sorted(by_doc)
    random.Random(seed).shuffle(docs)
    return {d: by_doc[d] for d in docs[:n_pages]}


def run_outputs(g: Guardrail, pages: dict, items: dict) -> list[dict]:
    """Retrieve + symbolic + NLI once; keep what the fusion policies need."""
    out = []
    for doc, rows in items.items():
        units = document_units_with_citations(page_text(pages[doc]), source_id="page")
        g.retriever.index(units)
        claims = [r["claim"] for r in rows]
        hits = g.retriever.retrieve(claims, units)
        evs = [" ".join(h.text for h in hs) for hs in hits]
        syms = [g.symbolic.verify(c, e) for c, e in zip(claims, evs)]
        probs = g.nli.predict_proba(evs, claims)
        for r, s, p in zip(rows, syms, probs):
            out.append({"label": r["label"], "type": r["perturbation_type"], "sym": s,
                        "probs": [float(x) for x in p]})
    return out


def decide(o: dict, policy: dict) -> str:
    probs = o["probs"]
    nli = config.LABELS[max(range(3), key=lambda i: probs[i])]
    conf = max(probs)
    s = o["sym"]
    final, rule = fuse(s, nli, "gated", p_entailed=probs[0], tau=policy["tau"])
    if rule == "symbolic_weak_override":
        weak = policy["weak"]
        if weak == "uncertain_if_entailed" and nli == "Entailed":
            return "uncertain"
        if weak == "uncertain" :
            return "uncertain"
    if rule == "nli" and conf < config.ABSTAIN_BELOW:
        return "uncertain"
    return STATUS[final]


def score(outs: list[dict], policy: dict) -> dict:
    per = defaultdict(Counter)
    for o in outs:
        group = {"Entailed": "true", "Neutral": "other_filing"}.get(o["label"], "altered")
        per[group][decide(o, policy)] += 1
    n = {g: sum(c.values()) for g, c in per.items()}
    t, a, f = per["true"], per["altered"], per["other_filing"]
    exact = (t["supported"] + a["contradicted"] + f["unsupported"]) / max(sum(n.values()), 1)
    return {
        "exact": round(exact, 4),
        "true_supported": round(t["supported"] / n["true"], 4),
        "true_false_alarm": round(t["contradicted"] / n["true"], 4),
        "true_review": round(t["uncertain"] / n["true"], 4),
        "altered_caught": round(a["contradicted"] / n["altered"], 4),
        "altered_review": round(a["uncertain"] / n["altered"], 4),
        "altered_missed": round(a["supported"] / n["altered"], 4),
        "other_unsupported": round(f["unsupported"] / n["other_filing"], 4),
        "n": n,
        "altered_caught_by_type": {},
    }


def by_type(outs: list[dict], policy: dict) -> dict:
    c, n = Counter(), Counter()
    for o in outs:
        if o["label"] == "Contradicted":
            n[o["type"]] += 1
            c[o["type"]] += decide(o, policy) == "contradicted"
    return {k: round(c[k] / n[k], 3) for k in sorted(n)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val")
    ap.add_argument("--pages", type=int, default=120)
    ap.add_argument("--seed", type=int, default=config.SEED)
    ap.add_argument("--grid", action="store_true", help="compare retrieval settings and fusion policies")
    ap.add_argument("--top-k", type=int, default=config.TOP_K)
    ap.add_argument("--mode", default=config.RETRIEVAL_MODE)
    ap.add_argument("--tau", type=float, default=config.FUSION_TAU)
    ap.add_argument("--weak", default=config.WEAK_OVERRIDE_POLICY)
    args = ap.parse_args()

    pages = load_pages()
    items = load_items(args.split, args.pages, args.seed)
    if args.grid:
        retrieval = [(k, m) for m in ("dense", "hybrid") for k in (2, 4, 6)]
        policies = [{"tau": t, "weak": w} for w in ("contradicted", "uncertain_if_entailed")
                    for t in (0.5, 0.7, 0.8, 0.9, 0.95)]
    else:
        retrieval = [(args.top_k, args.mode)]
        policies = [{"tau": args.tau, "weak": args.weak}]

    results = []
    for k, mode in retrieval:
        g = Guardrail(top_k=k, retrieval=mode)
        t0 = time.time()
        outs = run_outputs(g, pages, items)
        for pol in policies:
            r = score(outs, pol)
            r.update(top_k=k, mode=mode, **pol, altered_caught_by_type=by_type(outs, pol))
            results.append(r)
            print(f"k={k} {mode:6} tau={pol['tau']:.2f} weak={pol['weak']:22} exact={r['exact']:.3f} "
                  f"true:sup={r['true_supported']:.3f} alarm={r['true_false_alarm']:.3f} review={r['true_review']:.3f} | "
                  f"altered:caught={r['altered_caught']:.3f} missed={r['altered_missed']:.3f} | "
                  f"other:unsup={r['other_unsupported']:.3f}", flush=True)
        print(f"  ({len(outs)} claims, {time.time() - t0:.0f}s)", flush=True)
    name = f"fullpage_{args.split}{'_grid' if args.grid else ''}.json"
    write_json({"split": args.split, "pages": len(items), "results": results}, config.RESULTS_DIR / name)
    print("wrote", config.RESULTS_DIR / name)


if __name__ == "__main__":
    main()
