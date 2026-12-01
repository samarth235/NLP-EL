"""Build claim/evidence pairs (Entailed / Contradicted / Neutral) from FinQA + TAT-QA.

Output: data/processed/{train,val,test}.jsonl with fields
    claim, evidence, label, perturbation_type, perturbation_subtype, doc_id, source, qid

Usage: python -m src.data.build_dataset [--max-per-source N]
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict

import config
from src.common.io import write_json, write_jsonl
from src.data.claims import (
    finqa_answer,
    format_answer,
    linearize_table,
    question_to_claim,
    table_rows_with_labels,
)
from src.data.perturb import PERTURBATIONS, perturb

MAX_EVIDENCE_CHARS = 1200


# ---------------------------------------------------------------------------
# Loaders -> unified "true claim" records
# ---------------------------------------------------------------------------

def load_finqa() -> list[dict]:
    recs = []
    for split in ("train", "dev", "test"):
        path = config.RAW_DIR / "finqa" / f"{split}.json"
        if not path.exists():
            continue
        for ex in json.load(open(path)):
            qa = ex["qa"]
            ans = finqa_answer(qa)
            if not ans:
                continue
            claim = question_to_claim(qa["question"], ans)
            if not claim:
                continue
            gold = qa.get("gold_inds") or {}
            evidence = " ".join(gold.values()).strip()
            if not evidence:
                continue
            table_rows = table_rows_with_labels(ex.get("table") or [])
            recs.append({
                "qid": ex["id"], "doc_id": ex["filename"], "source": "finqa",
                "company": ex["filename"].split("/")[0],
                "claim": claim, "evidence": evidence[:MAX_EVIDENCE_CHARS],
                "gold_keys": sorted(gold.keys()), "table_rows": table_rows,
            })
    return recs


def _tatqa_evidence(doc: dict, q: dict) -> str:
    paras = {p["uid"]: p["text"] for p in doc["paragraphs"]}
    parts = [paras[u] for u in q.get("rel_paragraphs", []) if u in paras]
    # rel_paragraphs are 1-based order indices in some releases
    if not parts and q.get("rel_paragraphs"):
        by_order = {str(p["order"]): p["text"] for p in doc["paragraphs"]}
        parts = [by_order[str(u)] for u in q["rel_paragraphs"] if str(u) in by_order]
    if q.get("answer_from") in ("table", "table-text"):
        rows = linearize_table(doc["table"]["table"])
        ans = q["answer"] if isinstance(q["answer"], list) else [q["answer"]]
        needles = {str(a).replace(",", "").strip() for a in ans}
        needles |= set(__import__("re").findall(r"\d[\d,]*\.?\d*", q.get("derivation", "")))
        needles = {n.replace(",", "") for n in needles if n}
        hit = [r for r in rows if any(n and n in r.replace(",", "") for n in needles)]
        parts = (hit or rows[:8]) + parts
    return " ".join(parts).strip()


def load_tatqa() -> list[dict]:
    recs = []
    for split in ("train", "dev", "test_gold"):
        path = config.RAW_DIR / "tatqa" / f"{split}.json"
        if not path.exists():
            continue
        for doc in json.load(open(path)):
            doc_id = "tatqa/" + doc["table"]["uid"]
            table_rows = table_rows_with_labels(doc["table"]["table"])
            for q in doc["questions"]:
                if q.get("answer_type") == "count":
                    continue
                ans = format_answer(q["answer"], q.get("scale", ""))
                if not ans:
                    continue
                claim = question_to_claim(q["question"], ans)
                if not claim:
                    continue
                evidence = _tatqa_evidence(doc, q)
                if not evidence:
                    continue
                # real tables state their unit once in a caption; TAT-QA keeps it as
                # question metadata, so restore it as a caption on table evidence
                sc = q.get("scale", "")
                if sc in ("thousand", "million", "billion") and q.get("answer_from") != "text" \
                        and f"in {sc}" not in evidence.lower():
                    evidence = f"(in {sc}s) " + evidence
                recs.append({
                    "qid": q["uid"], "doc_id": doc_id, "source": "tatqa", "company": doc_id,
                    "claim": claim, "evidence": evidence[:MAX_EVIDENCE_CHARS],
                    "gold_keys": sorted(map(str, q.get("rel_paragraphs", []))) + [q.get("answer_from", "")],
                    "table_rows": table_rows, "scale": q.get("scale", ""),
                })
    return recs


# ---------------------------------------------------------------------------
# Pair construction
# ---------------------------------------------------------------------------

def split_by_doc(recs: list[dict], rng: random.Random) -> dict[str, str]:
    docs = sorted({r["doc_id"] for r in recs})
    rng.shuffle(docs)
    n = len(docs)
    a = int(n * config.SPLIT_RATIOS[0])
    b = a + int(n * config.SPLIT_RATIOS[1])
    return {d: ("train" if i < a else "val" if i < b else "test") for i, d in enumerate(docs)}


def build_pairs(recs: list[dict], rng: random.Random) -> list[dict]:
    by_doc = defaultdict(list)
    for r in recs:
        by_doc[r["doc_id"]].append(r)
    by_source = defaultdict(list)
    for r in recs:
        by_source[r["source"]].append(r)

    type_counts = Counter()
    out = []
    for r in recs:
        base = {"doc_id": r["doc_id"], "source": r["source"], "qid": r["qid"]}
        out.append({**base, "claim": r["claim"], "evidence": r["evidence"], "label": "Entailed",
                    "perturbation_type": "none", "perturbation_subtype": "none"})

        ctx = {"evidence": r["evidence"], "table_rows": r["table_rows"]}
        for _ in range(config.NEG_PER_POSITIVE):
            # try the least-used perturbation types first to keep classes balanced
            order = sorted(PERTURBATIONS, key=lambda k: (type_counts[k], rng.random()))
            res = perturb(r["claim"], ctx, rng, prefer=order)
            if res:
                new_claim, new_ev, ptype, sub = res
                type_counts[ptype] += 1
                out.append({**base, "claim": new_claim, "evidence": new_ev or r["evidence"],
                            "label": "Contradicted", "perturbation_type": ptype, "perturbation_subtype": sub})

        for _k in range(config.NEUTRAL_PER_POSITIVE):
            # half "hard" neutrals: same document, different (disjoint) evidence
            same = [o for o in by_doc[r["doc_id"]] if o["qid"] != r["qid"]
                    and not set(o["gold_keys"]) & set(r["gold_keys"]) and o["evidence"] != r["evidence"]]
            if same and rng.random() < 0.5:
                o, sub = rng.choice(same), "same_doc"
            else:
                pool = by_source[r["source"]]
                o = pool[rng.randrange(len(pool))]
                tries = 0
                while o["company"] == r["company"] and tries < 10:
                    o, tries = pool[rng.randrange(len(pool))], tries + 1
                sub = "other_doc"
            out.append({**base, "claim": o["claim"], "evidence": r["evidence"], "label": "Neutral",
                        "perturbation_type": "neutral", "perturbation_subtype": sub})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-per-source", type=int, default=None)
    args = ap.parse_args()
    config.set_seed()
    rng = random.Random(config.SEED)

    recs = []
    for name, loader in (("finqa", load_finqa), ("tatqa", load_tatqa)):
        rs = loader()
        if args.max_per_source:
            rng.shuffle(rs)
            rs = rs[: args.max_per_source]
        print(f"{name}: {len(rs)} true claims")
        recs += rs

    doc_split = split_by_doc(recs, rng)
    pairs = build_pairs(recs, rng)
    splits = defaultdict(list)
    for p in pairs:
        splits[doc_split[p["doc_id"]]].append(p)

    stats = {}
    for s in ("train", "val", "test"):
        rows = splits[s]
        rng.shuffle(rows)
        write_jsonl(rows, config.PROCESSED_DIR / f"{s}.jsonl")
        stats[s] = {
            "n": len(rows),
            "docs": len({r["doc_id"] for r in rows}),
            "labels": Counter(r["label"] for r in rows),
            "perturbation_type": Counter(r["perturbation_type"] for r in rows),
            "source": Counter(r["source"] for r in rows),
        }
        print(s, json.dumps(stats[s]))
    # leakage check
    tr = {r["doc_id"] for r in splits["train"]}
    te = {r["doc_id"] for r in splits["test"]}
    assert not tr & te, "document leakage between train and test"
    write_json(stats, config.PROCESSED_DIR / "stats.json")


if __name__ == "__main__":
    main()
