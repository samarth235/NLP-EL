"""Build test cases from real FinQA filing pages (held-out test split) and optionally score them.

FinQA pages are real excerpts of S&P 500 annual reports (10-Ks). The claims come from our
test split (data/processed/test.jsonl), which the model never saw in training: some are true,
some were deliberately altered (magnitude, unit/scale, period, entity, negation), some are not
covered by the page. Each claim therefore has a gold answer.

    # write 10 cases to samples/real/
    .venv/bin/python samples/make_real_samples.py --n 10

    # also send them to the running server and score against the gold labels
    .venv/bin/python samples/make_real_samples.py --n 30 --run

Needs data/raw/finqa/test.json and data/processed/test.jsonl (python -m src.data.download and
python -m src.data.build_dataset recreate them).
"""
from __future__ import annotations

import argparse
import html
import json
import random
import re
import sys
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
RAW = ROOT / "data" / "raw" / "finqa" / "test.json"
PAIRS = ROOT / "data" / "processed" / "test.jsonl"
GOLD_STATUS = {"Entailed": "supported", "Contradicted": "contradicted", "Neutral": "unsupported"}


def slug(filename: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", filename.replace(".pdf", "")).strip("_")


def page_title(filename: str) -> str:
    ticker, year, page = filename.replace(".pdf", "").split("/")
    return f"{ticker} annual report {year}, {page.replace('_', ' ')} (FinQA)"


def page_text(page: dict) -> str:
    """Paragraphs, then each table row as 'row: column = value; ...' (the training format)."""
    from eval.eval_fullpage import page_text as _pt
    return _pt(page)


def page_html(page: dict, title: str) -> str:
    esc = html.escape
    rows = "".join(
        "<tr>" + "".join(f"<{'th' if i == 0 else 'td'}>{esc(c)}</{'th' if i == 0 else 'td'}>" for c in r) + "</tr>"
        for i, r in enumerate(page["table"])
    )
    paras = lambda xs: "".join(f"<p>{esc(x)}</p>" for x in xs if x.strip() and x.strip() != ".")  # noqa: E731
    return (f"<!doctype html><html><head><meta charset='utf-8'><title>{esc(title)}</title></head><body>"
            f"<h1>{esc(title)}</h1>{paras(page['pre_text'])}<table border='1'>{rows}</table>"
            f"{paras(page['post_text'])}</body></html>\n")


def pick_claims(pairs: list[dict], foreign: list[dict], rng: random.Random) -> list[dict]:
    """Up to 2 true and 3 altered claims (different kinds) about this page, at most one claim
    per question so an answer never states both a fact and its altered copy, plus one true
    claim taken from a different filing, which this page does not cover."""
    by = defaultdict(list)
    for p in pairs:
        by[p["label"]].append(p)
    for v in by.values():
        rng.shuffle(v)
    used, chosen, kinds = set(), [], set()
    for p in by["Entailed"]:
        if len(chosen) < 2 and p["qid"] not in used:
            chosen.append(p)
            used.add(p["qid"])
    for p in by["Contradicted"]:
        if len(kinds) < 3 and p["perturbation_type"] not in kinds and p["qid"] not in used:
            chosen.append(p)
            kinds.add(p["perturbation_type"])
            used.add(p["qid"])
    other = dict(rng.choice(foreign))
    other.update(label="Neutral", perturbation_type="neutral", perturbation_subtype="other filing")
    chosen.append(other)
    rng.shuffle(chosen)
    return chosen


def sentence(claim: str) -> str:
    c = claim.strip()
    return c if c.endswith((".", "!", "?")) else c + "."


def build(n: int, seed: int, out: Path) -> list[dict]:
    if not RAW.exists() or not PAIRS.exists():
        sys.exit(f"Missing {RAW} or {PAIRS}. Run: python -m src.data.download && python -m src.data.build_dataset")
    pages = {p["filename"]: p for p in json.loads(RAW.read_text())}
    pairs = defaultdict(list)
    for line in PAIRS.read_text().splitlines():
        r = json.loads(line)
        if r["source"] == "finqa" and r["doc_id"] in pages:
            pairs[r["doc_id"]].append(r)
    rng = random.Random(seed)
    docs = sorted(d for d, ps in pairs.items() if len({p["label"] for p in ps}) == 3)
    rng.shuffle(docs)
    out.mkdir(parents=True, exist_ok=True)
    cases = []
    for doc in docs[:n]:
        foreign = [p for d in docs if d != doc for p in pairs[d] if p["label"] == "Entailed"]
        claims = pick_claims(pairs[doc], foreign, rng)
        title = page_title(doc)
        name = slug(doc)
        answer = " ".join(sentence(c["claim"]) for c in claims)
        (out / f"{name}_source.txt").write_text(title + "\n\n" + page_text(pages[doc]) + "\n")
        (out / f"{name}_source.html").write_text(page_html(pages[doc], title))
        (out / f"{name}_answer.txt").write_text(answer + "\n")
        cases.append({"name": name, "title": title, "answer": answer, "claims": [
            {"claim": sentence(c["claim"]), "gold": c["label"], "expected_status": GOLD_STATUS[c["label"]],
             "alteration": c["perturbation_type"], "kind": c.get("perturbation_subtype")} for c in claims]})
    lines = ["# Answer key for the real FinQA test cases", "",
             "Each source is a real 10-K page from the FinQA test split. Each answer mixes true claims,",
             "deliberately altered claims and claims the page does not cover. Expected UI status:",
             "Entailed = Supported, Contradicted = Contradicted, Neutral = Unsupported.", ""]
    for c in cases:
        lines += [f"## {c['title']}", "", f"Source: `{c['name']}_source.txt` (paste) or `{c['name']}_source.html` (upload)  ",
                  f"Answer: `{c['name']}_answer.txt`", "", "| Claim | Expected | What was changed |", "| --- | --- | --- |"]
        for k in c["claims"]:
            what = "nothing (true)" if k["gold"] == "Entailed" else (
                "not in this page" if k["gold"] == "Neutral" else f"{k['alteration']} ({k['kind']})")
            lines.append(f"| {k['claim'].replace('|', '/')} | {k['expected_status'].capitalize()} | {what} |")
        lines.append("")
    (out / "ANSWER_KEY.md").write_text("\n".join(lines))
    (out / "cases.json").write_text(json.dumps(cases, indent=1))
    return cases


def post(url: str, key: str | None, payload: dict) -> dict:
    req = urllib.request.Request(url, json.dumps(payload).encode(), {"Content-Type": "application/json"})
    if key:
        req.add_header("X-API-Key", key)
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        sys.exit(f"HTTP {e.code}: {e.read().decode(errors='replace')[:300]}")
    except urllib.error.URLError as e:
        sys.exit(f"Cannot reach {url} ({e.reason}). Start the server first.")


def run(cases: list[dict], out: Path, base: str, key: str | None) -> None:
    total, hits, per = 0, 0, defaultdict(Counter)
    for c in cases:
        src = (out / f"{c['name']}_source.txt").read_text()
        v = post(f"{base}/v1/verify", key, {"response": c["answer"], "sources": [{"text": src, "title": c["title"]}]})
        got = v["claims"]
        print(f"\n=== {c['title']} ===")
        if len(got) != len(c["claims"]):
            print(f"  (answer was split into {len(got)} claims, expected {len(c['claims'])}; matching by text)")
        for k in c["claims"]:
            m = next((g for g in got if g["claim"].rstrip(".").lower() in k["claim"].lower()
                      or k["claim"].rstrip(".").lower() in g["claim"].lower()), None)
            status = m["status"] if m else "missing"
            status = "unsupported" if status == "no_evidence" else status
            ok = status == k["expected_status"]
            group = "true" if k["gold"] == "Entailed" else ("not covered" if k["gold"] == "Neutral" else k["alteration"])
            per[group][status] += 1
            total += 1
            hits += ok
            print(f"  {'OK ' if ok else 'XX '} expected {k['expected_status']:12} got {status:12} {k['claim'][:90]}")
    print(f"\nExact status match: {hits}/{total} = {hits / max(total, 1):.1%}")
    print("\nBreakdown (what kind of claim -> what the guardrail said):")
    for g, cnt in sorted(per.items()):
        print(f"  {g:12} " + ", ".join(f"{s} {n}" for s, n in cnt.most_common()))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=10, help="number of filing pages")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", type=Path, default=HERE / "real")
    ap.add_argument("--run", action="store_true", help="send cases to the server and score them")
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--api-key", default=None)
    a = ap.parse_args()
    cases = build(a.n, a.seed, a.out)
    print(f"Wrote {len(cases)} cases to {a.out} (see ANSWER_KEY.md)")
    if a.run:
        run(cases, a.out, a.url.rstrip("/"), a.api_key)


if __name__ == "__main__":
    main()
