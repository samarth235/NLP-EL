"""Write data/manifest.json: provenance, licences and SHA-256 of raw and processed data.

    python -m src.data.manifest          # (re)write after download + build_dataset
    python -m src.data.manifest --check  # verify local files against the manifest
"""
from __future__ import annotations

import datetime as dt
import json
import sys

import config
from src.data.download import MANIFEST, REPOS, SOURCES, sha256

NOTES = {
    "finqa": "FinQA (Chen et al., EMNLP 2021). Code repository licensed MIT; earnings-report text originates from FinTabNet / S&P 500 filings.",
    "tatqa": "TAT-QA (Zhu et al., ACL 2021). Repository licensed MIT per GitHub; the authors' README also states CC BY 4.0 for the data. Check both before redistribution.",
    "ragtruth": "RAGTruth (Niu et al., ACL 2024). Repository licensed MIT. Used only for evaluation; its test split is never used for training or tuning.",
    "halueval": "HaluEval (Li et al., EMNLP 2023). Repository licensed MIT. QA subset used only for evaluation.",
}


def build() -> dict:
    raw = {}
    for name, files in SOURCES.items():
        repo, commit, lic = REPOS[name]
        entry = {"repo": f"https://github.com/{repo}", "commit": commit, "repo_license": lic,
                 "notes": NOTES[name], "files": {}}
        for rel, url in files.items():
            p = config.RAW_DIR / rel
            entry["files"][rel] = {"url": url, "sha256": sha256(p) if p.exists() else None,
                                   "bytes": p.stat().st_size if p.exists() else None}
        raw[name] = entry
    processed = {}
    for split in ("train", "val", "test"):
        p = config.PROCESSED_DIR / f"{split}.jsonl"
        if p.exists():
            n = sum(1 for _ in open(p, encoding="utf-8"))
            processed[f"{split}.jsonl"] = {"sha256": sha256(p), "rows": n}
    return {
        "generated": dt.date.today().isoformat(),
        "builder": "python -m src.data.build_dataset (seed %d, split by document %s)" % (config.SEED, config.SPLIT_RATIOS),
        "label_order": config.LABELS,
        "raw": raw,
        "processed": processed,
    }


def check() -> bool:
    want = json.loads(MANIFEST.read_text())
    ok = True
    for _name, d in want["raw"].items():
        for rel, info in d["files"].items():
            p = config.RAW_DIR / rel
            got = sha256(p) if p.exists() else None
            if got != info["sha256"]:
                print(f"[MISMATCH] raw/{rel}"); ok = False
    for rel, info in want.get("processed", {}).items():
        p = config.PROCESSED_DIR / rel
        got = sha256(p) if p.exists() else None
        if got != info["sha256"]:
            print(f"[MISMATCH] processed/{rel}"); ok = False
    print("all data files match the manifest" if ok else "data differs from the manifest")
    return ok


if __name__ == "__main__":
    if "--check" in sys.argv:
        sys.exit(0 if check() else 1)
    new = build()
    if MANIFEST.exists():  # keep hand-written provenance notes
        old = json.loads(MANIFEST.read_text())
        for k in ("processed_note", "processed_rebuild_current_code"):
            if k in old:
                new[k] = old[k]
    MANIFEST.write_text(json.dumps(new, indent=2) + "\n")
    print(f"wrote {MANIFEST}")
