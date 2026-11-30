"""Download raw datasets into data/raw/.

Usage:  python -m src.data.download [finqa tatqa ragtruth halueval]
"""
from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

import config

SOURCES = {
    "finqa": {
        f"finqa/{s}.json": f"https://raw.githubusercontent.com/czyssrs/FinQA/main/dataset/{s}.json"
        for s in ("train", "dev", "test")
    },
    "tatqa": {
        "tatqa/train.json": "https://raw.githubusercontent.com/NExTplusplus/TAT-QA/master/dataset_raw/tatqa_dataset_train.json",
        "tatqa/dev.json": "https://raw.githubusercontent.com/NExTplusplus/TAT-QA/master/dataset_raw/tatqa_dataset_dev.json",
        "tatqa/test_gold.json": "https://raw.githubusercontent.com/NExTplusplus/TAT-QA/master/dataset_raw/tatqa_dataset_test_gold.json",
    },
    "ragtruth": {
        "ragtruth/response.jsonl": "https://raw.githubusercontent.com/ParticleMedia/RAGTruth/main/dataset/response.jsonl",
        "ragtruth/source_info.jsonl": "https://raw.githubusercontent.com/ParticleMedia/RAGTruth/main/dataset/source_info.jsonl",
    },
    "halueval": {
        "halueval/qa_data.json": "https://raw.githubusercontent.com/RUCAIBox/HaluEval/main/data/qa_data.json",
    },
}


def download(name: str) -> None:
    for rel, url in SOURCES[name].items():
        dest = config.RAW_DIR / rel
        if dest.exists() and dest.stat().st_size > 0:
            print(f"[skip] {rel} ({dest.stat().st_size/1e6:.1f} MB)")
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        print(f"[get ] {url}")
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "fin-nli-guardrail-research"})
            with urllib.request.urlopen(req, timeout=120) as r, open(dest, "wb") as f:
                f.write(r.read())
            print(f"[ ok ] {rel} ({dest.stat().st_size/1e6:.1f} MB)")
        except Exception as e:  # noqa: BLE001
            if dest.exists():
                dest.unlink()
            print(f"[FAIL] {rel}: {e}")


if __name__ == "__main__":
    names = sys.argv[1:] or list(SOURCES)
    for n in names:
        download(n)
