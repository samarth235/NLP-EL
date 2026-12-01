"""Download raw datasets into data/raw/, pinned to upstream commits and checked by SHA-256.

Usage:  python -m src.data.download [finqa tatqa ragtruth halueval] [--no-verify]

Every file is fetched from a fixed upstream commit (not a moving branch) and its
SHA-256 is compared with the value recorded in ``data/manifest.json``. A mismatch is an
error: delete the file and investigate before building datasets from it.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
import urllib.request

import config

REPOS = {
    # name: (GitHub repo, pinned commit, licence of the repository as reported by GitHub)
    "finqa": ("czyssrs/FinQA", "0f16e2867befa6840783e58be38c9efb9229d742", "MIT"),
    "tatqa": ("NExTplusplus/TAT-QA", "870accc41953dcde885aabeb963d94aabdc0fbc3", "MIT"),
    "ragtruth": ("ParticleMedia/RAGTruth", "c103204b9ce28d6bbad859304bf30de72b8ed8fe", "MIT"),
    "halueval": ("RUCAIBox/HaluEval", "b7253db3cdaa0ab2c382f92b26b390109174f77e", "MIT"),
}
_FILES = {
    "finqa": {f"finqa/{s}.json": f"dataset/{s}.json" for s in ("train", "dev", "test")},
    "tatqa": {
        "tatqa/train.json": "dataset_raw/tatqa_dataset_train.json",
        "tatqa/dev.json": "dataset_raw/tatqa_dataset_dev.json",
        "tatqa/test_gold.json": "dataset_raw/tatqa_dataset_test_gold.json",
    },
    "ragtruth": {
        "ragtruth/response.jsonl": "dataset/response.jsonl",
        "ragtruth/source_info.jsonl": "dataset/source_info.jsonl",
    },
    "halueval": {"halueval/qa_data.json": "data/qa_data.json"},
}
SOURCES = {
    name: {rel: f"https://raw.githubusercontent.com/{REPOS[name][0]}/{REPOS[name][1]}/{path}"
           for rel, path in files.items()}
    for name, files in _FILES.items()
}
MANIFEST = config.DATA_DIR / "manifest.json"


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def expected_hashes() -> dict:
    if not MANIFEST.exists():
        return {}
    m = json.loads(MANIFEST.read_text())
    return {rel: info["sha256"] for d in m["raw"].values() for rel, info in d["files"].items()}


def _fetch(url: str, dest, retries: int = 3) -> None:
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "fin-nli-guardrail-research"})
            with urllib.request.urlopen(req, timeout=120) as r, open(dest, "wb") as f:
                f.write(r.read())
            return
        except Exception:  # noqa: BLE001
            if dest.exists():
                dest.unlink()
            if attempt == retries:
                raise
            time.sleep(2 ** attempt)


def download(name: str, verify: bool = True) -> bool:
    ok = True
    hashes = expected_hashes() if verify else {}
    for rel, url in SOURCES[name].items():
        dest = config.RAW_DIR / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not (dest.exists() and dest.stat().st_size > 0):
            print(f"[get ] {url}")
            try:
                _fetch(url, dest)
            except Exception as e:  # noqa: BLE001
                print(f"[FAIL] {rel}: {e}")
                ok = False
                continue
        want = hashes.get(rel)
        if want:
            got = sha256(dest)
            if got != want:
                print(f"[HASH] {rel}: expected {want[:12]}..., got {got[:12]}... (delete it and re-download)")
                ok = False
                continue
        print(f"[ ok ] {rel} ({dest.stat().st_size/1e6:.1f} MB){' sha256 verified' if want else ''}")
    return ok


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    verify = "--no-verify" not in sys.argv
    results = [download(n, verify) for n in (args or list(SOURCES))]
    sys.exit(0 if all(results) else 1)
