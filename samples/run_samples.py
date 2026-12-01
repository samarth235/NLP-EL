"""Run the three sample cases against a running guardrail server and print a table.

Start the server first (see samples/README.md), then:

    .venv/bin/python samples/run_samples.py
    .venv/bin/python samples/run_samples.py --url http://localhost:8000 --api-key YOUR_KEY

Only the standard library is used, so it runs from any Python 3.10+.
"""
from __future__ import annotations

import argparse
import json
import mimetypes
import sys
import urllib.error
import urllib.request
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent

CASES = [
    ("1 · pasted text", "1_source_annual_summary.txt", "1_answer.txt", "paste"),
    ("2 · HTML upload (table)", "2_source_income_statement.html", "2_answer.txt", "upload"),
    ("3 · PDF upload", "3_source_quarterly_update.pdf", "3_answer.txt", "upload"),
]


def request(url: str, key: str | None, data: bytes | None = None, ctype: str | None = None) -> dict:
    req = urllib.request.Request(url, data=data, method="POST" if data is not None else "GET")
    if ctype:
        req.add_header("Content-Type", ctype)
    if key:
        req.add_header("X-API-Key", key)
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        sys.exit(f"{url} -> HTTP {e.code}: {e.read().decode(errors='replace')[:300]}")
    except urllib.error.URLError as e:
        sys.exit(f"Cannot reach {url} ({e.reason}). Is the server running?")


def upload(base: str, key: str | None, path: Path) -> str:
    boundary = uuid.uuid4().hex
    ctype = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    body = (
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{path.name}\"\r\n"
        f"Content-Type: {ctype}\r\n\r\n"
    ).encode() + path.read_bytes() + f"\r\n--{boundary}--\r\n".encode()
    info = request(f"{base}/v1/sources/upload", key, body, f"multipart/form-data; boundary={boundary}")
    return info["source_id"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--api-key", default=None)
    a = ap.parse_args()
    base = a.url.rstrip("/")

    for title, src, ans, mode in CASES:
        answer = (HERE / ans).read_text()
        payload = {"response": answer, "sources": [], "source_ids": []}
        if mode == "paste":
            payload["sources"] = [{"text": (HERE / src).read_text()}]
        else:
            payload["source_ids"] = [upload(base, a.api_key, HERE / src)]
        r = request(f"{base}/v1/repair", a.api_key, json.dumps(payload).encode(), "application/json")
        fixes = {c["index"]: c for c in r["claims"]}
        print(f"\n=== Case {title}: {src} ===")
        for c in r["verification"]["claims"]:
            fix = fixes.get(c["index"], {})
            note = ""
            if fix.get("status") == "repaired":
                note = "  fix: " + ", ".join(f"{e['before']} -> {e['after']}" for e in fix["edits"])
            print(f"  {c['status'].upper():13} {c['claim']}{note}")
    print()


if __name__ == "__main__":
    main()
