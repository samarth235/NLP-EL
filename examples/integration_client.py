"""How an upstream RAG application calls the guardrail before showing an answer.

    GUARDRAIL_URL=http://127.0.0.1:8000 GUARDRAIL_KEY=... python examples/integration_client.py

Policy shown here (adapt to your risk appetite):
* every claim supported            -> show the answer
* contradicted claims with a verified repair -> show the repaired answer, marked as corrected,
  after a reviewer approves (or auto-approve in low-risk settings)
* anything else flagged            -> withhold / route to human review with the evidence
"""
from __future__ import annotations

import json
import os
import urllib.request

URL = os.environ.get("GUARDRAIL_URL", "http://127.0.0.1:8000")
KEY = os.environ.get("GUARDRAIL_KEY", "")


def call(path: str, body: dict) -> dict:
    req = urllib.request.Request(URL + path, data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json", **({"X-API-Key": KEY} if KEY else {})})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read())


def guarded_answer(llm_answer: str, source_text: str, auto_approve: bool = False) -> dict:
    r = call("/v1/repair", {"response": llm_answer, "sources": [{"text": source_text}]})
    statuses = {c["status"] for c in r["verification"]["claims"]}
    if statuses <= {"supported"}:
        return {"action": "show", "text": llm_answer}
    fixable = [c["index"] for c in r["claims"] if c["status"] == "repaired"]
    open_issues = [c for c in r["verification"]["claims"]
                   if c["status"] != "supported" and c["index"] not in fixable]
    if fixable and not open_issues and auto_approve:
        d = call(f"/v1/repair/{r['repair_id']}/decision", {"approve": fixable, "reviewer": "auto"})
        return {"action": "show_corrected", "text": d["final_text"], "diff": r["diff"]}
    return {"action": "review", "repair_id": r["repair_id"], "proposed": r["proposed"],
            "issues": [{"claim": c["claim"], "status": c["status"], "reasons": c["reasons"],
                        "evidence": [e["text"] for e in c["evidence"]]} for c in r["verification"]["claims"]
                       if c["status"] != "supported"]}


if __name__ == "__main__":
    src = open(os.path.join(os.path.dirname(__file__), "source_10k_excerpt.txt"), encoding="utf-8").read()
    ans = open(os.path.join(os.path.dirname(__file__), "llm_summary.txt"), encoding="utf-8").read()
    print(json.dumps(guarded_answer(ans, src), indent=2))
