"""HTTP API contract tests (symbolic-only guardrail + BM25 retrieval, no model download)."""
import io

import pytest
from fastapi.testclient import TestClient

from src.api.app import create_app
from src.api.settings import Settings

KEY_A, KEY_B = "a" * 32, "b" * 32
SOURCE = ("Total revenue was $120.5 million in 2022 compared to $100.0 million in 2021. "
          "Operating margin rose to 14.2% in 2022.")


def _guard(_settings):
    from src.pipeline.pipeline import Guardrail

    return Guardrail(use_nli=False, retrieval="bm25")


@pytest.fixture()
def client(tmp_path):
    s = Settings(api_keys={KEY_A: "tenant-a", KEY_B: "tenant-b"}, allow_anonymous=False,
                 rate_limit_per_min=1000, audit_path=str(tmp_path / "audit.jsonl"))
    app = create_app(s, guardrail_factory=_guard)
    with TestClient(app) as c:
        import time
        for _ in range(200):  # model loads in a background thread
            if c.get("/health/ready").status_code == 200:
                break
            time.sleep(0.05)
        c.audit = tmp_path / "audit.jsonl"
        yield c


H = {"X-API-Key": KEY_A}


def test_health_and_auth(client):
    assert client.get("/health/live").json() == {"status": "ok"}
    assert client.get("/health/ready").status_code == 200
    assert client.post("/v1/verify", json={"response": "x", "sources": [{"text": "y"}]}).status_code == 401
    assert client.post("/v1/verify", headers={"X-API-Key": "wrong" * 8},
                       json={"response": "x", "sources": [{"text": "y"}]}).status_code == 401
    assert client.get("/v1/models", headers=H).json()["pipeline"]["retrieval"] == "bm25"


def test_verify_returns_claims_with_offsets_and_citations(client):
    resp = "Revenue was $120.5 billion in 2022. Operating margin rose to 14.2% in 2022."
    r = client.post("/v1/verify", headers=H, json={"response": resp, "sources": [{"text": SOURCE}]})
    assert r.status_code == 200, r.text
    body = r.json()
    assert r.headers["X-Request-ID"] == body["request_id"]
    assert body["n_claims"] == 2
    first = body["claims"][0]
    assert resp[first["start"]:first["end"]].startswith("Revenue was $120.5 billion")
    assert first["status"] == "contradicted"
    ev = first["evidence"][0]
    assert ev["kind"] == "sentence" and SOURCE[ev["start"]:ev["end"]] == ev["text"]
    assert body["claims"][1]["status"] == "supported"


def test_validation_errors(client):
    assert client.post("/v1/verify", headers=H, json={"response": "x"}).status_code == 422          # no sources
    assert client.post("/v1/verify", headers=H, json={"response": "", "sources": [{"text": "a"}]}).status_code == 422
    assert client.post("/v1/verify", headers=H, json={"response": "x", "sources": [{"text": "a"}], "bogus": 1}).status_code == 422
    assert client.post("/v1/verify", headers=H, json={"response": "x" * 20001, "sources": [{"text": "a"}]}).status_code == 413
    assert client.post("/v1/verify", headers=H, json={"response": "x", "source_ids": ["nope"]}).status_code == 404


def test_sources_are_tenant_isolated(client):
    sid = client.post("/v1/sources", headers=H, json={"text": SOURCE, "title": "10-K"}).json()["source_id"]
    assert client.get(f"/v1/sources/{sid}", headers=H).status_code == 200
    assert client.get(f"/v1/sources/{sid}", headers={"X-API-Key": KEY_B}).status_code == 404
    r = client.post("/v1/verify", headers={"X-API-Key": KEY_B}, json={"response": "Revenue was $1.", "source_ids": [sid]})
    assert r.status_code == 404
    assert client.delete(f"/v1/sources/{sid}", headers=H).status_code == 200
    assert client.get(f"/v1/sources/{sid}", headers=H).status_code == 404


def test_extract_answer_from_files(client):
    ans = "Revenue was $120.5 million in 2022. Operating margin rose to 14.2% in 2022."
    r = client.post("/v1/answers/extract", headers=H, files={"file": ("a.txt", io.BytesIO(ans.encode()), "text/plain")})
    assert r.status_code == 200, r.text
    assert r.json()["text"] == ans and r.json()["format"] == "text"
    html = f"<html><body><p>{ans}</p></body></html>".encode()
    r = client.post("/v1/answers/extract", headers=H, files={"file": ("a.html", io.BytesIO(html), "text/html")})
    assert r.status_code == 200 and "14.2%" in r.json()["text"] and r.json()["format"] == "html"
    r = client.post("/v1/answers/extract", headers=H, files={"file": ("x.bin", io.BytesIO(b"\x00\x01" * 100), "application/octet-stream")})
    assert r.status_code == 415
    r = client.post("/v1/answers/extract", headers=H, files={"file": ("e.txt", io.BytesIO(b"   "), "text/plain")})
    assert r.status_code == 422
    r = client.post("/v1/answers/extract", files={"file": ("a.txt", io.BytesIO(ans.encode()), "text/plain")})
    assert r.status_code == 401


def test_upload_text_and_reject_binary(client):
    r = client.post("/v1/sources/upload", headers=H, files={"file": ("f.txt", io.BytesIO(SOURCE.encode()), "text/plain")})
    assert r.status_code == 200 and r.json()["format"] == "text"
    r = client.post("/v1/sources/upload", headers=H, files={"file": ("x.bin", io.BytesIO(b"\x00\x01\x02" * 100), "application/octet-stream")})
    assert r.status_code == 415


def test_repair_requires_approval(client):
    resp = "Revenue was $120.5 billion in 2022. Operating margin rose to 14.2% in 2022."
    r = client.post("/v1/repair", headers=H, json={"response": resp, "sources": [{"text": SOURCE}]})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["approval_required"] and body["original"] == resp
    assert body["proposed"] == "Revenue was $120.5 million in 2022. Operating margin rose to 14.2% in 2022."
    assert [c["status"] for c in body["claims"]] == ["repaired", "unchanged"]
    rid = body["repair_id"]
    # rejecting everything keeps the original
    d = client.post(f"/v1/repair/{rid}/decision", headers=H, json={"reject": [0]}).json()
    assert d["final_text"] == resp
    d = client.post(f"/v1/repair/{rid}/decision", headers=H, json={"approve": [0], "reviewer": "qa"}).json()
    assert d["final_text"] == body["proposed"] and d["applied"] == [0]
    assert client.post(f"/v1/repair/{rid}/decision", headers=H, json={"approve": [1]}).status_code == 422
    assert client.post(f"/v1/repair/{rid}/decision", headers={"X-API-Key": KEY_B}, json={"approve": [0]}).status_code == 404
    # audit trail has hashes and decisions, never the raw response text
    log = client.audit.read_text()
    assert "repair_proposed" in log and "repair_decision" in log and resp not in log


def test_flan_generator_must_be_enabled(client):
    r = client.post("/v1/repair", headers=H, json={"response": "Revenue was $1.", "sources": [{"text": SOURCE}],
                                                   "generator": "flan-t5"})
    assert r.status_code == 422


def test_rate_limit(tmp_path):
    s = Settings(api_keys={KEY_A: "a"}, rate_limit_per_min=2, audit_path=str(tmp_path / "a.jsonl"), load_models=False)
    with TestClient(create_app(s, guardrail_factory=_guard)) as c:
        codes = [c.post("/v1/sources", headers=H, json={"text": "x"}).status_code for _ in range(3)]
    assert codes[:2] == [200, 200] and codes[2] == 429


def test_not_ready_returns_503(tmp_path):
    s = Settings(api_keys={KEY_A: "a"}, audit_path=str(tmp_path / "a.jsonl"), load_models=False)
    with TestClient(create_app(s, guardrail_factory=_guard)) as c:
        assert c.get("/health/ready").status_code == 503
        assert c.post("/v1/verify", headers=H, json={"response": "x", "sources": [{"text": "y"}]}).status_code == 503


def test_config_requires_keys_or_explicit_anonymous(tmp_path):
    with pytest.raises(ValueError):
        create_app(Settings(api_keys={}, allow_anonymous=False, audit_path=str(tmp_path / "a.jsonl")))


def test_metrics_and_ui(client):
    client.get("/health/live")
    assert "guardrail_requests_total" in client.get("/metrics").text
    assert "Claim Ledger" in client.get("/").text


def test_body_size_limit(tmp_path):
    s = Settings(api_keys={KEY_A: "a"}, max_body_bytes=100, audit_path=str(tmp_path / "a.jsonl"), load_models=False)
    with TestClient(create_app(s, guardrail_factory=_guard)) as c:
        assert c.post("/v1/sources", headers=H, json={"text": "x" * 500}).status_code == 413
