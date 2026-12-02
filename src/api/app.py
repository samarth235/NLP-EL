"""HTTP API for the guardrail.

Run locally:
    GUARDRAIL_ALLOW_ANONYMOUS=1 uvicorn src.api.app:create_app --factory --port 8000
Production: set GUARDRAIL_API_KEYS (see .env.example) and run the Docker image.

Endpoints (all /v1 routes need ``X-API-Key`` unless anonymous mode is on):
    GET  /health/live            process is up
    GET  /health/ready           models loaded, ready to serve
    GET  /v1/models              model, fusion and version metadata
    POST /v1/sources             store a text/table source -> source_id
    POST /v1/sources/upload      store an uploaded .txt / .pdf / .html file
    POST /v1/sources/edgar       fetch a SEC filing (10-K / 10-Q) and store it
    GET  /v1/sources/{id}        source metadata;  DELETE removes it
    POST /v1/verify              verify a response against sources
    POST /v1/repair              verify + propose evidence-grounded repairs (not applied)
    POST /v1/repair/{id}/decision approve / reject proposed edits -> final text
    GET  /metrics                Prometheus metrics
    GET  /                       review UI
"""
from __future__ import annotations

import asyncio
import logging
import threading
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Callable

from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse

import config
from src.api.schemas import (
    API_VERSION,
    ClaimOut,
    ClaimRepairOut,
    DecisionIn,
    DecisionOut,
    EdgarIn,
    EvidenceRef,
    ExtractOut,
    RepairIn,
    RepairOut,
    SourceIn,
    SourceInfo,
    VerifyIn,
    VerifyOut,
)
from src.api.settings import Settings
from src.api.support import AuditLog, Auth, Metrics, RateLimiter, TTLStore, configure_logging
from src.sources.parsing import ParseError, doc_id, page_of, parse_bytes

log = logging.getLogger("guardrail.api")
STATIC = Path(__file__).parent / "static"


def _default_factory(settings: Settings):
    from src.pipeline.pipeline import Guardrail

    return Guardrail(threads=settings.nli_threads, neutral_flag_below=settings.neutral_flag_below)


def create_app(settings: Settings | None = None, guardrail_factory: Callable | None = None,
               edgar_factory: Callable | None = None) -> FastAPI:
    settings = settings or Settings()
    settings.validate()
    configure_logging(settings.log_level)
    factory = guardrail_factory or _default_factory
    state = {"guard": None, "error": None, "loaded_at": None}
    auth = Auth(settings.api_keys, settings.allow_anonymous)
    limiter = RateLimiter(settings.rate_limit_per_min)
    sources = TTLStore(settings.max_stored_sources, settings.source_ttl_s)
    repairs = TTLStore(1000, 24 * 3600)
    audit = AuditLog(settings.audit_path, settings.audit_retention_days)
    metrics = Metrics()
    sem = asyncio.Semaphore(settings.max_concurrency)

    def load():
        try:
            guard = factory(settings)
            # spaCy, the embedding model and the ONNX session load lazily on first use, which made
            # the first real request take seconds. Run one tiny check before reporting ready.
            t0 = time.perf_counter()
            try:
                guard.verify("Revenue was $10 million in 2023.", ["Revenue was $10 million in 2023."])
            except Exception:  # noqa: BLE001 - warm-up is best effort; real requests report errors
                log.warning("warm-up check failed", exc_info=True)
            state["guard"] = guard
            state["loaded_at"] = time.time()
            log.info("models loaded", extra={"warmup_ms": round((time.perf_counter() - t0) * 1000)})
        except Exception as e:  # noqa: BLE001
            state["error"] = f"{type(e).__name__}: {e}"
            log.exception("model load failed")

    @asynccontextmanager
    async def lifespan(app):
        if settings.load_models:
            threading.Thread(target=load, daemon=True).start()
        yield

    app = FastAPI(title="Financial claim-verification guardrail", version=API_VERSION, lifespan=lifespan,
                  docs_url="/docs", redoc_url=None)

    # ------------------------------------------------------------------ middleware
    @app.middleware("http")
    async def envelope(request: Request, call_next):
        rid = request.headers.get("X-Request-ID") or uuid.uuid4().hex
        request.state.request_id = rid[:64]
        t0 = time.perf_counter()
        cl = request.headers.get("content-length")
        if cl and cl.isdigit() and int(cl) > settings.max_body_bytes:
            resp = JSONResponse({"detail": f"request body larger than {settings.max_body_bytes} bytes",
                                 "request_id": rid}, status_code=413)
        else:
            try:
                resp = await call_next(request)
            except Exception:  # noqa: BLE001
                log.exception("unhandled error", extra={"request_id": rid})
                resp = JSONResponse({"detail": "internal error", "request_id": rid}, status_code=500)
        ms = (time.perf_counter() - t0) * 1000
        route = request.scope.get("route")
        path = getattr(route, "path", "unmatched")
        metrics.observe(path, resp.status_code, ms)
        resp.headers["X-Request-ID"] = rid
        resp.headers["X-Content-Type-Options"] = "nosniff"
        resp.headers["Cache-Control"] = "no-store"
        log.info("request", extra={"request_id": rid, "path": path, "method": request.method,
                                   "status": resp.status_code, "latency_ms": round(ms, 1),
                                   "tenant": getattr(request.state, "tenant", None)})
        return resp

    # ------------------------------------------------------------------ dependencies
    def tenant(request: Request) -> str:
        t = auth.tenant(request.headers.get("X-API-Key"))
        if t is None:
            raise HTTPException(401, "missing or invalid X-API-Key")
        ok, retry = limiter.allow(t)
        if not ok:
            raise HTTPException(429, "rate limit exceeded", headers={"Retry-After": f"{int(retry) + 1}"})
        request.state.tenant = t
        return t

    def guard():
        if state["guard"] is None:
            raise HTTPException(503, state["error"] or "models are still loading", headers={"Retry-After": "5"})
        return state["guard"]

    async def run(fn, *args):
        try:
            async with sem:
                return await asyncio.wait_for(run_in_threadpool(fn, *args), settings.request_timeout_s)
        except asyncio.TimeoutError as e:
            raise HTTPException(504, "verification timed out") from e

    # ------------------------------------------------------------------ helpers
    def store_doc(t: str, doc: dict, title: str | None = None) -> SourceInfo:
        if len(doc.get("text", "")) > settings.max_source_chars:
            raise HTTPException(413, f"source longer than {settings.max_source_chars:,} characters")
        doc.setdefault("meta", {})
        if title:
            doc["meta"]["title"] = title
        sources.put(t, doc["id"], doc)
        return _info(doc)

    def _info(doc: dict) -> SourceInfo:
        m = doc.get("meta", {})
        return SourceInfo(source_id=doc["id"], title=m.get("title"), format=m.get("format", "text"),
                          chars=len(doc.get("text", "")), n_tables=len(doc.get("tables", [])),
                          sha256=m.get("sha256"), meta={k: v for k, v in m.items() if k not in ("pages",)})

    def gather(t: str, body: VerifyIn) -> list[dict]:
        if len(body.response) > settings.max_response_chars:
            raise HTTPException(413, f"response longer than {settings.max_response_chars:,} characters")
        docs = []
        for _i, s in enumerate(body.sources):
            text = s.text
            docs.append({"id": doc_id(text + str(s.tables), "inline"), "text": text, "tables": s.tables,
                         "meta": {"format": "inline", "title": s.title}})
        for sid in body.source_ids:
            d = sources.get(t, sid)
            if d is None:
                raise HTTPException(404, f"unknown source_id {sid!r}")
            docs.append(d)
        if not docs:
            raise HTTPException(422, "give at least one source (sources or source_ids)")
        if len(docs) > settings.max_sources:
            raise HTTPException(413, f"more than {settings.max_sources} sources")
        if sum(len(d.get("text", "")) for d in docs) > settings.max_source_chars:
            raise HTTPException(413, f"sources longer than {settings.max_source_chars:,} characters in total")
        return docs

    def verify_out(rid: str, g, rep, docs: list[dict]) -> VerifyOut:
        by_id = {d["id"]: d for d in docs}
        claims = []
        for i, c in enumerate(rep.claims):
            refs = []
            for text, ref in zip(c.evidence, c.evidence_refs):
                d = by_id.get(ref.get("source_id"))
                refs.append(EvidenceRef(text=text, score=ref.get("score", 0.0), source_id=ref.get("source_id", ""),
                                        kind=ref.get("kind", "sentence"), start=ref.get("start"), end=ref.get("end"),
                                        page=page_of(d, ref.get("start")) if d else None,
                                        table=ref.get("table"), row=ref.get("row")))
            claims.append(ClaimOut(index=i, claim=c.claim, start=c.start, end=c.end, verdict=c.final_verdict,
                                   status=c.status, confidence=c.confidence, probabilities=c.nli_probs,
                                   rule=c.rule, symbolic_verdict=c.symbolic_verdict, reasons=c.symbolic_reasons,
                                   evidence=refs))
            metrics.claim(c.status)
        return VerifyOut(request_id=rid, model=g.describe(), claims=claims, n_claims=len(claims),
                         n_flagged=len(rep.flagged), latency_ms={k: round(v, 2) for k, v in rep.latency_ms.items()})

    def run_verify(g, response: str, docs: list[dict], fusion: str):
        return g.verify(response, docs, fusion=fusion)  # each doc's id becomes its citation id

    # ------------------------------------------------------------------ health / meta
    @app.get("/health/live")
    def live():
        return {"status": "ok"}

    @app.get("/health/ready")
    def ready():
        if state["guard"] is None:
            return JSONResponse({"status": "error" if state["error"] else "loading", "detail": state["error"]},
                                status_code=503)
        return {"status": "ready", "loaded_at": state["loaded_at"]}

    @app.get("/v1/models")
    def models(t: str = Depends(tenant)):
        g = guard()
        manifest = config.ROOT / "release" / "model_manifest.json"
        info = {"api_version": API_VERSION, "pipeline": g.describe()}
        if manifest.exists():
            import json

            m = json.loads(manifest.read_text())
            info["release"] = {"generated": m.get("generated"), "base_model": m.get("base_model"),
                               "best_val_macro_f1": (m.get("training") or {}).get("best_val_macro_f1"),
                               "files": {k: {f: v["sha256"][:16] for f, v in d["files"].items() if f.endswith(".onnx")}
                                         for k, d in m.get("models", {}).items()}}
        from src.repair.repairer import REPAIR_VERSION

        info["repair_version"] = REPAIR_VERSION
        return info

    @app.get("/metrics", response_class=PlainTextResponse)
    def prom():
        return metrics.render()

    # ------------------------------------------------------------------ sources
    @app.post("/v1/sources", response_model=SourceInfo)
    def add_source(body: SourceIn, t: str = Depends(tenant)):
        doc = {"id": doc_id(body.text + str(body.tables)), "text": body.text, "tables": body.tables,
               "meta": {"format": "text"}}
        info = store_doc(t, doc, body.title)
        audit.write("source_add", tenant=t, source_id=doc["id"], sha256=audit.digest(body.text), format="text")
        return info

    @app.post("/v1/sources/upload", response_model=SourceInfo)
    async def upload(request: Request, file: UploadFile = File(...), t: str = Depends(tenant)):
        data = await file.read(settings.max_body_bytes + 1)
        if len(data) > settings.max_body_bytes:
            raise HTTPException(413, "file too large")
        try:
            doc = await run(parse_bytes, data, file.filename or "", file.content_type or "")
        except ParseError as e:
            raise HTTPException(415, str(e)) from e
        info = store_doc(t, doc, file.filename)
        audit.write("source_upload", tenant=t, source_id=doc["id"], sha256=doc["meta"]["sha256"],
                    format=doc["meta"]["format"], bytes=len(data))
        return info

    @app.post("/v1/answers/extract", response_model=ExtractOut)
    async def extract_answer(file: UploadFile = File(...), t: str = Depends(tenant)):
        """Read an AI answer from a .txt / .md / .pdf / .html file so it need not be pasted.
        Returns the text only; the file is not stored."""
        data = await file.read(settings.max_body_bytes + 1)
        if len(data) > settings.max_body_bytes:
            raise HTTPException(413, "file too large")
        try:
            doc = await run(parse_bytes, data, file.filename or "", file.content_type or "")
        except ParseError as e:
            raise HTTPException(415, str(e)) from e
        text = doc["text"].strip()
        if not text:
            raise HTTPException(422, "no text found in the file (a scanned PDF has no text layer)")
        if len(text) > settings.max_response_chars:
            raise HTTPException(413, f"answer longer than {settings.max_response_chars:,} characters")
        audit.write("answer_extract", tenant=t, sha256=doc["meta"]["sha256"], format=doc["meta"]["format"],
                    bytes=len(data))
        return ExtractOut(text=text, format=doc["meta"]["format"], chars=len(text),
                          filename=(file.filename or None), n_tables=len(doc["tables"]))

    @app.post("/v1/sources/edgar", response_model=SourceInfo)
    async def edgar(body: EdgarIn, t: str = Depends(tenant)):
        if not settings.enable_edgar:
            raise HTTPException(404, "EDGAR ingestion is disabled")
        if not (body.ticker or body.cik):
            raise HTTPException(422, "give ticker or cik")
        from src.sources.edgar import EdgarClient, EdgarError, SourceUnavailable

        try:
            client = (edgar_factory or EdgarClient)()
            doc = await run(lambda: client.fetch_filing(ticker=body.ticker, cik=body.cik, form=body.form,
                                                        accession=body.accession, include_xbrl=body.include_xbrl))
        except SourceUnavailable as e:
            raise HTTPException(503, str(e)) from e
        except EdgarError as e:
            raise HTTPException(422, str(e)) from e
        info = store_doc(t, doc, f"{doc['meta'].get('ticker') or doc['meta']['cik']} {doc['meta']['form']} "
                                 f"{doc['meta']['filing_date']}")
        audit.write("source_edgar", tenant=t, source_id=doc["id"], url=doc["meta"]["url"], sha256=doc["meta"]["sha256"])
        return info

    @app.get("/v1/sources/{source_id}", response_model=SourceInfo)
    def get_source(source_id: str, t: str = Depends(tenant)):
        d = sources.get(t, source_id)
        if d is None:
            raise HTTPException(404, "unknown source_id")
        return _info(d)

    @app.delete("/v1/sources/{source_id}")
    def delete_source(source_id: str, t: str = Depends(tenant)):
        if not sources.delete(t, source_id):
            raise HTTPException(404, "unknown source_id")
        audit.write("source_delete", tenant=t, source_id=source_id)
        return {"deleted": source_id}

    # ------------------------------------------------------------------ verify / repair
    @app.post("/v1/verify", response_model=VerifyOut)
    async def verify(body: VerifyIn, request: Request, t: str = Depends(tenant)):
        g = guard()
        docs = gather(t, body)
        rep = await run(run_verify, g, body.response, docs, body.fusion)
        out = verify_out(request.state.request_id, g, rep, docs)
        audit.write("verify", tenant=t, request_id=out.request_id, response_sha256=audit.digest(body.response),
                    sources=[d["id"] for d in docs], model=out.model, n_claims=out.n_claims, n_flagged=out.n_flagged,
                    statuses=[c.status for c in out.claims])
        return out

    @app.post("/v1/repair", response_model=RepairOut)
    async def repair(body: RepairIn, request: Request, t: str = Depends(tenant)):
        g = guard()
        if body.generator != "none" and settings.repair_generator != body.generator:
            raise HTTPException(422, f"generator {body.generator!r} is not enabled on this server")
        docs = gather(t, body)

        def work():
            rep = run_verify(g, body.response, docs, body.fusion)
            gen = "flan-t5" if body.generator == "flan-t5" else None
            return rep, g.repairer(gen).repair(body.response, rep)

        rep, fixed = await run(work)
        rid = request.state.request_id
        repair_id = "rep_" + uuid.uuid4().hex
        claims = [ClaimRepairOut(index=i, claim=c.claim, status=c.status, verdict_before=c.verdict_before,
                                 repaired_claim=c.repaired_claim, strategy=c.strategy, reason=c.reason,
                                 edits=c.edits, verification=c.verification)
                  for i, c in enumerate(fixed.claims)]
        repairs.put(t, repair_id, {"original": body.response, "claims": [asdict(c) for c in fixed.claims]})
        audit.write("repair_proposed", tenant=t, request_id=rid, repair_id=repair_id,
                    response_sha256=audit.digest(body.response), metadata=fixed.metadata,
                    statuses=[c.status for c in fixed.claims],
                    edits=[{"claim": i, "before": e["before"], "after": e["after"]}
                           for i, c in enumerate(fixed.claims) for e in c.edits])
        return RepairOut(request_id=rid, repair_id=repair_id, original=fixed.original, proposed=fixed.repaired,
                         diff=fixed.diff(), claims=claims, verification=verify_out(rid, g, rep, docs),
                         metadata=fixed.metadata)

    @app.post("/v1/repair/{repair_id}/decision", response_model=DecisionOut)
    def decide(repair_id: str, body: DecisionIn, t: str = Depends(tenant)):
        from src.repair.repairer import Edit, apply_edits

        r = repairs.get(t, repair_id)
        if r is None:
            raise HTTPException(404, "unknown or expired repair_id")
        if set(body.approve) & set(body.reject):
            raise HTTPException(422, "a claim cannot be both approved and rejected")
        edits, applied = [], []
        for i in body.approve:
            if i < 0 or i >= len(r["claims"]):
                raise HTTPException(422, f"claim index {i} out of range")
            c = r["claims"][i]
            if c["status"] != "repaired":
                raise HTTPException(422, f"claim {i} has no proposed repair")
            edits += [Edit(**e) for e in c["edits"]]
            applied.append(i)
        final = apply_edits(r["original"], edits)
        audit.write("repair_decision", tenant=t, repair_id=repair_id, approved=applied, rejected=body.reject,
                    reviewer=body.reviewer, final_sha256=audit.digest(final))
        return DecisionOut(repair_id=repair_id, final_text=final, applied=applied, rejected=body.reject)

    # ------------------------------------------------------------------ UI
    if settings.enable_ui:
        @app.get("/", include_in_schema=False)
        def ui():
            return FileResponse(STATIC / "index.html")

    return app


# Run with:  uvicorn src.api.app:create_app --factory
