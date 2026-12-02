# HTTP API (v1)

Run the API locally:

```bash
GUARDRAIL_ALLOW_ANONYMOUS=1 uvicorn src.api.app:create_app --factory --port 8000
```

Interactive schema: `http://localhost:8000/docs`.

## Authentication and conventions

* Every `/v1` route needs an `X-API-Key` header. Keys are configured with
  `GUARDRAIL_API_KEYS=tenant:key,...`.
* Every response carries an `X-Request-ID` header.
* Errors are JSON: `{"detail": ...}`.

Status codes:

| Code | Meaning |
| --- | --- |
| 401 | missing or invalid key |
| 404 | unknown id (including another tenant's) |
| 413 | input over a size limit |
| 415 | unsupported file type |
| 422 | invalid request |
| 429 | rate limited (`Retry-After`) |
| 503 | models not loaded yet, or EDGAR unavailable |
| 504 | timed out |

## Endpoints

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/health/live`, `/health/ready` | liveness; readiness (models loaded) |
| GET | `/v1/models` | loaded model, temperature, fusion settings, release hashes, repair version |
| POST | `/v1/sources` | store `{text, tables?, title?}` and get a `source_id` (content-addressed) |
| POST | `/v1/sources/upload` | multipart `file`: .txt / .pdf / .html |
| POST | `/v1/answers/extract` | multipart `file`: .txt / .md / .pdf / .html; returns `{text, format, chars, filename, n_tables}` for the answer box. Nothing is stored |
| POST | `/v1/sources/edgar` | `{ticker | cik, form: "10-K"|"10-Q"|..., accession?, include_xbrl?}` |
| GET / DELETE | `/v1/sources/{id}` | metadata / delete |
| POST | `/v1/verify` | `{response, sources?: [{text, tables?}], source_ids?: [...], fusion?: "gated"}` |
| POST | `/v1/repair` | same body as verify, plus `generator?: "none"|"flan-t5"`; returns a proposal only |
| POST | `/v1/repair/{repair_id}/decision` | `{approve: [claim indexes], reject: [...], reviewer?}` returns the final text |
| GET | `/metrics` | Prometheus metrics |
| GET | `/` | review UI |

## Verify response

Abridged example:

```json
{
  "request_id": "…",
  "model": {"nli_path": "nli-onnx-int8", "temperature": 1.2, "fusion": "gated", "fusion_tau": 0.85, "retrieval": "dense"},
  "n_claims": 2, "n_flagged": 1,
  "claims": [{
    "index": 0, "claim": "Operating income reached $612.4 billion in fiscal 2023.", "start": 0, "end": 55,
    "verdict": "Contradicted", "status": "contradicted", "confidence": 0.64,
    "probabilities": {"Entailed": 0.2, "Contradicted": 0.64, "Neutral": 0.16},
    "rule": "symbolic_anchored_override", "symbolic_verdict": "inconsistent",
    "reasons": ["scale swap: claim '$612.4 billion' vs evidence '$612.4 million'"],
    "evidence": [{"text": "Operating income was $612.4 million in fiscal 2023 …", "score": 0.92,
                  "source_id": "doc_…", "kind": "sentence", "start": 264, "end": 349, "page": null}]
  }],
  "latency_ms": {"decompose": 7.1, "retrieve": 38.0, "symbolic": 1.9, "nli": 60.2, "total_excl_indexing": 107.2}
}
```

### Claim `status`

| Status | Meaning |
| --- | --- |
| `supported` | evidence entails the claim |
| `contradicted` | evidence contradicts the claim |
| `unsupported` | the sources do not say this |
| `uncertain` | the verdict rests on NLI alone, and its calibrated confidence is below 0.5 |
| `no_evidence` | best evidence below the relevance threshold (off by default) |

### Evidence citations

* `kind` is `sentence` or `table_row`.
* Sentences carry character offsets into the source, and the page number for PDFs.
* Table rows carry the table and row index.

## Repair

`/v1/repair` returns:

* `original`: never modified.
* `proposed`: the text with every accepted repair applied.
* `diff`
* `claims[i].status`: `repaired`, `needs_review` or `unchanged`.
* For each repair: the edits (absolute offsets, before, after, reason) and the
  re-verification result.

Nothing is applied until `/decision` approves specific claim indexes. Every proposal and
decision is written to the audit log.
