# Operations runbook

## Start / stop

Build and start:

```bash
cp .env.example .env              # set GUARDRAIL_API_KEYS (and SEC_USER_AGENT for EDGAR)
python -m src.models.fetch --repo <hf-repo> --revision <sha> --only nli-onnx-int8   # or train + export
docker compose up -d --build
curl -s localhost:8000/health/ready
```

Stop:

```bash
docker compose down
```

* `/health/live` returns 200 as soon as the process is up.
* `/health/ready` returns 200 once the models are loaded. This takes roughly 20–150 s
  depending on CPU load.
* While loading, `/health/ready` returns 503 with `{"status": "loading"}`.
* If loading failed, it returns `{"status": "error", "detail": ...}`. The image sets
  `GUARDRAIL_STRICT_MODELS=1`, so a missing fine-tuned model is an error and never a
  silent fallback.

## Model rollback

1. Every model directory is listed with SHA-256 hashes in
   `release/model_manifest.json`.
2. To roll back, check out the previous manifest and calibration file
   (`git checkout <tag> -- release/`).
3. Fetch that revision, then restart:

   ```bash
   python -m src.models.fetch --repo <repo> --revision <old-sha>
   docker compose restart
   ```

4. `GET /v1/models` shows the loaded model, temperature, fusion τ and repair version.

## Degraded modes

| Symptom | Behaviour | Action |
| --- | --- | --- |
| EDGAR unreachable or rate-limited | Retries with backoff. After 5 consecutive failures the circuit opens for 60 s and the last cached copy is served. Otherwise the endpoint returns 503. | Wait, or upload the filing instead. |
| Verification takes too long | Returns 504 after `GUARDRAIL_REQUEST_TIMEOUT_S`. | Raise `GUARDRAIL_MAX_CONCURRENCY` only if there are free CPU cores. Reduce source size. |
| Rate limit hit | 429 with `Retry-After`. | Raise `GUARDRAIL_RATE_LIMIT_PER_MIN` for that deployment. |
| Flan-T5 repair generator fails | Rule-based repair still works. The claim is returned as `needs_review` with "generator failed". | None needed. |

## Caches

* **Retrieval embeddings:** in memory, keyed by the SHA-256 of the document set. They
  are cleared on restart.
* **Stored sources:** expire after `GUARDRAIL_SOURCE_TTL_S`.
* **EDGAR responses:** stored in `data/cache/edgar`. Delete the directory to force a
  refetch.
* **Amendments:** a filing is identified by its accession number. A 10-K/A gets a new
  id, so stale indexes are never reused. `meta.amended_by` lists amendments for the same
  period.

## Data deletion and retention

* `DELETE /v1/sources/{id}` removes a stored source immediately.
* Audit events older than `GUARDRAIL_AUDIT_RETENTION_DAYS` are pruned at startup.
* To delete everything: `docker compose down -v`. This removes the audit volume.

## Backup and restore

The only persistent state is the audit log (`/data/audit/audit.jsonl`, docker volume
`audit`). Back it up with any file-level backup. Restoring means copying the file back.

## Key rotation

1. Add the new `tenant:key` to `GUARDRAIL_API_KEYS` alongside the old one.
2. Restart the service.
3. Move clients to the new key.
4. Remove the old key and restart again.

## Incident response

1. Find the request with its `X-Request-ID`. It appears in the JSON logs and in the
   audit trail.
2. The audit trail has the response hash, source ids, model description and the
   verdicts. Raw text is never logged.
3. To reproduce, re-submit the same inputs against the model revision recorded in
   `release/model_manifest.json`.
4. If the cause is a wrong verdict, add the case to `tests/` as a regression test.

## Monitoring

`GET /metrics` exposes these Prometheus metrics:

* `guardrail_requests_total{path,status}`
* `guardrail_claims_total{status}`
* `guardrail_request_latency_ms` histogram

Suggested alerts:

* 5xx rate above 1%
* p95 latency of `/v1/verify` above your SLO
* `/health/ready` not equal to 200
