# Security and privacy

This is decision-support software for checking LLM output against source documents. It
is not an audit opinion, and a "supported" verdict is not proof that a statement is
correct.

## Reporting a vulnerability

Open a private security advisory on the GitHub repository rather than a public issue.

## Threat model

| Threat | Where | Mitigation in this repository | Still needed for a public deployment |
| --- | --- | --- | --- |
| Prompt injection in filings ("ignore previous instructions...") | source documents | No component follows instructions from text. Sources are only split, embedded and compared by deterministic code and an NLI classifier. The optional LLM judge is an offline baseline, not part of the service. | Keep any future LLM component behind the same rule. |
| Malicious or oversized uploads | `/v1/sources/upload` | Type is sniffed from magic bytes, not the file name. Only text, PDF and HTML are accepted. Encrypted PDFs are rejected. Caps: body size, page count, text length, table count. Nothing is executed. HTML scripts, styles and hidden blocks are dropped. | Run document parsing in a separate sandboxed worker with CPU and memory limits. |
| Parser exploits (pypdf, BeautifulSoup) | upload / EDGAR | Pinned versions; `pip-audit` runs in CI | Keep dependencies patched. Use the sandboxed worker above. |
| Model denial of service | `/v1/verify`, `/v1/repair` | Per-tenant token-bucket rate limit, bounded concurrency (semaphore), per-request timeout, response and source size limits | Add a gateway-level rate limit and WAF; set concurrency per CPU. |
| Cross-tenant data access | source store, repair proposals | Every stored item is keyed by tenant. Another tenant's id behaves as not found (tested). | Use a persistent per-tenant store with access control if sources must survive restarts. |
| Credential leakage | API keys | Keys come from the environment or a mounted file. They are compared as SHA-256 digests in constant time and never logged. `.env` is git-ignored. | Use a secret manager and rotate keys (see the runbook). |
| Sensitive data in logs | logs, audit | Logs never contain request bodies. The audit trail stores SHA-256 digests, ids, verdicts and the edited spans of approved repairs only, with retention-based pruning. | Encrypt the audit volume at rest and restrict who can read it. |
| Data leaving the machine | EDGAR, LLM judge | The service calls only SEC EDGAR, and only when asked. The Docker image runs with `HF_HUB_OFFLINE=1`. The LLM judge refuses to run without `--allow-external-api`. | See "What local means" below. |
| Transport | HTTP | The service binds to localhost in compose | Put a TLS-terminating reverse proxy in front for any remote access. |
| Silent changes to user text | repair | Repairs are proposals only. Each one is re-verified against the same evidence, and nothing is applied without an explicit approve call. Every decision is audited. | Keep a human in the loop for every repair. |

## What "local" means

When running, the service makes no network calls except:

* SEC EDGAR (`sec.gov`), and only when `/v1/sources/edgar` is called.
* First-time model downloads, which happen outside the image (`src.models.fetch`) or at
  build time (embedding model). At runtime the image sets `HF_HUB_OFFLINE=1`.

Calling the deployment "air-gapped" also requires: disabling EDGAR
(`GUARDRAIL_ENABLE_EDGAR=0`), building the image and fetching the models on a
connected machine, then moving them over. The authors have not verified a strictly
air-gapped deployment.

## Not implemented

These are not implemented and are left to the deploying organisation:

* encryption at rest
* key rotation tooling
* SSO / JWT
* a persistent multi-tenant store
* a privacy impact assessment
