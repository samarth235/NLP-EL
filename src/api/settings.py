"""Service settings, read once from environment variables (see .env.example)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field


def _int(name: str, default: int) -> int:
    v = os.environ.get(name)
    return int(v) if v not in (None, "") else default


def _float(name: str, default: float) -> float:
    v = os.environ.get(name)
    return float(v) if v not in (None, "") else default


def _bool(name: str, default: bool) -> bool:
    v = os.environ.get(name)
    return default if v in (None, "") else v.strip().lower() in ("1", "true", "yes", "on")


def _keys() -> dict[str, str]:
    """GUARDRAIL_API_KEYS="tenantA:key1,tenantB:key2" or GUARDRAIL_API_KEYS_FILE with one
    tenant:key per line. Returns {key: tenant}."""
    raw = os.environ.get("GUARDRAIL_API_KEYS", "")
    path = os.environ.get("GUARDRAIL_API_KEYS_FILE")
    if path and os.path.exists(path):
        raw += "," + ",".join(open(path, encoding="utf-8").read().split())
    out = {}
    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        tenant, _, key = item.partition(":")
        if not key:
            raise ValueError("GUARDRAIL_API_KEYS entries must be tenant:key")
        if len(key) < 24:
            raise ValueError(f"API key for tenant {tenant!r} is shorter than 24 characters")
        out[key] = tenant
    return out


@dataclass
class Settings:
    api_keys: dict[str, str] = field(default_factory=_keys)
    allow_anonymous: bool = field(default_factory=lambda: _bool("GUARDRAIL_ALLOW_ANONYMOUS", False))
    rate_limit_per_min: int = field(default_factory=lambda: _int("GUARDRAIL_RATE_LIMIT_PER_MIN", 60))
    max_concurrency: int = field(default_factory=lambda: _int("GUARDRAIL_MAX_CONCURRENCY", 2))
    request_timeout_s: float = field(default_factory=lambda: _float("GUARDRAIL_REQUEST_TIMEOUT_S", 60.0))
    max_body_bytes: int = field(default_factory=lambda: _int("GUARDRAIL_MAX_BODY_BYTES", 30_000_000))
    max_response_chars: int = field(default_factory=lambda: _int("GUARDRAIL_MAX_RESPONSE_CHARS", 20_000))
    max_source_chars: int = field(default_factory=lambda: _int("GUARDRAIL_MAX_SOURCE_CHARS", 3_000_000))
    max_sources: int = field(default_factory=lambda: _int("GUARDRAIL_MAX_SOURCES", 20))
    max_stored_sources: int = field(default_factory=lambda: _int("GUARDRAIL_MAX_STORED_SOURCES", 200))
    source_ttl_s: int = field(default_factory=lambda: _int("GUARDRAIL_SOURCE_TTL_S", 24 * 3600))
    neutral_flag_below: float = field(default_factory=lambda: _float("GUARDRAIL_NEUTRAL_FLAG_BELOW", 1.0))
    repair_generator: str = field(default_factory=lambda: os.environ.get("GUARDRAIL_REPAIR_GENERATOR", "none"))
    enable_edgar: bool = field(default_factory=lambda: _bool("GUARDRAIL_ENABLE_EDGAR", True))
    enable_ui: bool = field(default_factory=lambda: _bool("GUARDRAIL_ENABLE_UI", True))
    audit_path: str = field(default_factory=lambda: os.environ.get("GUARDRAIL_AUDIT_PATH", "data/audit/audit.jsonl"))
    audit_retention_days: int = field(default_factory=lambda: _int("GUARDRAIL_AUDIT_RETENTION_DAYS", 30))
    log_level: str = field(default_factory=lambda: os.environ.get("GUARDRAIL_LOG_LEVEL", "INFO"))
    nli_threads: int = field(default_factory=lambda: _int("GUARDRAIL_NLI_THREADS", 4))
    load_models: bool = field(default_factory=lambda: _bool("GUARDRAIL_LOAD_MODELS", True))

    def validate(self) -> None:
        if not self.api_keys and not self.allow_anonymous:
            raise ValueError("No API keys configured. Set GUARDRAIL_API_KEYS, or GUARDRAIL_ALLOW_ANONYMOUS=1 "
                             "for local development only.")
        if self.repair_generator not in ("none", "flan-t5"):
            raise ValueError("GUARDRAIL_REPAIR_GENERATOR must be 'none' or 'flan-t5'")
