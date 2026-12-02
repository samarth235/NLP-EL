"""Service plumbing: auth, rate limiting, tenant-scoped source store, audit log,
structured logging and Prometheus metrics. No third-party dependencies."""
from __future__ import annotations

import hashlib
import hmac
import json
import logging
import os
import threading
import time
from collections import OrderedDict, defaultdict
from pathlib import Path


# --------------------------------------------------------------------------- auth
class Auth:
    """API keys -> tenant. Keys are compared as SHA-256 digests in constant time."""

    def __init__(self, keys: dict[str, str], allow_anonymous: bool):
        self._digests = {hashlib.sha256(k.encode()).digest(): t for k, t in keys.items()}
        self.allow_anonymous = allow_anonymous

    def tenant(self, header_value: str | None) -> str | None:
        if header_value:
            d = hashlib.sha256(header_value.strip().encode()).digest()
            for known, tenant in self._digests.items():
                if hmac.compare_digest(d, known):
                    return tenant
            return None
        return "anonymous" if self.allow_anonymous else None


class RateLimiter:
    """Token bucket per tenant: ``per_min`` requests per minute, burst = per_min."""

    def __init__(self, per_min: int):
        self.rate = per_min / 60.0
        self.cap = float(per_min)
        self._b: dict[str, tuple[float, float]] = {}
        self._lock = threading.Lock()

    def allow(self, key: str) -> tuple[bool, float]:
        if self.cap <= 0:
            return True, 0.0
        now = time.monotonic()
        with self._lock:
            tokens, last = self._b.get(key, (self.cap, now))
            tokens = min(self.cap, tokens + (now - last) * self.rate)
            if tokens >= 1:
                self._b[key] = (tokens - 1, now)
                return True, 0.0
            self._b[key] = (tokens, now)
            return False, (1 - tokens) / self.rate


# --------------------------------------------------------------------------- stores
class TTLStore:
    """Tenant-scoped in-memory store with capacity and expiry. A tenant can only see
    its own entries; ids from another tenant behave as not found."""

    def __init__(self, capacity: int, ttl_s: int):
        self.capacity, self.ttl = capacity, ttl_s
        self._d: OrderedDict[tuple[str, str], tuple[float, object]] = OrderedDict()
        self._lock = threading.Lock()

    def put(self, tenant: str, key: str, value) -> None:
        with self._lock:
            self._evict()
            self._d[(tenant, key)] = (time.time(), value)
            self._d.move_to_end((tenant, key))
            while len(self._d) > self.capacity:
                self._d.popitem(last=False)

    def get(self, tenant: str, key: str):
        with self._lock:
            self._evict()
            item = self._d.get((tenant, key))
            return item[1] if item else None

    def delete(self, tenant: str, key: str) -> bool:
        with self._lock:
            return self._d.pop((tenant, key), None) is not None

    def count(self) -> int:
        return len(self._d)

    def _evict(self):
        cutoff = time.time() - self.ttl
        for k in [k for k, (t, _) in self._d.items() if t < cutoff]:
            del self._d[k]


# --------------------------------------------------------------------------- audit
class AuditLog:
    """Append-only JSONL audit trail. Stores hashes and decisions, never raw text."""

    def __init__(self, path: str, retention_days: int):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.retention_days = retention_days
        self._lock = threading.Lock()
        self.prune()

    @staticmethod
    def digest(text: str) -> str:
        return hashlib.sha256(text.encode("utf-8", "ignore")).hexdigest()

    def write(self, event: str, **fields) -> None:
        rec = {"ts": time.time(), "event": event, **fields}
        line = json.dumps(rec, default=str)
        with self._lock, open(self.path, "a", encoding="utf-8") as f:
            f.write(line + "\n")

    def prune(self) -> None:
        if not self.path.exists() or self.retention_days <= 0:
            return
        cutoff = time.time() - self.retention_days * 86400
        with self._lock:
            keep = [l for l in self.path.read_text(encoding="utf-8").splitlines()
                    if l and json.loads(l).get("ts", 0) >= cutoff]
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text("\n".join(keep) + ("\n" if keep else ""), encoding="utf-8")
            os.replace(tmp, self.path)


# --------------------------------------------------------------------------- logging
class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        out = {"ts": round(record.created, 3), "level": record.levelname, "logger": record.name,
               "msg": record.getMessage()}
        for k in ("request_id", "tenant", "path", "method", "status", "latency_ms", "n_claims", "n_flagged", "warmup_ms"):
            if hasattr(record, k):
                out[k] = getattr(record, k)
        if record.exc_info:
            out["exc"] = self.formatException(record.exc_info)
        return json.dumps(out)


def configure_logging(level: str) -> None:
    h = logging.StreamHandler()
    h.setFormatter(JsonFormatter())
    root = logging.getLogger()
    root.handlers[:] = [h]
    root.setLevel(level)


# --------------------------------------------------------------------------- metrics
class Metrics:
    BUCKETS = (5, 10, 25, 50, 100, 250, 500, 1000, 2500, 5000, 10000, float("inf"))

    def __init__(self):
        self.requests = defaultdict(int)       # (path, status) -> n
        self.claims = defaultdict(int)         # status -> n
        self.hist = defaultdict(lambda: [0] * len(self.BUCKETS))
        self.sum = defaultdict(float)
        self._lock = threading.Lock()

    def observe(self, path: str, status: int, ms: float) -> None:
        with self._lock:
            self.requests[(path, status)] += 1
            h = self.hist[path]
            for i, b in enumerate(self.BUCKETS):
                if ms <= b:
                    h[i] += 1
            self.sum[path] += ms

    def claim(self, status: str) -> None:
        with self._lock:
            self.claims[status] += 1

    def render(self) -> str:
        lines = ["# TYPE guardrail_requests_total counter"]
        for (p, s), n in sorted(self.requests.items()):
            lines.append(f'guardrail_requests_total{{path="{p}",status="{s}"}} {n}')
        lines.append("# TYPE guardrail_claims_total counter")
        for s, n in sorted(self.claims.items()):
            lines.append(f'guardrail_claims_total{{status="{s}"}} {n}')
        lines.append("# TYPE guardrail_request_latency_ms histogram")
        for p, h in sorted(self.hist.items()):
            for b, n in zip(self.BUCKETS, h):
                le = "+Inf" if b == float("inf") else f"{b:g}"
                lines.append(f'guardrail_request_latency_ms_bucket{{path="{p}",le="{le}"}} {n}')
            lines.append(f'guardrail_request_latency_ms_sum{{path="{p}"}} {self.sum[p]:.3f}')
            lines.append(f'guardrail_request_latency_ms_count{{path="{p}"}} {h[-1]}')
        return "\n".join(lines) + "\n"
