"""SEC EDGAR source adapter: fetch a 10-K / 10-Q (or amendment) as a source document.

    from src.sources.edgar import EdgarClient
    doc = EdgarClient().fetch_filing(ticker="AAPL", form="10-K")

Fair-access rules (https://www.sec.gov/os/accessing-edgar-data):
* a descriptive User-Agent with contact details is required. Set it with the
  ``SEC_USER_AGENT`` environment variable ("Company Name contact@example.com");
  the client refuses to run without it.
* at most 10 requests per second; the client spaces requests and backs off on
  429 / 5xx, and stops calling for a while after repeated failures (circuit breaker).

Responses are cached in ``data/cache/edgar`` with their ETag / Last-Modified and
revalidated with conditional requests. Filings are immutable per accession number, so a
filing's document id is ``edgar:<cik>:<accession>``; an amendment (10-K/A) is a new
accession and therefore a new document, and ``fetch_filing`` reports which filing it
amends so stale indexes can be dropped.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass

import config
from src.sources.parsing import parse_html

SEC_FILES = "https://www.sec.gov/files/company_tickers.json"
SUBMISSIONS = "https://data.sec.gov/submissions/CIK{cik:010d}.json"
COMPANY_FACTS = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json"
ARCHIVE = "https://www.sec.gov/Archives/edgar/data/{cik}/{acc}/{doc}"
CACHE = config.CACHE_DIR / "edgar"
MAX_BYTES = 60_000_000


class EdgarError(RuntimeError):
    pass


class SourceUnavailable(EdgarError):
    """EDGAR is temporarily unavailable (circuit open / repeated failures)."""


@dataclass
class Filing:
    cik: int
    accession: str
    form: str
    filing_date: str
    report_date: str
    primary_document: str

    @property
    def url(self) -> str:
        return ARCHIVE.format(cik=self.cik, acc=self.accession.replace("-", ""), doc=self.primary_document)


class EdgarClient:
    def __init__(self, user_agent: str | None = None, min_interval: float = 0.12, retries: int = 4,
                 breaker_threshold: int = 5, breaker_cooldown: float = 60.0, opener=None):
        ua = user_agent or os.environ.get("SEC_USER_AGENT", "")
        if not re.search(r"\S+@\S+\.\S+", ua):
            raise EdgarError("SEC requires a User-Agent with contact e-mail: set SEC_USER_AGENT="
                             "\"Your Name or Org your.email@domain\"")
        self.ua = ua
        self.min_interval, self.retries = min_interval, retries
        self.breaker_threshold, self.breaker_cooldown = breaker_threshold, breaker_cooldown
        self._lock = threading.Lock()
        self._last = 0.0
        self._fails = 0
        self._open_until = 0.0
        self._open = opener or urllib.request.urlopen
        CACHE.mkdir(parents=True, exist_ok=True)

    # -- HTTP ------------------------------------------------------------------
    def _cache_paths(self, url: str):
        h = hashlib.sha256(url.encode()).hexdigest()[:32]
        return CACHE / f"{h}.body", CACHE / f"{h}.meta.json"

    def get(self, url: str, max_age: float = 0.0) -> bytes:
        """GET with rate limiting, conditional revalidation, retries and a circuit breaker.
        ``max_age`` > 0 serves the cached copy without contacting EDGAR if it is fresher."""
        body_p, meta_p = self._cache_paths(url)
        meta = json.loads(meta_p.read_text()) if meta_p.exists() and body_p.exists() else None
        if meta and max_age and time.time() - meta["fetched"] < max_age:
            return body_p.read_bytes()
        if time.time() < self._open_until:
            if meta:
                return body_p.read_bytes()  # degraded mode: serve the last good copy
            raise SourceUnavailable("EDGAR circuit open after repeated failures; retry later")
        headers = {"User-Agent": self.ua, "Accept-Encoding": "identity"}
        if meta and meta.get("etag"):
            headers["If-None-Match"] = meta["etag"]
        if meta and meta.get("last_modified"):
            headers["If-Modified-Since"] = meta["last_modified"]
        for attempt in range(1, self.retries + 1):
            with self._lock:
                wait = self._last + self.min_interval - time.time()
                if wait > 0:
                    time.sleep(wait)
                self._last = time.time()
            try:
                req = urllib.request.Request(url, headers=headers)
                with self._open(req, timeout=60) as r:
                    data = r.read(MAX_BYTES + 1)
                    if len(data) > MAX_BYTES:
                        raise EdgarError(f"response larger than {MAX_BYTES} bytes")
                    body_p.write_bytes(data)
                    meta_p.write_text(json.dumps({"url": url, "fetched": time.time(),
                                                  "etag": r.headers.get("ETag"),
                                                  "last_modified": r.headers.get("Last-Modified")}))
                    self._fails = 0
                    return data
            except urllib.error.HTTPError as e:
                if e.code == 304 and meta:
                    meta["fetched"] = time.time()
                    meta_p.write_text(json.dumps(meta))
                    self._fails = 0
                    return body_p.read_bytes()
                if e.code == 404:
                    raise EdgarError(f"not found: {url}") from e
                if e.code not in (429, 500, 502, 503, 504) or attempt == self.retries:
                    self._failure()
                    raise EdgarError(f"EDGAR HTTP {e.code} for {url}") from e
            except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
                if attempt == self.retries:
                    self._failure()
                    if meta:
                        return body_p.read_bytes()
                    raise SourceUnavailable(f"EDGAR unreachable: {e}") from e
            time.sleep(min(2 ** attempt, 20))
        raise SourceUnavailable("EDGAR request failed")

    def _failure(self):
        self._fails += 1
        if self._fails >= self.breaker_threshold:
            self._open_until = time.time() + self.breaker_cooldown

    def get_json(self, url: str, max_age: float = 0.0):
        return json.loads(self.get(url, max_age))

    # -- lookup ----------------------------------------------------------------
    def cik_for(self, ticker: str) -> int:
        data = self.get_json(SEC_FILES, max_age=24 * 3600)
        t = ticker.upper().strip()
        for row in data.values():
            if row["ticker"].upper() == t:
                return int(row["cik_str"])
        raise EdgarError(f"unknown ticker {ticker!r}")

    def filings(self, cik: int, forms=("10-K", "10-Q", "10-K/A", "10-Q/A")) -> list[Filing]:
        sub = self.get_json(SUBMISSIONS.format(cik=cik), max_age=600)
        r = sub["filings"]["recent"]
        out = []
        for i, form in enumerate(r["form"]):
            if form in forms:
                out.append(Filing(cik, r["accessionNumber"][i], form, r["filingDate"][i],
                                  r.get("reportDate", [""] * len(r["form"]))[i], r["primaryDocument"][i]))
        return out  # newest first, as EDGAR returns them

    def latest(self, cik: int, form: str = "10-K", accession: str | None = None) -> Filing:
        fs = self.filings(cik, forms=(form, form + "/A"))
        if accession:
            for f in fs:
                if f.accession == accession:
                    return f
            raise EdgarError(f"accession {accession} not found for CIK {cik}")
        base = [f for f in fs if f.form == form]
        if not base:
            raise EdgarError(f"no {form} filings for CIK {cik}")
        return base[0]

    def xbrl_table(self, cik: int, accession: str, limit: int = 200) -> list[list[str]]:
        """us-gaap facts reported in this accession as a table:
        concept | period | value | unit. Dimensional facts are not in companyfacts, so
        segment-level values are not merged in."""
        try:
            facts = self.get_json(COMPANY_FACTS.format(cik=cik), max_age=3600)
        except EdgarError:
            return []
        rows = [["XBRL concept", "period", "value", "unit"]]
        for concept, info in facts.get("facts", {}).get("us-gaap", {}).items():
            label = info.get("label") or concept
            for unit, vals in info.get("units", {}).items():
                for v in vals:
                    if v.get("accn") != accession:
                        continue
                    period = (f"{v['start']} to {v['end']}" if v.get("start") else f"as of {v['end']}")
                    rows.append([label, period, f"{v['val']:,}" if isinstance(v["val"], (int, float)) else str(v["val"]), unit])
                    if len(rows) > limit:
                        return rows
        return rows if len(rows) > 1 else []

    # -- documents -------------------------------------------------------------
    def fetch_filing(self, ticker: str | None = None, cik: int | None = None, form: str = "10-K",
                     accession: str | None = None, include_xbrl: bool = False) -> dict:
        if cik is None:
            if not ticker:
                raise EdgarError("give a ticker or a CIK")
            cik = self.cik_for(ticker)
        f = self.latest(cik, form, accession)
        raw = self.get(f.url, max_age=7 * 24 * 3600)  # an accession never changes
        doc = parse_html(raw)
        if include_xbrl:
            t = self.xbrl_table(cik, f.accession)
            if t:
                doc["tables"].append(t)
        amendments = [g.accession for g in self.filings(cik, forms=(f.form + "/A",))
                      if g.report_date == f.report_date] if not f.form.endswith("/A") else []
        doc["id"] = f"edgar:{cik}:{f.accession}"
        doc["meta"].update({
            "source": "sec-edgar", "cik": cik, "ticker": ticker, "form": f.form, "accession": f.accession,
            "filing_date": f.filing_date, "report_date": f.report_date, "url": f.url,
            "sha256": hashlib.sha256(raw).hexdigest(), "amended_by": amendments,
        })
        return doc
