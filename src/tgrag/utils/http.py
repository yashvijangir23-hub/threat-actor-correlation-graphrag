"""Tiny HTTP layer: one Protocol so ingestors never touch `requests` directly (easy to fake in tests)."""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional, Protocol

import requests

USER_AGENT = "threat-actor-graphrag/0.1 (research project)"


@dataclass
class HttpResponse:
    status: int
    text: str

    def json(self) -> Any:
        return json.loads(self.text)


class HttpClient(Protocol):
    def get(self, url: str, params: Optional[Mapping[str, Any]] = None,
            headers: Optional[Mapping[str, str]] = None) -> HttpResponse: ...


class CachedHttpClient:
    """Polite client: disk cache, min interval between live requests, retry/backoff on 403/429/5xx."""

    RETRY_STATUS = {403, 429, 500, 502, 503, 504}

    def __init__(self, cache_dir: Path, min_interval: float = 1.0, retries: int = 3, timeout: int = 30):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.min_interval, self.retries, self.timeout = min_interval, retries, timeout
        self._last = 0.0
        self._session = requests.Session()
        self._session.headers["User-Agent"] = USER_AGENT

    def _cache_path(self, url: str, params: Optional[Mapping[str, Any]]) -> Path:
        raw = url + json.dumps(params or {}, sort_keys=True)
        return self.cache_dir / (hashlib.sha256(raw.encode()).hexdigest() + ".json")

    def get(self, url, params=None, headers=None) -> HttpResponse:
        path = self._cache_path(url, params)
        if path.exists():
            cached = json.loads(path.read_text(encoding="utf-8"))
            return HttpResponse(cached["status"], cached["text"])
        resp = None
        for attempt in range(self.retries + 1):
            wait = self.min_interval - (time.monotonic() - self._last)
            if wait > 0:
                time.sleep(wait)
            self._last = time.monotonic()
            try:
                resp = self._session.get(url, params=params, headers=headers, timeout=self.timeout)
            except requests.RequestException:
                if attempt == self.retries:
                    raise
                time.sleep(2 ** attempt)
                continue
            if resp.status_code in self.RETRY_STATUS and attempt < self.retries:
                time.sleep(min(30, 2 ** (attempt + 2)))
                continue
            break
        assert resp is not None
        out = HttpResponse(resp.status_code, resp.text)
        if out.status == 200:
            path.write_text(json.dumps({"status": out.status, "text": out.text}), encoding="utf-8")
        return out


def download_file(url: str, dest: Path, timeout: int = 120) -> Path:
    """Stream a large file (e.g. the 55 MB ATT&CK bundle) to disk once."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    tmp = dest.with_suffix(dest.suffix + ".part")
    with requests.get(url, stream=True, timeout=timeout, headers={"User-Agent": USER_AGENT}) as r:
        r.raise_for_status()
        with open(tmp, "wb") as fh:
            for chunk in r.iter_content(1 << 20):
                fh.write(chunk)
    tmp.replace(dest)
    return dest


class SampleHttpClient:
    """Serves bundled fixtures so the whole pipeline runs offline (`tgrag build --sample`, tests)."""

    def __init__(self, sample_dir: Path):
        self.dir = Path(sample_dir)

    def get(self, url, params=None, headers=None) -> HttpResponse:
        if url.startswith("https://sample.local/"):
            rel = url.removeprefix("https://sample.local/")
            path = self.dir / rel
        elif "cves/2.0" in url and params and "cveId" in params:
            path = self.dir / "nvd" / f"{params['cveId']}.json"
        else:
            return HttpResponse(404, "")
        return HttpResponse(200, path.read_text(encoding="utf-8")) if path.exists() else HttpResponse(404, "")
