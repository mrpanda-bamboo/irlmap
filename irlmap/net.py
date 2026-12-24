"""HTTP downloads with an on-disk cache, retries and parallel fetching."""

from __future__ import annotations

import hashlib
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

from . import DATA_ROOT

USER_AGENT = "irlmap/0.2 (local Assetto Corsa track builder)"
CACHE_DIR = DATA_ROOT / "cache"

_session = requests.Session()
_session.headers["User-Agent"] = USER_AGENT


def cache_path(key: str, suffix: str = "") -> Path:
    h = hashlib.sha1(key.encode("utf-8")).hexdigest()
    p = CACHE_DIR / h[:2] / (h + suffix)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def fetch(url: str, *, params=None, data=None, suffix: str = "", retries: int = 3,
          timeout: float = 120, allow_404: bool = False, validate=None) -> bytes | None:
    """GET (or POST if data is given) with disk caching. Returns None on 404 if allowed.
    validate(body) -> bool: an answer it rejects (a server's HTML error page sent with HTTP 200)
    is retried like a failed request and never cached."""
    key = url + "|" + repr(sorted((params or {}).items())) + "|" + repr(data)
    path = cache_path(key, suffix)
    if path.exists():
        return path.read_bytes()
    missing = path.with_suffix(path.suffix + ".404")
    if allow_404 and missing.exists():
        return None
    last = None
    for attempt in range(retries):
        try:
            if data is not None:
                r = _session.post(url, data=data, timeout=timeout)
            else:
                r = _session.get(url, params=params, timeout=timeout)
            if r.status_code == 404 and allow_404:
                missing.touch()
                return None
            if r.status_code in (429, 502, 503, 504):
                raise requests.HTTPError(f"HTTP {r.status_code}", response=r)
            r.raise_for_status()
            if validate is not None and not validate(r.content):
                raise requests.HTTPError(f"invalid answer (HTTP {r.status_code}): {r.content[:120]!r}", response=r)
            tmp = path.with_suffix(path.suffix + ".part")
            tmp.write_bytes(r.content)
            tmp.replace(path)
            return r.content
        except requests.RequestException as exc:
            last = exc
            time.sleep(2 + 4 * attempt)
    raise RuntimeError(f"Download failed: {url}: {last}")


def fetch_many(urls, *, workers: int = 8, suffix: str = "", allow_404: bool = False, progress=None, gate=None):
    """Fetch a list of URLs in parallel; returns results in the same order.

    gate() is called by every worker before a download; it may block (pause) or raise (cancel)."""
    results = [None] * len(urls)

    def job(i):
        if gate:
            gate()
        results[i] = fetch(urls[i], suffix=suffix, allow_404=allow_404)
        return i

    done = 0
    pool = ThreadPoolExecutor(max_workers=workers)
    try:
        for _ in pool.map(job, range(len(urls))):
            done += 1
            if progress and (done % 25 == 0 or done == len(urls)):
                progress(done, len(urls))
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
    return results
