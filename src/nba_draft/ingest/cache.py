"""Small on-disk JSON cache with optional max-age, plus a polite rate limiter.

Every network response is stored under ``<root>/<source>/<key>.json`` with a ``.prov.json``
sidecar (url, params, fetch time, sha256). Historical seasons never change, so they are cached
forever; endpoints for the season in progress are re-fetched once they are older than ``max_age``.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

from nba_draft.utils import get_logger

log = get_logger("ingest.cache")

LIVE_MAX_AGE_S = 12 * 3600  # in-season endpoints refresh twice a day


def cache_key(url: str, params: dict[str, str] | None = None) -> str:
    """Stable filesystem-safe key for a (url, params) request."""
    canonical = url
    if params:
        canonical += "?" + "&".join(f"{k}={params[k]}" for k in sorted(params))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:24]


class RateLimiter:
    """Enforce a minimum interval between network calls."""

    def __init__(self, min_interval_s: float) -> None:
        self.min_interval_s = max(0.0, min_interval_s)
        self._last: float | None = None

    def wait(self) -> None:
        if self._last is not None:
            remaining = self.min_interval_s - (time.monotonic() - self._last)
            if remaining > 0:
                time.sleep(remaining)
        self._last = time.monotonic()


class JsonCache:
    """Filesystem cache keyed by (source, url, params)."""

    def __init__(self, root: str | Path, source: str) -> None:
        self.dir = Path(root) / source
        self.source = source

    def _paths(self, key: str) -> tuple[Path, Path]:
        return self.dir / f"{key}.json", self.dir / f"{key}.prov.json"

    def get(
        self, url: str, params: dict[str, str], *, max_age_s: float | None = None
    ) -> str | None:
        payload, _ = self._paths(cache_key(url, params))
        if not payload.exists():
            return None
        if max_age_s is not None and time.time() - payload.stat().st_mtime > max_age_s:
            return None
        return payload.read_text(encoding="utf-8")

    def put(self, url: str, params: dict[str, str], text: str) -> None:
        payload, prov = self._paths(cache_key(url, params))
        payload.parent.mkdir(parents=True, exist_ok=True)
        payload.write_text(text, encoding="utf-8")
        prov.write_text(
            json.dumps(
                {
                    "source_id": self.source,
                    "url": url,
                    "params": params,
                    "fetched_at": datetime.now(UTC).isoformat(),
                    "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    def fetch(
        self,
        url: str,
        params: dict[str, str],
        produce: Callable[[], str],
        *,
        max_age_s: float | None = None,
        offline: bool = False,
        cacheable: Callable[[str], bool] | None = None,
    ) -> str:
        """Return the cached payload or produce (fetch), cache and return it.

        With ``offline=True`` a stale entry is still returned (never hits the network); a missing
        entry raises.
        """
        hit = self.get(url, params, max_age_s=max_age_s)
        if hit is not None:
            return hit
        if offline:
            stale = self.get(url, params)
            if stale is None:
                raise FileNotFoundError(f"offline and not cached: {url} {params}")
            return stale
        log.info("fetch %s %s", url, params)
        text = produce()
        if cacheable is None or cacheable(text):
            self.put(url, params, text)
        return text
