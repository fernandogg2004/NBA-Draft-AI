"""CollegeBasketballData.com client (NCAA D-I player stats, rosters, recruiting rankings).

Free API key at https://collegebasketballdata.com/key, read from ``CBD_API_KEY``. Each endpoint is
one bulk call per season, cached on disk; the season in progress is refreshed every 12 hours.
"""

from __future__ import annotations

import os
from datetime import date
from pathlib import Path

from nba_draft.ingest.cache import LIVE_MAX_AGE_S, JsonCache, RateLimiter

BASE_URL = "https://api.collegebasketballdata.com"
API_KEY_ENV = "CBD_API_KEY"


class MissingApiKeyError(RuntimeError):
    """No CollegeBasketballData API key is configured."""


class CbdClient:
    def __init__(
        self,
        cache_root: str | Path,
        *,
        live_season: int | None = None,
        api_key: str | None = None,
        offline: bool = False,
    ) -> None:
        self.api_key = api_key or os.environ.get(API_KEY_ENV)
        self.offline = offline
        if not self.api_key and not offline:
            raise MissingApiKeyError(
                f"Set {API_KEY_ENV} (free key: https://collegebasketballdata.com/key)."
            )
        self.cache = JsonCache(cache_root, "college_bb_data")
        self.live_season = live_season
        self._rate = RateLimiter(0.5)

    def _get(self, path: str, params: dict[str, str], *, live: bool) -> str:
        url = BASE_URL + path

        def produce() -> str:
            import requests

            self._rate.wait()
            resp = requests.get(
                url,
                params=params,
                headers={"Authorization": f"Bearer {self.api_key}", "Accept": "application/json"},
                timeout=120,
            )
            resp.raise_for_status()
            return resp.text

        return self.cache.fetch(
            url, params, produce, max_age_s=LIVE_MAX_AGE_S if live else None, offline=self.offline
        )

    def player_season_stats(self, season: int) -> str:
        return self._get(
            "/stats/player/season", {"season": str(season)}, live=season == self.live_season
        )

    def player_season_stats_until(self, season: int, until: date) -> str:
        """Season stats accumulated up to ``until`` (historical snapshots for back-testing)."""
        params = {
            "season": str(season),
            "startDateRange": f"{season - 1}-10-01",
            "endDateRange": until.isoformat(),
        }
        return self._get("/stats/player/season", params, live=False)

    def games(self, season: int, start: date, end: date) -> str:
        """Game results between two dates (the API returns at most 3,000 games per call)."""
        params = {
            "season": str(season),
            "startDateRange": start.isoformat(),
            "endDateRange": end.isoformat(),
        }
        return self._get("/games", params, live=season == self.live_season)

    def rosters(self, season: int) -> str:
        return self._get("/teams/roster", {"season": str(season)}, live=season == self.live_season)

    def recruiting(self, year: int) -> str:
        """Recruiting class of high-school graduation ``year`` (enters college in season year+1)."""
        return self._get("/recruiting/players", {"year": str(year)}, live=False)
