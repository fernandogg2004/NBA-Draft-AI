"""stats.nba.com client via ``nba_api`` (draft history, player seasons, rosters, standings).

stats.nba.com blocks most datacenter IPs, so pulls must run from a personal connection. Responses
are cached verbatim; endpoints for the NBA season in progress refresh every 12 hours.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

from nba_draft.ingest.cache import LIVE_MAX_AGE_S, JsonCache, RateLimiter

# Cloud builds set a short timeout: stats.nba.com tends to hang (not refuse) blocked IPs.
_TIMEOUT = int(os.environ.get("NBA_DRAFT_NBA_TIMEOUT", "60"))
_RETRIES = int(os.environ.get("NBA_DRAFT_NBA_RETRIES", "3"))


def _has_rows(text: str) -> bool:
    data = json.loads(text)
    sets = data.get("resultSets") or [data.get("resultSet") or {}]
    return any(s.get("rowSet") for s in sets)


class NbaClient:
    def __init__(
        self, cache_root: str | Path, *, live_season: str | None = None, offline: bool = False
    ) -> None:
        self.cache = JsonCache(cache_root, "nba_stats")
        self.live_season = live_season
        self.offline = offline
        self._rate = RateLimiter(1.0)

    def _get(
        self,
        name: str,
        params: dict[str, str],
        make: Callable[[], Any],
        *,
        live: bool = False,
        cacheable: Callable[[str], bool] | None = None,
    ) -> str:
        def produce() -> str:
            self._rate.wait()
            last: Exception | None = None
            for _ in range(_RETRIES):  # stats.nba.com is flaky; retry a couple of times
                try:
                    return str(make().get_json())
                except Exception as exc:  # noqa: BLE001 - network / parse hiccups
                    last = exc
                    self._rate.wait()
            raise RuntimeError(f"{name} failed: {last}") from last

        return self.cache.fetch(
            f"nba_api://{name}",
            params,
            produce,
            max_age_s=LIVE_MAX_AGE_S if live else None,
            offline=self.offline,
            cacheable=cacheable,
        )

    def draft_history(self, year: int) -> str:
        from nba_api.stats.endpoints import drafthistory

        return self._get(
            "DraftHistory",
            {"season": str(year)},
            lambda: drafthistory.DraftHistory(season_year_nullable=str(year), timeout=_TIMEOUT),
            cacheable=_has_rows,  # a draft not yet held comes back empty: don't freeze that
        )

    def player_season_stats(self, season: str, measure_type: str = "Base") -> str:
        """LeagueDashPlayerStats totals for one season ('2025-26'); Base or Advanced."""
        from nba_api.stats.endpoints import leaguedashplayerstats

        return self._get(
            "LeagueDashPlayerStats",
            {"season": season, "measure_type": measure_type},
            lambda: leaguedashplayerstats.LeagueDashPlayerStats(
                season=season, measure_type_detailed_defense=measure_type, timeout=_TIMEOUT
            ),
            live=season == self.live_season,
        )

    def player_index(self, season: str) -> str:
        """Every player who ever played (with college + draft info), as of ``season``."""
        from nba_api.stats.endpoints import playerindex

        return self._get(
            "PlayerIndex",
            {"season": season, "historical": "1"},
            lambda: playerindex.PlayerIndex(
                season=season, historical_nullable="1", timeout=_TIMEOUT
            ),
            live=season == self.live_season,
        )

    def team_roster(self, team_id: int, season: str) -> str:
        from nba_api.stats.endpoints import commonteamroster

        return self._get(
            "CommonTeamRoster",
            {"team_id": str(team_id), "season": season},
            lambda: commonteamroster.CommonTeamRoster(
                team_id=team_id, season=season, timeout=_TIMEOUT
            ),
            live=season == self.live_season,
        )

    def standings(self, season: str) -> str:
        from nba_api.stats.endpoints import leaguestandingsv3

        return self._get(
            "LeagueStandingsV3",
            {"season": season},
            lambda: leaguestandingsv3.LeagueStandingsV3(season=season, timeout=_TIMEOUT),
            live=season == self.live_season,
        )
