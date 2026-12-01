"""balldontlie.io client: current NBA standings computed from game results (free tier).

stats.nba.com blocks cloud runners, so the scheduled build can't refresh the standings that set
the draft order and each team's situation. balldontlie's free tier (API key from a free account,
``BALLDONTLIE_API_KEY``) serves every game with its final score, which is enough to rebuild the
win-loss table. Its terms allow caching and reuse; the free rate limit is 5 requests a minute.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import polars as pl

from nba_draft.ingest.cache import LIVE_MAX_AGE_S, JsonCache, RateLimiter

BASE_URL = "https://api.balldontlie.io/v1"
API_KEY_ENV = "BALLDONTLIE_API_KEY"


class BdlClient:
    def __init__(self, cache_root: str | Path, api_key: str | None = None) -> None:
        self.api_key = api_key or os.environ.get(API_KEY_ENV)
        if not self.api_key:
            raise RuntimeError(f"Set {API_KEY_ENV} (free key at https://app.balldontlie.io).")
        self.cache = JsonCache(cache_root, "balldontlie")
        self._rate = RateLimiter(12.5)  # free tier: 5 requests per minute

    def season_games(self, season_start_year: int) -> list[dict[str, object]]:
        """All regular-season games of the season starting in ``season_start_year``."""
        import requests

        games: list[dict[str, object]] = []
        cursor: str | None = None
        while True:
            params = {"seasons[]": str(season_start_year), "postseason": "false", "per_page": "100"}
            if cursor:
                params["cursor"] = cursor

            def produce(p: dict[str, str] = params) -> str:
                self._rate.wait()
                resp = requests.get(
                    f"{BASE_URL}/games",
                    params=p,
                    timeout=60,
                    headers={"Authorization": str(self.api_key)},
                )
                resp.raise_for_status()
                return resp.text

            page = json.loads(
                self.cache.fetch(f"{BASE_URL}/games", params, produce, max_age_s=LIVE_MAX_AGE_S)
            )
            games.extend(page.get("data", []))
            cursor = (page.get("meta") or {}).get("next_cursor")
            if not cursor:
                return games


def standings_from_games(games: list[dict[str, object]]) -> pl.DataFrame:
    """Wins/losses per team abbreviation from finished games."""
    record: dict[str, list[int]] = {}
    for g in games:
        if str(g.get("status", "")).lower() != "final":
            continue
        home, away = g["home_team"], g["visitor_team"]
        hs, vs = int(g["home_team_score"]), int(g["visitor_team_score"])  # type: ignore[call-overload]
        h = str(home["abbreviation"])  # type: ignore[index]
        v = str(away["abbreviation"])  # type: ignore[index]
        for team in (h, v):
            record.setdefault(team, [0, 0])
        record[h if hs > vs else v][0] += 1
        record[v if hs > vs else h][1] += 1
    rows = [{"team_abbr": t, "wins": w, "losses": lo} for t, (w, lo) in record.items()]
    return pl.DataFrame(
        rows, schema={"team_abbr": pl.Utf8, "wins": pl.Int64, "losses": pl.Int64}
    ).with_columns((pl.col("wins") / (pl.col("wins") + pl.col("losses"))).alias("win_pct"))


def refresh_standings(standings: pl.DataFrame, fresh: pl.DataFrame) -> pl.DataFrame:
    """Replace W/L in an nba_api-shaped standings frame (keyed by team_id) with ``fresh``."""
    from nba_api.stats.static import teams as static_teams

    ids = pl.DataFrame(
        [
            {"team_id": int(t["id"]), "team_abbr": t["abbreviation"]}
            for t in static_teams.get_teams()
        ]
    )
    new = fresh.join(ids, on="team_abbr").select("team_id", "wins", "losses", "win_pct")
    if new.height < 30:
        raise ValueError(f"balldontlie standings cover only {new.height} teams")
    return standings.drop("wins", "losses", "win_pct").join(new, on="team_id")
