"""Parse CollegeBasketballData payloads into tidy frames (one row per player-season).

Stats are kept as season TOTALS (not rates) so they can be pooled across seasons and shrunk
toward a prior before being turned into per-40 rates (see ``features.py``).
"""

from __future__ import annotations

import json
from datetime import date
from typing import Any

import polars as pl

from nba_draft.utils import name_key

COUNT_COLS: tuple[str, ...] = (
    "pts",
    "ast",
    "tov",
    "stl",
    "blk",
    "oreb",
    "dreb",
    "pf",
    "fgm",
    "fga",
    "fg3m",
    "fg3a",
    "ftm",
    "fta",
)

_SEASON_SCHEMA: dict[str, Any] = {
    "athlete_id": pl.Int64,
    "name": pl.Utf8,
    "team": pl.Utf8,
    "conference": pl.Utf8,
    "season": pl.Int64,
    "position": pl.Utf8,
    "games": pl.Int64,
    "starts": pl.Int64,
    "minutes": pl.Float64,
    **{c: pl.Float64 for c in COUNT_COLS},
    "usage": pl.Float64,
    "ortg": pl.Float64,
    "drtg": pl.Float64,
    "porpag": pl.Float64,
    "win_shares": pl.Float64,
}


def _num(v: Any) -> float | None:
    return None if v is None else float(v)


def parse_player_seasons(raw: str) -> pl.DataFrame:
    rows: list[dict[str, Any]] = []
    for r in json.loads(raw):
        reb = r.get("rebounds") or {}
        fg = r.get("fieldGoals") or {}
        fg3 = r.get("threePointFieldGoals") or {}
        ft = r.get("freeThrows") or {}
        ws = r.get("winShares") or {}
        rows.append(
            {
                "athlete_id": r.get("athleteId"),
                "name": r.get("name"),
                "team": r.get("team"),
                "conference": r.get("conference"),
                "season": r.get("season"),
                "position": r.get("position"),
                "games": r.get("games"),
                "starts": r.get("starts"),
                "minutes": _num(r.get("minutes")) or 0.0,
                "pts": _num(r.get("points")),
                "ast": _num(r.get("assists")),
                "tov": _num(r.get("turnovers")),
                "stl": _num(r.get("steals")),
                "blk": _num(r.get("blocks")),
                "oreb": _num(reb.get("offensive")),
                "dreb": _num(reb.get("defensive")),
                "pf": _num(r.get("fouls")),
                "fgm": _num(fg.get("made")),
                "fga": _num(fg.get("attempted")),
                "fg3m": _num(fg3.get("made")),
                "fg3a": _num(fg3.get("attempted")),
                "ftm": _num(ft.get("made")),
                "fta": _num(ft.get("attempted")),
                "usage": None if r.get("usage") is None else float(r["usage"]) / 100.0,
                "ortg": _num(r.get("offensiveRating")),
                "drtg": _num(r.get("defensiveRating")),
                "porpag": _num(r.get("PORPAG")),
                "win_shares": _num(ws.get("total")),
            }
        )
    df = pl.DataFrame(rows, schema=_SEASON_SCHEMA)
    # A player can appear twice in a season (mid-season transfer): keep the larger stint.
    return df.sort("minutes", descending=True).unique(
        ["athlete_id", "season"], keep="first", maintain_order=True
    )


def _draft_age(dob: str | None, season: int) -> float | None:
    """Age on draft day (late June) at the end of ``season``."""
    if not dob:
        return None
    try:
        born = date.fromisoformat(dob[:10])
    except ValueError:
        return None
    return round((date(season, 6, 25) - born).days / 365.25, 2)


def parse_rosters(raw: str) -> pl.DataFrame:
    """Rosters -> athlete_id, season, height_in, weight_lb, draft_age, start_season."""
    rows: list[dict[str, Any]] = []
    for team in json.loads(raw):
        season = int(team["season"])
        for p in team.get("players") or []:
            rows.append(
                {
                    "athlete_id": p.get("id"),
                    "season": season,
                    "height_in": _num(p.get("height")),
                    "weight_lb": _num(p.get("weight")),
                    "draft_age": _draft_age(p.get("dateOfBirth"), season),
                    "start_season": p.get("startSeason"),
                    "hometown_country": (p.get("hometown") or {}).get("country"),
                }
            )
    schema = {
        "athlete_id": pl.Int64,
        "season": pl.Int64,
        "height_in": pl.Float64,
        "weight_lb": pl.Float64,
        "draft_age": pl.Float64,
        "start_season": pl.Int64,
        "hometown_country": pl.Utf8,
    }
    df = pl.DataFrame(rows, schema=schema)
    # Plausibility guard against data-entry errors (heights in cm, etc.).
    df = df.with_columns(
        pl.when(pl.col("height_in").is_between(64, 92))
        .then(pl.col("height_in"))
        .alias("height_in"),
        pl.when(pl.col("weight_lb").is_between(130, 360))
        .then(pl.col("weight_lb"))
        .alias("weight_lb"),
        pl.when(pl.col("draft_age").is_between(16.5, 28))
        .then(pl.col("draft_age"))
        .alias("draft_age"),
    )
    return df.unique(["athlete_id", "season"], keep="first", maintain_order=True)


def parse_recruiting(raw: str) -> pl.DataFrame:
    """Recruiting rankings (247-style composite) for one high-school class."""
    rows: list[dict[str, Any]] = []
    for r in json.loads(raw):
        committed = r.get("committedTo") or {}
        rows.append(
            {
                "rec_athlete_id": r.get("athleteId"),
                "rec_name_key": name_key(r.get("name")),
                "rec_year": r.get("year"),
                "rec_rank": r.get("ranking"),
                "rec_stars": r.get("stars"),
                "rec_rating": _num(r.get("rating")),
                "rec_school": committed.get("name"),
            }
        )
    schema = {
        "rec_athlete_id": pl.Int64,
        "rec_name_key": pl.Utf8,
        "rec_year": pl.Int64,
        "rec_rank": pl.Int64,
        "rec_stars": pl.Int64,
        "rec_rating": pl.Float64,
        "rec_school": pl.Utf8,
    }
    return pl.DataFrame(rows, schema=schema)
