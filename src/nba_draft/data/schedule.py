"""Game results -> opponent-adjusted team strength (Simple Rating System).

A player's numbers mean more against strong opposition. The SRS solves, per season,
``margin = rating_home - rating_away + home_court`` over every game (margins capped at +-25 so
blowouts don't dominate, tiny ridge for stability). It replaced a raw team-net-rating feature:
on the temporal dev folds it cut the tier log-loss from 0.19 to 0.13 and lifted AUC from 0.92 to
0.95 (see README, "Resultados").
"""

from __future__ import annotations

import json
from datetime import date
from typing import Any

import numpy as np
import polars as pl

# (month, last day) of a college season, November -> April; Feb 29 is covered by the range end.
SEASON_MONTHS: tuple[tuple[int, int], ...] = (
    (11, 30),
    (12, 31),
    (1, 31),
    (2, 29),
    (3, 31),
    (4, 30),
)
MARGIN_CAP = 25.0


def month_ranges(season: int, until: date | None = None) -> list[tuple[date, date]]:
    """Monthly date ranges of ``season`` (the API caps a call at 3,000 games)."""
    out = []
    for m, last in SEASON_MONTHS:
        y = season - 1 if m >= 11 else season
        end_day = last if not (m == 2 and not _leap(y)) else 28
        start, end = date(y, m, 1), date(y, m, end_day)
        if until is None or start <= until:
            out.append((start, end))
    return out


def _leap(y: int) -> bool:
    return y % 4 == 0 and (y % 100 != 0 or y % 400 == 0)


def parse_games(raw: str, season: int) -> pl.DataFrame:
    rows: list[dict[str, Any]] = []
    for g in json.loads(raw):
        if g.get("homePoints") is None or g.get("awayPoints") is None:
            continue
        rows.append(
            {
                "season": season,
                "date": str(g.get("startDate") or "")[:10],
                "home": g.get("homeTeam"),
                "away": g.get("awayTeam"),
                "hp": float(g["homePoints"]),
                "ap": float(g["awayPoints"]),
                "neutral": bool(g.get("neutralSite")),
            }
        )
    schema = {
        "season": pl.Int64,
        "date": pl.Utf8,
        "home": pl.Utf8,
        "away": pl.Utf8,
        "hp": pl.Float64,
        "ap": pl.Float64,
        "neutral": pl.Boolean,
    }
    return pl.DataFrame(rows, schema=schema)


def srs_table(games: pl.DataFrame, ridge: float = 1.0) -> pl.DataFrame:
    """season, team, srs (points per game better than an average D-I team)."""
    # scipy is a build-only dependency: import it here so the web app never needs it.
    from scipy.sparse import csr_matrix, vstack
    from scipy.sparse.linalg import lsqr

    out = []
    for (season,), g in games.unique().group_by(["season"], maintain_order=True):
        teams = sorted(set(g["home"].to_list()) | set(g["away"].to_list()))
        idx = {t: i for i, t in enumerate(teams)}
        n, k = g.height, len(teams)
        rows = np.repeat(np.arange(n), 3)
        cols = np.empty(3 * n, dtype=int)
        vals = np.empty(3 * n)
        cols[0::3] = [idx[t] for t in g["home"].to_list()]
        cols[1::3] = [idx[t] for t in g["away"].to_list()]
        cols[2::3] = k  # home-court column
        vals[0::3], vals[1::3] = 1.0, -1.0
        vals[2::3] = (~g["neutral"].to_numpy()).astype(float)
        design = csr_matrix((vals, (rows, cols)), shape=(n, k + 1))
        margin = np.clip((g["hp"] - g["ap"]).to_numpy(), -MARGIN_CAP, MARGIN_CAP)
        reg = csr_matrix(np.sqrt(ridge) * np.eye(k + 1))
        sol = lsqr(vstack([design, reg]), np.concatenate([margin, np.zeros(k + 1)]))[0]
        r = sol[:k] - sol[:k].mean()
        out.append(pl.DataFrame({"season": [int(season)] * k, "team": teams, "srs": r}))
    if not out:
        return pl.DataFrame(schema={"season": pl.Int64, "team": pl.Utf8, "srs": pl.Float64})
    return pl.concat(out)
