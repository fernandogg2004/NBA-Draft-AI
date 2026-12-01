"""How good is the board EARLY in the season? Back-testing with historical snapshots.

The live board is built from a few weeks of games, while the model is evaluated on full
seasons. CollegeBasketballData serves season stats up to any date, so for past seasons we can
rebuild exactly the board we would have published on today's calendar date (e.g. 1 December),
score it with the evaluation model (trained only on older seasons) and compare against what the
players became. The same machinery tunes the live-season smoothing (``tune_live_smoothing``).
"""

from __future__ import annotations

from datetime import date
from typing import Any

import polars as pl

from nba_draft.data import college
from nba_draft.data.pull import RawData
from nba_draft.evaluate import talent_metrics
from nba_draft.features import build_features
from nba_draft.ingest.cbd import CbdClient
from nba_draft.models import OrdinalModel
from nba_draft.settings import LIVE_SHRINK_MINUTES, MIN_MINUTES_POOL, PREV_SEASON_WEIGHT

HISTORY_SEASONS = 6  # seasons of context needed for class year / pooling / norms


def snapshot_date(season: int, today: date) -> date | None:
    """Same calendar date as ``today`` inside college season ``season`` (None in the off-season)."""
    if today.month >= 11:
        return date(season - 1, today.month, today.day)
    if today.month <= 3:
        return date(season, today.month, today.day)
    return None  # April-October: the season is over or not started


def snapshot(cbd: CbdClient, season: int, cutoff: date) -> pl.DataFrame:
    return college.parse_player_seasons(cbd.player_season_stats_until(season, cutoff))


def early_features(
    raw: RawData,
    season: int,
    snap: pl.DataFrame,
    cutoff: date,
    *,
    live_shrink: float = LIVE_SHRINK_MINUTES,
    prev_weight: float = PREV_SEASON_WEIGHT,
) -> pl.DataFrame:
    """Features of ``season`` as they would have looked with only the ``snap`` stats."""
    hist = raw.college_seasons.filter(
        pl.col("season").is_between(season - HISTORY_SEASONS, season - 1)
    )
    cols = raw.college_seasons.columns
    seasons = pl.concat([hist, snap.select(cols).cast(raw.college_seasons.schema)])
    games = None
    if raw.games is not None:
        # Only the games already played on the snapshot date shape the team strength.
        played = raw.games.filter(
            (pl.col("season") != season) | (pl.col("date") <= cutoff.isoformat())
        )
        games = played.filter(pl.col("season").is_between(season - HISTORY_SEASONS, season))
    feats = build_features(
        seasons,
        raw.rosters,
        raw.recruiting,
        live_season=season,
        games=games,
        live_shrink=live_shrink,
        prev_weight=prev_weight,
    )
    return feats.filter(pl.col("season") == season, pl.col("minutes") >= MIN_MINUTES_POOL)


def early_metrics(
    model: OrdinalModel,
    raw: RawData,
    labelled: pl.DataFrame,
    snaps: dict[int, tuple[date, pl.DataFrame]],
    **smoothing: float,
) -> dict[str, Any]:
    """Talent metrics of the snapshot boards, labelled with what the players became."""
    labels = labelled.select("athlete_id", "season", "tier", "pick_now", "vorp_window")
    parts = [
        early_features(raw, s, snap, cutoff, **smoothing).join(labels, on=["athlete_id", "season"])
        for s, (cutoff, snap) in snaps.items()
    ]
    return talent_metrics(model, pl.concat(parts, how="diagonal_relaxed"))


def tune_live_smoothing(
    model: OrdinalModel,
    raw: RawData,
    labelled: pl.DataFrame,
    snaps: dict[int, tuple[date, pl.DataFrame]],
    shrinks: tuple[float, ...] = (150.0, 350.0, 600.0, 1000.0),
    weights: tuple[float, ...] = (0.25, 0.5, 1.0),
) -> list[dict[str, Any]]:
    """Grid over (live_shrink, prev_weight); run it on VALIDATION seasons, not the test ones."""
    out = []
    for k in shrinks:
        for w in weights:
            m = early_metrics(model, raw, labelled, snaps, live_shrink=k, prev_weight=w)
            out.append({"live_shrink": k, "prev_weight": w, **m})
    return out
