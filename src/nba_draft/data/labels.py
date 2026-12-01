"""Outcome labels for college player-seasons.

Two questions, two labels:

* ``tier`` — what the player BECAME in the NBA (talent): VORP summed over his first
  ``OUTCOME_WINDOW_SEASONS`` NBA seasons, bucketed into none / fringe / rotation / starter / star.
  Every season a player spent in college carries his eventual outcome, so a sophomore's line is
  judged by the player he turned into. Players who never reach meaningful NBA minutes are "none" —
  the model learns the 99% who don't make it, not just the survivors (no survivorship bias).
* ``draft_class`` — what the LEAGUE did on draft night right after that season (market):
  undrafted / second round / late first (15-30) / lottery (1-14).
"""

from __future__ import annotations

import polars as pl

from nba_draft.settings import (
    DRAFT_LABELS,
    MAX_DEBUT_LAG,
    MIN_NBA_MINUTES,
    OUTCOME_WINDOW_SEASONS,
    TIER_LABELS,
    TIER_VORP_EDGES,
)


def nba_outcomes(nba_seasons: pl.DataFrame) -> pl.DataFrame:
    """Per NBA player: debut season and value over the first N seasons from debut."""
    played = nba_seasons.filter(pl.col("minutes") > 0)
    debut = played.group_by("nba_id", maintain_order=True).agg(
        pl.col("season").min().alias("debut")
    )
    window = played.join(debut, on="nba_id").filter(
        pl.col("season") < pl.col("debut") + OUTCOME_WINDOW_SEASONS
    )
    return window.group_by("nba_id", maintain_order=True).agg(
        pl.col("debut").first(),
        pl.col("vorp").sum().round(2).alias("vorp_window"),
        pl.col("minutes").sum().alias("minutes_window"),
        pl.col("ebpm").filter(pl.col("minutes") >= 500).max().alias("peak_ebpm"),
        pl.col("season").max().alias("last_window_season"),
    )


def tier_expr(vorp: pl.Expr, minutes: pl.Expr) -> pl.Expr:
    e1, e2, e3 = TIER_VORP_EDGES
    return (
        pl.when(minutes.is_null() | (minutes < MIN_NBA_MINUTES))
        .then(pl.lit(TIER_LABELS[0]))
        .when(vorp < e1)
        .then(pl.lit(TIER_LABELS[1]))
        .when(vorp < e2)
        .then(pl.lit(TIER_LABELS[2]))
        .when(vorp < e3)
        .then(pl.lit(TIER_LABELS[3]))
        .otherwise(pl.lit(TIER_LABELS[4]))
    )


def draft_class_expr(pick: pl.Expr) -> pl.Expr:
    return (
        pl.when(pick.is_null())
        .then(pl.lit(DRAFT_LABELS[0]))
        .when(pick > 30)
        .then(pl.lit(DRAFT_LABELS[1]))
        .when(pick > 14)
        .then(pl.lit(DRAFT_LABELS[2]))
        .otherwise(pl.lit(DRAFT_LABELS[3]))
    )


def label_seasons(
    seasons: pl.DataFrame,
    links: pl.DataFrame,
    outcomes: pl.DataFrame,
    draft: pl.DataFrame,
) -> pl.DataFrame:
    """Attach nba_id, tier and draft labels to every college player-season.

    Adds ``vorp_window``, ``tier``, ``drafted_year``, ``pick`` (of the draft right after THIS
    season, else null) and ``draft_class``.
    """
    last = seasons.group_by("athlete_id", maintain_order=True).agg(
        pl.col("season").max().alias("last_season")
    )
    out = (
        seasons.join(last, on="athlete_id", how="left")
        .join(links, on="athlete_id", how="left")
        .join(outcomes, on="nba_id", how="left")
    )
    # Only an NBA career that starts soon after college counts as this player's outcome.
    on_time = pl.col("debut") <= pl.col("last_season") + 1 + MAX_DEBUT_LAG
    out = out.with_columns(
        pl.when(on_time).then(pl.col("vorp_window")).alias("vorp_window"),
        pl.when(on_time).then(pl.col("minutes_window")).alias("minutes_window"),
        pl.when(on_time).then(pl.col("peak_ebpm")).alias("peak_ebpm"),
    )
    out = out.with_columns(
        tier_expr(pl.col("vorp_window"), pl.col("minutes_window")).alias("tier"),
        pl.col("vorp_window").fill_null(0.0),
    )
    picks = draft.select("nba_id", pl.col("draft_year").alias("drafted_year"), "pick", "draft_team")
    out = out.join(picks, on="nba_id", how="left").with_columns(
        pl.when(pl.col("drafted_year") == pl.col("season")).then(pl.col("pick")).alias("pick_now")
    )
    return out.with_columns(draft_class_expr(pl.col("pick_now")).alias("draft_class")).drop(
        "debut", "last_window_season"
    )
