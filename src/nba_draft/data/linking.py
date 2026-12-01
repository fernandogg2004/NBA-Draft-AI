"""Link college athletes (CollegeBasketballData) to NBA players (stats.nba.com).

There is no shared id, so linking is by normalized name inside a plausible time window: a player's
last college season must fall in the two seasons before his NBA entry (draft year for drafted
players, debut season for undrafted ones). The school is used only to break ties; ambiguous
names that the school can't resolve stay unlinked rather than risk a wrong label.
"""

from __future__ import annotations

import polars as pl

from nba_draft.utils import name_key, school_key


def athlete_summary(seasons: pl.DataFrame) -> pl.DataFrame:
    """One row per college athlete: name key, last season and the schools he played for."""
    return (
        seasons.sort("season")
        .group_by("athlete_id", maintain_order=True)
        .agg(
            pl.col("name").last(),
            pl.col("season").max().alias("last_season"),
            pl.col("team").unique(maintain_order=True).alias("teams"),
        )
        .with_columns(pl.col("name").map_elements(name_key, return_dtype=pl.Utf8).alias("name_key"))
    )


def nba_candidates(player_index: pl.DataFrame, draft: pl.DataFrame) -> pl.DataFrame:
    """NBA people a college athlete could become: every drafted player + every NBA player.

    ``entry_year`` is the draft year for drafted players, else the end year of the debut season.
    """
    drafted = draft.select(
        "nba_id",
        pl.col("name").map_elements(name_key, return_dtype=pl.Utf8).alias("name_key"),
        pl.col("organization").alias("school"),
        pl.col("draft_year").alias("entry_year"),
    )
    undrafted = player_index.filter(pl.col("draft_year").is_null()).select(
        "nba_id",
        "name_key",
        pl.col("college").alias("school"),
        (pl.col("from_year") + 1).alias("entry_year"),
    )
    return pl.concat([drafted, undrafted]).unique("nba_id", keep="first", maintain_order=True)


def link_athletes(seasons: pl.DataFrame, candidates: pl.DataFrame) -> pl.DataFrame:
    """Return athlete_id -> nba_id for confidently linked pairs."""
    athletes = athlete_summary(seasons)
    pairs = athletes.join(candidates, on="name_key", how="inner").filter(
        pl.col("last_season").is_between(pl.col("entry_year") - 2, pl.col("entry_year"))
    )
    if pairs.height == 0:
        return pl.DataFrame(schema={"athlete_id": pl.Int64, "nba_id": pl.Int64})

    def school_match(row: dict[str, object]) -> bool:
        target = school_key(str(row["school"] or ""))
        teams = row["teams"] or []
        assert isinstance(teams, list)
        return bool(target) and any(
            target in school_key(t) or school_key(t) in target for t in teams if t
        )

    pairs = pairs.with_columns(
        pl.struct("school", "teams")
        .map_elements(school_match, return_dtype=pl.Boolean)
        .alias("school_ok")
    )
    # Ambiguity in either direction (two athletes share an NBA name in the window, or one athlete
    # fits two NBA players) is resolved by the school; if the school can't single one out, drop.
    pairs = pairs.with_columns(
        pl.len().over("athlete_id").alias("n_a"),
        pl.col("school_ok").sum().over("athlete_id").alias("s_a"),
        pl.len().over("nba_id").alias("n_n"),
        pl.col("school_ok").sum().over("nba_id").alias("s_n"),
    )
    ok_a = (pl.col("n_a") == 1) | (pl.col("school_ok") & (pl.col("s_a") == 1))
    ok_n = (pl.col("n_n") == 1) | (pl.col("school_ok") & (pl.col("s_n") == 1))
    return pairs.filter(ok_a & ok_n).select("athlete_id", "nba_id")
