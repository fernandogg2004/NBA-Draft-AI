"""Parse stats.nba.com payloads: draft history, player seasons (+ eBPM/VORP), rosters, standings.

eBPM is a transparent box plus-minus PROXY (documented heuristic weights over per-100 box stats,
league-centred per season), not Basketball-Reference's BPM, which can't be reproduced or scraped.
VORP uses the standard formula on top of it. Rankings from it are sensible (it tracks the NBA's
own PIE closely); absolute magnitudes are indicative.
"""

from __future__ import annotations

import json
from typing import Any

import polars as pl

from nba_draft.utils import name_key

REPLACEMENT_BPM = -2.0
BPM_SPREAD = 3.0  # std of real BPM among rotation players

# Heuristic per-100-possession weights (NOT fitted to RAPM). Defense is under-captured by box
# stats, so steals/blocks proxy it imperfectly.
_EBPM_WEIGHTS = {
    "pts100": 0.10,
    "ast100": 0.10,
    "oreb100": 0.07,
    "dreb100": 0.04,
    "stl100": 0.20,
    "blk100": 0.12,
    "tov100": -0.18,
}
_TS_ANCHOR, _TS_COEF = 0.55, 6.0


def result_frame(raw: str, index: int = 0) -> pl.DataFrame:
    """The ``index``-th result set of an nba_api JSON payload as a DataFrame."""
    data = json.loads(raw)
    sets = data.get("resultSets") or [data.get("resultSet")]
    rs = sets[index]
    if not rs or not rs.get("rowSet"):
        return pl.DataFrame({h: [] for h in (rs or {}).get("headers", [])})
    return pl.DataFrame(rs["rowSet"], schema=rs["headers"], orient="row", infer_schema_length=None)


def season_end_year(season: str) -> int:
    """'2025-26' -> 2026."""
    start = int(season.split("-")[0])
    return start + 1


def parse_draft(raw: str) -> pl.DataFrame:
    df = result_frame(raw)
    if df.height == 0:
        return pl.DataFrame(
            schema={
                "nba_id": pl.Int64,
                "name": pl.Utf8,
                "draft_year": pl.Int64,
                "pick": pl.Int64,
                "draft_team": pl.Utf8,
                "organization": pl.Utf8,
                "organization_type": pl.Utf8,
            }
        )
    return df.select(
        pl.col("PERSON_ID").cast(pl.Int64).alias("nba_id"),
        pl.col("PLAYER_NAME").cast(pl.Utf8).alias("name"),
        pl.col("SEASON").cast(pl.Int64).alias("draft_year"),
        pl.col("OVERALL_PICK").cast(pl.Int64).alias("pick"),
        pl.col("TEAM_ABBREVIATION").cast(pl.Utf8).alias("draft_team"),
        pl.col("ORGANIZATION").cast(pl.Utf8).alias("organization"),
        pl.col("ORGANIZATION_TYPE").cast(pl.Utf8).alias("organization_type"),
    )


def parse_player_season(base_raw: str, adv_raw: str, season: str) -> pl.DataFrame:
    """Season totals + per-100 rates + eBPM/VORP for every player in one NBA season."""
    base = result_frame(base_raw)
    adv = result_frame(adv_raw)
    f = pl.Float64
    b = base.select(
        pl.col("PLAYER_ID").cast(pl.Int64).alias("nba_id"),
        pl.col("PLAYER_NAME").cast(pl.Utf8).alias("name"),
        pl.col("TEAM_ABBREVIATION").cast(pl.Utf8).alias("team"),
        pl.col("GP").cast(pl.Int64).alias("gp"),
        pl.col("MIN").cast(f).alias("minutes"),
        *[
            pl.col(c).cast(f).alias(c.lower())
            for c in (
                "PTS",
                "AST",
                "OREB",
                "DREB",
                "STL",
                "BLK",
                "TOV",
                "PF",
                "FGM",
                "FGA",
                "FG3M",
                "FG3A",
                "FTM",
                "FTA",
            )
        ],
    )
    a = adv.select(
        pl.col("PLAYER_ID").cast(pl.Int64).alias("nba_id"),
        pl.col("POSS").cast(f).alias("poss"),
        pl.col("TS_PCT").cast(f).alias("ts"),
        pl.col("USG_PCT").cast(f).alias("usage"),
        pl.col("PIE").cast(f).alias("pie"),
    )
    df = b.join(a, on="nba_id", how="left").with_columns(
        pl.lit(season_end_year(season)).cast(pl.Int64).alias("season")
    )
    return add_ebpm(df)


def add_ebpm(df: pl.DataFrame) -> pl.DataFrame:
    """Attach league-centred eBPM (per season, minutes-weighted mean 0) and VORP."""
    poss = pl.when(pl.col("poss") > 0).then(pl.col("poss"))
    raw = pl.lit(0.0)
    for col, w in _EBPM_WEIGHTS.items():
        raw = raw + w * (pl.col(col.removesuffix("100")) / poss * 100.0).fill_null(0.0)
    raw = raw + _TS_COEF * (pl.col("ts").fill_null(_TS_ANCHOR) - _TS_ANCHOR)
    out = df.with_columns(raw.alias("_raw"))
    mean = (pl.col("_raw") * pl.col("minutes")).sum().over("season") / pl.col("minutes").sum().over(
        "season"
    )
    out = out.with_columns((pl.col("_raw") - mean).alias("_c")).drop("_raw")
    # The heuristic weights compress the spread (~1.2 BPM points of std); rescale per season so
    # rotation players spread like real BPM (std ~= 3), which keeps VORP on a familiar scale.
    qualified = pl.col("minutes") >= 0.3 * pl.col("minutes").max().over("season")
    spread = pl.col("_c").filter(qualified).std().over("season")
    out = out.with_columns((pl.col("_c") * (BPM_SPREAD / spread)).round(3).alias("ebpm")).drop("_c")
    # Standard VORP: (BPM + 2) x share of team minutes (player minutes / (48 x 82)).
    return out.with_columns(
        ((pl.col("ebpm") - REPLACEMENT_BPM) * pl.col("minutes") / (48.0 * 82.0))
        .round(3)
        .alias("vorp")
    )


def parse_player_index(raw: str) -> pl.DataFrame:
    """All NBA players ever: id, name, college, draft info, first season."""
    df = result_frame(raw)
    return df.select(
        pl.col("PERSON_ID").cast(pl.Int64).alias("nba_id"),
        (pl.col("PLAYER_FIRST_NAME") + " " + pl.col("PLAYER_LAST_NAME")).alias("name"),
        pl.col("COLLEGE").cast(pl.Utf8).alias("college"),
        pl.col("COUNTRY").cast(pl.Utf8).alias("country"),
        pl.col("DRAFT_YEAR").cast(pl.Int64, strict=False).alias("draft_year"),
        pl.col("DRAFT_NUMBER").cast(pl.Int64, strict=False).alias("pick"),
        pl.col("FROM_YEAR").cast(pl.Int64, strict=False).alias("from_year"),
    ).with_columns(pl.col("name").map_elements(name_key, return_dtype=pl.Utf8).alias("name_key"))


def _height_in(h: Any) -> float | None:
    """'6-10' -> 82.0."""
    try:
        ft, inch = str(h).split("-")
        return float(int(ft) * 12 + int(inch))
    except (ValueError, AttributeError):
        return None


def parse_team_roster(raw: str) -> pl.DataFrame:
    df = result_frame(raw)
    return df.select(
        pl.col("TeamID").cast(pl.Int64).alias("team_id"),
        pl.col("PLAYER_ID").cast(pl.Int64).alias("nba_id"),
        pl.col("PLAYER").cast(pl.Utf8).alias("name"),
        pl.col("POSITION").cast(pl.Utf8).alias("position"),
        pl.col("HEIGHT").map_elements(_height_in, return_dtype=pl.Float64).alias("height_in"),
        pl.col("WEIGHT").cast(pl.Float64, strict=False).alias("weight_lb"),
        pl.col("AGE").cast(pl.Float64, strict=False).alias("age"),
        pl.col("EXP").cast(pl.Utf8).alias("exp"),
    )


def parse_standings(raw: str) -> pl.DataFrame:
    df = result_frame(raw)
    return df.select(
        pl.col("TeamID").cast(pl.Int64).alias("team_id"),
        (pl.col("TeamCity") + " " + pl.col("TeamName")).alias("team_name"),
        pl.col("Conference").cast(pl.Utf8).alias("conference"),
        pl.col("WINS").cast(pl.Int64).alias("wins"),
        pl.col("LOSSES").cast(pl.Int64).alias("losses"),
        pl.col("WinPCT").cast(pl.Float64).alias("win_pct"),
    )
