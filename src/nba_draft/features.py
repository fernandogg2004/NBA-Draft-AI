"""Feature engineering for college player-seasons.

Everything here uses information available DURING the college season (no draft pick, no Combine,
no NBA data), so the same features exist for the class being projected.

* Rates are per-40 minutes and shrunk toward the season/position average with
  ``SHRINK_MINUTES`` pseudo-minutes (a 6-game freshman can't post a 40-point-per-40 outlier);
  shooting percentages are shrunk by attempts in the same way.
* Rates are z-scored within season (the 3-point era moved league averages a lot). The season in
  progress is scaled with the previous season's reference so partial samples don't move it.
* For the season in progress, a returning player's totals are pooled with last season's at weight
  ``PREV_SEASON_WEIGHT`` to stabilise early-season samples.
"""

from __future__ import annotations

import polars as pl

from nba_draft.data.college import COUNT_COLS
from nba_draft.data.schedule import srs_table
from nba_draft.settings import LIVE_SHRINK_MINUTES, PREV_SEASON_WEIGHT, SHRINK_MINUTES
from nba_draft.utils import name_key, school_key

QUALIFIED_MINUTES = 200.0
UNRANKED = 700  # recruiting rank given to players outside the published rankings
REC_COVERAGE_START = 2009  # first college season whose freshmen have recruiting rankings

RATE_FEATURES: tuple[str, ...] = (
    "pts40",
    "ast40",
    "tov40",
    "stl40",
    "blk40",
    "oreb40",
    "dreb40",
    "pf40",
    "fga40",
    "fg3a40",
    "fta40",
    "fg2_pct",
    "fg3_pct",
    "ft_pct",
    "ts_pct",
    "ast_tov",
    "fg3a_rate",
    "ft_rate",
    "usage",
    "ortg",
    "drtg",
    "porpag",
    "ws40",
)
FEATURES: tuple[str, ...] = (
    *(f"z_{c}" for c in RATE_FEATURES),
    "mpg",
    "start_rate",
    "class_year",
    "height_in",
    "weight_lb",
    "rec_rank",
    "rec_stars",
    "hs_years",
    "srs",
    "conf_srs",
    "pos_code",
)
FEATURE_LABELS_ES: dict[str, str] = {
    "z_pts40": "Puntos /40",
    "z_ast40": "Asistencias /40",
    "z_tov40": "Pérdidas /40",
    "z_stl40": "Robos /40",
    "z_blk40": "Tapones /40",
    "z_oreb40": "Rebote ofensivo /40",
    "z_dreb40": "Rebote defensivo /40",
    "z_pf40": "Faltas /40",
    "z_fga40": "Tiros de campo /40",
    "z_fg3a40": "Triples intentados /40",
    "z_fta40": "Tiros libres intentados /40",
    "z_fg2_pct": "% de 2",
    "z_fg3_pct": "% de 3",
    "z_ft_pct": "% tiros libres",
    "z_ts_pct": "True shooting %",
    "z_ast_tov": "Asistencias/pérdidas",
    "z_fg3a_rate": "Tasa de triples",
    "z_ft_rate": "Tasa de tiros libres",
    "z_usage": "Uso",
    "z_ortg": "Rating ofensivo",
    "z_drtg": "Rating defensivo",
    "z_porpag": "PORPAG",
    "z_ws40": "Win shares /40",
    "mpg": "Minutos por partido",
    "start_rate": "% titularidades",
    "class_year": "Año universitario",
    "draft_age": "Edad en el draft",
    "height_in": "Altura",
    "weight_lb": "Peso",
    "rec_rank": "Ranking de reclutamiento",
    "rec_stars": "Estrellas (recruit)",
    "hs_years": "Años desde el instituto (edad)",
    "is_international": "Internacional",
    "srs": "Nivel del equipo (SRS)",
    "conf_srs": "Nivel de la conferencia (SRS)",
    "pos_code": "Posición",
}
# Lower is better for these rate features (for display: flip the sign of the z-score).
LOWER_IS_BETTER = frozenset({"z_tov40", "z_pf40", "z_drtg"})

_POS_CODE = {
    "G": 0.0,
    "PG": 0.0,
    "SG": 0.5,
    "GF": 1.0,
    "F": 1.5,
    "SF": 1.0,
    "PF": 1.75,
    "FC": 2.0,
    "C": 2.5,
    "Guard": 0.0,
    "Forward": 1.5,
    "Center": 2.5,
}


def position_group(pos: str | None) -> str:
    code = _POS_CODE.get(str(pos or "").strip(), 1.5)
    return "G" if code < 0.75 else ("C" if code >= 2.0 else "F")


_POOLED_TOTALS = (*COUNT_COLS, "minutes", "games", "starts", "win_shares")
_POOLED_RATINGS = ("usage", "ortg", "drtg", "porpag")


def pool_with_previous(
    current: pl.DataFrame, previous: pl.DataFrame, weight: float = PREV_SEASON_WEIGHT
) -> pl.DataFrame:
    """Add last season's totals (weighted) to the season in progress, per athlete."""
    w = weight
    prev = previous.select(
        "athlete_id",
        *[(pl.col(c) * w).alias(f"_p_{c}") for c in _POOLED_TOTALS],
        *[(pl.col(c) * pl.col("minutes") * w).alias(f"_pw_{c}") for c in _POOLED_RATINGS],
    )
    out = current.join(prev, on="athlete_id", how="left")
    exprs: list[pl.Expr] = []
    for c in _POOLED_TOTALS:
        exprs.append((pl.col(c).fill_null(0) + pl.col(f"_p_{c}").fill_null(0)).alias(c))
    tot_min = pl.col("minutes").fill_null(0) + pl.col("_p_minutes").fill_null(0)
    for c in _POOLED_RATINGS:
        weighted = pl.col(c) * pl.col("minutes") + pl.col(f"_pw_{c}").fill_null(0)
        exprs.append(pl.when(tot_min > 0).then(weighted / tot_min).otherwise(pl.col(c)).alias(c))
    out = out.with_columns(exprs)
    return out.drop([c for c in out.columns if c.startswith("_p")])


def _rates(
    df: pl.DataFrame, live_season: int | None, live_shrink: float = LIVE_SHRINK_MINUTES
) -> pl.DataFrame:
    """Shrunk per-40 rates and shooting percentages (heavier shrinkage for the live season)."""
    df = df.with_columns(
        pl.col("position").map_elements(position_group, return_dtype=pl.Utf8).alias("pos_group"),
        pl.col("position")
        .map_elements(lambda p: _POS_CODE.get(str(p or "").strip(), 1.5), return_dtype=pl.Float64)
        .alias("pos_code"),
    )
    qualified = pl.col("minutes") >= QUALIFIED_MINUTES
    k = pl.when(pl.col("season") == (live_season or -1)).then(live_shrink).otherwise(SHRINK_MINUTES)
    out = df
    for c in COUNT_COLS:
        prior = (
            pl.col(c).filter(qualified).sum() / pl.col("minutes").filter(qualified).sum()
        ).over("season", "pos_group")
        out = out.with_columns(
            ((pl.col(c).fill_null(0) + k * prior) / (pl.col("minutes") + k) * 40.0).alias(f"_{c}40")
        )

    def pct(made: str, att: str, pseudo: float) -> pl.Expr:
        prior = (pl.col(made).filter(qualified).sum() / pl.col(att).filter(qualified).sum()).over(
            "season"
        )
        return (pl.col(made).fill_null(0) + pseudo * prior) / (pl.col(att).fill_null(0) + pseudo)

    out = out.with_columns(
        pl.col("fgm").fill_null(0).sub(pl.col("fg3m").fill_null(0)).alias("fg2m"),
        pl.col("fga").fill_null(0).sub(pl.col("fg3a").fill_null(0)).alias("fg2a"),
    )
    return out.with_columns(
        pl.col("_pts40").alias("pts40"),
        pl.col("_ast40").alias("ast40"),
        pl.col("_tov40").alias("tov40"),
        pl.col("_stl40").alias("stl40"),
        pl.col("_blk40").alias("blk40"),
        pl.col("_oreb40").alias("oreb40"),
        pl.col("_dreb40").alias("dreb40"),
        pl.col("_pf40").alias("pf40"),
        pl.col("_fga40").alias("fga40"),
        pl.col("_fg3a40").alias("fg3a40"),
        pl.col("_fta40").alias("fta40"),
        pct("fg2m", "fg2a", 50.0).alias("fg2_pct"),
        pct("fg3m", "fg3a", 30.0).alias("fg3_pct"),
        pct("ftm", "fta", 30.0).alias("ft_pct"),
        (pl.col("_pts40") / (2.0 * (pl.col("_fga40") + 0.44 * pl.col("_fta40")))).alias("ts_pct"),
        (pl.col("_ast40") / pl.col("_tov40").clip(lower_bound=0.3)).alias("ast_tov"),
        (pl.col("_fg3a40") / pl.col("_fga40").clip(lower_bound=0.1)).alias("fg3a_rate"),
        (pl.col("_fta40") / pl.col("_fga40").clip(lower_bound=0.1)).alias("ft_rate"),
        (pl.col("win_shares").fill_null(0) / (pl.col("minutes") + k) * 40.0).alias("ws40"),
        (pl.col("minutes") / pl.col("games").clip(lower_bound=1)).alias("mpg"),
        (pl.col("starts").fill_null(0) / pl.col("games").clip(lower_bound=1)).alias("start_rate"),
    ).drop([f"_{c}40" for c in COUNT_COLS] + ["fg2m", "fg2a"])


def _season_norms(df: pl.DataFrame, live_season: int | None) -> pl.DataFrame:
    """Per-season mean/std of each rate among qualified players (live season -> previous)."""
    q = df.filter(pl.col("minutes") >= QUALIFIED_MINUTES)
    norms = q.group_by("season", maintain_order=True).agg(
        *[pl.col(c).mean().alias(f"m_{c}") for c in RATE_FEATURES],
        *[pl.col(c).std().alias(f"s_{c}") for c in RATE_FEATURES],
    )
    if live_season is not None:
        prev = norms.filter(pl.col("season") == live_season - 1)
        if prev.height:
            norms = pl.concat(
                [
                    norms.filter(pl.col("season") != live_season),
                    prev.with_columns(pl.lit(live_season).cast(pl.Int64).alias("season")),
                ]
            )
    return norms


def _team_context(df: pl.DataFrame, games: pl.DataFrame | None) -> pl.DataFrame:
    """Opponent-adjusted team strength (SRS) and its conference average."""
    if games is None or games.height == 0:
        return df.with_columns(
            pl.lit(None, dtype=pl.Float64).alias("srs"),
            pl.lit(None, dtype=pl.Float64).alias("conf_srs"),
        )
    srs = srs_table(games)
    out = df.join(srs, on=["season", "team"], how="left")
    return out.with_columns(pl.col("srs").mean().over("season", "conference").alias("conf_srs"))


def _same_school(a: str | None, b: str | None) -> bool:
    ka, kb = school_key(a), school_key(b)
    return bool(ka and kb) and (ka in kb or kb in ka)


def _attach_recruiting(df: pl.DataFrame, recruiting: pl.DataFrame) -> pl.DataFrame:
    """Link each athlete to his high-school recruiting ranking (by id, else name + class)."""
    first = (
        df.group_by("athlete_id", maintain_order=True)
        .agg(
            pl.col("season").min().alias("first_season"),
            pl.col("name").first(),
            pl.col("team").first().alias("first_team"),
        )
        .with_columns(pl.col("name").map_elements(name_key, return_dtype=pl.Utf8).alias("nk"))
    )
    rec = recruiting.drop_nulls("rec_rank").sort("rec_rank")
    by_id = (
        rec.drop_nulls("rec_athlete_id")
        .unique("rec_athlete_id", keep="first", maintain_order=True)
        .select(pl.col("rec_athlete_id").alias("athlete_id"), "rec_rank", "rec_stars", "rec_year")
    )
    by_name = (
        first.join(rec, left_on="nk", right_on="rec_name_key", how="inner")
        .filter(pl.col("rec_year").is_between(pl.col("first_season") - 2, pl.col("first_season")))
        # A namesake at another school is a different person: require the committed school
        # to match the first college team when the ranking lists one.
        .filter(
            pl.col("rec_school").is_null()
            | pl.struct("rec_school", "first_team").map_elements(
                lambda r: _same_school(r["rec_school"], r["first_team"]), return_dtype=pl.Boolean
            )
        )
        .sort("athlete_id", "rec_rank")
        .unique("athlete_id", keep="first", maintain_order=True)
        .select("athlete_id", "rec_rank", "rec_stars", "rec_year")
    )
    linked = pl.concat([by_id, by_name.join(by_id, on="athlete_id", how="anti")])
    # Rankings only exist for classes entering from REC_COVERAGE_START on: before that "not
    # ranked" means "unknown" (null), afterwards it means "outside the published top-N".
    covered = pl.col("athlete_id").is_in(
        first.filter(pl.col("first_season") >= REC_COVERAGE_START)["athlete_id"].implode()
    )
    return df.join(linked, on="athlete_id", how="left").with_columns(
        pl.when(covered)
        .then(pl.col("rec_rank").fill_null(UNRANKED))
        .cast(pl.Float64)
        .alias("rec_rank"),
        pl.when(covered).then(pl.col("rec_stars").fill_null(0)).cast(pl.Float64).alias("rec_stars"),
        # Age proxy: seasons since high-school graduation (reclassified / gap-year players
        # included). Exact birthdates are not available for current college players.
        (pl.col("season") - pl.col("rec_year")).cast(pl.Float64).alias("hs_years"),
    )


def build_features(
    seasons: pl.DataFrame,
    rosters: pl.DataFrame,
    recruiting: pl.DataFrame,
    *,
    live_season: int | None = None,
    games: pl.DataFrame | None = None,
    live_shrink: float = LIVE_SHRINK_MINUTES,
    prev_weight: float = PREV_SEASON_WEIGHT,
) -> pl.DataFrame:
    """Feature table: one row per athlete-season with every column in ``FEATURES``.

    If ``live_season`` is given, its rows are pooled with each athlete's previous season
    (``prev_weight``) and shrunk with ``live_shrink`` pseudo-minutes.
    """
    df = seasons
    if live_season is not None and (df["season"] == live_season).any():
        cur = pool_with_previous(
            df.filter(pl.col("season") == live_season),
            df.filter(pl.col("season") == live_season - 1),
            prev_weight,
        )
        cur = cur.select(df.columns).cast(df.schema)
        df = pl.concat([df.filter(pl.col("season") != live_season), cur])

    df = df.join(rosters, on=["athlete_id", "season"], how="left")
    # Class year: seasons since the athlete first appears in D-I (ids survive transfers); the
    # roster's start season (which resets on a transfer) can only push it later.
    first_seen = pl.col("season").min().over("athlete_id")
    df = df.with_columns(
        pl.max_horizontal(
            pl.col("season") - first_seen + 1,
            (pl.col("season") - pl.col("start_season") + 1).fill_null(1),
        )
        .clip(1, 6)
        .cast(pl.Float64)
        .alias("class_year"),
        (pl.col("hometown_country").is_not_null() & (pl.col("hometown_country") != "USA"))
        .cast(pl.Float64)
        .alias("is_international"),
    )
    df = _rates(df, live_season, live_shrink)
    df = _team_context(df, games)
    df = _attach_recruiting(df, recruiting)
    norms = _season_norms(df, live_season)
    df = df.join(norms, on="season", how="left").with_columns(
        [((pl.col(c) - pl.col(f"m_{c}")) / pl.col(f"s_{c}")).alias(f"z_{c}") for c in RATE_FEATURES]
    )
    return df.drop([c for c in df.columns if c.startswith(("m_", "s_"))])
