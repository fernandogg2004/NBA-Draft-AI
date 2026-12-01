"""Functional skill profiles (0-100) for college prospects and NBA players.

Seven dimensions built from box-score rates. Each is a PERCENTILE against peers at the player's
own level: prospects against past drafted players' college seasons, NBA players against NBA
rotation players. So "80 in rim protection" means top-20% shot blocking among NBA-bound prospects
(or among NBA players). Box scores see defence only through steals and blocks — a known blind spot.
"""

from __future__ import annotations

import numpy as np
import polars as pl

SKILLS: tuple[str, ...] = (
    "scoring",
    "shooting",
    "playmaking",
    "rebounding",
    "rim_protection",
    "perimeter_defense",
    "size",
)
SKILL_LABELS_ES: dict[str, str] = {
    "scoring": "Anotación",
    "shooting": "Tiro exterior",
    "playmaking": "Creación / pase",
    "rebounding": "Rebote",
    "rim_protection": "Protección del aro",
    "perimeter_defense": "Defensa exterior (robos)",
    "size": "Físico / tamaño",
}

# Composite of standardized inputs per skill: {skill: {input: weight}}.
_RECIPE: dict[str, dict[str, float]] = {
    "scoring": {"pts40": 1.0, "ts_pct": 0.5},
    "shooting": {"fg3a40": 0.6, "fg3_pct": 0.5, "ft_pct": 0.5},
    "playmaking": {"ast40": 1.0, "ast_tov": 0.4},
    "rebounding": {"oreb40": 0.5, "dreb40": 1.0},
    "rim_protection": {"blk40": 1.0},
    "perimeter_defense": {"stl40": 1.0},
    "size": {"height_in": 1.0, "weight_lb": 0.3},
}


def _composites(df: pl.DataFrame, ref: pl.DataFrame) -> pl.DataFrame:
    """Raw composite per skill, standardizing each input with the REFERENCE population."""
    out: dict[str, np.ndarray] = {}
    for skill, parts in _RECIPE.items():
        total = np.zeros(df.height)
        weight = 0.0
        for col, w in parts.items():
            mu, sd = ref[col].mean(), ref[col].std()
            if mu is None or not sd:
                continue
            z = ((df[col] - mu) / sd).fill_null(0.0).fill_nan(0.0).to_numpy()
            total += w * z
            weight += w
        out[skill] = total / weight if weight else total
    return pl.DataFrame(out)


def skill_percentiles(df: pl.DataFrame, ref: pl.DataFrame) -> pl.DataFrame:
    """0-100 percentile of each skill composite of ``df`` within the ``ref`` population.

    Both frames need the raw inputs: pts40, ts_pct, fg3a40, fg3_pct, ft_pct, ast40, ast_tov,
    oreb40, dreb40, blk40, stl40, height_in, weight_lb.
    """
    mine = _composites(df, ref)
    base = _composites(ref, ref)
    cols = {}
    for s in SKILLS:
        sorted_ref = np.sort(base[s].to_numpy())
        pct = np.searchsorted(sorted_ref, mine[s].to_numpy(), side="right") / len(sorted_ref)
        cols[f"skill_{s}"] = np.round(pct * 100.0, 1)
    return pl.DataFrame(cols)


def nba_rates(nba_seasons: pl.DataFrame, current: int, prev_weight: float = 0.5) -> pl.DataFrame:
    """Per-40 rates for NBA players, pooling the season in progress with last season."""
    cols = [
        "minutes",
        "pts",
        "ast",
        "tov",
        "stl",
        "blk",
        "oreb",
        "dreb",
        "fgm",
        "fga",
        "fg3m",
        "fg3a",
        "ftm",
        "fta",
    ]
    cur = nba_seasons.filter(pl.col("season") == current)
    prev = nba_seasons.filter(pl.col("season") == current - 1)
    both = pl.concat(
        [
            cur.select("nba_id", *cols),
            prev.select("nba_id", *[pl.col(c) * prev_weight for c in cols]),
        ]
    )
    tot = both.group_by("nba_id").agg([pl.col(c).sum() for c in cols])
    per40 = pl.col("minutes").clip(lower_bound=1.0)
    return tot.with_columns(
        (pl.col("pts") / per40 * 40).alias("pts40"),
        (pl.col("ast") / per40 * 40).alias("ast40"),
        (pl.col("stl") / per40 * 40).alias("stl40"),
        (pl.col("blk") / per40 * 40).alias("blk40"),
        (pl.col("oreb") / per40 * 40).alias("oreb40"),
        (pl.col("dreb") / per40 * 40).alias("dreb40"),
        (pl.col("fg3a") / per40 * 40).alias("fg3a40"),
        (pl.col("pts") / (2 * (pl.col("fga") + 0.44 * pl.col("fta"))).clip(lower_bound=1)).alias(
            "ts_pct"
        ),
        ((pl.col("fg3m") + 15 * 0.35) / (pl.col("fg3a") + 15)).alias("fg3_pct"),
        ((pl.col("ftm") + 15 * 0.77) / (pl.col("fta") + 15)).alias("ft_pct"),
        (pl.col("ast") / pl.col("tov").clip(lower_bound=1)).alias("ast_tov"),
    ).rename({"minutes": "pooled_minutes"})
