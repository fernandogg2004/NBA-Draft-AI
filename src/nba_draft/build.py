"""End-to-end build: pull data -> features & labels -> evaluate -> train -> score -> artifacts.

    python -m nba_draft.build            # refreshes in-season data older than 12h
    python -m nba_draft.build --offline  # cache only

Writes ``artifacts/``: board.parquet (the projected class), explanations/comps parquet, NBA teams
and players, the two models, and metrics.json + manifest.json. The API only reads these files.
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from sklearn.neighbors import NearestNeighbors

from nba_draft.data.labels import label_seasons, nba_outcomes
from nba_draft.data.linking import link_athletes, nba_candidates
from nba_draft.data.pull import RawData, pull_all
from nba_draft.early import early_metrics, snapshot, snapshot_date
from nba_draft.evaluate import evaluate_market, evaluate_talent
from nba_draft.features import FEATURES, build_features
from nba_draft.fit import draft_order, team_coverage, team_needs
from nba_draft.history import attach_trend, draft_review, load_history, save_snapshot
from nba_draft.ingest.cbd import CbdClient, MissingApiKeyError
from nba_draft.models import (
    OrdinalModel,
    draft_values,
    fit_ordinal_model,
    importance,
    tier_values,
)
from nba_draft.settings import (
    ARTIFACTS_DIR,
    DATA_DIR,
    DRAFT_LABELS,
    MIN_MINUTES_POOL,
    TIER_LABELS,
    Seasons,
    current_seasons,
)
from nba_draft.skills import SKILLS, nba_rates, skill_percentiles
from nba_draft.uncertainty import rank_intervals
from nba_draft.utils import get_logger

log = get_logger("build")

N_EXPLAIN = 400  # prospects (by EV) that get precomputed explanations + comps
N_COMPS = 5


def modeling_table(raw: RawData, seasons: Seasons) -> pl.DataFrame:
    """Features + labels for every college player-season with enough minutes."""
    feats = build_features(
        raw.college_seasons,
        raw.rosters,
        raw.recruiting,
        live_season=seasons.college_season,
        games=raw.games,
    )
    links = link_athletes(raw.college_seasons, nba_candidates(raw.player_index, raw.draft))
    labels = label_seasons(
        raw.college_seasons.select("athlete_id", "season"),
        links,
        nba_outcomes(raw.nba_seasons),
        raw.draft,
    )
    log.info("linked %d college athletes to NBA players", links.height)
    # Fixed row order: polars group-bys don't preserve it, and LightGBM bagging depends on it.
    return (
        feats.join(labels, on=["athlete_id", "season"], how="left")
        .filter(pl.col("minutes") >= MIN_MINUTES_POOL)
        .sort("season", "athlete_id")
    )


def _display_stats(raw_season: pl.DataFrame) -> pl.DataFrame:
    """Plain per-game numbers of the season in progress (unpooled) for display."""
    g = pl.col("games").clip(lower_bound=1)
    return raw_season.select(
        "athlete_id",
        pl.col("games").alias("gp"),
        (pl.col("minutes") / g).round(1).alias("mpg_now"),
        (pl.col("pts") / g).round(1).alias("ppg"),
        ((pl.col("oreb") + pl.col("dreb")) / g).round(1).alias("rpg"),
        (pl.col("ast") / g).round(1).alias("apg"),
        (pl.col("stl") / g).round(1).alias("spg"),
        (pl.col("blk") / g).round(1).alias("bpg"),
        (pl.col("pts") / (2 * (pl.col("fga") + 0.44 * pl.col("fta"))).clip(lower_bound=1))
        .round(3)
        .alias("ts"),
        (pl.col("fg3m") / pl.col("fg3a")).round(3).alias("fg3_pct_now"),
        pl.col("fg3a").alias("fg3a_now"),
        (pl.col("ftm") / pl.col("fta")).round(3).alias("ft_pct_now"),
    )


def score_pool(
    df: pl.DataFrame, raw: RawData, seasons: Seasons, talent: OrdinalModel, market: OrdinalModel
) -> pl.DataFrame:
    pool = df.filter(pl.col("season") == seasons.college_season)
    pt = talent.predict_proba(pool)
    pm = market.predict_proba(pool)
    pool = pool.with_columns(
        pl.Series("ev", np.round(talent.expected_value(pt), 3)),
        *[pl.Series(f"p_{k}", np.round(pt[:, i], 4)) for i, k in enumerate(TIER_LABELS)],
        pl.Series("market_score", market.expected_value(pm)),
        *[pl.Series(f"d_{k}", np.round(pm[:, i], 4)) for i, k in enumerate(DRAFT_LABELS)],
    )
    ref = df.filter(pl.col("pick_now").is_not_null(), pl.col("season") >= 2015)
    pool = pl.concat([pool, skill_percentiles(pool, ref)], how="horizontal")
    prev = raw.college_seasons.filter(pl.col("season") == seasons.college_season - 1)
    pool = pool.join(
        _display_stats(raw.college_seasons.filter(pl.col("season") == seasons.college_season)),
        on="athlete_id",
        how="left",
    ).with_columns(
        pl.col("athlete_id").is_in(prev["athlete_id"].implode()).alias("used_prev_season"),
        (1 - pl.col("d_undrafted")).round(4).alias("p_drafted"),
        (pl.col("p_rotation") + pl.col("p_starter") + pl.col("p_star"))
        .round(4)
        .alias("p_rotation_plus"),
        (pl.col("p_starter") + pl.col("p_star")).round(4).alias("p_starter_plus"),
    )
    pool = pool.sort("ev", descending=True).with_row_index("rank", offset=1)
    pool = pool.with_columns(
        pl.col("market_score").rank("ordinal", descending=True).cast(pl.Int64).alias("market_rank"),
        pl.col("rank").cast(pl.Int64),
    )
    keep = [
        "rank",
        "athlete_id",
        "name",
        "team",
        "conference",
        "position",
        "pos_group",
        "class_year",
        "height_in",
        "weight_lb",
        "rec_rank",
        "rec_stars",
        "is_international",
        "ev",
        *[f"p_{k}" for k in TIER_LABELS],
        "p_rotation_plus",
        "p_starter_plus",
        "p_drafted",
        *[f"d_{k}" for k in DRAFT_LABELS],
        "market_rank",
        *[f"skill_{s}" for s in SKILLS],
        "gp",
        "mpg_now",
        "ppg",
        "rpg",
        "apg",
        "spg",
        "bpg",
        "ts",
        "fg3_pct_now",
        "fg3a_now",
        "ft_pct_now",
        "used_prev_season",
        "srs",
        "conf_srs",
    ]
    return pool.select(keep)


def explanations(pool_feats: pl.DataFrame, talent: OrdinalModel) -> pl.DataFrame:
    """Long table: per prospect, each feature's value and contribution to EV."""
    contrib = talent.contributions(pool_feats)
    rows: list[dict[str, Any]] = []
    values = pool_feats.select(FEATURES).to_numpy()
    for i, aid in enumerate(pool_feats["athlete_id"].to_list()):
        for j, f in enumerate(FEATURES):
            rows.append(
                {
                    "athlete_id": aid,
                    "feature": f,
                    "value": None if np.isnan(values[i, j]) else round(float(values[i, j]), 3),
                    "contribution": round(float(contrib[i, j]), 4),
                }
            )
    return pl.DataFrame(rows)


_COMP_COLS = (
    "pts40",
    "ast40",
    "oreb40",
    "dreb40",
    "stl40",
    "blk40",
    "fg3a40",
    "ts_pct",
    "ft_pct",
    "height_in",
    "class_year",
    "z_porpag",
    "z_ws40",
)


def comparables(df: pl.DataFrame, pool_feats: pl.DataFrame, last_resolved: int) -> pl.DataFrame:
    """Nearest historical NBA-bound college seasons to each prospect (style + production)."""
    hist = df.filter(
        pl.col("season") <= last_resolved + 3,
        pl.col("pick_now").is_not_null() | (pl.col("tier") != "none"),
        pl.col("season") == pl.col("last_season"),
    )
    cols = list(_COMP_COLS)
    mu = hist.select(cols).mean()
    sd = hist.select(cols).std()

    def mat(frame: pl.DataFrame) -> np.ndarray:
        z = frame.select([((pl.col(c) - mu[c][0]) / sd[c][0]).fill_null(0.0) for c in cols])
        return np.asarray(np.nan_to_num(z.to_numpy()), dtype=float)

    nn = NearestNeighbors(n_neighbors=N_COMPS).fit(mat(hist))
    dist, idx = nn.kneighbors(mat(pool_feats))
    rows: list[dict[str, Any]] = []
    for i, aid in enumerate(pool_feats["athlete_id"].to_list()):
        for r, (d, j) in enumerate(zip(dist[i], idx[i], strict=True), start=1):
            h = hist.row(int(j), named=True)
            rows.append(
                {
                    "athlete_id": aid,
                    "comp_rank": r,
                    "similarity": round(1 / (1 + float(d)), 3),
                    "name": h["name"],
                    "season": h["season"],
                    "team": h["team"],
                    "pick": h["pick_now"],
                    "tier": h["tier"],
                    "vorp_window": h["vorp_window"],
                    "resolved": h["season"] <= last_resolved,
                }
            )
    return pl.DataFrame(rows)


def nba_side(raw: RawData, seasons: Seasons) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Current NBA players with skill profiles, and teams with needs + projected pick."""
    from nba_api.stats.static import teams as static_teams

    abbr = {int(t["id"]): t["abbreviation"] for t in static_teams.get_teams()}
    rates = nba_rates(raw.nba_seasons, seasons.draft_year)
    roster = raw.nba_rosters.with_columns(
        pl.col("team_id").replace_strict(abbr, default=None).alias("team_abbr")
    ).join(rates, on="nba_id", how="left")
    cur = raw.nba_seasons.filter(pl.col("season") == seasons.draft_year).select(
        "nba_id", pl.col("ebpm").alias("ebpm_now"), pl.col("minutes").alias("minutes_now")
    )
    roster = roster.join(cur, on="nba_id", how="left")
    ref = roster.filter(pl.col("pooled_minutes") >= 500)
    has = pl.col("pooled_minutes").fill_null(0) >= 150
    sk = skill_percentiles(roster, ref)
    players = pl.concat([roster, sk], how="horizontal").with_columns(
        [pl.when(has).then(pl.col(f"skill_{s}")).alias(f"skill_{s}") for s in SKILLS]
    )
    needs = team_needs(team_coverage(players))
    teams = (
        draft_order(raw.standings)
        .with_columns(pl.col("team_id").replace_strict(abbr, default=None).alias("team_abbr"))
        .join(needs, on="team_abbr", how="left")
    )
    keep_players = [
        "team_abbr",
        "nba_id",
        "name",
        "position",
        "age",
        "height_in",
        "weight_lb",
        "exp",
        "pooled_minutes",
        "minutes_now",
        "ebpm_now",
        *[f"skill_{s}" for s in SKILLS],
    ]
    return players.select(keep_players), teams


def early_season_check(
    raw: RawData,
    df: pl.DataFrame,
    eval_model: OrdinalModel,
    seasons: Seasons,
    today: date,
    offline: bool,
) -> dict[str, Any] | None:
    """Metrics of boards built on today's calendar date in the test seasons (None off-season).

    Needs the CBD date-range snapshots (cached after the first run); skipped when they can't be
    fetched (no API key / offline without cache), so it never blocks a build.
    """
    last = seasons.last_resolved_college_season
    cutoffs = {s: snapshot_date(s, today) for s in range(last - 2, last + 1)}
    if any(c is None for c in cutoffs.values()):
        return None
    try:
        cbd = CbdClient(DATA_DIR, offline=offline)
        snaps = {s: (c, snapshot(cbd, s, c)) for s, c in cutoffs.items() if c is not None}
    except (FileNotFoundError, MissingApiKeyError) as exc:
        log.warning("early-season check skipped: %s", exc)
        return None
    metrics = early_metrics(eval_model, raw, df, snaps)
    return {**metrics, "as_of": today.strftime("%m-%d")}


def build(
    seasons: Seasons | None = None,
    *,
    offline: bool = False,
    data_dir: Path = DATA_DIR,
    out_dir: Path = ARTIFACTS_DIR,
    raw: RawData | None = None,
    today: date | None = None,
) -> dict[str, Any]:
    """Run the whole pipeline. ``raw`` skips the pull (used by the tests)."""
    seasons = seasons or current_seasons()
    log.info(
        "building draft %d (college %d, NBA %s)",
        seasons.draft_year,
        seasons.college_season,
        seasons.nba_season,
    )
    real_data = raw is None  # injected raw data (tests) never touches the network
    raw = raw or pull_all(seasons, data_dir, offline=offline)
    df = modeling_table(raw, seasons)

    log.info("evaluating (temporal hold-out)")
    m_talent, best_t, eval_model = evaluate_talent(df, seasons.last_resolved_college_season)
    m_market, best_m = evaluate_market(df, seasons.last_draft)
    log.info("talent %s", m_talent)
    log.info("market %s", m_market)
    m_early = (
        early_season_check(raw, df, eval_model, seasons, today or date.today(), offline)
        if real_data
        else None
    )
    log.info("early season %s", m_early)

    t_train = df.filter(pl.col("season") <= seasons.last_resolved_college_season)
    talent, _ = fit_ordinal_model(
        t_train, "tier", TIER_LABELS, num_rounds=best_t, class_values=tier_values(t_train)
    )
    m_train = df.filter(pl.col("season") <= seasons.last_draft)
    market, _ = fit_ordinal_model(
        m_train, "draft_class", DRAFT_LABELS, num_rounds=best_m, class_values=draft_values()
    )

    board = score_pool(df, raw, seasons, talent, market)
    log.info("rank intervals (refits on subsamples)")
    intervals = rank_intervals(
        t_train,
        df.filter(pl.col("season") == seasons.college_season),
        num_rounds=best_t,
        class_values=talent.class_values,
    )
    board = board.join(intervals, on="athlete_id", how="left").with_columns(
        pl.min_horizontal("rank_lo", "rank").alias("rank_lo"),
        pl.max_horizontal("rank_hi", "rank").alias("rank_hi"),
    )
    top_ids = board.head(N_EXPLAIN)["athlete_id"].implode()
    pool_feats = df.filter(
        pl.col("season") == seasons.college_season, pl.col("athlete_id").is_in(top_ids)
    )
    expl = explanations(pool_feats, talent)
    comps = comparables(df, pool_feats, seasons.last_resolved_college_season)
    players, teams = nba_side(raw, seasons)

    out_dir.mkdir(parents=True, exist_ok=True)
    today = today or date.today()
    board = attach_trend(board, load_history(out_dir, seasons.draft_year), today)
    save_snapshot(board, out_dir, seasons.draft_year, today)
    board.write_parquet(out_dir / "board.parquet")
    expl.write_parquet(out_dir / "explanations.parquet")
    comps.write_parquet(out_dir / "comps.parquet")
    players.write_parquet(out_dir / "nba_players.parquet")
    teams.write_parquet(out_dir / "teams.parquet")
    talent.save(out_dir / "models" / "talent")
    market.save(out_dir / "models" / "market")

    metrics = {
        "talent": m_talent,
        "market": m_market,
        "early_season": m_early,
        "draft_review": draft_review(out_dir, seasons.last_draft, df),
        "tier_values": talent.class_values,
        "importance": importance(talent),
        "data": {
            "college_player_seasons": int(df.height),
            "talent_training_rows": int(t_train.height),
            "talent_training_seasons": [
                int(t_train["season"].min()),  # type: ignore[arg-type]
                seasons.last_resolved_college_season,
            ],
            "market_training_rows": int(m_train.height),
            "nba_players_linked": int(df["nba_id"].n_unique()),
            "prospects": int(board.height),
            "nba_players": int(players.height),
        },
    }
    manifest = {
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "draft_year": seasons.draft_year,
        "college_season": seasons.college_season,
        "nba_season": seasons.nba_season,
        "nba_data_as_of": raw.nba_as_of or None,
        "standings_as_of": raw.standings_as_of or None,
        "last_resolved_college_season": seasons.last_resolved_college_season,
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    log.info("wrote artifacts to %s (%d prospects)", out_dir, board.height)
    return {"manifest": manifest, "metrics": metrics}


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the NBA Draft AI artifacts.")
    parser.add_argument("--offline", action="store_true", help="use cached data only")
    parser.add_argument("--draft-year", type=int, help="override the projected draft year")
    args = parser.parse_args()
    seasons = Seasons(draft_year=args.draft_year) if args.draft_year else None
    build(seasons, offline=args.offline)


if __name__ == "__main__":
    main()
