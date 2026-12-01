"""Features, models, skills and fit."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl

from nba_draft.data.pull import RawData
from nba_draft.features import FEATURES, build_features, pool_with_previous
from nba_draft.fit import draft_order, fit_scores, recommend, team_coverage, team_needs
from nba_draft.models import OrdinalModel, fit_ordinal_model
from nba_draft.settings import TIER_LABELS
from nba_draft.skills import SKILLS, skill_percentiles

from .synthetic import DRAFT_YEAR


def test_features_complete_and_season_normalised(raw: RawData) -> None:
    f = build_features(raw.college_seasons, raw.rosters, raw.recruiting, live_season=DRAFT_YEAR)
    assert set(FEATURES) <= set(f.columns)
    q = f.filter(pl.col("season") == 2015, pl.col("minutes") >= 200)
    assert abs(q["z_pts40"].mean()) < 0.05  # type: ignore[arg-type]
    assert 0.8 < q["z_pts40"].std() < 1.2  # type: ignore[operator]
    assert f["class_year"].min() >= 1 and f["class_year"].max() <= 6  # type: ignore[operator]


def test_pooling_adds_weighted_previous_totals() -> None:
    cols = {
        "athlete_id": [1],
        "minutes": [100.0],
        "games": [4],
        "starts": [4],
        "pts": [50.0],
        "usage": [0.2],
        "ortg": [100.0],
        "drtg": [100.0],
        "porpag": [1.0],
        "win_shares": [0.2],
    }
    from nba_draft.data.college import COUNT_COLS

    for c in COUNT_COLS:
        cols.setdefault(c, [10.0])
    cur = pl.DataFrame(cols)
    prev = cur.with_columns(pl.col("minutes") * 8, pl.col("pts") * 8, pl.lit(0.3).alias("usage"))
    out = pool_with_previous(cur, prev, weight=0.5)
    assert out["minutes"][0] == 100 + 0.5 * 800
    assert out["pts"][0] == 50 + 0.5 * 400
    assert 0.2 < out["usage"][0] < 0.3


def test_ordinal_model_learns_and_roundtrips(tmp_path: Path) -> None:
    rng = np.random.default_rng(1)
    n = 3000
    x = rng.normal(size=(n, len(FEATURES)))
    score = x[:, 0] * 2
    tier = np.select(
        [score > 3, score > 2, score > 1, score > 0],
        ["star", "starter", "rotation", "fringe"],
        "none",
    )
    df = pl.DataFrame(x, schema=list(FEATURES)).with_columns(pl.Series("tier", tier))
    values = {"none": 0.0, "fringe": 0.1, "rotation": 2.0, "starter": 6.0, "star": 14.0}
    model, best = fit_ordinal_model(
        df[:2000], "tier", TIER_LABELS, valid=df[2000:], class_values=values
    )
    assert len(best) == 4 and min(best) > 0
    proba = model.predict_proba(df[2000:])
    assert np.allclose(proba.sum(axis=1), 1.0)
    ev = model.expected_value(proba)
    assert np.corrcoef(ev, score[2000:])[0, 1] > 0.6
    contrib = model.contributions(df[2000:2050])
    assert contrib.shape == (50, len(FEATURES))
    # The informative feature dominates the attribution.
    assert np.abs(contrib).mean(axis=0).argmax() == 0
    model.save(tmp_path / "m")
    again = OrdinalModel.load(tmp_path / "m")
    assert np.allclose(again.predict_proba(df[:10]), model.predict_proba(df[:10]))


def _skill_frame(values: dict[str, list[float]]) -> pl.DataFrame:
    return pl.DataFrame(values)


def test_skill_percentiles_monotonic() -> None:
    n = 50
    base = {
        c: list(np.linspace(0, 1, n))
        for c in (
            "pts40",
            "ts_pct",
            "fg3a40",
            "fg3_pct",
            "ft_pct",
            "ast40",
            "ast_tov",
            "oreb40",
            "dreb40",
            "blk40",
            "stl40",
            "height_in",
            "weight_lb",
        )
    }
    ref = _skill_frame(base)
    pct = skill_percentiles(ref, ref)
    for s in SKILLS:
        col = pct[f"skill_{s}"].to_numpy()
        assert (np.diff(col) >= 0).all() and col[-1] == 100.0


def _teams_frame() -> pl.DataFrame:
    rows = []
    for t, (big, guard) in {"AAA": (90, 20), "BBB": (20, 90), "CCC": (55, 55)}.items():
        for i in range(9):
            r = {"team_abbr": t, "pooled_minutes": 1000.0 - i * 50}
            for s in SKILLS:
                r[f"skill_{s}"] = big if s in ("rim_protection", "rebounding", "size") else guard
            rows.append(r)
    return pl.DataFrame(rows)


def test_needs_and_recommendation_follow_the_holes() -> None:
    needs = team_needs(team_coverage(_teams_frame()))
    aaa = needs.filter(pl.col("team_abbr") == "AAA").row(0, named=True)
    assert aaa["need_rim_protection"] == 0.0 and aaa["need_shooting"] == 1.0
    aaa_needs = {s: aaa[f"need_{s}"] for s in SKILLS}

    def prospect(i: int, ev: float, shooter: bool, market: int) -> dict[str, object]:
        r: dict[str, object] = {"athlete_id": i, "ev": ev, "market_rank": market}
        for s in SKILLS:
            good = (s in ("shooting", "playmaking", "scoring")) == shooter
            r[f"skill_{s}"] = 90.0 if good else 10.0
        return r

    board = pl.DataFrame(
        [prospect(1, 3.0, False, 1), prospect(2, 2.9, True, 2), prospect(3, 1.0, True, 9)]
    )
    fit = fit_scores(board, aaa_needs)
    assert fit[1] > fit[0]
    talent_only = recommend(board, aaa_needs, pick=1, fit_weight=0.0, available_only=False)
    assert talent_only["athlete_id"][0] == 1
    with_fit = recommend(board, aaa_needs, pick=1, fit_weight=1.0, available_only=False)
    assert with_fit["athlete_id"][0] == 2
    at_pick_5 = recommend(board, aaa_needs, pick=5, fit_weight=1.0)
    assert at_pick_5["athlete_id"].to_list() == [3]


def test_draft_order_worst_record_first() -> None:
    st = pl.DataFrame({"team_id": [1, 2, 3], "wins": [10, 2, 5], "win_pct": [0.5, 0.1, 0.25]})
    assert draft_order(st)["team_id"].to_list() == [2, 3, 1]


def test_crossing_thresholds_are_pooled_not_zeroed() -> None:
    from nba_draft.models import _decreasing

    out = _decreasing(np.array([[0.5, 0.2, 0.3, 0.01], [0.9, 0.5, 0.4, 0.1]]))
    assert np.allclose(out[0], [0.5, 0.25, 0.25, 0.01])
    assert np.allclose(out[1], [0.9, 0.5, 0.4, 0.1])  # already monotone: untouched
