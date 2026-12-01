"""History, lottery & ownership, mock draft, financial layer, early-season dates."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from nba_draft.draft_order import (
    draft_slots,
    draw_lottery,
    load_ownership,
    lottery_matrix,
    pick_odds,
)
from nba_draft.early import snapshot_date
from nba_draft.financial import Payroll, cap_status, load_cba, mode_preference, team_mode
from nba_draft.history import attach_trend, load_history, save_snapshot
from nba_draft.mock import mock_draft
from nba_draft.service import Store
from nba_draft.skills import SKILLS


def _standings(n: int = 30) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "team_abbr": [f"T{i:02d}" for i in range(n)],
            "wins": list(range(n)),
            "win_pct": [i / n for i in range(n)],
        }
    )


def test_lottery_matches_official_odds() -> None:
    m = lottery_matrix()
    assert np.allclose(m.sum(axis=1), 1.0) and np.allclose(m.sum(axis=0), 1.0)
    assert m[0, 0] == pytest.approx(0.14)
    assert m[0, :4].sum() == pytest.approx(0.521, abs=1e-3)
    assert m[0, 5:].sum() == pytest.approx(0.0)  # the worst team can't fall below 5th
    order = draw_lottery(np.random.default_rng(0))
    assert sorted(order) == list(range(14)) and order[4:] == sorted(order[4:])


def test_slots_ownership_and_odds(tmp_path: Path) -> None:
    csv = tmp_path / "own.csv"
    csv.write_text("# comment\noriginal_team,round,owner\nt00,1,t29\n", encoding="utf-8")
    ownership = load_ownership(csv)
    assert ownership == {("T00", 1): "T29"}
    slots = draft_slots(_standings(), rounds=2, ownership=ownership)
    assert len(slots) == 60
    assert (slots[0].original, slots[0].owner) == ("T00", "T29")
    assert slots[30].owner == "T00"  # second round pick kept
    odds = pick_odds(_standings()).row(0, named=True)
    assert odds["p_first"] == pytest.approx(0.14) and len(odds["pick_dist"]) == 14


def test_history_trend(tmp_path: Path) -> None:
    board = pl.DataFrame(
        {
            "athlete_id": [1, 2, 3],
            "rank": [1, 2, 3],
            "ev": [3.0, 2.0, 1.0],
            "market_rank": [1, 2, 3],
            "p_rotation_plus": [0.5, 0.4, 0.3],
        }
    )
    save_snapshot(board, tmp_path, 2027, date(2026, 11, 20))
    today = board.with_columns(pl.Series("rank", [2, 1, 3]))
    out = attach_trend(
        today.filter(pl.col("athlete_id") != 3).vstack(
            pl.DataFrame(
                {
                    "athlete_id": [9],
                    "rank": [3],
                    "ev": [0.5],
                    "market_rank": [9],
                    "p_rotation_plus": [0.1],
                }
            )
        ),
        load_history(tmp_path, 2027),
        date(2026, 12, 1),
    )
    assert out["rank_delta"].to_list() == [-1, 1, None]
    assert out["trend_since"][0] == "2026-11-20"
    assert (
        attach_trend(board, load_history(tmp_path, 2027), date(2026, 11, 20))[
            "rank_delta"
        ].null_count()
        == 3
    )  # no earlier snapshot than today


def _board(n: int = 80) -> pl.DataFrame:
    rng = np.random.default_rng(3)
    ev = np.sort(rng.random(n) * 3)[::-1]
    data: dict[str, object] = {
        "athlete_id": list(range(n)),
        "name": [f"P{i}" for i in range(n)],
        "team": ["U"] * n,
        "pos_group": ["G"] * n,
        "class_year": [1.0] * n,
        "height_in": [78.0] * n,
        "rank": list(range(1, n + 1)),
        "market_rank": list(range(1, n + 1)),
        "ev": ev,
        "p_rotation_plus": rng.random(n),
        "p_starter_plus": rng.random(n) / 2,
        "p_star": rng.random(n) / 10,
    }
    for s in SKILLS:
        data[f"skill_{s}"] = rng.random(n) * 100
    return pl.DataFrame(data)


def test_mock_draft_picks_unique_players_in_order() -> None:
    standings = _standings()
    slots = draft_slots(standings, rounds=2)
    needs = {t: {s: 0.5 for s in SKILLS} for t in standings["team_abbr"]}
    picks = mock_draft(_board(), needs, slots, strategy="market", fit_weight=0.0)
    assert [p["pick"] for p in picks] == list(range(1, 61))
    assert len({p["athlete_id"] for p in picks}) == 60
    # Pure market strategy without fit follows the market order exactly.
    assert [p["market_rank"] for p in picks[:10]] == list(range(1, 11))


def test_financial_layer() -> None:
    cba = load_cba(2027)
    assert cba.season == "2027-28" and not cba.verified
    costs = [cba.rookie_cost(p) for p in (1, 14, 30, 31, 60)]
    assert costs[0] > costs[1] > costs[2] > costs[3] == costs[4] > 0
    assert cap_status(None, cba) is None
    assert cap_status(Payroll(cba.second_apron + 1), cba) == "sobre el 2º apron"
    assert cap_status(Payroll(1.0, "first_apron"), cba) == "sobre el 1er apron"
    assert team_mode(0.7, None, cba) == "contender"
    assert team_mode(0.3, None, cba) == "rebuild"
    assert team_mode(0.3, Payroll(cba.luxury_tax + 1), cba) == "rebuild"  # losing team
    assert team_mode(0.5, Payroll(cba.luxury_tax + 1), cba) == "contender"
    assert team_mode(0.5, Payroll(cba.salary_cap - 1), cba) == "neutral"
    b = _board(5)
    assert np.allclose(mode_preference(b, "contender"), b["p_rotation_plus"].to_numpy())
    assert not mode_preference(b, "neutral").any()
    assert load_cba(2031).season == "2031-32"  # unknown seasons are projected


def test_snapshot_dates() -> None:
    assert snapshot_date(2018, date(2026, 12, 1)) == date(2017, 12, 1)
    assert snapshot_date(2018, date(2027, 2, 1)) == date(2018, 2, 1)
    assert snapshot_date(2018, date(2027, 6, 1)) is None


def test_store_mock_and_finances(store: Store) -> None:
    res = store.mock(rounds=2, strategy="blend", lottery="random", seed=1)
    assert len(res["picks"]) == 60 and len(res["lottery_top4"]) == 4
    assert len({p["athlete_id"] for p in res["picks"]}) == 60
    abbr = store.teams_list()[0]["team_abbr"]
    board = store.team_board(abbr, financial_weight=1.0)
    assert board["finances"]["mode"] in ("contender", "rebuild", "neutral")
    assert board["rookie_cost_usd"] > 0 and "value_usd" in board["rows"][0]


def test_standings_from_balldontlie_games() -> None:
    from nba_api.stats.static import teams as static_teams

    from nba_draft.ingest.bdl import refresh_standings, standings_from_games

    abbrs = [t["abbreviation"] for t in static_teams.get_teams()]
    games = [
        {
            "status": "Final",
            "home_team": {"abbreviation": a},
            "visitor_team": {"abbreviation": b},
            "home_team_score": 110,
            "visitor_team_score": 100,
        }
        for a, b in zip(abbrs, abbrs[1:] + abbrs[:1], strict=True)
    ]
    games.append(
        {
            "status": "In Progress",
            "home_team": {"abbreviation": "BOS"},
            "visitor_team": {"abbreviation": "LAL"},
            "home_team_score": 50,
            "visitor_team_score": 60,
        }
    )
    fresh = standings_from_games(games)
    assert fresh.height == 30 and fresh["wins"].sum() == 30 and fresh["losses"].sum() == 30
    old = pl.DataFrame(
        {
            "team_id": [int(t["id"]) for t in static_teams.get_teams()],
            "team_name": abbrs,
            "conference": ["East"] * 30,
            "wins": [0] * 30,
            "losses": [0] * 30,
            "win_pct": [0.0] * 30,
        }
    )
    new = refresh_standings(old, fresh)
    assert new.height == 30 and new["wins"].to_list() == [1] * 30
    with pytest.raises(ValueError):
        refresh_standings(old, fresh.head(10))


def test_draft_review(tmp_path: Path) -> None:
    from nba_draft.history import draft_review

    n = 30
    board = pl.DataFrame(
        {
            "athlete_id": list(range(n)),
            "rank": list(range(1, n + 1)),
            "ev": [1.0] * n,
            "market_rank": list(range(n, 0, -1)),
            "p_rotation_plus": [0.5] * n,
        }
    )
    assert draft_review(tmp_path, 2027, board) is None  # no snapshot yet
    save_snapshot(board, tmp_path, 2027, date(2027, 6, 1))
    save_snapshot(board, tmp_path, 2027, date(2027, 7, 1))  # after the draft: ignored
    labelled = pl.DataFrame(
        {"athlete_id": list(range(n)), "season": [2027] * n, "pick_now": list(range(1, n + 1))}
    )
    r = draft_review(tmp_path, 2027, labelled)
    assert r is not None and r["board_date"] == "2027-06-01"
    assert r["spearman_model_vs_pick"] == 1.0 and r["spearman_market_vs_pick"] == -1.0
    assert r["lottery_in_model_top14"] == 14
