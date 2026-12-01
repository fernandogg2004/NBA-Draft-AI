"""Parsers, cache, linking and labels."""

from __future__ import annotations

import json
import os
import time
from datetime import date
from pathlib import Path

import polars as pl
import pytest

from nba_draft.data import college, nba
from nba_draft.data.labels import draft_class_expr, label_seasons, nba_outcomes, tier_expr
from nba_draft.data.linking import link_athletes, nba_candidates
from nba_draft.data.pull import RawData
from nba_draft.ingest.cache import JsonCache
from nba_draft.settings import Seasons, current_seasons
from nba_draft.utils import name_key, school_key


def test_name_and_school_keys() -> None:
    assert name_key("Jaren Jackson Jr.") == "jaren jackson"
    assert name_key("Dončić, Luka") == "luka doncic"
    assert name_key("De'Aaron Fox") == "deaaron fox"
    assert school_key("University of Kentucky") == "kentucky"


def test_current_seasons_rolls_over_in_october(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("NBA_DRAFT_SEASON", raising=False)
    assert current_seasons(date(2026, 12, 1)).draft_year == 2027
    assert current_seasons(date(2027, 3, 1)).draft_year == 2027
    assert current_seasons(date(2027, 10, 15)).draft_year == 2028
    s = Seasons(2027)
    assert (s.nba_season, s.last_draft, s.last_resolved_college_season) == ("2026-27", 2026, 2019)
    monkeypatch.setenv("NBA_DRAFT_SEASON", "2030")
    assert current_seasons().draft_year == 2030


def test_cache_ttl_offline_and_veto(tmp_path: Path) -> None:
    cache = JsonCache(tmp_path, "src")
    calls: list[int] = []

    def produce() -> str:
        calls.append(1)
        return '{"a": 1}'

    assert cache.fetch("u", {"p": "1"}, produce) == '{"a": 1}'
    cache.fetch("u", {"p": "1"}, produce)
    assert len(calls) == 1  # second call is a hit
    payload = next(tmp_path.glob("src/*[!v].json"))
    old = time.time() - 3600
    os.utime(payload, (old, old))
    cache.fetch("u", {"p": "1"}, produce, max_age_s=60)
    assert len(calls) == 2  # stale -> refetched
    os.utime(payload, (old, old))
    assert cache.fetch("u", {"p": "1"}, produce, max_age_s=60, offline=True) == '{"a": 1}'
    with pytest.raises(FileNotFoundError):
        cache.fetch("u", {"p": "2"}, produce, offline=True)
    cache.fetch("v", {}, produce, cacheable=lambda _: False)
    assert cache.get("v", {}) is None


def test_parse_cbd_season_keeps_larger_stint() -> None:
    def rec(team: str, minutes: int) -> dict[str, object]:
        return {
            "athleteId": 7,
            "name": "A B",
            "team": team,
            "conference": "X",
            "season": 2027,
            "position": "G",
            "games": 3,
            "starts": 1,
            "minutes": minutes,
            "points": 30,
            "assists": 4,
            "turnovers": 2,
            "steals": 1,
            "blocks": 0,
            "fouls": 3,
            "usage": 22.5,
            "offensiveRating": 110,
            "defensiveRating": 100,
            "PORPAG": 1.0,
            "rebounds": {"offensive": 2, "defensive": 5, "total": 7},
            "fieldGoals": {"made": 10, "attempted": 20},
            "threePointFieldGoals": {"made": 3, "attempted": 8},
            "freeThrows": {"made": 7, "attempted": 9},
            "winShares": {"total": 0.4},
        }

    df = college.parse_player_seasons(json.dumps([rec("Small", 20), rec("Big", 90)]))
    assert df.height == 1 and df["team"][0] == "Big"
    assert df["usage"][0] == pytest.approx(0.225)
    assert df["oreb"][0] == 2


def test_parse_rosters_guards_bad_values() -> None:
    raw = [
        {
            "season": 2010,
            "players": [
                {
                    "id": 1,
                    "height": 200,
                    "weight": 210,
                    "dateOfBirth": "1991-06-24",
                    "startSeason": 2009,
                },
                {"id": 2, "height": 80, "weight": 50, "dateOfBirth": None, "startSeason": 2010},
            ],
        }
    ]
    df = college.parse_rosters(json.dumps(raw)).sort("athlete_id")
    assert df["height_in"].to_list() == [None, 80.0]
    assert df["weight_lb"].to_list() == [210.0, None]
    assert df["draft_age"][0] == pytest.approx(19.0, abs=0.01)


def _nba_payload(headers: list[str], rows: list[list[object]]) -> str:
    return json.dumps({"resultSets": [{"name": "x", "headers": headers, "rowSet": rows}]})


def test_parse_nba_roster_standings_and_draft() -> None:
    roster = nba.parse_team_roster(
        _nba_payload(
            ["TeamID", "PLAYER_ID", "PLAYER", "POSITION", "HEIGHT", "WEIGHT", "AGE", "EXP"],
            [[1, 2, "X Y", "C", "6-10", "250", 24.0, "R"]],
        )
    )
    assert roster["height_in"][0] == 82.0
    st = nba.parse_standings(
        _nba_payload(
            ["TeamID", "TeamCity", "TeamName", "Conference", "WINS", "LOSSES", "WinPCT"],
            [[1, "Sacramento", "Kings", "West", 2, 18, 0.1]],
        )
    )
    assert st["team_name"][0] == "Sacramento Kings"
    empty = nba.parse_draft(_nba_payload(["PERSON_ID"], []))
    assert empty.height == 0 and "pick" in empty.columns


def test_ebpm_is_centred_and_spread_like_bpm(raw: RawData) -> None:
    s = raw.nba_seasons.filter(pl.col("season") == 2020)
    mean = (s["ebpm"] * s["minutes"]).sum() / s["minutes"].sum()
    assert abs(mean) < 0.01
    qualified = s.filter(pl.col("minutes") >= 0.3 * s["minutes"].max())
    assert qualified["ebpm"].std() == pytest.approx(3.0, rel=0.01)


def test_linking_uses_school_to_break_name_ties() -> None:
    seasons = pl.DataFrame(
        {
            "athlete_id": [1, 2, 3],
            "name": ["John Smith", "John Smith", "Solo Guy"],
            "team": ["Duke", "Tiny College", "Kansas"],
            "season": [2020, 2020, 2019],
        }
    )
    draft = pl.DataFrame(
        {
            "nba_id": [100, 200],
            "name": ["John Smith", "Solo Guy"],
            "draft_year": [2020, 2019],
            "pick": [5, 40],
            "draft_team": ["A", "B"],
            "organization": ["Duke", "Kansas"],
            "organization_type": ["College/University"] * 2,
        }
    )
    index = pl.DataFrame(
        schema={
            "nba_id": pl.Int64,
            "name": pl.Utf8,
            "college": pl.Utf8,
            "country": pl.Utf8,
            "draft_year": pl.Int64,
            "pick": pl.Int64,
            "from_year": pl.Int64,
            "name_key": pl.Utf8,
        }
    )
    links = link_athletes(seasons, nba_candidates(index, draft)).sort("athlete_id")
    assert links.rows() == [(1, 100), (3, 200)]


def test_tiers_and_draft_classes() -> None:
    df = pl.DataFrame(
        {
            "v": [0.0, 0.5, 2.0, 5.0, 12.0, 3.0],
            "m": [0, 900, 900, 900, 900, 100],
            "pick": [None, 45, 20, 3, 1, None],
        }
    )
    tiers = df.select(tier_expr(pl.col("v"), pl.col("m")))[:, 0].to_list()
    assert tiers == ["none", "fringe", "rotation", "starter", "star", "none"]
    classes = df.select(draft_class_expr(pl.col("pick")))[:, 0].to_list()
    assert classes[:5] == ["undrafted", "second_round", "late_first", "lottery", "lottery"]


def test_every_college_season_carries_the_eventual_outcome() -> None:
    seasons = pl.DataFrame({"athlete_id": [1, 1, 2], "season": [2010, 2011, 2011]})
    links = pl.DataFrame({"athlete_id": [1], "nba_id": [9]})
    nba_seasons = pl.DataFrame(
        {
            "nba_id": [9] * 4,
            "season": [2012, 2013, 2014, 2015],
            "minutes": [2000.0] * 4,
            "vorp": [2.0, 3.0, 3.0, 3.0],
            "ebpm": [2.0] * 4,
        }
    )
    draft = pl.DataFrame({"nba_id": [9], "draft_year": [2011], "pick": [4], "draft_team": ["X"]})
    out = label_seasons(seasons, links, nba_outcomes(nba_seasons), draft).sort(
        "athlete_id", "season"
    )
    assert out["tier"].to_list() == ["star", "star", "none"]
    # Drafted right after 2011 only: the 2010 row is "undrafted" in that year's market.
    assert out["draft_class"].to_list() == ["undrafted", "lottery", "undrafted"]


def test_nba_falls_back_to_snapshot(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from nba_draft.data import pull

    frames = {n: pl.DataFrame({"x": [1]}) for n in pull._NBA_FRAMES}
    snap = tmp_path / "snap"
    as_of = pull.save_nba_snapshot(frames, snap, "2026-27")
    empty = pl.DataFrame({"x": [0]})
    monkeypatch.setattr(pull, "pull_college", lambda *a, **k: (empty, empty, empty, empty))

    def blocked(*a: object, **k: object) -> None:
        raise TimeoutError("stats.nba.com unreachable")

    monkeypatch.setattr(pull, "pull_nba", blocked)
    raw = pull.pull_all(Seasons(2027), tmp_path, nba_snapshot=snap)
    assert raw.nba_as_of == as_of and raw.standings.height == 1
    with pytest.raises(TimeoutError):  # no snapshot to fall back on -> the error surfaces
        pull.pull_all(Seasons(2027), tmp_path, nba_snapshot=tmp_path / "none")


def test_srs_recovers_margins() -> None:
    from nba_draft.data.schedule import month_ranges, srs_table

    games = pl.DataFrame(
        {
            "season": [2020] * 6,
            "home": ["A", "B", "C", "A", "B", "C"],
            "away": ["B", "C", "A", "C", "A", "B"],
            "hp": [80.0, 75.0, 70.0, 85.0, 70.0, 70.0],
            "ap": [70.0, 70.0, 80.0, 70.0, 80.0, 75.0],
            "neutral": [True] * 6,
        }
    )
    r = dict(srs_table(games, ridge=1e-6).select("team", "srs").iter_rows())
    assert r["A"] > r["B"] > r["C"]
    assert abs(sum(r.values())) < 1e-6
    ranges = month_ranges(2024)
    assert ranges[0][0] == date(2023, 11, 1) and ranges[3][1] == date(2024, 2, 29)
    assert len(month_ranges(2027, until=date(2026, 12, 1))) == 2
