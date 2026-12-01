"""Small synthetic RawData with the exact shapes the pipeline expects (tests only).

Each college athlete has a latent talent that drives his box score; the most talented final-year
players are drafted and get NBA careers whose quality also follows talent. No basketball meaning.
"""

from __future__ import annotations

import numpy as np
import polars as pl
from nba_api.stats.static import teams as static_teams

from nba_draft.data.college import COUNT_COLS
from nba_draft.data.nba import add_ebpm
from nba_draft.data.pull import RawData

FIRST, DRAFT_YEAR = 2006, 2027
TEAMS = ["Alpha U", "Beta State", "Gamma College", "Delta Tech", "Epsilon A&M", "Zeta U"]


def make_raw(seed: int = 0, per_class: int = 90, picks: int = 22) -> RawData:
    rng = np.random.default_rng(seed)
    col_rows: list[dict[str, object]] = []
    ros_rows: list[dict[str, object]] = []
    rec_rows: list[dict[str, object]] = []
    finals: list[
        tuple[int, int, float, str, str]
    ] = []  # (athlete, last season, talent, name, team)
    aid = 1
    for entry in range(FIRST - 3, DRAFT_YEAR + 1):
        for _ in range(per_class):
            talent = float(rng.normal())
            years = int(rng.integers(1, 5))
            if talent > 1.3:
                years = 1  # one-and-done stars
            team = TEAMS[int(rng.integers(len(TEAMS)))]
            name = f"Player {aid}"
            height = 72 + 6 * rng.random() + 3 * max(0.0, talent)
            for k in range(years):
                season = entry + k
                if season < FIRST or season > DRAFT_YEAR:
                    continue
                minutes = float(np.clip(500 + 250 * talent + 120 * k + rng.normal(0, 80), 70, 1200))
                if season == DRAFT_YEAR:
                    minutes *= 0.25  # season in progress
                rate = minutes / 40.0
                lvl = 1 + 0.25 * talent + 0.05 * k
                row: dict[str, object] = {
                    "athlete_id": aid,
                    "name": name,
                    "team": team,
                    "conference": "Conf A",
                    "season": season,
                    "position": ["G", "F", "C"][aid % 3],
                    "games": max(1, int(minutes / 25)),
                    "starts": int(minutes / 40),
                    "minutes": minutes,
                    "usage": 0.2 + 0.03 * talent,
                    "ortg": 105 + 6 * talent,
                    "drtg": 100 - talent,
                    "porpag": 1.5 + talent,
                    "win_shares": max(0.0, rate * (0.1 + 0.05 * talent)),
                }
                base = {
                    "pts": 14,
                    "ast": 2.5,
                    "tov": 2.0,
                    "stl": 1.0,
                    "blk": 0.7,
                    "oreb": 1.5,
                    "dreb": 4.0,
                    "pf": 2.5,
                    "fgm": 5.5,
                    "fga": 12.0,
                    "fg3m": 1.5,
                    "fg3a": 4.5,
                    "ftm": 2.5,
                    "fta": 3.5,
                }
                for c in COUNT_COLS:
                    row[c] = max(0.0, base[c] * lvl * rate * float(rng.normal(1, 0.08)))
                col_rows.append(row)
                ros_rows.append(
                    {
                        "athlete_id": aid,
                        "season": season,
                        "height_in": height,
                        "weight_lb": 190 + 4 * (height - 75),
                        "draft_age": None,
                        "start_season": entry,
                        "hometown_country": None,
                    }
                )
            last = min(entry + years - 1, DRAFT_YEAR)
            if last >= FIRST:
                finals.append((aid, last, talent, name, team))
            if talent > 1.0:
                rec_rows.append(
                    {
                        "rec_athlete_id": aid,
                        "rec_name_key": name.lower(),
                        "rec_year": entry - 1,
                        "rec_rank": int(np.clip(100 - 40 * talent + rng.normal(0, 10), 1, 300)),
                        "rec_stars": 4,
                        "rec_rating": 0.9,
                        "rec_school": team,
                    }
                )
            aid += 1

    # Draft: the best final-year players of each completed season.
    draft_rows: list[dict[str, object]] = []
    nba_rows: list[dict[str, object]] = []
    index_rows: list[dict[str, object]] = []
    nba_id = 10_000
    for season in range(FIRST, DRAFT_YEAR):
        pool = sorted(
            (f for f in finals if f[1] == season), key=lambda f: -f[2] + rng.normal(0, 0.4)
        )
        for pick, (_, _, talent, name, team) in enumerate(pool[:picks], start=1):
            nba_id += 1
            draft_rows.append(
                {
                    "nba_id": nba_id,
                    "name": name,
                    "draft_year": season,
                    "pick": pick,
                    "draft_team": "AAA",
                    "organization": team,
                    "organization_type": "College/University",
                }
            )
            index_rows.append(
                {
                    "nba_id": nba_id,
                    "name": name,
                    "college": team,
                    "country": "USA",
                    "draft_year": season,
                    "pick": pick,
                    "from_year": season,
                    "name_key": name.lower(),
                }
            )
            for k in range(1, 6):
                yr = season + k
                if yr > DRAFT_YEAR:
                    break
                minutes = float(np.clip(900 + 700 * talent + 200 * k, 0, 2900))
                nba_rows.append(_nba_season(nba_id, name, yr, minutes, talent, rng))

    # Current NBA rosters + standings.
    roster_rows: list[dict[str, object]] = []
    standings_rows: list[dict[str, object]] = []
    for i, t in enumerate(static_teams.get_teams()):
        wins = int(rng.integers(2, 18))
        standings_rows.append(
            {
                "team_id": t["id"],
                "team_name": t["full_name"],
                "conference": "East",
                "wins": wins,
                "losses": 20 - wins,
                "win_pct": wins / 20,
            }
        )
        for j in range(8):
            nba_id += 1
            talent = float(rng.normal())
            name = f"Pro {i}-{j}"
            for yr in (DRAFT_YEAR - 1, DRAFT_YEAR):
                nba_rows.append(_nba_season(nba_id, name, yr, 1500.0 - 120 * j, talent, rng))
            roster_rows.append(
                {
                    "team_id": t["id"],
                    "nba_id": nba_id,
                    "name": name,
                    "position": "F",
                    "height_in": 78.0 + j % 4,
                    "weight_lb": 220.0,
                    "age": 26.0,
                    "exp": "4",
                }
            )

    # College games: teams' strength follows the talent of their players.
    strength = {t: float(rng.normal(0, 5)) for t in TEAMS}
    game_rows: list[dict[str, object]] = []
    for season in range(FIRST, DRAFT_YEAR + 1):
        for _ in range(60):
            h, a = rng.choice(len(TEAMS), size=2, replace=False)
            margin = strength[TEAMS[h]] - strength[TEAMS[a]] + 3 + float(rng.normal(0, 8))
            game_rows.append(
                {
                    "season": season,
                    "date": f"{season}-01-15",
                    "home": TEAMS[h],
                    "away": TEAMS[a],
                    "hp": 70.0 + max(margin, 0),
                    "ap": 70.0 + max(-margin, 0),
                    "neutral": False,
                }
            )

    nba = add_ebpm(pl.DataFrame(nba_rows))
    return RawData(
        college_seasons=pl.DataFrame(col_rows),
        rosters=pl.DataFrame(ros_rows),
        recruiting=pl.DataFrame(rec_rows),
        draft=pl.DataFrame(draft_rows),
        nba_seasons=nba,
        player_index=pl.DataFrame(index_rows),
        nba_rosters=pl.DataFrame(roster_rows),
        standings=pl.DataFrame(standings_rows),
        games=pl.DataFrame(game_rows),
    )


def _nba_season(
    nba_id: int, name: str, season: int, minutes: float, talent: float, rng: np.random.Generator
) -> dict[str, object]:
    poss = minutes * 2.0
    lvl = 1 + 0.3 * talent
    return {
        "nba_id": nba_id,
        "name": name,
        "team": "AAA",
        "gp": 60,
        "minutes": minutes,
        "pts": 0.25 * poss * lvl,
        "ast": 0.05 * poss * lvl,
        "oreb": 0.02 * poss,
        "dreb": 0.08 * poss,
        "stl": 0.015 * poss * lvl,
        "blk": 0.01 * poss,
        "tov": 0.03 * poss,
        "pf": 0.04 * poss,
        "fgm": 0.1 * poss,
        "fga": 0.2 * poss,
        "fg3m": 0.03 * poss,
        "fg3a": 0.08 * poss,
        "ftm": 0.04 * poss,
        "fta": 0.05 * poss,
        "poss": poss,
        "ts": 0.55 + 0.02 * talent + float(rng.normal(0, 0.01)),
        "usage": 0.2,
        "pie": 0.1,
        "season": season,
    }
