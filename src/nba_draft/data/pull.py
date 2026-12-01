"""Pull every raw source the build needs (cached) and parse it into frames.

stats.nba.com blocks most cloud IPs (the scheduled cloud build runs on one). So the NBA side has a
fallback: every successful NBA pull is also written to a compact snapshot in ``data_snapshot/nba``
(a few MB of parquet, committed to the repo); when the live pull fails the build uses that
snapshot, and the board says how old the NBA data is.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path

import polars as pl

from nba_draft.data import college, nba, schedule
from nba_draft.ingest.bdl import API_KEY_ENV as BDL_KEY_ENV
from nba_draft.ingest.bdl import BdlClient, refresh_standings, standings_from_games
from nba_draft.ingest.cbd import CbdClient
from nba_draft.ingest.nba import NbaClient
from nba_draft.settings import FIRST_COLLEGE_SEASON, REPO_ROOT, Seasons, nba_season_str
from nba_draft.utils import get_logger

log = get_logger("data.pull")

NBA_SNAPSHOT_DIR = REPO_ROOT / "data_snapshot" / "nba"
_NBA_FRAMES = ("draft", "nba_seasons", "player_index", "nba_rosters", "standings")


@dataclass
class RawData:
    college_seasons: pl.DataFrame  # one row per athlete-season (totals)
    rosters: pl.DataFrame  # college bio per athlete-season
    recruiting: pl.DataFrame  # recruiting rankings, all classes
    draft: pl.DataFrame  # every pick since FIRST_COLLEGE_SEASON
    nba_seasons: pl.DataFrame  # NBA player-seasons with eBPM / VORP
    player_index: pl.DataFrame  # every NBA player (college, draft, debut)
    nba_rosters: pl.DataFrame  # current NBA rosters
    standings: pl.DataFrame  # current NBA standings
    nba_as_of: str = ""  # when the NBA side was pulled (ISO timestamp)
    standings_as_of: str = ""  # when the standings were last refreshed
    games: pl.DataFrame | None = None  # college game results (opponent-adjusted strength)


def pull_college(seasons: Seasons, cache_root: str | Path, *, offline: bool = False) -> tuple[
    pl.DataFrame, pl.DataFrame, pl.DataFrame, pl.DataFrame
]:
    cbd = CbdClient(cache_root, live_season=seasons.college_season, offline=offline)
    years = range(FIRST_COLLEGE_SEASON, seasons.college_season + 1)
    log.info("college stats + rosters %d-%d", years[0], years[-1])
    col = pl.concat([college.parse_player_seasons(cbd.player_season_stats(y)) for y in years])
    ros = pl.concat([college.parse_rosters(cbd.rosters(y)) for y in years])
    # High-school class Y enters college in season Y+1.
    rec = pl.concat(
        [college.parse_recruiting(cbd.recruiting(y)) for y in range(years[0] - 4, years[-1])]
    )
    log.info("college game results %d-%d", years[0], years[-1])
    today = date.today()
    games = pl.concat(
        [
            schedule.parse_games(cbd.games(y, start, end), y)
            for y in years
            for start, end in schedule.month_ranges(y, until=today)
        ]
    )
    return col, ros, rec, games


def pull_nba(seasons: Seasons, cache_root: str | Path, *, offline: bool = False) -> dict[
    str, pl.DataFrame
]:
    nbac = NbaClient(cache_root, live_season=seasons.nba_season, offline=offline)
    # Cheapest live call first: if stats.nba.com is unreachable, fail fast.
    standings = nba.parse_standings(nbac.standings(seasons.nba_season))
    log.info("NBA drafts %d-%d", FIRST_COLLEGE_SEASON, seasons.last_draft)
    draft = pl.concat(
        [
            nba.parse_draft(nbac.draft_history(y))
            for y in range(FIRST_COLLEGE_SEASON, seasons.last_draft + 1)
        ]
    )
    nba_years = range(FIRST_COLLEGE_SEASON + 1, seasons.draft_year + 1)
    log.info("NBA player seasons %s..%s", nba_season_str(nba_years[0]), seasons.nba_season)
    nba_seasons = pl.concat(
        [
            nba.parse_player_season(
                nbac.player_season_stats(nba_season_str(y), "Base"),
                nbac.player_season_stats(nba_season_str(y), "Advanced"),
                nba_season_str(y),
            )
            for y in nba_years
        ]
    )
    index = nba.parse_player_index(nbac.player_index(seasons.nba_season))
    rosters = pl.concat(
        [
            nba.parse_team_roster(nbac.team_roster(tid, seasons.nba_season))
            for tid in standings["team_id"].to_list()
        ]
    )
    return {
        "draft": draft,
        "nba_seasons": nba_seasons,
        "player_index": index,
        "nba_rosters": rosters,
        "standings": standings,
    }


def save_nba_snapshot(frames: dict[str, pl.DataFrame], folder: Path, nba_season: str) -> str:
    folder.mkdir(parents=True, exist_ok=True)
    for name in _NBA_FRAMES:
        frames[name].write_parquet(folder / f"{name}.parquet", compression="zstd")
    as_of = datetime.now(UTC).isoformat(timespec="seconds")
    meta = {"as_of": as_of, "nba_season": nba_season}
    (folder / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return as_of


def load_nba_snapshot(folder: Path) -> tuple[dict[str, pl.DataFrame], str]:
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    return {n: pl.read_parquet(folder / f"{n}.parquet") for n in _NBA_FRAMES}, meta["as_of"]


def pull_all(
    seasons: Seasons,
    cache_root: str | Path,
    *,
    offline: bool = False,
    nba_snapshot: Path = NBA_SNAPSHOT_DIR,
) -> RawData:
    col, ros, rec, games = pull_college(seasons, cache_root, offline=offline)
    try:
        frames = pull_nba(seasons, cache_root, offline=offline)
        if offline and (nba_snapshot / "meta.json").exists():
            as_of = load_nba_snapshot(nba_snapshot)[1]  # cache only: nothing new was fetched
        else:
            as_of = save_nba_snapshot(frames, nba_snapshot, seasons.nba_season)
    except Exception as exc:  # noqa: BLE001 - blocked IP, timeout, missing cache...
        if not (nba_snapshot / "meta.json").exists():
            raise
        frames, as_of = load_nba_snapshot(nba_snapshot)
        log.warning("NBA pull failed (%s): using the snapshot from %s", exc, as_of)
        standings_as_of = as_of
        # The standings move every night and drive the draft order: refresh them from a
        # cloud-friendly free source when a key is configured.
        if os.environ.get(BDL_KEY_ENV) and not offline:
            try:
                bdl_games = BdlClient(cache_root).season_games(seasons.draft_year - 1)
                frames["standings"] = refresh_standings(
                    frames["standings"], standings_from_games(bdl_games)
                )
                standings_as_of = datetime.now(UTC).isoformat(timespec="seconds")
                log.info("standings refreshed from balldontlie (%d games)", len(bdl_games))
            except Exception as bdl_exc:  # noqa: BLE001 - keep the snapshot standings
                log.warning("balldontlie standings failed: %s", bdl_exc)
        return RawData(
            col,
            ros,
            rec,
            nba_as_of=as_of,
            standings_as_of=standings_as_of,
            games=games,
            **frames,
        )
    return RawData(
        col, ros, rec, nba_as_of=as_of, standings_as_of=as_of, games=games, **frames
    )
