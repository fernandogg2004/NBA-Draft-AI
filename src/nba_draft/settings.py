"""Project-wide settings: paths, the current season (derived from the date), and model knobs.

The "current" season is derived from today's date so the project rolls forward on its own each
year: from October on, the college season in progress ends next spring and that summer's draft is
the one being projected. Override with the ``NBA_DRAFT_SEASON`` env var (e.g. ``2027``).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import date
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("NBA_DRAFT_DATA", REPO_ROOT / "data" / "raw"))
ARTIFACTS_DIR = Path(os.environ.get("NBA_DRAFT_ARTIFACTS", REPO_ROOT / "artifacts"))

# First college season with usable CollegeBasketballData coverage (2004-05 is nearly empty).
FIRST_COLLEGE_SEASON = 2006


def nba_season_str(end_year: int) -> str:
    """NBA season label for the season ending in ``end_year`` (2027 -> '2026-27')."""
    return f"{end_year - 1}-{str(end_year)[-2:]}"


@dataclass(frozen=True)
class Seasons:
    """Season anchors for one run. A season is identified by the calendar year it ends in."""

    draft_year: int  # the upcoming draft = end year of the college season in progress

    @property
    def college_season(self) -> int:
        return self.draft_year

    @property
    def nba_season(self) -> str:
        """NBA season in progress while the projected class plays college ('2026-27')."""
        return nba_season_str(self.draft_year)

    @property
    def last_complete_nba_season(self) -> int:
        """End year of the last finished NBA season (outcome labels are observed through it)."""
        return self.draft_year - 1

    @property
    def last_resolved_college_season(self) -> int:
        """Latest college season whose players' NBA outcomes are fully observed.

        A freshman in season S can be drafted up to S+3 and we observe 4 NBA seasons after the
        debut, so S + 3 + 4 must not exceed the last complete NBA season.
        """
        return self.last_complete_nba_season - 7

    @property
    def last_draft(self) -> int:
        """Latest draft already held (its picks are known)."""
        return self.draft_year - 1


def current_seasons(today: date | None = None) -> Seasons:
    """Seasons for ``today`` (env ``NBA_DRAFT_SEASON`` wins)."""
    override = os.environ.get("NBA_DRAFT_SEASON")
    if override:
        return Seasons(draft_year=int(override))
    today = today or date.today()
    # The college season starts in November; from October we project next summer's draft.
    return Seasons(draft_year=today.year + 1 if today.month >= 10 else today.year)


# ---------------------------------------------------------------- outcome definition
# NBA outcome window: the first N seasons after a player's NBA debut.
OUTCOME_WINDOW_SEASONS = 4
# A player must debut within this many seasons after his last college season to count.
MAX_DEBUT_LAG = 3

# Outcome tiers over the window (VORP summed over the window, eBPM-based proxy). Thresholds are
# set so each tier means something to a front office; see data/labels.py for the definition.
TIER_LABELS: tuple[str, ...] = ("none", "fringe", "rotation", "starter", "star")
TIER_LABELS_ES: dict[str, str] = {
    "none": "Sin NBA",
    "fringe": "Marginal",
    "rotation": "Rotación",
    "starter": "Titular",
    "star": "Estrella",
}
MIN_NBA_MINUTES = 500  # below this over the whole window -> "none"
TIER_VORP_EDGES: tuple[float, float, float] = (1.0, 4.0, 10.0)  # fringe|rotation|starter|star

# Draft-market classes (what the league actually does on draft night).
DRAFT_LABELS: tuple[str, ...] = ("undrafted", "second_round", "late_first", "lottery")

# Feature engineering
SHRINK_MINUTES = 150.0  # pseudo-minutes of population prior blended into low-minute rate stats
# The season in progress is a few games old: shrink harder so 8-game hot streaks don't dominate,
# and pool returning players with last season. Tuned on 1-December snapshots of the validation
# seasons (scripts/early_season_study.py), re-tuned after the SRS + extra-trees model: 350
# pseudo-minutes and full weight on last season.
LIVE_SHRINK_MINUTES = 350.0
PREV_SEASON_WEIGHT = 1.0
MIN_MINUTES_POOL = 60.0  # minimum minutes for a player-season to enter training / the board
