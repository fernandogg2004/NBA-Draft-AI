"""Draft order: lottery odds, pick ownership and the list of slots for a mock draft.

* Seeds come from the current standings (worst record = seed 1). The 14 worst teams enter the
  lottery (play-in results are not modelled).
* Lottery: NBA rules since 2019 — 1,000 combinations split 140/140/140/125/105/90/75/60/45/30/20/
  15/10/5, four picks drawn, the rest by record. ``lottery_matrix`` gives P(pick | seed) exactly
  (enumeration of the draws), ``draw_lottery`` samples one outcome for a simulated mock.
* Ownership: traded picks are read from ``config/pick_ownership.csv`` (original team, round,
  owner). Not in any free API, so it is a small hand-maintained table; empty = everyone keeps
  their own picks.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import polars as pl

from nba_draft.settings import REPO_ROOT

LOTTERY_COMBOS: tuple[int, ...] = (140, 140, 140, 125, 105, 90, 75, 60, 45, 30, 20, 15, 10, 5)
LOTTERY_TEAMS = len(LOTTERY_COMBOS)
LOTTERY_DRAWS = 4
OWNERSHIP_PATH = REPO_ROOT / "config" / "pick_ownership.csv"


@lru_cache(maxsize=1)
def lottery_matrix() -> np.ndarray:
    """P(final pick j | lottery seed i), 14x14, by exact enumeration of the four draws."""
    w = np.array(LOTTERY_COMBOS, dtype=float)
    n = LOTTERY_TEAMS
    probs = np.zeros((n, n))

    def recurse(drawn: tuple[int, ...], p: float) -> None:
        if len(drawn) == LOTTERY_DRAWS:
            rest = [i for i in range(n) if i not in drawn]
            for slot, team in enumerate(list(drawn) + rest):
                probs[team, slot] += p
            return
        left = w.sum() - w[list(drawn)].sum()
        for i in range(n):
            if i not in drawn:
                recurse((*drawn, i), p * w[i] / left)

    recurse((), 1.0)
    return probs


def draw_lottery(rng: np.random.Generator) -> list[int]:
    """One lottery outcome: the order of seeds 0..13 in picks 1..14."""
    w = np.array(LOTTERY_COMBOS, dtype=float)
    remaining = list(range(LOTTERY_TEAMS))
    drawn: list[int] = []
    for _ in range(LOTTERY_DRAWS):
        p = w[remaining] / w[remaining].sum()
        drawn.append(remaining.pop(int(rng.choice(len(remaining), p=p))))
    return drawn + remaining


def seeds(standings: pl.DataFrame) -> list[str]:
    """Team abbreviations from worst to best record."""
    return standings.sort(["win_pct", "wins"])["team_abbr"].to_list()


def pick_odds(standings: pl.DataFrame) -> pl.DataFrame:
    """Per team: seed, expected first-round pick, P(#1), P(top 4) and the full distribution."""
    order = seeds(standings)
    mat = lottery_matrix()
    rows = []
    for seed, team in enumerate(order, start=1):
        if seed <= LOTTERY_TEAMS:
            dist = mat[seed - 1]
            expected = float(dist @ np.arange(1, LOTTERY_TEAMS + 1))
            rows.append(
                {
                    "team_abbr": team,
                    "seed": seed,
                    "expected_pick": round(expected, 2),
                    "p_first": round(float(dist[0]), 4),
                    "p_top4": round(float(dist[:4].sum()), 4),
                    "pick_dist": [round(float(x), 4) for x in dist],
                }
            )
        else:
            rows.append(
                {
                    "team_abbr": team,
                    "seed": seed,
                    "expected_pick": float(seed),
                    "p_first": 0.0,
                    "p_top4": 0.0,
                    "pick_dist": [],
                }
            )
    return pl.DataFrame(rows)


@dataclass(frozen=True)
class Slot:
    pick: int
    round: int
    original: str  # team whose record determines the slot
    owner: str  # team that actually makes the pick


def load_ownership(path: Path = OWNERSHIP_PATH) -> dict[tuple[str, int], str]:
    """{(original_team, round): owner} from the hand-maintained CSV (comments start with #)."""
    if not path.exists():
        return {}
    lines = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln and ln[0] != "#"]
    out: dict[tuple[str, int], str] = {}
    for row in csv.DictReader(lines):
        out[(row["original_team"].strip().upper(), int(row["round"]))] = (
            row["owner"].strip().upper()
        )
    return out


def draft_slots(
    standings: pl.DataFrame,
    *,
    rounds: int = 1,
    ownership: dict[tuple[str, int], str] | None = None,
    lottery_order: list[int] | None = None,
) -> list[Slot]:
    """Ordered slots. ``lottery_order`` (from ``draw_lottery``) reshuffles picks 1-14."""
    ownership = ownership or {}
    order = seeds(standings)
    first = list(order)
    if lottery_order is not None:
        first = [order[i] for i in lottery_order] + order[LOTTERY_TEAMS:]
    slots: list[Slot] = []
    for rnd in range(1, rounds + 1):
        for team in first if rnd == 1 else order:  # the second round follows the record
            slots.append(Slot(len(slots) + 1, rnd, team, ownership.get((team, rnd), team)))
    return slots
