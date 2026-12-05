"""Full mock draft: every team picks in order from what is left on the board.

Each pick maximises ``base + fit_weight * z(fit for that team)`` over the prospects still
available, where ``base`` depends on the strategy:

* ``market`` — what the league is likely to do (market model rank): a forecast of draft night.
* ``model`` — what the talent model says teams *should* do (expected NBA value).
* ``blend`` — the average of both.

Scores are standardised once over a candidate pool (the union of the best prospects by talent
and by market), so a pick doesn't change the scale for the next team.
"""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
import polars as pl

from nba_draft.draft_order import Slot
from nba_draft.financial import Mode, mode_preference
from nba_draft.fit import fills, fit_scores
from nba_draft.skills import SKILLS

Strategy = Literal["market", "model", "blend"]
CANDIDATES = 150


def _z(x: np.ndarray) -> np.ndarray:
    sd = x.std()
    return (x - x.mean()) / sd if sd > 0 else np.zeros_like(x)


def candidate_pool(board: pl.DataFrame, size: int = CANDIDATES) -> pl.DataFrame:
    by_ev = board.sort("ev", descending=True).head(size)["athlete_id"]
    by_market = board.sort("market_rank").head(size)["athlete_id"]
    ids = pl.concat([by_ev, by_market]).unique()
    return board.filter(pl.col("athlete_id").is_in(ids.implode())).sort("market_rank")


def mock_draft(
    board: pl.DataFrame,
    needs: dict[str, dict[str, float]],
    slots: list[Slot],
    *,
    strategy: Strategy = "market",
    fit_weight: float = 0.35,
    modes: dict[str, Mode] | None = None,
    financial_weight: float = 0.0,
) -> list[dict[str, Any]]:
    """Run the draft. ``needs`` maps team -> {skill: need}; ``modes`` team -> contender/rebuild."""
    pool = candidate_pool(board, max(CANDIDATES, len(slots) + 20))
    talent = _z(np.log1p(np.clip(pool["ev"].to_numpy().astype(float), 0, None)))
    market = _z(-np.log(pool["market_rank"].to_numpy().astype(float)))
    base = {"market": market, "model": talent, "blend": (market + talent) / 2}[strategy]
    fit_cache: dict[str, np.ndarray] = {}
    all_modes: tuple[Mode, ...] = ("contender", "rebuild", "neutral")
    pref = {m: _z(mode_preference(pool, m)) for m in all_modes}
    modes = modes or {}
    taken = np.zeros(pool.height, dtype=bool)
    rows = pool.to_dicts()
    picks: list[dict[str, Any]] = []
    for slot in slots:
        team_needs = needs.get(slot.owner, {s: 0.0 for s in SKILLS})
        if slot.owner not in fit_cache:
            fit_cache[slot.owner] = fit_scores(pool, team_needs)
        fit = fit_cache[slot.owner]
        mode = modes.get(slot.owner, "neutral")
        score = base + fit_weight * _z(fit) + financial_weight * pref[mode]
        score[taken] = -np.inf
        i = int(np.argmax(score))
        taken[i] = True
        p = rows[i]
        picks.append(
            {
                "pick": slot.pick,
                "round": slot.round,
                "team": slot.owner,
                "via": slot.original if slot.original != slot.owner else None,
                "athlete_id": p["athlete_id"],
                "name": p["name"],
                "school": p["team"],
                "pos_group": p["pos_group"],
                "class_year": p["class_year"],
                "height_in": p["height_in"],
                "rank": p["rank"],
                "market_rank": p["market_rank"],
                "ev": p["ev"],
                "p_rotation_plus": p["p_rotation_plus"],
                "p_starter_plus": p["p_starter_plus"],
                "fit": round(float(fit[i]), 4),
                "fills": fills(p, team_needs),
                **{k: p[k] for k in p if k.startswith("skill_")},
            }
        )
    return picks
