"""Team fit: what each NBA roster lacks, and which available prospect best combines talent + fit.

* Coverage of a skill = 50% the average of the team's two best providers (a team needs a couple
  of specialists) + 50% the minutes-weighted average of its rotation (top-9 by minutes).
* Need = how badly the team ranks in that coverage among the 30 teams (0 = best, 1 = worst).
* A prospect's fit = need-weighted average of his skill percentiles.
* Recommendation score = z(talent EV) + ``fit_weight`` x z(fit), among prospects projected to be
  available at the team's pick. Talent stays primary unless the user raises ``fit_weight``.
"""

from __future__ import annotations

import numpy as np
import polars as pl

from nba_draft.financial import Mode, mode_preference
from nba_draft.skills import SKILLS

ROTATION_SIZE = 9
# Backtest on 2010-19 picks: fit did not predict the player's own NBA value beyond his draft
# slot, nor which player teams chose. It stays as a light tiebreaker, not a driver.
DEFAULT_FIT_WEIGHT = 0.15


def team_coverage(players: pl.DataFrame) -> pl.DataFrame:
    """Per-team skill coverage from rostered players with a skill profile.

    ``players`` needs team_abbr, pooled_minutes and the ``skill_*`` columns.
    """
    rows: list[dict[str, float | str]] = []
    for (team,), grp in players.drop_nulls("skill_scoring").group_by(["team_abbr"]):
        rot = grp.sort("pooled_minutes", descending=True).head(ROTATION_SIZE)
        w = rot["pooled_minutes"].to_numpy().astype(float)
        w = w / w.sum() if w.sum() > 0 else np.full(len(w), 1.0 / max(len(w), 1))
        row: dict[str, float | str] = {"team_abbr": str(team)}
        for s in SKILLS:
            vals = rot[f"skill_{s}"].to_numpy().astype(float)
            top2 = float(np.mean(np.sort(vals)[-2:])) if len(vals) else 0.0
            row[f"cov_{s}"] = round(0.5 * top2 + 0.5 * float(vals @ w), 1)
        rows.append(row)
    return pl.DataFrame(rows)


def team_needs(coverage: pl.DataFrame) -> pl.DataFrame:
    """Add need_<skill> in [0, 1] (1 = worst-covered team) and rank_<skill> (1 = best)."""
    n = coverage.height
    exprs: list[pl.Expr] = []
    for s in SKILLS:
        rank = pl.col(f"cov_{s}").rank("min", descending=True)
        exprs += [
            rank.cast(pl.Int64).alias(f"rank_{s}"),
            ((rank - 1) / max(n - 1, 1)).round(3).alias(f"need_{s}"),
        ]
    return coverage.with_columns(exprs)


def draft_order(standings: pl.DataFrame) -> pl.DataFrame:
    """Projected pick by current record (worst first). Ignores the lottery and traded picks."""
    return (
        standings.sort(["win_pct", "wins"])
        .with_row_index("projected_pick", offset=1)
        .with_columns(pl.col("projected_pick").cast(pl.Int64))
    )


def fit_scores(prospects: pl.DataFrame, needs: dict[str, float]) -> np.ndarray:
    """Need-weighted mean skill (0-1) of each prospect for one team."""
    w = np.array([needs[s] for s in SKILLS], dtype=float)
    if w.sum() <= 0:
        return np.zeros(prospects.height)
    w = w**2  # emphasise the real holes over mild ones
    mat = prospects.select([f"skill_{s}" for s in SKILLS]).to_numpy().astype(float) / 100.0
    return np.asarray(np.nan_to_num(mat) @ (w / w.sum()), dtype=float)


def _z(x: np.ndarray) -> np.ndarray:
    sd = x.std()
    return (x - x.mean()) / sd if sd > 0 else np.zeros_like(x)


def recommend(
    board: pl.DataFrame,
    needs: dict[str, float],
    *,
    pick: int,
    fit_weight: float = DEFAULT_FIT_WEIGHT,
    available_only: bool = True,
    candidates: int = 100,
    mode: Mode = "neutral",
    financial_weight: float = 0.0,
) -> pl.DataFrame:
    """Rank prospects for one team at one pick.

    ``board`` needs ev, market_rank and the skill columns. The talent/fit z-scores are computed
    within the top-``candidates`` prospects by EV so a 4,000-player pool doesn't distort them.
    ``mode`` (contender / rebuild) adds ``financial_weight`` x z(floor or ceiling preference).
    """
    pool = board.sort("ev", descending=True).head(candidates)
    pool = pool.with_columns(
        (pl.col("market_rank") >= pick).alias("likely_available"),
        pl.Series("fit", np.round(fit_scores(pool, needs), 4)),
    )
    ev = pool["ev"].to_numpy().astype(float)
    fit = pool["fit"].to_numpy().astype(float)
    score = _z(np.log1p(np.clip(ev, 0, None))) + fit_weight * _z(fit)
    score = score + financial_weight * _z(mode_preference(pool, mode))
    pool = pool.with_columns(pl.Series("team_score", np.round(score, 3)))
    if available_only:
        pool = pool.filter(pl.col("likely_available"))
    return pool.sort("team_score", descending=True).with_row_index("team_rank", offset=1)


def fills(prospect: dict[str, float], needs: dict[str, float], top: int = 3) -> list[str]:
    """The team needs this prospect covers best (need x skill), strongest first."""
    scored = sorted(
        ((needs[s] * float(prospect.get(f"skill_{s}") or 0.0), s) for s in SKILLS), reverse=True
    )
    return [s for v, s in scored[:top] if v >= 25.0]
