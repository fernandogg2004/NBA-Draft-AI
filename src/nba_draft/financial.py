"""Financial fit: rookie-contract value and what the team's cap/timeline situation asks for.

Two pieces, both driven by ``config/cba.toml`` (+ the optional ``config/team_payroll.csv``):

* **Surplus value** of a prospect at a pick: expected NBA value over the rookie deal in dollars
  (EV is VORP over 4 seasons x wins per VORP x $ per win) minus the rookie-scale cost of that
  slot. Shown for context: at a FIXED pick every prospect costs the same, so surplus alone
  never reorders the board.
* **Team mode** — what actually changes the choice. A contender (good record, or a payroll over
  the tax/aprons) needs cheap contributors now, so it favours the floor (P(rotation+)); a
  rebuilding team can wait and favours the ceiling (P(starter+) and P(star)). The recommendation
  adds ``financial_weight x z(mode preference)``.
"""

from __future__ import annotations

import csv
import tomllib
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Literal

import numpy as np
import polars as pl

from nba_draft.settings import REPO_ROOT, nba_season_str

CBA_PATH = REPO_ROOT / "config" / "cba.toml"
PAYROLL_PATH = REPO_ROOT / "config" / "team_payroll.csv"
CONTENDER_WIN_PCT = 0.6
REBUILD_WIN_PCT = 0.4

Mode = Literal["contender", "rebuild", "neutral"]
MODE_LABELS_ES: dict[str, str] = {
    "contender": "Compitiendo (prioriza fiabilidad)",
    "rebuild": "Reconstruyendo (prioriza techo)",
    "neutral": "Intermedio",
}


@dataclass(frozen=True)
class Cba:
    season: str
    verified: bool
    salary_cap: float
    luxury_tax: float
    first_apron: float
    second_apron: float
    rookie_first_year: tuple[float, ...]  # picks 1..60
    contract_years: int
    annual_raise: float
    dollars_per_vorp: float

    @property
    def assumptions(self) -> list[str]:
        notes = ["Valor en $ por victoria y victorias por VORP: reglas aproximadas."]
        if not self.verified:
            notes.insert(0, f"Cifras del convenio {self.season}: proyección, no oficiales.")
        return notes

    def rookie_cost(self, pick: int) -> float:
        """Total cost of the rookie contract of ``pick`` over its years (with raises)."""
        first = self.rookie_first_year[min(max(pick, 1), 60) - 1]
        return float(sum(first * (1 + self.annual_raise) ** k for k in range(self.contract_years)))


def load_cba(draft_year: int, path: Path = CBA_PATH) -> Cba:
    """Cap figures for the season the ``draft_year`` rookies sign into (rookie contracts)."""
    return load_cba_season(nba_season_str(draft_year + 1), path)


@lru_cache(maxsize=8)
def load_cba_season(season: str, path: Path = CBA_PATH) -> Cba:
    """Cap figures of one NBA season ('2026-27'); unknown future seasons are projected."""
    raw = tomllib.loads(path.read_text(encoding="utf-8"))
    seasons = raw["seasons"]
    if season not in seasons:  # unknown future season: grow the latest one by 7% a year
        latest = max(seasons)
        years = int(season[:4]) - int(latest[:4])
        base = seasons[latest]
        seasons[season] = {
            "verified": False,
            **{
                k: base[k] * 1.07**years
                for k in ("salary_cap", "luxury_tax", "first_apron", "second_apron")
            },
        }
    s = seasons[season]
    rs = raw["rookie_scale"]
    scale = s["salary_cap"] / seasons[rs["reference_season"]]["salary_cap"]
    first = [float(v) for v in rs["first_year"]]
    last = first[-1]
    ratio = (rs["pick_30_first_year"] / last) ** (1 / (30 - len(first)))
    first += [last * ratio ** (i + 1) for i in range(30 - len(first))]
    first += [float(rs["second_round_first_year"])] * 30
    val = raw["valuation"]
    dollars_per_win = s["salary_cap"] / val["cap_per_win_divisor"]
    return Cba(
        season=season,
        verified=bool(s.get("verified", False)),
        salary_cap=float(s["salary_cap"]),
        luxury_tax=float(s["luxury_tax"]),
        first_apron=float(s["first_apron"]),
        second_apron=float(s["second_apron"]),
        rookie_first_year=tuple(round(v * scale) for v in first),
        contract_years=int(rs["contract_years"]),
        annual_raise=float(rs["annual_raise"]),
        dollars_per_vorp=float(val["wins_per_vorp"]) * dollars_per_win,
    )


STATUS_LABELS_ES: dict[str, str] = {
    "under_cap": "con espacio salarial",
    "over_cap": "sobre el tope salarial",
    "tax": "paga impuesto de lujo",
    "first_apron": "sobre el 1er apron",
    "second_apron": "sobre el 2º apron",
}


@dataclass(frozen=True)
class Payroll:
    total_usd: float
    status: str | None = None  # one of STATUS_LABELS_ES, as published by the salary source


def load_payroll(path: Path = PAYROLL_PATH) -> dict[str, Payroll]:
    if not path.exists():
        return {}
    lines = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln and ln[0] != "#"]
    return {
        r["team"].strip().upper(): Payroll(
            float(r["payroll_usd"]), (r.get("status") or "").strip() or None
        )
        for r in csv.DictReader(lines)
    }


def status_key(payroll: Payroll | None, cba: Cba) -> str | None:
    """Published status if the table has one, else derived from the season's thresholds."""
    if payroll is None:
        return None
    if payroll.status in STATUS_LABELS_ES:
        return payroll.status
    total = payroll.total_usd
    if total >= cba.second_apron:
        return "second_apron"
    if total >= cba.first_apron:
        return "first_apron"
    if total >= cba.luxury_tax:
        return "tax"
    return "over_cap" if total >= cba.salary_cap else "under_cap"


def cap_status(payroll: Payroll | None, cba: Cba) -> str | None:
    key = status_key(payroll, cba)
    return None if key is None else STATUS_LABELS_ES[key]


def team_mode(win_pct: float, payroll: Payroll | None, cba: Cba) -> Mode:
    """The record decides; payroll only tips the teams in the middle.

    A losing team is rebuilding whatever it pays (its expensive roster isn't winning); a winning
    team is contending. A middling team that pays the tax or sits over an apron is built to win
    now, so it counts as a contender too.
    """
    if win_pct >= CONTENDER_WIN_PCT:
        return "contender"
    if win_pct <= REBUILD_WIN_PCT:
        return "rebuild"
    if status_key(payroll, cba) in ("tax", "first_apron", "second_apron"):
        return "contender"
    return "neutral"


def mode_preference(board: pl.DataFrame, mode: Mode) -> np.ndarray:
    """What the team's situation rewards: floor for contenders, ceiling for rebuilders."""
    if mode == "contender":
        return board["p_rotation_plus"].to_numpy().astype(float)
    if mode == "rebuild":
        return (board["p_starter_plus"] + 2 * board["p_star"]).to_numpy().astype(float)
    return np.zeros(board.height)


def surplus_usd(ev: np.ndarray, pick: int, cba: Cba) -> np.ndarray:
    """Expected value of the rookie deal in $ minus its cost at ``pick``."""
    return np.asarray(ev * cba.dollars_per_vorp - cba.rookie_cost(pick), dtype=float)
