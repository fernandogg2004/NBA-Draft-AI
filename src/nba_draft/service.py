"""Read-only query layer over the build artifacts (shared by the API and the tests)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from nba_draft.draft_order import Slot, draft_slots, draw_lottery, load_ownership, pick_odds
from nba_draft.features import FEATURE_LABELS_ES, LOWER_IS_BETTER
from nba_draft.financial import (
    MODE_LABELS_ES,
    Cba,
    Payroll,
    cap_status,
    load_cba,
    load_cba_season,
    load_payroll,
    surplus_usd,
    team_mode,
)
from nba_draft.fit import DEFAULT_FIT_WEIGHT, fills, recommend
from nba_draft.history import load_history
from nba_draft.mock import Strategy, mock_draft
from nba_draft.settings import DRAFT_LABELS, TIER_LABELS, TIER_LABELS_ES
from nba_draft.skills import SKILL_LABELS_ES, SKILLS

SORTS = {"ev": ("ev", True), "market": ("market_rank", False), "name": ("name", False)}


DEFAULT_FINANCIAL_WEIGHT = 0.25


def _pct(v: float) -> str:
    return "<1%" if 0 < v < 0.01 else f"{round(v * 100)}%"


def recommendation_reason(
    r: dict[str, Any], covered: list[str], team: dict[str, Any], mode: str
) -> str:
    """One plain-language sentence: why this prospect for this team."""
    lead = (
        f"#{r['rank']} en talento ({_pct(r['p_rotation_plus'])} de ser rotación o más, "
        f"{_pct(r['p_star'])} de estrella)"
    )
    if mode == "rebuild" and r["p_star"] >= 0.02:
        lead += "; techo alto, que es lo que prima un equipo en reconstrucción"
    elif mode == "contender" and r["p_rotation_plus"] >= 0.3:
        lead += "; perfil fiable para un equipo que compite"
    if covered:
        holes = ", ".join(
            f"{SKILL_LABELS_ES[s].lower()} (el equipo es {team[f'rank_{s}']}º de 30)"
            for s in covered
        )
        lead += f". Cubre {holes}"
    if not r.get("likely_available", True):
        lead += ". Ojo: el mercado lo sitúa antes de este pick"
    return lead + "."


class NotFoundError(LookupError):
    pass


@dataclass
class Store:
    root: Path
    manifest: dict[str, Any]
    metrics: dict[str, Any]
    board: pl.DataFrame
    explanations: pl.DataFrame
    comps: pl.DataFrame
    players: pl.DataFrame
    teams: pl.DataFrame
    history: pl.DataFrame
    ownership: dict[tuple[str, int], str]
    payroll: dict[str, Payroll]
    cba: Cba  # season the rookies sign into (contract costs)
    cba_now: Cba  # season in progress (team payroll status)
    odds: pl.DataFrame

    @classmethod
    def load(cls, root: str | Path) -> Store:
        r = Path(root)
        if not (r / "manifest.json").exists():
            raise FileNotFoundError(f"No artifacts in {r}. Run `python -m nba_draft.build` first.")
        manifest = json.loads((r / "manifest.json").read_text(encoding="utf-8"))
        teams = pl.read_parquet(r / "teams.parquet")
        return cls(
            root=r,
            manifest=manifest,
            metrics=json.loads((r / "metrics.json").read_text(encoding="utf-8")),
            board=pl.read_parquet(r / "board.parquet"),
            explanations=pl.read_parquet(r / "explanations.parquet"),
            comps=pl.read_parquet(r / "comps.parquet"),
            players=pl.read_parquet(r / "nba_players.parquet"),
            teams=teams,
            history=load_history(r, int(manifest["draft_year"])),
            ownership=load_ownership(),
            payroll=load_payroll(),
            cba=load_cba(int(manifest["draft_year"])),
            cba_now=load_cba_season(manifest["nba_season"]),
            odds=pick_odds(teams),
        )

    # ------------------------------------------------------------------ meta
    def meta(self) -> dict[str, Any]:
        return {
            **self.manifest,
            "n_prospects": self.board.height,
            "tiers": [{"key": k, "label": TIER_LABELS_ES[k]} for k in TIER_LABELS],
            "draft_classes": list(DRAFT_LABELS),
            "skills": [{"key": s, "label": SKILL_LABELS_ES[s]} for s in SKILLS],
            "conferences": sorted(
                c for c in self.board["conference"].unique().to_list() if c is not None
            ),
        }

    def model_report(self) -> dict[str, Any]:
        imp = [
            {**i, "label": FEATURE_LABELS_ES.get(i["feature"], i["feature"])}
            for i in self.metrics.get("importance", [])
        ]
        return {**self.metrics, "importance": imp, "manifest": self.manifest}

    # ----------------------------------------------------------------- board
    def prospects(
        self,
        *,
        limit: int = 100,
        offset: int = 0,
        q: str | None = None,
        position: str | None = None,
        conference: str | None = None,
        max_class_year: int | None = None,
        sort: str = "ev",
    ) -> dict[str, Any]:
        df = self.board
        if q:
            needle = q.lower()
            df = df.filter(
                pl.col("name").str.to_lowercase().str.contains(needle, literal=True)
                | pl.col("team").str.to_lowercase().str.contains(needle, literal=True)
            )
        if position:
            df = df.filter(pl.col("pos_group") == position)
        if conference:
            df = df.filter(pl.col("conference") == conference)
        if max_class_year:
            df = df.filter(pl.col("class_year") <= max_class_year)
        col, desc = SORTS.get(sort, SORTS["ev"])
        df = df.sort(col, descending=desc)
        return {"total": df.height, "rows": df.slice(offset, limit).to_dicts()}

    def prospect(self, athlete_id: int) -> dict[str, Any]:
        row = self.board.filter(pl.col("athlete_id") == athlete_id)
        if row.height == 0:
            raise NotFoundError(f"prospect {athlete_id} not on the board")
        expl = self.explanations.filter(pl.col("athlete_id") == athlete_id)
        drivers = [
            {
                "feature": r["feature"],
                "label": FEATURE_LABELS_ES.get(r["feature"], r["feature"]),
                "value": r["value"],
                "contribution": r["contribution"],
                "lower_is_better": r["feature"] in LOWER_IS_BETTER,
            }
            for r in expl.sort(pl.col("contribution").abs(), descending=True).head(10).to_dicts()
        ]
        comps = self.comps.filter(pl.col("athlete_id") == athlete_id).sort("comp_rank").to_dicts()
        history = [
            {**h, "date": h["date"].isoformat()}
            for h in self.history.filter(pl.col("athlete_id") == athlete_id)
            .sort("date")
            .select("date", "rank", "ev", "market_rank")
            .to_dicts()
        ]
        return {
            "prospect": row.row(0, named=True),
            "drivers": drivers,
            "comps": comps,
            "history": history,
        }

    # ----------------------------------------------------------------- teams
    def _team_row(self, abbr: str) -> dict[str, Any]:
        row = self.teams.filter(pl.col("team_abbr") == abbr.upper())
        if row.height == 0:
            raise NotFoundError(f"team {abbr} not found")
        return row.row(0, named=True)

    def _team_needs(self, t: dict[str, Any]) -> dict[str, float]:
        return {s: float(t.get(f"need_{s}") or 0.0) for s in SKILLS}

    @staticmethod
    def _needs(team: dict[str, Any]) -> list[dict[str, Any]]:
        out = [
            {
                "skill": s,
                "label": SKILL_LABELS_ES[s],
                "coverage": team.get(f"cov_{s}"),
                "rank": team.get(f"rank_{s}"),
                "need": team.get(f"need_{s}"),
            }
            for s in SKILLS
        ]
        return sorted(out, key=lambda d: -(d["need"] or 0))

    def _slots(self, rounds: int = 2, lottery_order: list[int] | None = None) -> list[Slot]:
        return draft_slots(
            self.teams, rounds=rounds, ownership=self.ownership, lottery_order=lottery_order
        )

    def owned_picks(self, abbr: str) -> list[dict[str, Any]]:
        """Projected picks (both rounds, no lottery) the team owns, own or acquired."""
        return [
            {"pick": s.pick, "round": s.round, "via": s.original if s.original != abbr else None}
            for s in self._slots()
            if s.owner == abbr
        ]

    def finances(self, t: dict[str, Any]) -> dict[str, Any]:
        payroll = self.payroll.get(t["team_abbr"])
        mode = team_mode(float(t["win_pct"]), payroll, self.cba_now)
        return {
            "mode": mode,
            "mode_label": MODE_LABELS_ES[mode],
            "payroll_usd": payroll.total_usd if payroll else None,
            "cap_status": cap_status(payroll, self.cba_now),
            "cba_season": self.cba.season,
            "assumptions": self.cba.assumptions,
        }

    def _odds_row(self, abbr: str) -> dict[str, Any]:
        row = self.odds.filter(pl.col("team_abbr") == abbr)
        return row.row(0, named=True) if row.height else {}

    def teams_list(self) -> list[dict[str, Any]]:
        rows = []
        for t in self.teams.sort("projected_pick").to_dicts():
            odds = self._odds_row(t["team_abbr"])
            rows.append(
                {
                    "team_abbr": t["team_abbr"],
                    "team_name": t["team_name"],
                    "conference": t["conference"],
                    "wins": t["wins"],
                    "losses": t["losses"],
                    "projected_pick": t["projected_pick"],
                    "expected_pick": odds.get("expected_pick"),
                    "p_top4": odds.get("p_top4"),
                    "picks": self.owned_picks(t["team_abbr"]),
                    "top_needs": [n["label"] for n in self._needs(t)[:3]],
                }
            )
        return rows

    def team(self, abbr: str) -> dict[str, Any]:
        t = self._team_row(abbr)
        roster = (
            self.players.filter(pl.col("team_abbr") == t["team_abbr"])
            .sort("pooled_minutes", descending=True, nulls_last=True)
            .to_dicts()
        )
        keys = ("team_abbr", "team_name", "conference", "wins", "losses", "projected_pick")
        return {
            "team": {k: t[k] for k in keys},
            "odds": self._odds_row(t["team_abbr"]),
            "picks": self.owned_picks(t["team_abbr"]),
            "finances": self.finances(t),
            "needs": self._needs(t),
            "roster": roster,
        }

    def team_board(
        self,
        abbr: str,
        *,
        pick: int | None = None,
        fit_weight: float = DEFAULT_FIT_WEIGHT,
        available_only: bool = True,
        limit: int = 25,
        financial_weight: float = DEFAULT_FINANCIAL_WEIGHT,
    ) -> dict[str, Any]:
        t = self._team_row(abbr)
        fin = self.finances(t)
        needs = self._team_needs(t)
        if pick is None:  # first pick the team actually owns (else its own slot)
            owned = self.owned_picks(t["team_abbr"])
            pick = owned[0]["pick"] if owned else int(t["projected_pick"])
        recs = recommend(
            self.board,
            needs,
            pick=pick,
            fit_weight=fit_weight,
            available_only=available_only,
            mode=fin["mode"],
            financial_weight=financial_weight,
        ).head(limit)
        recs = recs.with_columns(
            pl.Series("value_usd", np.round(recs["ev"].to_numpy() * self.cba.dollars_per_vorp)),
            pl.Series("surplus_usd", np.round(surplus_usd(recs["ev"].to_numpy(), pick, self.cba))),
        )
        rows = []
        for r in recs.to_dicts():
            covered = fills(r, needs)
            r["fills"] = [SKILL_LABELS_ES[s] for s in covered]
            r["reason"] = recommendation_reason(r, covered, t, fin["mode"])
            rows.append(r)
        return {
            "team": t["team_abbr"],
            "pick": pick,
            "fit_weight": fit_weight,
            "available_only": available_only,
            "financial_weight": financial_weight,
            "finances": fin,
            "rookie_cost_usd": round(self.cba.rookie_cost(pick)),
            "needs": self._needs(t),
            "rows": rows,
        }

    # ------------------------------------------------------------------ mock
    def mock(
        self,
        *,
        rounds: int = 1,
        strategy: Strategy = "market",
        fit_weight: float = 0.0,
        lottery: str = "projected",
        seed: int | None = None,
        financial_weight: float = 0.0,
    ) -> dict[str, Any]:
        """Full mock draft. lottery="random" draws a lottery (``seed`` makes it repeatable)."""
        order = None
        if lottery == "random":
            seed = seed if seed is not None else int(np.random.default_rng().integers(1_000_000))
            order = draw_lottery(np.random.default_rng(seed))
        slots = self._slots(rounds, order)
        needs = {t["team_abbr"]: self._team_needs(t) for t in self.teams.to_dicts()}
        modes = {t["team_abbr"]: self.finances(t)["mode"] for t in self.teams.to_dicts()}
        picks = mock_draft(
            self.board,
            needs,
            slots,
            strategy=strategy,
            fit_weight=fit_weight,
            modes=modes,
            financial_weight=financial_weight,
        )
        for p in picks:
            p["fills"] = [SKILL_LABELS_ES[s] for s in p["fills"]]
        return {
            "rounds": rounds,
            "strategy": strategy,
            "fit_weight": fit_weight,
            "lottery": lottery,
            "seed": seed,
            "lottery_top4": [s.original for s in slots[:4]] if order is not None else None,
            "picks": picks,
        }
