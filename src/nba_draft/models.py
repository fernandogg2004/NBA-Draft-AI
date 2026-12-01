"""The two models: TALENT (what the player becomes in the NBA) and MARKET (where he gets drafted).

Both outcomes are ORDERED categories, so both are ordinal models built from cumulative binary
LightGBM classifiers (Frank & Hall): booster k estimates P(outcome >= level k). That keeps the
level probabilities coherent (a multiclass model with few examples per level produces artefacts
like "41% starter, 4% rotation, 46% fringe") and each threshold is easy to interpret.

* talent: none < fringe < rotation < starter < star. The board ranks by the expected value
  ``EV = sum_k P(k) * value_k`` where ``value_k`` is the mean NBA VORP of level k in training
  (so EV is "VORP over the first 4 NBA seasons").
* market: undrafted < second round < late first < lottery, for the draft right after the season —
  a stand-in for the consensus big board, used to estimate who is still available at a pick.

Missing values (e.g. no recruiting ranking) are handled natively by LightGBM.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import polars as pl

from nba_draft.features import FEATURES
from nba_draft.settings import DRAFT_LABELS, TIER_LABELS

PARAMS: dict[str, object] = {
    "objective": "binary",
    "learning_rate": 0.03,
    "num_leaves": 15,
    "min_data_in_leaf": 40,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 5.0,
    # Randomised split thresholds: better on every dev metric (log-loss, AUC, ranking).
    "extra_trees": True,
    "verbose": -1,
    "seed": 42,
    "num_threads": 0,
    "deterministic": True,  # reproducible builds across runs and machines
    "force_row_wise": True,
}
# Expected draft slot of each market class (for ordering the projected draft).
DRAFT_CLASS_SLOT: dict[str, float] = {
    "undrafted": 75.0,
    "second_round": 45.0,
    "late_first": 22.0,
    "lottery": 7.0,
}


@dataclass
class OrdinalModel:
    """Cumulative-binary ordinal model: ``boosters[k]`` predicts P(level >= labels[k + 1])."""

    labels: tuple[str, ...]
    boosters: list[lgb.Booster]
    features: tuple[str, ...] = FEATURES
    class_values: dict[str, float] = field(default_factory=dict)

    def _x(self, df: pl.DataFrame) -> np.ndarray:
        return np.asarray(df.select(self.features).to_numpy(), dtype=float)

    def cumulative(self, df: pl.DataFrame) -> np.ndarray:
        """P(level >= k) for k = 1..K-1, made non-increasing in k (pool-adjacent-violators)."""
        x = self._x(df)
        cum = np.column_stack([b.predict(x) for b in self.boosters])
        return _decreasing(cum)

    def predict_proba(self, df: pl.DataFrame) -> np.ndarray:
        cum = self.cumulative(df)
        n = cum.shape[0]
        upper = np.column_stack([np.ones(n), cum])
        lower = np.column_stack([cum, np.zeros(n)])
        return np.asarray(upper - lower, dtype=float)

    def expected_value(self, proba: np.ndarray) -> np.ndarray:
        values = np.array([self.class_values[k] for k in self.labels])
        return np.asarray(proba @ values, dtype=float)

    def contributions(self, df: pl.DataFrame) -> np.ndarray:
        """Per-feature contribution to the expected value.

        ``EV = v_0 + sum_k step_k * sigmoid(z_k)``. LightGBM gives exact TreeSHAP contributions to
        each threshold's log-odds ``z_k``; they are mapped to EV with the local slope
        ``step_k * p_k * (1 - p_k)``. Returns (n_rows, n_features).
        """
        x = self._x(df)
        n_f = len(self.features)
        steps = np.diff([self.class_values[k] for k in self.labels])
        total = np.zeros((x.shape[0], n_f))
        for step, booster in zip(steps, self.boosters, strict=True):
            contrib = np.asarray(booster.predict(x, pred_contrib=True), dtype=float)[:, :n_f]
            p = np.asarray(booster.predict(x), dtype=float)
            total += (step * p * (1 - p))[:, None] * contrib
        return total

    def save(self, path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True)
        for i, b in enumerate(self.boosters, start=1):
            b.save_model(str(path / f"threshold_{i}.txt"))
        meta = {"labels": self.labels, "features": self.features, "class_values": self.class_values}
        (path / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> OrdinalModel:
        meta = json.loads((path / "meta.json").read_text(encoding="utf-8"))
        labels = tuple(meta["labels"])
        boosters = [
            lgb.Booster(model_file=str(path / f"threshold_{i}.txt")) for i in range(1, len(labels))
        ]
        return cls(
            labels=labels,
            boosters=boosters,
            features=tuple(meta["features"]),
            class_values={k: float(v) for k, v in meta["class_values"].items()},
        )


def _decreasing(cum: np.ndarray) -> np.ndarray:
    """Row-wise isotonic (non-increasing) fit by pooling adjacent violators.

    Independently trained thresholds can cross (P(>= starter) > P(>= rotation)); averaging the
    violating block is the least-squares fix and avoids zeroing out a level.
    """
    out = cum.astype(float).copy()
    k = out.shape[1]
    for row in out:
        blocks: list[list[float]] = []  # [sum, count]
        for v in row:
            blocks.append([float(v), 1.0])
            while len(blocks) > 1 and blocks[-2][0] / blocks[-2][1] < blocks[-1][0] / blocks[-1][1]:
                s_, c_ = blocks.pop()
                blocks[-1][0] += s_
                blocks[-1][1] += c_
        vals = [b[0] / b[1] for b in blocks for _ in range(int(b[1]))]
        row[:k] = vals
    return out


def _level(df: pl.DataFrame, label_col: str, labels: tuple[str, ...]) -> np.ndarray:
    idx = {k: i for i, k in enumerate(labels)}
    return np.array([idx[v] for v in df[label_col].to_list()])


def fit_ordinal_model(
    train: pl.DataFrame,
    label_col: str,
    labels: tuple[str, ...],
    *,
    valid: pl.DataFrame | None = None,
    num_rounds: int | list[int] = 2000,
    class_values: dict[str, float] | None = None,
    features: tuple[str, ...] = FEATURES,
    params: dict[str, object] | None = None,
) -> tuple[OrdinalModel, list[int]]:
    """Train one booster per threshold; with ``valid`` early-stop each one.

    Returns (model, best number of rounds per threshold) so the final refit can reuse them.
    """
    if {"season", "athlete_id"} <= set(train.columns):  # deterministic row order
        train = train.sort("season", "athlete_id")
    x_tr = np.asarray(train.select(features).to_numpy(), dtype=float)
    lvl_tr = _level(train, label_col, labels)
    x_va = None if valid is None else np.asarray(valid.select(features).to_numpy(), dtype=float)
    lvl_va = None if valid is None else _level(valid, label_col, labels)
    rounds = num_rounds if isinstance(num_rounds, list) else [num_rounds] * (len(labels) - 1)
    cfg = {**PARAMS, **(params or {})}
    boosters: list[lgb.Booster] = []
    best: list[int] = []
    for k in range(1, len(labels)):
        dtrain = lgb.Dataset(x_tr, label=(lvl_tr >= k).astype(float))
        callbacks: list[Callable[..., Any]] = []
        valid_sets = []
        if x_va is not None and lvl_va is not None:
            valid_sets = [lgb.Dataset(x_va, label=(lvl_va >= k).astype(float))]
            callbacks = [lgb.early_stopping(50, verbose=False)]
        booster = lgb.train(
            cfg,
            dtrain,
            num_boost_round=rounds[k - 1],
            valid_sets=valid_sets,
            callbacks=callbacks,
        )
        n = int(booster.best_iteration or rounds[k - 1])
        if valid_sets:  # refit on train only with the chosen size
            booster = lgb.train(cfg, dtrain, num_boost_round=n)
        boosters.append(booster)
        best.append(n)
    return OrdinalModel(labels, boosters, features, class_values or {}), best


def tier_values(train: pl.DataFrame) -> dict[str, float]:
    """Mean realised NBA value (VORP over the window) of each talent tier in training."""
    # Clip at 0: a "fringe" NBA player (negative VORP) is still worth more than no NBA player.
    means = train.group_by("tier").agg(pl.col("vorp_window").clip(lower_bound=0).mean())
    got = dict(zip(means["tier"].to_list(), means["vorp_window"].to_list(), strict=True))
    return {k: round(float(got.get(k, 0.0)), 3) for k in TIER_LABELS}


def draft_values() -> dict[str, float]:
    """Market 'value' = minus the expected slot, so a higher EV means an earlier pick."""
    return {k: -DRAFT_CLASS_SLOT[k] for k in DRAFT_LABELS}


def importance(model: OrdinalModel, top: int = 15) -> list[dict[str, Any]]:
    """Gain importance summed over the threshold boosters, as shares."""
    gain = np.sum([b.feature_importance("gain") for b in model.boosters], axis=0)
    total = float(gain.sum()) or 1.0
    order = np.argsort(gain)[::-1][:top]
    return [
        {"feature": model.features[i], "share": round(float(gain[i]) / total, 4)} for i in order
    ]
