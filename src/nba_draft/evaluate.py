"""Honest, strictly temporal evaluation of both models.

Train on older seasons, early-stop on the next two, report on the most recent resolved seasons the
model never saw. Every headline is compared against the obvious alternative: the actual draft order
(for talent) — information the model does NOT have, which makes it a demanding baseline.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import polars as pl
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from nba_draft.models import OrdinalModel, draft_values, fit_ordinal_model, tier_values
from nba_draft.settings import DRAFT_LABELS, TIER_LABELS

GOOD_TIERS = ("rotation", "starter", "star")


def _spearman(a: Any, b: Any) -> float:
    rho = spearmanr(np.asarray(a, dtype=float), np.asarray(b, dtype=float))[0]
    return round(float(rho), 3)


def _ece(prob: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    """Expected calibration error of a binary probability."""
    edges = np.quantile(prob, np.linspace(0, 1, bins + 1))
    idx = np.clip(np.searchsorted(edges, prob, side="right") - 1, 0, bins - 1)
    err = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            err += m.mean() * abs(prob[m].mean() - y[m].mean())
    return round(float(err), 4)


def _splits(df: pl.DataFrame, last: int) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """train <= last-5 | valid last-4..last-3 | test last-2..last."""
    return (
        df.filter(pl.col("season") <= last - 5),
        df.filter(pl.col("season").is_between(last - 4, last - 3)),
        df.filter(pl.col("season").is_between(last - 2, last)),
    )


def talent_metrics(model: OrdinalModel, test: pl.DataFrame) -> dict[str, Any]:
    """Ranking + calibration metrics of a talent model on labelled player-seasons."""
    proba = model.predict_proba(test)
    ev = model.expected_value(proba)
    test = test.with_columns(pl.Series("ev", ev))
    good = test["tier"].is_in(GOOD_TIERS).to_numpy()
    p_good = proba[:, TIER_LABELS.index("rotation") :].sum(axis=1)

    drafted = test.filter(pl.col("pick_now").is_not_null())
    seasons = sorted(set(test["season"].to_list()))
    hits_model, hits_draft = 0, 0
    for s in seasons:
        ts = test.filter(pl.col("season") == s)
        hits_model += int(ts.sort("ev", descending=True).head(30)["tier"].is_in(GOOD_TIERS).sum())
        hits_draft += int(ts.filter(pl.col("pick_now") <= 30)["tier"].is_in(GOOD_TIERS).sum())
    idx = {k: i for i, k in enumerate(TIER_LABELS)}
    y = np.array([idx[t] for t in test["tier"].to_list()])
    logloss = float(-np.mean(np.log(np.clip(proba[np.arange(len(y)), y], 1e-12, 1.0))))
    return {
        "test_seasons": seasons,
        "n_test_rows": test.height,
        "tier_logloss": round(logloss, 5),
        "n_test_drafted": drafted.height,
        "auc_rotation_plus": round(float(roc_auc_score(good, ev)), 4),
        "ece_rotation_plus": _ece(p_good, good.astype(float)),
        "spearman_drafted_model": _spearman(drafted["ev"], drafted["vorp_window"]),
        "spearman_drafted_draft_order": _spearman(-drafted["pick_now"], drafted["vorp_window"]),
        "top30_hits_model": hits_model,
        "top30_hits_draft_first_round": hits_draft,
    }


def evaluate_talent(
    df: pl.DataFrame, last_resolved: int
) -> tuple[dict[str, Any], list[int], OrdinalModel]:
    """Metrics on held-out seasons; returns (metrics, best_rounds, the evaluation model)."""
    train, valid, test = _splits(df.filter(pl.col("season") <= last_resolved), last_resolved)
    model, best = fit_ordinal_model(
        train, "tier", TIER_LABELS, valid=valid, class_values=tier_values(train)
    )
    return {**talent_metrics(model, test), "best_rounds": best}, best, model


def evaluate_market(df: pl.DataFrame, last_draft: int) -> tuple[dict[str, Any], list[int]]:
    train, valid, test = _splits(df.filter(pl.col("season") <= last_draft), last_draft)
    model, best = fit_ordinal_model(
        train, "draft_class", DRAFT_LABELS, valid=valid, class_values=draft_values()
    )
    proba = model.predict_proba(test)
    score = model.expected_value(proba)
    drafted_now = (test["draft_class"] != "undrafted").to_numpy()
    sub = test.with_columns(pl.Series("score", score)).filter(pl.col("pick_now").is_not_null())
    metrics = {
        "test_seasons": sorted(set(test["season"].to_list())),
        "auc_drafted": round(float(roc_auc_score(drafted_now, 1 - proba[:, 0])), 4),
        "ece_drafted": _ece(1 - proba[:, 0], drafted_now.astype(float)),
        "spearman_pick": _spearman(sub["score"], -sub["pick_now"]),
        "best_rounds": best,
    }
    return metrics, best
