"""How sure is the board about a rank? Subsample-and-refit intervals.

The talent model is refit ``N_RESAMPLES`` times, each on a random subset of the training
ATHLETES (all seasons of a player stay together), and the projected class is re-ranked each
time. A prospect's interval is the 10th-90th percentile of the ranks it gets: "#4-#12" means
model disagreement alone moves him that much. It reflects model/data uncertainty, not the far
larger uncertainty of how a 19-year-old's career turns out (that is what the tier
probabilities are for).
"""

from __future__ import annotations

import numpy as np
import polars as pl

from nba_draft.models import fit_ordinal_model
from nba_draft.settings import TIER_LABELS

N_RESAMPLES = 6
SUBSAMPLE = 0.7


def rank_intervals(
    train: pl.DataFrame,
    pool: pl.DataFrame,
    *,
    num_rounds: list[int],
    class_values: dict[str, float],
    seed: int = 7,
    n: int = N_RESAMPLES,
) -> pl.DataFrame:
    """athlete_id, rank_lo, rank_hi for every prospect in ``pool``."""
    rng = np.random.default_rng(seed)
    athletes = train["athlete_id"].unique().sort().to_numpy()
    ranks = np.zeros((n, pool.height))
    for i in range(n):
        keep = rng.choice(athletes, size=int(len(athletes) * SUBSAMPLE), replace=False)
        sub = train.filter(pl.col("athlete_id").is_in(keep.tolist()))
        model, _ = fit_ordinal_model(
            sub, "tier", TIER_LABELS, num_rounds=num_rounds, class_values=class_values
        )
        ev = model.expected_value(model.predict_proba(pool))
        ranks[i] = (-ev).argsort().argsort() + 1
    lo, hi = np.percentile(ranks, [10, 90], axis=0)
    return pl.DataFrame(
        {
            "athlete_id": pool["athlete_id"],
            "rank_lo": np.floor(lo).astype(int),
            "rank_hi": np.ceil(hi).astype(int),
        }
    )
