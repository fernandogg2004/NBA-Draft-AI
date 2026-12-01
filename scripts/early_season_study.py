"""Back-test the board on partial seasons and tune the live-season smoothing.

    python scripts/early_season_study.py

1. Trains the evaluation talent model (seasons <= last_resolved - 5, like the build).
2. Tunes (live_shrink, prev_weight) on 1-December snapshots of the two VALIDATION seasons.
3. Reports the tuned settings on the three TEST seasons at 1 Dec / 1 Jan / 1 Feb vs full season.
Writes artifacts/early_season_study.json. Copy the chosen values into settings.py if they win.
"""

from __future__ import annotations

import json
from datetime import date

from nba_draft.build import modeling_table
from nba_draft.data.pull import pull_all
from nba_draft.early import early_metrics, snapshot, tune_live_smoothing
from nba_draft.evaluate import evaluate_talent
from nba_draft.ingest.cbd import CbdClient
from nba_draft.settings import ARTIFACTS_DIR, DATA_DIR, current_seasons

KEYS = ("auc_rotation_plus", "spearman_drafted_model", "top30_hits_model", "n_test_rows")


def main() -> None:
    seasons = current_seasons()
    raw = pull_all(seasons, DATA_DIR, offline=True)
    df = modeling_table(raw, seasons)
    last = seasons.last_resolved_college_season
    full, _, model = evaluate_talent(df, last)
    cbd = CbdClient(DATA_DIR)

    valid = {
        s: (date(s - 1, 12, 1), snapshot(cbd, s, date(s - 1, 12, 1))) for s in (last - 4, last - 3)
    }
    grid = tune_live_smoothing(model, raw, df, valid)
    best = max(grid, key=lambda g: (g["spearman_drafted_model"], g["auc_rotation_plus"]))
    print("validation grid (1 Dec):")
    for g in grid:
        print(
            f"  shrink={g['live_shrink']:>6} prev={g['prev_weight']:<4} "
            + "  ".join(f"{k}={g[k]}" for k in KEYS[:3])
        )
    print("best:", {k: best[k] for k in ("live_shrink", "prev_weight")})

    smoothing = {"live_shrink": best["live_shrink"], "prev_weight": best["prev_weight"]}
    test_seasons = range(last - 2, last + 1)
    cutoffs = {"1 dic": (12, 1, -1), "1 ene": (1, 1, 0), "1 feb": (2, 1, 0)}
    report = {"full_season": {k: full[k] for k in KEYS}, "smoothing": smoothing, "test": {}}
    for label, (m, d, off) in cutoffs.items():
        snaps = {
            s: (date(s + off, m, d), snapshot(cbd, s, date(s + off, m, d))) for s in test_seasons
        }
        res = early_metrics(model, raw, df, snaps, **smoothing)
        report["test"][label] = {k: res[k] for k in KEYS}
    report["grid"] = [{k: g[k] for k in ("live_shrink", "prev_weight", *KEYS)} for g in grid]
    print(json.dumps({k: v for k, v in report.items() if k != "grid"}, indent=2))
    (ARTIFACTS_DIR / "early_season_study.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
