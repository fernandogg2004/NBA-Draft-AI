"""Daily board snapshots: who is rising and falling as the college season goes on.

Every build stores a compact copy of the board under
``artifacts/history/<draft_year>/<date>.parquet`` (one per day; a same-day rebuild overwrites
it). The board then carries the change in rank against the snapshot closest to ``TREND_DAYS`` ago.
"""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import polars as pl

TREND_DAYS = 7
SNAPSHOT_COLS = ("athlete_id", "rank", "ev", "market_rank", "p_rotation_plus")


def history_dir(out_dir: Path, draft_year: int) -> Path:
    return out_dir / "history" / str(draft_year)


def save_snapshot(board: pl.DataFrame, out_dir: Path, draft_year: int, day: date) -> Path:
    path = history_dir(out_dir, draft_year) / f"{day.isoformat()}.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    board.select(SNAPSHOT_COLS).write_parquet(path)
    return path


def load_history(out_dir: Path, draft_year: int) -> pl.DataFrame:
    """All snapshots of one draft class as a long frame with a ``date`` column."""
    folder = history_dir(out_dir, draft_year)
    frames = [
        pl.read_parquet(p).with_columns(pl.lit(date.fromisoformat(p.stem)).alias("date"))
        for p in sorted(folder.glob("*.parquet"))
    ]
    if not frames:
        return pl.DataFrame(
            schema={
                "athlete_id": pl.Int64,
                "rank": pl.Int64,
                "ev": pl.Float64,
                "market_rank": pl.Int64,
                "p_rotation_plus": pl.Float64,
                "date": pl.Date,
            }
        )
    return pl.concat(frames, how="diagonal_relaxed")


def attach_trend(board: pl.DataFrame, history: pl.DataFrame, today: date) -> pl.DataFrame:
    """Add ``rank_prev``, ``rank_delta`` (positive = moved up) and ``trend_since``.

    Compares with the latest snapshot at least ``TREND_DAYS`` old, or else the oldest earlier one.
    Prospects absent from that snapshot get null (new to the board).
    """
    earlier = history.filter(pl.col("date") < today)
    empty = board.with_columns(
        pl.lit(None, dtype=pl.Int64).alias("rank_prev"),
        pl.lit(None, dtype=pl.Int64).alias("rank_delta"),
        pl.lit(None, dtype=pl.Utf8).alias("trend_since"),
    )
    if earlier.height == 0:
        return empty
    dates = sorted(set(earlier["date"].to_list()))
    cutoff = today - timedelta(days=TREND_DAYS)
    old_enough = [d for d in dates if d <= cutoff]
    ref = old_enough[-1] if old_enough else dates[0]
    prev = earlier.filter(pl.col("date") == ref).select(
        "athlete_id", pl.col("rank").alias("rank_prev")
    )
    out = board.join(prev, on="athlete_id", how="left", maintain_order="left")
    return out.with_columns(
        (pl.col("rank_prev") - pl.col("rank")).alias("rank_delta"),
        pl.lit(ref.isoformat()).alias("trend_since"),
    )


def draft_review(
    out_dir: Path, draft_year: int, labelled: pl.DataFrame
) -> dict[str, object] | None:
    """How did the last pre-draft board compare with the real draft of ``draft_year``?

    Uses the latest snapshot taken before draft night (late June) and the actual picks in
    ``labelled`` (modeling table: athlete_id, season, pick_now). Returns None until both exist.
    Rank correlations with the pick are what can be checked right away; NBA outcomes take years.
    """
    from scipy.stats import spearmanr

    hist = load_history(out_dir, draft_year)
    before = hist.filter(pl.col("date") < date(draft_year, 6, 20))
    if before.height == 0:
        return None
    last = before["date"].max()
    snap = before.filter(pl.col("date") == last)
    picks = labelled.filter(
        pl.col("season") == draft_year, pl.col("pick_now").is_not_null()
    ).select("athlete_id", pl.col("pick_now").alias("pick"))
    joined = snap.join(picks, on="athlete_id", how="inner")
    if joined.height < 10:
        return None
    lottery = set(joined.filter(pl.col("pick") <= 14)["athlete_id"].to_list())
    top14_model = set(snap.sort("rank").head(14)["athlete_id"].to_list())
    top14_market = set(snap.sort("market_rank").head(14)["athlete_id"].to_list())
    return {
        "draft_year": draft_year,
        "board_date": str(last),
        "n_drafted_on_board": joined.height,
        "spearman_model_vs_pick": round(float(spearmanr(joined["rank"], joined["pick"])[0]), 3),
        "spearman_market_vs_pick": round(
            float(spearmanr(joined["market_rank"], joined["pick"])[0]), 3
        ),
        "lottery_in_model_top14": len(lottery & top14_model),
        "lottery_in_market_top14": len(lottery & top14_market),
    }
