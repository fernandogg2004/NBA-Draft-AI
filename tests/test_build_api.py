"""End-to-end: synthetic raw data -> build -> artifacts -> service -> HTTP API."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from nba_draft.service import NotFoundError, Store
from nba_draft.settings import TIER_LABELS

from .synthetic import DRAFT_YEAR


def test_build_writes_every_artifact(artifacts: Path) -> None:
    for name in (
        "board.parquet",
        "explanations.parquet",
        "comps.parquet",
        "teams.parquet",
        "nba_players.parquet",
        "metrics.json",
        "manifest.json",
        "models/talent/threshold_1.txt",
        "models/market/threshold_3.txt",
    ):
        assert (artifacts / name).exists(), name
    metrics = json.loads((artifacts / "metrics.json").read_text())
    assert metrics["talent"]["auc_rotation_plus"] > 0.7  # talent drives outcomes in the fixture
    manifest = json.loads((artifacts / "manifest.json").read_text())
    assert manifest["draft_year"] == DRAFT_YEAR


def test_board_is_the_projected_class_ranked_by_ev(store: Store) -> None:
    board = store.board
    assert board.height > 0
    assert board["ev"].to_list() == sorted(board["ev"].to_list(), reverse=True)
    assert board["rank"][0] == 1
    probs = board.select([f"p_{k}" for k in TIER_LABELS])
    assert abs(probs.sum_horizontal()[0] - 1.0) < 1e-3


def test_service_queries(store: Store) -> None:
    page = store.prospects(limit=5, sort="market")
    assert page["total"] == store.board.height and len(page["rows"]) == 5
    top = page["rows"][0]
    detail = store.prospect(top["athlete_id"])
    assert detail["drivers"] and len(detail["comps"]) == 5
    teams = store.teams_list()
    assert len(teams) == 30 and teams[0]["projected_pick"] == 1
    rec = store.team_board(teams[0]["team_abbr"], fit_weight=0.5, limit=10)
    owned = store.owned_picks(teams[0]["team_abbr"])
    assert rec["pick"] == (owned[0]["pick"] if owned else 1) and rec["rows"]
    with pytest.raises(NotFoundError):
        store.team("ZZZ")


def test_http_api(artifacts: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NBA_DRAFT_ARTIFACTS", str(artifacts))
    from api import main

    main.store.cache_clear()
    client = TestClient(main.app)
    assert client.get("/api/health").json() == {"status": "ok"}
    assert client.get("/api/meta").json()["draft_year"] == DRAFT_YEAR
    rows = client.get("/api/prospects", params={"limit": 3, "position": "G"}).json()["rows"]
    assert all(r["pos_group"] == "G" for r in rows)
    pid = rows[0]["athlete_id"]
    assert client.get(f"/api/prospects/{pid}").status_code == 200
    assert client.get("/api/prospects/999999999").status_code == 404
    abbr = client.get("/api/teams").json()[5]["team_abbr"]
    team = client.get(f"/api/teams/{abbr}").json()
    assert len(team["needs"]) == 7 and team["roster"]
    board = client.get(f"/api/teams/{abbr}/board", params={"pick": 10, "fit_weight": 1}).json()
    assert board["pick"] == 10
    assert client.get("/api/prospects", params={"sort": "bogus"}).status_code == 422
    assert "talent" in client.get("/api/model").json()
    mock = client.get("/api/mock", params={"rounds": 2, "lottery": "random", "seed": 3}).json()
    assert len(mock["picks"]) == 60 and mock["seed"] == 3
    assert client.get("/api/mock", params={"strategy": "nope"}).status_code == 422
    detail = client.get(f"/api/prospects/{pid}").json()
    assert len(detail["history"]) == 1  # the build saved today's snapshot
    main.store.cache_clear()


def test_web_app_imports_no_training_libraries() -> None:
    """The Vercel function ships only polars/numpy/FastAPI: importing the API must not need
    the build-only libraries (a scipy import here took production down once)."""
    import subprocess
    import sys

    code = (
        "import sys, api.main; "
        "heavy = [m for m in ('scipy', 'lightgbm', 'sklearn', 'nba_api', 'requests') "
        "if m in sys.modules]; print(','.join(heavy))"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == ""
