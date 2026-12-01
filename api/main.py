"""FastAPI service: a thin HTTP layer over ``nba_draft.service.Store``.

    uvicorn api.main:app --reload        (after `python -m nba_draft.build`)

Artifacts are read from ``NBA_DRAFT_ARTIFACTS`` (default ``artifacts/``). Routes live under
``/api`` so the built frontend can be served from the same origin.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from nba_draft.mock import Strategy
from nba_draft.service import NotFoundError, Store
from nba_draft.settings import ARTIFACTS_DIR, REPO_ROOT

app = FastAPI(title="NBA Draft AI", version="2.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.environ.get(
        "NBA_DRAFT_AI_CORS", "http://localhost:5173,http://127.0.0.1:5173"
    ).split(","),
    allow_methods=["GET"],
    allow_headers=["*"],
)


@lru_cache(maxsize=1)
def store() -> Store:
    return Store.load(Path(os.environ.get("NBA_DRAFT_ARTIFACTS", ARTIFACTS_DIR)))


def _or_404(fn: Any, *args: Any, **kwargs: Any) -> Any:
    try:
        return fn(*args, **kwargs)
    except NotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/meta")
def meta() -> dict[str, Any]:
    return store().meta()


@app.get("/api/model")
def model() -> dict[str, Any]:
    return store().model_report()


@app.get("/api/prospects")
def prospects(
    limit: int = Query(100, ge=1, le=500),
    offset: int = Query(0, ge=0),
    q: str | None = None,
    position: str | None = Query(None, pattern="^[GFC]$"),
    conference: str | None = None,
    max_class_year: int | None = Query(None, ge=1, le=6),
    sort: str = Query("ev", pattern="^(ev|market|name)$"),
) -> dict[str, Any]:
    return store().prospects(
        limit=limit,
        offset=offset,
        q=q,
        position=position,
        conference=conference,
        max_class_year=max_class_year,
        sort=sort,
    )


@app.get("/api/prospects/{athlete_id}")
def prospect(athlete_id: int) -> dict[str, Any]:
    return _or_404(store().prospect, athlete_id)  # type: ignore[no-any-return]


@app.get("/api/teams")
def teams() -> list[dict[str, Any]]:
    return store().teams_list()


@app.get("/api/teams/{abbr}")
def team(abbr: str) -> dict[str, Any]:
    return _or_404(store().team, abbr)  # type: ignore[no-any-return]


@app.get("/api/teams/{abbr}/board")
def team_board(
    abbr: str,
    pick: int | None = Query(None, ge=1, le=60),
    fit_weight: float = Query(0.35, ge=0.0, le=2.0),
    available_only: bool = True,
    limit: int = Query(25, ge=1, le=100),
    financial_weight: float = Query(0.25, ge=0.0, le=2.0),
) -> dict[str, Any]:
    return _or_404(  # type: ignore[no-any-return]
        store().team_board,
        abbr,
        pick=pick,
        fit_weight=fit_weight,
        available_only=available_only,
        financial_weight=financial_weight,
        limit=limit,
    )


@app.get("/api/mock")
def mock(
    rounds: int = Query(1, ge=1, le=2),
    strategy: Strategy = "market",
    fit_weight: float = Query(0.35, ge=0.0, le=2.0),
    lottery: str = Query("projected", pattern="^(projected|random)$"),
    seed: int | None = Query(None, ge=0),
    financial_weight: float = Query(0.25, ge=0.0, le=2.0),
) -> dict[str, Any]:
    return store().mock(
        financial_weight=financial_weight,
        rounds=rounds,
        strategy=strategy,
        fit_weight=fit_weight,
        lottery=lottery,
        seed=seed,
    )


# Serve the built frontend when present: frontend/dist locally, public/ on Vercel (where the CDN
# serves public/assets itself and only index.html travels with the function).
_DIST = next(
    (
        d
        for d in (REPO_ROOT / "frontend" / "dist", REPO_ROOT / "public")
        if (d / "index.html").exists()
    ),
    None,
)
if _DIST is not None:
    if (_DIST / "assets").exists():
        app.mount("/assets", StaticFiles(directory=_DIST / "assets"), name="assets")
    _INDEX = _DIST / "index.html"

    @app.get("/{path:path}", include_in_schema=False)
    def spa(path: str) -> FileResponse:
        if path.startswith("api/"):
            raise HTTPException(status_code=404, detail="not found")
        return FileResponse(_INDEX, headers={"Cache-Control": "no-cache"})
