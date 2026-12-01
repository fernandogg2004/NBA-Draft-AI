from __future__ import annotations

from pathlib import Path

import pytest

from nba_draft.build import build
from nba_draft.data.pull import RawData
from nba_draft.service import Store
from nba_draft.settings import Seasons

from .synthetic import DRAFT_YEAR, make_raw


@pytest.fixture(scope="session")
def raw() -> RawData:
    return make_raw()


@pytest.fixture(scope="session")
def artifacts(tmp_path_factory: pytest.TempPathFactory, raw: RawData) -> Path:
    out = tmp_path_factory.mktemp("artifacts")
    build(Seasons(draft_year=DRAFT_YEAR), out_dir=out, raw=raw)
    return out


@pytest.fixture(scope="session")
def store(artifacts: Path) -> Store:
    return Store.load(artifacts)
