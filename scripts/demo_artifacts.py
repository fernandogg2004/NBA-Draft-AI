"""Build artifacts from the synthetic test data (no network, no API keys).

    python scripts/demo_artifacts.py OUT_DIR

Used by CI to serve the app for the browser smoke test.
"""

from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tests.synthetic import DRAFT_YEAR, make_raw  # noqa: E402

from nba_draft.build import build  # noqa: E402
from nba_draft.settings import Seasons  # noqa: E402

if __name__ == "__main__":
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "artifacts-demo")
    build(Seasons(draft_year=DRAFT_YEAR), out_dir=out, raw=make_raw(), today=date(2026, 12, 1))
    print(f"demo artifacts in {out}")
