"""Vercel entrypoint: the FastAPI app (API under /api + the built frontend).

Vercel detects FastAPI from this file. ``src/`` is put on the path so the function works whether
or not the project itself was pip-installed during the Vercel build.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from api.main import app  # noqa: E402

__all__ = ["app"]
