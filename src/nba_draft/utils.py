"""Shared helpers: logging and name normalization for cross-source linking."""

from __future__ import annotations

import logging
import re
import unicodedata

_CONFIGURED = False


def get_logger(name: str) -> logging.Logger:
    """Project logger (configured once, INFO to stderr)."""
    global _CONFIGURED
    if not _CONFIGURED:
        logging.basicConfig(
            level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
        )
        _CONFIGURED = True
    return logging.getLogger(f"nba_draft.{name}")


_NON_ALNUM = re.compile(r"[^a-z0-9 ]+")
_WS = re.compile(r"\s+")
_SUFFIXES = frozenset({"jr", "sr", "ii", "iii", "iv", "v"})


def normalize_text(text: str | None) -> str:
    """Lowercase, fold accents, drop punctuation, collapse whitespace."""
    if not text:
        return ""
    folded = "".join(
        ch for ch in unicodedata.normalize("NFKD", text) if not unicodedata.combining(ch)
    )
    folded = folded.lower().replace("'", "").replace(".", "")
    return _WS.sub(" ", _NON_ALNUM.sub(" ", folded)).strip()


def name_key(name: str | None) -> str:
    """Match key for a person's name: normalized, 'Last, First' reordered, suffixes dropped."""
    if not name:
        return ""
    if "," in name:
        last, _, first = name.partition(",")
        name = f"{first} {last}"
    tokens = normalize_text(name).split(" ")
    while tokens and tokens[-1] in _SUFFIXES:
        tokens.pop()
    return " ".join(t for t in tokens if t)


def school_key(school: str | None) -> str:
    """Loose school key ('Brigham Young' ~ 'BYU' is not solved; used only as a tiebreak)."""
    s = normalize_text(school)
    for word in (" university", "university of ", " college", " state", "the "):
        s = s.replace(word, " ")
    return _WS.sub(" ", s).strip()
