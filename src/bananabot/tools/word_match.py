"""Matching what the model searches for, whatever the case and accents."""
from __future__ import annotations

import re
import unicodedata


def fold(text: str) -> str:
    """Lower-case, accents off: "Déploiement" finds "deploiement"."""
    decomposed = unicodedata.normalize("NFKD", text or "")
    return "".join(c for c in decomposed if not unicodedata.combining(c)).casefold()


def query_terms(query: str) -> list[str]:
    """Quoted phrases stay whole; every other word is its own term."""
    phrases = re.findall(r'"([^"]+)"', query or "")
    rest = re.sub(r'"[^"]+"', " ", query or "")
    return [fold(t) for t in phrases + rest.split() if t.strip()]
