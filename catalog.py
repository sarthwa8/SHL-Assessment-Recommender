"""
Catalog loading, test-type mapping, TF-IDF retrieval, and prompt formatting.
All data structures are built once at import time (module-level singletons).
"""

import json
import re
from pathlib import Path
from typing import List

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ---------------------------------------------------------------------------
# Test-type code mapping
# ---------------------------------------------------------------------------

KEYS_TO_CODE: dict[str, str] = {
    "Ability & Aptitude": "A",
    "Knowledge & Skills": "K",
    "Personality & Behavior": "P",
    "Biodata & Situational Judgment": "B",
    "Simulations": "S",
    "Competencies": "C",
    "Assessment Exercises": "E",
    "Development & 360": "D",
}


def get_test_type(keys: list) -> str:
    codes = [KEYS_TO_CODE.get(k, k[:1].upper()) for k in keys]
    # Deduplicate while preserving order
    seen: set = set()
    unique = [c for c in codes if not (c in seen or seen.add(c))]
    return ", ".join(unique) if unique else "K"


# ---------------------------------------------------------------------------
# Catalog loading
# ---------------------------------------------------------------------------

_CATALOG_PATH = Path(__file__).parent / "shl_product_catalog.json"


def _load_raw() -> list:
    with open(_CATALOG_PATH, encoding="utf-8") as f:
        return json.loads(f.read(), strict=False)


_URL_NAME_OVERRIDES: dict[str, str] = {
    "https://www.shl.com/products/product-catalog/view/microsoft-excel-365-new/": "Microsoft Excel 365 (New)",
}


def _enrich(item: dict) -> dict:
    """Add derived fields to a raw catalog item."""
    item = dict(item)
    # Normalize whitespace in name (catalog JSON has control chars that corrupt some names)
    item["name"] = re.sub(r'\s+', ' ', item.get("name", "")).strip()
    # Apply URL-based name overrides for items whose names are unrecoverable from normalization alone
    link = item.get("link", "")
    if link in _URL_NAME_OVERRIDES:
        item["name"] = _URL_NAME_OVERRIDES[link]
    item["test_type"] = get_test_type(item.get("keys", []))
    return item


# ---------------------------------------------------------------------------
# Compact index for system prompt
# ---------------------------------------------------------------------------

def _build_compact_index(catalog: list) -> str:
    lines: list[str] = []
    for item in catalog:
        levels = ", ".join(item.get("job_levels", [])) or "All levels"
        dur = item.get("duration") or "—"
        line = (
            f"{item['name']} | {item['link']} | {item['test_type']} "
            f"| {levels} | {dur}"
        )
        lines.append(line)
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# TF-IDF index for semantic retrieval
# ---------------------------------------------------------------------------

def _doc_for_item(item: dict) -> str:
    parts = [
        item.get("name", ""),
        item.get("description", ""),
        " ".join(item.get("keys", [])),
        " ".join(item.get("job_levels", [])),
    ]
    return " ".join(p for p in parts if p)


class _TFIDFIndex:
    def __init__(self, catalog: list):
        self._catalog = catalog
        docs = [_doc_for_item(it) for it in catalog]
        self._vec = TfidfVectorizer(ngram_range=(1, 2), max_features=20_000, sublinear_tf=True)
        self._matrix = self._vec.fit_transform(docs)

    def retrieve(self, query: str, top_k: int = 15) -> list:
        q_vec = self._vec.transform([query])
        scores = cosine_similarity(q_vec, self._matrix).flatten()
        top_indices = np.argsort(scores)[::-1][:top_k]
        return [self._catalog[i] for i in top_indices if scores[i] > 0]


def format_retrieved_items(items: list) -> str:
    """Render full details of retrieved items for injection into the prompt."""
    if not items:
        return ""
    lines = ["Potentially relevant catalog entries (full details):"]
    for item in items:
        desc = item.get("description", "").strip()
        levels = ", ".join(item.get("job_levels", [])) or "All levels"
        dur = item.get("duration") or "—"
        langs = ", ".join(item.get("languages", [])[:5])
        if len(item.get("languages", [])) > 5:
            langs += f" (+{len(item['languages']) - 5} more)"
        lines.append(
            f"  • {item['name']} [{item['test_type']}] | {item['link']}\n"
            f"    Levels: {levels} | Duration: {dur} | Languages: {langs or '—'}\n"
            f"    {desc}"
        )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Module-level singletons — built once on first import
# ---------------------------------------------------------------------------

_catalog: list | None = None
_compact_index: str | None = None
_tfidf_index: _TFIDFIndex | None = None
_valid_urls: set | None = None


def _ensure_loaded() -> None:
    global _catalog, _compact_index, _tfidf_index, _valid_urls
    if _catalog is not None:
        return
    raw = _load_raw()
    _catalog = [_enrich(it) for it in raw]
    _compact_index = _build_compact_index(_catalog)
    _tfidf_index = _TFIDFIndex(_catalog)
    _valid_urls = {item["link"] for item in _catalog}


def get_compact_index() -> str:
    _ensure_loaded()
    return _compact_index  # type: ignore[return-value]


def retrieve(query: str, top_k: int = 15) -> list:
    _ensure_loaded()
    return _tfidf_index.retrieve(query, top_k)  # type: ignore[union-attr]


def get_valid_urls() -> set:
    _ensure_loaded()
    return _valid_urls  # type: ignore[return-value]


def get_catalog() -> list:
    _ensure_loaded()
    return _catalog  # type: ignore[return-value]
