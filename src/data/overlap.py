"""Train/benchmark overlap check: exact match on (function name, normalized query).

Phase 02 provides the matching logic; Phase 04 adds BFCL and API-Bank loaders that produce
`BenchItem`s and calls `count_overlap` with the training records.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Any

_WS_RE = re.compile(r"\s+")
_PUNCT_RE = re.compile(r"[^\w\s]")


@dataclass(frozen=True)
class BenchItem:
    """One benchmark example reduced to what overlap matching needs."""

    benchmark: str
    item_id: str
    query: str
    function_names: tuple[str, ...]


def normalize_query(text: str) -> str:
    """Lowercase, strip accents and punctuation, collapse whitespace."""
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = _PUNCT_RE.sub(" ", text.lower())
    return _WS_RE.sub(" ", text).strip()


def normalize_name(name: str) -> str:
    """Normalize a function name so 'math.factorial' and 'math_factorial' compare equal."""
    return re.sub(r"[^a-z0-9]", "_", name.lower())


def record_keys(record: dict[str, Any]) -> set[tuple[str, str]]:
    """(normalized function name, normalized first user query) keys for a training record."""
    query = next(m["content"] for m in record["messages"] if m["role"] == "user")
    names = [t["function"]["name"] for t in record["tools"]]
    names += list(record.get("name_map", {}).values())
    q = normalize_query(query)
    return {(normalize_name(n), q) for n in names}


def bench_keys(item: BenchItem) -> set[tuple[str, str]]:
    """Keys for a benchmark item."""
    q = normalize_query(item.query)
    return {(normalize_name(n), q) for n in item.function_names}


def count_overlap(
    records: list[dict[str, Any]], items: list[BenchItem]
) -> tuple[int, list[tuple[str, str]]]:
    """Return (number of overlapping benchmark items, [(bench item id, record id), ...])."""
    index: dict[tuple[str, str], str] = {}
    for rec in records:
        for key in record_keys(rec):
            index.setdefault(key, rec["id"])
    hits: list[tuple[str, str]] = []
    for item in items:
        match = next((index[k] for k in bench_keys(item) if k in index), None)
        if match is not None:
            hits.append((f"{item.benchmark}:{item.item_id}", match))
    return len(hits), hits
