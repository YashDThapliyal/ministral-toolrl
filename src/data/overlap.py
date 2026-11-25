"""Train/benchmark overlap check: exact match on (function name, normalized query).

Usage: uv run python -m src.data.overlap  (writes results/overlap.json)
BFCL single-turn data is read from the envs/bfcl environment; API-Bank from data/raw.
"""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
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


# ---------------------------------------------------------------- benchmark loaders and CLI

SINGLE_TURN_FILES = (
    "simple_python",
    "simple_java",
    "simple_javascript",
    "multiple",
    "parallel",
    "parallel_multiple",
    "irrelevance",
    "live_simple",
    "live_multiple",
    "live_parallel",
    "live_parallel_multiple",
    "live_irrelevance",
    "live_relevance",
)


def find_bfcl_data_dir(root: Path) -> Path:
    """bfcl_eval's packaged data directory inside the envs/bfcl virtual environment."""
    hits = sorted(root.glob("envs/bfcl/.venv/lib/python3*/site-packages/bfcl_eval/data"))
    if not hits:
        raise FileNotFoundError("BFCL data not found; run `uv sync --project envs/bfcl`")
    return hits[0]


def _first_user_text(question: list[Any]) -> str:
    for turn in question:
        for msg in turn if isinstance(turn, list) else [turn]:
            if isinstance(msg, dict) and msg.get("role") == "user":
                return str(msg.get("content", ""))
    return ""


def load_bfcl_items(data_dir: Path) -> list[BenchItem]:
    """BFCL single-turn items (one JSON object per line)."""
    items: list[BenchItem] = []
    for cat in SINGLE_TURN_FILES:
        with (data_dir / f"BFCL_v4_{cat}.json").open() as f:
            for line in f:
                if not line.strip():
                    continue
                entry = json.loads(line)
                names = tuple(fn["name"] for fn in entry.get("function", []))
                items.append(
                    BenchItem("bfcl", entry["id"], _first_user_text(entry["question"]), names)
                )
    return items


def load_apibank_items() -> list[BenchItem]:
    """API-Bank items (first user turn of the dialogue and the offered API names)."""
    from src.eval.apibank import load_items

    items, _ = load_items()
    out = []
    for item in items:
        query = next(m["content"] for m in item["messages"] if m["role"] == "user")
        names = tuple(
            item["name_map"].get(t["function"]["name"], t["function"]["name"])
            for t in item["tools"]
        )
        out.append(BenchItem("apibank", item["id"], query, names))
    return out


def query_only_overlap(records: list[dict[str, Any]], items: list[BenchItem]) -> int:
    """Benchmark items whose normalized query alone matches a training query (diagnostic)."""
    train_queries = {
        normalize_query(next(m["content"] for m in r["messages"] if m["role"] == "user"))
        for r in records
    }
    return sum(normalize_query(i.query) in train_queries for i in items)


NEAR_DUPLICATE_JACCARD = 0.8


def _tokens(text: str) -> frozenset[str]:
    return frozenset(normalize_query(text).split())


def near_duplicates(
    records: list[dict[str, Any]], items: list[BenchItem], threshold: float = NEAR_DUPLICATE_JACCARD
) -> list[tuple[str, str, float]]:
    """Benchmark items whose query has token Jaccard >= threshold with a training query
    (diagnostic only; the reported overlap is the exact-match count)."""
    train = [
        (r["id"], _tokens(next(m["content"] for m in r["messages"] if m["role"] == "user")))
        for r in records
    ]
    index: dict[str, list[int]] = {}
    for i, (_, toks) in enumerate(train):
        for tok in toks:
            index.setdefault(tok, []).append(i)
    hits: list[tuple[str, str, float]] = []
    for item in items:
        q = _tokens(item.query)
        best: tuple[float, str] = (0.0, "")
        for i in {i for tok in q for i in index.get(tok, [])}:
            rid, toks = train[i]
            score = len(q & toks) / len(q | toks)
            best = max(best, (score, rid))
        if best[0] >= threshold:
            hits.append((f"{item.benchmark}:{item.item_id}", best[1], round(best[0], 3)))
    return hits


def main(argv: list[str] | None = None) -> int:
    """Write results/overlap.json with train-vs-benchmark exact-match counts."""
    import argparse

    from src.common.config import REPO_ROOT
    from src.data.convert import read_jsonl

    parser = argparse.ArgumentParser(description="Train/benchmark overlap check")
    parser.add_argument(
        "--train", type=Path, default=REPO_ROOT / "data" / "processed" / "train.jsonl"
    )
    parser.add_argument("--bfcl-data", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "results" / "overlap.json")
    args = parser.parse_args(argv)
    records = read_jsonl(args.train)
    benches = {
        "bfcl": load_bfcl_items(args.bfcl_data or find_bfcl_data_dir(REPO_ROOT)),
        "apibank": load_apibank_items(),
    }
    report: dict[str, Any] = {
        "train_records": len(records),
        "match": "function name + normalized query",
    }
    for name, items in benches.items():
        n, hits = count_overlap(records, items)
        report[name] = {
            "items": len(items),
            "overlap": n,
            "query_only_overlap": query_only_overlap(records, items),
            "hits": hits,
            "near_duplicates_jaccard_0.8": near_duplicates(records, items),
        }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            {
                k: {kk: v[kk] for kk in ("items", "overlap", "query_only_overlap")}
                for k, v in report.items()
                if isinstance(v, dict)
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
