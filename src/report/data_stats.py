"""Training-data statistics quoted in REPORT.md, written under results/ so they are traceable.

1. Rows of the GRPO training split with no gold call (the right answer is plain text).
2. Share of top-level argument values in the SFT targets that are numbers written as strings
   (for example "3" instead of 3), which explains the BFCL type errors after SFT.

Usage:
  uv run python -m src.report.data_stats [--data data/processed] [--results results]
Writes results/analysis/data_stats.json.
"""

from __future__ import annotations

import argparse
import json
import re
from collections.abc import Iterable
from pathlib import Path
from typing import Any

NUMERIC = re.compile(r"^\s*-?\d+(\.\d+)?\s*$")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """All JSON lines of a file."""
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def is_numeric_string(value: object) -> bool:
    """True for a string that holds only an integer or decimal number."""
    return isinstance(value, str) and bool(NUMERIC.match(value))


def no_call_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """How many training rows have an empty `gold_calls` list."""
    no_call = sum(not r["gold_calls"] for r in rows)
    return {"rows": len(rows), "no_call": no_call, "share": no_call / len(rows) if rows else 0.0}


def argument_values(rows: Iterable[dict[str, Any]]) -> Iterable[object]:
    """Top-level argument values of every tool call in the SFT completions."""
    for row in rows:
        for message in row["completion"]:
            for tool_call in message.get("tool_calls") or []:
                args = tool_call["function"]["arguments"]
                args = json.loads(args) if isinstance(args, str) else args
                yield from args.values()


def numeric_string_share(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Count of top-level argument values that are numeric strings, and their share."""
    values = list(argument_values(rows))
    numeric = sum(is_numeric_string(v) for v in values)
    share = numeric / len(values) if values else 0.0
    return {"values": len(values), "numeric_strings": numeric, "share": share}


def run(data: Path, results: Path) -> dict[str, Any]:
    """Compute both statistics and write results/analysis/data_stats.json."""
    paths = {name: data / name for name in ("train.jsonl", "sft_train.jsonl")}
    missing = [str(p) for p in paths.values() if not p.exists()]
    if missing:
        raise FileNotFoundError(f"data files missing (run the Phase 02 split first): {missing}")
    report = {
        "train_no_call": no_call_rows(read_jsonl(paths["train.jsonl"])),
        "sft_numeric_strings": numeric_string_share(read_jsonl(paths["sft_train.jsonl"])),
    }
    out_dir = results / "analysis"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "data_stats.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/processed"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args(argv)
    run(args.data, args.results)
    print(f"wrote {args.results / 'analysis' / 'data_stats.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
