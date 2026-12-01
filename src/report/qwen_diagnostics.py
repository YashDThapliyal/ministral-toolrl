"""Qwen sanity-check diagnostics from saved results (CPU only, no model).

Reads results/qwen_<arm>_seed0/ and reuses the Ministral diagnostics on them: API-Bank error
taxonomy and paired bootstrap gaps, BFCL per-category accuracy and gaps (including the pooled
non-irrelevance group), and how often each arm emitted a call on abstention items.
Arms are named without the `qwen_` prefix so the comparison pairs in diagnostics.py apply.

Usage:
  uv run python -m src.report.qwen_diagnostics [--results results] [--boot 10000]
Writes results/analysis/qwen_diagnostics.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from src.report.diagnostics import (
    apibank_diagnostics,
    bfcl_abstention_behavior,
    bfcl_diagnostics,
    bfcl_items,
    read_jsonl,
)

QWEN_ARMS = ("base", "sft", "grpo", "grpo_filtered")


def run_dirs(results: Path) -> dict[str, Path]:
    """{arm: results/qwen_<arm>_seed0} for the arms present; base is required."""
    base = results / "qwen_base_seed0"
    if not base.is_dir():
        raise FileNotFoundError(f"{base} is missing; every comparison is against base")
    dirs = {arm: results / f"qwen_{arm}_seed0" for arm in QWEN_ARMS}
    return {arm: path for arm, path in dirs.items() if path.is_dir()}


def run(results: Path, n_boot: int) -> dict[str, Any]:
    """Compute the Qwen diagnostics and write results/analysis/qwen_diagnostics.json."""
    dirs = run_dirs(results)
    api = {a: read_jsonl(d / "apibank_predictions.jsonl") for a, d in dirs.items()}
    report = {
        "n_boot": n_boot,
        "arms": {a: str(d.relative_to(results)) for a, d in dirs.items()},
        "apibank": apibank_diagnostics(api, n_boot),
        "bfcl": bfcl_diagnostics({a: bfcl_items(d) for a, d in dirs.items()}, n_boot),
        "bfcl_abstention_behavior": {a: bfcl_abstention_behavior(d) for a, d in dirs.items()},
    }
    out_dir = results / "analysis"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "qwen_diagnostics.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--boot", type=int, default=10000)
    args = parser.parse_args(argv)
    run(args.results, args.boot)
    print(f"wrote {args.results / 'analysis' / 'qwen_diagnostics.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
