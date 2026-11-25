"""Check that completions stop at the answer and that truncation counts as a format failure.

Usage: uv run python scripts/check_generation_length.py results/<run_name>
Reads metrics.jsonl (training rollouts) and, when present, local_val_predictions.jsonl (greedy
eval). Prints and writes <run_dir>/generation_length.json with:
- the share of rollouts clipped at max_completion_length (TRL `completions/clipped_ratio`) and
  the share the reward marked `truncated` (must match up to the parser's stricter rules),
- for eval: the share of unfinished generations and confirmation that every unfinished one has
  format 0 and parse error "truncated".
Also reported: eval answers with text after a call (parse error trailing_text_after_arguments,
i.e. the model kept going after its call instead of stopping).
Exit code 1 if an unfinished eval generation received format credit, or if training rollouts
were clipped more often than the reward marked them truncated (beyond TOLERANCE).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

TOLERANCE = 0.02


def _mean(xs: list[float]) -> float | None:
    return sum(xs) / len(xs) if xs else None


def training_stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Rollout length statistics from metrics.jsonl rows."""

    def col(key: str) -> list[float]:
        return [float(r[key]) for r in rows if r.get(key) is not None]

    return {
        "steps": len([r for r in rows if "completions/mean_length" in r]),
        "mean_clipped_ratio": _mean(col("completions/clipped_ratio")),
        "mean_truncated_rate": _mean(col("diag/truncated_rate")),
        "mean_completion_length": _mean(col("completions/mean_length")),
        "mean_terminated_length": _mean(col("completions/mean_terminated_length")),
    }


def eval_stats(preds: list[dict[str, Any]]) -> dict[str, Any]:
    """Unfinished-generation statistics from local_val_predictions.jsonl rows."""
    unfinished = [p for p in preds if not p.get("finished")]
    credited = [
        p for p in unfinished if p.get("format", 0) > 0 or p.get("parse_error") != "truncated"
    ]
    return {
        "items": len(preds),
        "unfinished": len(unfinished),
        "unfinished_with_format_credit": len(credited),
        "text_after_call": sum(
            p.get("parse_error") == "trailing_text_after_arguments" for p in preds
        ),
    }


def problems(report: dict[str, Any]) -> list[str]:
    """Checks that fail the script."""
    out = []
    if report.get("eval", {}).get("unfinished_with_format_credit", 0):
        out.append("unfinished eval generations received format credit")
    train = report.get("training", {})
    clipped, truncated = train.get("mean_clipped_ratio"), train.get("mean_truncated_rate")
    if clipped is not None and truncated is not None and truncated + TOLERANCE < clipped:
        out.append(
            f"clipped rollouts ({clipped:.3f}) not all scored as truncated ({truncated:.3f})"
        )
    return out


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args(argv)
    report: dict[str, Any] = {}
    metrics = args.run_dir / "metrics.jsonl"
    if metrics.exists():
        report["training"] = training_stats(_read_jsonl(metrics))
    preds = args.run_dir / "local_val_predictions.jsonl"
    if preds.exists():
        report["eval"] = eval_stats(_read_jsonl(preds))
    report["problems"] = problems(report)
    (args.run_dir / "generation_length.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))
    return 1 if report["problems"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
