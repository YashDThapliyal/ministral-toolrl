"""Plot a training run's reward curves from its metrics.jsonl (no web dashboard needed).

Usage: uv run python scripts/plot_run.py results/<run_name> [--out PATH]
Writes <run_dir>/reward_curve.png: total reward with each component, plus diagnostics
(parse rate, truncation rate, exact match) when present. For SFT runs it plots the loss.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REWARD_KEYS = (
    "reward",
    "rewards/format_reward/mean",
    "rewards/correctness_reward/mean",
    "rewards/binary_reward/mean",
)
DIAG_KEYS = ("diag/parse_rate", "diag/truncated_rate", "diag/exact_match_rate")


def load_metrics(path: Path) -> list[dict[str, Any]]:
    """Rows of metrics.jsonl that are per-step training logs (not the final summary)."""
    rows = []
    with path.open() as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                if "train_runtime" not in row:
                    rows.append(row)
    return rows


def series(rows: list[dict[str, Any]], key: str) -> tuple[list[int], list[float]]:
    """(steps, values) for rows that have `key`."""
    pts = [(r["step"], float(r[key])) for r in rows if key in r and r[key] is not None]
    return [p[0] for p in pts], [p[1] for p in pts]


def plot(rows: list[dict[str, Any]], out: Path, title: str) -> Path:
    """Draw reward (or loss) curves and diagnostics into a PNG."""
    rewards = [k for k in REWARD_KEYS if any(k in r for r in rows)]
    diags = [k for k in DIAG_KEYS if any(k in r for r in rows)]
    n_panels = 1 + bool(diags)
    fig, axes = plt.subplots(n_panels, 1, figsize=(8, 3.2 * n_panels), squeeze=False)
    ax = axes[0][0]
    keys = rewards or ["loss"]
    for key in keys:
        steps, vals = series(rows, key)
        ax.plot(steps, vals, label=key.replace("rewards/", "").replace("/mean", ""))
    ax.set_title(title)
    ax.set_xlabel("step")
    ax.set_ylabel("reward" if rewards else "loss")
    ax.legend(loc="best", fontsize=8)
    ax.grid(alpha=0.3)
    if diags:
        dax = axes[1][0]
        for key in diags:
            steps, vals = series(rows, key)
            dax.plot(steps, vals, label=key.removeprefix("diag/"))
        dax.set_ylim(-0.05, 1.05)
        dax.set_xlabel("step")
        dax.set_ylabel("rate")
        dax.legend(loc="best", fontsize=8)
        dax.grid(alpha=0.3)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=120)
    plt.close(fig)
    return out


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    metrics = args.run_dir / "metrics.jsonl"
    if not metrics.exists():
        print(f"no metrics.jsonl in {args.run_dir}", file=sys.stderr)
        return 1
    rows = load_metrics(metrics)
    if not rows:
        print("metrics.jsonl has no step rows", file=sys.stderr)
        return 1
    out = plot(rows, args.out or args.run_dir / "reward_curve.png", args.run_dir.name)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
