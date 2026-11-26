"""Report plots from saved results (no W&B needed).

1. results/summary/reward_curves.png: total reward and exact match over training for every
   GRPO run (moving average), from metrics.jsonl.
2. results/summary/bfcl_by_arm.png: BFCL single-turn pooled accuracy and API-Bank accuracy by
   arm; bars are the mean across seeds, error bars the sample std when there are >= 2 seeds,
   and each seed is drawn as a dot.
3. results/summary/reward_components.png: format and correctness reward over training for
   every GRPO run.

Usage:
  uv run python -m src.report.plots [--results results]
Run `python -m src.report.aggregate` first (this reads results/summary/table.json).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from src.report.aggregate import ARM_LABELS, ARM_ORDER, RUN_RE  # noqa: E402

GRPO_ARMS = ("grpo", "sft_grpo", "grpo_filtered", "grpo_binary", "qwen_grpo", "qwen_grpo_filtered")
COLORS = {
    "base": "#7f7f7f",
    "sft": "#2ca02c",
    "grpo": "#1f77b4",
    "sft_grpo": "#d62728",
    "grpo_filtered": "#9467bd",
    "grpo_binary": "#8c564b",
    "qwen_base": "#c7c7c7",
    "qwen_sft": "#98df8a",
    "qwen_grpo": "#aec7e8",
    "qwen_grpo_filtered": "#c5b0d5",
}
SMOOTH = 25


def smooth(values: list[float], k: int = SMOOTH) -> np.ndarray:
    """Moving average (valid part only); short series are returned unchanged."""
    a = np.asarray(values, dtype=float)
    return np.convolve(a, np.ones(k) / k, mode="valid") if a.size >= k else a


def grpo_runs(results: Path) -> dict[str, list[dict[str, Any]]]:
    """{run name: metrics rows} for every GRPO-family run with a metrics.jsonl."""
    out = {}
    for d in sorted(results.iterdir()):
        m = RUN_RE.match(d.name)
        f = d / "metrics.jsonl"
        if m and m["arm"] in GRPO_ARMS and f.exists():
            rows = [json.loads(x) for x in f.read_text().splitlines() if x.strip()]
            out[d.name] = [r for r in rows if "reward" in r]
    return out


def plot_curves(
    runs: dict[str, list[dict]], keys: list[tuple[str, str]], title: str, path: Path
) -> None:
    """One panel per key, one line per run (colored by arm; seeds share the color)."""
    fig, axes = plt.subplots(1, len(keys), figsize=(5.5 * len(keys), 4))
    for ax, (key, label) in zip(np.atleast_1d(axes), keys, strict=True):
        for name, rows in runs.items():
            arm = RUN_RE.match(name)["arm"]
            steps = [r["step"] for r in rows if key in r]
            s = smooth([r[key] for r in rows if key in r])
            ax.plot(steps[len(steps) - len(s) :], s, color=COLORS[arm], label=name, lw=1.2)
        ax.set_title(label, fontsize=10)
        ax.set_xlabel("optimizer step")
        ax.grid(alpha=0.3)
    np.atleast_1d(axes)[0].legend(fontsize=8)
    fig.suptitle(f"{title} ({SMOOTH}-step moving average)")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_bars(table: dict[str, Any], path: Path) -> None:
    """BFCL pooled and API-Bank strict accuracy by arm, with seed dots and std error bars."""
    metrics = (("bfcl_pooled", "BFCL v4 single-turn, pooled"), ("apibank_overall", "API-Bank"))
    arms = [a for a in ARM_ORDER if a in table]
    fig, axes = plt.subplots(1, 2, figsize=(max(11, 1.4 * len(arms) + 3), 4.6))
    for ax, (key, label) in zip(axes, metrics, strict=True):
        for i, arm in enumerate(arms):
            c = table[arm].get(key)
            if c is None:
                continue
            ax.bar(i, c["mean"], color=COLORS[arm], alpha=0.8,
                   yerr=c["std"] if c["std"] is not None else None, capsize=4)  # fmt: skip
            ax.scatter([i] * len(c["values"]), c["values"], color="black", s=12, zorder=3)
            ax.text(i, c["mean"] + 1.5, f"n={c['n']}", ha="center", fontsize=8)
        ax.set_xticks(range(len(arms)), [ARM_LABELS[a] for a in arms], rotation=20, ha="right")
        ax.set_ylabel("accuracy (%)")
        ax.set_title(label)
        ax.set_ylim(0, 100)
        ax.grid(axis="y", alpha=0.3)
    fig.suptitle("Accuracy by arm (bar: mean over seeds; dots: seeds; n: seeds)")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args(argv)
    out = args.results / "summary"
    out.mkdir(parents=True, exist_ok=True)
    runs = grpo_runs(args.results)
    plot_curves(runs, [("reward", "total reward (-3 to 4)"),
                       ("diag/exact_match_rate", "exact match on training samples")],
                "GRPO reward curves", out / "reward_curves.png")  # fmt: skip
    plot_curves(runs, [("rewards/format_reward/mean", "format reward (0 to 1)"),
                       ("rewards/correctness_reward/mean", "correctness reward (-3 to 3)")],
                "GRPO reward components", out / "reward_components.png")  # fmt: skip
    table = json.loads((out / "table.json").read_text())
    plot_bars(table, out / "bfcl_by_arm.png")
    print(f"wrote plots to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
