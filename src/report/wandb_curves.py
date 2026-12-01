"""Training curves pulled from the W&B project, binned for plotting (blog and report figures).

For each real training run (named `<arm>-s<seed>`), reads selected `train/*` metrics from W&B,
averages them into consecutive windows of training (so 819-step and 369-step runs share an x-axis),
then takes the mean, min and max across seeds per arm. The W&B histories equal the local
results/<run>/metrics.jsonl logs step for step (checked for grpo-s0 and grpo_filtered-s1).

Usage:
  uv run python -m src.report.wandb_curves [--results results] [--bins 10]
Needs WANDB_API_KEY in the environment. Writes results/summary/wandb_curves.json.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

from src.report.diagnostics import windows

PROJECT = "ministral-toolrl"
METRICS = (
    "train/frac_reward_zero_std",
    "train/reward",
    "train/entropy",
    "train/diag/exact_match_rate",
)
RUN_NAME = re.compile(r"^(?P<arm>[a-z_]+)-s(?P<seed>\d+)$")


def arm_of(run_name: str) -> str | None:
    """Arm name of a real training run (`grpo_filtered-s2` -> `grpo_filtered`), else None."""
    m = RUN_NAME.match(run_name)
    return m["arm"] if m else None


def bin_by_progress(series: dict[int, float], n_bins: int) -> list[float]:
    """Mean of a {step: value} series in each of n_bins consecutive windows of training.
    Uses diagnostics.windows, so tenths match results/analysis/diagnostics.json exactly."""
    steps = sorted(series)
    if not steps or len(steps) < n_bins:
        raise ValueError(f"need at least {n_bins} steps, got {len(steps)}")
    return windows([series[s] for s in steps], n_bins)


def mean_across_seeds(per_seed: list[list[float]]) -> dict[str, Any]:
    """Pointwise mean, min and max over seeds of equally binned series."""
    if len({len(s) for s in per_seed}) != 1:
        raise ValueError("every seed must have the same number of bins")
    cols = list(zip(*per_seed, strict=True))
    return {
        "mean": [sum(c) / len(c) for c in cols],
        "min": [min(c) for c in cols],
        "max": [max(c) for c in cols],
        "n_seeds": len(per_seed),
    }


def fetch(n_bins: int) -> dict[str, Any]:
    """Pull every real run's metrics from W&B and aggregate them per arm."""
    import wandb

    api = wandb.Api(timeout=120)
    per_arm: dict[str, dict[str, list[list[float]]]] = {}
    for run in api.runs(f"{api.default_entity}/{PROJECT}"):
        arm = arm_of(run.name)
        if arm is None or run.state != "finished":
            continue
        rows = list(run.scan_history(keys=["train/global_step", *METRICS], page_size=5000))
        for metric in METRICS:
            series = {
                int(r["train/global_step"]): float(r[metric])
                for r in rows
                if r.get(metric) is not None and r.get("train/global_step") is not None
            }
            if len(series) >= n_bins:
                per_arm.setdefault(arm, {}).setdefault(metric, []).append(
                    bin_by_progress(series, n_bins)
                )
    curves = {
        arm: {metric: mean_across_seeds(seeds) for metric, seeds in metrics.items()}
        for arm, metrics in sorted(per_arm.items())
    }
    return {"project": PROJECT, "n_bins": n_bins, "x": "fraction of training", "arms": curves}


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--bins", type=int, default=10)
    args = parser.parse_args(argv)
    out = args.results / "summary" / "wandb_curves.json"
    out.write_text(json.dumps(fetch(args.bins), indent=2) + "\n")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
