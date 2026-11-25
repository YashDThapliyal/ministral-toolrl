"""Phase 06 gate: decide pass/fail from the smoke-test outputs.

Usage: python scripts/smoke_gate.py results/runpod_smoke [--dry]
Writes <dir>/gate.json and exits 1 if any check fails. Checks:
- ministral_loads: load.json exists, BF16 parameters, on CUDA (CPU allowed with --dry)
- parse_rate_over_half: format.json parse rate > 0.5 over the 10 prompts
- baseline_saved: local_val.json exists with the expected item count (100; 4 with --dry)
- tiny_grpo_reward_rises: mean reward over the last 10 GRPO steps is above the first 10
  (with --dry, only that the curve exists)
- reward_check: every gold answer scored the maximum (reward_check.json, if present)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

WINDOW = 10


def _load(path: Path) -> dict[str, Any] | None:
    return json.loads(path.read_text()) if path.exists() else None


def reward_series(metrics: Path) -> list[float]:
    """Per-step mean training reward from metrics.jsonl."""
    if not metrics.exists():
        return []
    rows = [json.loads(line) for line in metrics.read_text().splitlines() if line.strip()]
    return [float(r["reward"]) for r in rows if "reward" in r and "train_runtime" not in r]


def slope(ys: list[float]) -> float:
    """Least-squares slope of ys against step index."""
    n = len(ys)
    if n < 2:
        return 0.0
    mx, my = (n - 1) / 2, sum(ys) / n
    num = sum((i - mx) * (y - my) for i, y in enumerate(ys))
    return num / sum((i - mx) ** 2 for i in range(n))


def evaluate_gate(out: Path, dry: bool) -> dict[str, Any]:
    """All checks with their evidence."""
    checks: dict[str, dict[str, Any]] = {}
    load = _load(out / "load.json")
    ok_dtype = bool(load) and load["param_dtypes"] == ["torch.bfloat16"]
    ok_device = bool(load) and (load["device"] == "cuda" or dry)
    checks["ministral_loads"] = {
        "pass": bool(load) and (ok_dtype or dry) and ok_device,
        "evidence": {k: load.get(k) for k in ("model_class", "param_dtypes", "device", "gpu")}
        if load
        else None,
    }
    fmt = _load(out / "format.json")
    checks["parse_rate_over_half"] = {
        # Dry runs use the Qwen proxy, whose parse rate says nothing about Ministral.
        "pass": bool(fmt) and (fmt["parse_rate"] > 0.5 or dry),
        "evidence": {"parse_rate": fmt["parse_rate"], "n": fmt["n"]} if fmt else None,
    }
    base = _load(out / "local_val.json")
    want = 4 if dry else 100
    checks["baseline_saved"] = {
        "pass": bool(base) and base["n_items"] == want,
        "evidence": {
            k: base["metrics"][k] for k in ("n", "format_rate", "exact_match_rate", "mean_reward")
        }
        if base
        else None,
    }
    rewards = reward_series(out / "tiny_grpo" / "metrics.jsonl")
    first, last = rewards[:WINDOW], rewards[-WINDOW:]
    first_mean = sum(first) / len(first) if first else None
    last_mean = sum(last) / len(last) if last else None
    rises = bool(rewards) and (dry or (len(rewards) >= 2 * WINDOW and last_mean > first_mean))
    pre = _load(out / "tiny_pre" / "local_val.json")
    post = _load(out / "tiny_post" / "local_val.json")
    checks["tiny_grpo_reward_rises"] = {
        "pass": rises,
        "evidence": {
            "steps": len(rewards),
            "first_window_mean": first_mean,
            "last_window_mean": last_mean,
            "slope_per_step": slope(rewards),
            "eval_mean_reward_before": pre["metrics"]["mean_reward"] if pre else None,
            "eval_mean_reward_after": post["metrics"]["mean_reward"] if post else None,
        },
    }
    rc = _load(out / "reward_check.json")
    if rc is not None:
        checks["reward_check"] = {
            "pass": not rc["gold_not_max"],
            "evidence": {"gold_total": rc["gold_total"], "gold_not_max": len(rc["gold_not_max"])},
        }
    return {"pass": all(c["pass"] for c in checks.values()), "dry": dry, "checks": checks}


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--dry", action="store_true")
    args = parser.parse_args(argv)
    gate = evaluate_gate(args.out, args.dry)
    (args.out / "gate.json").write_text(json.dumps(gate, indent=2) + "\n")
    for name, check in gate["checks"].items():
        print(f"{'PASS' if check['pass'] else 'FAIL'}  {name}  {json.dumps(check['evidence'])}")
    print("GATE", "PASS" if gate["pass"] else "FAIL")
    return 0 if gate["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
