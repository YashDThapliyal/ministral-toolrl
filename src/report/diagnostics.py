"""Seed-0 diagnostics from saved results (CPU only, no model).

Reads results/<arm>_seed0/ and writes results/analysis/diagnostics.json plus two plots:
1. GRPO groups with zero reward variance over training (TRL's `frac_reward_zero_std`).
2. Reward component curves and partial-credit signals (training logs and local val).
3. API-Bank error taxonomy per arm, item counts, paired bootstrap CIs for accuracy gaps.
4. BFCL by category, with paired bootstrap CIs for gaps (abstention categories first).

Usage:
  uv run python -m src.report.diagnostics [--results results] [--boot 10000]
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from src.reward.normalize import values_equal

ALL_ARMS = ("base", "sft", "grpo", "sft_grpo", "grpo_filtered")
ALL_GRPO_ARMS = ("grpo", "sft_grpo", "grpo_filtered")
REQUIRED_ARMS = ("base", "sft", "grpo", "sft_grpo")
COLORS = {"grpo": "#1f77b4", "sft_grpo": "#d62728", "grpo_filtered": "#9467bd"}
PAIRS = (
    ("sft", "base"),
    ("grpo", "base"),
    ("sft_grpo", "base"),
    ("sft_grpo", "sft"),
    ("grpo", "sft"),
    ("grpo_filtered", "base"),
    ("grpo_filtered", "grpo"),
    ("grpo_filtered", "sft"),
)
ABSTENTION = ("irrelevance", "live_irrelevance", "live_relevance")
N_WINDOWS = 10


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """All JSON lines of a file."""
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def pairs_in(arms: Any) -> list[tuple[str, str]]:
    """The comparison pairs whose two arms are both present."""
    return [(a, b) for a, b in PAIRS if a in arms and b in arms]


def paired_bootstrap(a: np.ndarray, b: np.ndarray, n_boot: int, seed: int = 0) -> dict:
    """Mean difference a - b (in points) and a 95% percentile CI, resampling items jointly."""
    if a.shape != b.shape or a.size == 0:
        raise ValueError("paired arrays must be non-empty and the same shape")
    diff = (a.astype(float) - b.astype(float)) * 100
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, diff.size, size=(n_boot, diff.size))
    means = diff[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {
        "gap": round(float(diff.mean()), 2),
        "ci95": [round(float(lo), 2), round(float(hi), 2)],
        "excludes_zero": bool(lo > 0 or hi < 0),
        "n": int(diff.size),
        "a_only": int(((a == 1) & (b == 0)).sum()),
        "b_only": int(((a == 0) & (b == 1)).sum()),
    }


# ------------------------------------------------------------------ 1 and 2: training logs


def windows(values: list[float], n: int = N_WINDOWS) -> list[float]:
    """Mean of `values` in n equal consecutive windows (NaNs ignored)."""
    chunks = np.array_split(np.asarray(values, dtype=float), n)
    return [round(float(np.nanmean(c)), 4) for c in chunks if c.size]


def training_diagnostics(metrics: list[dict[str, Any]]) -> dict[str, Any]:
    """Zero-variance fraction and reward components over training, by tenths of the run."""
    keys = {
        "frac_zero_std": "frac_reward_zero_std",
        "reward": "reward",
        "format": "rewards/format_reward/mean",
        "correctness": "rewards/correctness_reward/mean",
        "exact_match": "diag/exact_match_rate",
        "parse_rate": "diag/parse_rate",
        "mean_pred_calls": "diag/mean_pred_calls",
        "mean_length": "completions/mean_length",
        "clipped_ratio": "completions/clipped_ratio",
        "entropy": "entropy",
    }
    rows = [m for m in metrics if "frac_reward_zero_std" in m]
    out: dict[str, Any] = {"steps": len(rows)}
    for name, key in keys.items():
        vals = [m.get(key, np.nan) for m in rows]
        out[name] = {
            "mean": round(float(np.nanmean(vals)), 4),
            "first_10pct": windows(vals)[0],
            "last_10pct": windows(vals)[-1],
            "by_tenth": windows(vals),
        }
    # Correctness is linear in the partial-credit raw score; exact match is all-or-nothing.
    # If correctness rises while exact match stays flat, the policy is collecting partial credit.
    corr = np.array([m["rewards/correctness_reward/mean"] for m in rows])
    em = np.array([m["diag/exact_match_rate"] for m in rows])
    out["corr_vs_exact_match_r"] = round(float(np.corrcoef(corr, em)[0, 1]), 3)
    zero = np.array([m["frac_reward_zero_std"] for m in rows])
    out["zero_std_vs_exact_match_r"] = round(float(np.corrcoef(zero, em)[0, 1]), 3)
    out["steps_all_groups_zero_std"] = int((zero >= 1.0).sum())
    return out


def series(metrics: list[dict[str, Any]], key: str) -> tuple[list[int], list[float]]:
    """(steps, values) for one logged key."""
    rows = [m for m in metrics if key in m]
    return [m["step"] for m in rows], [m[key] for m in rows]


# ------------------------------------------------------------------ 2: local val partial credit


def local_val_profile(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Call-count behavior and partial credit on the local val set."""
    calls = [r for r in rows if r["n_gold_calls"] > 0]
    nocall = [r for r in rows if r["n_gold_calls"] == 0]
    partial = [r for r in calls if r["binary"] == 0 and r["correctness"] > -3]
    n = len(calls)
    return {
        "n": len(rows),
        "n_call_items": n,
        "n_no_call_items": len(nocall),
        "exact_match": round(float(np.mean([r["binary"] for r in rows])) * 100, 2),
        "exact_match_call_items": round(float(np.mean([r["binary"] for r in calls])) * 100, 2),
        "abstain_correct_no_call_items": round(
            float(np.mean([r["binary"] for r in nocall])) * 100, 2
        ),
        "over_call_rate": round(sum(r["n_pred_calls"] > r["n_gold_calls"] for r in calls) / n, 4),
        "under_call_rate": round(
            sum(0 < r["n_pred_calls"] < r["n_gold_calls"] for r in calls) / n, 4
        ),
        "no_call_on_call_item_rate": round(sum(r["n_pred_calls"] == 0 for r in calls) / n, 4),
        "partial_credit_rate": round(len(partial) / n, 4),
        "mean_correctness_partial": round(float(np.mean([r["correctness"] for r in partial])), 3)
        if partial
        else None,
        "mean_pred_calls": round(float(np.mean([r["n_pred_calls"] for r in calls])), 3),
        "mean_gold_calls": round(float(np.mean([r["n_gold_calls"] for r in calls])), 3),
        "parse_errors": dict(Counter(r["parse_error"] for r in rows if r["parse_error"])),
        "truncated": sum(not r.get("finished", True) for r in rows),
    }


# ------------------------------------------------------------------ 3: API-Bank


def apibank_error(row: dict[str, Any]) -> str:
    """One error type per API-Bank item (first matching rule wins)."""
    if row["correct"]:
        return "correct"
    pred, gold = row.get("pred") or [], row["gold"]
    if row.get("parse_error"):
        return "parse_error"
    if not pred:
        return "no_call"
    same = [p for p in pred if p["name"] == gold["name"]]
    if not same:
        return "wrong_name"
    if row["normalized_correct"]:
        return "value_format_only"
    g = gold["parameters"]

    def errs(p: dict[str, Any]) -> tuple[int, int, int]:
        a = p.get("parameters") or {}
        missing = sum(k not in a for k in g)
        extra = sum(k not in g for k in a)
        wrong = sum(k in a and not values_equal(a[k], v) for k, v in g.items())
        return missing, extra, wrong

    missing, extra, wrong = min((errs(p) for p in same), key=sum)
    if missing:
        return "missing_param"
    if extra:
        return "extra_param"
    if wrong:
        return "wrong_value"
    return "other"


YEAR = re.compile(r"\b(19|20)\d\d\b")


def year_only_error(row: dict[str, Any]) -> bool:
    """True when a call has the gold name and keys and its values differ only in a year."""
    if row["correct"]:
        return False
    g = row["gold"]["parameters"]
    for p in row.get("pred") or []:
        a = p.get("parameters") or {}
        if p["name"] != row["gold"]["name"] or set(a) != set(g):
            continue
        diffs = [k for k in g if a[k] != g[k]]
        if diffs and all(
            isinstance(a[k], str)
            and isinstance(g[k], str)
            and YEAR.sub("Y", a[k]) == YEAR.sub("Y", g[k])
            for k in diffs
        ):
            return True
    return False


def apibank_diagnostics(preds: dict[str, list[dict[str, Any]]], n_boot: int) -> dict[str, Any]:
    """Error taxonomy per arm and level, multi-call rate, and paired bootstrap gaps."""
    out: dict[str, Any] = {"arms": {}, "gaps": {}, "gaps_by_level": {}}
    ids = [r["id"] for r in preds["base"]]
    for arm, rows in preds.items():
        if [r["id"] for r in rows] != ids:
            raise ValueError(f"API-Bank item order differs for {arm}")
        by_level: dict[str, Counter] = defaultdict(Counter)
        for r in rows:
            e = apibank_error(r)
            by_level["all"][e] += 1
            by_level[f"lv{r['level']}"][e] += 1
        out["arms"][arm] = {
            "n": len(rows),
            "strict_acc": round(100 * np.mean([r["correct"] for r in rows]), 2),
            "normalized_acc": round(100 * np.mean([r["normalized_correct"] for r in rows]), 2),
            "multi_call_rate": round(
                float(np.mean([len(r.get("pred") or []) > 1 for r in rows])), 4
            ),
            "errors": {lv: dict(c.most_common()) for lv, c in sorted(by_level.items())},
            "year_only_errors": sum(year_only_error(r) for r in rows),
            "no_call_openings": dict(
                Counter(
                    r["completion"][:40] for r in rows if apibank_error(r) == "no_call"
                ).most_common(3)
            ),
        }
    for key in ("correct", "normalized_correct"):
        arr = {a: np.array([r[key] for r in rows], dtype=int) for a, rows in preds.items()}
        out["gaps"][key] = {
            f"{a}-{b}": paired_bootstrap(arr[a], arr[b], n_boot) for a, b in pairs_in(preds)
        }
    levels = sorted({r["level"] for r in preds["base"]})
    for lv in levels:
        mask = np.array([r["level"] == lv for r in preds["base"]])
        arr = {
            a: np.array([r["correct"] for r in rows], dtype=int)[mask] for a, rows in preds.items()
        }
        out["gaps_by_level"][f"lv{lv}"] = {
            f"{a}-{b}": paired_bootstrap(arr[a], arr[b], n_boot) for a, b in pairs_in(preds)
        }
    return out


# ------------------------------------------------------------------ 4: BFCL


def bfcl_items(run_dir: Path) -> dict[str, dict[str, int]]:
    """{category: {item id: 1 correct / 0 wrong}} from BFCL result and score files."""
    bfcl = json.loads((run_dir / "bfcl.json").read_text())
    root = Path(bfcl["bfcl_dir"])
    root = root if root.is_absolute() else run_dir.parents[1] / root
    out: dict[str, dict[str, int]] = {}
    for score in sorted((root / "score").rglob("BFCL_v4_*_score.json")):
        cat = score.name.removeprefix("BFCL_v4_").removesuffix("_score.json")
        result = next((root / "result").rglob(f"BFCL_v4_{cat}_result.json"))
        ids = [r["id"] for r in read_jsonl(result)]
        lines = read_jsonl(score)
        failed = {r["id"] for r in lines[1:] if "id" in r}
        header = lines[0]
        if len(ids) != header["total_count"] or len(ids) - len(failed) != header["correct_count"]:
            raise ValueError(f"BFCL {cat} counts do not reconcile in {score}")
        out[cat] = {i: int(i not in failed) for i in ids}
    return out


def bfcl_diagnostics(items: dict[str, dict[str, dict[str, int]]], n_boot: int) -> dict[str, Any]:
    """Accuracy per category per arm and paired bootstrap gaps per category and pooled."""
    cats = sorted(items["base"])
    out: dict[str, Any] = {"categories": {}, "gaps": {}}
    for cat in cats:
        ids = sorted(items["base"][cat])
        out["categories"][cat] = {
            "n": len(ids),
            **{a: round(100 * np.mean([items[a][cat][i] for i in ids]), 2) for a in items},
        }
    groups = {c: [c] for c in cats}
    groups["abstention_pooled"] = [c for c in ABSTENTION if c in cats]
    groups["irrelevance_pooled"] = [c for c in ("irrelevance", "live_irrelevance") if c in cats]
    groups["non_irrelevance_pooled"] = [c for c in cats if c not in groups["irrelevance_pooled"]]
    groups["all_pooled"] = cats
    for name, members in groups.items():
        keys = [(c, i) for c in members for i in sorted(items["base"][c])]
        arr = {a: np.array([items[a][c][i] for c, i in keys]) for a in items}
        out["gaps"][name] = {
            f"{a}-{b}": paired_bootstrap(arr[a], arr[b], n_boot) for a, b in pairs_in(items)
        }
        out["gaps"][name]["acc"] = {a: round(100 * float(arr[a].mean()), 2) for a in items}
    return out


def bfcl_abstention_behavior(run_dir: Path) -> dict[str, Any]:
    """On irrelevance items: how often the model emitted a call (any call is a failure)."""
    bfcl = json.loads((run_dir / "bfcl.json").read_text())
    root = run_dir.parents[1] / bfcl["bfcl_dir"]
    out = {}
    for cat in ABSTENTION:
        result = next((root / "result").rglob(f"BFCL_v4_{cat}_result.json"), None)
        if result is None:
            continue
        rows = read_jsonl(result)
        called = sum(isinstance(r["result"], list) and len(r["result"]) > 0 for r in rows)
        out[cat] = {"n": len(rows), "emitted_call": called}
    return out


# ------------------------------------------------------------------ plots


def plot_training(metrics: dict[str, list[dict[str, Any]]], out_dir: Path) -> list[Path]:
    """Zero-variance fraction and reward components over training for both GRPO arms."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def smooth(v: list[float], k: int = 25) -> np.ndarray:
        a = np.asarray(v, dtype=float)
        return np.convolve(a, np.ones(k) / k, mode="valid") if a.size >= k else a

    panels = [
        ("frac_reward_zero_std", "groups with zero reward std"),
        ("rewards/format_reward/mean", "format reward (0 to 1)"),
        ("rewards/correctness_reward/mean", "correctness reward (-3 to 3)"),
        ("diag/exact_match_rate", "exact match rate"),
        ("diag/mean_pred_calls", "predicted calls per completion"),
        ("completions/mean_length", "completion length (tokens)"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.5))
    for ax, (key, title) in zip(axes.flat, panels, strict=True):
        for arm in metrics:
            color = COLORS[arm]
            steps, vals = series(metrics[arm], key)
            s = smooth(vals)
            ax.plot(steps[len(steps) - len(s) :], s, color=color, label=arm)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("step")
        ax.grid(alpha=0.3)
    axes.flat[0].legend()
    fig.suptitle("GRPO training diagnostics, seed 0 (25-step moving average)")
    fig.tight_layout()
    path = out_dir / "grpo_training_diagnostics.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return [path]


# ------------------------------------------------------------------ main


def run(results: Path, n_boot: int) -> dict[str, Any]:
    """Compute every diagnostic and write JSON and plots under results/analysis/."""
    arms = [a for a in ALL_ARMS if (results / f"{a}_seed0" / "bfcl.json").exists()]
    missing = [a for a in REQUIRED_ARMS if a not in arms]
    if missing:
        raise FileNotFoundError(f"seed-0 results missing for {missing}")
    pairs = pairs_in(arms)
    grpo_arms = [a for a in ALL_GRPO_ARMS if a in arms]
    dirs = {a: results / f"{a}_seed0" for a in arms}
    metrics = {a: read_jsonl(dirs[a] / "metrics.jsonl") for a in grpo_arms}
    local = {a: read_jsonl(dirs[a] / "local_val_predictions.jsonl") for a in arms}
    api = {a: read_jsonl(dirs[a] / "apibank_predictions.jsonl") for a in arms}
    bfcl = {a: bfcl_items(dirs[a]) for a in arms}
    local_ids = [r["id"] for r in local["base"]]
    local_arr = {a: np.array([r["binary"] for r in local[a]], dtype=int) for a in arms}
    for a in arms:
        if [r["id"] for r in local[a]] != local_ids:
            raise ValueError(f"local val item order differs for {a}")
    report = {
        "n_boot": n_boot,
        "training": {a: training_diagnostics(metrics[a]) for a in grpo_arms},
        "local_val": {
            "profile": {a: local_val_profile(local[a]) for a in arms},
            "gaps_exact_match": {
                f"{a}-{b}": paired_bootstrap(local_arr[a], local_arr[b], n_boot) for a, b in pairs
            },
        },
        "apibank": apibank_diagnostics(api, n_boot),
        "bfcl": bfcl_diagnostics(bfcl, n_boot),
        "bfcl_abstention_behavior": {a: bfcl_abstention_behavior(dirs[a]) for a in arms},
    }
    out_dir = results / "analysis"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "diagnostics.json").write_text(json.dumps(report, indent=2) + "\n")
    plot_training(metrics, out_dir)
    return report


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--boot", type=int, default=10000)
    args = parser.parse_args(argv)
    run(args.results, args.boot)
    print(f"wrote {args.results / 'analysis' / 'diagnostics.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
