"""Summary metrics across all seeds from saved results (CPU only, read-only).

Reads results/<run>/ (predictions, BFCL score files, training logs), results/cost_log.csv and
results/prompt_scores_*/, and writes results/analysis/summary_metrics.json:
1. Error types, base vs each SFT seed (local val, API-Bank, BFCL), with % change per seed.
2. Accuracy on items that need 2+ calls (local val, BFCL parallel categories).
3. Relative error reduction, SFT and SFT then GRPO vs base.
4. GRPO training reward and fully-correct sample rate, first vs last 10% of steps.
5. Zero-variance group share during GRPO training.
6. Run counts, eval items, rollouts, GPU hours, cost, vLLM throughput from logs.

Base is evaluated once (no training, greedy decoding); every SFT seed is compared with it.

Usage:
  uv run python -m src.report.summary_metrics [--results results]
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import statistics as st
from collections import Counter
from pathlib import Path
from typing import Any

from src.report.diagnostics import apibank_error, bfcl_items, read_jsonl, windows

SEEDS = {
    "base": (0,),
    "sft": (0, 1, 2),
    "sft_grpo": (0, 1, 2),
    "grpo": (0,),
    "grpo_filtered": (0, 1, 2),
}
TRAIN_RUNS = ("qwen_grpo_seed0", "qwen_grpo_filtered_seed0")
ROLLOUTS_PER_STEP = 32  # 4 prompts x 8 generations (configs/grpo.yaml)
PARALLEL = ("parallel", "parallel_multiple", "live_parallel", "live_parallel_multiple")
MULTIPLE = ("multiple", "live_multiple")
NON_LIVE_AST = (
    "simple_python",
    "simple_java",
    "simple_javascript",
    "multiple",
    "parallel",
    "parallel_multiple",
)
TOOL_MARK = re.compile(r"\[TOOL_CALLS\]|<tool_call>")
THROUGHPUT = re.compile(r"Avg generation throughput: ([\d.]+) tokens/s, Running: (\d+)")
SCORING_DONE = re.compile(
    r"Processed prompts: 100%.*?([\d.]+)it/s, est\. speed input: ([\d.]+) toks/s, "
    r"output: ([\d.]+) toks/s"
)
RUN_DIR = re.compile(r"(qwen_)?[a-z_]+_seed\d+")

LOCAL_KEYS = (
    "format_fail",
    "parse_fail",
    "missed_call",
    "spurious_call",
    "call_decision",
    "wrong_call_count",
    "not_exact",
)
API_KEYS = (
    "parse_error",
    "no_call",
    "wrong_name",
    "missing_param",
    "extra_param",
    "wrong_value",
    "value_format_only",
    "errors",
)
BFCL_KEYS = (
    "malformed_call",
    "missed_call_prose",
    "wrong_name",
    "wrong_or_missing_args",
    "type_error",
    "wrong_call_count_or_unmatched",
    "spurious_call",
    "missed_call_relevance",
    "call_decision",
    "errors",
)


def runs(arm: str) -> list[str]:
    """Run directory names for one arm."""
    return [f"{arm}_seed{s}" for s in SEEDS[arm]]


def pct_change(before: float, after: float) -> float | None:
    """Percent change from `before` to `after` (None when before is 0)."""
    return None if before == 0 else round(100 * (after - before) / before, 1)


def rel_error_reduction(base_acc: float, acc: float) -> float:
    """Share of the base model's error (100 - accuracy) removed, in %."""
    return round(100 * (acc - base_acc) / (100 - base_acc), 1)


def local_errors(rows: list[dict[str, Any]]) -> dict[str, int]:
    """Error counts on local val predictions."""
    c: Counter[str] = Counter(n=len(rows))
    for x in rows:
        c["format_fail"] += x["format"] < 1
        c["parse_fail"] += not x["parsed"]
        c["not_exact"] += x["binary"] < 1
        if not x["parsed"]:
            continue
        gold, pred = x["n_gold_calls"], x["n_pred_calls"]
        c["spurious_call"] += gold == 0 and pred > 0
        c["missed_call"] += gold > 0 and pred == 0
        c["wrong_call_count"] += gold > 0 and pred > 0 and gold != pred
    c["call_decision"] = c["spurious_call"] + c["missed_call"]
    return dict(c)


def api_errors(rows: list[dict[str, Any]]) -> dict[str, int]:
    """API-Bank error taxonomy counts (rules in diagnostics.apibank_error)."""
    c = Counter(apibank_error(r) for r in rows)
    out = {k: c.get(k, 0) for k in API_KEYS if k != "errors"}
    return {**out, "n": len(rows), "errors": len(rows) - c.get("correct", 0)}


def bfcl_group(error_type: str, raw: Any) -> str:
    """Map one BFCL `error_type` to a coarse group. A decoder failure on plain prose (no
    tool-call marker) is a missed call, otherwise a malformed call."""
    tail = error_type.split(":")[-1]
    if error_type == "ast_decoder:decoder_failed":
        prose = isinstance(raw, str) and not TOOL_MARK.search(raw)
        return "missed_call_prose" if prose else "malformed_call"
    if error_type.startswith("type_error"):
        return "type_error"
    if tail == "wrong_func_name":
        return "wrong_name"
    if error_type.startswith("value_error") or tail in (
        "missing_optional",
        "missing_required",
        "unexpected_param",
    ):
        return "wrong_or_missing_args"
    if tail in ("wrong_count", "cannot_find_match"):
        return "wrong_call_count_or_unmatched"
    if error_type.startswith("irrelevance_error"):
        return "spurious_call"
    if error_type.startswith("relevance_error"):
        return "missed_call_relevance"
    return "other"


def bfcl_errors(run_dir: Path) -> dict[str, int]:
    """BFCL error counts by group from the run's score files."""
    c: Counter[str] = Counter()
    for score in (run_dir / "bfcl").rglob("BFCL_v4_*_score.json"):
        for x in read_jsonl(score)[1:]:
            c[bfcl_group(x.get("error_type", ""), x.get("model_result_raw"))] += 1
    out = {k: c.get(k, 0) for k in BFCL_KEYS if k not in ("call_decision", "errors")}
    decision = out["spurious_call"] + out["missed_call_relevance"] + out["missed_call_prose"]
    return {**out, "other": c.get("other", 0), "call_decision": decision, "errors": sum(c.values())}


def change_rows(base: dict[str, int], seeds: list[dict[str, int]], keys: tuple) -> dict:
    """Per-key base count, per-seed counts, % change per seed, and direction agreement."""
    rows = {}
    for k in keys:
        b, vals = base.get(k, 0), [s.get(k, 0) for s in seeds]
        rows[k] = {
            "base": b,
            "seeds": vals,
            "pct_change": [pct_change(b, v) for v in vals],
            "all_seeds_lower": all(v < b for v in vals),
            "all_seeds_higher": all(v > b for v in vals),
        }
    return rows


def error_section(results: Path) -> dict[str, Any]:
    """Section 1: error types, base vs SFT seeds."""

    def per_run(run: str) -> dict[str, dict[str, int]]:
        d = results / run
        return {
            "local": local_errors(read_jsonl(d / "local_val_predictions.jsonl")),
            "apibank": api_errors(read_jsonl(d / "apibank_predictions.jsonl")),
            "bfcl": bfcl_errors(d),
        }

    base = per_run("base_seed0")
    sft = [per_run(r) for r in runs("sft")]
    keys = {"local": LOCAL_KEYS, "apibank": API_KEYS, "bfcl": BFCL_KEYS}
    return {
        "n_items": {"local": base["local"]["n"], "apibank": base["apibank"]["n"]},
        "sft_vs_base": {b: change_rows(base[b], [s[b] for s in sft], k) for b, k in keys.items()},
    }


def mean_pct(values: Any) -> float:
    """Mean of 0/1 values in %."""
    return round(100 * st.mean(values), 2)


def multi_call(run_dir: Path) -> dict[str, float]:
    """Section 2 for one run: accuracy on items needing 2+ calls."""
    rows = read_jsonl(run_dir / "local_val_predictions.jsonl")
    items = bfcl_items(run_dir)
    out = {
        "local_2plus_calls": mean_pct(x["binary"] for x in rows if x["n_gold_calls"] >= 2),
        "local_1_call": mean_pct(x["binary"] for x in rows if x["n_gold_calls"] == 1),
        "bfcl_parallel_pooled": mean_pct(v for c in PARALLEL for v in items[c].values()),
        "bfcl_multiple_pooled": mean_pct(v for c in MULTIPLE for v in items[c].values()),
    }
    return {**out, **{f"bfcl_{c}": mean_pct(items[c].values()) for c in PARALLEL + MULTIPLE}}


def multi_call_counts(run_dir: Path) -> dict[str, int]:
    """Item counts behind section 2."""
    rows = read_jsonl(run_dir / "local_val_predictions.jsonl")
    items = bfcl_items(run_dir)
    out = {"local_2plus_calls": sum(x["n_gold_calls"] >= 2 for x in rows)}
    out["bfcl_parallel_pooled"] = sum(len(items[c]) for c in PARALLEL)
    out["bfcl_multiple_pooled"] = sum(len(items[c]) for c in MULTIPLE)
    return {**out, **{f"bfcl_{c}": len(items[c]) for c in PARALLEL + MULTIPLE}}


def benchmarks(run_dir: Path) -> dict[str, float]:
    """Headline accuracies for one run (BFCL from per-item results)."""
    api = json.loads((run_dir / "apibank.json").read_text())["metrics"]
    local = json.loads((run_dir / "local_val.json").read_text())["metrics"]
    items = bfcl_items(run_dir)
    return {
        "apibank": api["overall_acc"],
        "apibank_lv3": api["levels"]["lv3"]["acc"],
        "bfcl_non_live_ast_items": mean_pct(v for c in NON_LIVE_AST for v in items[c].values()),
        "bfcl_parallel_pooled": mean_pct(v for c in PARALLEL for v in items[c].values()),
        "bfcl_pooled": mean_pct(v for d in items.values() for v in d.values()),
        "local_exact_match": round(100 * local["exact_match_rate"], 2),
    }


def reduction_section(bench: dict[str, dict[str, float]]) -> dict[str, Any]:
    """Section 3: relative error reduction vs base, per seed."""
    base = bench["base_seed0"]
    out: dict[str, Any] = {}
    for arm in ("sft", "sft_grpo"):
        out[arm] = {
            m: {
                "base_acc": b,
                "acc": [bench[r][m] for r in runs(arm)],
                "rel_error_reduction": [rel_error_reduction(b, bench[r][m]) for r in runs(arm)],
            }
            for m, b in base.items()
        }
    return out


def training(run_dir: Path) -> dict[str, Any]:
    """Sections 4 and 5 for one GRPO run, first and last 10% of steps."""
    logs = read_jsonl(run_dir / "metrics.jsonl")
    steps = [x for x in logs if "reward" in x]

    def ends(key: str) -> dict[str, float]:
        w = windows([x[key] for x in steps])
        return {
            "first_10pct": w[0],
            "last_10pct": w[-1],
            "whole_run": round(st.mean(x[key] for x in steps), 4),
        }

    summary = json.loads((run_dir / "train_summary.json").read_text())
    return {
        "steps": len(steps),
        "train_prompts": summary.get("train_prompts"),
        "wall_clock_h": round(summary["wall_clock_s"] / 3600, 3),
        "mean_step_s": round(st.mean(x["step_time"] for x in steps if "step_time" in x), 2),
        "tokens": max(x.get("num_tokens", 0) for x in logs),
        "reward": ends("reward"),
        "fully_correct": ends("diag/exact_match_rate"),
        "zero_std": ends("frac_reward_zero_std"),
        "steps_all_groups_zero_std": sum(x["frac_reward_zero_std"] >= 1 for x in steps),
    }


def vllm_throughput(log: Path) -> dict[str, float] | None:
    """Generation tokens/s from vLLM server log windows with running requests."""
    vals = [float(t) for t, n in THROUGHPUT.findall(log.read_text()) if int(n) > 0]
    if not vals:
        return None
    return {"peak": max(vals), "median": round(st.median(vals), 1), "windows": len(vals)}


def scoring_throughput(log: Path) -> dict[str, float] | None:
    """Final vLLM offline progress line of a prompt-scoring run."""
    found = SCORING_DONE.findall(log.read_text().replace("\r", "\n"))
    if not found:
        return None
    it, inp, outp = (float(v) for v in found[-1])
    return {"completions_per_s": it, "input_tokens_per_s": inp, "output_tokens_per_s": outp}


def efficiency(results: Path, train: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Section 6: counts, cost and throughput."""
    cost = list(csv.DictReader((results / "cost_log.csv").open()))
    dirs = [
        d
        for d in results.iterdir()
        if RUN_DIR.fullmatch(d.name) and not d.name.startswith("dev_tiny")
    ]
    evaluated = sorted(d.name for d in dirs if (d / "bfcl.json").exists())
    items = {}
    for name in evaluated:
        d = results / name
        local = json.loads((d / "local_val.json").read_text())["metrics"]["n"]
        api = json.loads((d / "apibank.json").read_text())["metrics"]["n"]
        items[name] = local + api + sum(len(v) for v in bfcl_items(d).values())
    scoring = {}
    for d in sorted(results.glob("prompt_scores_*")):
        s = json.loads((d / "summary.json").read_text())
        scoring[d.name] = {
            "completions": s["n_prompts"] * s["k"],
            "wall_clock_s": s["wall_clock_s"],
            "throughput": scoring_throughput(d / "score.log"),
        }
    steps = sum(t["steps"] for t in train.values())
    return {
        "gpu_hours": round(sum(float(x["gpu_hours"] or 0) for x in cost), 3),
        "usd": round(sum(float(x["usd"]) for x in cost), 2),
        "trained_runs": sorted(d.name for d in dirs if (d / "train_summary.json").exists()),
        "evaluated_runs": evaluated,
        "eval_items_per_run": items,
        "eval_items_total": sum(items.values()),
        "grpo_steps": steps,
        "grpo_rollouts": steps * ROLLOUTS_PER_STEP,
        "grpo_tokens": sum(t["tokens"] for t in train.values()),
        "prompt_scoring": scoring,
        "bfcl_vllm_generation_tokens_per_s": {
            n: vllm_throughput(results / n / "bfcl_server.log")
            for n in evaluated
            if (results / n / "bfcl_server.log").exists()
        },
    }


def run(results: Path) -> dict[str, Any]:
    """Compute every section and write results/analysis/summary_metrics.json."""
    all_runs = [r for arm in SEEDS for r in runs(arm)]
    bench = {r: benchmarks(results / r) for r in all_runs}
    grpo_runs = [r for a in ("grpo", "grpo_filtered", "sft_grpo") for r in runs(a)]
    train = {r: training(results / r) for r in [*grpo_runs, *TRAIN_RUNS]}
    arms = ("base", "sft", "sft_grpo", "grpo", "grpo_filtered")
    report = {
        "seeds": {a: list(s) for a, s in SEEDS.items()},
        "errors": error_section(results),
        "multi_call": {r: multi_call(results / r) for a in arms for r in runs(a)},
        "multi_call_n": multi_call_counts(results / "base_seed0"),
        "benchmarks": bench,
        "error_reduction": reduction_section(bench),
        "training": train,
        "efficiency": efficiency(results, train),
    }
    out = results / "analysis" / "summary_metrics.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1) + "\n")
    return report


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args(argv)
    run(args.results)
    print(f"wrote {args.results / 'analysis' / 'summary_metrics.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
