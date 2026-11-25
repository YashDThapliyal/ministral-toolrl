"""Aggregate every real run under results/ into the main table (arms by benchmark).

Reads results/<arm>_seed<N>/{local_val,apibank,bfcl}.json for every arm and seed found (proxy
runs `dev_tiny*` are skipped), and reports per arm: the number of seeds, the mean, and the
sample standard deviation across seeds when there are at least two. Cells from one seed are
marked as single-seed; missing cells are TBD. ToolRL's published 3B rows are added from
results/reference/toolrl_published.json with their citation.

Usage:
  uv run python -m src.report.aggregate [--results results]
Writes results/summary/table.json and results/summary/table.md.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

ARM_ORDER = ("base", "sft", "grpo", "sft_grpo", "grpo_filtered", "grpo_binary")
ARM_LABELS = {
    "base": "Base (no training)",
    "sft": "SFT",
    "grpo": "GRPO (cold start)",
    "sft_grpo": "SFT then GRPO",
    "grpo_filtered": "GRPO cold start, filtered prompts",
    "grpo_binary": "GRPO cold start, binary reward",
}
RUN_RE = re.compile(r"^(?P<arm>[a-z_]+)_seed(?P<seed>0|[1-9]\d*)$")


def pct(text: str) -> float:
    """'89.27%' -> 89.27."""
    return float(text.rstrip("%"))


def run_metrics(run_dir: Path) -> dict[str, float]:
    """Headline metrics of one run (percent); a missing result file leaves its keys out."""
    out: dict[str, float] = {}
    local = run_dir / "local_val.json"
    if local.exists():
        m = json.loads(local.read_text())["metrics"]
        out["local_exact_match"] = 100 * m["exact_match_rate"]
        out["local_format"] = 100 * m["format_rate"]
    api = run_dir / "apibank.json"
    if api.exists():
        m = json.loads(api.read_text())["metrics"]
        out["apibank_overall"] = m["overall_acc"]
        out["apibank_normalized"] = m["normalized_overall_acc"]
        for lv in ("lv1", "lv2", "lv3"):
            out[f"apibank_{lv}"] = m["levels"][lv]["acc"]
    bfcl = run_dir / "bfcl.json"
    if bfcl.exists():
        b = json.loads(bfcl.read_text())
        out["bfcl_pooled"] = 100 * b["overall"]["pooled_accuracy"]
        out["bfcl_non_live_ast"] = pct(b["bfcl_tables"]["non_live"]["AST Summary"])
        out["bfcl_live"] = pct(b["bfcl_tables"]["live"]["Live Overall Acc"])
        out["bfcl_relevance"] = pct(b["bfcl_tables"]["live"]["Relevance Detection"])
        irr = [b["scores"][c] for c in ("irrelevance", "live_irrelevance")]
        out["bfcl_irrelevance"] = (
            100 * sum(c["correct_count"] for c in irr) / sum(c["total_count"] for c in irr)
        )
    return out


def collect(results: Path) -> dict[str, dict[int, dict[str, float]]]:
    """{arm: {seed: metrics}} for every real run directory."""
    runs: dict[str, dict[int, dict[str, float]]] = defaultdict(dict)
    for d in sorted(results.iterdir()):
        m = RUN_RE.match(d.name)
        if not d.is_dir() or not m or d.name.startswith("dev_tiny"):
            continue
        metrics = run_metrics(d)
        if metrics:
            runs[m["arm"]][int(m["seed"])] = metrics
    return dict(runs)


def aggregate(runs: dict[str, dict[int, dict[str, float]]]) -> dict[str, dict[str, Any]]:
    """Per arm and metric: seeds used, mean, and sample std (None below two seeds)."""
    table: dict[str, dict[str, Any]] = {}
    for arm, seeds in runs.items():
        keys = sorted({k for m in seeds.values() for k in m})
        cells = {}
        for k in keys:
            used = sorted(s for s, m in seeds.items() if k in m)
            vals = [seeds[s][k] for s in used]
            cells[k] = {
                "seeds": used,
                "n": len(vals),
                "mean": round(statistics.fmean(vals), 2),
                "std": round(statistics.stdev(vals), 2) if len(vals) > 1 else None,
                "values": [round(v, 2) for v in vals],
            }
        table[arm] = cells
    return table


def cell(table: dict[str, Any], arm: str, key: str) -> str:
    """Markdown cell: mean, then +/- std and seed count; single-seed cells are marked."""
    c = table.get(arm, {}).get(key)
    if c is None:
        return "TBD"
    if c["n"] == 1:
        return f"{c['mean']:.2f} (1 seed)"
    return f"{c['mean']:.2f} ± {c['std']:.2f} ({c['n']} seeds)"


MAIN_COLS = (
    ("local_exact_match", "Local val exact match"),
    ("apibank_overall", "API-Bank overall"),
    ("apibank_normalized", "API-Bank normalized"),
    ("bfcl_pooled", "BFCL single-turn (pooled)"),
)
BFCL_COLS = (
    ("bfcl_non_live_ast", "Non-Live AST"),
    ("bfcl_live", "Live"),
    ("bfcl_relevance", "Relevance"),
    ("bfcl_irrelevance", "Irrelevance (pooled, 1,124 items)"),
)
API_COLS = (
    ("apibank_overall", "Overall"),
    ("apibank_lv1", "Level 1"),
    ("apibank_lv2", "Level 2"),
    ("apibank_lv3", "Level 3"),
)


def markdown(table: dict[str, Any], reference: dict[str, Any] | None) -> str:
    """The main table, the BFCL and API-Bank breakdowns, and ToolRL's published rows."""
    arms = [a for a in ARM_ORDER if a in table]

    def block(title: str, cols: tuple[tuple[str, str], ...]) -> list[str]:
        head = ["| Arm | " + " | ".join(n for _, n in cols) + " |", "|---" * (len(cols) + 1) + "|"]
        rows = [f"| {ARM_LABELS[a]} | " + " | ".join(cell(table, a, k) for k, _ in cols) + " |"
                for a in arms]  # fmt: skip
        return [f"### {title}", "", *head, *rows, ""]

    lines = [
        "## Ministral 3 3B Instruct (this project)",
        "",
        "Mean across training seeds; ± is the sample standard deviation across seeds. Cells",
        "marked (1 seed) come from a single training run. Accuracy in percent. Base has no",
        "training, so its single evaluation is deterministic (greedy decoding).",
        "",
        *block("Main table", MAIN_COLS),
        *block("BFCL v4 single-turn summaries (BFCL's Non-Live AST, Live, Relevance)", BFCL_COLS),
        *block("API-Bank (ToolRL data and strict scoring)", API_COLS),
    ]
    if reference:
        bcols, acols = reference["columns"]["bfcl"], reference["columns"]["apibank"]
        lines += ["## Published reference rows (ToolRL, 3B models)", "", reference["source"], ""]
        lines += [f"- {n}" for n in reference["notes"]] + [""]
        pick = ("Non-Live AST Acc", "Live Acc", "Relevance Detection", "Irrelevance Detection")
        head = (
            "| Model | Variant | API-Bank Overall | L1 | L2 | L3 | BFCL V3 "
            + " | ".join(pick)
            + " |"
        )
        lines += [head, "|---" * (6 + len(pick)) + "|"]
        for model, variants in reference["rows"].items():
            for variant, r in variants.items():
                b = dict(zip(bcols, r["bfcl"], strict=True))
                a = dict(zip(acols, r["apibank"], strict=True))
                vals = [a["Overall Acc"], a["Level 1"], a["Level 2"], a["Level 3"]] + [
                    b[p] for p in pick
                ]
                lines.append(
                    f"| {model} | {variant} | " + " | ".join(f"{v:.2f}" for v in vals) + " |"
                )
        lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args(argv)
    table = aggregate(collect(args.results))
    ref_path = args.results / "reference" / "toolrl_published.json"
    reference = json.loads(ref_path.read_text()) if ref_path.exists() else None
    out = args.results / "summary"
    out.mkdir(parents=True, exist_ok=True)
    (out / "table.json").write_text(json.dumps(table, indent=2) + "\n")
    (out / "table.md").write_text(markdown(table, reference) + "\n")
    seeds = {a: max(c["n"] for c in cells.values()) for a, cells in table.items()}
    print(f"wrote {out / 'table.md'} (seeds per arm: {seeds})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
