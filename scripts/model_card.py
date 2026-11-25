"""Write a model card (results/<run>/MODEL_CARD.md) for one trained run from its result files.

Usage (repo root): uv run python scripts/model_card.py <run_name>
`upload_hf.py` uploads the card as the repo's README.md. Every number comes from the run's
local_val.json, apibank.json, bfcl.json and train_summary.json; missing files leave TBD.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.report.aggregate import ARM_LABELS, RUN_RE, run_metrics  # noqa: E402

CARD = "MODEL_CARD.md"
BASE_MODEL = "mistralai/Ministral-3-3B-Instruct-2512-BF16"


def fmt(metrics: dict[str, float], key: str) -> str:
    """A percent cell or TBD."""
    return f"{metrics[key]:.2f}" if key in metrics else "TBD"


def card(run_dir: Path) -> str:
    """Model card markdown for one run directory."""
    m = RUN_RE.match(run_dir.name)
    if not m:
        raise ValueError(f"not a run directory name: {run_dir.name}")
    arm, seed = m["arm"], m["seed"]
    metrics = run_metrics(run_dir)
    summary: dict[str, Any] = {}
    if (run_dir / "train_summary.json").exists():
        summary = json.loads((run_dir / "train_summary.json").read_text())
    rows = [
        ("Local val exact match (363 items)", "local_exact_match"),
        ("API-Bank, strict (597 items)", "apibank_overall"),
        ("API-Bank, normalized values", "apibank_normalized"),
        ("BFCL v4 single-turn, pooled (3,641 items)", "bfcl_pooled"),
        ("BFCL Non-Live AST", "bfcl_non_live_ast"),
        ("BFCL Live", "bfcl_live"),
    ]
    table = "\n".join(f"| {name} | {fmt(metrics, key)} |" for name, key in rows)
    init = summary.get("init_adapter")
    lines = [
        "---",
        f"base_model: {BASE_MODEL}",
        "library_name: peft",
        "license: apache-2.0",
        "tags: [lora, tool-calling, function-calling, grpo, trl]",
        "---",
        "",
        f"# Ministral 3 3B tool calling: {ARM_LABELS.get(arm, arm)}, seed {seed}",
        "",
        f"LoRA adapter for `{BASE_MODEL}` (revision `ef287ce`) trained for tool calling on",
        "ToolRL's training mix (ToolACE, xLAM, Hammer; 3,276 rows). Part of a comparison of SFT",
        "and GRPO; see the project README and REPORT for all arms.",
        "",
        "## Training",
        "",
        f"- Arm: `{arm}`, seed {seed}.",
        f"- Steps: {summary.get('global_steps', 'TBD')}; training prompts or rows: "
        f"{summary.get('train_prompts', summary.get('train_rows', 'TBD'))}.",
        "- LoRA rank 32, alpha 64, dropout 0.05, attention and MLP projections, BF16.",
    ]
    if summary.get("reward"):
        lines.append(f"- Reward: `{summary['reward']}` (format plus correctness, ToolRL-style).")
    if init:
        lines.append(f"- Initialized from `{init}`; the uploaded adapter stacks both LoRAs.")
    lines += [
        "",
        "## Results (this single training run, greedy decoding, accuracy in %)",
        "",
        "| Benchmark | Score |",
        "|---|---|",
        table,
        "",
        "These numbers come from one training seed. Eval files are under `results/` in this repo.",
        "",
        "## Use",
        "",
        "```python",
        "from peft import PeftModel",
        "from transformers import Mistral3ForConditionalGeneration",
        "",
        "base = Mistral3ForConditionalGeneration.from_pretrained(",
        f'    "{BASE_MODEL}", revision="ef287ce", dtype="bfloat16"',
        ")",
        'model = PeftModel.from_pretrained(base, "<this repo>")',
        "```",
        "",
        "Tool calls use Mistral's native format: `[TOOL_CALLS]name[ARGS]{...}`.",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_name")
    args = parser.parse_args(argv)
    run_dir = ROOT / "results" / args.run_name
    (run_dir / CARD).write_text(card(run_dir))
    print(f"wrote {run_dir / CARD}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
