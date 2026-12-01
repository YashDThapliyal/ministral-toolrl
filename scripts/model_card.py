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
BASE_REVISION = "ef287ce"
DISPLAY_NAMES = {BASE_MODEL: "Ministral 3 3B"}


def base_model(run_dir: Path) -> tuple[str, str, str, str]:
    """(model id, short revision, license, model class) from the run's config snapshot."""
    cfg_path = run_dir / "config.yaml"
    if not cfg_path.exists():
        return BASE_MODEL, BASE_REVISION, "apache-2.0", "Mistral3ForConditionalGeneration"
    import yaml

    cfg = yaml.safe_load(cfg_path.read_text())
    return (
        cfg["model_id"],
        str(cfg.get("model_revision") or "main")[:7],
        cfg.get("model_license", "apache-2.0"),
        cfg.get("model_class", "AutoModelForCausalLM"),
    )


def fmt(metrics: dict[str, float], key: str) -> str:
    """A percent cell or TBD."""
    return f"{metrics[key]:.2f}" if key in metrics else "TBD"


HUB_LICENSES = {"apache-2.0", "mit", "llama3.2", "cc-by-4.0", "cc-by-nc-4.0"}


def license_lines(license_: str, model: str) -> list[str]:
    """Model-card license metadata. The Hub accepts its own identifiers; any other license
    (Qwen's `qwen-research`) is `other` with a name and a link to the base model's LICENSE."""
    if license_ in HUB_LICENSES:
        return [f"license: {license_}"]
    return [
        "license: other",
        f"license_name: {license_}",
        f"license_link: https://huggingface.co/{model}/blob/main/LICENSE",
    ]


LICENSES_DIR = ROOT / "licenses"
REPO_URL = "https://github.com/YashDThapliyal/ministral-toolrl"
POST_URL = "https://yashdthapliyal.com/blog/ministral-toolrl.html"
CURVES_URL = (
    "https://forge.coreweave.com/wandb/yashdt4321-university-of-california-berkeley/ministral-toolrl/reports/ministral-toolrl-SFT-vs-GRPO-for-tool-calling--VmlldzoxODM5MzkxNw"
    "?accessToken=pcw8jn2j1f4c2nd5ffa76tvnj0po14gkdcg1vvmyq0p23yjtag0rncgs3848l7me"
)


def license_section(license_: str) -> list[str]:
    """Card text a base-model license requires. Qwen's research license asks for "Built with
    Qwen", its notice line and the non-commercial terms; Apache-2.0 needs nothing extra."""
    notice = LICENSES_DIR / license_ / "NOTICE"
    if license_ != "qwen-research" or not notice.exists():
        return []
    return [
        "## License",
        "",
        "**Built with Qwen.** " + notice.read_text().splitlines()[0],
        "",
        "Use is limited to non-commercial research and evaluation, as the agreement requires.",
        "This repo carries a copy of the agreement (`LICENSE`) and the attribution notice",
        "(`NOTICE`).",
        "",
    ]


def card(run_dir: Path) -> str:
    """Model card markdown for one run directory."""
    m = RUN_RE.match(run_dir.name)
    if not m:
        raise ValueError(f"not a run directory name: {run_dir.name}")
    arm, seed = m["arm"], m["seed"]
    model, rev, license_, cls = base_model(run_dir)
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
    name = DISPLAY_NAMES.get(model, model.split("/")[-1])
    lines = [
        "---",
        f"base_model: {model}",
        "library_name: peft",
        *license_lines(license_, model),
        "tags: [lora, tool-calling, function-calling, grpo, trl]",
        "---",
        "",
        f"# {name} tool calling: {ARM_LABELS.get(arm, arm)}, seed {seed}",
        "",
        f"LoRA adapter for `{model}` (revision `{rev}`) trained for tool calling on",
        "ToolRL's training mix (ToolACE, xLAM, Hammer; 3,276 rows). Part of a comparison of SFT",
        "and GRPO.",
        "",
        f"- Code, results and report: [{REPO_URL.removeprefix('https://')}]({REPO_URL})",
        f"- Write-up: [blog post]({POST_URL})",
        f"- Training curves for every arm: [W&B report]({CURVES_URL})",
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
        f"from transformers import {cls}",
        "",
        f"base = {cls}.from_pretrained(",
        f'    "{model}", revision="{rev}", dtype="bfloat16"',
        ")",
        'model = PeftModel.from_pretrained(base, "<this repo>")',
        "```",
        "",
        "Tool calls use the model's native format"
        + (
            ": `[TOOL_CALLS]name[ARGS]{...}`."
            if "Mistral" in cls
            else ": `<tool_call>{...}</tool_call>`."
        ),
        "",
        *license_section(license_),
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
