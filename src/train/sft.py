"""SFT arm: TRL SFTTrainer on the final answers only (no reasoning), loss on completion tokens.

Usage:
  uv run python -m src.train.sft --config configs/sft.yaml --seed 0 [--max-steps N] [--limit N]
Outputs: results/<arm>_seed<N>/ (adapter/, metrics.jsonl, tb/, config.yaml, train_summary.json)
and checkpoints/<arm>_seed<N>/.
"""

from __future__ import annotations

import argparse
import logging
import time
from typing import Any

from src.common.config import REPO_ROOT, load_env
from src.common.modeling import load_tokenizer
from src.data.convert import read_jsonl
from src.train.common import (
    Run,
    build_lora_config,
    check_lora_targets,
    configure_logging_env,
    make_metrics_callback,
    make_run,
    report_to,
    save_adapter,
    seed_everything,
    start_or_resume,
    wandb_run_name,
    write_config_snapshot,
)
from src.train.data import sft_rows
from src.train.models import load_train_model

log = logging.getLogger(__name__)


def build_sft_config(run: Run) -> Any:
    """TRL SFTConfig from the `sft` block of the config."""
    from trl import SFTConfig

    s, cfg = run.cfg["sft"], run.cfg
    return SFTConfig(
        output_dir=str(run.ckpt_dir),
        num_train_epochs=s["epochs"],
        max_steps=s.get("max_steps", -1),
        learning_rate=s["learning_rate"],
        per_device_train_batch_size=s["per_device_train_batch_size"],
        gradient_accumulation_steps=s["gradient_accumulation_steps"],
        lr_scheduler_type=s.get("lr_scheduler_type", "cosine"),
        warmup_steps=float(s.get("warmup_ratio", 0.0)),
        max_length=s["max_length"],
        completion_only_loss=True,
        save_steps=s["save_steps"],
        logging_steps=s.get("logging_steps", 1),
        report_to=report_to(cfg),
        run_name=wandb_run_name(run),
        seed=cfg["seed"],
        bf16=bool(cfg.get("bf16")),
        gradient_checkpointing=bool(cfg.get("gradient_checkpointing")),
        use_cpu=bool(cfg.get("use_cpu")),
    )


def train(run: Run, limit: int | None = None, resume: bool = False) -> dict[str, Any]:
    """Run SFT and save the adapter; returns the train summary."""
    from datasets import Dataset
    from trl import SFTTrainer

    seed_everything(run.cfg["seed"])
    configure_logging_env(run)
    ckpt = start_or_resume(run, resume)
    write_config_snapshot(run)
    tok = load_tokenizer(run.cfg)
    tok_full = load_tokenizer(run.cfg, finetuning=True)
    views = read_jsonl(REPO_ROOT / run.cfg["sft_data"])
    views = views[:limit] if limit else views
    rows, skipped = sft_rows(views, tok, tok_full, run.cfg["sft"]["max_length"])
    model = load_train_model(run.cfg)
    targets = check_lora_targets(model, run.cfg)
    trainer = SFTTrainer(
        model=model,
        args=build_sft_config(run),
        train_dataset=Dataset.from_list(rows),
        processing_class=tok,
        peft_config=build_lora_config(run.cfg),
        callbacks=[make_metrics_callback(run.out_dir / "metrics.jsonl")],
    )
    start = time.time()
    result = trainer.train(resume_from_checkpoint=str(ckpt) if ckpt else None)
    summary = {
        "arm": run.cfg["arm"],
        "seed": run.cfg["seed"],
        "train_rows": len(rows),
        "skipped_rows": skipped,
        "lora_targets": len(targets),
        "global_steps": result.global_step,
        "train_loss": result.training_loss,
        "wall_clock_s": time.time() - start,
    }
    save_adapter(trainer, tok, run, summary)
    return summary


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(REPO_ROOT / "configs" / "sft.yaml"))
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--limit", type=int, default=None, help="use only the first N examples")
    parser.add_argument("--run-name", default=None)
    parser.add_argument(
        "--resume", action="store_true", help="continue from the latest checkpoint, if any"
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    load_env()
    overrides = {"sft": {"max_steps": args.max_steps}} if args.max_steps else None
    run = make_run(args.config, args.seed, overrides, args.run_name)
    summary = train(run, args.limit, args.resume)
    print(f"sft done: {run.name} steps={summary['global_steps']} adapter={run.adapter_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
