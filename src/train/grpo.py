"""GRPO arms (grpo, sft_grpo, grpo_binary): TRL GRPOTrainer with the project reward.

Usage:
  uv run python -m src.train.grpo --config configs/grpo.yaml --seed 0 [--max-steps N] [--limit N]

Each prompt is rendered with its own tool schemas: `ToolGRPOTrainer` decodes the JSON-string
`prompt` and `tools` columns and tokenizes every prompt through the same chat-template path as
evaluation (`src.common.modeling.prompt_ids`). Rewards come from `src.reward.reward`
(`fine_grained` = format + correctness, or `binary`), computed from completion token ids.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from typing import Any

from src.common.config import REPO_ROOT, load_env
from src.common.modeling import load_tokenizer, prompt_ids, vllm_load_kwargs
from src.data.convert import read_jsonl
from src.reward.reward import completion_parser, make_reward_funcs
from src.train.common import (
    Run,
    build_lora_config,
    check_lora_targets,
    configure_logging_env,
    make_metrics_callback,
    make_run,
    repo_relative,
    report_to,
    save_adapter,
    seed_everything,
    start_or_resume,
    wandb_run_name,
    write_config_snapshot,
)
from src.train.data import grpo_rows
from src.train.models import combine_adapters, load_train_model

log = logging.getLogger(__name__)


def decode_inputs(inputs: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[list[dict]]]:
    """Turn JSON-string `prompt` columns into message lists; return (inputs, per-row tools)."""
    decoded = [
        {**x, "prompt": json.loads(x["prompt"]) if isinstance(x["prompt"], str) else x["prompt"]}
        for x in inputs
    ]
    tools = [json.loads(x["tools"]) if isinstance(x["tools"], str) else x["tools"] for x in inputs]
    return decoded, tools


def _trl_vllm_module() -> Any:
    """TRL's module that constructs the colocated vLLM engine."""
    import trl.generation.vllm_generation as module

    return module


def patch_trl_vllm(cfg: dict[str, Any]) -> None:
    """Make TRL's colocated vLLM engine load the pinned HF-format checkpoint.

    TRL builds `LLM(model=model.name_or_path, ...)` without a revision or load format, so vLLM
    would read `main` and switch to Mistral's consolidated.safetensors. Idempotent.
    """
    module = _trl_vllm_module()
    original = getattr(module.LLM, "_toolrl_original", module.LLM)
    extra = vllm_load_kwargs(cfg)

    def llm(*args: Any, **kwargs: Any) -> Any:
        return original(*args, **{**kwargs, **extra})

    llm._toolrl_original = original  # type: ignore[attr-defined]
    module.LLM = llm


def make_trainer_class() -> type:
    """GRPOTrainer subclass that renders each prompt with its own tool schemas."""
    from trl import GRPOTrainer

    class ToolGRPOTrainer(GRPOTrainer):
        _batch_tools: list[list[dict]] | None = None

        def _generate_and_score_completions(self, inputs: list[dict[str, Any]]) -> Any:
            decoded, self._batch_tools = decode_inputs(inputs)
            try:
                return super()._generate_and_score_completions(decoded)
            finally:
                self._batch_tools = None

        def _tokenize_prompts(self, prompts: list) -> tuple[list[list[int]], None, dict]:
            tools = self._batch_tools
            if tools is None or len(tools) != len(prompts):
                raise RuntimeError("per-prompt tools are missing for this batch")
            ids = [
                prompt_ids(self.processing_class, p, t) for p, t in zip(prompts, tools, strict=True)
            ]
            return ids, None, {}

    return ToolGRPOTrainer


def build_grpo_config(run: Run) -> Any:
    """TRL GRPOConfig from the `grpo` block of the config."""
    from trl import GRPOConfig

    g, cfg = run.cfg["grpo"], run.cfg
    kwargs: dict[str, Any] = {
        "output_dir": str(run.ckpt_dir),
        "num_train_epochs": g.get("epochs", 1),
        "max_steps": g.get("max_steps", -1),
        "learning_rate": g["learning_rate"],
        "per_device_train_batch_size": g["per_device_train_batch_size"],
        "gradient_accumulation_steps": g["gradient_accumulation_steps"],
        "num_generations": g["num_generations"],
        "max_completion_length": g["max_completion_length"],
        "temperature": g.get("temperature", 1.0),
        "beta": g.get("beta", 0.0),
        "loss_type": g.get("loss_type", "dapo"),
        "scale_rewards": g.get("scale_rewards", "group"),
        "lr_scheduler_type": g.get("lr_scheduler_type", "constant"),
        "warmup_steps": float(g.get("warmup_ratio", 0.0)),
        "use_vllm": bool(g.get("use_vllm", False)),
        "save_steps": g["save_steps"],
        "logging_steps": g.get("logging_steps", 1),
        "report_to": report_to(cfg),
        "run_name": wandb_run_name(run),
        "seed": cfg["seed"],
        "bf16": bool(cfg.get("bf16")),
        "gradient_checkpointing": bool(cfg.get("gradient_checkpointing")),
        "remove_unused_columns": False,
        # TRL's completions table crashes W&B when prompt message lists differ in shape across
        # rows (some carry tool_calls); diag/* metrics and eval predictions cover inspection.
        "log_completions": False,
        "use_cpu": bool(cfg.get("use_cpu")),
    }
    if kwargs["use_vllm"]:
        kwargs["vllm_mode"] = g.get("vllm_mode", "colocate")
        kwargs["vllm_gpu_memory_utilization"] = g.get("vllm_gpu_memory_utilization", 0.35)
        # Without this vLLM sizes its KV cache for the model's 262144-token context.
        kwargs["vllm_max_model_length"] = g["vllm_max_model_length"]
    return GRPOConfig(**kwargs)


def train(run: Run, limit: int | None = None, resume: bool = False) -> dict[str, Any]:
    """Run GRPO and save the adapter; returns the train summary."""
    from datasets import Dataset

    seed_everything(run.cfg["seed"])
    configure_logging_env(run)
    ckpt = start_or_resume(run, resume)
    write_config_snapshot(run)
    tok = load_tokenizer(run.cfg)
    records = read_jsonl(REPO_ROOT / run.cfg["train_data"])
    records = records[:limit] if limit else records
    model = load_train_model(run.cfg)
    targets = check_lora_targets(model, run.cfg)
    if run.cfg["grpo"].get("use_vllm"):
        patch_trl_vllm(run.cfg)
    reward_funcs = make_reward_funcs(
        run.cfg.get("reward", "fine_grained"), completion_parser(tok, run.cfg)
    )
    trainer = make_trainer_class()(
        model=model,
        reward_funcs=reward_funcs,
        args=build_grpo_config(run),
        train_dataset=Dataset.from_list(grpo_rows(records)),
        processing_class=tok,
        peft_config=build_lora_config(run.cfg),
        callbacks=[make_metrics_callback(run.out_dir / "metrics.jsonl")],
    )
    start = time.time()
    result = trainer.train(resume_from_checkpoint=str(ckpt) if ckpt else None)
    summary = {
        "arm": run.cfg["arm"],
        "seed": run.cfg["seed"],
        "reward": run.cfg.get("reward", "fine_grained"),
        "train_prompts": len(records),
        "lora_targets": len(targets),
        "init_adapter": repo_relative(run.cfg.get("init_adapter")),
        "global_steps": result.global_step,
        "wall_clock_s": time.time() - start,
    }
    save_adapter(trainer, tok, run, summary)
    if run.cfg.get("init_adapter"):
        finalize_stacked_adapter(run, summary)
    return summary


def finalize_stacked_adapter(run: Run, summary: dict[str, Any]) -> None:
    """For sft_grpo: keep the GRPO-only LoRA as adapter_grpo_only/ and replace adapter/ with
    the exact SFT+GRPO combination, so adapter/ works on the plain base model."""
    grpo_only = run.out_dir / "adapter_grpo_only"
    if grpo_only.exists():  # left by an earlier attempt with this run name: keep it, aside
        grpo_only.rename(grpo_only.with_name(f"adapter_grpo_only.old-{int(time.time())}"))
    run.adapter_dir.rename(grpo_only)
    combine_adapters(run.cfg, run.cfg["init_adapter"], grpo_only, run.adapter_dir)
    summary["adapter"] = "SFT adapter + GRPO adapter concatenated (rank r_sft + r_grpo)"
    (run.out_dir / "train_summary.json").write_text(
        json.dumps(summary, indent=2, default=str) + "\n"
    )


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(REPO_ROOT / "configs" / "grpo.yaml"))
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--limit", type=int, default=None, help="use only the first N prompts")
    parser.add_argument("--run-name", default=None)
    parser.add_argument(
        "--resume", action="store_true", help="continue from the latest checkpoint, if any"
    )
    parser.add_argument("--init-adapter", default=None, help="override init_adapter (sft_grpo)")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    load_env()
    overrides: dict[str, Any] = {}
    if args.max_steps:
        overrides["grpo"] = {"max_steps": args.max_steps}
    if args.init_adapter:
        overrides["init_adapter"] = args.init_adapter
    run = make_run(args.config, args.seed, overrides or None, args.run_name)
    summary = train(run, args.limit, args.resume)
    print(f"grpo done: {run.name} steps={summary['global_steps']} adapter={run.adapter_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
