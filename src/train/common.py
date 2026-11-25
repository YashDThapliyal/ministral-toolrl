"""Shared training utilities: run setup, LoRA targets, logging, seeding and artifact saving.

Run layout (`<run_name>` is `<arm>_seed<N>`):
  results/<run_name>/            committed: config.yaml, metrics.jsonl, tb/, train_summary.json
  results/<run_name>/adapter/    final LoRA adapter (gitignored; uploaded to the Hub in Phase 07)
  checkpoints/<run_name>/        trainer checkpoints every save_steps (gitignored)
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from src.common.config import REPO_ROOT, apply_overrides, key_status, load_config, settings

log = logging.getLogger(__name__)
RESULTS = REPO_ROOT / "results"
CHECKPOINTS = REPO_ROOT / "checkpoints"


@dataclass(frozen=True)
class Run:
    """Resolved run: config plus output locations."""

    cfg: dict[str, Any]
    name: str
    out_dir: Path
    ckpt_dir: Path

    @property
    def adapter_dir(self) -> Path:
        """Where the final adapter is saved."""
        return self.out_dir / "adapter"


def make_run(
    config_path: str | Path,
    seed: int | None = None,
    overrides: dict[str, Any] | None = None,
    run_name: str | None = None,
    results_root: Path = RESULTS,
    ckpt_root: Path = CHECKPOINTS,
) -> Run:
    """Load a config, apply the seed and overrides, and name the run `<arm>_seed<seed>`."""
    cfg = load_config(config_path)
    if seed is not None:
        cfg = apply_overrides(cfg, {"seed": seed})
    if overrides:
        cfg = apply_overrides(cfg, overrides)
    name = run_name or f"{cfg['arm']}_seed{cfg['seed']}"
    if "init_adapter" in cfg and isinstance(cfg["init_adapter"], str):
        path = Path(cfg["init_adapter"].format(seed=cfg["seed"]))
        path = path if path.is_absolute() else REPO_ROOT / path
        cfg = apply_overrides(cfg, {"init_adapter": str(path)})
    return Run(cfg=cfg, name=name, out_dir=results_root / name, ckpt_dir=ckpt_root / name)


# ---------------------------------------------------------------- LoRA


def lora_target_regex(cfg: dict[str, Any]) -> str:
    """Full-match regex for PEFT `target_modules`: the configured projections, excluding any
    module under the vision tower or multimodal projector."""
    lora = cfg["lora"]
    targets = "|".join(re.escape(t) for t in lora["target_modules"])
    excluded = "|".join(re.escape(e) for e in lora.get("exclude_modules", []))
    guard = f"(?!.*(?:{excluded}))" if excluded else ""
    return rf"^{guard}.*\.(?:{targets})$"


def select_lora_targets(module_names: list[str], cfg: dict[str, Any]) -> list[str]:
    """Module names the LoRA regex selects (used to check targeting before training)."""
    pattern = re.compile(lora_target_regex(cfg))
    return [n for n in module_names if pattern.fullmatch(n)]


def build_lora_config(cfg: dict[str, Any]) -> Any:
    """PEFT LoraConfig for the language model only."""
    from peft import LoraConfig

    lora = cfg["lora"]
    return LoraConfig(
        r=lora["r"],
        lora_alpha=lora["alpha"],
        lora_dropout=lora["dropout"],
        target_modules=lora_target_regex(cfg),
        bias="none",
        task_type="CAUSAL_LM",
    )


def check_lora_targets(model: Any, cfg: dict[str, Any]) -> list[str]:
    """Raise if the LoRA regex selects nothing or touches excluded modules; return targets."""
    names = [n for n, _ in model.named_modules()]
    targets = select_lora_targets(names, cfg)
    if not targets:
        raise ValueError("LoRA target regex matched no modules")
    banned = cfg["lora"].get("exclude_modules", [])
    if any(b in t for t in targets for b in banned):
        raise ValueError("LoRA would target an excluded module")
    return targets


# ---------------------------------------------------------------- logging


def report_to(cfg: dict[str, Any]) -> list[str]:
    """Trainer `report_to`: TensorBoard always; W&B when LOGGER=both and either a key is
    present or WANDB_MODE=offline. Missing key: warn and log locally only."""
    targets = ["tensorboard"]
    if settings().logger != "both":
        return targets
    offline = os.environ.get("WANDB_MODE", "").lower() in ("offline", "disabled")
    if key_status()["WANDB_API_KEY"] == "present" or offline:
        return [*targets, "wandb"]
    log.warning("WANDB_API_KEY missing: logging to local files only (TensorBoard, metrics.jsonl)")
    return targets


def configure_logging_env(run: Run) -> None:
    """TensorBoard dir under results/<run>/tb; W&B project from settings and runs grouped by
    arm so seeds overlay. Never touches the W&B key."""
    os.environ["TENSORBOARD_LOGGING_DIR"] = str(run.out_dir / "tb")
    os.environ.setdefault("WANDB_PROJECT", settings().wandb_project)
    os.environ["WANDB_RUN_GROUP"] = str(run.cfg["arm"])
    os.environ.setdefault("WANDB_DIR", str(REPO_ROOT))


def wandb_run_name(run: Run) -> str:
    """W&B display name `<arm>-s<seed>` (or the custom run name when one was given)."""
    default = f"{run.cfg['arm']}_seed{run.cfg['seed']}"
    return f"{run.cfg['arm']}-s{run.cfg['seed']}" if run.name == default else run.name


def latest_checkpoint(ckpt_dir: Path) -> Path | None:
    """Highest `checkpoint-N` that holds a trainer_state.json (complete), or None."""
    if not ckpt_dir.is_dir():
        return None
    done = [
        p
        for p in ckpt_dir.glob("checkpoint-*")
        if p.name.split("-")[-1].isdigit() and (p / "trainer_state.json").exists()
    ]
    return max(done, key=lambda p: int(p.name.split("-")[-1]), default=None)


def start_or_resume(run: Run, resume: bool) -> Path | None:
    """The checkpoint to resume from (logs kept), or None for a fresh start (logs reset)."""
    ckpt = latest_checkpoint(run.ckpt_dir) if resume else None
    if ckpt is None:
        reset_run_logs(run)
    else:
        log.info("resuming %s from %s", run.name, ckpt)
    return ckpt


def reset_run_logs(run: Run) -> None:
    """Start a fresh run's logs: remove metrics.jsonl and old TensorBoard event files, so
    curves from an earlier attempt never mix with the new one. (Resuming must not call this.)"""
    metrics = run.out_dir / "metrics.jsonl"
    if metrics.exists():
        metrics.unlink()
    tb = run.out_dir / "tb"
    if tb.exists():
        for event in tb.rglob("events.out.tfevents.*"):
            event.unlink()


def make_metrics_callback(path: Path) -> Any:
    """TrainerCallback that appends every log dict to metrics.jsonl (one JSON object per line)."""
    from transformers import TrainerCallback

    class MetricsJsonl(TrainerCallback):
        def on_train_begin(self, args: Any, state: Any, control: Any, **_: Any):
            # A fresh run starts a new file; a resumed run (global_step > 0) keeps appending.
            if state.is_world_process_zero and state.global_step == 0 and path.exists():
                path.unlink()

        def on_log(self, args: Any, state: Any, control: Any, logs: dict | None = None, **_: Any):
            if not logs or not state.is_world_process_zero:
                return
            path.parent.mkdir(parents=True, exist_ok=True)
            row = {"step": state.global_step, "time": time.time(), **logs}
            with path.open("a") as f:
                f.write(json.dumps(row, default=float) + "\n")

    return MetricsJsonl()


# ---------------------------------------------------------------- artifacts


def repo_relative(path: str | Path | None) -> str | None:
    """A path relative to the repo root when it lies inside it (for committed files)."""
    if path is None:
        return None
    p = Path(path)
    return (
        str(p.relative_to(REPO_ROOT)) if p.is_absolute() and p.is_relative_to(REPO_ROOT) else str(p)
    )


def write_config_snapshot(run: Run) -> None:
    """Save the resolved config next to the results (no secrets are ever in configs; local
    absolute paths are written relative to the repo)."""
    run.out_dir.mkdir(parents=True, exist_ok=True)
    cfg = dict(run.cfg)
    if cfg.get("init_adapter"):
        cfg["init_adapter"] = repo_relative(cfg["init_adapter"])
    (run.out_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))


def save_adapter(trainer: Any, tokenizer: Any, run: Run, summary: dict[str, Any]) -> Path:
    """Save the final adapter (and tokenizer files) plus train_summary.json."""
    run.adapter_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(run.adapter_dir))
    if hasattr(tokenizer, "save_pretrained"):
        try:
            tokenizer.save_pretrained(str(run.adapter_dir))
        except (NotImplementedError, OSError, ValueError) as exc:
            log.warning("tokenizer not saved with adapter: %s", exc)
    (run.out_dir / "train_summary.json").write_text(
        json.dumps(summary, indent=2, default=str) + "\n"
    )
    return run.adapter_dir


def seed_everything(seed: int) -> None:
    """Seed python, numpy and torch (transformers.set_seed)."""
    from transformers import set_seed

    set_seed(seed)
