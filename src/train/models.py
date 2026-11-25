"""Model loading for training (base weights, optional merged SFT adapter)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from src.common.modeling import model_kwargs, torch_dtype

log = logging.getLogger(__name__)


def load_train_model(cfg: dict[str, Any]) -> Any:
    """Load the base model for LoRA training.

    For `sft_grpo`, `init_adapter` (the SFT adapter of the same seed) is merged into the base
    weights first, so GRPO trains a fresh LoRA on top of the SFT model.
    """
    import transformers

    cls = getattr(transformers, cfg.get("model_class", "AutoModelForCausalLM"))
    model = cls.from_pretrained(cfg["model_id"], dtype=torch_dtype(cfg), **model_kwargs(cfg))
    if cfg.get("init_adapter"):
        from peft import PeftModel

        log.info("merging init adapter %s", cfg["init_adapter"])
        model = PeftModel.from_pretrained(model, cfg["init_adapter"]).merge_and_unload()
    if cfg.get("gradient_checkpointing"):
        model.config.use_cache = False
    return model


def combine_adapters(
    cfg: dict[str, Any], first: str | Path, second: str | Path, out_dir: str | Path
) -> Path:
    """Save one standalone adapter equal to `first` then `second` applied to the base model.

    For `sft_grpo`, GRPO trains a LoRA on (base + merged SFT adapter). Concatenating the two
    LoRAs (PEFT `combination_type="cat"`, rank r1 + r2) gives exactly base + SFT delta + GRPO
    delta, so evaluation and the Hub upload need only this adapter on the plain base model.
    Runs on CPU so it never competes with a GPU process.
    """
    import shutil
    import tempfile

    import transformers
    from peft import PeftModel

    cls = getattr(transformers, cfg.get("model_class", "AutoModelForCausalLM"))
    base = cls.from_pretrained(cfg["model_id"], dtype=torch_dtype(cfg), **model_kwargs(cfg))
    model = PeftModel.from_pretrained(base, str(first), adapter_name="first")
    model.load_adapter(str(second), adapter_name="second")
    model.add_weighted_adapter(["first", "second"], [1.0, 1.0], "combined", combination_type="cat")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        model.save_pretrained(tmp, selected_adapters=["combined"])
        for f in (Path(tmp) / "combined").iterdir():
            shutil.move(str(f), str(out / f.name))
    return out
