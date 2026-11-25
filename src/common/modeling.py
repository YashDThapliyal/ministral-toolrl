"""Model and tokenizer loading shared by evaluation and training.

Ministral 3 loads with `Mistral3ForConditionalGeneration` (vision-language class; only the
language model is ever trained) and the mistral-common tokenizer backend. The local proxy model
(configs/dev_tiny.yaml) loads with `AutoModelForCausalLM`.
"""

from __future__ import annotations

import logging
from typing import Any

log = logging.getLogger(__name__)

WEIGHT_IGNORE_PATTERNS: tuple[str, ...] = ("consolidated.safetensors",)

# vLLM's "auto" formats switch to Mistral's native checkpoint (consolidated.safetensors, 7.7GB
# extra) whenever the repo ships one; the HF format matches the weights we download and the
# parameter names TRL syncs into the colocated engine.
VLLM_HF_FORMAT: dict[str, str] = {"load_format": "hf", "config_format": "hf"}
# The "hf" format downloads every *.safetensors file (consolidated.safetensors included) and
# only drops the duplicate after the download; vLLM's own default ignore is kept.
VLLM_IGNORE_PATTERNS: list[str] = ["original/**/*", *WEIGHT_IGNORE_PATTERNS]


def vllm_load_kwargs(cfg: dict[str, Any]) -> dict[str, Any]:
    """vLLM engine keyword arguments that load the pinned HF-format checkpoint, text only.

    For Ministral (a vision-language class) images are disabled: otherwise vLLM profiles a
    dummy image through the HF processor at start-up, which fails for this checkpoint.
    """
    kw: dict[str, Any] = {
        **VLLM_HF_FORMAT,
        "ignore_patterns": list(VLLM_IGNORE_PATTERNS),
        **model_kwargs(cfg),
    }
    if cfg.get("model_class") == "Mistral3ForConditionalGeneration":
        kw["limit_mm_per_prompt"] = {"image": 0}
    return kw


def model_kwargs(cfg: dict[str, Any]) -> dict[str, Any]:
    """`from_pretrained` keyword arguments for the configured checkpoint."""
    kw: dict[str, Any] = {}
    if cfg.get("model_revision"):
        kw["revision"] = cfg["model_revision"]
    return kw


def load_tokenizer(cfg: dict[str, Any], finetuning: bool = False) -> Any:
    """Load the tokenizer. `finetuning=True` selects mistral-common's finetuning validation
    mode (needed to render conversations that end with an assistant turn)."""
    from transformers import AutoTokenizer

    kw = model_kwargs(cfg)
    if finetuning and is_mistral(cfg):
        kw["mode"] = "finetuning"
    tok = AutoTokenizer.from_pretrained(cfg["model_id"], **kw)
    if getattr(tok, "pad_token_id", None) is None and getattr(tok, "eos_token", None):
        tok.pad_token = tok.eos_token
    return tok


def is_mistral(cfg: dict[str, Any]) -> bool:
    """True for the Ministral checkpoints (Mistral3 vision-language class)."""
    return cfg.get("model_class") == "Mistral3ForConditionalGeneration"


def torch_dtype(cfg: dict[str, Any]) -> Any:
    """torch dtype object from the config's `torch_dtype` string."""
    import torch

    return getattr(torch, cfg.get("torch_dtype", "bfloat16"))


def load_model(cfg: dict[str, Any], adapter: str | None = None, device: str | None = None) -> Any:
    """Load the base model (and optionally a PEFT LoRA adapter) for inference."""
    import transformers

    cls = getattr(transformers, cfg.get("model_class", "AutoModelForCausalLM"))
    model = cls.from_pretrained(cfg["model_id"], dtype=torch_dtype(cfg), **model_kwargs(cfg))
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter)
    if device:
        model = model.to(device)
    model.eval()
    return model


def pick_device() -> str:
    """cuda, then mps, then cpu."""
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def prompt_ids(
    tokenizer: Any, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
) -> list[int]:
    """Token ids of the chat-template prompt (with the generation prompt appended)."""
    out = tokenizer.apply_chat_template(
        messages, tools=tools, tokenize=True, add_generation_prompt=True
    )
    if hasattr(out, "keys"):
        out = out["input_ids"]
    return list(out)


VLLM_LORA_RANKS: tuple[int, ...] = (8, 16, 32, 64, 128, 256, 320, 512)


def lora_rank_for(adapter: str | None, cfg: dict[str, Any]) -> int:
    """vLLM `max_lora_rank` for an adapter: its recorded rank (sft_grpo adapters are rank 64),
    rounded up to a value vLLM accepts; the config's rank when the file is unavailable."""
    import json
    from pathlib import Path

    rank = int(cfg.get("lora", {}).get("r", 32))
    config = Path(adapter) / "adapter_config.json" if adapter else None
    if config is not None and config.exists():
        rank = int(json.loads(config.read_text())["r"])
    return next((r for r in VLLM_LORA_RANKS if r >= rank), rank)
