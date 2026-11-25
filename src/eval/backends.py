"""Greedy generation backends: Transformers (Mac, tiny model) and vLLM (GPU).

Both take prompts as token ids built by `src.common.modeling.prompt_ids`, so evaluation sees
exactly the prompts used in training, and both return completion token ids.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Protocol

log = logging.getLogger(__name__)
MAX_NEW_TOKENS = 512


@dataclass(frozen=True)
class Generation:
    """Completion token ids; `finished` is True when generation ended with EOS."""

    ids: tuple[int, ...]
    finished: bool


class Backend(Protocol):
    """Anything that turns prompt ids into greedy completions."""

    def generate(self, prompts: list[list[int]], max_new_tokens: int) -> list[Generation]: ...


def trim_at_eos(ids: list[int], eos_id: int | None) -> Generation:
    """Cut a raw continuation after the first EOS (kept); mark whether EOS was reached."""
    if eos_id is not None and eos_id in ids:
        end = ids.index(eos_id) + 1
        return Generation(ids=tuple(ids[:end]), finished=True)
    return Generation(ids=tuple(ids), finished=False)


class TransformersBackend:
    """Greedy decoding with `model.generate`, one prompt at a time (small local runs)."""

    def __init__(self, model: Any, eos_id: int | None, pad_id: int | None) -> None:
        self.model = model
        self.eos_id = eos_id
        self.pad_id = pad_id if pad_id is not None else eos_id

    def generate(self, prompts: list[list[int]], max_new_tokens: int) -> list[Generation]:
        import torch

        device = next(self.model.parameters()).device
        outs: list[Generation] = []
        for ids in prompts:
            input_ids = torch.tensor([ids], device=device)
            with torch.no_grad():
                seq = self.model.generate(
                    input_ids=input_ids,
                    attention_mask=torch.ones_like(input_ids),
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    eos_token_id=self.eos_id,
                    pad_token_id=self.pad_id,
                )
            outs.append(trim_at_eos(seq[0, len(ids) :].tolist(), self.eos_id))
        return outs


class VLLMBackend:
    """Offline vLLM generation (GPU only), optionally with a LoRA adapter."""

    def __init__(self, cfg: dict[str, Any], adapter: str | None, eos_id: int | None) -> None:
        from vllm import LLM

        self.eos_id = eos_id
        self.adapter = adapter
        kwargs: dict[str, Any] = {
            "model": cfg["model_id"],
            "dtype": cfg.get("torch_dtype", "bfloat16"),
            "max_model_len": cfg.get("eval_max_model_len", 8192),
            "gpu_memory_utilization": cfg.get("eval_gpu_memory_utilization", 0.85),
            "seed": 0,
        }
        if cfg.get("model_revision"):
            kwargs["revision"] = cfg["model_revision"]
        if cfg.get("model_class") == "Mistral3ForConditionalGeneration":
            kwargs["tokenizer_mode"] = "mistral"
            kwargs["limit_mm_per_prompt"] = {"image": 0}
        if adapter:
            from src.common.modeling import lora_rank_for

            kwargs.update(enable_lora=True, max_lora_rank=lora_rank_for(adapter, cfg))
        self.llm = LLM(**kwargs)

    def generate(self, prompts: list[list[int]], max_new_tokens: int) -> list[Generation]:
        from vllm import SamplingParams, TokensPrompt

        params = SamplingParams(
            temperature=0.0, max_tokens=max_new_tokens, skip_special_tokens=False
        )
        lora = None
        if self.adapter:
            from vllm.lora.request import LoRARequest

            lora = LoRARequest("adapter", 1, self.adapter)
        results = self.llm.generate(
            [TokensPrompt(prompt_token_ids=p) for p in prompts], params, lora_request=lora
        )
        return [self._to_generation(r.outputs[0]) for r in results]

    def _to_generation(self, out: Any) -> Generation:
        ids = list(out.token_ids)
        finished = out.finish_reason == "stop"
        if finished and self.eos_id is not None and (not ids or ids[-1] != self.eos_id):
            ids.append(self.eos_id)  # vLLM may omit the stop token from token_ids
        return Generation(ids=tuple(ids), finished=finished)


def make_backend(name: str, cfg: dict[str, Any], adapter: str | None, tokenizer: Any) -> Backend:
    """Build a backend by name ("transformers" or "vllm")."""
    eos = getattr(tokenizer, "eos_token_id", None)
    if name == "vllm":
        return VLLMBackend(cfg, adapter, eos)
    if name == "transformers":
        from src.common.modeling import load_model, pick_device

        model = load_model(cfg, adapter, device="cpu" if cfg.get("use_cpu") else pick_device())
        return TransformersBackend(model, eos, getattr(tokenizer, "pad_token_id", None))
    raise ValueError(f"unknown backend {name!r}")
