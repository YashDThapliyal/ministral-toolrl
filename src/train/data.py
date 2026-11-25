"""Training datasets.

GRPO: one row per prompt with JSON-string columns `prompt` (chat messages), `tools` and
`gold_calls`. JSON strings keep Arrow from merging dicts of different shapes into one struct
type (which would add null keys to tool arguments and schemas). `ToolGRPOTrainer` decodes them.

SFT: pre-tokenized rows `{input_ids, completion_mask}`. The prompt is rendered with the serving
tokenizer (generation prompt included) and the full conversation with the finetuning tokenizer;
the completion mask covers exactly the tokens after the prompt, i.e. the gold assistant message
and its end-of-sequence token. Rendering ourselves avoids text-level templating, which the
mistral-common backend warns is unsafe.
"""

from __future__ import annotations

import json
import logging
from collections import Counter
from typing import Any

from src.common.modeling import prompt_ids

log = logging.getLogger(__name__)


def grpo_rows(records: list[dict[str, Any]]) -> list[dict[str, str]]:
    """GRPO rows from processed records (train.jsonl)."""
    return [
        {
            "id": r["id"],
            "source": r["source"],
            "prompt": json.dumps(r["messages"], ensure_ascii=False),
            "tools": json.dumps(r["tools"], ensure_ascii=False),
            "gold_calls": json.dumps(r["gold_calls"], ensure_ascii=False),
        }
        for r in records
    ]


def full_ids(
    tokenizer: Any, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
) -> list[int]:
    """Token ids of a complete conversation (ending with the assistant turn)."""
    out = tokenizer.apply_chat_template(messages, tools=tools, tokenize=True)
    if hasattr(out, "keys"):
        out = out["input_ids"]
    return list(out)


def sft_example(
    view: dict[str, Any], tok_prompt: Any, tok_full: Any, max_length: int
) -> dict[str, list[int]] | str:
    """One pre-tokenized SFT row, or a skip reason ("not_prefix" or "too_long")."""
    prompt = prompt_ids(tok_prompt, view["prompt"], view["tools"])
    full = full_ids(tok_full, view["prompt"] + view["completion"], view["tools"])
    if full[: len(prompt)] != prompt or len(full) == len(prompt):
        return "not_prefix"
    if len(full) > max_length:
        return "too_long"
    return {
        "input_ids": full,
        "completion_mask": [0] * len(prompt) + [1] * (len(full) - len(prompt)),
    }


def sft_rows(
    views: list[dict[str, Any]], tok_prompt: Any, tok_full: Any, max_length: int
) -> tuple[list[dict[str, list[int]]], dict[str, int]]:
    """Pre-tokenized SFT rows plus counts of skipped views by reason."""
    rows: list[dict[str, list[int]]] = []
    skipped: Counter[str] = Counter()
    for view in views:
        ex = sft_example(view, tok_prompt, tok_full, max_length)
        if isinstance(ex, str):
            skipped[ex] += 1
        else:
            rows.append(ex)
    if skipped:
        log.warning("SFT rows skipped: %s", dict(skipped))
    return rows, dict(skipped)
