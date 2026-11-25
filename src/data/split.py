"""Deduplicate, length-filter and split converted records into train/val, plus an SFT view.

Usage: uv run python -m src.data.split [--max-prompt-tokens 2048] [--no-length-filter]

- Exact duplicate prompts (same messages after the system prompt and same tool names) keep
  only their first copy.
- Prompts longer than --max-prompt-tokens (Ministral tokenizer, chat template applied) are
  excluded, because GRPO's max prompt length would otherwise truncate them.
- Split: 90% train / 10% val, stratified by `source`, seed 0. Records that share the same
  first user message are kept in the same split (group split) to avoid near-duplicate leakage.
- SFT view: {id, source, prompt, completion, tools} where completion is the final assistant
  message only (tool calls or text). No reasoning text exists in it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any

from src.common.config import REPO_ROOT
from src.data.convert import PROCESSED, call_id, read_jsonl, write_jsonl

SEED = 0
VAL_FRACTION = 0.10
MAX_PROMPT_TOKENS = 2048
CHECKPOINT = REPO_ROOT / "configs" / "base.yaml"

Record = dict[str, Any]
TokenCounter = Callable[[Record], int]


def prompt_key(record: Record) -> str:
    """Key for exact-duplicate detection: dialogue (without system) plus tool names."""
    names = sorted(t["function"]["name"] for t in record["tools"])
    return json.dumps([record["messages"][1:], names], sort_keys=True)


def group_key(record: Record) -> str:
    """Grouping key for the split: the first user message, whitespace-normalized."""
    first_user = next(m["content"] for m in record["messages"] if m["role"] == "user")
    return " ".join(first_user.split()).lower()


def dedupe(records: list[Record]) -> tuple[list[Record], list[Record]]:
    """Keep the first record per prompt_key; return (kept, excluded-with-reason)."""
    seen: set[str] = set()
    kept: list[Record] = []
    dropped: list[Record] = []
    for rec in records:
        key = prompt_key(rec)
        if key in seen:
            dropped.append({"id": rec["id"], "reason": "duplicate_prompt", "detail": ""})
        else:
            seen.add(key)
            kept.append(rec)
    return kept, dropped


def length_filter(
    records: list[Record], count_tokens: TokenCounter, max_tokens: int
) -> tuple[list[Record], list[Record]]:
    """Drop records whose rendered prompt exceeds max_tokens."""
    kept: list[Record] = []
    dropped: list[Record] = []
    for rec in records:
        n = count_tokens(rec)
        if n > max_tokens:
            dropped.append({"id": rec["id"], "reason": "prompt_too_long", "detail": str(n)})
        else:
            kept.append(rec)
    return kept, dropped


def stratified_group_split(
    records: list[Record], val_fraction: float = VAL_FRACTION, seed: int = SEED
) -> tuple[list[Record], list[Record]]:
    """Split by source, keeping each group_key in one split. Deterministic for a seed.

    Groups are formed across all sources (a masked Hammer record and its unmasked xLAM twin
    share a query), and each group is stratified under the source of its first record.
    """
    groups: dict[str, list[Record]] = defaultdict(list)
    for rec in records:
        groups[group_key(rec)].append(rec)
    by_source: dict[str, list[str]] = defaultdict(list)
    for key, members in groups.items():
        by_source[min(members, key=lambda r: r["id"])["source"]].append(key)
    rng = random.Random(seed)
    val_ids: set[str] = set()
    for source in sorted(by_source):
        keys = sorted(by_source[source])
        rng.shuffle(keys)
        target = round(val_fraction * sum(len(groups[k]) for k in keys))
        taken = 0
        for key in keys:
            if taken >= target:
                break
            if taken + len(groups[key]) > target + 1:
                continue
            val_ids.update(r["id"] for r in groups[key])
            taken += len(groups[key])
    train = [r for r in records if r["id"] not in val_ids]
    val = [r for r in records if r["id"] in val_ids]
    return train, val


def gold_assistant_message(record: Record) -> dict[str, Any]:
    """The target assistant message: native tool calls, or a text answer."""
    if record["gold_calls"]:
        return {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": call_id(record["id"], 0, k),
                    "type": "function",
                    "function": {"name": c["name"], "arguments": c["arguments"]},
                }
                for k, c in enumerate(record["gold_calls"])
            ],
        }
    return {"role": "assistant", "content": record["gold_response"]}


def sft_view(record: Record) -> Record:
    """Prompt/completion record for TRL SFTTrainer (final answer only, no reasoning)."""
    return {
        "id": record["id"],
        "source": record["source"],
        "prompt": record["messages"],
        "completion": [gold_assistant_message(record)],
        "tools": record["tools"],
    }


def ministral_token_counter() -> TokenCounter:
    """Token counter using the pinned Ministral tokenizer (tokenizer files only)."""
    from transformers import AutoTokenizer

    from src.common.config import load_config

    cfg = load_config(CHECKPOINT)
    tok = AutoTokenizer.from_pretrained(cfg["model_id"], revision=cfg["model_revision"])

    def count(rec: Record) -> int:
        out = tok.apply_chat_template(
            rec["messages"], tools=rec["tools"], tokenize=True, add_generation_prompt=True
        )
        ids = out["input_ids"] if hasattr(out, "keys") else out
        return len(ids)

    return count


def run(
    records: list[Record], count_tokens: TokenCounter | None, max_tokens: int
) -> tuple[list[Record], list[Record], list[Record]]:
    """Full pipeline: dedupe, optional length filter, split. Returns (train, val, excluded)."""
    kept, excluded = dedupe(records)
    if count_tokens is not None:
        kept, too_long = length_filter(kept, count_tokens, max_tokens)
        excluded = excluded + too_long
    train, val = stratified_group_split(kept)
    return train, val, excluded


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, default=PROCESSED)
    parser.add_argument("--max-prompt-tokens", type=int, default=MAX_PROMPT_TOKENS)
    parser.add_argument("--no-length-filter", action="store_true")
    args = parser.parse_args(argv)
    records = read_jsonl(args.dir / "all.jsonl")
    counter = None if args.no_length_filter else ministral_token_counter()
    train, val, excluded = run(records, counter, args.max_prompt_tokens)
    write_jsonl(args.dir / "train.jsonl", train)
    write_jsonl(args.dir / "val.jsonl", val)
    write_jsonl(args.dir / "sft_train.jsonl", [sft_view(r) for r in train])
    write_jsonl(args.dir / "sft_val.jsonl", [sft_view(r) for r in val])
    write_jsonl(args.dir / "split_excluded.jsonl", excluded)
    manifest = build_manifest(args.dir, train, val, excluded)
    (args.dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({k: manifest[k] for k in ("counts", "excluded")}))
    return 0


def build_manifest(
    out_dir: Path, train: list[Record], val: list[Record], excluded: list[Record]
) -> dict[str, Any]:
    """Counts per source and split, exclusion reasons, and SHA-256 of every output file."""
    files = ("train.jsonl", "val.jsonl", "sft_train.jsonl", "sft_val.jsonl")
    return {
        "seed": SEED,
        "val_fraction": VAL_FRACTION,
        "counts": {
            name: dict(sorted(Counter(r["source"] for r in rows).items()))
            for name, rows in (("train", train), ("val", val))
        },
        "totals": {"train": len(train), "val": len(val)},
        "excluded": dict(Counter(e["reason"] for e in excluded)),
        "sha256": {f: hashlib.sha256((out_dir / f).read_bytes()).hexdigest() for f in files},
    }


if __name__ == "__main__":
    raise SystemExit(main())
