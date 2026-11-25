"""API-Bank evaluation (levels 1 to 3), using the data and scoring rule ToolRL used.

Data: ToolRL's `benchmarks/API-Bank/level-{1,2,3}-api_processed.json` (downloaded by
`src.data.download`). Each item has a ToolRL-style system prompt listing tools, a tagged dialogue
history ending with "please only make one tool call", and one gold call.

Scoring follows ToolRL's `benchmarks/API-Bank/evaluate.py` (soft match): an item is correct if
any predicted call has exactly the gold name and exactly equal parameters (Python ==). We also
report `normalized_accuracy`, which compares values with the reward's normalization.

Usage:
  uv run python -m src.eval.apibank --config configs/base.yaml --run-name NAME \
      [--adapter PATH] [--backend transformers|vllm] [--limit N]
Writes results/<run_name>/apibank.json and apibank_predictions.jsonl.
"""

from __future__ import annotations

import argparse
import ast
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

from src.common.config import REPO_ROOT
from src.common.modeling import load_tokenizer, prompt_ids
from src.data.convert import (
    SYSTEM_PROMPT,
    _merge_consecutive,
    build_name_map,
    call_id,
    parse_call_lines,
)
from src.data.schema import parse_parameters
from src.eval.backends import Backend, make_backend
from src.eval.local import common_args, resolve_config, run_meta, write_outputs
from src.eval.scoring import Parser
from src.reward.normalize import normalize_value

APIBANK_DIR = REPO_ROOT / "data" / "raw" / "benchmarks" / "API-Bank"
LEVELS = ("1", "2", "3")
_TOOL_RE = re.compile(
    r"^\d+\. (?:Name: (?P<n1>[^\n]+)\nDescription: (?P<d1>[^\n]*)|(?P<n2>[^:\n]+): (?P<d2>[^\n]*))"
    r"\nParameters: (?P<params>[^\n]*)$",
    re.M,
)
_SEGMENT_RE = re.compile(r"<(user|response|tool_call|obs)>(.*?)</\1>", re.S)


class APIBankError(ValueError):
    """An API-Bank item that cannot be converted."""


def _literal(text: str) -> Any:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return ast.literal_eval(text)


def parse_tools(system: str) -> list[dict[str, Any]]:
    """Tools from the system prompt (both listing styles; params as JSON or Python repr)."""
    section = system.split("**Available Tools**", 1)[-1].split("**Steps", 1)[0]
    tools = []
    for m in _TOOL_RE.finditer(section):
        name = (m.group("n1") or m.group("n2")).strip()
        desc = (m.group("d1") or m.group("d2") or "").strip()
        params = _literal(m.group("params").strip())
        if not isinstance(params, dict):
            raise APIBankError(f"parameters of {name} are not a dict")
        tools.append(
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": desc,
                    # API-Bank lists no optional/required information; mark none required.
                    "parameters": parse_parameters(params, python_style=False),
                },
            }
        )
    if not tools:
        raise APIBankError("no tools found")
    return tools


def parse_dialogue(user: str, item_id: str) -> list[dict[str, Any]]:
    """Chat messages from the tagged dialogue history (one call per <tool_call>)."""
    messages: list[dict[str, Any]] = []
    pending: list[dict[str, Any]] = []
    turn = 0
    for m in _SEGMENT_RE.finditer(user):
        tag, body = m.group(1), m.group(2).strip()
        if tag == "user":
            messages.append({"role": "user", "content": body})
        elif tag == "response" and body:
            messages.append({"role": "assistant", "content": body})
        elif tag == "tool_call":
            turn += 1
            pending = [
                {
                    "id": call_id(item_id, turn, k),
                    "type": "function",
                    "function": {"name": c["name"], "arguments": c["arguments"]},
                }
                for k, c in enumerate(parse_call_lines(body))
            ]
            messages.append({"role": "assistant", "content": "", "tool_calls": pending})
        elif tag == "obs":
            if not pending:
                raise APIBankError("observation without a call")
            messages.extend(
                {
                    "role": "tool",
                    "tool_call_id": c["id"],
                    "name": c["function"]["name"],
                    "content": body,
                }
                for c in pending
            )
            pending = []
    if not messages or messages[-1]["role"] not in ("user", "tool"):
        raise APIBankError("dialogue must end with a user or tool message")
    return _merge_consecutive(messages)


def _rename(messages: list[dict[str, Any]], mapping: dict[str, str]) -> list[dict[str, Any]]:
    out = []
    for msg in messages:
        if "tool_calls" in msg:
            calls = [
                {
                    **c,
                    "function": {
                        **c["function"],
                        "name": mapping.get(c["function"]["name"], c["function"]["name"]),
                    },
                }
                for c in msg["tool_calls"]
            ]
            out.append({**msg, "tool_calls": calls})
        elif msg["role"] == "tool":
            out.append({**msg, "name": mapping.get(msg["name"], msg["name"])})
        else:
            out.append(msg)
    return out


def convert_item(raw: dict[str, Any], level: str, index: int) -> dict[str, Any]:
    """One API-Bank item as {id, level, messages, tools, gold, name_map}."""
    item_id = f"Level{level}_{index}"
    tools = parse_tools(raw["system"])
    mapping = build_name_map([t["function"]["name"] for t in tools])
    tools = [
        {**t, "function": {**t["function"], "name": mapping[t["function"]["name"]]}} for t in tools
    ]
    answer = raw["answer"][0] if isinstance(raw["answer"], list) else raw["answer"]
    messages = _rename(parse_dialogue(raw["user"], item_id), mapping)
    return {
        "id": item_id,
        "level": level,
        "messages": [{"role": "system", "content": SYSTEM_PROMPT}, *messages],
        "tools": tools,
        "gold": {"name": answer["name"], "parameters": answer["parameters"]},
        "name_map": {new: old for old, new in mapping.items()},
    }


def load_items(data_dir: Path = APIBANK_DIR) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    """All converted items plus a list of items that could not be converted (with reasons)."""
    items, skipped = [], []
    for level in LEVELS:
        raws = json.loads((data_dir / f"level-{level}-api_processed.json").read_text())
        for i, raw in enumerate(raws):
            try:
                items.append(convert_item(raw, level, i))
            except (APIBankError, ValueError, SyntaxError) as exc:
                skipped.append({"id": f"Level{level}_{i}", "reason": str(exc)[:200]})
    return items, skipped


def match(pred: list[dict[str, Any]], gold: dict[str, Any]) -> tuple[bool, bool]:
    """(ToolRL soft match, normalized match) for predicted calls against the gold call."""
    strict = any(p["name"] == gold["name"] and p["parameters"] == gold["parameters"] for p in pred)
    want = normalize_value(gold["parameters"])
    normalized = any(
        p["name"] == gold["name"] and normalize_value(p["parameters"]) == want for p in pred
    )
    return strict, normalized


def summarize(rows: list[dict[str, Any]], skipped: list[dict[str, str]]) -> dict[str, Any]:
    """Accuracy per level and overall, as in ToolRL's leaderboard (percent, 2 decimals)."""
    by_level: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_level[r["level"]].append(r)

    def acc(items: list[dict[str, Any]], key: str) -> float:
        return round(100 * sum(r[key] for r in items) / len(items), 2) if items else 0.0

    return {
        "overall_acc": acc(rows, "correct"),
        "normalized_overall_acc": acc(rows, "normalized_correct"),
        "levels": {
            f"lv{lv}": {
                "n": len(by_level[lv]),
                "acc": acc(by_level[lv], "correct"),
                "normalized_acc": acc(by_level[lv], "normalized_correct"),
            }
            for lv in LEVELS
        },
        "n": len(rows),
        "skipped": skipped,
    }


def evaluate(
    items: list[dict[str, Any]],
    tokenizer: Any,
    backend: Backend,
    max_new_tokens: int,
    cfg: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Generate and score; predicted names are mapped back to the original API names."""
    parser = Parser(tokenizer, cfg)
    gens = backend.generate(
        [prompt_ids(tokenizer, i["messages"], i["tools"]) for i in items], max_new_tokens
    )
    rows = []
    for item, gen in zip(items, gens, strict=True):
        parsed = parser.parse(gen)
        pred = [
            {"name": item["name_map"].get(c.name, c.name), "parameters": c.arguments}
            for c in parsed.calls
        ]
        strict, normalized = match(pred, item["gold"])
        rows.append(
            {
                "id": item["id"],
                "level": item["level"],
                "completion": parser.decode(gen),
                "parse_error": parsed.error,
                "pred": pred,
                "gold": item["gold"],
                "correct": strict,
                "normalized_correct": normalized,
            }
        )
    return rows


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    common_args(parser)
    parser.add_argument("--data-dir", type=Path, default=APIBANK_DIR)
    args = parser.parse_args(argv)
    cfg = resolve_config(args)
    items, skipped = load_items(args.data_dir)
    if args.limit:
        per_level = max(1, args.limit // len(LEVELS))
        items = [i for lv in LEVELS for i in [x for x in items if x["level"] == lv][:per_level]]
    tokenizer = load_tokenizer(cfg)
    backend = make_backend(args.backend, cfg, args.adapter, tokenizer)
    rows = evaluate(items, tokenizer, backend, args.max_new_tokens, cfg)
    summary = summarize(rows, skipped)
    out = write_outputs(
        args.results_dir / args.run_name, "apibank", summary, run_meta(cfg, args, len(rows)), rows
    )
    print(json.dumps({k: summary[k] for k in ("n", "overall_acc", "normalized_overall_acc")}))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
