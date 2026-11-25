"""Convert ToolRL rlla_4k raw records into {id, source, messages, tools, gold_calls} records.

Usage: uv run python -m src.data.convert [--raw data/raw/...rlla_rl.json] [--out data/processed]
Writes data/processed/all.jsonl (valid records) and data/processed/excluded.jsonl (with reasons).

Output record fields:
  id            "rlla-NNNN" (index in rlla_rl.json)
  source        "toolace" | "xlam" | "hammer" (inferred, see infer_source)
  messages      OpenAI/Mistral chat messages: system, dialogue history, ending in user or tool
  tools         JSON-schema function definitions with Mistral-valid names
  gold_calls    list of {"name", "arguments"} (arguments is a parsed JSON object); [] if no call
  gold_response final text answer when gold_calls is empty, else None
  name_map      {sanitized_name: original_name} for every renamed tool
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

from src.common.config import REPO_ROOT
from src.data.schema import (
    Block,
    ToolParseError,
    build_tools,
    has_python_types,
    raw_tool_blocks,
    validate_tool,
)

RAW_RL = REPO_ROOT / "data" / "raw" / "dataset" / "rlla_4k_raw" / "rlla_rl.json"
TOOLACE_JSON = REPO_ROOT / "data" / "raw" / "toolace" / "data.json"
PROCESSED = REPO_ROOT / "data" / "processed"

SYSTEM_PROMPT = (
    "You are a helpful assistant with access to tools. When a tool can answer the request, "
    "call it with correct arguments. When no tool fits, or required information is missing, "
    "answer the user directly in plain text."
)
USER_RE = re.compile(r"<user>(.*?)</user>", re.S)
SEGMENT_RE = re.compile(r"<(user|tool_call|obs|response|think)>(.*?)</\1>", re.S)
TOOL_CALL_RE = re.compile(r"<tool_call>(.*?)</tool_call>", re.S)
RESPONSE_RE = re.compile(r"<response>(.*?)</response>", re.S)
VALID_NAME_RE = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")
SNAKE_RE = re.compile(r"[a-z][a-z0-9]*(_[a-z0-9]+)*")
ID_ALPHABET = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
SOURCES: tuple[str, ...] = ("toolace", "xlam", "hammer")


class ConversionError(ValueError):
    """A raw record that cannot be converted; `reason` is a short machine-readable code."""

    def __init__(self, reason: str, detail: str = "") -> None:
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason = reason


def sanitize_name(name: str) -> str:
    """Map a tool name onto Mistral's allowed alphabet [a-zA-Z0-9_-], max 64 chars."""
    clean = re.sub(r"[^a-zA-Z0-9_-]", "_", name.strip())[:64]
    return clean or "tool"


def call_id(record_id: str, turn: int, index: int) -> str:
    """Deterministic 9-character alphanumeric tool-call id (Mistral's id format)."""
    digest = hashlib.sha256(f"{record_id}:{turn}:{index}".encode()).digest()
    return "".join(ID_ALPHABET[b % len(ID_ALPHABET)] for b in digest[:9])


def normalize_query(text: str) -> str:
    """Whitespace-collapsed, lowercased text used to match user turns against ToolACE."""
    return " ".join(text.split()).lower()


def load_toolace_queries(path: Path = TOOLACE_JSON) -> frozenset[str]:
    """Normalized user turns of the public ToolACE release (Team-ACE/ToolACE data.json)."""
    data = json.loads(path.read_text())
    return frozenset(
        normalize_query(turn["value"])
        for ex in data
        for turn in ex["conversations"]
        if turn.get("from") == "user"
    )


def infer_source(user_turns: list[str], names: list[str], toolace: frozenset[str]) -> str:
    """Infer the original dataset of a record.

    ToolRL's raw data has no source field. A record is "toolace" when any of its user turns
    appears verbatim (after whitespace and case normalization) in the public ToolACE release.
    Otherwise it is xLAM-derived: "hammer" when any function or parameter name is masked
    (Hammer replaces names with random mixed-case strings; xLAM names are snake_case), else
    "xlam". Unmasked Hammer records cannot be told apart from xLAM and count as "xlam".
    """
    if any(normalize_query(u) in toolace for u in user_turns):
        return "toolace"
    return "hammer" if any(not SNAKE_RE.fullmatch(n) for n in names) else "xlam"


def _corrupt_value(value: Any) -> bool:
    """True for string values that look like truncated JSON (an upstream splitting bug)."""
    if not isinstance(value, str):
        return False
    text = value.strip()
    if not text or text[0] not in "[{":
        return False
    try:
        json.loads(text)
    except json.JSONDecodeError:
        return True
    return False


def _corrupt_key(key: str) -> bool:
    return any(ch in key for ch in '"[]{}') or key != key.strip()


def parse_call_lines(body: str) -> list[dict[str, Any]]:
    """Parse ToolRL's one-JSON-object-per-line tool call block into {name, arguments}."""
    calls: list[dict[str, Any]] = []
    for line in (ln.strip() for ln in body.strip().split("\n")):
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ConversionError("bad_call_json", line[:80]) from exc
        if not isinstance(obj, dict) or not isinstance(obj.get("name"), str):
            raise ConversionError("bad_call_structure", line[:80])
        args = obj.get("parameters", obj.get("arguments", {}))
        if not isinstance(args, dict):
            raise ConversionError("bad_call_arguments", line[:80])
        calls.append({"name": obj["name"], "arguments": args})
    return calls


def check_calls(calls: list[dict[str, Any]], reason: str) -> None:
    """Reject calls damaged by ToolRL's argument splitting (broken keys, cut JSON)."""
    for call in calls:
        for key, value in call["arguments"].items():
            if _corrupt_key(key) or _corrupt_value(value):
                raise ConversionError(reason, f"{call['name']}.{key[:40]}")


def parse_output(output: str) -> tuple[list[dict[str, Any]], str | None]:
    """Return (gold_calls, gold_response) from a ToolRL ground-truth string."""
    tc = TOOL_CALL_RE.search(output)
    resp = RESPONSE_RE.search(output)
    if tc and resp:
        raise ConversionError("both_call_and_response")
    if tc:
        calls = parse_call_lines(tc.group(1))
        if not calls:
            raise ConversionError("empty_tool_call")
        check_calls(calls, "corrupt_gold_arguments")
        return calls, None
    if resp and resp.group(1).strip():
        return [], resp.group(1).strip()
    raise ConversionError("no_call_or_response")


def _assistant_call_message(
    calls: list[dict[str, Any]], record_id: str, turn: int
) -> dict[str, Any]:
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": call_id(record_id, turn, k),
                "type": "function",
                "function": {"name": c["name"], "arguments": c["arguments"]},
            }
            for k, c in enumerate(calls)
        ],
    }


def _tool_messages(body: str, pending: dict[str, Any] | None) -> list[dict[str, Any]]:
    if pending is None:
        raise ConversionError("obs_without_call")
    try:
        results = json.loads(body.strip())
    except json.JSONDecodeError as exc:
        raise ConversionError("bad_obs_json") from exc
    calls = pending["tool_calls"]
    if not isinstance(results, list) or len(results) != len(calls):
        raise ConversionError("obs_count_mismatch")
    return [
        {
            "role": "tool",
            "tool_call_id": call["id"],
            "name": call["function"]["name"],
            "content": json.dumps(res.get("results", res) if isinstance(res, dict) else res),
        }
        for call, res in zip(calls, results, strict=True)
    ]


def parse_history(text: str, record_id: str) -> list[dict[str, Any]]:
    """Convert ToolRL's tagged dialogue history into chat messages (think tags dropped)."""
    messages: list[dict[str, Any]] = []
    pending: dict[str, Any] | None = None
    turn = 0
    for match in SEGMENT_RE.finditer(text):
        tag, body = match.group(1), match.group(2).strip()
        if tag == "think":
            continue
        if tag == "user":
            messages.append({"role": "user", "content": body})
        elif tag == "response" and body:
            # Empty responses are dropped: Mistral rejects assistant turns with no content.
            messages.append({"role": "assistant", "content": body})
        elif tag == "tool_call":
            turn += 1
            history_calls = parse_call_lines(body)
            check_calls(history_calls, "corrupt_history_arguments")
            pending = _assistant_call_message(history_calls, record_id, turn)
            messages.append(pending)
        elif tag == "obs":
            messages.extend(_tool_messages(body, pending))
            pending = None
    if not messages or messages[0]["role"] != "user":
        raise ConversionError("history_must_start_with_user")
    if messages[-1]["role"] not in ("user", "tool"):
        raise ConversionError("history_must_end_with_user_or_tool")
    return _merge_consecutive(messages)


def _merge_consecutive(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Merge back-to-back plain user or plain assistant text messages."""
    merged: list[dict[str, Any]] = []
    for msg in messages:
        prev = merged[-1] if merged else None
        plain = "tool_calls" not in msg and msg["role"] in ("user", "assistant")
        if prev and plain and prev["role"] == msg["role"] and "tool_calls" not in prev:
            merged[-1] = {**prev, "content": prev["content"] + "\n\n" + msg["content"]}
        else:
            merged.append(msg)
    return merged


def build_name_map(names: list[str]) -> dict[str, str]:
    """Return {original: sanitized}; raise if sanitizing makes two names collide."""
    mapping = {n: sanitize_name(n) for n in names}
    if len(set(mapping.values())) != len(set(mapping)):
        raise ConversionError("name_collision_after_sanitize")
    return mapping


def _rename_calls(calls: list[dict[str, Any]], mapping: dict[str, str]) -> list[dict[str, Any]]:
    return [{**c, "name": mapping.get(c["name"], sanitize_name(c["name"]))} for c in calls]


def _rename_messages(
    messages: list[dict[str, Any]], mapping: dict[str, str]
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for msg in messages:
        if "tool_calls" in msg:
            calls = [
                {**tc, "function": {**tc["function"], "name": _rn(tc["function"]["name"], mapping)}}
                for tc in msg["tool_calls"]
            ]
            out.append({**msg, "tool_calls": calls})
        elif msg["role"] == "tool":
            out.append({**msg, "name": _rn(msg["name"], mapping)})
        else:
            out.append(msg)
    return out


def _rn(name: str, mapping: dict[str, str]) -> str:
    return mapping.get(name, sanitize_name(name))


def _parse_blocks(instruction: str) -> list[Block]:
    try:
        return raw_tool_blocks(instruction)
    except ToolParseError as exc:
        raise ConversionError("bad_tools", str(exc)) from exc


def _validated_tools(blocks: list[Block], python_style: bool, mapping: dict[str, str]) -> list:
    tools = build_tools(blocks, python_style)
    tools = [
        {**t, "function": {**t["function"], "name": mapping[t["function"]["name"]]}} for t in tools
    ]
    for tool in tools:
        try:
            validate_tool(tool)
        except ToolParseError as exc:
            raise ConversionError("invalid_tool_schema", str(exc)) from exc
        if not VALID_NAME_RE.match(tool["function"]["name"]):
            raise ConversionError("invalid_tool_name", tool["function"]["name"])
    return tools


def _history_call_names(messages: list[dict[str, Any]]) -> set[str]:
    return {tc["function"]["name"] for m in messages for tc in m.get("tool_calls", [])}


def convert_record(
    raw: dict[str, str], index: int, toolace: frozenset[str] = frozenset()
) -> dict[str, Any]:
    """Convert one raw ToolRL record. Raises ConversionError with a reason on failure.

    `toolace` is the set of normalized ToolACE user turns used for source labelling.
    """
    record_id = f"rlla-{index:04d}"
    blocks = _parse_blocks(raw["instruction"])
    names = [name for name, _, _ in blocks]
    param_names = [p for _, _, params in blocks for p in params]
    source = infer_source(USER_RE.findall(raw["input"]), names + param_names, toolace)
    python_style = source != "toolace" or has_python_types(blocks)
    mapping = build_name_map(names)
    tools = _validated_tools(blocks, python_style, mapping)
    tool_names = {t["function"]["name"] for t in tools}
    gold_calls, gold_response = parse_output(raw["output"])
    renamed_gold = _rename_calls(gold_calls, mapping)
    if any(c["name"] not in tool_names for c in renamed_gold):
        raise ConversionError("gold_tool_not_in_tools")
    history = _rename_messages(parse_history(raw["input"], record_id), mapping)
    if not _history_call_names(history) <= tool_names:
        raise ConversionError("history_tool_not_in_tools")
    return {
        "id": record_id,
        "source": source,
        "messages": [{"role": "system", "content": SYSTEM_PROMPT}, *history],
        "tools": tools,
        "gold_calls": renamed_gold,
        "gold_response": gold_response,
        "name_map": {new: old for old, new in mapping.items() if new != old},
    }


def convert_all(
    raws: list[dict[str, str]], toolace: frozenset[str] = frozenset()
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Convert every raw record; return (records, excluded) where excluded has reasons."""
    records: list[dict[str, Any]] = []
    excluded: list[dict[str, Any]] = []
    for i, raw in enumerate(raws):
        try:
            records.append(convert_record(raw, i, toolace))
        except ConversionError as exc:
            excluded.append({"id": f"rlla-{i:04d}", "reason": exc.reason, "detail": str(exc)})
    return records, excluded


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write rows as JSON lines (creating parent directories)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read a JSON lines file."""
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def main(argv: list[str] | None = None) -> int:
    """CLI entry point: convert, write outputs, print counts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=RAW_RL)
    parser.add_argument("--out", type=Path, default=PROCESSED)
    parser.add_argument("--toolace", type=Path, default=TOOLACE_JSON)
    args = parser.parse_args(argv)
    raws = json.loads(args.raw.read_text())
    records, excluded = convert_all(raws, load_toolace_queries(args.toolace))
    write_jsonl(args.out / "all.jsonl", records)
    write_jsonl(args.out / "excluded.jsonl", excluded)
    print(f"converted {len(records)} / {len(raws)}; excluded {len(excluded)}")
    print("by source:", dict(Counter(r["source"] for r in records)))
    print("excluded by reason:", dict(Counter(e["reason"] for e in excluded)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
