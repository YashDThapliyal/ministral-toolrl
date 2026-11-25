"""Parse a Ministral completion into native tool calls or a plain text answer.

Format (tokenizer v13, see docs/format_examples.md):
    [TOOL_CALLS]name[ARGS]{json object}[TOOL_CALLS]name[ARGS]{json object}...</s>
or a plain text answer followed by </s>.

Rules follow vLLM's Mistral tool parser (v11+ tokenizers) with one deliberate difference:
vLLM returns text before the first [TOOL_CALLS] as message content, while this project's
format allows no text before a call, so such output is a parse failure.

- The completion is scanned left to right: [TOOL_CALLS], a name up to [ARGS], then exactly
  one JSON object (strings inside it may contain anything), then optional whitespace and
  either the next [TOOL_CALLS] or the end.
- A name must match Mistral's function-name rule ^[a-zA-Z0-9_-]{1,64}$.
- One trailing end-of-sequence marker is allowed; any other control token outside a JSON
  object is a failure.
- A text answer must be non-empty and contain no control tokens.
- Arguments nested deeper than MAX_DEPTH, or JSON the decoder cannot represent (for example
  integers over Python's digit limit), are failures, so scoring can never recurse without
  bound or raise.

`parse_completion` works on text decoded with special tokens kept, where control tokens are
recognized by their spelling. `parse_completion_ids` works on token ids and recognizes
markers and control tokens by id, so marker strings spelled with ordinary tokens stay plain
text (as in vLLM). It can also require the end-of-sequence token, so a generation cut off at
max_completion_length is a failure ("truncated").
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass, field
from typing import Any

TOOL_CALLS = "[TOOL_CALLS]"
ARGS = "[ARGS]"
EOS = "</s>"
CONTROL_STRINGS: tuple[str, ...] = (
    "<s>",
    "</s>",
    "<unk>",
    "<pad>",
    "[INST]",
    "[/INST]",
    "[AVAILABLE_TOOLS]",
    "[/AVAILABLE_TOOLS]",
    "[TOOL_RESULTS]",
    "[/TOOL_RESULTS]",
    "[SYSTEM_PROMPT]",
    "[/SYSTEM_PROMPT]",
    "[CALL_ID]",
    "[THINK]",
    "[/THINK]",
    "[IMG]",
    TOOL_CALLS,
    ARGS,
)
NAME_RE = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")
MAX_DEPTH = 32
_DECODER = json.JSONDecoder()
# Private-use code points stand in for real marker tokens in the token-id path.
_TC_SENTINEL = ""
_ARGS_SENTINEL = ""
_CONTROL_SENTINEL = ""


@dataclass(frozen=True)
class ToolCall:
    """One parsed call: function name and its JSON-object arguments."""

    name: str
    arguments: dict[str, Any]

    def as_dict(self) -> dict[str, Any]:
        """Plain dict form {"name", "arguments"}."""
        return {"name": self.name, "arguments": self.arguments}


@dataclass(frozen=True)
class ParseResult:
    """Structured parse outcome. `kind` is "calls", "text", or None when parsing failed."""

    kind: str | None
    calls: tuple[ToolCall, ...] = field(default_factory=tuple)
    text: str = ""
    error: str | None = None

    @property
    def ok(self) -> bool:
        """True when the completion parsed as calls or as a text answer."""
        return self.kind is not None


@dataclass(frozen=True)
class _Markers:
    tool_calls: str
    args: str
    controls: tuple[str, ...]


_TEXT_MARKERS = _Markers(TOOL_CALLS, ARGS, CONTROL_STRINGS)
_ID_MARKERS = _Markers(
    _TC_SENTINEL, _ARGS_SENTINEL, (_TC_SENTINEL, _ARGS_SENTINEL, _CONTROL_SENTINEL)
)


def _fail(reason: str) -> ParseResult:
    return ParseResult(kind=None, error=reason)


def _depth(value: Any) -> int:
    """Nesting depth of a JSON value (iterative, so it cannot overflow the stack)."""
    deepest = 0
    stack: list[tuple[Any, int]] = [(value, 1)]
    while stack:
        item, level = stack.pop()
        if isinstance(item, dict | list):
            deepest = max(deepest, level)
            children = item.values() if isinstance(item, dict) else item
            stack.extend((child, level + 1) for child in children)
    return deepest


def _skip_ws(text: str, pos: int) -> int:
    while pos < len(text) and text[pos].isspace():
        pos += 1
    return pos


def _parse_text_answer(body: str, m: _Markers) -> ParseResult:
    if m.args in body:
        return _fail("args_marker_without_tool_calls")
    if any(c in body for c in m.controls):
        return _fail("unexpected_control_token")
    if not body.strip():
        return _fail("empty_output")
    return ParseResult(kind="text", text=body.strip())


def _after_arguments(rest: str, m: _Markers) -> str:
    """Failure reason for non-whitespace text after a call's JSON arguments."""
    if rest.startswith(m.args):
        return "repeated_args_marker"
    if any(c in rest for c in m.controls):
        return "unexpected_control_token"
    return "trailing_text_after_arguments"


def _scan_calls(body: str, start: int, m: _Markers) -> ParseResult:
    calls: list[ToolCall] = []
    pos = start
    while True:
        pos += len(m.tool_calls)
        args_at = body.find(m.args, pos)
        if args_at < 0:
            return _fail("missing_args_marker")
        name = body[pos:args_at]
        if not NAME_RE.match(name):
            return _fail("invalid_tool_name")
        pos = _skip_ws(body, args_at + len(m.args))
        if not body.startswith("{", pos):
            return _fail("arguments_not_object")
        try:
            arguments, pos = _DECODER.raw_decode(body, pos)
        except RecursionError:
            return _fail("arguments_too_deep")
        except ValueError:  # JSONDecodeError, or a number the decoder cannot represent
            return _fail("malformed_json")
        if _depth(arguments) > MAX_DEPTH:
            return _fail("arguments_too_deep")
        calls.append(ToolCall(name=name, arguments=arguments))
        pos = _skip_ws(body, pos)
        if pos == len(body):
            return ParseResult(kind="calls", calls=tuple(calls))
        if not body.startswith(m.tool_calls, pos):
            return _fail(_after_arguments(body[pos:], m))


def _parse(body: str, m: _Markers) -> ParseResult:
    first = body.find(m.tool_calls)
    if first < 0:
        return _parse_text_answer(body, m)
    if body[:first].strip():
        return _fail("text_before_tool_call")
    return _scan_calls(body, first, m)


def parse_completion(text: str) -> ParseResult:
    """Parse completion text decoded with special tokens kept (one trailing </s> allowed)."""
    body = text.rstrip()
    if body.endswith(EOS):
        body = body[: -len(EOS)]
    return _parse(body.rstrip(), _TEXT_MARKERS)


def parse_completion_ids(
    ids: Sequence[int],
    decode: Callable[[list[int]], str],
    tool_calls_id: int,
    args_id: int,
    eos_id: int | None = None,
    special_ids: Collection[int] = (),
    require_eos: bool = False,
) -> ParseResult:
    """Parse token ids. Markers and control tokens are recognized by id, not by spelling.

    `decode` turns ordinary-token runs into text. With `require_eos`, output that does not end
    in `eos_id` (cut off at the generation limit) fails with "truncated".
    """
    seq = list(ids)
    if eos_id is not None and seq and seq[-1] == eos_id:
        seq = seq[:-1]
    elif require_eos:
        return _fail("truncated")
    specials = set(special_ids)
    markers = {tool_calls_id: _TC_SENTINEL, args_id: _ARGS_SENTINEL}
    sentinels = (_TC_SENTINEL, _ARGS_SENTINEL, _CONTROL_SENTINEL)
    pieces: list[str] = []
    run: list[int] = []

    def flush() -> bool:
        """Decode the pending ordinary run; False if it spells a sentinel character."""
        if not run:
            return True
        text = decode(run)
        run.clear()
        pieces.append(text)
        return not any(ch in text for ch in sentinels)

    for tok in seq:
        sentinel = markers.get(tok, _CONTROL_SENTINEL if tok in specials else None)
        if sentinel is None:
            run.append(tok)
            continue
        if not flush():
            return _fail("unexpected_control_token")
        pieces.append(sentinel)
    if not flush():
        # ordinary tokens decoding to a sentinel character would impersonate a marker
        return _fail("unexpected_control_token")
    return _parse("".join(pieces).rstrip(), _ID_MARKERS)
