"""Completion parser for Qwen2.5 models: the local proxy (Qwen2.5-0.5B-Instruct) and the
Qwen2.5-3B-Instruct sanity check (`configs/qwen_*.yaml`, DECISIONS [08]).

Qwen writes tool calls as
    <tool_call>\n{"name": ..., "arguments": {...}}\n</tool_call>
and ends a turn with <|im_end|>. This module rewrites that into Mistral's native text
([TOOL_CALLS]name[ARGS]{...}) and parses it with the same rules as the real reward, so the local
GRPO dry run has a learnable reward. It is never used for Ministral. Proxy (0.5B) results are
never reported; Qwen2.5-3B results are reported as the sanity check.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from src.reward.parse import ParseResult, parse_completion

QWEN_EOS_TOKENS: tuple[str, ...] = ("<|im_end|>", "<|endoftext|>")
_CALL_RE = re.compile(r"<tool_call>(.*?)</tool_call>", re.S)
_BROKEN_CALL = "[TOOL_CALLS]invalid[ARGS]{"  # parses as malformed_json


def qwen_to_native(text: str) -> str:
    """Rewrite Qwen tool-call blocks into Mistral's native format (other text is kept)."""
    pieces: list[str] = []
    pos = 0
    for m in _CALL_RE.finditer(text):
        pieces.append(text[pos : m.start()])
        try:
            obj = json.loads(m.group(1).strip())
            name, args = obj["name"], obj.get("arguments", {})
            pieces.append(f"[TOOL_CALLS]{name}[ARGS]{json.dumps(args, ensure_ascii=False)}")
        except (ValueError, KeyError, TypeError):
            pieces.append(_BROKEN_CALL)
        pos = m.end()
    pieces.append(text[pos:])
    # Calls are separated by newlines in Qwen's format; whitespace between native calls is allowed.
    return "".join(pieces)


@dataclass(frozen=True)
class QwenProxyParser:
    """Parse Qwen proxy completions from token ids (EOS required, like the real reward)."""

    decode: Callable[[list[int]], str]
    eos_ids: frozenset[int]
    require_eos: bool = True

    def parse(self, ids: Sequence[int]) -> ParseResult:
        """Parse one completion given as token ids."""
        seq = list(ids)
        finished = bool(seq) and seq[-1] in self.eos_ids
        if self.require_eos and not finished:
            return ParseResult(kind=None, error="truncated")
        text = self.decode(seq[:-1] if finished else seq)
        if any(tok in text for tok in QWEN_EOS_TOKENS):
            return ParseResult(kind=None, error="unexpected_control_token")
        return parse_completion(qwen_to_native(text))


def qwen_proxy_parser(tokenizer: Any, require_eos: bool = True) -> QwenProxyParser:
    """Build the proxy parser from a Qwen tokenizer."""
    eos = {tokenizer.convert_tokens_to_ids(t) for t in QWEN_EOS_TOKENS}
    eos.discard(getattr(tokenizer, "unk_token_id", None))
    eos.discard(None)
    return QwenProxyParser(
        decode=lambda ids: tokenizer.decode(ids, skip_special_tokens=False),
        eos_ids=frozenset(eos),
        require_eos=require_eos,
    )
