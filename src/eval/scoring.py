"""Turn generated token ids into parsed answers with the same rules as the training reward."""

from __future__ import annotations

from typing import Any

from src.eval.backends import Generation
from src.reward.parse import ParseResult, parse_completion
from src.reward.reward import CompletionParser, completion_parser


class Parser:
    """Parses generations exactly as the training reward does: Mistral markers by token id, or
    the Qwen proxy translation (`completion_format: qwen_proxy`). A tokenizer with neither falls
    back to decoded text."""

    def __init__(self, tokenizer: Any, cfg: dict[str, Any] | None = None) -> None:
        self.tokenizer = tokenizer
        try:
            self.spec: CompletionParser | None = completion_parser(tokenizer, cfg)
        except ValueError:
            self.spec = None

    def decode(self, gen: Generation) -> str:
        """Completion text with special tokens kept (for logs)."""
        return self.tokenizer.decode(list(gen.ids), skip_special_tokens=False)

    def parse(self, gen: Generation) -> ParseResult:
        """Parse one generation; output cut off at the token limit is a failure."""
        if self.spec is not None:
            return self.spec.parse(gen.ids)
        if not gen.finished:
            return ParseResult(kind=None, error="truncated")
        return parse_completion(self.decode(gen))
