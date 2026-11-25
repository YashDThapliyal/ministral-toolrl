"""Turn generated token ids into parsed answers with the same rules as the training reward."""

from __future__ import annotations

from typing import Any

from src.eval.backends import Generation
from src.reward.parse import ParseResult, parse_completion, parse_completion_ids
from src.reward.reward import TokenSpec, token_spec_from_tokenizer


class Parser:
    """Parses generations: from token ids when the tokenizer has Mistral's tool markers
    (exactly the training reward path), otherwise from decoded text (tiny proxy model)."""

    def __init__(self, tokenizer: Any) -> None:
        self.tokenizer = tokenizer
        try:
            self.spec: TokenSpec | None = token_spec_from_tokenizer(tokenizer, require_eos=True)
        except ValueError:
            self.spec = None

    def decode(self, gen: Generation) -> str:
        """Completion text with special tokens kept (for logs)."""
        return self.tokenizer.decode(list(gen.ids), skip_special_tokens=False)

    def parse(self, gen: Generation) -> ParseResult:
        """Parse one generation; output cut off at the token limit is a failure."""
        if self.spec is not None:
            s = self.spec
            return parse_completion_ids(
                gen.ids,
                s.decode,
                s.tool_calls_id,
                s.args_id,
                eos_id=s.eos_id,
                special_ids=s.special_ids,
                require_eos=True,
            )
        if not gen.finished:
            return ParseResult(kind=None, error="truncated")
        return parse_completion(self.decode(gen))
