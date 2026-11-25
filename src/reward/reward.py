"""Tool-calling reward: format + correctness (ToolRL-style), and a binary variant.

Ported from ToolRL (Qian et al., 2025; `verl/utils/reward_score/rlla.py`, Apache-2.0) with the
differences recorded in docs/DECISIONS.md:
- predicted calls are matched to gold calls by best assignment (Hungarian algorithm), not
  greedily in gold order;
- argument values are compared after normalization (src/reward/normalize.py);
- when no call is expected, correctness is the maximum for a text answer and the minimum for
  any tool call (ToolRL gives 0 either way);
- format is judged on Mistral's native tool-call format instead of ToolRL's tags.

Ranges: R_format in {0, 1}; R_correct in [-3, 3]; total in [-3, 4]; R_binary in {0, 1}.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from typing import Any, Protocol

import numpy as np
from scipy.optimize import linear_sum_assignment

from src.reward.normalize import normalize_call, values_equal
from src.reward.parse import ParseResult, parse_completion, parse_completion_ids

FORMAT_MAX = 1.0
FORMAT_MIN = 0.0
CORRECT_MAX = 3.0
CORRECT_MIN = -3.0
TOTAL_MAX = FORMAT_MAX + CORRECT_MAX
TOTAL_MIN = FORMAT_MIN + CORRECT_MIN

GoldCalls = list[dict[str, Any]]


@dataclass(frozen=True)
class RewardBreakdown:
    """All reward components for one completion, for logging."""

    total: float
    format: float
    correctness: float
    binary: float
    parsed: bool
    parse_error: str | None
    n_pred_calls: int
    n_gold_calls: int
    name_score: float
    raw_score: float
    max_raw_score: float

    def as_dict(self) -> dict[str, Any]:
        """Plain dict (for JSON logs)."""
        return asdict(self)


def match_score(gold: Sequence[str], pred: Sequence[str]) -> float:
    """Multiset Jaccard similarity; two empty lists match fully (ToolRL's match_score)."""
    if sorted(gold) == sorted(pred):
        return 1.0
    if not gold or not pred:
        return 0.0
    g, p = Counter(gold), Counter(pred)
    inter = sum(min(g[k], p[k]) for k in g.keys() & p.keys())
    union = len(gold) + len(pred) - inter
    return inter / union if union else 0.0


def pair_score(gold: dict[str, Any], pred: dict[str, Any]) -> float:
    """Score one gold call against one predicted call of the same name.

    Parameter-name Jaccard plus one point per gold parameter whose value matches.
    Different names score 0 (they are never matched).
    """
    if gold["name"] != pred["name"]:
        return 0.0
    g_args, p_args = gold.get("arguments", {}), pred.get("arguments", {})
    keys = match_score(list(g_args), list(p_args))
    values = sum(1.0 for k, v in g_args.items() if k in p_args and values_equal(p_args[k], v))
    return keys + values


def best_assignment_score(gold: GoldCalls, pred: GoldCalls) -> float:
    """Maximum total pair_score over one-to-one assignments of predicted to gold calls."""
    if not gold or not pred:
        return 0.0
    weights = np.array([[pair_score(g, p) for p in pred] for g in gold])
    rows, cols = linear_sum_assignment(weights, maximize=True)
    return float(weights[rows, cols].sum())


def max_raw_score(gold: GoldCalls) -> float:
    """Raw score of a perfect prediction: 1 (names) + sum over gold of (1 + n_params)."""
    return 1.0 + sum(1.0 + len(g.get("arguments", {})) for g in gold)


def _scale(raw: float, max_raw: float) -> float:
    return (CORRECT_MAX - CORRECT_MIN) * raw / max_raw + CORRECT_MIN


def format_reward(parsed: ParseResult, gold: GoldCalls) -> float:
    """1 if the completion parsed into the structure the gold expects (calls or text)."""
    expected = "calls" if gold else "text"
    return FORMAT_MAX if parsed.kind == expected else FORMAT_MIN


def _correctness_parts(parsed: ParseResult, gold: GoldCalls) -> tuple[float, float, float]:
    """Return (correctness, name_score, raw_score)."""
    if not gold:
        ok = parsed.kind == "text"
        return (CORRECT_MAX if ok else CORRECT_MIN), float(ok), float(ok)
    if parsed.kind != "calls":
        return CORRECT_MIN, 0.0, 0.0
    pred = [c.as_dict() for c in parsed.calls]
    names = match_score([g["name"] for g in gold], [p["name"] for p in pred])
    raw = names + best_assignment_score(gold, pred)
    return _scale(raw, max_raw_score(gold)), names, raw


def correctness_reward(parsed: ParseResult, gold: GoldCalls) -> float:
    """R_correct in [-3, 3]. Parse failures and wrong answer kinds get the minimum."""
    return _correctness_parts(parsed, gold)[0]


def binary_reward(parsed: ParseResult, gold: GoldCalls) -> float:
    """1 if the parsed answer exactly matches gold after normalization (call order ignored)."""
    if not gold:
        return 1.0 if parsed.kind == "text" else 0.0
    if parsed.kind != "calls":
        return 0.0
    pred = Counter(normalize_call(c.as_dict()) for c in parsed.calls)
    return 1.0 if pred == Counter(normalize_call(g) for g in gold) else 0.0


def score(parsed: ParseResult, gold: GoldCalls) -> RewardBreakdown:
    """Compute every component for one parsed completion."""
    fmt = format_reward(parsed, gold)
    correct, names, raw = _correctness_parts(parsed, gold)
    return RewardBreakdown(
        total=fmt + correct,
        format=fmt,
        correctness=correct,
        binary=binary_reward(parsed, gold),
        parsed=parsed.ok,
        parse_error=parsed.error,
        n_pred_calls=len(parsed.calls),
        n_gold_calls=len(gold),
        name_score=names,
        raw_score=raw,
        max_raw_score=max_raw_score(gold) if gold else 1.0,
    )


def reward(completion_text: str, gold_calls: GoldCalls) -> tuple[float, dict[str, Any]]:
    """SPEC entry point: total reward and breakdown for completion text (specials kept)."""
    result = score(parse_completion(completion_text), gold_calls)
    return result.total, result.as_dict()


def total_reward(completion_text: str, gold_calls: GoldCalls) -> float:
    """R = R_format + R_correct."""
    return reward(completion_text, gold_calls)[0]


# ---------------------------------------------------------------- TRL adapters


def load_gold(value: Any) -> GoldCalls:
    """Gold calls from a dataset column: a JSON string (preferred) or a list of dicts.

    Store gold calls as a JSON string column: Arrow merges dicts with different keys into one
    struct type and fills missing keys with null, which would corrupt the arguments.
    """
    gold = json.loads(value) if isinstance(value, str) else value
    if not isinstance(gold, list):
        raise ValueError("gold_calls must be a list")
    return gold


def _completion_text(completion: Any) -> str:
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list) and completion and isinstance(completion[-1], dict):
        return str(completion[-1].get("content", ""))
    raise ValueError(f"unsupported completion type: {type(completion).__name__}")


class CompletionParser(Protocol):
    """Anything that parses one completion given as token ids."""

    def parse(self, ids: Sequence[int]) -> ParseResult: ...


@dataclass(frozen=True)
class TokenSpec:
    """How to read completion ids: marker ids, control-token ids, and a text decoder.

    With `require_eos` (the default for training), a completion that does not end in the
    end-of-sequence token, i.e. one cut off at max_completion_length, is a format failure.
    """

    decode: Callable[[list[int]], str]
    tool_calls_id: int
    args_id: int
    eos_id: int | None = None
    special_ids: frozenset[int] = frozenset()
    require_eos: bool = True

    def parse(self, ids: Sequence[int]) -> ParseResult:
        """Parse one completion from token ids with the Mistral rules."""
        return parse_completion_ids(
            ids,
            self.decode,
            self.tool_calls_id,
            self.args_id,
            eos_id=self.eos_id,
            special_ids=self.special_ids,
            require_eos=self.require_eos,
        )


def token_spec_from_tokenizer(tokenizer: Any, require_eos: bool = True) -> TokenSpec:
    """Build a TokenSpec from a Hugging Face tokenizer that has [TOOL_CALLS] and [ARGS]."""
    tc = tokenizer.convert_tokens_to_ids("[TOOL_CALLS]")
    args = tokenizer.convert_tokens_to_ids("[ARGS]")
    unk = getattr(tokenizer, "unk_token_id", None)
    if tc in (None, unk) or args in (None, unk):
        raise ValueError("tokenizer has no [TOOL_CALLS]/[ARGS] special tokens")
    return TokenSpec(
        decode=lambda ids: tokenizer.decode(ids, skip_special_tokens=False),
        tool_calls_id=tc,
        args_id=args,
        eos_id=getattr(tokenizer, "eos_token_id", None),
        special_ids=frozenset(getattr(tokenizer, "all_special_ids", ()) or ()),
        require_eos=require_eos,
    )


def completion_parser(tokenizer: Any, cfg: dict[str, Any] | None = None) -> CompletionParser:
    """The parser for a model: Mistral markers by token id, or the Qwen proxy translation
    when the config says `completion_format: qwen_proxy` (local dry runs only)."""
    if (cfg or {}).get("completion_format") == "qwen_proxy":
        from src.reward.proxy import qwen_proxy_parser

        return qwen_proxy_parser(tokenizer)
    return token_spec_from_tokenizer(tokenizer)


def parse_batch(
    completions: Sequence[Any],
    completion_ids: Sequence[Sequence[int]] | None,
    spec: CompletionParser | None,
) -> list[ParseResult]:
    """Parse a TRL batch: from token ids when a parser is given, else from text.

    Text mode is only for text decoded with special tokens kept (for example vLLM output in
    evaluation). TRL's completion text has the markers stripped, so training must pass a parser.
    """
    if spec is not None:
        if completion_ids is None:
            raise ValueError("a completion parser was given but completion_ids is missing")
        return [spec.parse(ids) for ids in completion_ids]
    return [parse_completion(_completion_text(c)) for c in completions]


RewardFn = Callable[..., list[float]]
_COMPONENTS: dict[str, Callable[[ParseResult, GoldCalls], float]] = {
    "format": format_reward,
    "correctness": correctness_reward,
    "binary": binary_reward,
}


def _safe(
    fn: Callable[[ParseResult, GoldCalls], float], parsed: ParseResult, gold: GoldCalls
) -> float:
    """Score one sample; a bug on the prediction side scores it as a parse failure."""
    try:
        return fn(parsed, gold)
    except Exception:  # never let one sample crash a training step
        return fn(ParseResult(kind=None, error="reward_exception"), gold)


def diagnostics(parsed: list[ParseResult], golds: list[GoldCalls]) -> dict[str, float]:
    """Batch rates logged next to the rewards (parse, truncation, exact match)."""
    n = max(len(parsed), 1)
    return {
        "diag/parse_rate": sum(p.ok for p in parsed) / n,
        "diag/truncated_rate": sum(p.error == "truncated" for p in parsed) / n,
        "diag/exact_match_rate": sum(
            _safe(binary_reward, p, g) for p, g in zip(parsed, golds, strict=True)
        )
        / n,
        "diag/mean_pred_calls": sum(len(p.calls) for p in parsed) / n,
    }


def make_reward_func(
    component: str, spec: CompletionParser | None, log_diagnostics: bool = False
) -> RewardFn:
    """Return a TRL `reward_funcs` entry for one component ("format", "correctness", "binary").

    TRL calls it as f(prompts=..., completions=..., completion_ids=..., gold_calls=..., ...).
    The dataset must have a `gold_calls` column (JSON string). With a parser, completions are
    parsed from completion_ids (TRL's own text decoding drops [TOOL_CALLS] and [ARGS]). With
    `log_diagnostics`, batch rates are sent through TRL's `log_metric` callback when present.
    """
    fn = _COMPONENTS[component]

    def reward_func(
        completions: Sequence[Any],
        gold_calls: Sequence[Any],
        completion_ids: Sequence[Sequence[int]] | None = None,
        log_metric: Callable[[str, float], None] | None = None,
        **_: Any,
    ) -> list[float]:
        parsed = parse_batch(completions, completion_ids, spec)
        golds = [load_gold(g) for g in gold_calls]
        if log_diagnostics and log_metric is not None:
            for name, value in diagnostics(parsed, golds).items():
                log_metric(name, value)
        return [_safe(fn, p, g) for p, g in zip(parsed, golds, strict=True)]

    reward_func.__name__ = f"{component}_reward"
    return reward_func


def make_reward_funcs(kind: str, spec: CompletionParser | None) -> list[RewardFn]:
    """Reward functions for an arm. "fine_grained": [format, correctness] (summed by TRL).

    "binary": [binary]. TRL logs each function's mean separately; the first function also logs
    diagnostics. `spec` is required: pass a parser for training, or None explicitly to score
    text decoded with special tokens kept.
    """
    if kind == "fine_grained":
        return [
            make_reward_func("format", spec, log_diagnostics=True),
            make_reward_func("correctness", spec),
        ]
    if kind == "binary":
        return [make_reward_func("binary", spec, log_diagnostics=True)]
    raise ValueError(f"unknown reward kind {kind!r}")
