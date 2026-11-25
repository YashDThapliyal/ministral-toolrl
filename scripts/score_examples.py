"""Score gold answers and corrupted answers with the reward function.

Usage: uv run python scripts/score_examples.py [--splits train val] [--out PATH]

1. Renders every gold answer in the native Mistral format and checks it gets the maximum
   reward (exit code 1 if any does not).
2. Applies deliberate corruptions to every val gold answer and prints a reward histogram per
   corruption, plus the share that scored strictly below gold (must be 100%).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.convert import read_jsonl  # noqa: E402
from src.reward.reward import TOTAL_MAX, reward  # noqa: E402

EOS = "</s>"
Calls = list[dict[str, Any]]


def render(calls: Calls, text: str | None = None) -> str:
    """Native Mistral completion text for calls (or a text answer)."""
    if not calls:
        return (text or "") + EOS
    body = "".join(
        f"[TOOL_CALLS]{c['name']}[ARGS]{json.dumps(c['arguments'], ensure_ascii=False)}"
        for c in calls
    )
    return body + EOS


def _drop_arg(calls: Calls, rng: random.Random) -> Calls | None:
    with_args = [i for i, c in enumerate(calls) if c["arguments"]]
    if not with_args:
        return None
    i = rng.choice(with_args)
    key = rng.choice(sorted(calls[i]["arguments"]))
    args = {k: v for k, v in calls[i]["arguments"].items() if k != key}
    return [*calls[:i], {**calls[i], "arguments": args}, *calls[i + 1 :]]


def _wrong_value(calls: Calls, rng: random.Random) -> Calls | None:
    with_args = [i for i, c in enumerate(calls) if c["arguments"]]
    if not with_args:
        return None
    i = rng.choice(with_args)
    key = rng.choice(sorted(calls[i]["arguments"]))
    args = {**calls[i]["arguments"], key: "__wrong_value__"}
    return [*calls[:i], {**calls[i], "arguments": args}, *calls[i + 1 :]]


def _rename_arg(calls: Calls, rng: random.Random) -> Calls | None:
    with_args = [i for i, c in enumerate(calls) if c["arguments"]]
    if not with_args:
        return None
    i = rng.choice(with_args)
    key = rng.choice(sorted(calls[i]["arguments"]))
    args = {(k + "_x" if k == key else k): v for k, v in calls[i]["arguments"].items()}
    return [*calls[:i], {**calls[i], "arguments": args}, *calls[i + 1 :]]


def _wrong_tool(calls: Calls, rng: random.Random, tools: list[str]) -> Calls | None:
    i = rng.randrange(len(calls))
    others = [t for t in tools if t != calls[i]["name"]]
    if not others:
        return None
    return [*calls[:i], {**calls[i], "name": rng.choice(others)}, *calls[i + 1 :]]


def corruptions(rec: dict[str, Any], rng: random.Random) -> dict[str, str | None]:
    """Corrupted completions for one record (None when a corruption does not apply)."""
    calls: Calls = rec["gold_calls"]
    tools = [t["function"]["name"] for t in rec["tools"]]
    if not calls:
        return {
            "call_a_tool": render([{"name": tools[0], "arguments": {}}]),
            "empty_output": "",
            "text_with_args_marker": "Answer [ARGS]{}" + EOS,
        }

    def maybe(fn: Callable[[], Calls | None]) -> str | None:
        out = fn()
        return render(out) if out is not None else None

    return {
        "drop_argument": maybe(lambda: _drop_arg(calls, rng)),
        "wrong_value": maybe(lambda: _wrong_value(calls, rng)),
        "renamed_argument": maybe(lambda: _rename_arg(calls, rng)),
        "wrong_tool": maybe(lambda: _wrong_tool(calls, rng, tools)),
        "extra_duplicate_call": render([*calls, calls[0]]),
        "missing_call": render(calls[1:]) if len(calls) > 1 else None,
        "call_every_tool": render(
            [
                *calls,
                *(
                    {"name": t, "arguments": {}}
                    for t in tools
                    if t not in {c["name"] for c in calls}
                ),
            ]
        )
        if len(tools) > len({c["name"] for c in calls})
        else None,
        "text_before_call": "Sure. " + render(calls),
        "truncated_json": render(calls)[:-6],
        "text_answer": "I can't do that." + EOS,
    }


def histogram(values: list[float]) -> dict[str, int]:
    """Counts per 0.5-wide reward bin, labelled by the bin's lower edge (floor)."""
    bins = Counter(f"{math.floor(v * 2) / 2:+.1f}" for v in values)
    return dict(sorted(bins.items(), key=lambda kv: float(kv[0])))


def main(argv: list[str] | None = None) -> int:
    """Run both checks and write a JSON summary."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits", nargs="+", default=["train", "val"])
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "reward_check.json")
    args = parser.parse_args(argv)
    proc = ROOT / "data" / "processed"
    gold_fail: list[str] = []
    n_gold = 0
    for split in args.splits:
        for rec in read_jsonl(proc / f"{split}.jsonl"):
            n_gold += 1
            score, _ = reward(render(rec["gold_calls"], rec["gold_response"]), rec["gold_calls"])
            if score != TOTAL_MAX:
                gold_fail.append(rec["id"])
    print(f"gold answers at max reward: {n_gold - len(gold_fail)} / {n_gold}")
    rng = random.Random(0)
    scores: dict[str, list[float]] = {}
    for rec in read_jsonl(proc / "val.jsonl"):
        for name, text in corruptions(rec, rng).items():
            if text is not None:
                scores.setdefault(name, []).append(reward(text, rec["gold_calls"])[0])
    summary: dict[str, Any] = {
        "gold_total": n_gold,
        "gold_not_max": gold_fail,
        "corruptions": {},
    }
    print(f"\n{'corruption':<24}{'n':>5}{'mean':>8}{'below gold':>12}  histogram")
    all_below = True
    for name, vals in scores.items():
        below = sum(v < TOTAL_MAX for v in vals) / len(vals)
        all_below = all_below and below == 1.0
        hist = histogram(vals)
        summary["corruptions"][name] = {
            "n": len(vals),
            "mean": sum(vals) / len(vals),
            "share_below_gold": below,
            "histogram": hist,
        }
        print(f"{name:<24}{len(vals):>5}{sum(vals) / len(vals):>8.2f}{below:>11.0%}  {hist}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2) + "\n")
    return 0 if not gold_fail and all_below else 1


if __name__ == "__main__":
    raise SystemExit(main())
