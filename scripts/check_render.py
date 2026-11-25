"""Render every processed record through the Ministral tokenizer and report failures.

Usage: uv run python scripts/check_render.py
Checks, for train and val: the prompt renders in serving mode, the prompt plus gold completion
renders in finetuning mode, and the full render starts with the prompt render (so the
completion tokens can be separated cleanly for SFT loss masking).
"""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.common.config import load_config  # noqa: E402
from src.data.convert import read_jsonl  # noqa: E402
from src.data.split import sft_view  # noqa: E402


def main() -> int:
    """Exit 0 if every record renders, else 1."""
    from transformers import AutoTokenizer

    cfg = load_config(ROOT / "configs" / "base.yaml")
    kw = {"revision": cfg["model_revision"]}
    tok = AutoTokenizer.from_pretrained(cfg["model_id"], **kw)
    tok_ft = AutoTokenizer.from_pretrained(cfg["model_id"], mode="finetuning", **kw)
    failures: Counter[str] = Counter()
    total = 0
    for split in ("train", "val"):
        for rec in read_jsonl(ROOT / "data" / "processed" / f"{split}.jsonl"):
            total += 1
            view = sft_view(rec)
            try:
                p = tok.apply_chat_template(
                    view["prompt"], tools=view["tools"], tokenize=True, add_generation_prompt=True
                )["input_ids"]
                f = tok_ft.apply_chat_template(
                    view["prompt"] + view["completion"], tools=view["tools"], tokenize=True
                )["input_ids"]
            except Exception as exc:  # report every failure kind, do not stop
                failures[f"{type(exc).__name__}: {str(exc)[:100]}"] += 1
                continue
            if f[: len(p)] != p:
                failures["full render does not extend prompt"] += 1
    print(f"rendered {total} records; failures {sum(failures.values())}")
    for reason, n in failures.most_common():
        print(f"  {n}  {reason}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
