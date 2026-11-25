"""Reward checks on the real processed data. Skipped when `make data` has not been run."""

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(
    not (ROOT / "data" / "processed" / "val.jsonl").exists(),
    reason="processed data missing; run `make data`",
)


def test_all_gold_max_and_corruptions_below(tmp_path: Path) -> None:
    import sys

    sys.path.insert(0, str(ROOT / "scripts"))
    import score_examples

    assert score_examples.main(["--out", str(tmp_path / "check.json")]) == 0


def _cached_tokenizer():
    from transformers import AutoTokenizer

    from src.common.config import load_config

    cfg = load_config(ROOT / "configs" / "base.yaml")
    kw = {"revision": cfg["model_revision"], "local_files_only": True}
    try:
        return (
            AutoTokenizer.from_pretrained(cfg["model_id"], **kw),
            AutoTokenizer.from_pretrained(cfg["model_id"], mode="finetuning", **kw),
        )
    except OSError:
        pytest.skip("Ministral tokenizer not cached")


def test_real_tokenizer_gold_completion_ids_score_max() -> None:
    """Gold completions tokenized by Ministral and parsed from ids (the TRL path) score max."""
    import json

    from src.data.convert import read_jsonl
    from src.data.split import sft_view
    from src.reward.reward import TOTAL_MAX, make_reward_funcs, token_spec_from_tokenizer

    tok, tok_ft = _cached_tokenizer()
    spec = token_spec_from_tokenizer(tok)
    fmt, cor = make_reward_funcs("fine_grained", spec)
    recs = read_jsonl(ROOT / "data" / "processed" / "val.jsonl")[:60]
    ids_list, golds = [], []
    for rec in recs:
        view = sft_view(rec)
        p = tok.apply_chat_template(
            view["prompt"], tools=view["tools"], tokenize=True, add_generation_prompt=True
        )["input_ids"]
        f = tok_ft.apply_chat_template(
            view["prompt"] + view["completion"], tools=view["tools"], tokenize=True
        )["input_ids"]
        ids_list.append(f[len(p) :])
        golds.append(json.dumps(rec["gold_calls"]))
    # TRL's own text decoding drops special tokens; the adapter must re-decode from ids.
    texts = [tok.decode(ids, skip_special_tokens=True) for ids in ids_list]
    f_scores = fmt(completions=texts, completion_ids=ids_list, gold_calls=golds)
    c_scores = cor(completions=texts, completion_ids=ids_list, gold_calls=golds)
    assert [a + b for a, b in zip(f_scores, c_scores, strict=True)] == [TOTAL_MAX] * len(recs)
