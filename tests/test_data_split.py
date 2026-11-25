"""Tests for src.data.split: dedupe, length filter, stratified group split, SFT view."""

import json
from collections import Counter
from pathlib import Path

from src.data import split
from src.data.convert import read_jsonl, write_jsonl


def rec(i: int, source: str, query: str | None = None, calls: bool = True) -> dict:
    return {
        "id": f"rlla-{i:04d}",
        "source": source,
        "messages": [
            {"role": "system", "content": "S"},
            {"role": "user", "content": query if query is not None else f"question {i}"},
        ],
        "tools": [
            {"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}
        ],
        "gold_calls": [{"name": "f", "arguments": {"x": i}}] if calls else [],
        "gold_response": None if calls else "text answer",
        "name_map": {},
    }


def population() -> list[dict]:
    out = [rec(i, "toolace") for i in range(200)]
    out += [rec(1000 + i, "xlam") for i in range(100)]
    out += [rec(2000 + i, "hammer") for i in range(50)]
    return out


def test_split_is_deterministic() -> None:
    a = split.stratified_group_split(population())
    b = split.stratified_group_split(population())
    assert [r["id"] for r in a[1]] == [r["id"] for r in b[1]]


def test_different_seed_changes_split() -> None:
    a = split.stratified_group_split(population(), seed=0)
    b = split.stratified_group_split(population(), seed=1)
    assert {r["id"] for r in a[1]} != {r["id"] for r in b[1]}


def test_split_is_stratified_and_disjoint() -> None:
    train, val = split.stratified_group_split(population())
    assert not {r["id"] for r in train} & {r["id"] for r in val}
    assert len(train) + len(val) == 350
    counts = Counter(r["source"] for r in val)
    assert counts == {"toolace": 20, "xlam": 10, "hammer": 5}


def test_groups_stay_together() -> None:
    recs = population() + [rec(5000 + i, "toolace", query="Same Question!") for i in range(3)]
    recs += [rec(6000, "toolace", query="  same   question! ")]
    for seed in range(5):
        train, val = split.stratified_group_split(recs, seed=seed)
        in_val = {r["id"] for r in val}
        group = ["rlla-5000", "rlla-5001", "rlla-5002", "rlla-6000"]
        assert all(g in in_val for g in group) or not any(g in in_val for g in group)


def test_groups_stay_together_across_sources() -> None:
    twin_a = rec(7000, "hammer", query="Draw 5 random cards")
    twin_b = rec(7001, "xlam", query="draw 5 random cards")
    for seed in range(10):
        train, val = split.stratified_group_split([*population(), twin_a, twin_b], seed=seed)
        in_val = {r["id"] for r in val}
        assert ("rlla-7000" in in_val) == ("rlla-7001" in in_val)


def test_dedupe_keeps_first_copy() -> None:
    a = rec(1, "xlam", query="dup")
    b = {**rec(2, "xlam", query="dup"), "gold_calls": a["gold_calls"]}
    kept, dropped = split.dedupe([a, b, rec(3, "xlam")])
    assert [r["id"] for r in kept] == ["rlla-0001", "rlla-0003"]
    assert dropped == [{"id": "rlla-0002", "reason": "duplicate_prompt", "detail": ""}]


def test_length_filter() -> None:
    recs = [rec(1, "xlam"), rec(2, "xlam", query="x" * 50)]
    kept, dropped = split.length_filter(recs, lambda r: len(r["messages"][1]["content"]), 20)
    assert [r["id"] for r in kept] == ["rlla-0001"]
    assert dropped[0]["reason"] == "prompt_too_long" and dropped[0]["detail"] == "50"


def test_sft_view_call_and_text() -> None:
    v = split.sft_view(rec(1, "xlam"))
    assert v["prompt"][-1]["role"] == "user"
    (msg,) = v["completion"]
    assert msg["role"] == "assistant"
    assert msg["tool_calls"][0]["function"] == {"name": "f", "arguments": {"x": 1}}
    t = split.sft_view(rec(2, "toolace", calls=False))
    assert t["completion"] == [{"role": "assistant", "content": "text answer"}]


def test_sft_view_has_no_reasoning_tags() -> None:
    for r in population():
        assert "<think>" not in json.dumps(split.sft_view(r)["completion"])


def test_run_and_main(tmp_path: Path) -> None:
    write_jsonl(tmp_path / "all.jsonl", population())
    assert split.main(["--dir", str(tmp_path), "--no-length-filter"]) == 0
    train = read_jsonl(tmp_path / "train.jsonl")
    val = read_jsonl(tmp_path / "val.jsonl")
    assert len(train) == 315 and len(val) == 35
    assert len(read_jsonl(tmp_path / "sft_train.jsonl")) == 315
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert manifest["totals"] == {"train": 315, "val": 35}
    first = manifest["sha256"]["train.jsonl"]
    split.main(["--dir", str(tmp_path), "--no-length-filter"])
    again = json.loads((tmp_path / "manifest.json").read_text())
    assert again["sha256"]["train.jsonl"] == first
