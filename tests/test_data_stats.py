"""Tests for src/report/data_stats.py (synthetic rows, CPU only)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.report.data_stats import (
    is_numeric_string,
    main,
    no_call_rows,
    numeric_string_share,
    run,
)


def call(arguments: object) -> dict:
    return {"type": "function", "function": {"name": "f", "arguments": arguments}}


def sft_row(*calls: dict) -> dict:
    return {"completion": [{"role": "assistant", "content": "", "tool_calls": list(calls)}]}


@pytest.mark.parametrize(
    ("value", "expected"),
    [("3", True), ("-2.5", True), (" 7 ", True), ("3a", False), ("", False), (3, False)],
)
def test_is_numeric_string(value: object, expected: bool) -> None:
    assert is_numeric_string(value) is expected


def test_no_call_rows_counts_rows_without_gold_calls() -> None:
    rows = [{"gold_calls": []}, {"gold_calls": [{"name": "f"}]}, {"gold_calls": []}]
    assert no_call_rows(rows) == {"rows": 3, "no_call": 2, "share": pytest.approx(2 / 3)}


def test_numeric_string_share_uses_top_level_values_and_json_strings() -> None:
    rows = [
        sft_row(call({"a": "1", "b": 2, "c": "x"})),
        sft_row(call(json.dumps({"d": "4.5", "e": {"nested": "9"}}))),
        {"completion": [{"role": "assistant", "content": "plain text"}]},
    ]
    out = numeric_string_share(rows)
    assert out == {"values": 5, "numeric_strings": 2, "share": pytest.approx(0.4)}


def test_numeric_string_share_empty_is_zero() -> None:
    assert numeric_string_share([]) == {"values": 0, "numeric_strings": 0, "share": 0.0}


def test_run_writes_json(tmp_path: Path) -> None:
    data = tmp_path / "data"
    data.mkdir()
    (data / "train.jsonl").write_text(
        "\n".join(json.dumps(r) for r in ({"gold_calls": []}, {"gold_calls": [{}]})) + "\n"
    )
    (data / "sft_train.jsonl").write_text(json.dumps(sft_row(call({"a": "1"}))) + "\n")
    out = run(data, tmp_path / "results")
    written = json.loads((tmp_path / "results" / "analysis" / "data_stats.json").read_text())
    assert written == out
    assert out["train_no_call"]["no_call"] == 1
    assert out["sft_numeric_strings"]["numeric_strings"] == 1


def test_run_missing_input_fails(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        run(tmp_path, tmp_path / "results")


def test_main_writes_json(tmp_path: Path) -> None:
    data = tmp_path / "data"
    data.mkdir()
    (data / "train.jsonl").write_text(json.dumps({"gold_calls": []}) + "\n")
    (data / "sft_train.jsonl").write_text(json.dumps(sft_row(call({"a": 1}))) + "\n")
    results = tmp_path / "results"
    assert main(["--data", str(data), "--results", str(results)]) == 0
    assert (results / "analysis" / "data_stats.json").exists()
