"""Tests for src/report/diagnostics.py (synthetic inputs, CPU only)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src.report.diagnostics import (
    apibank_error,
    bfcl_items,
    paired_bootstrap,
    training_diagnostics,
    windows,
)


def test_paired_bootstrap_gap_ci_and_counts() -> None:
    a = np.array([1] * 60 + [0] * 40)
    b = np.array([1] * 40 + [0] * 60)
    out = paired_bootstrap(a, b, n_boot=2000)
    assert out["gap"] == pytest.approx(20.0)
    assert out["ci95"][0] < 20 < out["ci95"][1] and out["excludes_zero"]
    assert (out["a_only"], out["b_only"], out["n"]) == (20, 0, 100)
    same = paired_bootstrap(a, a, n_boot=200)
    assert same["gap"] == 0 and not same["excludes_zero"]
    with pytest.raises(ValueError):
        paired_bootstrap(a, b[:10], n_boot=10)


def gold() -> dict:
    return {"name": "f", "parameters": {"x": "1", "y": "a"}}


@pytest.mark.parametrize(
    ("row", "expected"),
    [
        ({"correct": True, "normalized_correct": True, "pred": []}, "correct"),
        ({"parse_error": "malformed_json", "pred": []}, "parse_error"),
        ({"pred": []}, "no_call"),
        ({"pred": [{"name": "g", "parameters": {}}]}, "wrong_name"),
        (
            {"normalized_correct": True, "pred": [{"name": "f", "parameters": {}}]},
            "value_format_only",
        ),
        ({"pred": [{"name": "f", "parameters": {"x": "1"}}]}, "missing_param"),
        ({"pred": [{"name": "f", "parameters": {"x": "1", "y": "a", "z": 0}}]}, "extra_param"),
        ({"pred": [{"name": "f", "parameters": {"x": "2", "y": "a"}}]}, "wrong_value"),
    ],
)
def test_apibank_error_types(row: dict, expected: str) -> None:
    base = {"correct": False, "normalized_correct": False, "parse_error": None, "gold": gold()}
    assert apibank_error({**base, **row}) == expected


def test_training_diagnostics_windows_and_counts() -> None:
    rows = [
        {
            "step": i + 1,
            "frac_reward_zero_std": 1.0 if i >= 10 else 0.5,
            "reward": 3.0,
            "rewards/format_reward/mean": 1.0,
            "rewards/correctness_reward/mean": i / 20,
            "diag/exact_match_rate": i / 20,
            "diag/parse_rate": 1.0,
            "diag/mean_pred_calls": 1.0,
            "completions/mean_length": 50.0,
            "completions/clipped_ratio": 0.0,
            "entropy": 0.1,
        }
        for i in range(20)
    ]
    out = training_diagnostics(rows)
    assert out["steps"] == 20 and out["steps_all_groups_zero_std"] == 10
    assert out["frac_zero_std"]["mean"] == pytest.approx(0.75)
    assert out["corr_vs_exact_match_r"] == pytest.approx(1.0)
    assert windows([1, 1, 3, 3], n=2) == [1.0, 3.0]


def write_bfcl(run: Path, cat: str, ids: list[str], failed: list[str]) -> None:
    root = run / "bfcl" / "t"
    (root / "result" / "m").mkdir(parents=True, exist_ok=True)
    (root / "score" / "m").mkdir(parents=True, exist_ok=True)
    rows = [json.dumps({"id": i, "result": "text"}) for i in ids]
    (root / "result" / "m" / f"BFCL_v4_{cat}_result.json").write_text("\n".join(rows) + "\n")
    header = {"accuracy": 0, "correct_count": len(ids) - len(failed), "total_count": len(ids)}
    lines = [json.dumps(header), *(json.dumps({"id": i}) for i in failed)]
    (root / "score" / "m" / f"BFCL_v4_{cat}_score.json").write_text("\n".join(lines) + "\n")
    (run / "bfcl.json").write_text(json.dumps({"bfcl_dir": str(root)}))


def test_bfcl_items_marks_failed_ids_and_checks_counts(tmp_path: Path) -> None:
    run = tmp_path / "results" / "base_seed0"
    write_bfcl(run, "irrelevance", ["a", "b", "c"], ["b"])
    assert bfcl_items(run) == {"irrelevance": {"a": 1, "b": 0, "c": 1}}
    score = run / "bfcl" / "t" / "score" / "m" / "BFCL_v4_irrelevance_score.json"
    lines = score.read_text().splitlines()
    score.write_text("\n".join([json.dumps({"correct_count": 3, "total_count": 3}), *lines[1:]]))
    with pytest.raises(ValueError, match="reconcile"):
        bfcl_items(run)


def test_year_only_error() -> None:
    from src.report.diagnostics import year_only_error

    g = {"name": "f", "parameters": {"d": "2023-03-26", "n": "Lee"}}
    row = {"correct": False, "gold": g}
    yr = {"name": "f", "parameters": {"d": "2024-03-26", "n": "Lee"}}
    day = {"name": "f", "parameters": {"d": "2023-03-27", "n": "Lee"}}
    assert year_only_error({**row, "pred": [yr]})
    assert not year_only_error({**row, "pred": [day]})
    assert not year_only_error({**row, "correct": True, "pred": [yr]})
