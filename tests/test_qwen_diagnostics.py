"""Tests for src/report/qwen_diagnostics.py and the non-irrelevance BFCL group."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.report import qwen_diagnostics
from src.report.diagnostics import bfcl_diagnostics
from src.report.qwen_diagnostics import QWEN_ARMS, run_dirs


def test_bfcl_diagnostics_has_non_irrelevance_group() -> None:
    items = {
        "base": {"irrelevance": {"i0": 0, "i1": 0}, "simple": {"s0": 1, "s1": 0}},
        "sft": {"irrelevance": {"i0": 1, "i1": 1}, "simple": {"s0": 1, "s1": 1}},
    }
    out = bfcl_diagnostics(items, n_boot=200)
    group = out["gaps"]["non_irrelevance_pooled"]
    assert group["acc"] == {"base": 50.0, "sft": 100.0}
    assert group["sft-base"]["n"] == 2
    assert out["gaps"]["irrelevance_pooled"]["sft-base"]["gap"] == pytest.approx(100.0)


def test_run_dirs_maps_arm_names_to_qwen_folders(tmp_path: Path) -> None:
    for arm in QWEN_ARMS:
        (tmp_path / f"qwen_{arm}_seed0").mkdir()
    dirs = run_dirs(tmp_path)
    assert set(dirs) == set(QWEN_ARMS)
    assert dirs["grpo"] == tmp_path / "qwen_grpo_seed0"


def test_run_dirs_requires_base_and_reports_missing(tmp_path: Path) -> None:
    (tmp_path / "qwen_sft_seed0").mkdir()
    with pytest.raises(FileNotFoundError, match="qwen_base_seed0"):
        run_dirs(tmp_path)


def test_run_dirs_skips_optional_missing_arms(tmp_path: Path) -> None:
    (tmp_path / "qwen_base_seed0").mkdir()
    (tmp_path / "qwen_grpo_seed0").mkdir()
    assert set(run_dirs(tmp_path)) == {"base", "grpo"}


def write_apibank(run_dir: Path, correct: list[bool]) -> None:
    """Synthetic API-Bank predictions: correct items call f, wrong items make no call."""
    run_dir.mkdir()
    gold = {"name": "f", "parameters": {}}
    rows = [
        {
            "id": f"a{i}",
            "level": 1,
            "completion": "" if ok else "I need more information to proceed.",
            "parse_error": None,
            "pred": [gold] if ok else [],
            "gold": gold,
            "correct": ok,
            "normalized_correct": ok,
        }
        for i, ok in enumerate(correct)
    ]
    (run_dir / "apibank_predictions.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n"
    )


def test_run_and_main_write_qwen_diagnostics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_apibank(tmp_path / "qwen_base_seed0", [True, True, True, True])
    write_apibank(tmp_path / "qwen_grpo_seed0", [True, False, False, True])
    bfcl = {
        "qwen_base_seed0": {"irrelevance": {"i0": 0}, "simple": {"s0": 1}},
        "qwen_grpo_seed0": {"irrelevance": {"i0": 1}, "simple": {"s0": 1}},
    }
    monkeypatch.setattr(qwen_diagnostics, "bfcl_items", lambda d: bfcl[d.name])
    monkeypatch.setattr(qwen_diagnostics, "bfcl_abstention_behavior", lambda d: {})
    assert qwen_diagnostics.main(["--results", str(tmp_path), "--boot", "200"]) == 0
    out = json.loads((tmp_path / "analysis" / "qwen_diagnostics.json").read_text())
    assert out["arms"] == {"base": "qwen_base_seed0", "grpo": "qwen_grpo_seed0"}
    assert out["apibank"]["arms"]["grpo"]["errors"]["all"]["no_call"] == 2
    assert out["apibank"]["gaps"]["correct"]["grpo-base"]["gap"] == pytest.approx(-50.0)
    assert out["bfcl"]["gaps"]["irrelevance_pooled"]["grpo-base"]["gap"] == pytest.approx(100.0)
