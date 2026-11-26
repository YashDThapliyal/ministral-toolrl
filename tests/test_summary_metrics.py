"""Tests for src.report.summary_metrics: pure helpers, plus an end-to-end check on the
committed results (read-only; output goes to a temporary results root)."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from src.report import summary_metrics as rm

ROOT = Path(__file__).resolve().parents[1]


def test_pct_change_and_relative_error_reduction() -> None:
    assert rm.pct_change(29, 11) == -62.1
    assert rm.pct_change(0, 3) is None
    assert rm.rel_error_reduction(61.98, 72.53) == 27.7
    assert rm.rel_error_reduction(50.0, 50.0) == 0.0


@pytest.mark.parametrize(
    ("error_type", "raw", "group"),
    [
        ("ast_decoder:decoder_failed", "Here is how you would do it.", "missed_call_prose"),
        ("ast_decoder:decoder_failed", '[TOOL_CALLS]f[ARGS]{"a": ', "malformed_call"),
        ("ast_decoder:decoder_failed", [{"f": "{"}], "malformed_call"),
        ("type_error:nested", None, "type_error"),
        ("simple_function_checker:wrong_func_name", None, "wrong_name"),
        ("value_error:string", None, "wrong_or_missing_args"),
        ("simple_function_checker:missing_optional", None, "wrong_or_missing_args"),
        (
            "parallel_function_checker_no_order:cannot_find_match",
            None,
            "wrong_call_count_or_unmatched",
        ),
        ("multiple_function_checker:wrong_count", None, "wrong_call_count_or_unmatched"),
        ("irrelevance_error:decoder_success", None, "spurious_call"),
        ("relevance_error:decoder_failed", None, "missed_call_relevance"),
        ("something_new", None, "other"),
    ],
)
def test_bfcl_group(error_type: str, raw: object, group: str) -> None:
    assert rm.bfcl_group(error_type, raw) == group


def row(gold: int, pred: int, parsed: bool = True, fmt: float = 1.0, ok: float = 1.0) -> dict:
    return {
        "n_gold_calls": gold,
        "n_pred_calls": pred,
        "parsed": parsed,
        "format": fmt,
        "binary": ok,
    }


def test_local_errors_counts_call_decisions() -> None:
    c = rm.local_errors(
        [
            row(1, 1),
            row(1, 0, ok=0.0),
            row(0, 1, ok=0.0),
            row(2, 1, ok=0.0),
            row(1, 0, parsed=False, fmt=0.0, ok=0.0),
        ]
    )
    assert c["n"] == 5 and c["missed_call"] == 1 and c["spurious_call"] == 1
    assert c["call_decision"] == 2 and c["wrong_call_count"] == 1
    assert c["parse_fail"] == 1 and c["format_fail"] == 1 and c["not_exact"] == 4


def test_change_rows_direction_flags() -> None:
    rows = rm.change_rows({"a": 10, "b": 4}, [{"a": 5, "b": 5}, {"a": 6, "b": 3}], ("a", "b"))
    assert rows["a"]["pct_change"] == [-50.0, -40.0] and rows["a"]["all_seeds_lower"]
    assert not rows["b"]["all_seeds_lower"] and not rows["b"]["all_seeds_higher"]


@pytest.fixture
def results(tmp_path: Path) -> Path:
    needed = [f"{a}_seed{s}" for a, seeds in rm.SEEDS.items() for s in seeds]
    needed += list(rm.TRAIN_RUNS)
    if not all((ROOT / "results" / r / "bfcl.json").exists() for r in needed):
        pytest.skip("multi-seed results are not in this checkout")
    res = tmp_path / "results"
    res.mkdir()
    for d in (ROOT / "results").iterdir():
        if rm.RUN_DIR.fullmatch(d.name) or d.name.startswith("prompt_scores_"):
            (res / d.name).symlink_to(d)
    shutil.copy(ROOT / "results" / "cost_log.csv", res / "cost_log.csv")
    return res


def test_run_reproduces_reported_numbers(results: Path) -> None:
    report = rm.run(results)
    assert (results / "analysis" / "summary_metrics.json").exists()
    local = report["errors"]["sft_vs_base"]["local"]
    assert local["format_fail"]["base"] == 29 and local["format_fail"]["seeds"] == [11, 9, 11]
    assert local["missed_call"]["all_seeds_lower"]
    bfcl = report["errors"]["sft_vs_base"]["bfcl"]
    assert bfcl["errors"]["base"] == 866  # 3,641 items at 76.22%
    api = report["errors"]["sft_vs_base"]["apibank"]
    assert api["errors"]["base"] == 227 and api["no_call"]["all_seeds_higher"]
    red = report["error_reduction"]["sft"]["apibank"]["rel_error_reduction"]
    assert red == [27.7, 28.6, 25.5]
    assert report["multi_call_n"]["bfcl_parallel_pooled"] == 440
    assert report["training"]["grpo_seed0"]["zero_std"]["whole_run"] == pytest.approx(0.7839)
    eff = report["efficiency"]
    assert eff["eval_items_total"] == 15 * 4601 and eff["grpo_rollouts"] == 172_704
    assert eff["usd"] == 42.63
