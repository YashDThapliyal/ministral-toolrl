"""End-to-end tests for the report scripts on the committed seed-0 results (read-only: the
run directories are symlinked into a temporary results root, outputs go there)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.report import aggregate, diagnostics, plots

ROOT = Path(__file__).resolve().parents[1]
ARMS = ("base", "sft", "grpo", "sft_grpo")


@pytest.fixture
def results(tmp_path: Path) -> Path:
    if not all((ROOT / "results" / f"{a}_seed0" / "bfcl.json").exists() for a in ARMS):
        pytest.skip("seed-0 results are not in this checkout")
    res = tmp_path / "results"
    res.mkdir()
    for a in ARMS:
        (res / f"{a}_seed0").symlink_to(ROOT / "results" / f"{a}_seed0")
    (res / "dev_tiny_seed0").mkdir()  # proxy runs are ignored
    (res / "reference").symlink_to(ROOT / "results" / "reference")
    return res


def test_aggregate_marks_single_seed_and_matches_result_files(results: Path) -> None:
    assert aggregate.main(["--results", str(results)]) == 0
    table = json.loads((results / "summary" / "table.json").read_text())
    assert set(table) == set(ARMS)
    api = json.loads((ROOT / "results" / "sft_seed0" / "apibank.json").read_text())
    assert table["sft"]["apibank_overall"]["mean"] == api["metrics"]["overall_acc"]
    assert (
        table["sft"]["apibank_overall"]["n"] == 1 and table["sft"]["apibank_overall"]["std"] is None
    )
    md = (results / "summary" / "table.md").read_text()
    assert "(1 seed)" in md and "TBD" not in md.split("## Published")[0]
    assert "Qwen2.5-3B-Instruct" in md


def test_aggregate_std_across_seeds() -> None:
    runs = {"sft": {0: {"x": 70.0}, 1: {"x": 74.0}}, "base": {0: {"x": 60.0}}}
    t = aggregate.aggregate(runs)
    assert t["sft"]["x"]["mean"] == 72.0 and t["sft"]["x"]["std"] == pytest.approx(2.83, abs=0.01)
    assert aggregate.cell(t, "sft", "x") == "72.00 ± 2.83 (2 seeds)"
    assert aggregate.cell(t, "base", "x") == "60.00 (1 seed)"
    assert aggregate.cell(t, "grpo", "x") == "TBD"


def test_plots_write_all_figures(results: Path) -> None:
    aggregate.main(["--results", str(results)])
    assert plots.main(["--results", str(results)]) == 0
    for name in ("reward_curves.png", "reward_components.png", "bfcl_by_arm.png"):
        assert (results / "summary" / name).stat().st_size > 10_000


def test_diagnostics_reproduce_reported_numbers(results: Path) -> None:
    report = diagnostics.run(results, n_boot=200)
    assert report["training"]["grpo"]["steps"] == 819
    assert report["training"]["grpo"]["frac_zero_std"]["mean"] == pytest.approx(0.7839, abs=1e-4)
    assert report["training"]["sft_grpo"]["steps_all_groups_zero_std"] == 438
    api = report["apibank"]["arms"]
    assert api["base"]["n"] == 597 and api["sft"]["errors"]["all"]["correct"] == 433
    assert report["apibank"]["gaps"]["correct"]["sft_grpo-sft"]["gap"] == pytest.approx(-5.03)
    assert report["bfcl"]["gaps"]["all_pooled"]["acc"]["sft_grpo"] == 80.8
    assert (results / "analysis" / "grpo_training_diagnostics.png").exists()


def test_seed_gaps_match_seeds_and_compare_base_at_seed_0() -> None:
    runs = {
        "base": {0: {"x": 60.0}},
        "sft": {0: {"x": 70.0}, 1: {"x": 72.0}, 2: {"x": 71.0}},
        "sft_grpo": {0: {"x": 68.0}, 1: {"x": 75.0}},
    }
    g = aggregate.seed_gaps(runs, "sft_grpo", "sft", "x")
    assert g["seeds"] == [0, 1] and g["per_seed"] == [-2.0, 3.0] and g["mean"] == 0.5
    b = aggregate.seed_gaps(runs, "sft", "base", "x")
    assert b["per_seed"] == [10.0, 12.0, 11.0] and b["std"] == 1.0
    assert aggregate.seed_gaps(runs, "grpo", "base", "x") is None
    md = "\n".join(aggregate.gap_markdown({"sft_grpo-sft": {"local_exact_match": g}}))
    assert "+0.50 [-2.00, +3.00] (2 seeds)" in md and "TBD" in md
