"""Tests for src/report/wandb_curves.py (pure helpers, no network)."""

from __future__ import annotations

import pytest

from src.report.wandb_curves import arm_of, bin_by_progress, mean_across_seeds


def test_arm_of_strips_seed_suffix() -> None:
    assert arm_of("grpo_filtered-s2") == "grpo_filtered"
    assert arm_of("qwen_sft-s0") == "qwen_sft"
    assert arm_of("dev_tiny_smoke/tiny_grpo") is None


def test_bin_by_progress_averages_steps_into_equal_fractions() -> None:
    series = {1: 0.0, 2: 1.0, 3: 0.5, 4: 0.5}
    assert bin_by_progress(series, n_bins=2) == [0.5, 0.5]
    assert bin_by_progress({1: 1.0, 2: 3.0}, n_bins=1) == [2.0]


def test_bin_by_progress_rejects_empty_and_too_many_bins() -> None:
    with pytest.raises(ValueError):
        bin_by_progress({}, n_bins=2)
    with pytest.raises(ValueError):
        bin_by_progress({1: 1.0}, n_bins=2)


def test_mean_across_seeds_keeps_min_and_max() -> None:
    out = mean_across_seeds([[0.0, 1.0], [1.0, 3.0]])
    assert out == {"mean": [0.5, 2.0], "min": [0.0, 1.0], "max": [1.0, 3.0], "n_seeds": 2}
    with pytest.raises(ValueError):
        mean_across_seeds([[0.0], [0.0, 1.0]])
