"""The Qwen sanity-check configs change only the model (and the filtered prompt set)."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.common.config import load_config
from src.eval.bfcl import vllm_command

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"
MODEL_KEYS = {
    "model_id",
    "model_revision",
    "model_class",
    "fallback_model_id",
    "completion_format",
    "vllm_tool_parser",
    "vllm_generation_config",
    "model_license",
}


@pytest.mark.parametrize(
    ("ministral", "qwen", "extra"),
    [
        ("base", "qwen_base", set()),
        ("sft", "qwen_sft", set()),
        ("grpo", "qwen_grpo", set()),
        ("grpo", "qwen_grpo_filtered", {"train_data"}),
    ],
)
def test_qwen_configs_change_only_the_model(ministral: str, qwen: str, extra: set) -> None:
    a, b = load_config(CONFIGS / f"{ministral}.yaml"), load_config(CONFIGS / f"{qwen}.yaml")
    changed = {k for k in set(a) | set(b) if a.get(k) != b.get(k)}
    assert changed == MODEL_KEYS | {"arm", "estimated_gpu_hours"} | extra
    assert b["model_id"] == "Qwen/Qwen2.5-3B-Instruct" and b["completion_format"] == "qwen_proxy"


def test_qwen_model_keys_identical_across_configs() -> None:
    cfgs = [
        load_config(CONFIGS / f"qwen_{n}.yaml") for n in ("base", "sft", "grpo", "grpo_filtered")
    ]
    for k in MODEL_KEYS:
        assert len({str(c.get(k)) for c in cfgs}) == 1, k


def test_bfcl_server_command_per_model() -> None:
    q = vllm_command(load_config(CONFIGS / "qwen_base.yaml"), None, 8765)
    assert q[q.index("--tool-call-parser") + 1] == "hermes"
    assert "--tokenizer-mode" not in q and q[q.index("--generation-config") + 1] == "vllm"
    assert "--limit-mm-per-prompt" not in q
    m = vllm_command(load_config(CONFIGS / "base.yaml"), None, 8765)
    assert m[m.index("--tool-call-parser") + 1] == "mistral"
    assert m[m.index("--tokenizer-mode") + 1] == "mistral" and "--generation-config" not in m
