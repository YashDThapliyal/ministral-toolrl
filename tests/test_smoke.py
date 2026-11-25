"""Tests for the Phase 06 smoke-test tooling (no GPU, no network)."""

from __future__ import annotations

import json
import os
import sys
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import make_colab_bundle  # noqa: E402
import smoke_gate  # noqa: E402
import smoke_steps  # noqa: E402

SECRET = "hf_SECRET_VALUE_THAT_MUST_NOT_LEAK"


def test_load_secrets_sets_env_and_never_prints(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("WANDB_API_KEY", raising=False)
    (tmp_path / "hf_token").write_text(SECRET + "\n")
    (tmp_path / "wandb_api_key").write_text("   ")
    assert smoke_steps.load_secrets(tmp_path) == ["HF_TOKEN"]
    assert os.environ["HF_TOKEN"] == SECRET and "WANDB_API_KEY" not in os.environ
    assert smoke_steps.load_secrets(tmp_path / "missing") == []
    out = capsys.readouterr()
    assert SECRET not in out.out + out.err


def test_write_json_is_atomic(tmp_path: Path) -> None:
    smoke_steps.write_json(tmp_path / "a" / "x.json", {"k": 1})
    assert json.loads((tmp_path / "a" / "x.json").read_text()) == {"k": 1}
    assert not list((tmp_path / "a").glob("*.tmp"))


def _write_outputs(out: Path, parse_rate: float, rewards: list[float], n_items: int = 100) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "load.json").write_text(
        json.dumps(
            {"model_class": "M", "param_dtypes": ["torch.bfloat16"], "device": "cuda", "gpu": "L4"}
        )
    )
    (out / "format.json").write_text(json.dumps({"parse_rate": parse_rate, "n": 10}))
    metrics = {"n": n_items, "format_rate": 0.5, "exact_match_rate": 0.4, "mean_reward": 1.0}
    (out / "local_val.json").write_text(json.dumps({"n_items": n_items, "metrics": metrics}))
    grpo = out / "tiny_grpo"
    grpo.mkdir()
    rows = [{"step": i + 1, "reward": r} for i, r in enumerate(rewards)] + [{"train_runtime": 1}]
    (grpo / "metrics.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    (out / "reward_check.json").write_text(json.dumps({"gold_total": 5, "gold_not_max": []}))


def test_gate_passes_on_good_outputs(tmp_path: Path) -> None:
    _write_outputs(tmp_path, 0.8, [0.0] * 10 + [1.0] * 10 + [2.0] * 10)
    assert smoke_gate.main([str(tmp_path)]) == 0
    gate = json.loads((tmp_path / "gate.json").read_text())
    assert (
        gate["pass"] and gate["checks"]["tiny_grpo_reward_rises"]["evidence"]["slope_per_step"] > 0
    )


@pytest.mark.parametrize(
    ("parse_rate", "rewards", "n_items", "failing"),
    [
        (0.5, [0.0] * 10 + [2.0] * 20, 100, "parse_rate_over_half"),
        (0.9, [2.0] * 20 + [1.0] * 10, 100, "tiny_grpo_reward_rises"),
        (0.9, [0.0] * 5 + [2.0] * 5, 100, "tiny_grpo_reward_rises"),
        (0.9, [0.0] * 10 + [2.0] * 20, 99, "baseline_saved"),
    ],
)
def test_gate_fails(
    tmp_path: Path, parse_rate: float, rewards: list[float], n_items: int, failing: str
) -> None:
    _write_outputs(tmp_path, parse_rate, rewards, n_items)
    assert smoke_gate.main([str(tmp_path)]) == 1
    gate = json.loads((tmp_path / "gate.json").read_text())
    assert not gate["checks"][failing]["pass"]


def test_gate_requires_bf16_on_cuda(tmp_path: Path) -> None:
    _write_outputs(tmp_path, 0.9, [0.0] * 10 + [2.0] * 20)
    (tmp_path / "load.json").write_text(
        json.dumps({"param_dtypes": ["torch.float32"], "device": "cuda"})
    )
    assert smoke_gate.main([str(tmp_path)]) == 1
    assert smoke_gate.evaluate_gate(tmp_path / "nothing", dry=False)["pass"] is False


def test_slope() -> None:
    assert smoke_gate.slope([1.0, 2.0, 3.0]) == pytest.approx(1.0)
    assert smoke_gate.slope([5.0]) == 0.0


def test_bundle_contents(tmp_path: Path) -> None:
    if not (ROOT / "data" / "processed" / "train.jsonl").exists():
        pytest.skip("processed data missing; run `make data`")
    path = make_colab_bundle.build(tmp_path)
    names = set(zipfile.ZipFile(path).namelist())
    assert {"requirements.txt", "scripts/smoke_steps.py", "data/processed/val.jsonl"} <= names
    assert not any(n.endswith((".env", "hf_token", "wandb_api_key")) for n in names)
    reqs = zipfile.ZipFile(path).read("requirements.txt").decode()
    assert "transformers==" in reqs and "\ntorch==" not in "\n" + reqs and "nvidia-" not in reqs
    job = (tmp_path / "JOB.txt").read_text().splitlines()
    assert job[0].startswith("python scripts/score_examples.py") and "smoke_gate" in job[-1]
    assert all("TOKEN" not in line and "KEY" not in line for line in job)


def test_bundle_refuses_secret_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake = tmp_path / "scripts"
    fake.mkdir()
    (fake / "hf_token").write_text("x")
    monkeypatch.setattr(make_colab_bundle, "ROOT", tmp_path)
    monkeypatch.setattr(make_colab_bundle, "INCLUDE_DIRS", ("scripts",))
    monkeypatch.setattr(make_colab_bundle, "DATA_FILES", ())
    with pytest.raises(ValueError, match="secret-like"):
        make_colab_bundle.bundle_files()


def test_notebook_is_valid_json_and_has_dry_mode() -> None:
    nb = json.loads((ROOT / "notebooks" / "colab_smoke.ipynb").read_text())
    assert nb["nbformat"] == 4 and nb["metadata"]["colab"]["gpuType"] == "L4"
    source = "".join("".join(c["source"]) for c in nb["cells"])
    assert "SMOKE_DRY" in source and "bitsandbytes" not in source and "4bit" not in source
    assert "print(os.environ" not in source


def test_data_verify(tmp_path: Path) -> None:
    from src.data import verify

    (tmp_path / "a.jsonl").write_text("x")
    import hashlib

    good = {"sha256": {"a.jsonl": hashlib.sha256(b"x").hexdigest(), "b.jsonl": "0"}}
    (tmp_path / "m.json").write_text(json.dumps(good))
    assert verify.mismatches(tmp_path / "m.json", tmp_path) == ["b.jsonl"]


def test_runpod_scripts_parse_and_never_echo_keys() -> None:
    import subprocess

    for name in ("runpod_env.sh", "runpod_setup.sh", "runpod_smoke.sh"):
        path = ROOT / "scripts" / name
        assert subprocess.run(["bash", "-n", str(path)], capture_output=True).returncode == 0
        text = path.read_text()
        for key in ("HF_TOKEN", "WANDB_API_KEY"):
            assert (
                f"echo ${key}" not in text
                and f'echo "${key}' not in text
                and f"${{{key}}}" not in text
            )
        assert "set -x" not in text
