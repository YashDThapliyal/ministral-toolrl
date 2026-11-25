"""Tests for src.common.config: YAML loading, .env handling, and key checks."""

import subprocess
import sys
from pathlib import Path

import pytest

from src.common import config

FAKE_SECRET = "hf_THIS_SHOULD_NEVER_BE_PRINTED_123"


def test_load_yaml_returns_dict(tmp_path: Path) -> None:
    p = tmp_path / "c.yaml"
    p.write_text("model_id: foo/bar\nlr: 0.0001\n")
    cfg = config.load_config(p)
    assert cfg == {"model_id": "foo/bar", "lr": 0.0001}


def test_load_yaml_with_overrides_does_not_mutate(tmp_path: Path) -> None:
    p = tmp_path / "c.yaml"
    p.write_text("seed: 0\nlr: 0.1\n")
    base = config.load_config(p)
    merged = config.apply_overrides(base, {"seed": 2})
    assert merged["seed"] == 2
    assert base["seed"] == 0


def test_load_config_inherits_from_parent(tmp_path: Path) -> None:
    (tmp_path / "parent.yaml").write_text("a: 1\nb: 2\n")
    (tmp_path / "child.yaml").write_text("inherit: parent.yaml\nb: 3\n")
    cfg = config.load_config(tmp_path / "child.yaml")
    assert cfg == {"a": 1, "b": 3}


def test_load_config_rejects_non_mapping(tmp_path: Path) -> None:
    p = tmp_path / "bad.yaml"
    p.write_text("- 1\n- 2\n")
    with pytest.raises(ValueError):
        config.load_config(p)


def test_key_status_reports_present_and_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HF_TOKEN", FAKE_SECRET)
    monkeypatch.delenv("WANDB_API_KEY", raising=False)
    status = config.key_status()
    assert status == {"HF_TOKEN": "present", "WANDB_API_KEY": "missing"}


def test_empty_key_counts_as_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HF_TOKEN", "")
    assert config.key_status()["HF_TOKEN"] == "missing"


def test_check_keys_never_prints_value(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("HF_TOKEN", FAKE_SECRET)
    monkeypatch.setenv("WANDB_API_KEY", FAKE_SECRET)
    config.check_keys()
    out = capsys.readouterr()
    assert FAKE_SECRET not in out.out
    assert FAKE_SECRET not in out.err
    assert "HF_TOKEN: present" in out.out


def test_cli_check_keys_never_prints_value() -> None:
    env = {"HF_TOKEN": FAKE_SECRET, "PATH": "/usr/bin:/bin"}
    proc = subprocess.run(
        [sys.executable, "-m", "src.common.config", "--check-keys"],
        capture_output=True,
        text=True,
        env=env,
        cwd=Path(__file__).resolve().parent.parent,
        check=True,
    )
    assert FAKE_SECRET not in proc.stdout + proc.stderr
    assert "HF_TOKEN: present" in proc.stdout
    assert "WANDB_API_KEY: missing" in proc.stdout


def test_load_env_does_not_override(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("MAX_USD=999\nLOGGER=local\n")
    monkeypatch.setenv("MAX_USD", "60")
    monkeypatch.delenv("LOGGER", raising=False)
    config.load_env(env_file)
    import os

    assert os.environ["MAX_USD"] == "60"
    assert os.environ["LOGGER"] == "local"


def test_settings_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    for k in ("MAX_USD", "GPU_USD_PER_HOUR", "LOGGER", "WANDB_PROJECT", "HF_REPO_PREFIX"):
        monkeypatch.delenv(k, raising=False)
    s = config.settings()
    assert s.max_usd == 60.0
    assert s.gpu_usd_per_hour == 1.39
    assert s.logger == "both"
    assert s.wandb_project == "ministral-toolrl"
    assert s.hf_repo_prefix == ""


def test_settings_rejects_bad_logger(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LOGGER", "stdout")
    with pytest.raises(ValueError):
        config.settings()


def test_repo_configs_all_have_model_id() -> None:
    cfg_dir = Path(__file__).resolve().parent.parent / "configs"
    files = sorted(cfg_dir.glob("*.yaml"))
    assert files, "no configs found"
    for f in files:
        cfg = config.load_config(f)
        assert cfg.get("model_id"), f"{f.name} missing model_id"


def test_inherit_deep_merges_nested_blocks(tmp_path: Path) -> None:
    (tmp_path / "parent.yaml").write_text("grpo:\n  lr: 0.1\n  beta: 0.0\nlora:\n  r: 32\n")
    (tmp_path / "child.yaml").write_text("inherit: parent.yaml\ngrpo:\n  lr: 0.5\n")
    cfg = config.load_config(tmp_path / "child.yaml")
    assert cfg == {"grpo": {"lr": 0.5, "beta": 0.0}, "lora": {"r": 32}}


def test_deep_merge_does_not_mutate_inputs() -> None:
    base = {"grpo": {"lr": 0.1, "beta": 0.0}}
    merged = config.apply_overrides(base, {"grpo": {"lr": 0.5}})
    assert base == {"grpo": {"lr": 0.1, "beta": 0.0}}
    assert merged["grpo"] == {"lr": 0.5, "beta": 0.0}
