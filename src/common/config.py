"""Configuration loading: YAML configs, non-secret .env settings, and secret presence checks.

Secrets (HF_TOKEN, WANDB_API_KEY) are only ever read from os.environ. This module never
prints, logs, or returns their values; it reports only "present" or "missing".
"""

from __future__ import annotations

import argparse
import copy
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parents[2]
SECRET_KEYS: tuple[str, ...] = ("HF_TOKEN", "WANDB_API_KEY")
VALID_LOGGERS: tuple[str, ...] = ("both", "local")
INHERIT_KEY = "inherit"


@dataclass(frozen=True)
class Settings:
    """Non-secret runtime settings read from the environment (optionally via .env)."""

    max_usd: float
    gpu_usd_per_hour: float
    logger: str
    wandb_project: str
    hf_repo_prefix: str


def load_env(path: Path | None = None) -> None:
    """Load non-secret settings from a .env file without overriding existing env vars."""
    env_path = path if path is not None else REPO_ROOT / ".env"
    if env_path.exists():
        load_dotenv(env_path, override=False)


def _read_yaml(path: Path) -> dict[str, Any]:
    with path.open() as f:
        data = yaml.safe_load(f)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"config {path} must be a YAML mapping, got {type(data).__name__}")
    return data


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML config. An `inherit: other.yaml` key merges a parent config first."""
    path = Path(path)
    data = _read_yaml(path)
    parent_name = data.get(INHERIT_KEY)
    own = {k: v for k, v in data.items() if k != INHERIT_KEY}
    if parent_name is None:
        return own
    parent = load_config(path.parent / parent_name)
    return apply_overrides(parent, own)


def apply_overrides(cfg: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    """Return a new config with overrides deep-merged in (nested dicts merge key by key).

    Neither input is mutated. Non-dict values (including lists) are replaced wholesale.
    """
    merged = copy.deepcopy(cfg)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = apply_overrides(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def key_status() -> dict[str, str]:
    """Return {key: 'present'|'missing'} for each secret. Never returns values."""
    return {k: ("present" if os.environ.get(k) else "missing") for k in SECRET_KEYS}


def check_keys() -> dict[str, str]:
    """Print presence of each secret key (never its value) and return the status."""
    status = key_status()
    for key, state in status.items():
        print(f"{key}: {state}")
    return status


def settings() -> Settings:
    """Read non-secret settings from the environment with SPEC defaults."""
    logger = os.environ.get("LOGGER", "both").strip().lower()
    if logger not in VALID_LOGGERS:
        raise ValueError(f"LOGGER must be one of {VALID_LOGGERS}, got {logger!r}")
    return Settings(
        max_usd=float(os.environ.get("MAX_USD", "60")),
        gpu_usd_per_hour=float(os.environ.get("GPU_USD_PER_HOUR", "2.19")),
        logger=logger,
        wandb_project=os.environ.get("WANDB_PROJECT", "ministral-toolrl"),
        hf_repo_prefix=os.environ.get("HF_REPO_PREFIX", ""),
    )


def main(argv: list[str] | None = None) -> int:
    """CLI entry point: `python -m src.common.config --check-keys`."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-keys", action="store_true", help="report present/missing only")
    args = parser.parse_args(argv)
    load_env()
    if args.check_keys:
        check_keys()
    else:
        parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
