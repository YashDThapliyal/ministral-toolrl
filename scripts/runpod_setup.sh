#!/usr/bin/env bash
# Idempotent setup on a fresh RunPod pod (1x A100 80GB). Run from the repo root on the pod:
#   bash scripts/runpod_setup.sh
# SETUP_DRY=1 runs the non-GPU parts on a laptop (no driver check, no GPU group, no weights).
# Steps: GPU and driver check, uv, Python deps (with the gpu group), the BFCL env, key check
# (present/missing only), pinned checkpoint download to the volume, data regeneration checked
# against the committed manifest, import test.
set -euo pipefail
cd "$(dirname "$0")/.."
# shellcheck source=scripts/runpod_env.sh
. scripts/runpod_env.sh
DRY="${SETUP_DRY:-0}"
step() { echo; echo "== $*"; }

if [ "$DRY" != 1 ]; then
  step "GPU and driver"
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
  cuda=$(nvidia-smi | sed -n 's/.*CUDA Version: \([0-9][0-9]*\.[0-9]*\).*/\1/p' | head -1)
  echo "driver supports CUDA $cuda"
  # torch in uv.lock uses CUDA 13 wheels, which need a driver that supports CUDA >= 13.0.
  if [ -z "$cuda" ]; then
    echo "ERROR: could not read the driver's CUDA version from nvidia-smi" >&2
    exit 1
  fi
  if [ "${cuda%%.*}" -lt 13 ]; then
    echo "ERROR: this pod's driver supports CUDA $cuda; create the pod with CUDA 13.0 or newer" >&2
    exit 1
  fi
fi

step "uv"
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
uv --version

step "Python dependencies"
# On a pod, each project's .venv is a symlink to the container disk (see runpod_env.sh).
link_venv() {
  local proj="$1" target="$2"
  [ -n "${LOCAL_VENV_ROOT:-}" ] || return 0
  # A pod restart wipes the container disk, leaving the link dangling: recreate its target.
  mkdir -p "$target"
  if [ ! -L "$proj/.venv" ]; then
    # Deleting a venv on a network mount takes minutes; move it aside and delete it later.
    if [ -e "$proj/.venv" ]; then
      local old="$proj/.venv.old.$$"
      mv "$proj/.venv" "$old"
      (rm -rf "$old" >/dev/null 2>&1 &)
    fi
    ln -s "$target" "$proj/.venv"
  fi
}
link_venv . "${LOCAL_VENV_ROOT:-}/main"
link_venv envs/bfcl "${LOCAL_VENV_ROOT:-}/bfcl"
if [ "$DRY" = 1 ]; then uv sync; else uv sync --group gpu; fi
uv sync --project envs/bfcl

step "keys (present/missing only)"
uv run python -m src.common.config --check-keys

step "checkpoint (pinned revision, HF-format weights only)"
if [ "$DRY" = 1 ]; then
  echo "dry: skipping weight download"
else
  uv run python - <<'PY'
from huggingface_hub import snapshot_download

from src.common.config import load_config

cfg = load_config("configs/base.yaml")
path = snapshot_download(
    cfg["model_id"], revision=cfg["model_revision"], ignore_patterns=["consolidated.safetensors"]
)
print("checkpoint at", path)
PY
fi

step "data (checked against the committed manifest; regenerated if missing or different)"
expected=$(mktemp)
cp data/processed/manifest.json "$expected"
if ! uv run python -m src.data.verify "$expected"; then
  uv run python -m src.data.download
  uv run python -m src.data.convert
  uv run python -m src.data.split
  if ! uv run python -m src.data.verify "$expected"; then
    echo "ERROR: regenerated data does not match the committed manifest" >&2
    exit 1
  fi
fi
rm -f "$expected"

step "benchmark data (API-Bank files from the pinned ToolRL commit)"
# Evals need data/raw/benchmarks even when the processed training data already matches.
if ! ls data/raw/benchmarks/API-Bank/level-{1,2,3}-api_processed.json >/dev/null 2>&1; then
  uv run python -m src.data.download
fi
ls data/raw/benchmarks/API-Bank/level-{1,2,3}-api_processed.json

step "import test"
uv run python - <<'PY'
import peft
import torch
import transformers
import trl

print("torch", torch.__version__, "cuda", torch.cuda.is_available())
print("transformers", transformers.__version__, "trl", trl.__version__, "peft", peft.__version__)
if torch.cuda.is_available():
    print("gpu", torch.cuda.get_device_name(0))
PY
if [ "$DRY" != 1 ]; then uv run python -c "import vllm; print('vllm', vllm.__version__)"; fi
echo; echo "setup complete"
