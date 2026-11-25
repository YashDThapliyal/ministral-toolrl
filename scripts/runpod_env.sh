#!/usr/bin/env bash
# Shared environment for the RunPod scripts. Source it; it never prints secret values.
# - Pod variables (HF_TOKEN, WANDB_API_KEY, ...) are exported by RunPod into /etc/rp_environment,
#   which plain SSH sessions do not always load, so load it here.
# - Weights stay on /workspace (survives pod restarts); venvs and the uv cache use the container
#   disk (fast small-file access, reinstalled after a restart).
if [ -f /etc/rp_environment ]; then
  set +u
  # shellcheck disable=SC1091
  . /etc/rp_environment
  set -u
fi
if [ -d /workspace ]; then
  # Weights (few large files) live on the volume. Python environments and the uv cache (many
  # small files) live on the container disk: on network-backed /workspace mounts, importing
  # BFCL's model registry alone took 214 s.
  # Same default as the RunPod PyTorch template (/etc/rp_environment), so one weight cache.
  export HF_HOME="${HF_HOME:-/workspace/.cache/huggingface}"
  export UV_CACHE_DIR="${UV_CACHE_DIR:-/root/.cache/uv}"
  export LOCAL_VENV_ROOT="${LOCAL_VENV_ROOT:-/root/venvs}"
fi
export PATH="$HOME/.local/bin:$PATH"
export PYTHONUNBUFFERED=1
