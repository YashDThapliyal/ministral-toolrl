"""BFCL single-turn evaluation driver (runs in the main environment).

Starts an OpenAI-compatible server, runs `src/eval/bfcl_runner.py` inside the isolated
`envs/bfcl` uv project, stops the server, and writes results/<run_name>/bfcl.json.

Servers:
- `--server vllm` (GPU): `vllm serve` with the Mistral tokenizer mode and tool parser, optional
  LoRA adapter served under the name "adapter".
- `--server fake` (Mac): scripts/fake_openai_server.py, which only exercises the wiring.
- `--server none`: use an already running server at --base-url.

Usage:
  uv run python -m src.eval.bfcl --config configs/base.yaml --run-name NAME \
      [--adapter PATH] [--server vllm|fake|none] [--limit N] [--categories single_turn]
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import time
import urllib.request
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from src.common.config import REPO_ROOT, load_config
from src.common.modeling import VLLM_IGNORE_PATTERNS, lora_rank_for

BFCL_PROJECT = REPO_ROOT / "envs" / "bfcl"
RUNNER = REPO_ROOT / "src" / "eval" / "bfcl_runner.py"
FAKE_SERVER = REPO_ROOT / "scripts" / "fake_openai_server.py"
DEFAULT_PORT = 8765
SERVER_TIMEOUT_S = 900
SUMMARY_PREFIX = "BFCL_SUMMARY "


def vllm_command(cfg: dict[str, Any], adapter: str | None, port: int) -> list[str]:
    """`vllm serve` command for the configured model (config tool parser, optional LoRA)."""
    cmd = [
        "vllm",
        "serve",
        cfg["model_id"],
        "--port",
        str(port),
        "--served-model-name",
        "base",
        "--dtype",
        cfg.get("torch_dtype", "bfloat16"),
        "--max-model-len",
        str(cfg.get("eval_max_model_len", 8192)),
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        cfg.get("vllm_tool_parser", "mistral"),
        # HF-format checkpoint, not Mistral's consolidated.safetensors (see VLLM_HF_FORMAT).
        "--load-format",
        "hf",
        "--config-format",
        "hf",
        "--ignore-patterns",
        *VLLM_IGNORE_PATTERNS,
        "--seed",
        "0",
    ]
    if cfg.get("model_revision"):
        cmd += ["--revision", cfg["model_revision"]]
    if cfg.get("model_class") == "Mistral3ForConditionalGeneration":
        cmd += ["--tokenizer-mode", "mistral"]
        cmd += ["--limit-mm-per-prompt", json.dumps({"image": 0})]
    if cfg.get("vllm_generation_config"):
        # "vllm" ignores the model repo's sampling defaults (Qwen ships repetition_penalty 1.05).
        cmd += ["--generation-config", cfg["vllm_generation_config"]]
    if adapter:
        rank = lora_rank_for(adapter, cfg)
        cmd += [
            "--enable-lora",
            "--max-lora-rank",
            str(rank),
            "--lora-modules",
            f"adapter={adapter}",
        ]
    return cmd


def port_in_use(port: int, host: str = "127.0.0.1") -> bool:
    """True if something already listens on host:port."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(1)
        return s.connect_ex((host, port)) == 0


def served_models(base_url: str) -> list[str]:
    """Model ids listed by GET /models (raises OSError if the server does not answer)."""
    with urllib.request.urlopen(f"{base_url}/models", timeout=5) as resp:  # noqa: S310 (localhost)
        return [m.get("id") for m in json.loads(resp.read()).get("data", [])]


def wait_ready(
    base_url: str, proc: subprocess.Popen | None, timeout: float, expect_model: str | None = None
) -> None:
    """Poll GET /models until the server answers and lists `expect_model`.

    Raises if the started process exits, the model is not served, or the timeout passes.
    """
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"server exited early with code {proc.returncode}")
        try:
            models = served_models(base_url)
        except (OSError, ValueError):
            time.sleep(1)
            continue
        if expect_model is not None and expect_model not in models:
            raise RuntimeError(f"server at {base_url} serves {models}, not {expect_model!r}")
        return
    raise TimeoutError(f"server at {base_url} not ready after {timeout}s")


@contextmanager
def serving(
    cmd: list[str] | None, base_url: str, log_path: Path, port: int, served: str
) -> Iterator[None]:
    """Run a server process for the duration of the block (None: use an existing server).

    A port that is already taken is an error, so a stale server is never evaluated by mistake.
    """
    if cmd is None:
        wait_ready(base_url, None, 30, expect_model=served)
        yield
        return
    if port_in_use(port):
        raise RuntimeError(f"port {port} is already in use; stop the old server or pass --port")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w") as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
        try:
            wait_ready(base_url, proc, SERVER_TIMEOUT_S, expect_model=served)
            yield
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                proc.kill()


def parse_summary(stdout: str) -> dict[str, Any]:
    """Extract the runner's JSON summary line."""
    for line in reversed(stdout.splitlines()):
        if line.startswith(SUMMARY_PREFIX):
            return json.loads(line[len(SUMMARY_PREFIX) :])
    raise RuntimeError("BFCL runner printed no summary")


def overall(scores: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Unweighted mean accuracy over categories, and the pooled accuracy over all items."""
    cats = {k: v for k, v in scores.items() if v.get("total_count")}
    correct = sum(v["correct_count"] for v in cats.values())
    total = sum(v["total_count"] for v in cats.values())
    return {
        "mean_category_accuracy": sum(v["accuracy"] for v in cats.values()) / len(cats)
        if cats
        else 0.0,
        "pooled_accuracy": correct / total if total else 0.0,
        "n_items": total,
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    """Serve, run BFCL, and return the summary."""
    cfg = load_config(args.config)
    if args.model_id and args.model_id != cfg["model_id"]:
        cfg = {**cfg, "model_id": args.model_id, "model_revision": None}
    run_dir = args.results_dir / args.run_name
    stamp = time.strftime("%Y%m%d-%H%M%S")
    project_root = run_dir / "bfcl" / stamp
    base_url = args.base_url or f"http://127.0.0.1:{args.port}/v1"
    if args.server == "vllm":
        cmd, served = (
            vllm_command(cfg, args.adapter, args.port),
            ("adapter" if args.adapter else "base"),
        )
    elif args.server == "fake":
        cmd = [sys.executable, str(FAKE_SERVER), "--port", str(args.port)]
        cmd, served = cmd + (["--fail"] if args.fake_fail else []), "fake"
    else:
        cmd, served = None, args.served_model
    runner = ["uv", "run", "--project", str(BFCL_PROJECT), "python", str(RUNNER)]
    runner += [
        "--project-root",
        str(project_root),
        "--base-url",
        base_url,
        "--served-model",
        served,
    ]
    runner += ["--categories", args.categories, "--max-error-rate", str(args.max_error_rate)]
    if args.limit:
        runner += ["--limit", str(args.limit)]
    with serving(cmd, base_url, run_dir / "bfcl_server.log", args.port, served):
        env = {k: v for k, v in os.environ.items() if k != "VIRTUAL_ENV"}
        proc = subprocess.run(runner, capture_output=True, text=True, check=False, env=env)
    (run_dir / "bfcl_runner.log").write_text(proc.stdout + proc.stderr)
    if proc.returncode != 0:
        raise RuntimeError(f"BFCL runner failed (code {proc.returncode}); see bfcl_runner.log")
    summary = parse_summary(proc.stdout)
    return {
        "run_name": args.run_name,
        "model_id": cfg["model_id"],
        "model_revision": cfg.get("model_revision"),
        "adapter": args.adapter,
        "server": args.server,
        "bfcl_dir": str(
            project_root.relative_to(REPO_ROOT)
            if project_root.is_relative_to(REPO_ROOT)
            else project_root
        ),
        **summary,
        "overall": overall(summary["scores"]),
    }


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs" / "base.yaml")
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--adapter", default=None)
    parser.add_argument("--model-id", default=None)
    parser.add_argument("--server", choices=["vllm", "fake", "none"], default="vllm")
    parser.add_argument("--served-model", default="base", help="model name for --server none")
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--categories", default="single_turn")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--results-dir", type=Path, default=REPO_ROOT / "results")
    parser.add_argument("--max-error-rate", type=float, default=0.0)
    parser.add_argument("--fake-fail", action="store_true", help="fake server answers 400 (tests)")
    args = parser.parse_args(argv)
    result = run(args)
    out = args.results_dir / args.run_name / "bfcl.json"
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["overall"]))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
