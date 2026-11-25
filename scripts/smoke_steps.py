"""Phase 06 GPU smoke test steps (RunPod A100), resumable; each step skips outputs that exist.

Usage (from the repo root):
  python scripts/smoke_steps.py ministral --out results/runpod_smoke [--dry]
  python scripts/smoke_steps.py tiny --out results/runpod_smoke [--dry]
(normally run through scripts/runpod_smoke.sh)

`ministral`: load Ministral 3 3B in BF16 exactly as on RunPod (load.json), greedy outputs on 10
val prompts with the parse rate (format.json), and the baseline local val eval on 100 items
(local_val.json, local_val_predictions.jsonl).
`tiny`: proxy-model eval on 40 val items before and after a 30-step GRPO run on 20 prompts
(tiny_pre/, tiny_post/, tiny_grpo/ with metrics.jsonl and reward_curve.png).
`--dry` runs the same code on the Mac CPU with the proxy model and tiny limits.

Secrets: HF_TOKEN and WANDB_API_KEY come from the environment (on RunPod, the pod's variables).
Optionally, `--secrets-dir DIR` with files `hf_token` / `wandb_api_key` loads them into this
process's environment instead. Values are never printed, logged or written anywhere.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.common.config import load_config  # noqa: E402
from src.data.convert import read_jsonl  # noqa: E402

VAL = ROOT / "data" / "processed" / "val.jsonl"
SECRET_FILES = {"hf_token": "HF_TOKEN", "wandb_api_key": "WANDB_API_KEY"}

FULL = {"format_n": 10, "baseline_n": 100, "max_new": 512, "tiny_eval_n": 40, "tiny_limit": 20}
DRY = {"format_n": 3, "baseline_n": 4, "max_new": 32, "tiny_eval_n": 4, "tiny_limit": 4}


def load_secrets(secrets_dir: Path) -> list[str]:
    """Export secret files into os.environ; return the variable names set (never values)."""
    loaded = []
    for filename, var in SECRET_FILES.items():
        path = secrets_dir / filename
        if path.is_file():
            value = path.read_text().strip()
            if value:
                os.environ[var] = value
                loaded.append(var)
    return loaded


def write_json(path: Path, data: dict[str, Any]) -> None:
    """Write JSON atomically (temp file then rename), so a lost VM never leaves half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(path)


def log(msg: str) -> None:
    """Progress line (the guard treats silence as a stall)."""
    print(f"[smoke {time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------- ministral step


def load_step(cfg: dict[str, Any], out: Path, device: str) -> Any:
    """Load the model and record how it loaded (load.json is rewritten every time)."""
    import torch

    from src.common.modeling import load_model

    start = time.time()
    model = load_model(cfg, None, device=device)
    params = sum(p.numel() for p in model.parameters())
    dtypes = sorted({str(p.dtype) for p in model.parameters()})
    info = {
        "model_id": cfg["model_id"],
        "model_revision": cfg.get("model_revision"),
        "model_class": type(model).__name__,
        "parameters": params,
        "param_dtypes": dtypes,
        "device": device,
        "load_seconds": round(time.time() - start, 1),
        "torch": torch.__version__,
    }
    if device == "cuda":
        info["gpu"] = torch.cuda.get_device_name(0)
        info["gpu_memory_allocated_gb"] = round(torch.cuda.memory_allocated() / 1e9, 2)
    write_json(out / "load.json", info)
    log(f"loaded {params / 1e9:.3f}B params {dtypes} on {device}")
    return model


def format_step(
    cfg: dict[str, Any], tok: Any, backend: Any, out: Path, n: int, max_new: int
) -> None:
    """Greedy outputs on the first n val prompts and the share that parse."""
    from src.common.modeling import prompt_ids
    from src.eval.scoring import Parser

    path = out / "format.json"
    if path.exists():
        log("format.json exists, skipping")
        return
    records = read_jsonl(VAL)[:n]
    parser = Parser(tok, cfg)
    gens = backend.generate([prompt_ids(tok, r["messages"], r["tools"]) for r in records], max_new)
    rows = []
    for rec, gen in zip(records, gens, strict=True):
        parsed = parser.parse(gen)
        rows.append(
            {
                "id": rec["id"],
                "completion": parser.decode(gen),
                "parsed": parsed.ok,
                "kind": parsed.kind,
                "parse_error": parsed.error,
                "expected": "calls" if rec["gold_calls"] else "text",
            }
        )
    parse_rate = sum(r["parsed"] for r in rows) / len(rows)
    kind_rate = sum(r["kind"] == r["expected"] for r in rows) / len(rows)
    write_json(
        path,
        {
            "n": len(rows),
            "parse_rate": parse_rate,
            "expected_kind_rate": kind_rate,
            "outputs": rows,
        },
    )
    log(f"format check: parse rate {parse_rate:.2f} on {len(rows)} prompts")


def baseline_step(
    cfg: dict[str, Any], tok: Any, backend: Any, out: Path, n: int, max_new: int
) -> None:
    """Local val eval on the first n val items (same code as src.eval.local)."""
    from src.eval.local import evaluate, write_outputs

    if (out / "local_val.json").exists():
        log("local_val.json exists, skipping")
        return
    records = read_jsonl(VAL)[:n]
    summary, rows = evaluate(records, tok, backend, max_new, cfg)
    meta = {
        "run_name": "smoke_base",
        "model_id": cfg["model_id"],
        "model_revision": cfg.get("model_revision"),
        "adapter": None,
        "backend": "transformers",
        "max_new_tokens": max_new,
        "decoding": "greedy",
        "n_items": len(rows),
    }
    write_outputs(out, "local_val", summary, meta, rows)
    log(f"baseline: format {summary['format_rate']:.2f} exact {summary['exact_match_rate']:.2f}")


def ministral(args: argparse.Namespace, limits: dict[str, int]) -> None:
    """Load, format check and baseline in one process (the model loads once)."""
    from src.common.modeling import load_tokenizer
    from src.eval.backends import TransformersBackend

    cfg = load_config(ROOT / ("configs/dev_tiny.yaml" if args.dry else "configs/smoke.yaml"))
    if (args.out / "format.json").exists() and (args.out / "local_val.json").exists():
        log("ministral step already complete")
        return
    device = "cpu" if args.dry else "cuda"
    tok = load_tokenizer(cfg)
    model = load_step(cfg, args.out, device)
    backend = TransformersBackend(
        model, tok.eos_token_id, getattr(tok, "pad_token_id", None), cfg.get("eval_batch_size", 1)
    )
    format_step(cfg, tok, backend, args.out, limits["format_n"], limits["max_new"])
    baseline_step(cfg, tok, backend, args.out, limits["baseline_n"], limits["max_new"])


# ---------------------------------------------------------------- tiny GRPO step


def run(cmd: list[str]) -> None:
    """Run a child process from the repo root; raise on failure."""
    log("$ " + " ".join(cmd))
    subprocess.run(cmd, cwd=ROOT, check=True)


def tiny(args: argparse.Namespace, limits: dict[str, int]) -> None:
    """Proxy eval before GRPO, GRPO for 30 steps, proxy eval after, reward curve."""
    config = "configs/dev_tiny.yaml" if args.dry else "configs/smoke_tiny.yaml"
    rel = (
        args.out.relative_to(ROOT / "results")
        if args.out.is_absolute()
        else Path(*args.out.parts[1:])
    )
    py = sys.executable
    n, max_new = str(limits["tiny_eval_n"]), "128" if not args.dry else "32"
    run_dir = args.out / "tiny_grpo"
    evals = {"tiny_pre": None, "tiny_post": str(run_dir / "adapter")}
    if not (args.out / "tiny_pre" / "local_val.json").exists():
        run([py, "-m", "src.eval.local", "--config", config, "--run-name", str(rel / "tiny_pre"),
             "--backend", "transformers", "--limit", n, "--max-new-tokens", max_new])  # fmt: skip
    if not (run_dir / "adapter" / "adapter_config.json").exists():
        steps = ["--max-steps", "2"] if args.dry else []
        run([py, "-m", "src.train.grpo", "--config", config, "--seed", "0", "--limit",
             str(limits["tiny_limit"]), "--run-name", str(rel / "tiny_grpo"), *steps])  # fmt: skip
    if not (args.out / "tiny_post" / "local_val.json").exists():
        run([py, "-m", "src.eval.local", "--config", config, "--run-name", str(rel / "tiny_post"),
             "--backend", "transformers", "--limit", n, "--max-new-tokens", max_new,
             "--adapter", evals["tiny_post"]])  # fmt: skip
    run([py, "scripts/plot_run.py", str(run_dir)])


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["ministral", "tiny"])
    parser.add_argument("--out", type=Path, default=Path("results/runpod_smoke"))
    parser.add_argument("--dry", action="store_true", help="CPU, proxy model, tiny limits")
    parser.add_argument("--secrets-dir", type=Path, default=None)
    args = parser.parse_args(argv)
    args.out = args.out if args.out.is_absolute() else ROOT / args.out
    args.out.mkdir(parents=True, exist_ok=True)
    if args.secrets_dir is not None:
        log(f"secrets loaded from files: {load_secrets(args.secrets_dir) or 'none'}")
    from src.common.config import key_status

    log(f"keys: {key_status()}")
    os.environ.setdefault("WANDB_SILENT", "true")
    limits = DRY if args.dry else FULL
    {"ministral": ministral, "tiny": tiny}[args.step](args, limits)
    log(f"step {args.step} done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
