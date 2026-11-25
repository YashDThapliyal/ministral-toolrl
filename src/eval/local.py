"""Local validation eval: greedy generation on the held-out val split, scored with the reward.

Usage:
  uv run python -m src.eval.local --config configs/base.yaml --run-name base_seed0 \
      [--adapter PATH] [--model-id ID] [--backend transformers|vllm] [--limit N]

Writes results/<run_name>/local_val.json (metrics, see docs/results_schema.md) and
results/<run_name>/local_val_predictions.jsonl (one row per item).
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from src.common.config import REPO_ROOT, load_config
from src.common.modeling import load_tokenizer, prompt_ids
from src.data.convert import read_jsonl, write_jsonl
from src.eval.backends import MAX_NEW_TOKENS, Backend, make_backend
from src.eval.scoring import Parser
from src.reward.reward import score

VAL = REPO_ROOT / "data" / "processed" / "val.jsonl"
RESULTS = REPO_ROOT / "results"


def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate per-item breakdowns into rates (overall and per source)."""

    def block(items: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "n": len(items),
            "format_rate": _mean([r["format"] for r in items]),
            "exact_match_rate": _mean([r["binary"] for r in items]),
            "mean_reward": _mean([r["total"] for r in items]),
            "mean_correctness": _mean([r["correctness"] for r in items]),
            "parse_rate": _mean([float(r["parsed"]) for r in items]),
        }

    by_source: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_source[r["source"]].append(r)
    return {
        **block(rows),
        "parse_errors": dict(Counter(r["parse_error"] for r in rows if r["parse_error"])),
        "by_source": {s: block(items) for s, items in sorted(by_source.items())},
    }


def evaluate(
    records: list[dict[str, Any]],
    tokenizer: Any,
    backend: Backend,
    max_new_tokens: int = MAX_NEW_TOKENS,
    cfg: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Generate, parse and score every record. Returns (summary, prediction rows)."""
    parser = Parser(tokenizer, cfg)
    prompts = [prompt_ids(tokenizer, r["messages"], r["tools"]) for r in records]
    gens = backend.generate(prompts, max_new_tokens)
    rows: list[dict[str, Any]] = []
    for rec, gen in zip(records, gens, strict=True):
        breakdown = score(parser.parse(gen), rec["gold_calls"]).as_dict()
        rows.append(
            {
                "id": rec["id"],
                "source": rec["source"],
                "completion": parser.decode(gen),
                "finished": gen.finished,
                **breakdown,
            }
        )
    return summarize(rows), rows


def write_outputs(
    run_dir: Path, name: str, summary: dict[str, Any], meta: dict[str, Any], rows: list[dict]
) -> Path:
    """Write <name>.json (meta + summary) and <name>_predictions.jsonl into run_dir."""
    run_dir.mkdir(parents=True, exist_ok=True)
    out = run_dir / f"{name}.json"
    out.write_text(json.dumps({**meta, "metrics": summary}, indent=2) + "\n")
    write_jsonl(run_dir / f"{name}_predictions.jsonl", rows)
    return out


def common_args(parser: argparse.ArgumentParser) -> None:
    """CLI arguments shared by the eval entry points."""
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs" / "base.yaml")
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--adapter", default=None)
    parser.add_argument("--model-id", default=None, help="override the config's model_id")
    parser.add_argument("--backend", choices=["transformers", "vllm"], default="vllm")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=MAX_NEW_TOKENS)
    parser.add_argument("--results-dir", type=Path, default=RESULTS)


def resolve_config(args: argparse.Namespace) -> dict[str, Any]:
    """Load the config and apply --model-id (dropping the pinned revision if it changes)."""
    cfg = load_config(args.config)
    if args.model_id and args.model_id != cfg["model_id"]:
        cfg = {**cfg, "model_id": args.model_id, "model_revision": None}
    return cfg


def run_meta(cfg: dict[str, Any], args: argparse.Namespace, n: int) -> dict[str, Any]:
    """Provenance fields written at the top of every results file."""
    return {
        "run_name": args.run_name,
        "model_id": cfg["model_id"],
        "model_revision": cfg.get("model_revision"),
        "adapter": args.adapter,
        "backend": args.backend,
        "max_new_tokens": args.max_new_tokens,
        "decoding": "greedy",
        "n_items": n,
    }


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    common_args(parser)
    parser.add_argument("--data", type=Path, default=VAL)
    args = parser.parse_args(argv)
    cfg = resolve_config(args)
    records = read_jsonl(args.data)[: args.limit] if args.limit else read_jsonl(args.data)
    tokenizer = load_tokenizer(cfg)
    backend = make_backend(args.backend, cfg, args.adapter, tokenizer)
    summary, rows = evaluate(records, tokenizer, backend, args.max_new_tokens, cfg)
    out = write_outputs(
        args.results_dir / args.run_name, "local_val", summary, run_meta(cfg, args, len(rows)), rows
    )
    print(
        json.dumps({k: summary[k] for k in ("n", "format_rate", "exact_match_rate", "mean_reward")})
    )
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
