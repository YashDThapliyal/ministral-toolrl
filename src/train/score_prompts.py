"""Score every training prompt with a starting policy, then filter prompts by pass rate.

`score` samples k completions per training prompt with GRPO's sampling settings (temperature,
max completion length from the config's `grpo` block; top-p 1, no top-k) and scores each with
the training reward and parser (a completion cut off before EOS is a format failure, as in
training). Per prompt it records the pass rate (share of samples with binary reward 1, i.e. an
exact match after normalization) and the fine-grained reward mean and spread.

`filter` keeps the training records whose pass rate lies in [low, high], in their original
order, for the `grpo_filtered` arm. With k = 8, [0.125, 0.875] keeps prompts with at least one
passing and at least one failing sample.

Usage:
  uv run python -m src.train.score_prompts score --config configs/grpo.yaml \
      --out results/prompt_scores_base [--adapter PATH] [--k 8] [--limit N] [--backend vllm]
  uv run python -m src.train.score_prompts filter --scores results/prompt_scores_base \
      --low 0.125 --high 0.875 --out data/processed/train_filtered.jsonl
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from src.common.config import REPO_ROOT, load_config, load_env
from src.data.convert import read_jsonl
from src.eval.backends import Generation
from src.reward.reward import CompletionParser, completion_parser, load_gold, score

log = logging.getLogger(__name__)

SCORES_FILE = "pass_rates.jsonl"
SUMMARY_FILE = "summary.json"


def prompt_stats(
    gold: list[dict[str, Any]], gens: Sequence[Generation], parser: CompletionParser
) -> dict:
    """Pass rate and reward spread of one prompt's samples under the training reward."""
    if not gens:
        raise ValueError("no samples for prompt")
    results = [score(parser.parse(list(g.ids)), gold) for g in gens]
    totals = [r.total for r in results]
    return {
        "k": len(gens),
        "passes": int(sum(r.binary for r in results)),
        "pass_rate": float(np.mean([r.binary for r in results])),
        "reward_mean": round(float(np.mean(totals)), 4),
        "reward_std": round(float(np.std(totals)), 4),
        "format_rate": float(np.mean([r.format for r in results])),
        "truncated": int(sum(not g.finished for g in gens)),
    }


def summarize(rows: list[dict[str, Any]], k: int) -> dict[str, Any]:
    """Distribution of pass rates and the share of prompts with zero reward spread."""
    hist = Counter(r["passes"] for r in rows)
    return {
        "n_prompts": len(rows),
        "k": k,
        "passes_histogram": {str(i): hist.get(i, 0) for i in range(k + 1)},
        "all_pass": hist.get(k, 0),
        "all_fail": hist.get(0, 0),
        "mixed": len(rows) - hist.get(k, 0) - hist.get(0, 0),
        "zero_reward_std": sum(r["reward_std"] == 0 for r in rows),
        "mean_pass_rate": round(float(np.mean([r["pass_rate"] for r in rows])), 4),
    }


def keep(row: dict[str, Any], low: float, high: float) -> bool:
    """True when the prompt's pass rate is inside [low, high]."""
    return low <= row["pass_rate"] <= high


def filter_records(
    records: list[dict[str, Any]], scores: list[dict[str, Any]], low: float, high: float
) -> list[dict[str, Any]]:
    """Training records whose pass rate is in [low, high], in the original order."""
    by_id = {s["id"]: s for s in scores}
    missing = [r["id"] for r in records if r["id"] not in by_id]
    if missing:
        raise ValueError(f"{len(missing)} training records have no score, e.g. {missing[:3]}")
    return [r for r in records if keep(by_id[r["id"]], low, high)]


# ------------------------------------------------------------------ sampling backends


def sample_vllm(
    cfg: dict[str, Any], adapter: str | None, prompts: list[list[int]], k: int, eos_id: int | None
) -> list[list[Generation]]:
    """k samples per prompt with vLLM at the config's GRPO sampling settings."""
    from vllm import LLM, SamplingParams, TokensPrompt

    from src.eval.backends import vllm_engine_kwargs, vllm_generation

    g = cfg["grpo"]
    llm = LLM(**vllm_engine_kwargs(cfg, adapter))
    params = SamplingParams(
        n=k,
        temperature=g.get("temperature", 1.0),
        top_p=1.0,
        max_tokens=g["max_completion_length"],
        skip_special_tokens=False,
        seed=cfg.get("seed", 0),
    )
    lora = None
    if adapter:
        from vllm.lora.request import LoRARequest

        lora = LoRARequest("adapter", 1, adapter)
    outs = llm.generate(
        [TokensPrompt(prompt_token_ids=p) for p in prompts], params, lora_request=lora
    )
    return [[vllm_generation(o, eos_id) for o in r.outputs] for r in outs]


def sample_transformers(
    cfg: dict[str, Any], adapter: str | None, prompts: list[list[int]], k: int, eos_id: int | None
) -> list[list[Generation]]:
    """k samples per prompt with transformers (CPU proxy checks only)."""
    import torch

    from src.common.modeling import load_model
    from src.eval.backends import trim_at_eos

    torch.manual_seed(cfg.get("seed", 0))
    model = load_model(cfg, adapter, device="cpu")
    g = cfg["grpo"]
    out: list[list[Generation]] = []
    for p in prompts:
        ids = torch.tensor([p])
        gen = model.generate(
            ids,
            attention_mask=torch.ones_like(ids),
            do_sample=True,
            temperature=g.get("temperature", 1.0),
            top_p=1.0,
            top_k=0,
            max_new_tokens=g["max_completion_length"],
            num_return_sequences=k,
            pad_token_id=eos_id,
        )
        out.append([trim_at_eos(row[len(p) :].tolist(), eos_id) for row in gen])
    return out


# ------------------------------------------------------------------ commands


def run_score(args: argparse.Namespace) -> int:
    """Sample, score and write per-prompt pass rates plus a summary."""
    from src.common.modeling import load_tokenizer, prompt_ids

    load_env()
    cfg = load_config(args.config)
    tok = load_tokenizer(cfg)
    parser = completion_parser(tok, cfg)
    records = read_jsonl(REPO_ROOT / cfg["train_data"])
    records = records[: args.limit] if args.limit else records
    prompts = [prompt_ids(tok, r["messages"], r["tools"]) for r in records]
    sampler = sample_vllm if args.backend == "vllm" else sample_transformers
    start = time.time()
    gens = sampler(cfg, args.adapter, prompts, args.k, getattr(tok, "eos_token_id", None))
    rows = [
        {
            "id": r["id"],
            "source": r["source"],
            **prompt_stats(load_gold(r["gold_calls"]), g, parser),
        }
        for r, g in zip(records, gens, strict=True)
    ]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / SCORES_FILE).write_text("".join(json.dumps(r) + "\n" for r in rows))
    summary = {
        **summarize(rows, args.k),
        "config": args.config,
        "model_id": cfg["model_id"],
        "model_revision": cfg.get("model_revision"),
        "adapter": args.adapter,
        "backend": args.backend,
        "temperature": cfg["grpo"].get("temperature", 1.0),
        "max_completion_length": cfg["grpo"]["max_completion_length"],
        "train_data": cfg["train_data"],
        "wall_clock_s": round(time.time() - start, 1),
    }
    (out / SUMMARY_FILE).write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: summary[k] for k in ("n_prompts", "all_pass", "all_fail", "mixed")}))
    return 0


def run_filter(args: argparse.Namespace) -> int:
    """Write the filtered training set and record which prompts were kept."""
    if not 0.0 <= args.low <= args.high <= 1.0:
        raise SystemExit("need 0 <= low <= high <= 1")
    scores_dir = Path(args.scores)
    scores = read_jsonl(scores_dir / SCORES_FILE)
    records = read_jsonl(REPO_ROOT / args.train_data)
    kept = filter_records(records, scores, args.low, args.high)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in kept))
    info = {
        "low": args.low,
        "high": args.high,
        "train_data": args.train_data,
        "n_train": len(records),
        "n_kept": len(kept),
        "kept_by_source": dict(Counter(r["source"] for r in kept)),
        "kept_no_call": sum(len(load_gold(r["gold_calls"])) == 0 for r in kept),
        "out": args.out,
        "kept_ids": [r["id"] for r in kept],
    }
    (scores_dir / "filter.json").write_text(json.dumps(info, indent=2) + "\n")
    print(f"kept {len(kept)} of {len(records)} prompts -> {out}")
    return 0


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score")
    s.add_argument("--config", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--adapter", default=None)
    s.add_argument("--k", type=int, default=8)
    s.add_argument("--limit", type=int, default=None)
    s.add_argument("--backend", choices=["vllm", "transformers"], default="vllm")
    f = sub.add_parser("filter")
    f.add_argument("--scores", required=True)
    f.add_argument("--train-data", default="data/processed/train.jsonl")
    f.add_argument("--low", type=float, default=0.125)
    f.add_argument("--high", type=float, default=0.875)
    f.add_argument("--out", default="data/processed/train_filtered.jsonl")
    args = parser.parse_args(argv)
    return run_score(args) if args.cmd == "score" else run_filter(args)


if __name__ == "__main__":
    raise SystemExit(main())
