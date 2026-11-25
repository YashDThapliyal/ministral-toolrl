"""BFCL generate + evaluate against an OpenAI-compatible server. Runs inside envs/bfcl.

This file imports only the standard library and `bfcl_eval`, because BFCL lives in its own uv
environment (its numpy pin conflicts with the training stack). Invoke it through
`src/eval/bfcl.py`, or directly:

  uv run --project envs/bfcl python src/eval/bfcl_runner.py \
      --project-root results/RUN/bfcl --base-url http://127.0.0.1:8000/v1 \
      --served-model base --categories single_turn [--limit N]

Serving: vLLM's OpenAI server with the Mistral tool parser
(`--tokenizer-mode mistral --tool-call-parser mistral --enable-auto-tool-choice`); BFCL queries
it with its OpenAI chat-completions function-calling handler. BFCL's own local Mistral handler
targets the older JSON-array tool-call format and does not match Ministral 3's tokenizer v13.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

REGISTRY_NAME = "ministral-toolrl-FC"
DISPLAY_NAME = "Ministral-3-3B ToolRL FC (vLLM mistral parser)"
TABLES = ("non_live", "live")
ERROR_PREFIX = "Error during inference"


def _set_env(args: argparse.Namespace) -> None:
    os.environ["BFCL_PROJECT_ROOT"] = str(args.project_root.resolve())
    os.environ["OPENAI_BASE_URL"] = args.base_url
    # Always a dummy value: a real key from the shell must never be sent to --base-url.
    os.environ["OPENAI_API_KEY"] = "EMPTY"


def _register(served_model: str) -> None:
    from bfcl_eval.constants.model_config import MODEL_CONFIG_MAPPING, ModelConfig
    from bfcl_eval.model_handler.api_inference.openai_completion import OpenAICompletionsHandler

    MODEL_CONFIG_MAPPING[REGISTRY_NAME] = ModelConfig(
        model_name=served_model,
        display_name=DISPLAY_NAME,
        url="https://huggingface.co/mistralai/Ministral-3-3B-Instruct-2512-BF16",
        org="Mistral AI",
        license="apache-2.0",
        model_handler=OpenAICompletionsHandler,
        is_fc_model=True,
        underscore_to_dot=True,
    )


def _write_id_subset(categories: list[str], limit: int, root: Path) -> None:
    from bfcl_eval.constants.category_mapping import TEST_COLLECTION_MAPPING
    from bfcl_eval.utils import load_dataset_entry

    expanded: list[str] = []
    for cat in categories:
        expanded.extend(TEST_COLLECTION_MAPPING.get(cat, [cat]))
    ids = {cat: [e["id"] for e in load_dataset_entry(cat)[:limit]] for cat in expanded}
    (root / "test_case_ids_to_generate.json").write_text(json.dumps(ids, indent=2))


def _collect_scores(root: Path) -> dict[str, dict]:
    """Per-category {accuracy, correct_count, total_count} from BFCL score files."""
    scores: dict[str, dict] = {}
    for path in sorted((root / "score").rglob("*_score.json")):
        with path.open() as f:
            header = json.loads(f.readline())
        cat = path.name.removeprefix("BFCL_v4_").removesuffix("_score.json")
        scores[cat] = {k: header.get(k) for k in ("accuracy", "correct_count", "total_count")}
    return scores


def _count_errors(root: Path) -> dict[str, dict[str, int]]:
    """Per category: generated entries and entries whose inference raised (BFCL stores the
    exception text as the result and would otherwise score it like a normal answer)."""
    counts: dict[str, dict[str, int]] = {}
    for path in sorted((root / "result").rglob("*_result.json")):
        cat = path.name.removeprefix("BFCL_v4_").removesuffix("_result.json")
        total = errors = 0
        with path.open() as f:
            for line in f:
                if not line.strip():
                    continue
                total += 1
                result = json.loads(line).get("result")
                errors += isinstance(result, str) and result.startswith(ERROR_PREFIX)
        counts[cat] = {"generated": total, "inference_errors": errors}
    return counts


def _collect_tables(root: Path) -> dict[str, dict[str, str]]:
    """BFCL's own summary rows (data_non_live.csv, data_live.csv) for this model."""
    tables: dict[str, dict[str, str]] = {}
    for name in TABLES:
        path = root / "score" / f"data_{name}.csv"
        if not path.exists():
            continue
        with path.open(newline="") as f:
            for row in csv.DictReader(f):
                if row.get("Model") == DISPLAY_NAME:
                    tables[name] = {k: v for k, v in row.items() if k not in ("Rank", "Model")}
    return tables


def main(argv: list[str] | None = None) -> int:
    """Run generation and evaluation; print a JSON summary on the last stdout line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--served-model", required=True)
    parser.add_argument("--categories", default="single_turn")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--num-threads", type=int, default=8)
    parser.add_argument(
        "--max-error-rate",
        type=float,
        default=0.0,
        help="fail if more than this share of requests raised during inference",
    )
    args = parser.parse_args(argv)
    args.project_root.mkdir(parents=True, exist_ok=True)
    _set_env(args)
    _register(args.served_model)

    from bfcl_eval._llm_response_generation import main as generation_main
    from bfcl_eval.eval_checker.eval_runner import main as evaluation_main

    categories = [c.strip() for c in args.categories.split(",") if c.strip()]
    if args.limit:
        _write_id_subset(categories, args.limit, args.project_root)
    generation_main(
        SimpleNamespace(
            model=[REGISTRY_NAME],
            test_category=categories,
            temperature=args.temperature,
            include_input_log=False,
            exclude_state_log=True,
            num_gpus=1,
            num_threads=args.num_threads,
            gpu_memory_utilization=0.9,
            backend="vllm",
            skip_server_setup=True,
            local_model_path=None,
            result_dir=None,
            allow_overwrite=True,
            run_ids=bool(args.limit),
            enable_lora=False,
            max_lora_rank=None,
            lora_modules=None,
        )
    )
    evaluation_main([REGISTRY_NAME], categories, None, None, bool(args.limit))
    from importlib.metadata import version

    summary = {
        "bfcl_version": version("bfcl-eval"),
        "categories": categories,
        "limit": args.limit,
        "served_model": args.served_model,
        "scores": _collect_scores(args.project_root),
        "bfcl_tables": _collect_tables(args.project_root),
        "inference_errors": _count_errors(args.project_root),
    }
    sys.stdout.write("\nBFCL_SUMMARY " + json.dumps(summary) + "\n")
    generated = sum(v["generated"] for v in summary["inference_errors"].values())
    errors = sum(v["inference_errors"] for v in summary["inference_errors"].values())
    if generated == 0 or errors > args.max_error_rate * generated:
        sys.stderr.write(f"BFCL: {errors} of {generated} requests failed during inference\n")
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
