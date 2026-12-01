"""Upload a finished run to a private Hugging Face model repo: adapter, results and logs.

Usage (from the repo root):
  python scripts/upload_hf.py <run_name> [--dry]

Repo: `<HF_REPO_PREFIX or whoami()>/ministral-3b-toolrl-<run-name-with-dashes>` (Qwen runs:
`qwen2.5-3b-toolrl-...`), created
private (made public only at release). The adapter files go to the repo root (so PEFT loads
the repo directly); eval results, metrics, config, summary, TensorBoard events and logs go
under `results/`. `training_args.bin` (a pickle) is skipped. HF_TOKEN comes from the
environment and is never printed.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.common.config import load_env, settings  # noqa: E402

REPO_STEM = "ministral-3b-toolrl"
SKIP_ADAPTER = {"training_args.bin", "README.md"}  # PEFT boilerplate; MODEL_CARD.md is the README
RESULT_FILES = (
    "config.yaml",
    "train_summary.json",
    "metrics.jsonl",
    "reward_curve.png",
    "local_val.json",
    "local_val_predictions.jsonl",
    "apibank.json",
    "apibank_predictions.jsonl",
    "bfcl.json",
)
RESULT_DIRS = ("tb", "logs")


QWEN_STEM = "qwen2.5-3b-toolrl"


def repo_id(run_name: str, prefix: str, user: str) -> str:
    """`<prefix or user>/ministral-3b-toolrl-<run-name>` with underscores as dashes; Qwen
    sanity-check runs (`qwen_<arm>_seed<N>`) go to `qwen2.5-3b-toolrl-<arm>-seed<N>`."""
    stem, name = REPO_STEM, run_name
    if run_name.startswith("qwen_"):
        stem, name = QWEN_STEM, run_name.removeprefix("qwen_")
    return f"{prefix or user}/{stem}-{name.replace('_', '-')}"


LICENSES_DIR = ROOT / "licenses"


def license_files(run_dir: Path) -> list[tuple[Path, str]]:
    """Files a base-model license requires in every redistributed copy (for example Qwen's
    agreement and NOTICE), from licenses/<model_license>/, placed at the repo root."""
    cfg_path = run_dir / "config.yaml"
    if not cfg_path.is_file():
        return []
    import yaml

    license_ = (yaml.safe_load(cfg_path.read_text()) or {}).get("model_license")
    folder = LICENSES_DIR / str(license_)
    if not license_ or not folder.is_dir():
        return []
    return [(p, p.name) for p in sorted(folder.iterdir()) if p.is_file()]


def upload_plan(run_dir: Path) -> list[tuple[Path, str]]:
    """(local file, path in repo) pairs for a run directory."""
    adapter = run_dir / "adapter"
    if not (adapter / "adapter_config.json").exists():
        raise FileNotFoundError(f"no adapter in {adapter}")
    plan = [(p, p.name) for p in sorted(adapter.iterdir()) if p.is_file()]
    plan = [(p, d) for p, d in plan if p.name not in SKIP_ADAPTER]
    if (run_dir / "MODEL_CARD.md").is_file():
        plan.append((run_dir / "MODEL_CARD.md", "README.md"))
    plan += license_files(run_dir)
    plan += [(run_dir / n, f"results/{n}") for n in RESULT_FILES if (run_dir / n).is_file()]
    for d in RESULT_DIRS:
        for p in sorted((run_dir / d).rglob("*")) if (run_dir / d).is_dir() else []:
            if p.is_file():
                plan.append((p, f"results/{p.relative_to(run_dir).as_posix()}"))
    return plan


def upload(run_name: str, dry: bool) -> int:
    """Create the private repo and upload the plan in one commit."""
    run_dir = ROOT / "results" / run_name
    plan = upload_plan(run_dir)
    if dry:
        target = repo_id(run_name, settings().hf_repo_prefix, "<hf-user>")
        print(f"dry: would upload {len(plan)} files to {target} (private)")
        return 0
    from huggingface_hub import CommitOperationAdd, HfApi

    api = HfApi()
    repo = repo_id(run_name, settings().hf_repo_prefix, api.whoami()["name"])
    api.create_repo(repo, private=True, exist_ok=True)
    # create_repo does not change an existing repo's visibility: never upload into a public one.
    if not api.repo_info(repo).private:
        print(f"ERROR: {repo} already exists and is public; not uploading", file=sys.stderr)
        return 1
    ops = [CommitOperationAdd(path_in_repo=dest, path_or_fileobj=str(src)) for src, dest in plan]
    api.create_commit(repo, operations=ops, commit_message=f"{run_name}: adapter and results")
    print(f"uploaded {len(plan)} files to {repo} (private)")
    return 0


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_name")
    parser.add_argument("--dry", action="store_true", help="print the plan, no network")
    args = parser.parse_args(argv)
    load_env()
    return upload(args.run_name, args.dry)


if __name__ == "__main__":
    raise SystemExit(main())
