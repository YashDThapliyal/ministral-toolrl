"""Build the Colab job bundle: code, configs, processed data and a pinned requirements.txt.

Usage: uv run python scripts/make_colab_bundle.py OUT_DIR
Writes OUT_DIR/bundle.zip and OUT_DIR/JOB.txt. Never includes secrets, .env, raw data, results or
checkpoints. requirements.txt pins every package to uv.lock except torch and the CUDA wheels,
which stay as Colab ships them (all libraries here need only torch>=2.6).
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INCLUDE_DIRS = ("src", "scripts", "configs")
DATA_FILES = (
    "data/processed/train.jsonl",
    "data/processed/val.jsonl",
    "data/processed/sft_train.jsonl",
    "data/processed/sft_val.jsonl",
    "data/processed/manifest.json",
)
SKIP_PREFIXES = ("torch", "nvidia-", "triton", "cuda-", "vllm", "xformers", "flashinfer")
FORBIDDEN = (".env", "hf_token", "wandb_api_key", ".netrc")

JOB_LINES = (
    "python scripts/score_examples.py --out results/colab_smoke/reward_check.json",
    "python scripts/smoke_steps.py ministral --out results/colab_smoke --secrets-dir /content",
    "python scripts/smoke_steps.py tiny --out results/colab_smoke --secrets-dir /content",
    "python scripts/smoke_gate.py results/colab_smoke",
)


def requirements() -> str:
    """Pinned runtime requirements from uv.lock, without torch and CUDA wheels."""
    out = subprocess.run(
        [
            "uv",
            "export",
            "--no-dev",
            "--no-hashes",
            "--no-emit-project",
            "--no-header",
            "--no-annotate",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    keep = [
        line
        for line in out.splitlines()
        if line.strip()
        and not line.lstrip().startswith("#")
        and not line.lower().startswith(SKIP_PREFIXES)
    ]
    return "\n".join(keep) + "\n"


def bundle_files() -> list[Path]:
    """Repo files that go into the bundle."""
    files: list[Path] = []
    for d in INCLUDE_DIRS:
        files += [p for p in (ROOT / d).rglob("*") if p.is_file() and "__pycache__" not in p.parts]
    files += [ROOT / f for f in DATA_FILES]
    missing = [str(f) for f in files if not f.exists()]
    if missing:
        raise FileNotFoundError(f"missing (run `make data`): {missing}")
    bad = [str(f) for f in files if f.name in FORBIDDEN]
    if bad:
        raise ValueError(f"refusing to bundle secret-like files: {bad}")
    return files


def build(out_dir: Path) -> Path:
    """Write bundle.zip and JOB.txt into out_dir."""
    out_dir.mkdir(parents=True, exist_ok=True)
    zip_path = out_dir / "bundle.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in bundle_files():
            zf.write(f, f.relative_to(ROOT).as_posix())
        zf.writestr("requirements.txt", requirements())
    (out_dir / "JOB.txt").write_text("\n".join(JOB_LINES) + "\n")
    return zip_path


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out_dir", type=Path)
    args = parser.parse_args(argv)
    path = build(args.out_dir)
    print(f"wrote {path} ({path.stat().st_size / 1e6:.1f} MB) and {args.out_dir / 'JOB.txt'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
