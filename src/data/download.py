"""Download ToolRL's rlla_4k data (GitHub) and the ToolACE release (Hugging Face) into data/raw/.

ToolACE is used only to label which rlla_4k records come from ToolACE (see convert.infer_source).

Usage: uv run python -m src.data.download [--commit SHA] [--out data/raw]
The commit used and a SHA-256 of every file are written to data/raw/SOURCE.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import urllib.request
from collections.abc import Callable
from pathlib import Path

from src.common.config import REPO_ROOT

TOOLRL_REPO = "qiancheng0/ToolRL"
TOOLRL_COMMIT = "8cee13ec0ca72f0461da372a93a6fd8140dbb840"
FILES: tuple[str, ...] = (
    "dataset/rlla_4k/train.parquet",
    "dataset/rlla_4k/test.parquet",
    "dataset/rlla_4k_raw/rlla.py",
    "dataset/rlla_4k_raw/rlla_rl.json",
    "dataset/rlla_4k_raw/rlla_sft.json",
    "benchmarks/API-Bank/level-1-api_processed.json",
    "benchmarks/API-Bank/level-2-api_processed.json",
    "benchmarks/API-Bank/level-3-api_processed.json",
)
DEFAULT_OUT = REPO_ROOT / "data" / "raw"
TOOLACE_REPO = "Team-ACE/ToolACE"
TOOLACE_REVISION = "6bda777c88d21e5a204703c1ee45597a8fa4f734"
TOOLACE_FILE = "data.json"
TIMEOUT_S = 120

Fetcher = Callable[[str], bytes]


def raw_url(path: str, commit: str = TOOLRL_COMMIT, repo: str = TOOLRL_REPO) -> str:
    """Return the raw.githubusercontent.com URL for a file at a pinned commit."""
    return f"https://raw.githubusercontent.com/{repo}/{commit}/{path}"


def http_fetch(url: str) -> bytes:
    """Fetch a URL and return its bytes; raises on HTTP errors."""
    with urllib.request.urlopen(url, timeout=TIMEOUT_S) as resp:  # noqa: S310 (fixed https host)
        return resp.read()


def download(
    out_dir: Path = DEFAULT_OUT,
    commit: str = TOOLRL_COMMIT,
    fetch: Fetcher = http_fetch,
    files: tuple[str, ...] = FILES,
) -> dict[str, object]:
    """Download every file into out_dir (keeping repo-relative paths) and write SOURCE.json."""
    hashes: dict[str, str] = {}
    for rel in files:
        data = fetch(raw_url(rel, commit))
        if not data:
            raise RuntimeError(f"empty download for {rel}")
        dest = out_dir / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
        hashes[rel] = hashlib.sha256(data).hexdigest()
    source = {"repo": TOOLRL_REPO, "commit": commit, "sha256": hashes}
    (out_dir / "SOURCE.json").write_text(json.dumps(source, indent=2) + "\n")
    return source


def download_toolace(out_dir: Path = DEFAULT_OUT, revision: str = TOOLACE_REVISION) -> dict:
    """Fetch Team-ACE/ToolACE data.json (Apache-2.0, public) at a pinned revision."""
    from huggingface_hub import hf_hub_download

    dest = out_dir / "toolace"
    path = Path(
        hf_hub_download(
            TOOLACE_REPO, TOOLACE_FILE, repo_type="dataset", revision=revision, local_dir=dest
        )
    )
    source = {
        "repo": TOOLACE_REPO,
        "revision": revision,
        "sha256": {TOOLACE_FILE: hashlib.sha256(path.read_bytes()).hexdigest()},
    }
    (dest / "SOURCE.json").write_text(json.dumps(source, indent=2) + "\n")
    return source


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--commit", default=TOOLRL_COMMIT)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)
    source = download(args.out, args.commit)
    print(f"downloaded {len(source['sha256'])} files from {TOOLRL_REPO}@{args.commit[:10]}")
    download_toolace(args.out)
    print(f"downloaded {TOOLACE_REPO}/{TOOLACE_FILE}@{TOOLACE_REVISION[:10]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
