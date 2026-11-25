"""Check processed data files against a manifest's SHA-256 hashes.

Usage: uv run python -m src.data.verify [MANIFEST]   (default data/processed/manifest.json)
Exit 0 when every listed file exists and matches, 1 otherwise (prints the mismatches).
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

from src.common.config import REPO_ROOT

PROCESSED = REPO_ROOT / "data" / "processed"


def mismatches(manifest: Path, data_dir: Path = PROCESSED) -> list[str]:
    """Files listed in the manifest that are missing or whose hash differs."""
    expected = json.loads(manifest.read_text())["sha256"]
    bad = []
    for name, digest in expected.items():
        path = data_dir / name
        if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            bad.append(name)
    return bad


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    args = argv if argv is not None else sys.argv[1:]
    manifest = Path(args[0]) if args else PROCESSED / "manifest.json"
    bad = mismatches(manifest)
    print("data matches manifest" if not bad else f"data mismatch: {bad}")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
