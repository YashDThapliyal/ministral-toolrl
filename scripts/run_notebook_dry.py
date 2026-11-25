"""Execute notebooks/colab_smoke.ipynb top to bottom with SMOKE_DRY=1 (Mac, CPU, proxy model).

Usage: uv run python scripts/run_notebook_dry.py [notebook]
Runs each code cell in one namespace, like a kernel would, from the repo root.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main(argv: list[str] | None = None) -> int:
    """Run every code cell; any exception fails the run."""
    path = Path(argv[0]) if argv else ROOT / "notebooks" / "colab_smoke.ipynb"
    nb = json.loads(path.read_text())
    os.environ["SMOKE_DRY"] = "1"
    os.chdir(ROOT)
    namespace: dict = {"__name__": "__main__"}
    for i, cell in enumerate(nb["cells"]):
        if cell["cell_type"] != "code":
            continue
        print(f"--- cell {i}", flush=True)
        exec(compile("".join(cell["source"]), f"{path.name}:cell{i}", "exec"), namespace)  # noqa: S102
    print("notebook dry run complete")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
