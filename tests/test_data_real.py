"""Checks on the real processed data. Skipped when `make data` has not been run."""

import json
import re
from collections import Counter
from pathlib import Path

import pytest

from src.data.convert import read_jsonl
from src.data.schema import validate_tool

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
pytestmark = pytest.mark.skipif(
    not (PROC / "train.jsonl").exists(), reason="processed data missing; run `make data`"
)
NAME_RE = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")


@pytest.fixture(scope="module")
def splits() -> dict[str, list[dict]]:
    return {s: read_jsonl(PROC / f"{s}.jsonl") for s in ("train", "val")}


def test_no_id_in_both_splits(splits: dict) -> None:
    assert not {r["id"] for r in splits["train"]} & {r["id"] for r in splits["val"]}


def test_every_record_is_valid(splits: dict) -> None:
    for rows in splits.values():
        for r in rows:
            assert set(r) >= {"id", "source", "messages", "tools", "gold_calls", "gold_response"}
            assert r["source"] in ("toolace", "xlam", "hammer")
            names = set()
            for t in r["tools"]:
                validate_tool(t)
                assert NAME_RE.match(t["function"]["name"])
                names.add(t["function"]["name"])
            for c in r["gold_calls"]:
                assert isinstance(c["arguments"], dict)
                assert c["name"] in names
            assert bool(r["gold_calls"]) != bool(r["gold_response"])
            assert r["messages"][0]["role"] == "system"
            assert r["messages"][-1]["role"] in ("user", "tool")


def test_val_fraction_per_source(splits: dict) -> None:
    tr = Counter(r["source"] for r in splits["train"])
    va = Counter(r["source"] for r in splits["val"])
    for source in tr:
        frac = va[source] / (tr[source] + va[source])
        assert 0.08 <= frac <= 0.12, (source, frac)


def test_manifest_matches_files(splits: dict) -> None:
    import hashlib

    manifest = json.loads((PROC / "manifest.json").read_text())
    for name, digest in manifest["sha256"].items():
        assert hashlib.sha256((PROC / name).read_bytes()).hexdigest() == digest
    assert manifest["totals"] == {k: len(v) for k, v in splits.items()}
