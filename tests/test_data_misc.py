"""Tests for src.data.download and src.data.overlap."""

import hashlib
import json
from pathlib import Path

import pytest

from src.data import download, overlap


def test_raw_url_pins_commit() -> None:
    url = download.raw_url("dataset/x.json", commit="abc")
    assert url == "https://raw.githubusercontent.com/qiancheng0/ToolRL/abc/dataset/x.json"


def test_download_writes_files_and_source(tmp_path: Path) -> None:
    fetched: list[str] = []

    def fake_fetch(url: str) -> bytes:
        fetched.append(url)
        return url.encode()

    src = download.download(tmp_path, "c0ffee", fake_fetch, ("a/b.json", "c.py"))
    assert (tmp_path / "a" / "b.json").read_bytes() == download.raw_url(
        "a/b.json", "c0ffee"
    ).encode()
    meta = json.loads((tmp_path / "SOURCE.json").read_text())
    assert meta["commit"] == "c0ffee"
    assert meta["sha256"]["c.py"] == hashlib.sha256(fetched[1].encode()).hexdigest()
    assert src == meta


def test_download_rejects_empty(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError):
        download.download(tmp_path, "c", lambda _u: b"", ("x",))


def test_normalize_query() -> None:
    assert (
        overlap.normalize_query("  What's the Weather,  in Café?! ") == "what s the weather in cafe"
    )


def test_normalize_name() -> None:
    assert overlap.normalize_name("math.Factorial") == overlap.normalize_name("math_factorial")


def _record(rid: str, query: str, names: list[str], name_map: dict | None = None) -> dict:
    return {
        "id": rid,
        "messages": [{"role": "system", "content": "s"}, {"role": "user", "content": query}],
        "tools": [{"type": "function", "function": {"name": n}} for n in names],
        "name_map": name_map or {},
    }


def test_count_overlap_exact_name_and_query() -> None:
    recs = [
        _record(
            "r1",
            "Find the factorial of 5.",
            ["math_factorial"],
            {"math_factorial": "math.factorial"},
        ),
        _record("r2", "Other query", ["other"]),
    ]
    items = [
        overlap.BenchItem("bfcl", "1", "find the FACTORIAL of 5", ("math.factorial",)),
        overlap.BenchItem("bfcl", "2", "Find the factorial of 5.", ("unrelated",)),
        overlap.BenchItem("apibank", "3", "Other query", ("nope",)),
    ]
    n, hits = overlap.count_overlap(recs, items)
    assert n == 1
    assert hits == [("bfcl:1", "r1")]
