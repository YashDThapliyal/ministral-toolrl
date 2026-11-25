"""Tests for the pass-rate scoring and filter (src/train/score_prompts.py) and the queue's
budget helpers (no GPU, no network)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from src.eval.backends import Generation, vllm_generation
from src.reward.parse import parse_completion
from src.train.score_prompts import filter_records, keep, prompt_stats, summarize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import cost_log  # noqa: E402

GOLD = [{"name": "f", "arguments": {"x": 1}}]
RIGHT = '[TOOL_CALLS]f[ARGS]{"x": 1}'
WRONG = '[TOOL_CALLS]f[ARGS]{"x": 2}'


class TextParser:
    """Parses generations whose `ids` hold one text string (stands in for the token parser)."""

    def parse(self, ids):  # noqa: ANN001, ANN201
        return parse_completion(ids[0])


def gens(*texts: str) -> list[Generation]:
    return [Generation(ids=(t,), finished=True) for t in texts]


def test_prompt_stats_pass_rate_and_spread() -> None:
    out = prompt_stats(GOLD, gens(RIGHT, RIGHT, WRONG, "no call"), TextParser())
    assert out["k"] == 4 and out["passes"] == 2 and out["pass_rate"] == 0.5
    assert out["reward_std"] > 0 and out["format_rate"] == 0.75
    same = prompt_stats(GOLD, gens(RIGHT, RIGHT), TextParser())
    assert same["pass_rate"] == 1.0 and same["reward_std"] == 0
    with pytest.raises(ValueError):
        prompt_stats(GOLD, [], TextParser())


def test_keep_bounds_are_inclusive() -> None:
    rates = [0.0, 0.125, 0.5, 0.875, 1.0]
    assert [keep({"pass_rate": r}, 0.125, 0.875) for r in rates] == [False, True, True, True, False]


def test_filter_records_keeps_order_and_requires_scores() -> None:
    records = [{"id": i} for i in "abcd"]
    scores = [{"id": i, "pass_rate": r} for i, r in zip("dcba", (0.5, 1.0, 0.25, 0.0), strict=True)]
    assert [r["id"] for r in filter_records(records, scores, 0.125, 0.875)] == ["b", "d"]
    with pytest.raises(ValueError, match="no score"):
        filter_records(records, scores[:2], 0.125, 0.875)


def test_summarize_counts_all_pass_all_fail_mixed() -> None:
    rows = [
        {"passes": 8, "pass_rate": 1.0, "reward_std": 0.0},
        {"passes": 0, "pass_rate": 0.0, "reward_std": 0.5},
        {"passes": 3, "pass_rate": 0.375, "reward_std": 1.0},
    ]
    s = summarize(rows, k=8)
    assert (s["all_pass"], s["all_fail"], s["mixed"], s["zero_reward_std"]) == (1, 1, 1, 1)
    assert s["passes_histogram"]["3"] == 1 and len(s["passes_histogram"]) == 9


def test_vllm_generation_appends_dropped_eos() -> None:
    class Out:
        def __init__(self, ids: list[int], reason: str) -> None:
            self.token_ids, self.finish_reason = ids, reason

    assert vllm_generation(Out([5, 6], "stop"), eos_id=2) == Generation((5, 6, 2), True)
    assert vllm_generation(Out([5, 2], "stop"), eos_id=2) == Generation((5, 2), True)
    assert vllm_generation(Out([5, 6], "length"), eos_id=2) == Generation((5, 6), False)


def test_effective_cap_subtracts_unlogged_session_time(tmp_path: Path) -> None:
    log = tmp_path / "c.csv"
    cost_log.append_row(log, start="2026-11-26T01:00:00Z", end="2026-11-26T02:00:00Z",
                        usd_per_hour=1.5, job="score_prompts", arm="base", pod_id="p")  # fmt: skip
    cost_log.append_row(log, start="2026-11-26T02:00:00Z", end="2026-11-26T03:00:00Z",
                        usd_per_hour=1.5, job="run_arm", arm="sft", pod_id="p")  # fmt: skip
    # Session 00:30 to 03:30 = 3 h, of which 2 h are logged rows: 1 h unlogged at $1.50.
    cap = cost_log.effective_cap(log, 47.0, 1.5, "p", "2026-11-26T00:30:00Z",
                                 "2026-11-26T03:30:00Z", reserve=0.5)  # fmt: skip
    assert cap == pytest.approx(47.0 - 1.5 - 0.5)


def test_run_arm_grpo_filtered_requires_filtered_data(tmp_path: Path) -> None:
    filtered = ROOT / "data" / "processed" / "train_filtered.jsonl"
    if filtered.exists():
        pytest.skip("filtered data exists in this checkout")
    log = tmp_path / "c.csv"
    cost_log.append_row(log, start="2026-11-26T00:00:00Z", end="2026-11-26T00:00:00Z",
                        usd_per_hour=1.0, job="x")  # fmt: skip
    out = subprocess.run(
        ["bash", str(ROOT / "scripts" / "run_arm.sh"), "grpo_filtered", "0"],
        cwd=ROOT,
        env={
            "PATH": "/usr/bin:/bin:" + str(Path(sys.executable).parent),
            "COST_LOG": str(log),
            "MAX_USD": "100",
            "HOME": str(tmp_path),
        },  # fmt: skip
        capture_output=True,
        text=True,
    )
    assert out.returncode == 2 and "train_filtered.jsonl" in out.stderr


def test_grpo_filtered_config_only_changes_the_prompt_set() -> None:
    from src.common.config import load_config

    a = load_config(ROOT / "configs" / "grpo.yaml")
    b = load_config(ROOT / "configs" / "grpo_filtered.yaml")
    changed = {k for k in set(a) | set(b) if a.get(k) != b.get(k)}
    assert changed == {"arm", "train_data", "estimated_gpu_hours"}
    assert json.dumps(a["grpo"], sort_keys=True) == json.dumps(b["grpo"], sort_keys=True)


def test_score_and_filter_cli_with_stub_sampler(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import src.train.score_prompts as sp
    from src.common.config import REPO_ROOT

    if not (REPO_ROOT / "data" / "processed" / "train.jsonl").exists():
        pytest.skip("processed training data is not in this checkout")

    def stub(cfg, adapter, prompts, k, eos_id):  # noqa: ANN001, ANN202
        return [[Generation(ids=(1,), finished=True)] * k for _ in prompts]

    class Parser:
        def __init__(self) -> None:
            self.n = 0

        def parse(self, ids):  # noqa: ANN001, ANN201
            self.n += 1
            return parse_completion(RIGHT if self.n % 2 else "text")

    monkeypatch.setattr(sp, "sample_transformers", stub)
    monkeypatch.setattr(sp, "completion_parser", lambda tok, cfg: Parser())
    out = tmp_path / "scores"
    assert sp.main(["score", "--config", "configs/dev_tiny.yaml", "--out", str(out),
                    "--backend", "transformers", "--limit", "3", "--k", "2"]) == 0  # fmt: skip
    rows = [json.loads(x) for x in (out / sp.SCORES_FILE).read_text().splitlines()]
    assert len(rows) == 3 and all(r["k"] == 2 for r in rows)
    assert json.loads((out / sp.SUMMARY_FILE).read_text())["n_prompts"] == 3
    train3 = tmp_path / "train3.jsonl"
    lines = (REPO_ROOT / "data" / "processed" / "train.jsonl").read_text().splitlines()[:3]
    train3.write_text("\n".join(lines) + "\n")
    kept = tmp_path / "kept.jsonl"
    assert sp.main(["filter", "--scores", str(out), "--train-data", str(train3),
                    "--low", "0", "--high", "1", "--out", str(kept)]) == 0  # fmt: skip
    assert json.loads((out / "filter.json").read_text())["n_kept"] == 3
    with pytest.raises(SystemExit):
        sp.main(["filter", "--scores", str(out), "--low", "0.9", "--high", "0.1"])
