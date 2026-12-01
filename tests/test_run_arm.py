"""Tests for the Phase 07 run tooling: cost log and budget guard, resume, HF upload naming,
and run_arm.sh argument handling (no GPU, no network)."""

from __future__ import annotations

import csv
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import cost_log  # noqa: E402
import upload_hf  # noqa: E402

from src.train.common import latest_checkpoint  # noqa: E402

HEADER = cost_log.COLUMNS


def write_log(path: Path, usd_values: list[float]) -> Path:
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=HEADER)
        w.writeheader()
        for i, usd in enumerate(usd_values):
            w.writerow({**{c: "" for c in HEADER}, "job": f"run{i}", "usd": usd})
    return path


# ------------------------------------------------------------------ cost log and budget guard


def test_total_usd_sums_rows_and_ignores_blanks(tmp_path: Path) -> None:
    log = write_log(tmp_path / "c.csv", [4.11, 6.5])
    with log.open("a") as f:
        f.write(",,07,partial,,,,,,,,no usd yet\n")
    assert cost_log.total_usd(log) == pytest.approx(10.61)
    assert cost_log.total_usd(tmp_path / "missing.csv") == 0.0


def test_estimate_uses_config_hours_rate_and_margin() -> None:
    cfg = {"estimated_gpu_hours": 3.0}
    assert cost_log.estimate_usd(cfg, usd_per_hour=2.0) == pytest.approx(3.0 * 2.0 * 1.3)
    with pytest.raises(ValueError, match="estimated_gpu_hours"):
        cost_log.estimate_usd({}, usd_per_hour=2.0)


def test_budget_guard_blocks_run_that_would_exceed_max(tmp_path: Path) -> None:
    log = write_log(tmp_path / "c.csv", [50.0])
    ok, msg = cost_log.check_budget(log, estimate=10.01, max_usd=60.0)
    assert not ok and "BLOCKED" in msg and "50.00" in msg and "60.00" in msg
    ok, _ = cost_log.check_budget(log, estimate=9.99, max_usd=60.0)
    assert ok


def test_budget_guard_cli_exit_codes(tmp_path: Path) -> None:
    log = write_log(tmp_path / "c.csv", [55.0])
    env = {**os.environ, "MAX_USD": "60", "GPU_USD_PER_HOUR": "2.19"}
    cmd = [sys.executable, str(ROOT / "scripts" / "cost_log.py"), "check", "--log", str(log)]
    blocked = subprocess.run([*cmd, "--config", "configs/grpo.yaml"], cwd=ROOT, env=env,
                             capture_output=True, text=True)  # fmt: skip
    assert blocked.returncode == 3 and "BLOCKED" in blocked.stdout
    free = subprocess.run([*cmd, "--config", "configs/dev_tiny.yaml"], cwd=ROOT, env=env,
                          capture_output=True, text=True)  # fmt: skip
    assert free.returncode == 0, free.stdout + free.stderr


def test_append_row_computes_hours_and_usd(tmp_path: Path) -> None:
    log = tmp_path / "c.csv"
    cost_log.append_row(
        log,
        start="2026-11-25T08:00:00Z",
        end="2026-11-25T10:30:00Z",
        phase="07",
        job="run_arm",
        arm="grpo",
        seed="1",
        pod_id="pod",
        gpu_type="A100",
        usd_per_hour=2.0,
        notes="",
    )
    rows = list(csv.DictReader(log.open()))
    assert rows[0]["gpu_hours"] == "2.500" and rows[0]["usd"] == "5.00"
    assert list(rows[0]) == HEADER


def test_arm_configs_all_carry_an_estimate() -> None:
    from src.common.config import load_config

    for arm in ("base", "sft", "grpo", "sft_grpo", "grpo_binary"):
        assert load_config(ROOT / "configs" / f"{arm}.yaml")["estimated_gpu_hours"] > 0


# ------------------------------------------------------------------ resume


def test_latest_checkpoint_picks_highest_complete(tmp_path: Path) -> None:
    for step, complete in ((5, True), (10, True), (15, False)):
        d = tmp_path / f"checkpoint-{step}"
        d.mkdir()
        if complete:
            (d / "trainer_state.json").write_text("{}")
    (tmp_path / "README.md").write_text("x")
    assert latest_checkpoint(tmp_path) == tmp_path / "checkpoint-10"
    assert latest_checkpoint(tmp_path / "none") is None


@pytest.mark.parametrize("module", ["src.train.sft", "src.train.grpo"])
def test_trainers_accept_resume_flag(module: str) -> None:
    out = subprocess.run([sys.executable, "-m", module, "--help"], cwd=ROOT,
                         capture_output=True, text=True)  # fmt: skip
    assert out.returncode == 0 and "--resume" in out.stdout


# ------------------------------------------------------------------ HF upload


def test_repo_id_uses_prefix_or_username() -> None:
    assert upload_hf.repo_id("grpo_seed0", prefix="org", user="me") == (
        "org/ministral-3b-toolrl-grpo-seed0"
    )
    assert upload_hf.repo_id("sft_grpo_seed2", prefix="", user="me") == (
        "me/ministral-3b-toolrl-sft-grpo-seed2"
    )


def test_upload_plan_lists_adapter_and_results(tmp_path: Path) -> None:
    run = tmp_path / "grpo_seed0"
    (run / "adapter").mkdir(parents=True)
    (run / "adapter" / "adapter_config.json").write_text("{}")
    (run / "adapter" / "training_args.bin").write_text("x")
    for name in ("local_val.json", "bfcl.json", "metrics.jsonl", "config.yaml"):
        (run / name).write_text("{}")
    (run / "tb").mkdir()
    (run / "tb" / "events.out.tfevents.1").write_text("x")
    plan = upload_hf.upload_plan(run)
    targets = {dest for _, dest in plan}
    assert "adapter_config.json" in targets and "training_args.bin" not in targets
    assert {"results/local_val.json", "results/bfcl.json", "results/metrics.jsonl"} <= targets
    assert "results/tb/events.out.tfevents.1" in targets
    with pytest.raises(FileNotFoundError):
        upload_hf.upload_plan(tmp_path / "missing_seed0")


# ------------------------------------------------------------------ run_arm.sh arguments


def run_arm(*args: str, env: dict | None = None) -> subprocess.CompletedProcess:
    cmd = ["bash", str(ROOT / "scripts" / "run_arm.sh"), *args]
    full_env = {**os.environ, **(env or {})}
    return subprocess.run(cmd, cwd=ROOT, env=full_env, capture_output=True, text=True)


def test_run_arm_rejects_bad_arguments() -> None:
    assert run_arm().returncode == 2
    assert run_arm("nope", "0").returncode == 2
    assert run_arm("grpo", "x").returncode == 2
    assert run_arm("grpo", "01").returncode == 2  # run name would not match the trainer's seed


def test_run_arm_on_a_pod_requires_explicit_rate_and_cap(tmp_path: Path) -> None:
    log = write_log(tmp_path / "c.csv", [])
    env = {"COST_LOG": str(log), "RUNPOD_POD_ID": "pod123", "GPU_USD_PER_HOUR": "", "MAX_USD": "60"}
    out = run_arm("grpo", "7", env=env)
    assert out.returncode == 2 and "GPU_USD_PER_HOUR" in out.stderr


def test_run_arm_budget_guard_blocks_before_any_work(tmp_path: Path) -> None:
    log = write_log(tmp_path / "c.csv", [59.0])
    env = {"COST_LOG": str(log), "MAX_USD": "60", "GPU_USD_PER_HOUR": "2.19"}
    out = run_arm("grpo", "7", env=env)
    assert out.returncode == 3, out.stdout + out.stderr
    assert "BLOCKED" in out.stdout and not (ROOT / "results" / "grpo_seed7").exists()


def test_run_arm_sft_grpo_requires_sft_adapter(tmp_path: Path) -> None:
    log = write_log(tmp_path / "c.csv", [])
    out = run_arm("sft_grpo", "9", env={"COST_LOG": str(log), "MAX_USD": "1000"})
    assert out.returncode == 2 and "sft_seed9/adapter" in out.stderr


def test_merge_adds_only_new_rows(tmp_path: Path) -> None:
    mac, pod = tmp_path / "mac.csv", tmp_path / "pod.csv"
    for log, rows in ((mac, [("a", 1.0)]), (pod, [("a", 1.0), ("b", 2.5)])):
        for job, usd in rows:
            start = f"2026-11-25T0{len(job)}:00:00Z"
            end = "2026-11-25T09:00:00Z"
            cost_log.append_row(log, start=start, end=end, usd_per_hour=usd, job=job, arm=job)
    assert cost_log.merge(mac, pod) == 1
    assert cost_log.merge(mac, pod) == 0
    assert [r["job"] for r in cost_log.read_rows(mac)] == ["a", "b"]


def test_overhead_is_session_minus_run_rows(tmp_path: Path) -> None:
    log = tmp_path / "c.csv"
    cost_log.append_row(log, start="2026-11-25T08:00:00Z", end="2026-11-25T10:00:00Z",
                        usd_per_hour=2.0, job="run_arm", arm="grpo", pod_id="p")  # fmt: skip
    cost_log.append_row(log, start="2026-11-25T08:30:00Z", end="2026-11-25T09:00:00Z",
                        usd_per_hour=2.0, job="run_arm", arm="sft", pod_id="other")  # fmt: skip
    hours = cost_log.overhead_hours(log, "p", "2026-11-25T07:30:00Z", "2026-11-25T10:15:00Z")
    assert hours == pytest.approx(0.75)


def test_upload_refuses_existing_public_repo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import types

    run = tmp_path / "results" / "grpo_seed0"
    (run / "adapter").mkdir(parents=True)
    (run / "adapter" / "adapter_config.json").write_text("{}")
    commits: list = []
    api = types.SimpleNamespace(
        whoami=lambda: {"name": "u"},
        create_repo=lambda *a, **k: None,
        repo_info=lambda repo: types.SimpleNamespace(private=False),
        create_commit=lambda *a, **k: commits.append(a),
    )
    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "HfApi", lambda: api)
    monkeypatch.setattr(upload_hf, "ROOT", tmp_path)
    assert upload_hf.upload("grpo_seed0", dry=False) == 1 and not commits


def test_model_card_uses_result_files_and_is_uploaded_as_readme(tmp_path: Path) -> None:
    import json

    import model_card

    run = tmp_path / "grpo_seed3"
    (run / "adapter").mkdir(parents=True)
    (run / "adapter" / "adapter_config.json").write_text("{}")
    metrics = {"overall_acc": 61.5, "normalized_overall_acc": 66.0,
               "levels": {lv: {"acc": 50.0} for lv in ("lv1", "lv2", "lv3")}}  # fmt: skip
    (run / "apibank.json").write_text(json.dumps({"metrics": metrics}))
    (run / "train_summary.json").write_text(
        json.dumps({"global_steps": 819, "train_prompts": 3276})
    )
    text = model_card.card(run)
    assert "| API-Bank, strict (597 items) | 61.50 |" in text and "TBD" in text
    assert "seed 3" in text and "Steps: 819" in text
    (run / "MODEL_CARD.md").write_text(text)
    assert (run / "MODEL_CARD.md", "README.md") in upload_hf.upload_plan(run)


def test_qwen_repo_ids_and_run_arm_accepts_qwen_arms(tmp_path: Path) -> None:
    assert upload_hf.repo_id("qwen_sft_seed0", prefix="", user="me") == (
        "me/qwen2.5-3b-toolrl-sft-seed0"
    )
    assert upload_hf.repo_id("qwen_grpo_filtered_seed0", prefix="o", user="me") == (
        "o/qwen2.5-3b-toolrl-grpo-filtered-seed0"
    )
    filtered = ROOT / "data" / "processed" / "train_filtered_qwen.jsonl"
    if filtered.exists():
        pytest.skip("Qwen filtered data exists in this checkout")
    log = write_log(tmp_path / "c.csv", [])
    out = run_arm("qwen_grpo_filtered", "0", env={"COST_LOG": str(log), "MAX_USD": "1000"})
    assert out.returncode == 2 and "train_filtered_qwen.jsonl" in out.stderr


def test_model_card_license_metadata() -> None:
    import model_card

    assert model_card.license_lines("apache-2.0", "m/x") == ["license: apache-2.0"]
    lines = model_card.license_lines("qwen-research", "Qwen/Qwen2.5-3B-Instruct")
    assert lines[0] == "license: other" and lines[1] == "license_name: qwen-research"
    assert lines[2].endswith("Qwen/Qwen2.5-3B-Instruct/blob/main/LICENSE")


def write_qwen_run(run: Path) -> None:
    """A minimal Qwen run directory whose config snapshot names the qwen-research license."""
    (run / "adapter").mkdir(parents=True)
    (run / "adapter" / "adapter_config.json").write_text("{}")
    (run / "config.yaml").write_text(
        "model_id: Qwen/Qwen2.5-3B-Instruct\nmodel_license: qwen-research\n"
    )


def test_upload_plan_ships_license_and_notice_for_qwen_research(tmp_path: Path) -> None:
    run = tmp_path / "qwen_sft_seed0"
    write_qwen_run(run)
    targets = {dest for _, dest in upload_hf.upload_plan(run)}
    assert {"LICENSE", "NOTICE"} <= targets


def test_upload_plan_adds_no_license_files_for_apache_runs(tmp_path: Path) -> None:
    run = tmp_path / "sft_seed0"
    (run / "adapter").mkdir(parents=True)
    (run / "adapter" / "adapter_config.json").write_text("{}")
    (run / "config.yaml").write_text("model_id: mistralai/x\n")
    targets = {dest for _, dest in upload_hf.upload_plan(run)}
    assert not {"LICENSE", "NOTICE"} & targets


def test_qwen_license_files_carry_required_text() -> None:
    notice = (ROOT / "licenses" / "qwen-research" / "NOTICE").read_text()
    assert "Qwen is licensed under the Qwen RESEARCH LICENSE AGREEMENT" in notice
    agreement = (ROOT / "licenses" / "qwen-research" / "LICENSE").read_text()
    assert "Qwen RESEARCH LICENSE AGREEMENT" in agreement and "Redistribution" in agreement


def test_model_card_qwen_license_section(tmp_path: Path) -> None:
    import model_card

    run = tmp_path / "qwen_sft_seed0"
    write_qwen_run(run)
    text = model_card.card(run)
    assert "Built with Qwen" in text
    assert "non-commercial" in text.lower()
    assert "Qwen is licensed under the Qwen RESEARCH LICENSE AGREEMENT" in text


def test_model_card_apache_has_no_qwen_section(tmp_path: Path) -> None:
    import model_card

    run = tmp_path / "sft_seed0"
    (run / "adapter").mkdir(parents=True)
    (run / "adapter" / "adapter_config.json").write_text("{}")
    assert "Built with Qwen" not in model_card.card(run)


def test_upload_plan_uses_model_card_not_peft_readme(tmp_path: Path) -> None:
    run = tmp_path / "sft_seed0"
    (run / "adapter").mkdir(parents=True)
    (run / "adapter" / "adapter_config.json").write_text("{}")
    (run / "adapter" / "README.md").write_text("More Information Needed")
    (run / "MODEL_CARD.md").write_text("card")
    readmes = [src for src, dest in upload_hf.upload_plan(run) if dest == "README.md"]
    assert readmes == [run / "MODEL_CARD.md"]


def test_model_card_links_repo_post_and_curves(tmp_path: Path) -> None:
    import model_card

    run = tmp_path / "sft_seed1"
    (run / "adapter").mkdir(parents=True)
    (run / "adapter" / "adapter_config.json").write_text("{}")
    text = model_card.card(run)
    assert "https://github.com/YashDThapliyal/ministral-toolrl" in text
    assert "https://yashdthapliyal.com/blog/ministral-toolrl.html" in text
    assert "accessToken=" in text
