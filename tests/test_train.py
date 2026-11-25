"""Tests for training wiring (src/train), the proxy parser and the run scripts."""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from src.reward import reward as R
from src.reward.proxy import QwenProxyParser, qwen_proxy_parser, qwen_to_native
from src.train import common, data, grpo

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"

MISTRAL3_NAMES = [
    "model.vision_tower.transformer.layers.0.attention.q_proj",
    "model.vision_tower.transformer.layers.0.feed_forward.gate_proj",
    "model.multi_modal_projector.linear_1",
    "model.multi_modal_projector.patch_merger.merging_layer",
    "model.language_model.layers.0.self_attn.q_proj",
    "model.language_model.layers.0.self_attn.k_proj",
    "model.language_model.layers.0.self_attn.v_proj",
    "model.language_model.layers.0.self_attn.o_proj",
    "model.language_model.layers.0.mlp.gate_proj",
    "model.language_model.layers.0.mlp.up_proj",
    "model.language_model.layers.0.mlp.down_proj",
    "model.language_model.layers.0.self_attn",
    "model.language_model.embed_tokens",
    "lm_head",
]


# ------------------------------------------------------------------ run config


def test_make_run_names_and_seed(tmp_path: Path) -> None:
    run = common.make_run(CONFIGS / "grpo.yaml", seed=2, results_root=tmp_path, ckpt_root=tmp_path)
    assert run.name == "grpo_seed2" and run.cfg["seed"] == 2
    assert run.out_dir == tmp_path / "grpo_seed2" and run.adapter_dir.name == "adapter"


def test_make_run_formats_init_adapter_and_overrides(tmp_path: Path) -> None:
    run = common.make_run(
        CONFIGS / "sft_grpo.yaml",
        seed=1,
        overrides={"grpo": {"max_steps": 3}},
        results_root=tmp_path,
    )
    assert run.cfg["init_adapter"] == str(ROOT / "results" / "sft_seed1" / "adapter")
    assert run.cfg["grpo"]["max_steps"] == 3 and run.cfg["grpo"]["num_generations"] == 8


@pytest.mark.parametrize("name", ["sft", "grpo", "sft_grpo", "grpo_binary", "dev_tiny"])
def test_all_arm_configs_resolve(name: str) -> None:
    run = common.make_run(CONFIGS / f"{name}.yaml", seed=0)
    assert run.cfg["lora"]["r"] == 32 and run.cfg["lora"]["alpha"] == 64
    if name != "sft":
        assert run.cfg["reward"] in ("fine_grained", "binary")
    assert (run.cfg["reward"] == "binary") == (name == "grpo_binary") if name != "sft" else True


def test_spec_hyperparameters() -> None:
    g = common.make_run(CONFIGS / "grpo.yaml").cfg["grpo"]
    assert (g["num_generations"], g["temperature"], g["max_completion_length"]) == (8, 1.0, 512)
    assert (g["beta"], g["learning_rate"], g["epochs"], g["save_steps"]) == (0.0, 1e-5, 1, 50)
    assert g["use_vllm"] and g["vllm_mode"] == "colocate"
    s = common.make_run(CONFIGS / "sft.yaml").cfg["sft"]
    assert (s["epochs"], s["learning_rate"]) == (2, 1e-4)


# ------------------------------------------------------------------ LoRA targets


def test_lora_targets_exclude_vision_modules() -> None:
    cfg = common.make_run(CONFIGS / "base.yaml").cfg
    targets = common.select_lora_targets(MISTRAL3_NAMES, cfg)
    assert len(targets) == 7
    assert all(t.startswith("model.language_model.") for t in targets)
    assert not any("vision" in t or "projector" in t for t in targets)


def test_lora_targets_on_proxy_names() -> None:
    cfg = common.make_run(CONFIGS / "dev_tiny.yaml").cfg
    names = ["model.layers.0.self_attn.q_proj", "model.layers.0.mlp.down_proj", "lm_head"]
    assert common.select_lora_targets(names, cfg) == names[:2]


def test_lora_regex_without_exclusions() -> None:
    cfg = {"lora": {"target_modules": ["q_proj"], "exclude_modules": []}}
    assert common.select_lora_targets(["a.q_proj", "b.k_proj"], cfg) == ["a.q_proj"]


def test_check_lora_targets_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = common.make_run(CONFIGS / "base.yaml").cfg
    model = SimpleNamespace(named_modules=lambda: [("x.embed", None)])
    with pytest.raises(ValueError, match="matched no modules"):
        common.check_lora_targets(model, cfg)
    monkeypatch.setattr(
        common, "select_lora_targets", lambda names, c: ["model.vision_tower.q_proj"]
    )
    with pytest.raises(ValueError, match="excluded"):
        common.check_lora_targets(model, cfg)


def test_build_lora_config() -> None:
    cfg = common.make_run(CONFIGS / "base.yaml").cfg
    lc = common.build_lora_config(cfg)
    assert (lc.r, lc.lora_alpha, lc.lora_dropout) == (32, 64, 0.05)
    assert lc.target_modules == common.lora_target_regex(cfg)


def _cached_ministral_config() -> Any:
    from transformers import AutoConfig

    cfg = common.make_run(CONFIGS / "base.yaml").cfg
    try:
        return AutoConfig.from_pretrained(
            cfg["model_id"], revision=cfg["model_revision"], local_files_only=True
        )
    except OSError:
        pytest.skip("Ministral config not cached")


def test_lora_targets_on_real_ministral_architecture() -> None:
    """Build Ministral 3 on the meta device (no weights) and check the exact LoRA targets."""
    import torch
    from transformers import Mistral3ForConditionalGeneration

    config = _cached_ministral_config()
    with torch.device("meta"):
        model = Mistral3ForConditionalGeneration(config)
    cfg = common.make_run(CONFIGS / "base.yaml").cfg
    targets = common.check_lora_targets(model, cfg)
    n_layers = config.text_config.num_hidden_layers
    assert len(targets) == 7 * n_layers
    assert all(".language_model." in t for t in targets)
    vision = [n for n, _ in model.named_modules() if "vision_tower" in n and n.endswith("q_proj")]
    assert vision and not set(vision) & set(targets)


# ------------------------------------------------------------------ logging


def test_report_to(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    monkeypatch.setenv("LOGGER", "local")
    assert common.report_to({}) == ["tensorboard"]
    monkeypatch.setenv("LOGGER", "both")
    monkeypatch.setenv("WANDB_API_KEY", "dummy-not-a-real-key")
    monkeypatch.delenv("WANDB_MODE", raising=False)
    assert common.report_to({}) == ["tensorboard", "wandb"]
    monkeypatch.delenv("WANDB_API_KEY")
    with caplog.at_level(logging.WARNING):
        assert common.report_to({}) == ["tensorboard"]
    assert "WANDB_API_KEY missing" in caplog.text
    monkeypatch.setenv("WANDB_MODE", "offline")
    assert common.report_to({}) == ["tensorboard", "wandb"]


def test_configure_logging_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("WANDB_PROJECT", raising=False)
    run = common.make_run(CONFIGS / "grpo.yaml", seed=1, results_root=tmp_path)
    common.configure_logging_env(run)
    import os

    assert os.environ["TENSORBOARD_LOGGING_DIR"] == str(tmp_path / "grpo_seed1" / "tb")
    assert os.environ["WANDB_RUN_GROUP"] == "grpo"
    assert os.environ["WANDB_PROJECT"] == "ministral-toolrl"
    assert common.wandb_run_name(run) == "grpo-s1"


def test_metrics_callback_truncates_fresh_and_appends_resumed(tmp_path: Path) -> None:
    path = tmp_path / "metrics.jsonl"
    path.write_text('{"step": 9}\n')
    cb = common.make_metrics_callback(path)
    fresh = SimpleNamespace(global_step=0, is_world_process_zero=True)
    cb.on_train_begin(None, fresh, None)
    assert not path.exists()
    cb.on_log(
        None, SimpleNamespace(global_step=1, is_world_process_zero=True), None, logs={"reward": 1.5}
    )
    cb.on_log(None, SimpleNamespace(global_step=2, is_world_process_zero=True), None, logs=None)
    resumed = SimpleNamespace(global_step=5, is_world_process_zero=True)
    cb.on_train_begin(None, resumed, None)
    cb.on_log(
        None, SimpleNamespace(global_step=6, is_world_process_zero=False), None, logs={"x": 1}
    )
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert [(r["step"], r["reward"]) for r in rows] == [(1, 1.5)]


def test_config_snapshot_and_save_adapter(tmp_path: Path) -> None:
    run = common.make_run(CONFIGS / "grpo.yaml", results_root=tmp_path)
    common.write_config_snapshot(run)
    assert "model_id" in (run.out_dir / "config.yaml").read_text()

    class FakeTrainer:
        def save_model(self, path: str) -> None:
            Path(path, "adapter_model.safetensors").write_text("x")

    class FakeTok:
        def save_pretrained(self, path: str) -> None:
            raise NotImplementedError

    out = common.save_adapter(FakeTrainer(), FakeTok(), run, {"steps": 3})
    assert (out / "adapter_model.safetensors").exists()
    assert json.loads((run.out_dir / "train_summary.json").read_text()) == {"steps": 3}


# ------------------------------------------------------------------ data and GRPO wiring


def _record() -> dict:
    return {
        "id": "r",
        "source": "xlam",
        "messages": [{"role": "user", "content": "q"}],
        "tools": [
            {"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}
        ],
        "gold_calls": [{"name": "f", "arguments": {"a": [1, {"b": None}]}}],
    }


def test_grpo_rows_are_json_strings() -> None:
    (row,) = data.grpo_rows([_record()])
    assert all(isinstance(row[k], str) for k in ("prompt", "tools", "gold_calls"))
    assert json.loads(row["gold_calls"]) == _record()["gold_calls"]


def test_decode_inputs() -> None:
    rows = data.grpo_rows([_record()]) * 2
    decoded, tools = grpo.decode_inputs(rows)
    assert decoded[0]["prompt"] == [{"role": "user", "content": "q"}]
    assert tools[1][0]["function"]["name"] == "f"
    already = [{"prompt": [{"role": "user", "content": "x"}], "tools": []}]
    assert grpo.decode_inputs(already)[0][0]["prompt"][0]["content"] == "x"


class TemplateTok:
    """Renders a conversation as token ids that encode message count and tool count."""

    def __init__(self, suffix: list[int] | None = None) -> None:
        self.suffix = suffix if suffix is not None else [7, 8, 2]

    def apply_chat_template(
        self, messages: list, tools: list, add_generation_prompt: bool = False, **_: Any
    ):
        base = [1, len(tools), 3]
        has_answer = messages and messages[-1].get("role") == "assistant"
        return {"input_ids": base + (self.suffix if has_answer else [])}


def test_tool_grpo_trainer_renders_each_prompt_with_its_tools() -> None:
    cls = grpo.make_trainer_class()
    trainer = cls.__new__(cls)
    trainer.processing_class = TemplateTok()
    trainer._batch_tools = [[{"t": 1}], [{"t": 1}, {"t": 2}]]
    ids, images, extra = trainer._tokenize_prompts([[{"role": "user"}], [{"role": "user"}]])
    assert ids == [[1, 1, 3], [1, 2, 3]] and images is None and extra == {}
    trainer._batch_tools = None
    with pytest.raises(RuntimeError):
        trainer._tokenize_prompts([[{"role": "user"}]])


def test_sft_example_masks_completion_only() -> None:
    view = {
        "prompt": [{"role": "user", "content": "q"}],
        "completion": [{"role": "assistant", "content": "a"}],
        "tools": [{}],
    }
    tok = TemplateTok()
    ex = data.sft_example(view, tok, tok, max_length=100)
    assert ex == {"input_ids": [1, 1, 3, 7, 8, 2], "completion_mask": [0, 0, 0, 1, 1, 1]}
    assert data.sft_example(view, tok, tok, max_length=4) == "too_long"
    assert data.sft_example(view, tok, TemplateTok(suffix=[]), max_length=100) == "not_prefix"
    rows, skipped = data.sft_rows([view, view], tok, tok, max_length=4)
    assert rows == [] and skipped == {"too_long": 2}


def test_build_configs_for_dev_tiny(tmp_path: Path) -> None:
    from src.train import sft

    run = common.make_run(CONFIGS / "dev_tiny.yaml", results_root=tmp_path, ckpt_root=tmp_path)
    g = grpo.build_grpo_config(run)
    assert (g.num_generations, g.max_completion_length, g.beta, g.use_vllm) == (4, 64, 0.0, False)
    assert g.use_cpu and not g.remove_unused_columns and g.loss_type == "dapo"
    assert not g.log_completions  # W&B table of mixed-shape prompts crashes training
    s = sft.build_sft_config(run)
    assert s.completion_only_loss and s.max_length == 768 and s.max_steps == 5


def test_build_grpo_config_with_vllm(tmp_path: Path) -> None:
    run = common.make_run(CONFIGS / "grpo.yaml", results_root=tmp_path, ckpt_root=tmp_path)
    run = common.Run(
        cfg={**run.cfg, "bf16": False, "gradient_checkpointing": False},
        name=run.name,
        out_dir=run.out_dir,
        ckpt_dir=run.ckpt_dir,
    )
    g = grpo.build_grpo_config(run)
    assert g.use_vllm and g.vllm_mode == "colocate" and g.vllm_gpu_memory_utilization == 0.35


def test_load_train_model_merges_init_adapter(tmp_path: Path) -> None:
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import GPT2Config, GPT2LMHeadModel

    from src.train.models import load_train_model

    torch.manual_seed(0)
    base = GPT2LMHeadModel(
        GPT2Config(n_layer=1, n_head=2, n_embd=16, vocab_size=40, n_positions=32)
    )
    base.save_pretrained(tmp_path / "base")
    peft = get_peft_model(base, LoraConfig(r=2, target_modules=["c_attn"], init_lora_weights=False))
    peft.save_pretrained(tmp_path / "adapter")
    cfg = {
        "model_id": str(tmp_path / "base"),
        "model_class": "GPT2LMHeadModel",
        "torch_dtype": "float32",
        "init_adapter": str(tmp_path / "adapter"),
        "gradient_checkpointing": True,
    }
    model = load_train_model(cfg)
    assert not hasattr(model, "peft_config") and model.config.use_cache is False
    reloaded = GPT2LMHeadModel.from_pretrained(tmp_path / "base")
    w_merged = model.transformer.h[0].attn.c_attn.weight
    assert not torch.equal(w_merged, reloaded.transformer.h[0].attn.c_attn.weight)


# ------------------------------------------------------------------ proxy parser and reward wiring


def test_qwen_to_native() -> None:
    text = (
        '<tool_call>\n{"name": "f", "arguments": {"a": 1}}\n</tool_call>\n'
        '<tool_call>\n{"name": "g"}\n</tool_call>'
    )
    assert qwen_to_native(text) == '[TOOL_CALLS]f[ARGS]{"a": 1}\n[TOOL_CALLS]g[ARGS]{}'
    assert "[TOOL_CALLS]invalid[ARGS]{" in qwen_to_native("<tool_call>{oops</tool_call>")
    assert qwen_to_native("plain answer") == "plain answer"


class QwenTok:
    unk_token_id = None
    vocab = {151645: "<|im_end|>", 151643: "<|endoftext|>"}

    def __init__(self) -> None:
        self.pieces: dict[int, str] = {}

    def convert_tokens_to_ids(self, tok: str) -> int:
        return {v: k for k, v in self.vocab.items()}[tok]

    def piece(self, text: str) -> int:
        idx = 1000 + len(self.pieces)
        self.pieces[idx] = text
        return idx

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return "".join(self.pieces.get(i, self.vocab.get(i, "")) for i in ids)


def test_qwen_proxy_parser() -> None:
    tok = QwenTok()
    parser = qwen_proxy_parser(tok)
    assert parser.eos_ids == frozenset({151645, 151643})
    call = tok.piece('<tool_call>\n{"name": "f", "arguments": {"a": 1}}\n</tool_call>')
    ok = parser.parse([call, 151645])
    assert ok.kind == "calls" and ok.calls[0].arguments == {"a": 1}
    assert parser.parse([call]).error == "truncated"
    text = tok.piece("Sure. ")
    assert parser.parse([text, call, 151645]).error == "text_before_tool_call"
    leak = tok.piece("x<|im_end|>y")
    assert parser.parse([leak, 151645]).error == "unexpected_control_token"
    lenient = QwenProxyParser(decode=tok.decode, eos_ids=frozenset({151645}), require_eos=False)
    assert lenient.parse([call]).kind == "calls"


def test_completion_parser_factory() -> None:
    assert isinstance(
        R.completion_parser(QwenTok(), {"completion_format": "qwen_proxy"}), QwenProxyParser
    )
    with pytest.raises(ValueError):
        R.completion_parser(SimpleNamespace(convert_tokens_to_ids=lambda t: 0, unk_token_id=0), {})


def test_reward_funcs_log_diagnostics() -> None:
    tok = QwenTok()
    parser = qwen_proxy_parser(tok)
    good = [tok.piece('<tool_call>{"name": "f", "arguments": {}}</tool_call>'), 151645]
    cut = [tok.piece("<tool_call>{")]
    logged: dict[str, float] = {}
    fmt, cor = R.make_reward_funcs("fine_grained", parser)
    gold = json.dumps([{"name": "f", "arguments": {}}])
    out = fmt(
        completions=["", ""],
        completion_ids=[good, cut],
        gold_calls=[gold, gold],
        log_metric=logged.__setitem__,
    )
    assert out == [1.0, 0.0]
    assert logged == {
        "diag/parse_rate": 0.5,
        "diag/truncated_rate": 0.5,
        "diag/exact_match_rate": 0.5,
        "diag/mean_pred_calls": 0.5,
    }
    assert cor(completions=["", ""], completion_ids=[good, cut], gold_calls=[gold, gold]) == [
        3.0,
        -3.0,
    ]


# ------------------------------------------------------------------ scripts


def _metrics_file(path: Path) -> None:
    common_keys = ("completions/clipped_ratio", "diag/truncated_rate", "completions/mean_length")
    rows = [
        {"step": 1, "reward": -1.0, "rewards/format_reward/mean": 0.5, "diag/parse_rate": 0.5,
         **dict(zip(common_keys, (0.5, 0.5, 40), strict=True))},
        {"step": 2, "reward": 2.0, "rewards/format_reward/mean": 1.0, "diag/parse_rate": 1.0,
         **dict(zip(common_keys, (0.0, 0.0, 20), strict=True))},
        {"step": 2, "train_runtime": 3.0},
    ]  # fmt: skip
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")


def test_plot_run(tmp_path: Path) -> None:
    sys.path.insert(0, str(ROOT / "scripts"))
    import plot_run

    _metrics_file(tmp_path / "metrics.jsonl")
    assert plot_run.main([str(tmp_path)]) == 0
    assert (tmp_path / "reward_curve.png").stat().st_size > 0
    sft_dir = tmp_path / "sft"
    sft_dir.mkdir()
    (sft_dir / "metrics.jsonl").write_text('{"step": 1, "loss": 1.0}\n')
    assert plot_run.main([str(sft_dir)]) == 0
    assert plot_run.main([str(tmp_path / "missing")]) == 1


def test_check_generation_length(tmp_path: Path) -> None:
    sys.path.insert(0, str(ROOT / "scripts"))
    import check_generation_length as cgl

    _metrics_file(tmp_path / "metrics.jsonl")
    preds = [
        {"finished": True, "format": 1.0, "parse_error": None},
        {"finished": False, "format": 0.0, "parse_error": "truncated"},
    ]
    (tmp_path / "local_val_predictions.jsonl").write_text("\n".join(json.dumps(p) for p in preds))
    assert cgl.main([str(tmp_path)]) == 0
    report = json.loads((tmp_path / "generation_length.json").read_text())
    assert report["training"]["mean_clipped_ratio"] == 0.25
    assert report["eval"] == {
        "items": 2,
        "unfinished": 1,
        "unfinished_with_format_credit": 0,
        "text_after_call": 0,
    }
    assert report["problems"] == []
    preds[1]["format"] = 1.0
    (tmp_path / "local_val_predictions.jsonl").write_text("\n".join(json.dumps(p) for p in preds))
    assert cgl.main([str(tmp_path)]) == 1


def test_check_generation_length_flags_unscored_clipping(tmp_path: Path) -> None:
    sys.path.insert(0, str(ROOT / "scripts"))
    import check_generation_length as cgl

    rows = [{"step": 1, "completions/clipped_ratio": 0.5, "diag/truncated_rate": 0.1}]
    (tmp_path / "metrics.jsonl").write_text(json.dumps(rows[0]) + "\n")
    trailing = {"finished": True, "format": 0.0, "parse_error": "trailing_text_after_arguments"}
    (tmp_path / "local_val_predictions.jsonl").write_text(json.dumps(trailing) + "\n")
    assert cgl.main([str(tmp_path)]) == 1
    report = json.loads((tmp_path / "generation_length.json").read_text())
    assert report["eval"]["text_after_call"] == 1 and "clipped" in report["problems"][0]


# ------------------------------------------------------------------ review regressions


def test_sft_grpo_combined_adapter_reproduces_trained_model(tmp_path: Path) -> None:
    """base + merged SFT + GRPO LoRA must equal base + the single saved combined adapter."""
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import GPT2Config, GPT2LMHeadModel

    from src.common.modeling import lora_rank_for
    from src.train.models import combine_adapters, load_train_model

    def lora() -> LoraConfig:
        return LoraConfig(r=4, lora_alpha=8, target_modules=["c_attn"], init_lora_weights=False)

    torch.manual_seed(0)
    base = GPT2LMHeadModel(
        GPT2Config(n_layer=2, n_head=2, n_embd=16, vocab_size=40, n_positions=32)
    )
    base.save_pretrained(tmp_path / "base")
    get_peft_model(GPT2LMHeadModel.from_pretrained(tmp_path / "base"), lora()).save_pretrained(
        tmp_path / "sft"
    )
    cfg = {
        "model_id": str(tmp_path / "base"),
        "model_class": "GPT2LMHeadModel",
        "torch_dtype": "float32",
        "init_adapter": str(tmp_path / "sft"),
    }
    torch.manual_seed(1)
    trained = get_peft_model(load_train_model(cfg), lora())  # what GRPO trains
    trained.save_pretrained(tmp_path / "grpo")
    out = combine_adapters(cfg, tmp_path / "sft", tmp_path / "grpo", tmp_path / "combined")
    x = torch.tensor([[1, 2, 3, 4, 5]])
    reloaded = PeftModel.from_pretrained(GPT2LMHeadModel.from_pretrained(tmp_path / "base"), out)
    with torch.no_grad():
        diff = (reloaded(x).logits - trained(x).logits).abs().max().item()
    assert diff < 1e-5
    assert lora_rank_for(str(out), {"lora": {"r": 32}}) == 8


def test_lora_rank_for() -> None:
    from src.common.modeling import lora_rank_for

    assert lora_rank_for(None, {"lora": {"r": 32}}) == 32
    assert lora_rank_for("/no/such/adapter", {"lora": {"r": 48}}) == 64


def test_init_adapter_resolves_against_repo_root() -> None:
    run = common.make_run(CONFIGS / "sft_grpo.yaml", seed=2)
    assert run.cfg["init_adapter"] == str(ROOT / "results" / "sft_seed2" / "adapter")
    absolute = common.make_run(CONFIGS / "sft_grpo.yaml", overrides={"init_adapter": "/abs/x"})
    assert absolute.cfg["init_adapter"] == "/abs/x"


def test_vllm_max_model_length_configured(tmp_path: Path) -> None:
    run = common.make_run(CONFIGS / "grpo.yaml", results_root=tmp_path, ckpt_root=tmp_path)
    assert run.cfg["grpo"]["vllm_max_model_length"] == 2560
    run = common.Run(
        {**run.cfg, "bf16": False, "gradient_checkpointing": False},
        run.name,
        run.out_dir,
        run.ckpt_dir,
    )
    assert grpo.build_grpo_config(run).vllm_max_model_length == 2560


def test_reset_run_logs_and_wandb_names(tmp_path: Path) -> None:
    run = common.make_run(CONFIGS / "grpo.yaml", results_root=tmp_path)
    (run.out_dir / "tb" / "sub").mkdir(parents=True)
    (run.out_dir / "tb" / "sub" / "events.out.tfevents.1.host").write_text("x")
    (run.out_dir / "tb" / "keep.txt").write_text("x")
    (run.out_dir / "metrics.jsonl").write_text("{}")
    common.reset_run_logs(run)
    assert not (run.out_dir / "metrics.jsonl").exists()
    assert not list((run.out_dir / "tb").rglob("events.out.tfevents.*"))
    assert (run.out_dir / "tb" / "keep.txt").exists()
    common.reset_run_logs(common.make_run(CONFIGS / "grpo.yaml", results_root=tmp_path / "new"))
    custom = common.make_run(
        CONFIGS / "dev_tiny.yaml", run_name="dev_tiny_sft", results_root=tmp_path
    )
    assert common.wandb_run_name(custom) == "dev_tiny_sft"


def test_committed_files_use_repo_relative_paths(tmp_path: Path) -> None:
    run = common.make_run(CONFIGS / "sft_grpo.yaml", seed=0, results_root=tmp_path)
    common.write_config_snapshot(run)
    text = (run.out_dir / "config.yaml").read_text()
    assert "init_adapter: results/sft_seed0/adapter" in text and str(ROOT) not in text
    assert (
        common.repo_relative("/elsewhere/x") == "/elsewhere/x"
        and common.repo_relative(None) is None
    )


def test_patch_trl_vllm_injects_hf_format(monkeypatch: pytest.MonkeyPatch) -> None:
    import types

    from src.train import grpo

    calls: list[dict] = []
    fake = types.SimpleNamespace(LLM=lambda **kw: calls.append(kw) or "engine")
    monkeypatch.setattr(grpo, "_trl_vllm_module", lambda: fake)
    grpo.patch_trl_vllm({"model_id": "m/x", "model_revision": "abc"})
    assert fake.LLM(model="m/x", seed=0) == "engine"
    assert calls == [
        {
            "model": "m/x",
            "seed": 0,
            "load_format": "hf",
            "config_format": "hf",
            "ignore_patterns": ["original/**/*", "consolidated.safetensors"],
            "revision": "abc",
        }
    ]
    grpo.patch_trl_vllm({"model_id": "m/x", "model_revision": "abc"})  # idempotent
    fake.LLM(model="m/x")
    assert len(calls) == 2


def test_patch_trl_vllm_disables_images_for_ministral(monkeypatch: pytest.MonkeyPatch) -> None:
    import types

    from src.train import grpo

    calls: list[dict] = []
    fake = types.SimpleNamespace(LLM=lambda **kw: calls.append(kw))
    monkeypatch.setattr(grpo, "_trl_vllm_module", lambda: fake)
    grpo.patch_trl_vllm({"model_id": "m/x", "model_class": "Mistral3ForConditionalGeneration"})
    fake.LLM(model="m/x")
    assert calls[0]["limit_mm_per_prompt"] == {"image": 0}
