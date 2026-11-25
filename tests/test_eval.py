"""Tests for the evaluation harness (src/eval) with fake tokenizers, backends and servers."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from src.data import overlap
from src.eval import apibank, bfcl, bfcl_runner, local
from src.eval.backends import Generation, VLLMBackend, trim_at_eos
from src.eval.scoring import Parser

ROOT = Path(__file__).resolve().parents[1]

# toy vocabulary: 9 [TOOL_CALLS], 32 [ARGS], 2 </s>; ids >= 100 are text pieces
VOCAB = {9: "[TOOL_CALLS]", 32: "[ARGS]", 2: "</s>"}


class FakeTokenizer:
    """Encodes text pieces on the fly; supports what Parser and prompt_ids need."""

    eos_token_id = 2
    unk_token_id = 0
    pad_token_id = 11
    all_special_ids = [0, 2, 9, 11, 32]

    def __init__(self, markers: bool = True) -> None:
        self.markers = markers
        self.vocab = dict(VOCAB)

    def convert_tokens_to_ids(self, tok: str) -> int:
        if not self.markers:
            return 0
        return {"[TOOL_CALLS]": 9, "[ARGS]": 32}.get(tok, 0)

    def piece(self, text: str) -> int:
        new = 100 + len(self.vocab)
        self.vocab[new] = text
        return new

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return "".join(self.vocab[i] for i in ids)

    def apply_chat_template(self, messages: list, tools: list, **_: Any) -> dict:
        return {"input_ids": [1, 3, len(messages)]}

    def call_ids(self, *calls: tuple[str, dict]) -> tuple[int, ...]:
        ids: list[int] = []
        for name, args in calls:
            ids += [9, self.piece(name), 32, self.piece(json.dumps(args))]
        return (*ids, 2)


class FakeBackend:
    def __init__(self, outputs: list[Generation]) -> None:
        self.outputs = outputs
        self.prompts: list[list[int]] = []

    def generate(self, prompts: list[list[int]], max_new_tokens: int) -> list[Generation]:
        self.prompts = prompts
        return self.outputs[: len(prompts)]


def record(rid: str, source: str, gold: list[dict]) -> dict:
    return {
        "id": rid,
        "source": source,
        "messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "q"}],
        "tools": [
            {"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}
        ],
        "gold_calls": gold,
        "gold_response": None if gold else "text",
    }


# ------------------------------------------------------------------ backends and parsing


def test_trim_at_eos() -> None:
    assert trim_at_eos([5, 6, 2, 7, 8], 2) == Generation((5, 6, 2), True)
    assert trim_at_eos([5, 6], 2) == Generation((5, 6), False)
    assert trim_at_eos([5, 6], None) == Generation((5, 6), False)


def test_vllm_generation_appends_missing_eos() -> None:
    backend = VLLMBackend.__new__(VLLMBackend)
    backend.eos_id = 2

    class Out:
        def __init__(self, ids: list[int], reason: str) -> None:
            self.token_ids, self.finish_reason = ids, reason

    assert backend._to_generation(Out([5], "stop")) == Generation((5, 2), True)
    assert backend._to_generation(Out([5, 2], "stop")) == Generation((5, 2), True)
    assert backend._to_generation(Out([5], "length")) == Generation((5,), False)


def test_parser_ids_path_and_truncation() -> None:
    tok = FakeTokenizer()
    parser = Parser(tok)
    ok = parser.parse(Generation(tok.call_ids(("f", {"a": 1})), True))
    assert ok.kind == "calls" and ok.calls[0].arguments == {"a": 1}
    cut = parser.parse(Generation(tok.call_ids(("f", {"a": 1}))[:-1], False))
    assert cut.error == "truncated"


def test_parser_text_fallback_without_markers() -> None:
    tok = FakeTokenizer(markers=False)
    parser = Parser(tok)
    assert parser.spec is None
    text_id = tok.piece("hello")
    assert parser.parse(Generation((text_id, 2), True)).kind == "text"
    assert parser.parse(Generation((text_id,), False)).error == "truncated"


# ------------------------------------------------------------------ local val


def test_local_evaluate_scores_gold_and_wrong() -> None:
    tok = FakeTokenizer()
    recs = [
        record("r1", "xlam", [{"name": "f", "arguments": {"a": 1}}]),
        record("r2", "toolace", []),
    ]
    outputs = [
        Generation(tok.call_ids(("f", {"a": 1})), True),
        Generation(tok.call_ids(("f", {})), True),
    ]
    summary, rows = local.evaluate(recs, tok, FakeBackend(outputs))
    assert rows[0]["total"] == 4.0 and rows[1]["total"] == -3.0
    assert (
        summary["n"] == 2 and summary["format_rate"] == 0.5 and summary["exact_match_rate"] == 0.5
    )
    assert summary["by_source"]["xlam"]["exact_match_rate"] == 1.0
    assert summary["by_source"]["toolace"]["mean_reward"] == -3.0
    assert rows[0]["completion"].startswith("[TOOL_CALLS]f[ARGS]")


def test_local_write_outputs(tmp_path: Path) -> None:
    out = local.write_outputs(
        tmp_path / "run", "local_val", {"n": 1}, {"run_name": "run"}, [{"id": "x"}]
    )
    data = json.loads(out.read_text())
    assert data == {"run_name": "run", "metrics": {"n": 1}}
    assert (tmp_path / "run" / "local_val_predictions.jsonl").exists()


def test_resolve_config_model_override(tmp_path: Path) -> None:
    import argparse

    args = argparse.Namespace(config=ROOT / "configs" / "base.yaml", model_id="other/model")
    cfg = local.resolve_config(args)
    assert cfg["model_id"] == "other/model" and cfg["model_revision"] is None
    same = local.resolve_config(argparse.Namespace(config=args.config, model_id=None))
    assert same["model_revision"]


# ------------------------------------------------------------------ API-Bank

SYSTEM_L1 = (
    "intro\n\n**Available Tools**\nIn your response, you can use the following tools:\n"
    "1. Name: QueryHealthData\nDescription: Queries health data.\n"
    "Parameters: {'user_id': {'type': 'str', 'description': 'The user id.'}}\n"
    '2. Name: Cancel\nDescription: Cancels.\nParameters: {"appointment_id": {"type": "str"}}\n'
    "\n**Steps for Each Turn**\n..."
)
SYSTEM_L3 = (
    "**Available Tools**\nIn your response, you can use the following tools:\n"
    "1. QueryMeeting: Retrieves meetings.\nParameters: {'user_name': {'type': 'str'}}\n\n**Steps"
)
USER = (
    "**Dialogue Records History**\n<user>Query John's meeting.</user>\n"
    '<tool_call>\n{"name": "QueryMeeting", "parameters": {"user_name": "John"}}\n</tool_call>\n'
    "<obs> {'meetings': []} </obs>\n<response> None found. </response>\n"
    "<user> Based on our conversation above, please only make one tool call"
    " to solve my need.</user>\n"
)


def test_apibank_parse_tools_both_styles() -> None:
    l1 = apibank.parse_tools(SYSTEM_L1)
    assert [t["function"]["name"] for t in l1] == ["QueryHealthData", "Cancel"]
    assert "required" not in l1[0]["function"]["parameters"]  # API-Bank has no such info
    l3 = apibank.parse_tools(SYSTEM_L3)
    assert l3[0]["function"]["name"] == "QueryMeeting"
    assert l3[0]["function"]["description"] == "Retrieves meetings."
    with pytest.raises(apibank.APIBankError):
        apibank.parse_tools("no tools")


def test_apibank_dialogue_and_item() -> None:
    raw = {
        "system": SYSTEM_L3,
        "user": USER,
        "answer": [{"name": "QueryMeeting", "parameters": {"user_name": "Mary"}}],
    }
    item = apibank.convert_item(raw, "3", 7)
    roles = [m["role"] for m in item["messages"]]
    assert roles == ["system", "user", "assistant", "tool", "assistant", "user"]
    assert item["messages"][3]["content"] == "{'meetings': []}"
    assert item["messages"][3]["tool_call_id"] == item["messages"][2]["tool_calls"][0]["id"]
    assert item["gold"] == {"name": "QueryMeeting", "parameters": {"user_name": "Mary"}}
    assert item["id"] == "Level3_7"


def test_apibank_dialogue_errors() -> None:
    with pytest.raises(apibank.APIBankError):
        apibank.parse_dialogue("<user>q</user><obs> x </obs>", "i")
    with pytest.raises(apibank.APIBankError):
        apibank.parse_dialogue("<user>q</user><response> r </response>", "i")


def test_apibank_match_strict_vs_normalized() -> None:
    gold = {"name": "A", "parameters": {"n": "5", "city": "Paris"}}
    assert apibank.match([{"name": "A", "parameters": {"n": "5", "city": "Paris"}}], gold) == (
        True,
        True,
    )
    assert apibank.match([{"name": "A", "parameters": {"n": 5, "city": "paris"}}], gold) == (
        False,
        True,
    )
    assert apibank.match([{"name": "B", "parameters": gold["parameters"]}], gold) == (False, False)
    assert apibank.match([], gold) == (False, False)


def test_apibank_evaluate_and_summarize() -> None:
    tok = FakeTokenizer()
    raw = {
        "system": SYSTEM_L3,
        "user": USER,
        "answer": {"name": "QueryMeeting", "parameters": {"user_name": "Mary"}},
    }
    items = [apibank.convert_item(raw, "3", 0), apibank.convert_item(raw, "1", 0)]
    outs = [
        Generation(tok.call_ids(("QueryMeeting", {"user_name": "Mary"})), True),
        Generation(tok.call_ids(("QueryMeeting", {"user_name": "John"})), True),
    ]
    rows = apibank.evaluate(items, tok, FakeBackend(outs), 64)
    s = apibank.summarize(rows, [])
    assert s["levels"]["lv3"] == {"n": 1, "acc": 100.0, "normalized_acc": 100.0}
    assert s["levels"]["lv1"]["acc"] == 0.0 and s["levels"]["lv2"]["n"] == 0
    assert s["overall_acc"] == 50.0


@pytest.mark.skipif(not apibank.APIBANK_DIR.exists(), reason="API-Bank data not downloaded")
def test_apibank_real_data_converts() -> None:
    items, skipped = apibank.load_items()
    assert len(items) == 597 and not skipped


# ------------------------------------------------------------------ BFCL driver and runner


def test_vllm_command_flags() -> None:
    cfg = {
        "model_id": "m/x",
        "model_revision": "abc",
        "model_class": "Mistral3ForConditionalGeneration",
        "lora": {"r": 32},
    }
    cmd = bfcl.vllm_command(cfg, "/ad", 9000)
    joined = " ".join(cmd)
    for flag in (
        "--tool-call-parser mistral",
        "--tokenizer-mode mistral",
        "--enable-auto-tool-choice",
    ):
        assert flag in joined
    assert "--revision abc" in joined and "--lora-modules adapter=/ad" in joined
    assert "--max-lora-rank 32" in joined and "--port 9000" in joined
    assert "--enable-lora" not in " ".join(bfcl.vllm_command({"model_id": "m"}, None, 1))


def test_parse_summary_and_overall() -> None:
    scores = {"a": {"accuracy": 0.5, "correct_count": 1, "total_count": 2}}
    out = "noise\nBFCL_SUMMARY " + json.dumps({"scores": scores}) + "\n"
    summary = bfcl.parse_summary(out)
    assert summary["scores"]["a"]["accuracy"] == 0.5
    ov = bfcl.overall(
        {**summary["scores"], "b": {"accuracy": 1.0, "correct_count": 4, "total_count": 4}}
    )
    assert ov == {"mean_category_accuracy": 0.75, "pooled_accuracy": 5 / 6, "n_items": 6}
    with pytest.raises(RuntimeError):
        bfcl.parse_summary("nothing")
    assert bfcl.overall({})["n_items"] == 0


def test_wait_ready_detects_dead_server() -> None:
    proc = subprocess.Popen([sys.executable, "-c", "raise SystemExit(3)"])
    proc.wait()
    with pytest.raises(RuntimeError):
        bfcl.wait_ready("http://127.0.0.1:9/v1", proc, 5)


def test_runner_collects_scores_and_tables(tmp_path: Path) -> None:
    score = tmp_path / "score" / "model" / "live"
    score.mkdir(parents=True)
    (score / "BFCL_v4_live_simple_score.json").write_text(
        json.dumps({"accuracy": 0.25, "correct_count": 1, "total_count": 4}) + "\n{}\n"
    )
    csv_text = f'Rank,Model,Live Overall Acc\n1,"{bfcl_runner.DISPLAY_NAME}",25.00%\n2,Other,1%\n'
    (tmp_path / "score" / "data_live.csv").write_text(csv_text)
    assert bfcl_runner._collect_scores(tmp_path) == {
        "live_simple": {"accuracy": 0.25, "correct_count": 1, "total_count": 4}
    }
    assert bfcl_runner._collect_tables(tmp_path) == {"live": {"Live Overall Acc": "25.00%"}}


def test_fake_server_completion() -> None:
    sys.path.insert(0, str(ROOT / "scripts"))
    import fake_openai_server as fake

    tools = [
        {
            "type": "function",
            "function": {
                "name": "f",
                "parameters": {
                    "type": "object",
                    "properties": {"a": {"type": "string"}, "b": {"type": "integer"}},
                    "required": ["a", "b"],
                },
            },
        }
    ]
    resp = fake.fake_completion({"model": "m", "tools": tools})
    call = resp["choices"][0]["message"]["tool_calls"][0]["function"]
    assert call["name"] == "f" and json.loads(call["arguments"]) == {"a": "x"}
    text = fake.fake_completion({"model": "m"})
    assert text["choices"][0]["message"]["content"]


# ------------------------------------------------------------------ overlap loaders and CLI


def test_load_bfcl_items(tmp_path: Path) -> None:
    for cat in overlap.SINGLE_TURN_FILES:
        entry = {
            "id": f"{cat}_0",
            "question": [[{"role": "user", "content": f"q {cat}"}]],
            "function": [{"name": "math.factorial"}],
        }
        (tmp_path / f"BFCL_v4_{cat}.json").write_text(json.dumps(entry) + "\n\n")
    items = overlap.load_bfcl_items(tmp_path)
    assert len(items) == len(overlap.SINGLE_TURN_FILES)
    assert items[0].function_names == ("math.factorial",) and items[0].query == "q simple_python"


def test_first_user_text_variants() -> None:
    assert (
        overlap._first_user_text(
            [[{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]]
        )
        == "u"
    )
    assert overlap._first_user_text([{"role": "user", "content": "flat"}]) == "flat"
    assert overlap._first_user_text([]) == ""


def test_query_only_overlap() -> None:
    recs = [{"id": "r", "messages": [{"role": "user", "content": "Hello, World"}], "tools": []}]
    items = [
        overlap.BenchItem("b", "1", "hello world!", ("x",)),
        overlap.BenchItem("b", "2", "bye", ()),
    ]
    assert overlap.query_only_overlap(recs, items) == 1


def test_eval_all_requires_arguments() -> None:
    proc = subprocess.run(
        ["bash", str(ROOT / "scripts" / "eval_all.sh"), "only_one"], capture_output=True
    )
    assert proc.returncode == 2


# ------------------------------------------------------------------ CLI integration


def _patch_model_loading(monkeypatch: pytest.MonkeyPatch, tok: FakeTokenizer, outputs) -> None:
    monkeypatch.setattr(local, "load_tokenizer", lambda cfg: tok)
    monkeypatch.setattr(apibank, "load_tokenizer", lambda cfg: tok)
    monkeypatch.setattr(local, "make_backend", lambda *a: FakeBackend(outputs))
    monkeypatch.setattr(apibank, "make_backend", lambda *a: FakeBackend(outputs))


def test_local_main_cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    tok = FakeTokenizer()
    data = tmp_path / "val.jsonl"
    data.write_text(json.dumps(record("r1", "xlam", [{"name": "f", "arguments": {}}])) + "\n")
    _patch_model_loading(monkeypatch, tok, [Generation(tok.call_ids(("f", {})), True)])
    argv = ["--run-name", "t", "--data", str(data), "--results-dir", str(tmp_path), "--limit", "1"]
    assert local.main(argv) == 0
    out = json.loads((tmp_path / "t" / "local_val.json").read_text())
    assert out["metrics"]["exact_match_rate"] == 1.0 and out["n_items"] == 1


def test_apibank_main_cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    tok = FakeTokenizer()
    raw = {
        "system": SYSTEM_L3,
        "user": USER,
        "answer": [{"name": "QueryMeeting", "parameters": {}}],
    }
    for lv in apibank.LEVELS:
        (tmp_path / f"level-{lv}-api_processed.json").write_text(json.dumps([raw, raw]))
    gens = [Generation(tok.call_ids(("QueryMeeting", {})), True)] * 6
    _patch_model_loading(monkeypatch, tok, gens)
    argv = [
        "--run-name",
        "a",
        "--data-dir",
        str(tmp_path),
        "--results-dir",
        str(tmp_path),
        "--limit",
        "3",
    ]
    assert apibank.main(argv) == 0
    out = json.loads((tmp_path / "a" / "apibank.json").read_text())
    assert out["metrics"]["overall_acc"] == 100.0 and out["metrics"]["n"] == 3


@pytest.mark.skipif(not bfcl.BFCL_PROJECT.joinpath(".venv").exists(), reason="envs/bfcl not synced")
def test_bfcl_end_to_end_with_fake_server(tmp_path: Path) -> None:
    argv = ["--run-name", "b", "--server", "fake", "--limit", "1", "--port", "8771"]
    argv += ["--categories", "simple_python,irrelevance", "--results-dir", str(tmp_path)]
    assert bfcl.main(argv) == 0
    out = json.loads((tmp_path / "b" / "bfcl.json").read_text())
    assert set(out["scores"]) == {"simple_python", "irrelevance"}
    assert out["overall"]["n_items"] == 2 and out["bfcl_version"] == "2026.3.23"


def test_transformers_backend_greedy_on_tiny_random_model() -> None:
    import torch
    from transformers import GPT2Config, GPT2LMHeadModel

    from src.eval.backends import TransformersBackend, make_backend

    torch.manual_seed(0)
    model = GPT2LMHeadModel(
        GPT2Config(n_layer=1, n_head=2, n_embd=16, vocab_size=40, n_positions=64)
    )
    backend = TransformersBackend(model.eval(), eos_id=2, pad_id=None)
    a = backend.generate([[5, 6, 7], [8]], max_new_tokens=6)
    b = backend.generate([[5, 6, 7], [8]], max_new_tokens=6)
    assert a == b  # greedy is deterministic
    for gen in a:
        assert len(gen.ids) <= 6 and gen.finished == (2 in gen.ids)
    with pytest.raises(ValueError):
        make_backend("nope", {}, None, FakeTokenizer())


# ------------------------------------------------------------------ review regressions


def test_runner_counts_inference_errors(tmp_path: Path) -> None:
    res = tmp_path / "result" / "m" / "live"
    res.mkdir(parents=True)
    rows = [
        {"id": "a", "result": [{"f": "{}"}]},
        {"id": "b", "result": "Error during inference: 400 Bad Request"},
    ]
    (res / "BFCL_v4_live_simple_result.json").write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n"
    )
    assert bfcl_runner._count_errors(tmp_path) == {
        "live_simple": {"generated": 2, "inference_errors": 1}
    }


def test_port_in_use_and_wait_ready_checks_served_name() -> None:
    import threading
    from http.server import ThreadingHTTPServer

    sys.path.insert(0, str(ROOT / "scripts"))
    import fake_openai_server as fake

    server = ThreadingHTTPServer(("127.0.0.1", 0), fake.Handler)
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        assert bfcl.port_in_use(port)
        url = f"http://127.0.0.1:{port}/v1"
        bfcl.wait_ready(url, None, 5, expect_model="fake")
        with pytest.raises(RuntimeError, match="not 'base'"):
            bfcl.wait_ready(url, None, 5, expect_model="base")
    finally:
        server.shutdown()
        server.server_close()
    assert not bfcl.port_in_use(port)


def test_serving_refuses_a_taken_port(tmp_path: Path) -> None:
    import socket

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        s.listen()
        port = s.getsockname()[1]
        with pytest.raises(RuntimeError, match="already in use"):
            with bfcl.serving(["true"], f"http://127.0.0.1:{port}/v1", tmp_path / "l", port, "x"):
                pass


def test_near_duplicates() -> None:
    recs = [
        {
            "id": "r",
            "messages": [{"role": "user", "content": "find the area of a big triangle now"}],
        }
    ]
    items = [
        overlap.BenchItem("b", "1", "Find the area of a big triangle", ()),
        overlap.BenchItem("b", "2", "unrelated words entirely", ()),
    ]
    hits = overlap.near_duplicates(recs, items, threshold=0.8)
    assert [h[:2] for h in hits] == [("b:1", "r")] and hits[0][2] >= 0.8


@pytest.mark.skipif(not bfcl.BFCL_PROJECT.joinpath(".venv").exists(), reason="envs/bfcl not synced")
def test_bfcl_fails_when_server_errors(tmp_path: Path) -> None:
    argv = ["--run-name", "e", "--server", "fake", "--fake-fail", "--limit", "1", "--port", "8772"]
    argv += ["--categories", "irrelevance", "--results-dir", str(tmp_path)]
    with pytest.raises(RuntimeError, match="BFCL runner failed"):
        bfcl.main(argv)
    assert "requests failed during inference" in (tmp_path / "e" / "bfcl_runner.log").read_text()


def test_batched_greedy_matches_unbatched() -> None:
    import torch
    from transformers import GPT2Config, GPT2LMHeadModel

    from src.eval.backends import TransformersBackend

    torch.manual_seed(0)
    model = GPT2LMHeadModel(
        GPT2Config(n_layer=2, n_head=2, n_embd=32, vocab_size=50, n_positions=64)
    )
    model.eval()
    prompts = [[5, 6, 7, 8, 9], [10], [11, 12, 13], [14, 15]]
    one = TransformersBackend(model, eos_id=2, pad_id=0, batch_size=1).generate(prompts, 8)
    many = TransformersBackend(model, eos_id=2, pad_id=0, batch_size=3).generate(prompts, 8)
    assert one == many


# ------------------------------------------------------------------ vLLM checkpoint format


def test_vllm_load_kwargs_force_hf_format_and_pin_revision() -> None:
    from src.common.modeling import vllm_load_kwargs

    kw = vllm_load_kwargs({"model_id": "m/x", "model_revision": "abc"})
    assert kw == {
        "load_format": "hf",
        "config_format": "hf",
        "ignore_patterns": ["original/**/*", "consolidated.safetensors"],
        "revision": "abc",
    }
    assert "revision" not in vllm_load_kwargs({"model_id": "m/x"})


def test_vllm_engine_kwargs_use_hf_format() -> None:
    from src.eval.backends import vllm_engine_kwargs

    cfg = {
        "model_id": "m/x",
        "model_revision": "abc",
        "model_class": "Mistral3ForConditionalGeneration",
    }
    kw = vllm_engine_kwargs(cfg, adapter=None)
    assert kw["load_format"] == "hf" and kw["config_format"] == "hf" and kw["revision"] == "abc"
    assert kw["tokenizer_mode"] == "mistral" and "enable_lora" not in kw


def test_vllm_command_uses_hf_format() -> None:
    joined = " ".join(bfcl.vllm_command({"model_id": "m/x"}, None, 1))
    assert "--load-format hf" in joined and "--config-format hf" in joined
    assert "--ignore-patterns original/**/* consolidated.safetensors" in joined


def test_vllm_load_kwargs_disable_images_for_ministral() -> None:
    from src.common.modeling import vllm_load_kwargs

    kw = vllm_load_kwargs({"model_id": "m/x", "model_class": "Mistral3ForConditionalGeneration"})
    assert kw["limit_mm_per_prompt"] == {"image": 0}
    assert "limit_mm_per_prompt" not in vllm_load_kwargs({"model_id": "m/x"})
