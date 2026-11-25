"""Tests for src.data.convert: ToolRL raw records to Mistral-format records."""

import json
import re
from pathlib import Path

import pytest

from src.data import convert

TOOLS_PY = {"get_weather": {"city": {"description": "City", "type": "str", "default": ""}}}
TOOLS_ACE = {
    "Weather API (v2)": {"city": {"description": "City", "type": "string", "default": ""}},
    "Other.tool": {},
}


def make_instruction(tools: dict[str, dict]) -> str:
    body = "\n".join(
        f"{i}. Name: {n}\nDescription: desc {n}\nParameters: {json.dumps(p)}"
        for i, (n, p) in enumerate(tools.items(), 1)
    )
    return (
        "System text\n\n**Available Tools**\nIn your response, you can use the following tools:\n"
        f"{body}\n\n**Steps for Each Turn**\n1. Think\n\n**Output Format**\n..."
    )


def call_block(*calls: tuple[str, dict]) -> str:
    lines = "\n".join(json.dumps({"name": n, "parameters": a}) for n, a in calls)
    return f"<tool_call>\n{lines}\n</tool_call>"


def make_raw(tools: dict[str, dict], history: str, output: str) -> dict[str, str]:
    return {
        "instruction": make_instruction(tools),
        "input": f"**Dialogue Records History**\n{history}",
        "output": output,
    }


THINK = "<think> I should use the appropriate tool. </think>\n"


def test_sanitize_name() -> None:
    assert convert.sanitize_name("Weather API (v2)") == "Weather_API__v2_"
    assert convert.sanitize_name("a.b/c") == "a_b_c"
    assert convert.sanitize_name("ok-name_1") == "ok-name_1"
    assert len(convert.sanitize_name("x" * 100)) == 64
    assert convert.sanitize_name("!!!") == "___"


def test_call_id_is_deterministic_and_mistral_format() -> None:
    a = convert.call_id("rlla-0001", 1, 0)
    assert a == convert.call_id("rlla-0001", 1, 0)
    assert a != convert.call_id("rlla-0001", 1, 1)
    assert re.fullmatch(r"[a-zA-Z0-9]{9}", a)


TOOLACE_QUERIES = frozenset({"what is the weather in paris?"})


@pytest.mark.parametrize(
    ("users", "names", "expected"),
    [
        (["What is the  weather in Paris?"], ["Anything Goes"], "toolace"),
        (["other", " what is the weather in PARIS? "], ["get_weather"], "toolace"),
        (["Something else"], ["get_weather", "city"], "xlam"),
        (["Something else"], ["urrFwTIy8XtbLcm", "nQCWC"], "hammer"),
        (["Something else"], ["get_weather", "1xRUq0O"], "hammer"),
    ],
)
def test_infer_source(users: list[str], names: list[str], expected: str) -> None:
    assert convert.infer_source(users, names, TOOLACE_QUERIES) == expected


def test_load_toolace_queries(tmp_path: Path) -> None:
    data = [
        {
            "system": "s",
            "conversations": [
                {"from": "user", "value": "  Hello   There "},
                {"from": "assistant", "value": "ignored"},
            ],
        }
    ]
    path = tmp_path / "data.json"
    path.write_text(json.dumps(data))
    assert convert.load_toolace_queries(path) == frozenset({"hello there"})


def test_int_only_xlam_record_gets_required() -> None:
    tools = {"potential_energy": {"charge": {"description": "c", "type": "float", "default": ""}}}
    raw = make_raw(
        tools, "<user> q </user>", THINK + call_block(("potential_energy", {"charge": 1}))
    )
    rec = convert.convert_record(raw, 0, TOOLACE_QUERIES)
    assert rec["source"] == "xlam"
    assert rec["tools"][0]["function"]["parameters"]["required"] == ["charge"]


def test_single_call_record() -> None:
    raw = make_raw(
        TOOLS_PY,
        "<user> Weather in Paris? </user>",
        THINK + call_block(("get_weather", {"city": "Paris"})),
    )
    rec = convert.convert_record(raw, 7)
    assert rec["id"] == "rlla-0007"
    assert rec["source"] == "xlam"
    assert rec["messages"][0] == {"role": "system", "content": convert.SYSTEM_PROMPT}
    assert rec["messages"][1] == {"role": "user", "content": "Weather in Paris?"}
    assert rec["gold_calls"] == [{"name": "get_weather", "arguments": {"city": "Paris"}}]
    assert rec["gold_response"] is None
    assert rec["tools"][0]["function"]["parameters"]["required"] == ["city"]


def test_gold_arguments_are_parsed_objects_with_types_kept() -> None:
    raw = make_raw(
        TOOLS_PY,
        "<user> q </user>",
        THINK + call_block(("get_weather", {"city": "Paris", "days": 3, "nested": {"a": [1]}})),
    )
    args = convert.convert_record(raw, 0)["gold_calls"][0]["arguments"]
    assert isinstance(args, dict)
    assert args == {"city": "Paris", "days": 3, "nested": {"a": [1]}}


def test_multiple_calls_keep_order() -> None:
    raw = make_raw(
        TOOLS_PY,
        "<user> q </user>",
        THINK + call_block(("get_weather", {"city": "A"}), ("get_weather", {"city": "B"})),
    )
    rec = convert.convert_record(raw, 0)
    assert [c["arguments"]["city"] for c in rec["gold_calls"]] == ["A", "B"]


def test_no_call_record_has_response() -> None:
    raw = make_raw(
        TOOLS_ACE,
        "<user> What is the weather in Paris? </user>",
        "<think> x </think>\n<response> Hello! </response>",
    )
    rec = convert.convert_record(raw, 0, TOOLACE_QUERIES)
    assert rec["gold_calls"] == []
    assert rec["gold_response"] == "Hello!"
    assert rec["source"] == "toolace"


def test_names_are_sanitized_everywhere_and_mapped_back() -> None:
    history = (
        "<user> first </user>\n\n"
        + THINK
        + call_block(("Weather API (v2)", {"city": "X"}))
        + '\n<obs> [{"name": "Weather API (v2)", "results": {"t": 1}}] </obs>\n\n'
        + "<user> again </user>"
    )
    raw = make_raw(TOOLS_ACE, history, THINK + call_block(("Other.tool", {})))
    rec = convert.convert_record(raw, 0)
    names = [t["function"]["name"] for t in rec["tools"]]
    assert names == ["Weather_API__v2_", "Other_tool"]
    assert rec["gold_calls"] == [{"name": "Other_tool", "arguments": {}}]
    asst = rec["messages"][2]
    assert asst["tool_calls"][0]["function"]["name"] == "Weather_API__v2_"
    tool_msg = rec["messages"][3]
    assert tool_msg["role"] == "tool" and tool_msg["name"] == "Weather_API__v2_"
    assert tool_msg["tool_call_id"] == asst["tool_calls"][0]["id"]
    assert json.loads(tool_msg["content"]) == {"t": 1}
    assert rec["name_map"] == {"Weather_API__v2_": "Weather API (v2)", "Other_tool": "Other.tool"}


def test_history_ending_with_obs_is_valid_prompt() -> None:
    history = (
        "<user> q </user>\n\n"
        + THINK
        + call_block(("get_weather", {"city": "X"}))
        + '\n<obs> [{"name": "get_weather", "results": "sunny"}] </obs>'
    )
    raw = make_raw(TOOLS_PY, history, "<think> x </think>\n<response> It is sunny. </response>")
    rec = convert.convert_record(raw, 0)
    assert rec["messages"][-1]["role"] == "tool"
    assert rec["gold_response"] == "It is sunny."


def test_empty_history_response_dropped_and_users_merged() -> None:
    history = "<user> a </user>\n\n<think> x </think>\n<response>  </response>\n<user> b </user>"
    raw = make_raw(TOOLS_PY, history, THINK + call_block(("get_weather", {"city": "Y"})))
    msgs = convert.convert_record(raw, 0)["messages"]
    assert [m["role"] for m in msgs] == ["system", "user"]
    assert msgs[1]["content"] == "a\n\nb"


@pytest.mark.parametrize(
    ("output", "reason"),
    [
        (THINK + "<tool_call>\n{not json}\n</tool_call>", "bad_call_json"),
        (THINK + "<tool_call>\n\n</tool_call>", "empty_tool_call"),
        ("<think> x </think>", "no_call_or_response"),
        (
            THINK + call_block(("get_weather", {"city": "a"})) + "<response> r </response>",
            "both_call_and_response",
        ),
        (THINK + call_block(("get_weather", {"city": '[{"a": 1'})), "corrupt_gold_arguments"),
        (
            THINK + call_block(("get_weather", {"city": "[1", '"b": 2]': "x"})),
            "corrupt_gold_arguments",
        ),
        (THINK + call_block(("missing_tool", {})), "gold_tool_not_in_tools"),
        (THINK + '<tool_call>\n["a"]\n</tool_call>', "bad_call_structure"),
        (
            THINK + '<tool_call>\n{"name": "get_weather", "parameters": [1]}\n</tool_call>',
            "bad_call_arguments",
        ),
    ],
)
def test_bad_outputs_are_rejected_with_reason(output: str, reason: str) -> None:
    raw = make_raw(TOOLS_PY, "<user> q </user>", output)
    with pytest.raises(convert.ConversionError) as err:
        convert.convert_record(raw, 0)
    assert err.value.reason == reason


def test_valid_json_string_value_is_not_corrupt() -> None:
    raw = make_raw(
        TOOLS_PY, "<user> q </user>", THINK + call_block(("get_weather", {"city": '[{"a": 1}]'}))
    )
    assert convert.convert_record(raw, 0)["gold_calls"][0]["arguments"]["city"] == '[{"a": 1}]'


@pytest.mark.parametrize(
    ("history", "reason"),
    [
        ('<user> q </user>\n<obs> [{"name": "x", "results": 1}] </obs>', "obs_without_call"),
        (
            "<user> q </user>\n" + call_block(("get_weather", {})) + "\n<obs> [] </obs>",
            "obs_count_mismatch",
        ),
        (
            "<user> q </user>\n" + call_block(("get_weather", {})) + "\n<obs> nope </obs>",
            "bad_obs_json",
        ),
        ("<response> hi </response>\n<user> q </user>", "history_must_start_with_user"),
        ("<user> q </user>\n<response> r </response>", "history_must_end_with_user_or_tool"),
    ],
)
def test_bad_histories_are_rejected(history: str, reason: str) -> None:
    raw = make_raw(TOOLS_PY, history, THINK + call_block(("get_weather", {"city": "a"})))
    with pytest.raises(convert.ConversionError) as err:
        convert.convert_record(raw, 0)
    assert err.value.reason == reason


def test_corrupt_history_call_is_rejected() -> None:
    history = (
        "<user> q </user>\n"
        + call_block(("get_weather", {"city": '[{"a": 1'}))
        + '\n<obs> [{"name": "get_weather", "results": 1}] </obs>'
    )
    raw = make_raw(TOOLS_PY, history, "<think> x </think>\n<response> ok </response>")
    with pytest.raises(convert.ConversionError) as err:
        convert.convert_record(raw, 0)
    assert err.value.reason == "corrupt_history_arguments"


def test_history_call_to_unknown_tool_is_rejected() -> None:
    history = (
        "<user> q </user>\n"
        + call_block(("Sending SMS", {"x": 1}))
        + '\n<obs> [{"name": "Sending SMS", "results": 1}] </obs>'
    )
    raw = make_raw(TOOLS_PY, history, "<think> x </think>\n<response> ok </response>")
    with pytest.raises(convert.ConversionError) as err:
        convert.convert_record(raw, 0)
    assert err.value.reason == "history_tool_not_in_tools"


def test_name_collision_after_sanitize_is_rejected() -> None:
    tools = {"a.b": {}, "a_b": {}}
    raw = make_raw(tools, "<user> q </user>", THINK + call_block(("a_b", {})))
    with pytest.raises(convert.ConversionError) as err:
        convert.convert_record(raw, 0)
    assert err.value.reason == "name_collision_after_sanitize"


def test_gold_round_trip_through_toolrl_format() -> None:
    """Re-serializing gold calls in ToolRL's line format and parsing them gives the same calls."""
    calls = [("get_weather", {"city": "Paris", "n": 2}), ("get_weather", {"city": "Rome"})]
    raw = make_raw(TOOLS_PY, "<user> q </user>", THINK + call_block(*calls))
    gold = convert.convert_record(raw, 0)["gold_calls"]
    again = convert.parse_call_lines(
        "\n".join(json.dumps({"name": c["name"], "parameters": c["arguments"]}) for c in gold)
    )
    assert again == gold


def test_convert_all_collects_exclusions() -> None:
    good = make_raw(
        TOOLS_PY, "<user> q </user>", THINK + call_block(("get_weather", {"city": "a"}))
    )
    bad = make_raw(TOOLS_PY, "<user> q </user>", "<think> x </think>")
    records, excluded = convert.convert_all([good, bad])
    assert [r["id"] for r in records] == ["rlla-0000"]
    assert excluded == [
        {"id": "rlla-0001", "reason": "no_call_or_response", "detail": "no_call_or_response"}
    ]


def test_jsonl_round_trip(tmp_path: Path) -> None:
    rows = [{"a": 1, "b": "é"}, {"a": 2, "b": None}]
    convert.write_jsonl(tmp_path / "sub" / "x.jsonl", rows)
    assert convert.read_jsonl(tmp_path / "sub" / "x.jsonl") == rows


def test_main_writes_outputs(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    raw_path = tmp_path / "raw.json"
    raw_path.write_text(
        json.dumps(
            [
                make_raw(
                    TOOLS_PY, "<user> q </user>", THINK + call_block(("get_weather", {"city": "a"}))
                )
            ]
        )
    )
    assert convert.main(["--raw", str(raw_path), "--out", str(tmp_path / "out")]) == 0
    assert len(convert.read_jsonl(tmp_path / "out" / "all.jsonl")) == 1
    assert "converted 1 / 1" in capsys.readouterr().out
