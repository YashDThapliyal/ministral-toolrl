"""Tests for src.data.schema: ToolRL tool listings to JSON-schema function definitions."""

import json

import pytest

from src.data import schema


def _instruction(*tools: tuple[str, str, dict]) -> str:
    body = "\n".join(
        f"{i}. Name: {n}\nDescription: {d}\nParameters: {json.dumps(p)}"
        for i, (n, d, p) in enumerate(tools, 1)
    )
    return (
        f"Intro\n\n**Available Tools**\nIn your response...\n{body}\n\n**Steps for Each Turn**\n..."
    )


@pytest.mark.parametrize(
    ("raw", "expected", "optional"),
    [
        ("string", {"type": "string"}, False),
        ("str", {"type": "string"}, False),
        ("str, optional", {"type": "string"}, True),
        ("int, optional, default=100", {"type": "integer"}, True),
        ("float", {"type": "number"}, False),
        ("bool", {"type": "boolean"}, False),
        ("dict", {"type": "object"}, False),
        ("List[int]", {"type": "array", "items": {"type": "integer"}}, False),
        (
            "List[List[float]]",
            {"type": "array", "items": {"type": "array", "items": {"type": "number"}}},
            False,
        ),
        ("List[Union[int, float]]", {"type": "array", "items": {"type": "number"}}, False),
        ("Tuple[float, float]", {"type": "array"}, False),
        ("Callable[[float], float]", {"type": "string"}, False),
        ("set", {"type": "array"}, False),
        (["integer", "null"], {"type": ["integer", "null"]}, False),
        ("['string', 'null']", {"type": ["string", "null"]}, False),
        ("weird-thing", {"type": "string"}, False),
    ],
)
def test_type_to_schema(raw: object, expected: dict, optional: bool) -> None:
    assert schema.type_to_schema(raw) == (expected, optional)


def test_union_of_distinct_types_gives_type_list() -> None:
    assert schema.python_type_to_schema("Union[str, int]") == {"type": ["integer", "string"]}


def test_parse_parameters_python_style_marks_required() -> None:
    params = {
        "a": {"description": "A", "type": "str", "default": ""},
        "b": {"description": "B", "type": "int, optional", "default": ""},
        "c": {"description": "C", "type": "int", "default": "7"},
        "d": {"description": "D. Defaults to None.", "type": "str", "default": ""},
        "e": {"description": "E. Optional.", "type": "str", "default": ""},
    }
    out = schema.parse_parameters(params, python_style=True)
    assert out["required"] == ["a"]
    assert out["properties"]["a"] == {"type": "string", "description": "A"}
    assert "default" not in out["properties"]["b"]
    assert out["properties"]["c"]["default"] == 7


@pytest.mark.parametrize(
    ("default", "ptype", "expected"),
    [
        ("1", "integer", 1),
        ("-3", "integer", -3),
        ("1.5", "number", 1.5),
        ("2", "number", 2.0),
        ("True", "boolean", True),
        ("false", "boolean", False),
        ("abc", "integer", "abc"),
        ("x", "string", "x"),
        (5, "integer", 5),
    ],
)
def test_coerce_default(default: object, ptype: str, expected: object) -> None:
    assert schema.coerce_default(default, {"type": ptype}) == expected


def test_parse_parameters_toolace_style_has_no_required() -> None:
    out = schema.parse_parameters({"a": {"type": "string", "default": ""}}, python_style=False)
    assert "required" not in out


def test_build_tools_and_validate() -> None:
    ins = _instruction(
        ("get_x", "Get X", {"q": {"description": "query", "type": "str", "default": ""}}),
        ("noargs", "No args", {}),
    )
    blocks = schema.raw_tool_blocks(ins)
    assert schema.has_python_types(blocks) is True
    tools = schema.build_tools(blocks, python_style=True)
    assert [t["function"]["name"] for t in tools] == ["get_x", "noargs"]
    for t in tools:
        schema.validate_tool(t)


def test_int_float_only_is_not_python_style() -> None:
    ins = _instruction(("t", "d", {"a": {"type": "int"}, "b": {"type": "float"}}))
    assert schema.has_python_types(schema.raw_tool_blocks(ins)) is False


def test_multiline_description_is_kept() -> None:
    ins = _instruction(("t", "line one\nline two", {"a": {"type": "string"}}))
    blocks = schema.raw_tool_blocks(ins)
    assert blocks[0][1] == "line one\nline two"


def test_missing_section_raises() -> None:
    with pytest.raises(schema.ToolParseError):
        schema.raw_tool_blocks("no tools here")


def test_bad_parameters_json_raises() -> None:
    ins = (
        "**Available Tools**\n1. Name: t\nDescription: d\nParameters: {not json}\n"
        "**Steps for Each Turn**"
    )
    with pytest.raises(schema.ToolParseError):
        schema.raw_tool_blocks(ins)


@pytest.mark.parametrize(
    "tool",
    [
        {"type": "nope", "function": {}},
        {"type": "function", "function": {"name": "", "parameters": {"type": "object"}}},
        {"type": "function", "function": {"name": "t", "parameters": {"type": "array"}}},
        {
            "type": "function",
            "function": {
                "name": "t",
                "parameters": {"type": "object", "properties": {"a": {"type": "str"}}},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "t",
                "parameters": {"type": "object", "properties": {}, "required": ["zz"]},
            },
        },
    ],
)
def test_validate_tool_rejects(tool: dict) -> None:
    with pytest.raises(schema.ToolParseError):
        schema.validate_tool(tool)
