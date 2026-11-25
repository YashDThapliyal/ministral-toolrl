"""Turn ToolRL's text tool listings into JSON-schema function definitions, and validate them.

ToolRL lists tools as numbered blocks ("1. Name: ...", "Description: ...", "Parameters: {json}").
Parameter types come in two styles: JSON-schema names (ToolACE: "string", "array") and Python
annotations (xLAM and Hammer: "str, optional", "List[int]"). Both map onto JSON schema here.
"""

from __future__ import annotations

import json
import re
from typing import Any

from jsonschema import Draft202012Validator

TOOL_BLOCK_RE = re.compile(r"^\d+\. Name: ", re.M)
SECTION_START = "**Available Tools**"
SECTION_END = "**Steps for Each Turn**"

_SCALARS: dict[str, str] = {
    "string": "string",
    "str": "string",
    "integer": "integer",
    "int": "integer",
    "number": "number",
    "float": "number",
    "boolean": "boolean",
    "bool": "boolean",
    "object": "object",
    "dict": "object",
    "array": "array",
    "list": "array",
    "set": "array",
    "tuple": "array",
    "null": "null",
    "callable": "string",
    "any": "string",
}
_PY_GENERIC_RE = re.compile(r"^(\w+)\s*(?:\[(.*)\])?$")
OPTIONAL_DESC_RE = re.compile(r"\b(optional|defaults?)\b", re.I)
_JSON_TYPES = {"string", "integer", "number", "boolean", "object", "array", "null"}

# Python-only annotations. ToolACE also uses `int` and `float`, so those are not included.
PYTHON_STYLE_RE = re.compile(r"^(str|bool|list|set|List|Dict|Tuple|Callable|Union)\b|optional")


class ToolParseError(ValueError):
    """Raised when a tool listing cannot be turned into a valid function definition."""


def _split_top_level(text: str) -> list[str]:
    """Split a comma-separated type list, ignoring commas inside brackets."""
    parts: list[str] = []
    depth = 0
    current = ""
    for ch in text:
        if ch == "[":
            depth += 1
        elif ch == "]":
            depth -= 1
        if ch == "," and depth == 0:
            parts.append(current.strip())
            current = ""
        else:
            current += ch
    if current.strip():
        parts.append(current.strip())
    return parts


def python_type_to_schema(annotation: str) -> dict[str, Any]:
    """Map a Python type annotation like "List[int]" or "Union[int, float]" to JSON schema."""
    match = _PY_GENERIC_RE.match(annotation.strip())
    if not match:
        return {"type": "string"}
    head, inner = match.group(1).lower(), match.group(2)
    if head in ("union", "optional"):
        members = [python_type_to_schema(p) for p in _split_top_level(inner or "")]
        types = sorted({m["type"] for m in members if isinstance(m.get("type"), str)})
        if types == ["integer", "number"]:
            return {"type": "number"}
        return {"type": types[0] if len(types) == 1 else types} if types else {"type": "string"}
    base = _SCALARS.get(head, "string")
    schema: dict[str, Any] = {"type": base}
    if base == "array" and inner:
        members = _split_top_level(inner)
        if head in ("list", "set") and len(members) == 1:
            schema["items"] = python_type_to_schema(members[0])
    return schema


def type_to_schema(raw_type: Any) -> tuple[dict[str, Any], bool]:
    """Map one raw parameter type to (JSON schema fragment, is_optional)."""
    if isinstance(raw_type, list):
        types = [_SCALARS.get(str(t).lower(), "string") for t in raw_type]
        return {"type": types if len(types) > 1 else types[0]}, False
    text = str(raw_type).strip()
    parts = _split_top_level(text)
    optional = any(p.lower() == "optional" for p in parts[1:])
    head = parts[0] if parts else "string"
    if head.startswith("[") and head.endswith("]"):
        try:
            return type_to_schema(json.loads(head.replace("'", '"')))[0], optional
        except json.JSONDecodeError:
            return {"type": "string"}, optional
    return python_type_to_schema(head), optional


def coerce_default(default: Any, schema: dict[str, Any]) -> Any:
    """Convert a raw default to the parameter's declared type when that is unambiguous.

    ToolRL stores many defaults as strings ("1" for an integer); unparseable values are kept.
    """
    ptype = schema.get("type")
    if not isinstance(default, str):
        return default
    text = default.strip()
    try:
        if ptype == "integer" and re.fullmatch(r"[+-]?\d+", text):
            return int(text)
        if ptype == "number" and re.fullmatch(r"[+-]?(\d+(\.\d*)?|\.\d+)([eE][+-]?\d+)?", text):
            return float(text)
    except ValueError:
        return default
    if ptype == "boolean" and text.lower() in ("true", "false"):
        return text.lower() == "true"
    return default


def parse_parameters(params: dict[str, Any], python_style: bool) -> dict[str, Any]:
    """Build a JSON-schema `parameters` object from ToolRL's parameter dict.

    Python-style (xLAM, Hammer) tools mark optional parameters explicitly: a parameter is
    required when it is not marked optional, has no non-empty default, and its description
    does not call it optional or give a default. ToolACE tools carry no required
    information, so none is marked required.
    """
    properties: dict[str, Any] = {}
    required: list[str] = []
    for name, spec in params.items():
        spec = spec if isinstance(spec, dict) else {}
        schema, optional = type_to_schema(spec.get("type", "string"))
        prop: dict[str, Any] = dict(schema)
        if spec.get("description"):
            prop["description"] = str(spec["description"])
        default = spec.get("default", "")
        has_default = default not in ("", None)
        if has_default:
            prop["default"] = coerce_default(default, schema)
        properties[name] = prop
        described_optional = bool(OPTIONAL_DESC_RE.search(str(spec.get("description", ""))))
        if python_style and not (optional or has_default or described_optional):
            required.append(name)
    out: dict[str, Any] = {"type": "object", "properties": properties}
    if required:
        out["required"] = required
    return out


def tools_section(instruction: str) -> str:
    """Return the text of the "Available Tools" section of a ToolRL system prompt."""
    if SECTION_START not in instruction:
        raise ToolParseError("no Available Tools section")
    return instruction.split(SECTION_START, 1)[1].split(SECTION_END, 1)[0]


def raw_tool_blocks(instruction: str) -> list[tuple[str, str, dict[str, Any]]]:
    """Return (name, description, raw parameter dict) for every tool in the prompt."""
    section = tools_section(instruction)
    chunks = [c for c in TOOL_BLOCK_RE.split(section)[1:]]
    blocks: list[tuple[str, str, dict[str, Any]]] = []
    for chunk in chunks:
        name, _, rest = chunk.partition("\n")
        desc_part, sep, params_part = rest.partition("\nParameters: ")
        if not sep or not desc_part.startswith("Description: "):
            raise ToolParseError(f"malformed tool block for {name!r}")
        try:
            params = json.loads(params_part.strip())
        except json.JSONDecodeError as exc:
            raise ToolParseError(f"bad parameters JSON for {name!r}: {exc}") from exc
        if not isinstance(params, dict):
            raise ToolParseError(f"parameters for {name!r} is not an object")
        blocks.append((name.strip(), desc_part[len("Description: ") :].strip(), params))
    if not blocks:
        raise ToolParseError("no tools found")
    return blocks


Block = tuple[str, str, dict[str, Any]]


def has_python_types(blocks: list[Block]) -> bool:
    """True if any parameter type uses Python-only annotations (str, List[...], optional)."""
    for _, _, params in blocks:
        for spec in params.values():
            if isinstance(spec, dict) and PYTHON_STYLE_RE.search(str(spec.get("type", ""))):
                return True
    return False


def build_tools(blocks: list[Block], python_style: bool) -> list[dict[str, Any]]:
    """Turn parsed tool blocks into OpenAI/Mistral function definitions."""
    return [
        {
            "type": "function",
            "function": {
                "name": name,
                "description": desc,
                "parameters": parse_parameters(params, python_style),
            },
        }
        for name, desc, params in blocks
    ]


def validate_tool(tool: dict[str, Any]) -> None:
    """Raise ToolParseError unless the tool is a valid JSON-schema function definition."""
    if tool.get("type") != "function" or not isinstance(tool.get("function"), dict):
        raise ToolParseError("tool must be {'type': 'function', 'function': {...}}")
    fn = tool["function"]
    if not isinstance(fn.get("name"), str) or not fn["name"]:
        raise ToolParseError("tool name must be a non-empty string")
    params = fn.get("parameters")
    if not isinstance(params, dict) or params.get("type") != "object":
        raise ToolParseError(f"{fn['name']}: parameters must be a JSON-schema object")
    try:
        Draft202012Validator.check_schema(params)
    except Exception as exc:  # jsonschema raises SchemaError subclasses
        raise ToolParseError(f"{fn['name']}: invalid JSON schema: {exc}") from exc
    for pname, prop in params.get("properties", {}).items():
        ptype = prop.get("type")
        types = ptype if isinstance(ptype, list) else [ptype]
        if not all(t in _JSON_TYPES for t in types):
            raise ToolParseError(f"{fn['name']}.{pname}: unknown type {ptype!r}")
    for req in params.get("required", []):
        if req not in params.get("properties", {}):
            raise ToolParseError(f"{fn['name']}: required {req!r} not in properties")
