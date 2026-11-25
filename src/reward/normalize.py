"""Value normalization for comparing predicted and gold tool-call arguments.

Equal after normalization:
- numbers and numeric strings, compared exactly as decimals: 5 == 5.0 == "5" == " 5.0 ";
  long ids never collide ("103582791456222882" != "103582791456222883") and strings with
  leading zeros stay strings ("007" != 7, "02134" != "2134")
- booleans and boolean strings: True == "true" == "True"
- strings with different surrounding or repeated internal whitespace
- strings holding JSON lists or objects and the parsed value: "[1, 2]" == [1, 2]
- enum-like strings (letters, "_" and "-" only, up to 32 chars) compared case-insensitively:
  "Celsius" == "celsius"; other strings ("CAM123", "New York") stay case-sensitive
- dicts compare key by key regardless of key order; lists compare element-wise in order
"""

from __future__ import annotations

import json
import math
import re
from decimal import Decimal
from typing import Any

_NUMBER_RE = re.compile(r"^[+-]?(\d+(\.\d*)?|\.\d+)([eE][+-]?\d+)?$")
_LEADING_ZERO_RE = re.compile(r"^[+-]?0\d")
_MAX_NUMBER_CHARS = 100
_ENUM_RE = re.compile(r"^[A-Za-z_-]{1,32}$")
_WS_RE = re.compile(r"\s+")

Canonical = tuple[Any, ...]


def _num(value: int | float | str) -> Canonical:
    """Exact canonical number: Decimal of an int, of a float's shortest repr, or of the text.

    Callers pass ints, finite or non-finite floats, or strings already matched by _NUMBER_RE,
    so the Decimal constructor cannot fail.
    """
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return ("num", str(value))
        value = repr(value)
    sign, digits, exponent = Decimal(value).as_tuple()  # exact; no context rounding
    kept = list(digits)
    while len(kept) > 1 and kept[-1] == 0:
        kept.pop()
        exponent += 1
    if kept == [0]:
        sign, exponent = 0, 0
    return ("num", f"{'-' if sign else ''}{''.join(map(str, kept))}e{exponent}")


def _string(value: str) -> Canonical:
    text = _WS_RE.sub(" ", value).strip()
    lowered = text.lower()
    if lowered in ("true", "false"):
        return ("bool", lowered == "true")
    if (
        len(text) <= _MAX_NUMBER_CHARS
        and _NUMBER_RE.match(text)
        and not _LEADING_ZERO_RE.match(text)
    ):
        return _num(text.lstrip("+"))
    if text[:1] in ("[", "{"):
        try:
            return normalize_value(json.loads(text))
        except (ValueError, RecursionError):
            pass
    if _ENUM_RE.match(text):
        return ("str", lowered)
    return ("str", text)


def normalize_value(value: Any) -> Canonical:
    """Map a JSON-like value to a canonical, hashable form (see module docstring)."""
    if value is None:
        return ("null",)
    if isinstance(value, bool):
        return ("bool", value)
    if isinstance(value, int | float):
        return _num(value)
    if isinstance(value, str):
        return _string(value)
    if isinstance(value, list | tuple):
        return ("list", tuple(normalize_value(v) for v in value))
    if isinstance(value, dict):
        return ("dict", tuple(sorted((str(k), normalize_value(v)) for k, v in value.items())))
    return ("str", str(value))


def values_equal(a: Any, b: Any) -> bool:
    """True if two argument values are equal after normalization."""
    return normalize_value(a) == normalize_value(b)


def normalize_call(call: dict[str, Any]) -> Canonical:
    """Canonical form of a whole call {"name", "arguments"} (argument order ignored)."""
    return (call["name"], normalize_value(call.get("arguments", {})))
