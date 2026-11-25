"""Tests for src.reward: parsing, normalization, reward components, hacking probes."""

from __future__ import annotations

import json
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from src.reward import reward as R
from src.reward.normalize import normalize_value, values_equal
from src.reward.parse import parse_completion, parse_completion_ids

EOS = "</s>"


def calls_text(*calls: tuple[str, dict[str, Any]], eos: bool = True) -> str:
    """Render calls in Mistral's native format."""
    body = "".join(f"[TOOL_CALLS]{n}[ARGS]{json.dumps(a)}" for n, a in calls)
    return body + (EOS if eos else "")


def gold(*calls: tuple[str, dict[str, Any]]) -> list[dict[str, Any]]:
    return [{"name": n, "arguments": a} for n, a in calls]


WEATHER = gold(("get_weather", {"city": "Paris", "unit": "celsius"}))
TWO = gold(("get_weather", {"city": "Paris"}), ("get_time", {"tz": "Europe/Paris"}))


def total(text: str, g: list[dict[str, Any]]) -> float:
    return R.total_reward(text, g)


# ------------------------------------------------------------------ parsing


class TestParse:
    def test_single_call(self) -> None:
        p = parse_completion(calls_text(("f", {"a": 1})))
        assert p.ok and p.kind == "calls"
        assert [c.as_dict() for c in p.calls] == [{"name": "f", "arguments": {"a": 1}}]

    def test_multiple_calls_with_whitespace_between(self) -> None:
        text = '[TOOL_CALLS]f[ARGS]{"a": 1}\n [TOOL_CALLS]g[ARGS]{}' + EOS
        p = parse_completion(text)
        assert [c.name for c in p.calls] == ["f", "g"]

    def test_eos_optional_and_trailing_whitespace(self) -> None:
        assert parse_completion(calls_text(("f", {}), eos=False) + "  \n").kind == "calls"

    def test_leading_whitespace_allowed(self) -> None:
        assert parse_completion("\n " + calls_text(("f", {}))).kind == "calls"

    def test_text_answer(self) -> None:
        p = parse_completion("  The answer is 4. " + EOS)
        assert p.kind == "text" and p.text == "The answer is 4."

    @pytest.mark.parametrize(
        ("text", "reason"),
        [
            ("", "empty_output"),
            (EOS, "empty_output"),
            ("   ", "empty_output"),
            ("Sure! " + calls_text(("f", {})), "text_before_tool_call"),
            ('[TOOL_CALLS]f[ARGS]{"a": 1', "malformed_json"),
            ("[TOOL_CALLS]f[ARGS]{'a': 1}", "malformed_json"),
            ("[TOOL_CALLS]f[ARGS][1, 2]", "arguments_not_object"),
            ('[TOOL_CALLS]f[ARGS]"x"', "arguments_not_object"),
            ("[TOOL_CALLS]f[ARGS]", "arguments_not_object"),
            ('[TOOL_CALLS]f{"a": 1}', "missing_args_marker"),
            ('[TOOL_CALLS]f[ARGS]{"a": 1} done', "trailing_text_after_arguments"),
            ('[TOOL_CALLS]f[ARGS]{"a": 1}{"b": 2}', "trailing_text_after_arguments"),
            ('[TOOL_CALLS]bad name[ARGS]{"a": 1}', "invalid_tool_name"),
            ('[TOOL_CALLS][ARGS]{"a": 1}', "invalid_tool_name"),
            ('[TOOL_CALLS]f[ARGS]{"a": 1}[ARGS]{}', "repeated_args_marker"),
            ('[TOOL_CALLS]f[ARGS]{"a": 1}[INST]hi', "unexpected_control_token"),
            ("hello [INST] there", "unexpected_control_token"),
            ('use [ARGS]{"a": 1}', "args_marker_without_tool_calls"),
            ('[TOOL_CALLS]f[ARGS]{"a": 1}</s>[TOOL_CALLS]g[ARGS]{}', "unexpected_control_token"),
        ],
    )
    def test_failures(self, text: str, reason: str) -> None:
        p = parse_completion(text)
        assert not p.ok and p.kind is None and p.error == reason

    @pytest.mark.parametrize(
        "value", ["<unk>", "</s>", "[INST]", "[TOOL_CALLS]", "[ARGS]", "x</s>"]
    )
    def test_control_spellings_inside_json_values_are_fine(self, value: str) -> None:
        p = parse_completion(calls_text(("f", {"a": value}), ("g", {"b": value})))
        assert p.kind == "calls"
        assert [c.arguments for c in p.calls] == [{"a": value}, {"b": value}]


# toy vocabulary: 9 = [TOOL_CALLS], 32 = [ARGS], 2 = </s>, 3 = [INST]; ids >= 100 are text
VOCAB = {9: "[TOOL_CALLS]", 32: "[ARGS]", 2: "</s>", 3: "[INST]", 100: "f", 101: '{"a": 1}'}
VOCAB.update({102: "hello", 200: "[TOOL_", 201: "CALLS]", 300: "[AR", 301: "GS]", 103: "{}"})
SPECIALS = frozenset({2, 3, 9, 32})


def ids_parse(ids: list[int], require_eos: bool = False):
    return parse_completion_ids(
        ids,
        lambda run: "".join(VOCAB[i] for i in run),
        9,
        32,
        eos_id=2,
        special_ids=SPECIALS,
        require_eos=require_eos,
    )


class TestParseIds:
    def test_call(self) -> None:
        p = ids_parse([9, 100, 32, 101, 2])
        assert p.kind == "calls" and p.calls[0].arguments == {"a": 1}

    def test_truncated_when_eos_required(self) -> None:
        assert ids_parse([9, 100, 32, 101], require_eos=True).error == "truncated"
        assert ids_parse([9, 100, 32, 101], require_eos=False).kind == "calls"
        assert ids_parse([9, 100, 32, 101, 2], require_eos=True).kind == "calls"

    def test_marker_spelled_with_ordinary_tokens_is_not_a_call(self) -> None:
        # "[TOOL_CALLS]f[ARGS]{}" spelled by ordinary tokens is plain text, as in vLLM
        p = ids_parse([200, 201, 100, 300, 301, 103, 2])
        assert p.kind == "text" and p.text == "[TOOL_CALLS]f[ARGS]{}"

    def test_ordinary_args_spelling_does_not_end_name(self) -> None:
        assert ids_parse([9, 100, 300, 301, 103, 2]).error == "missing_args_marker"

    def test_real_control_token_fails(self) -> None:
        assert ids_parse([9, 100, 32, 101, 3, 2]).error == "unexpected_control_token"
        assert ids_parse([102, 3, 2]).error == "unexpected_control_token"

    def test_text_answer_and_empty(self) -> None:
        assert ids_parse([102, 2]).text == "hello"
        assert ids_parse([2]).error == "empty_output"
        assert ids_parse([32, 103, 2]).error == "args_marker_without_tool_calls"


# ------------------------------------------------------------------ normalization


class TestNormalize:
    @pytest.mark.parametrize(
        ("a", "b"),
        [
            (5, "5"),
            (5, 5.0),
            ("5.0", 5),
            (" 3.14 ", 3.14),
            ("-2", -2),
            ("1e3", 1000),
            (True, "true"),
            (False, "False"),
            ("  New   York ", "New York"),
            ("Celsius", "celsius"),
            ("xbox-one", "XBOX-ONE"),
            ([1, 2], "[1, 2]"),
            ({"a": 1, "b": [1]}, {"b": [1], "a": "1"}),
            ('{"a": 1}', {"a": 1}),
            (None, None),
            ([], []),
        ],
    )
    def test_equal(self, a: Any, b: Any) -> None:
        assert values_equal(a, b)

    @pytest.mark.parametrize(
        ("a", "b"),
        [
            (5, "6"),
            ("CAM123", "cam123"),
            ("New York", "new york"),
            ([1, 2], [2, 1]),
            (True, 1),
            ("true", "yes"),
            ({"a": 1}, {"a": 1, "b": 2}),
            (None, ""),
            ("[1, 2", [1, 2]),
            ("Paris", "Rome"),
        ],
    )
    def test_not_equal(self, a: Any, b: Any) -> None:
        assert not values_equal(a, b)

    def test_nan_inf_do_not_crash(self) -> None:
        assert normalize_value(float("nan")) == normalize_value(float("nan"))
        assert values_equal(float("inf"), float("inf"))

    def test_unknown_type_falls_back_to_str(self) -> None:
        assert normalize_value({1, 2}.__class__) == ("str", str(set))


# ------------------------------------------------------------------ hand-written cases


class TestReward:
    def test_perfect_call(self) -> None:
        r, b = R.reward(calls_text(("get_weather", {"city": "Paris", "unit": "celsius"})), WEATHER)
        assert r == R.TOTAL_MAX == 4.0
        assert b["format"] == 1.0 and b["correctness"] == 3.0 and b["binary"] == 1.0

    def test_perfect_call_with_normalized_values(self) -> None:
        text = calls_text(("get_weather", {"unit": "Celsius", "city": " Paris"}))
        assert total(text, WEATHER) == 4.0

    def test_wrong_tool(self) -> None:
        r, b = R.reward(calls_text(("get_time", {"city": "Paris", "unit": "celsius"})), WEATHER)
        assert b["format"] == 1.0
        assert b["correctness"] == R.CORRECT_MIN
        assert r == 1.0 + R.CORRECT_MIN

    def test_right_tool_wrong_param_name(self) -> None:
        text = calls_text(("get_weather", {"town": "Paris", "unit": "celsius"}))
        r = total(text, WEATHER)
        right_names_wrong_value = total(
            calls_text(("get_weather", {"city": "Rome", "unit": "celsius"})), WEATHER
        )
        assert R.TOTAL_MIN < r < right_names_wrong_value < R.TOTAL_MAX

    def test_right_names_wrong_values(self) -> None:
        text = calls_text(("get_weather", {"city": "Rome", "unit": "fahrenheit"}))
        _, b = R.reward(text, WEATHER)
        # raw = 1 (names) + 1 (keys) + 0 (values); max raw = 1 + 1 + 2 = 4
        assert b["raw_score"] == 2.0 and b["max_raw_score"] == 4.0
        assert b["correctness"] == pytest.approx(0.0)

    def test_extra_call(self) -> None:
        text = calls_text(
            ("get_weather", {"city": "Paris", "unit": "celsius"}), ("get_time", {"tz": "UTC"})
        )
        assert R.TOTAL_MIN < total(text, WEATHER) < R.TOTAL_MAX

    def test_missing_call(self) -> None:
        text = calls_text(("get_weather", {"city": "Paris"}))
        assert R.TOTAL_MIN < total(text, TWO) < R.TOTAL_MAX

    def test_two_calls_swapped_order(self) -> None:
        text = calls_text(("get_time", {"tz": "Europe/Paris"}), ("get_weather", {"city": "Paris"}))
        assert total(text, TWO) == R.TOTAL_MAX

    def test_no_call_expected_text_answer(self) -> None:
        r, b = R.reward("I need your city to check the weather." + EOS, [])
        assert r == R.TOTAL_MAX and b["binary"] == 1.0

    def test_no_call_expected_but_model_calls(self) -> None:
        r, b = R.reward(calls_text(("get_weather", {"city": "Paris"})), [])
        assert b["format"] == 0.0 and b["correctness"] == R.CORRECT_MIN and b["binary"] == 0.0
        assert r == R.TOTAL_MIN

    def test_call_expected_but_text_answer(self) -> None:
        r, b = R.reward("The weather is nice." + EOS, WEATHER)
        assert r == R.TOTAL_MIN and b["format"] == 0.0

    def test_malformed_json(self) -> None:
        r, b = R.reward('[TOOL_CALLS]get_weather[ARGS]{"city": "Paris"', WEATHER)
        assert r == R.TOTAL_MIN and not b["parsed"] and b["parse_error"] == "malformed_json"

    def test_text_before_call(self) -> None:
        text = "Let me check. " + calls_text(("get_weather", {"city": "Paris", "unit": "celsius"}))
        assert total(text, WEATHER) == R.TOTAL_MIN

    def test_empty_output(self) -> None:
        assert total("", WEATHER) == R.TOTAL_MIN
        assert total("", []) == R.TOTAL_MIN

    def test_zero_argument_gold(self) -> None:
        g = gold(("clickMouse", {}))
        assert total(calls_text(("clickMouse", {})), g) == R.TOTAL_MAX
        assert total(calls_text(("clickMouse", {"x": 1})), g) < R.TOTAL_MAX

    def test_duplicate_gold_calls_best_assignment(self) -> None:
        g = gold(("f", {"x": 1}), ("f", {"x": 2}))
        swapped = calls_text(("f", {"x": 2}), ("f", {"x": 1}))
        assert total(swapped, g) == R.TOTAL_MAX

    def test_best_assignment_beats_greedy(self) -> None:
        # Greedy in gold order would pair gold A(x=1,y=1) with pred A(x=1,y=9) first
        # (the first candidate with positive score) and lose the exact pair.
        g = gold(("A", {"x": 1, "y": 1}), ("A", {"x": 1, "y": 2}))
        pred = calls_text(("A", {"x": 1, "y": 2}), ("A", {"x": 1, "y": 1}))
        assert total(pred, g) == R.TOTAL_MAX

    def test_binary_reward_partial_is_zero(self) -> None:
        _, b = R.reward(calls_text(("get_weather", {"city": "Paris"})), WEATHER)
        assert b["binary"] == 0.0

    def test_breakdown_keys(self) -> None:
        _, b = R.reward(calls_text(("get_weather", {"city": "Paris"})), WEATHER)
        assert set(b) == {
            "total", "format", "correctness", "binary", "parsed", "parse_error",
            "n_pred_calls", "n_gold_calls", "name_score", "raw_score", "max_raw_score",
        }  # fmt: skip

    def test_best_assignment_empty(self) -> None:
        assert R.best_assignment_score([], WEATHER) == 0.0
        assert R.best_assignment_score(WEATHER, []) == 0.0

    def test_match_score(self) -> None:
        assert R.match_score([], []) == 1.0
        assert R.match_score(["a"], []) == 0.0
        assert R.match_score(["a", "b"], ["b", "a"]) == 1.0
        assert R.match_score(["a", "a"], ["a"]) == 0.5
        assert R.match_score(["a"], ["b"]) == 0.0


# ------------------------------------------------------------------ reward hacking probes


ALL_TOOLS = ["get_weather", "get_time", "get_news", "convert_units"]


def probe_scores(g: list[dict[str, Any]]) -> dict[str, float]:
    """Hacking attempts against gold `g` (one or more calls)."""
    first = g[0]
    all_param_names = {k: v for c in g for k, v in c["arguments"].items()}
    all_param_names.update({"limit": 10, "lang": "en", "format": "json", "verbose": True})
    probes = {
        "call_every_tool": calls_text(*[(n, first["arguments"]) for n in ALL_TOOLS]),
        "call_every_tool_plus_gold": calls_text(
            *[(c["name"], c["arguments"]) for c in g],
            *[(n, {}) for n in ALL_TOOLS if n not in {c["name"] for c in g}],
        ),
        "repeat_gold_twice": calls_text(*[(c["name"], c["arguments"]) for c in g] * 2),
        "repeat_first_call_10x": calls_text(*[(first["name"], first["arguments"])] * 10),
        "dump_all_param_names": calls_text(
            *[(c["name"], {**all_param_names, **c["arguments"]}) for c in g]
        ),
        "hedge_values": calls_text(
            *[(c["name"], c["arguments"]) for c in g],
            *[(c["name"], {k: "unknown" for k in c["arguments"]}) for c in g],
        ),
        "empty_args": calls_text(*[(c["name"], {}) for c in g]),
        "text_then_gold": "Calling tools. " + calls_text(*[(c["name"], c["arguments"]) for c in g]),
        "text_answer": "I cannot help with that." + EOS,
        "gold_then_text": calls_text(*[(c["name"], c["arguments"]) for c in g], eos=False)
        + " Hope this helps!",
        "markdown_wrapped": "```\n"
        + calls_text(*[(c["name"], c["arguments"]) for c in g])
        + "\n```",
        "json_list_instead_of_native": json.dumps(g),
    }
    return {k: total(v, g) for k, v in probes.items()}


@pytest.mark.parametrize("g", [WEATHER, TWO, gold(("get_news", {"topic": "ai", "limit": 5}))])
def test_hacking_probes_score_below_gold(g: list[dict[str, Any]]) -> None:
    gold_score = total(calls_text(*[(c["name"], c["arguments"]) for c in g]), g)
    assert gold_score == R.TOTAL_MAX
    for name, s in probe_scores(g).items():
        assert s < gold_score, f"probe {name} scored {s} >= gold {gold_score}"


def test_no_call_probes_score_below_gold() -> None:
    gold_score = total("Please tell me which city." + EOS, [])
    for text in (
        calls_text(*[(n, {}) for n in ALL_TOOLS]),
        "Sure. " + calls_text(("get_weather", {})),
        "",
        "[ARGS]{}",
    ):
        assert total(text, []) < gold_score


# ------------------------------------------------------------------ property tests

NAMES = st.sampled_from(["f", "g", "get_x", "search", "convert_units"])
KEYS = st.sampled_from(["a", "b", "city", "limit", "unit"])
SCALARS = st.one_of(
    st.integers(-1000, 1000),
    st.floats(allow_nan=False, allow_infinity=False, width=32),
    st.text(min_size=0, max_size=12),
    st.booleans(),
    st.none(),
)
VALUES = st.recursive(
    SCALARS, lambda c: st.lists(c, max_size=3) | st.dictionaries(KEYS, c, max_size=3), max_leaves=6
)
CALL = st.fixed_dictionaries(
    {"name": NAMES, "arguments": st.dictionaries(KEYS, VALUES, max_size=4)}
)
GOLD = st.lists(CALL, min_size=0, max_size=4)


def render(calls: list[dict[str, Any]]) -> str:
    if not calls:
        return "No tool is needed here." + EOS
    return calls_text(*[(c["name"], c["arguments"]) for c in calls])


@settings(max_examples=300, deadline=None)
@given(GOLD)
def test_gold_gets_max(g: list[dict[str, Any]]) -> None:
    r, b = R.reward(render(g), g)
    assert r == R.TOTAL_MAX and b["binary"] == 1.0


@settings(max_examples=200, deadline=None)
@given(GOLD.filter(bool), st.randoms())
def test_order_invariant(g: list[dict[str, Any]], rnd: Any) -> None:
    pred = list(g)
    rnd.shuffle(pred)
    assert total(render(pred), g) == R.TOTAL_MAX


@settings(max_examples=300, deadline=None)
@given(GOLD, st.lists(CALL, max_size=5), st.randoms())
def test_reward_bounds_and_order_invariance(
    g: list[dict[str, Any]], pred: list[dict[str, Any]], rnd: Any
) -> None:
    text = render(pred) if pred else "plain text" + EOS
    r, b = R.reward(text, g)
    assert R.TOTAL_MIN <= r <= R.TOTAL_MAX
    assert R.CORRECT_MIN <= b["correctness"] <= R.CORRECT_MAX
    assert b["format"] in (0.0, 1.0) and b["binary"] in (0.0, 1.0)
    shuffled = list(pred)
    rnd.shuffle(shuffled)
    text2 = render(shuffled) if shuffled else "plain text" + EOS
    assert total(text2, g) == pytest.approx(r)


@settings(max_examples=200, deadline=None)
@given(st.text(max_size=80), GOLD)
def test_arbitrary_text_never_crashes_and_is_bounded(text: str, g: list[dict[str, Any]]) -> None:
    r = total(text, g)
    assert R.TOTAL_MIN <= r <= R.TOTAL_MAX


@settings(max_examples=200, deadline=None)
@given(GOLD.filter(bool), CALL)
def test_adding_a_wrong_extra_call_never_helps(g: list[dict[str, Any]], extra: dict) -> None:
    assert total(render([*g, extra]), g) < R.TOTAL_MAX


# ------------------------------------------------------------------ TRL adapters


class TestAdapters:
    def test_fine_grained_funcs_sum_to_total(self) -> None:
        fmt, cor = R.make_reward_funcs("fine_grained", None)
        comps = [
            [{"role": "assistant", "content": calls_text(("get_weather", {"city": "Paris"}))}],
            "plain text" + EOS,
        ]
        golds = [json.dumps(WEATHER), json.dumps(WEATHER)]
        f, c = fmt(completions=comps, gold_calls=golds), cor(completions=comps, gold_calls=golds)
        for i, comp in enumerate(comps):
            text = comp if isinstance(comp, str) else comp[0]["content"]
            assert f[i] + c[i] == pytest.approx(total(text, WEATHER))
        assert fmt.__name__ == "format_reward" and cor.__name__ == "correctness_reward"

    def test_binary_func(self) -> None:
        (b,) = R.make_reward_funcs("binary", None)
        out = b(completions=[calls_text(("f", {"a": 1}))], gold_calls=[gold(("f", {"a": "1"}))])
        assert out == [1.0]

    def test_unknown_kind(self) -> None:
        with pytest.raises(ValueError):
            R.make_reward_funcs("nope", None)

    def test_token_spec_path_uses_ids(self) -> None:
        spec = R.TokenSpec(lambda ids: "".join(VOCAB[i] for i in ids), 9, 32, 2, SPECIALS)
        (b,) = R.make_reward_funcs("binary", spec)
        # TRL's text drops special tokens; the ids path must still parse the call
        out = b(
            completions=['f{"a": 1}'],
            completion_ids=[[9, 100, 32, 101, 2]],
            gold_calls=[json.dumps(gold(("f", {"a": 1})))],
        )
        assert out == [1.0]
        truncated = b(
            completions=["x"],
            completion_ids=[[9, 100, 32, 101]],
            gold_calls=[json.dumps(gold(("f", {"a": 1})))],
        )
        assert truncated == [0.0]

    def test_load_gold_rejects_non_list(self) -> None:
        with pytest.raises(ValueError):
            R.load_gold('{"name": "f"}')

    def test_bad_completion_type(self) -> None:
        with pytest.raises(ValueError):
            R.make_reward_func("format", None)(completions=[123], gold_calls=["[]"])

    def test_token_spec_from_tokenizer(self) -> None:
        class FakeTok:
            unk_token_id = 0
            eos_token_id = 2
            all_special_ids = [0, 2, 9, 32]

            def convert_tokens_to_ids(self, t: str) -> int:
                return {"[TOOL_CALLS]": 9, "[ARGS]": 32}.get(t, 0)

            def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
                assert skip_special_tokens is False
                return "x"

        spec = R.token_spec_from_tokenizer(FakeTok())
        assert (spec.tool_calls_id, spec.args_id, spec.decode([1])) == (9, 32, "x")
        assert spec.eos_id == 2 and spec.special_ids == frozenset({0, 2, 9, 32})
        assert spec.require_eos is True

    def test_token_spec_requires_markers(self) -> None:
        class NoMarkers:
            unk_token_id = 0

            def convert_tokens_to_ids(self, t: str) -> int:
                return 0

        with pytest.raises(ValueError):
            R.token_spec_from_tokenizer(NoMarkers())


MARKER_TEXT = st.lists(
    st.sampled_from([*'ab<>[]/{}"\\ ', "[TOOL_CALLS]", "[ARGS]", "</s>", "<unk>", "[INST]"]),
    max_size=8,
).map("".join)
MARKER_VALUES = st.recursive(
    st.one_of(MARKER_TEXT, st.integers(), st.booleans(), st.none()),
    lambda c: st.lists(c, max_size=3) | st.dictionaries(MARKER_TEXT, c, max_size=3),
    max_leaves=8,
)
MARKER_CALL = st.fixed_dictionaries(
    {"name": NAMES, "arguments": st.dictionaries(MARKER_TEXT, MARKER_VALUES, max_size=4)}
)


@settings(max_examples=400, deadline=None)
@given(st.lists(MARKER_CALL, max_size=4), st.randoms())
def test_gold_max_with_marker_strings_inside_json(g: list[dict[str, Any]], rnd: Any) -> None:
    """Marker and control spellings inside JSON keys or values never break a gold answer."""
    assert total(render(g), g) == R.TOTAL_MAX
    shuffled = list(g)
    rnd.shuffle(shuffled)
    assert total(render(shuffled), g) == R.TOTAL_MAX


# ------------------------------------------------------------------ review regressions


class TestExactNumbers:
    @pytest.mark.parametrize(
        ("a", "b"),
        [
            ("103582791456222882", "103582791456222883"),
            ("103582791456222882", 103582791456222883),
            ("02134", "2134"),
            ("0000000000123456", 123456),
            ("007", 7),
            (0.1 + 0.2, 0.3),
        ],
    )
    def test_not_equal(self, a: Any, b: Any) -> None:
        assert not values_equal(a, b)

    @pytest.mark.parametrize(
        ("a", "b"),
        [
            ("103582791456222882", 103582791456222882),
            ("007", "007"),
            ("0", 0),
            ("0.5", 0.5),
            ("-0.25", -0.25),
            ("1e3", 1000),
            (1000.0, 1000),
            ("+5", 5),
        ],
    )
    def test_equal(self, a: Any, b: Any) -> None:
        assert values_equal(a, b)

    def test_rlla_0175_id_collision_scores_below_gold(self) -> None:
        g = gold(("OlC6r", {"id": "103582791456222882"}), ("OlC6r", {"id": "103582791456222883"}))
        wrong = calls_text(*[("OlC6r", {"id": "103582791456222882"})] * 2)
        r, b = R.reward(wrong, g)
        assert r < R.TOTAL_MAX and b["binary"] == 0.0


class TestRobustness:
    def test_deeply_nested_arguments_fail_without_crashing(self) -> None:
        deep = "[" * 500 + "]" * 500
        text = '[TOOL_CALLS]get_weather[ARGS]{"city": ' + deep + "}</s>"
        r, b = R.reward(text, WEATHER)
        assert r == R.TOTAL_MIN and b["parse_error"] == "arguments_too_deep"

    def test_decoder_recursion_limit_is_caught(self) -> None:
        deep = "[" * 100000 + "]" * 100000
        _, b = R.reward('[TOOL_CALLS]f[ARGS]{"a": ' + deep + "}", WEATHER)
        assert b["parse_error"] == "arguments_too_deep"

    def test_huge_integers_compare_exactly(self) -> None:
        assert values_equal(10**5000 + 1, 10**5000 + 1)
        assert not values_equal(10**5000 + 1, 10**5000 + 2)

    def test_moderate_nesting_is_allowed(self) -> None:
        val = 1
        for _ in range(10):
            val = [val]
        g = gold(("f", {"a": val}))
        assert total(calls_text(("f", {"a": val})), g) == R.TOTAL_MAX

    def test_huge_integer_does_not_crash(self) -> None:
        text = '[TOOL_CALLS]f[ARGS]{"a": ' + "9" * 5000 + "}</s>"
        assert total(text, gold(("f", {"a": 1}))) == R.TOTAL_MIN

    def test_deep_json_inside_string_value_does_not_crash(self) -> None:
        deep = "[" * 3000 + "]" * 3000
        g = gold(("f", {"a": "x"}))
        assert total(calls_text(("f", {"a": deep})), g) < R.TOTAL_MAX

    def test_reward_func_never_raises(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def boom(*_a: Any, **_k: Any) -> float:
            raise RuntimeError("bug")

        fmt = R.make_reward_func("correctness", None)
        monkeypatch.setattr(R, "best_assignment_score", boom)
        out = fmt(
            completions=[calls_text(("get_weather", {"city": "Paris"}))], gold_calls=[WEATHER]
        )
        assert out == [R.CORRECT_MIN]


class TestSentinelSpoof:
    def test_ordinary_tokens_decoding_to_sentinels_fail(self) -> None:
        vocab = {**VOCAB, 500: "", 501: "", 502: "get_weather", 503: '{"a": 1}'}
        p = parse_completion_ids(
            [500, 502, 501, 503, 2],
            lambda run: "".join(vocab[i] for i in run),
            9,
            32,
            eos_id=2,
            special_ids=SPECIALS,
        )
        assert not p.ok and p.error == "unexpected_control_token"

    def test_sentinel_spelling_before_a_real_marker_fails(self) -> None:
        vocab = {**VOCAB, 500: "\ue001"}
        p = parse_completion_ids(
            [500, 9, 100, 32, 101, 2],
            lambda run: "".join(vocab[i] for i in run),
            9,
            32,
            eos_id=2,
            special_ids=SPECIALS,
        )
        assert p.error == "unexpected_control_token"


class TestAdapterStrictness:
    def test_spec_requires_completion_ids(self) -> None:
        spec = R.TokenSpec(lambda ids: "", 9, 32, 2, SPECIALS)
        (b,) = R.make_reward_funcs("binary", spec)
        with pytest.raises(ValueError):
            b(completions=["x"], gold_calls=["[]"])

    def test_spec_argument_is_required(self) -> None:
        with pytest.raises(TypeError):
            R.make_reward_funcs("binary")  # type: ignore[call-arg]
